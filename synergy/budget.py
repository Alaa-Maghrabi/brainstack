"""Edge budget arithmetic for notebook 11 (PLAN.md §4.8, workstream W6).

Three things, all small and testable offline:

* THE BUDGET. ``plan_budget`` reads the §4.8 table out of PLAN.md (parameters, precision,
  estimated memory, rate per part) and ``proposed_caps`` the proposed equal-budget rule
  ("at most 6 GB resident and at least 20 Hz actions"). ``CONTRACT`` is the architecture
  contract of 2026-11-18 (what each part is and how many parameters it may have);
  ``contract_vs_plan`` says where the two disagree.
* PARAMETERS AND MEMORY. ``count_params`` counts a module's parameters (numpy toy modules
  and torch modules alike); ``weights_gib`` is parameters x bytes per parameter. Weights
  only: activations, the runtime and the allocator are what a measurement adds.
* MEASUREMENT. ``measure_torch`` records ``torch.cuda.max_memory_allocated`` and the
  latency p50 / p99 after warm-up (``groot/edge_recorder.LatencyRecorder``, the E0
  harness's recorder) of a callable. ``standin`` builds a random-weight transformer of a
  given parameter count: a SIZE stand-in for a module that does not exist yet. Its
  weights memory is meaningful, its latency is that of the stand-in's shape and nothing
  more. Every number measured on the desktop is labelled ``device=rtx5090`` and is never
  an edge latency; ``jetson`` reads a tegrastats log (VDD_IN) and reports absence when
  there is no Jetson.

numpy + stdlib; torch is imported only inside ``standin`` / ``measure_torch``.
"""

from __future__ import annotations

import importlib.util
import math
import os
import re
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
GIB = 1024.0 ** 3
BYTES_PER_PARAM = {"fp32": 4, "fp16": 2, "bf16": 2, "int8": 1, "w8": 1}

# Architecture contract (Alaa, 2026-11-18): part -> (parameter range, what it is).
CONTRACT = {
    "vision_encoder": {"params": (90e6, 90e6), "frozen": True,
                       "what": "frozen vision encoder; feeds the decision model and the executor"},
    "language_backbone": {"params": (0.5e9, 0.5e9), "frozen": True,
                          "what": "language backbone, encoder only, no generation"},
    "decision_model": {"params": (10e6, 30e6), "frozen": False,
                       "what": "typed heads: activation, weights, parameters, p(postcond) / p(failing) / p(done)"},
    "executor": {"params": (100e6, 100e6), "frozen": False,
                 "what": "flow-matching executor; null velocity from condition dropout; F2 inside 5-10 Euler steps"},
    "forward_model": {"params": (15e6, 15e6), "frozen": False,
                      "what": "latent forward model; surprise = prediction error (H4 only, built last)"},
}
# PLAN.md §4.8 row label -> contract part
PLAN_ROWS = {
    "Vision encoder, frozen": "vision_encoder",
    "Language and fusion backbone": "language_backbone",
    "Decision model heads": "decision_model",
    "Primitive executor": "executor",
    "Forward model": "forward_model",
}
# which toy stand-in / real-module entry point (synergy.contract) belongs to a part
REAL_PART = {"decision_model": "selector", "executor": "executor", "forward_model": "forward_model"}

_NUM = r"(\d+(?:\.\d+)?)"
_UNIT = {"K": 1e3, "M": 1e6, "B": 1e9}


def _load_recorder():
    path = REPO / "groot" / "edge_recorder.py"
    spec = importlib.util.spec_from_file_location("brainstack_groot_edge_recorder", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


edge_recorder = _load_recorder()


# --------------------------------------------------------------------------- the PLAN.md table
def parse_params(text: str) -> tuple[float, float]:
    """"~90M" -> (9e7, 9e7); "10–30M" -> (1e7, 3e7); "~0.5B" -> (5e8, 5e8)."""
    t = text.replace("*", "").replace("~", "").replace("–", "-").replace("—", "-").strip()
    m = re.fullmatch(rf"{_NUM}(?:-{_NUM})?\s*([KMB])", t)
    if not m:
        raise ValueError(f"cannot read a parameter count from {text!r}")
    lo = float(m.group(1)) * _UNIT[m.group(3)]
    hi = float(m.group(2)) * _UNIT[m.group(3)] if m.group(2) else lo
    return lo, hi


def parse_gb(text: str) -> tuple[float, float]:
    """"0.2–0.3 GB" -> (0.2, 0.3); "<0.1 GB" -> (0.0, 0.1); "~0.3 GB" -> (0.3, 0.3)."""
    t = text.replace("*", "").replace("~", "").replace("–", "-").replace("—", "-").strip()
    m = re.match(rf"(<)?\s*{_NUM}(?:-{_NUM})?\s*GB", t)
    if not m:
        raise ValueError(f"cannot read a memory estimate from {text!r}")
    a = float(m.group(2))
    if m.group(1):
        return 0.0, a
    return a, float(m.group(3)) if m.group(3) else a


def plan_budget(plan_path: str | os.PathLike | None = None) -> dict:
    """The §4.8 table: ``{"rows": {part: {...}}, "total": {...}}`` with ``params`` and
    ``memory_gb`` as (low, high), ``precision`` and ``rate`` as written."""
    text = Path(plan_path or REPO / "PLAN.md").read_text(encoding="utf-8")
    m = re.search(r"^### 4\.8 [^\n]*\n(.*?)(?=^### |\Z)", text, re.S | re.M)
    if not m:
        raise ValueError("PLAN.md has no section 4.8")
    rows, total = {}, None
    for line in m.group(1).splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if not line.strip().startswith("|") or len(cells) != 5 or set(cells[0]) <= {"-", " "} or cells[0] == "Part":
            continue
        label = cells[0].replace("*", "").strip()
        row = {"label": label, "params": parse_params(cells[1]), "precision": cells[2],
               "memory_gb": parse_gb(cells[3]), "memory_text": cells[3].replace("*", ""), "rate": cells[4]}
        if label == "Total":
            total = row
        elif label in PLAN_ROWS:
            rows[PLAN_ROWS[label]] = row
        else:
            raise ValueError(f"PLAN.md §4.8 has a row this module does not know: {label!r}")
    missing = sorted(set(PLAN_ROWS.values()) - set(rows))
    if missing or total is None:
        raise ValueError(f"PLAN.md §4.8 table is missing {missing or 'the Total row'}")
    return {"rows": rows, "total": total, "section": "PLAN.md §4.8"}


def proposed_caps(plan_path: str | os.PathLike | None = None) -> dict:
    """The proposed equal-budget rule of §4.8: resident-memory cap (GB) and action rate
    (Hz). PROPOSED until Alaa confirms the numbers in PREREGISTRATION.md."""
    text = Path(plan_path or REPO / "PLAN.md").read_text(encoding="utf-8")
    m = re.search(rf"\*Proposed:\*\s*at most {_NUM} GB resident and at least {_NUM} Hz actions", text)
    if not m:
        raise ValueError("PLAN.md §4.8 no longer states the proposed cap ('at most N GB resident and at least M Hz')")
    return {"memory_gb": float(m.group(1)), "action_hz": float(m.group(2)), "status": "proposed"}


def contract_vs_plan(plan: dict | None = None) -> list[str]:
    """Where the architecture contract and the §4.8 table disagree on a parameter count
    ([] = they agree)."""
    plan = plan or plan_budget()
    return [f"{part}: contract {CONTRACT[part]['params']} vs PLAN.md {plan['rows'][part]['params']}"
            for part in CONTRACT if tuple(CONTRACT[part]["params"]) != tuple(plan["rows"][part]["params"])]


# --------------------------------------------------------------------------- parameters, memory
def count_params(obj) -> int:
    """Parameters of a module: a torch module (``.parameters()``), a numpy array, or an
    object / dict / list holding numpy float arrays (the toy modules). Private random
    projections of a toy (attributes starting with ``_``) are counted too: they are
    weights the module needs resident."""
    if hasattr(obj, "parameters") and callable(obj.parameters):
        return int(sum(int(p.numel()) for p in obj.parameters()))
    seen: set[int] = set()

    def walk(x) -> int:
        if id(x) in seen:
            return 0
        seen.add(id(x))
        if isinstance(x, np.ndarray):
            return int(x.size) if x.dtype.kind == "f" else 0
        if isinstance(x, dict):
            return sum(walk(v) for v in x.values())
        if isinstance(x, (list, tuple)):
            return sum(walk(v) for v in x)
        if hasattr(x, "__dict__") and not isinstance(x, type):
            return sum(walk(v) for v in vars(x).values())
        return 0

    return walk(obj)


def weights_gib(params: float, precision: str = "fp16") -> float:
    """Memory of the weights alone, GiB."""
    key = precision.lower()
    if key not in BYTES_PER_PARAM:
        raise KeyError(f"unknown precision {precision!r}; one of {sorted(BYTES_PER_PARAM)}")
    if params < 0:
        raise ValueError("params must be >= 0")
    return params * BYTES_PER_PARAM[key] / GIB


def budget_table(plan: dict | None = None, precision: str = "fp16", counted: dict | None = None) -> list[dict]:
    """One row per part + a ``total`` row: the contract's parameter range, the weights
    memory it implies at ``precision`` (GiB), PLAN.md's memory estimate, and ``counted``
    parameters (``{part: n}``, e.g. of a real module) with ``within_contract``."""
    plan = plan or plan_budget()
    counted = counted or {}
    rows = []
    for part, c in CONTRACT.items():
        lo, hi = c["params"]
        n = counted.get(part)
        rows.append({"part": part, "params": (lo, hi), "weights_gib": (weights_gib(lo, precision), weights_gib(hi, precision)),
                     "plan_memory_gb": plan["rows"][part]["memory_gb"], "counted": n,
                     "within_contract": None if n is None else bool(n <= hi * 1.1)})
    lo, hi = (sum(r["params"][i] for r in rows) for i in (0, 1))
    rows.append({"part": "total", "params": (lo, hi), "weights_gib": (weights_gib(lo, precision), weights_gib(hi, precision)),
                 "plan_memory_gb": plan["total"]["memory_gb"], "counted": sum(counted.values()) if counted else None,
                 "within_contract": None})
    return rows


def check_caps(resident_gib: float, action_hz: float | None, caps: dict | None = None) -> dict:
    """The equal-budget rule on measured numbers."""
    caps = caps or proposed_caps()
    return {"memory_ok": bool(resident_gib <= caps["memory_gb"]),
            "rate_ok": None if action_hz is None else bool(action_hz >= caps["action_hz"]),
            "resident_gib": float(resident_gib), "action_hz": action_hz, "caps": caps}


# --------------------------------------------------------------------------- the executor's rate
def executor_passes(n_active: int, n_euler: int, fusion: str = "F2") -> int:
    """Network passes for one action chunk: one per active primitive per Euler step
    (§4.8), plus the null pass that F2 subtracts."""
    if n_active < 1 or n_euler < 1:
        raise ValueError("need n_active >= 1 and n_euler >= 1")
    if fusion not in ("F1", "F2", "F3"):
        raise ValueError(f"fusion must be F1, F2 or F3, got {fusion!r}")
    return (n_active + (1 if fusion == "F2" else 0)) * n_euler


def action_rate_hz(pass_ms: float, n_active: int, n_euler: int, chunk_actions: int, overhead_ms: float = 0.0,
                   batched: bool = False) -> float:
    """Actions per second when every chunk of ``chunk_actions`` actions costs
    ``executor_passes`` sequential passes of ``pass_ms`` (``batched``: the conditions of
    one Euler step go through as one batch, so a chunk costs ``n_euler`` passes) plus
    ``overhead_ms`` (encoder, decision model, forward model)."""
    if pass_ms <= 0 or chunk_actions < 1:
        raise ValueError("need pass_ms > 0 and chunk_actions >= 1")
    passes = n_euler if batched else executor_passes(n_active, n_euler)
    return 1000.0 * chunk_actions / (passes * pass_ms + overhead_ms)


def max_pass_ms(target_hz: float, n_active: int, n_euler: int, chunk_actions: int, overhead_ms: float = 0.0) -> float:
    """The slowest executor pass that still gives ``target_hz`` actions."""
    return (1000.0 * chunk_actions / target_hz - overhead_ms) / executor_passes(n_active, n_euler)


# --------------------------------------------------------------------------- measurement
def latency_summary(samples_ms, warmup: int = 0) -> dict:
    """p50 / p99 (linear interpolation) after dropping the first ``warmup`` samples."""
    rec = edge_recorder.LatencyRecorder(warmup=warmup)
    rec.extend(samples_ms)
    return rec.summary()


def device_label() -> str:
    """``rtx5090`` on the desktop, ``jetson`` on a Jetson (the E0 harness's rule)."""
    return os.environ.get("NB_DEVICE") or edge_recorder.DESKTOP_DEVICE if not jetson_present() else "jetson"


def jetson_present(tegra_release: str | None = None) -> bool:
    return os.path.exists(tegra_release or edge_recorder.TEGRA_RELEASE)


def jetson(log_path: str | os.PathLike | None = None, tegra_release: str | None = None) -> dict:
    """The Jetson side: a tegrastats log summarised (board power on VDD_IN, peak RAM).
    Never raises for absence: ``{"present": False, "message": ...}`` off a Jetson or
    without a log (env ``BRAINSTACK_TEGRASTATS_LOG``)."""
    if not jetson_present(tegra_release):
        return {"present": False, "message": "SKIP Jetson: no /etc/nv_tegra_release on this machine (no Jetson in the "
                                             "lab yet; S5 measures the Orin NX with tegrastats / VDD_IN)"}
    path = log_path or os.environ.get("BRAINSTACK_TEGRASTATS_LOG")
    if not path or not Path(path).is_file():
        return {"present": True, "message": "Jetson found but no tegrastats log: run `tegrastats --interval 1000 "
                                            "--logfile FILE` during the measurement and set BRAINSTACK_TEGRASTATS_LOG"}
    summary = edge_recorder.summarize_tegrastats(Path(path).read_text(encoding="utf-8", errors="replace").splitlines())
    return {"present": True, "message": f"tegrastats: {summary.get('samples', 0)} samples from {path}", **summary}


def standin_shape(params: float, width: int | None = None) -> dict:
    """Width / depth of a transformer encoder (feed-forward 4x) with about ``params``
    parameters: 12 d^2 + 13 d per layer."""
    if params <= 0:
        raise ValueError("params must be > 0")
    d = width or (1280 if params >= 3e8 else 768 if params >= 5e7 else 512 if params >= 1.8e7 else 384)
    per_layer = 12 * d * d + 13 * d
    layers = max(1, round(params / per_layer))
    return {"width": d, "layers": layers, "heads": d // 64, "params": layers * per_layer}


def standin(params: float, width: int | None = None):
    """A random-weight transformer encoder of about ``params`` parameters (a SIZE
    stand-in, not a model of anything)."""
    import torch

    shape = standin_shape(params, width)
    layer = torch.nn.TransformerEncoderLayer(shape["width"], shape["heads"], 4 * shape["width"], dropout=0.0,
                                             batch_first=True, norm_first=True)
    net = torch.nn.TransformerEncoder(layer, shape["layers"], enable_nested_tensor=False)
    net.shape = shape
    return net.eval()


def measure_torch(fn, warmup: int = 10, iters: int = 50, device: str = "cuda") -> dict:
    """Run ``fn()`` ``warmup + iters`` times: latency p50 / p99 after warm-up (wall time
    around a synchronised call) and ``torch.cuda.max_memory_allocated`` over the timed
    calls. The result is labelled with ``device_label()`` and ``is_edge_latency``."""
    import torch

    cuda = device.startswith("cuda")
    if cuda and not torch.cuda.is_available():
        raise RuntimeError("measure_torch(device='cuda') needs a GPU: run the notebook as the lab's GPU job")
    samples = []
    with torch.inference_mode():
        for i in range(warmup + iters):
            if i == warmup and cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            fn()
            if cuda:
                torch.cuda.synchronize()
            samples.append((time.perf_counter() - t0) * 1000.0)
    label = device_label() if cuda else "cpu"
    out = latency_summary(samples, warmup)
    out.update({"device": label, "is_edge_latency": label == "jetson", "latency_kind": "measured",
                "max_memory_allocated_gib": torch.cuda.max_memory_allocated() / GIB if cuda else None,
                "gpu_name": torch.cuda.get_device_name(0) if cuda else None})
    return out


def measure_standins(parts=None, precision: str = "fp16", tokens: dict | None = None, warmup: int = 10,
                     iters: int = 50, device: str = "cuda") -> dict:
    """Each contract part as a size stand-in on ``device``, loaded one after another and
    kept resident: parameters, weights memory, pass latency, and the peak allocated memory
    during that part's timed calls (CUMULATIVE: it includes the parts loaded before it).
    ``tokens``: sequence length per part (default: 256 image patches, 64 text tokens, 16
    for the heads, a 16-action chunk + 16 condition tokens, 16 latent tokens)."""
    import torch

    tokens = {"vision_encoder": 256, "language_backbone": 64, "decision_model": 16, "executor": 32,
              "forward_model": 16, **(tokens or {})}
    dtype = torch.float16 if precision in ("fp16",) and device.startswith("cuda") else torch.float32
    out, resident = {}, []
    for part in parts or CONTRACT:
        target = sum(CONTRACT[part]["params"]) / 2.0
        net = standin(target).to(device=device, dtype=dtype)
        x = torch.randn(1, tokens[part], net.shape["width"], device=device, dtype=dtype)
        m = measure_torch(lambda net=net, x=x: net(x), warmup, iters, device)
        n = count_params(net)
        out[part] = {**m, "params": n, "target_params": target, "weights_gib": weights_gib(n, precision),
                     "tokens": tokens[part], "shape": net.shape, "precision": precision, "standin": True}
        resident.append((net, x))
    if device.startswith("cuda"):
        torch.cuda.synchronize()
        out["all_resident"] = {"memory_allocated_gib": torch.cuda.memory_allocated() / GIB,
                               "device": device_label(), "is_edge_latency": False,
                               "params": int(sum(out[p]["params"] for p in out)), "standin": True}
    del resident
    return out


def fmt_params(n: float) -> str:
    for unit, scale in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(n) >= scale:
            return f"{n / scale:.3g}{unit}"
    return f"{n:.0f}"


def is_finite(x) -> bool:
    return x is not None and math.isfinite(float(x))
