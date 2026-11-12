#!/usr/bin/env python3
"""Latency / control-rate / power recorder for edge-targeted runs (MILESTONES.md metric table).

What a run records, and under which names it is tracked:

  action_latency_ms_p50 / _p99          per action chunk, client end-to-end (what the control
                                        loop waits for), after warm-up
  server_action_latency_ms_p50 / _p99   the same chunks timed inside the server (no transport)
  control_hz                            env actions executed / wall seconds of the closed loop
  vram_peak_gib                         torch.cuda.max_memory_allocated of the model's process
  power_w                               mean board/GPU power over the run (+ power_w_max)
  fits_jetson_budget                    1 / 0, only when the run was under --edge-budget

Every metric is tagged `device` and `latency_kind`:

  device        rtx5090 on gpu-worker, jetson-* on the Jetson (`detect_device`,
                env BRAINSTACK_EDGE_DEVICE overrides)
  latency_kind  measured | predicted. `predicted` is a desktop number scaled by the
                E0(c) calibration and is refused here without its calibration error.

A latency measured on the 5090 is `device=rtx5090, latency_kind=measured,
is_edge_latency=false`: a desktop reference, NEVER an edge latency — with or
without the memory cap.

Power: `NvidiaSmiPowerSampler` polls `nvidia-smi --query-gpu=power.draw` on the
desktop (whole-GPU draw, every process on the card). On the Jetson the source is
`tegrastats`; `parse_tegrastats_line` / `summarize_tegrastats` read its log. No
Jetson is in the lab yet, so that parser is pinned by fixtures written from the
documented line format (groot/fixtures/tegrastats_*.log) and must be re-checked
against the first real log.

stdlib only. CLI (used by the scripts/ wrappers):
    python3 edge_recorder.py track-args FILE     --metric=/--tag= lines for scripts/track.sh log
    python3 edge_recorder.py tegrastats LOG      summary JSON of a tegrastats log
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Iterable

DEVICE_ENV = "BRAINSTACK_EDGE_DEVICE"
DESKTOP_DEVICE = "rtx5090"
LATENCY_KINDS = ("measured", "predicted")
TEGRA_RELEASE = "/etc/nv_tegra_release"


# --------------------------------------------------------------------------- #
# maths
# --------------------------------------------------------------------------- #
def percentile(values: Iterable[float], q: float) -> float:
    """Linear-interpolated percentile (numpy's default method), q in 0..100."""
    xs = sorted(float(v) for v in values)
    if not xs:
        raise ValueError("percentile of an empty series")
    if not 0.0 <= q <= 100.0:
        raise ValueError(f"percentile q={q} outside 0..100")
    pos = (len(xs) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


class LatencyRecorder:
    """Per-chunk latencies (the first `warmup` chunks dropped) and closed-loop spans."""

    def __init__(self, warmup: int = 0) -> None:
        self.warmup = max(int(warmup), 0)
        self.seen = 0
        self.values: list[float] = []
        self.actions = 0
        self.seconds = 0.0

    def chunk(self, latency_ms: float) -> None:
        self.seen += 1
        if self.seen > self.warmup:
            self.values.append(float(latency_ms))

    def extend(self, latencies_ms: Iterable[float]) -> None:
        for v in latencies_ms:
            self.chunk(v)

    def span(self, n_actions: int, seconds: float) -> None:
        """A stretch of closed loop: `n_actions` env actions executed in `seconds` of wall time."""
        if seconds < 0 or n_actions < 0:
            raise ValueError("span needs n_actions >= 0 and seconds >= 0")
        self.actions += int(n_actions)
        self.seconds += float(seconds)

    def summary(self) -> dict:
        v = self.values
        out: dict[str, Any] = {"count": len(v), "warmup_dropped": min(self.seen, self.warmup)}
        if v:
            out.update({"p50_ms": round(percentile(v, 50), 3), "p99_ms": round(percentile(v, 99), 3),
                        "mean_ms": round(sum(v) / len(v), 3), "min_ms": round(min(v), 3),
                        "max_ms": round(max(v), 3)})
        else:
            out.update({"p50_ms": None, "p99_ms": None, "mean_ms": None, "min_ms": None, "max_ms": None})
        out.update({"actions": self.actions, "span_s": round(self.seconds, 3),
                    "control_hz": round(self.actions / self.seconds, 3) if self.seconds > 0 else None})
        return out


# --------------------------------------------------------------------------- #
# device label
# --------------------------------------------------------------------------- #
def detect_device(gpu_name: str | None = None, environ: dict | None = None,
                  tegra_release: str = TEGRA_RELEASE) -> str:
    """rtx5090 / jetson / a slug of the GPU name / cpu. BRAINSTACK_EDGE_DEVICE overrides (e.g. jetson-orin-nx-16gb)."""
    forced = (os.environ if environ is None else environ).get(DEVICE_ENV, "").strip()
    if forced:
        return forced
    if os.path.exists(tegra_release):
        return "jetson"
    if not gpu_name:
        return "cpu"
    if "5090" in gpu_name:
        return DESKTOP_DEVICE
    return re.sub(r"[^a-z0-9]+", "-", gpu_name.lower()).strip("-") or "gpu"


def is_edge_device(device: str) -> bool:
    return device.lower().startswith("jetson")


# --------------------------------------------------------------------------- #
# power — desktop (nvidia-smi)
# --------------------------------------------------------------------------- #
def parse_nvidia_smi_power(text: str) -> list[float]:
    """Watts from `nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits` (one line per GPU)."""
    out = []
    for line in text.splitlines():
        token = line.strip().replace("W", "").strip()
        try:
            out.append(float(token))
        except ValueError:
            continue  # "[N/A]", "[Not Supported]", blank
    return out


def _nvidia_smi(index: int) -> str:
    return subprocess.run(
        ["nvidia-smi", f"--id={index}", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=10, check=False).stdout


class NvidiaSmiPowerSampler:
    """Polls the GPU's power draw in a thread. `runner(index) -> text` is replaceable for the test.

    The reading is the whole card: every process on the GPU, not just this one.
    A missing or failing nvidia-smi gives `measured: false`, never a made-up number.
    """

    source = "nvidia-smi"

    def __init__(self, interval_s: float = 1.0, index: int = 0,
                 runner: Callable[[int], str] | None = None) -> None:
        self.interval_s = float(interval_s)
        self.index = index
        self.runner = runner or _nvidia_smi
        self.samples: list[float] = []
        self.errors = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def sample_once(self) -> float | None:
        try:
            watts = parse_nvidia_smi_power(self.runner(self.index))
        except Exception:  # noqa: BLE001 — no nvidia-smi, a timeout: counted, not fatal
            watts = []
        with self._lock:
            if not watts:
                self.errors += 1
                return None
            self.samples.append(watts[0])
            return watts[0]

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.sample_once()
            self._stop.wait(self.interval_s)

    def start(self) -> "NvidiaSmiPowerSampler":
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="edge-power", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(self.interval_s + 15)
            self._thread = None
        return self.summary()

    def summary(self) -> dict:
        with self._lock:
            s = list(self.samples)
            errors = self.errors
        if not s:
            return {"measured": False, "source": self.source, "samples": 0, "errors": errors}
        return {"measured": True, "source": self.source, "scope": "whole GPU, all processes",
                "samples": len(s), "errors": errors, "interval_s": self.interval_s,
                "mean_w": round(sum(s) / len(s), 2), "max_w": round(max(s), 2), "min_w": round(min(s), 2)}


# --------------------------------------------------------------------------- #
# power + memory — Jetson (tegrastats), parser only until a Jetson exists
# --------------------------------------------------------------------------- #
_RAM = re.compile(r"\bRAM (\d+)/(\d+)MB")
_SWAP = re.compile(r"\bSWAP (\d+)/(\d+)MB")
_GR3D = re.compile(r"\bGR3D_FREQ (\d+)%")
_RAIL = re.compile(r"\b([A-Z][A-Z0-9_]*) (\d+)(?:mW)?/(\d+)(?:mW)?(?=\s|$)")
_TEMP = re.compile(r"\b([A-Za-z0-9_]+)@(-?\d+(?:\.\d+)?)C\b")
_STAMP = re.compile(r"^(\d{2}-\d{2}-\d{4} \d{2}:\d{2}:\d{2})\s")
# The board's input rail, by generation: Orin / Xavier NX (VDD_IN), Nano / TX2 (POM_5V_IN / VDD_IN).
TOTAL_RAILS = ("VDD_IN", "POM_5V_IN")


def parse_tegrastats_line(line: str) -> dict | None:
    """One tegrastats line -> RAM, GR3D load, power rails (mW), temperatures. None if it is not one."""
    ram = _RAM.search(line)
    if not ram:
        return None
    out: dict[str, Any] = {"ram_used_mb": int(ram.group(1)), "ram_total_mb": int(ram.group(2))}
    stamp = _STAMP.match(line)
    out["timestamp"] = stamp.group(1) if stamp else None
    swap = _SWAP.search(line)
    out["swap_used_mb"] = int(swap.group(1)) if swap else None
    gr3d = _GR3D.search(line)
    out["gr3d_percent"] = int(gr3d.group(1)) if gr3d else None
    rails = {}
    for name, cur, avg in _RAIL.findall(line):
        if name in ("RAM", "SWAP"):
            continue
        rails[name] = {"current_mw": int(cur), "average_mw": int(avg)}
    out["rails_mw"] = rails
    total = next((r for r in TOTAL_RAILS if r in rails), None)
    out["power_rail"] = total
    out["power_w"] = rails[total]["current_mw"] / 1000.0 if total else None
    out["temperatures_c"] = {name: float(v) for name, v in _TEMP.findall(line)}
    return out


def summarize_tegrastats(lines: Iterable[str]) -> dict:
    """Mean/max board power, peak RAM (the Jetson's memory is shared: this is its 'VRAM'), GR3D load."""
    rows = [r for r in (parse_tegrastats_line(line) for line in lines) if r]
    if not rows:
        return {"measured": False, "source": "tegrastats", "samples": 0}
    watts = [r["power_w"] for r in rows if r["power_w"] is not None]
    gr3d = [r["gr3d_percent"] for r in rows if r["gr3d_percent"] is not None]
    out: dict[str, Any] = {
        "measured": bool(watts), "source": "tegrastats", "scope": "whole board",
        "samples": len(rows), "power_samples": len(watts),
        "power_rail": next((r["power_rail"] for r in rows if r["power_rail"]), None),
        "ram_peak_mb": max(r["ram_used_mb"] for r in rows),
        "ram_peak_gib": round(max(r["ram_used_mb"] for r in rows) / 1024.0, 3),
        "ram_total_mb": rows[0]["ram_total_mb"],
        "gr3d_mean_percent": round(sum(gr3d) / len(gr3d), 1) if gr3d else None,
        "first_timestamp": rows[0]["timestamp"], "last_timestamp": rows[-1]["timestamp"],
    }
    if watts:
        out.update({"mean_w": round(sum(watts) / len(watts), 3), "max_w": round(max(watts), 3),
                    "min_w": round(min(watts), 3)})
    return out


# --------------------------------------------------------------------------- #
# the `edge` block of a run's summary + its tracked metrics
# --------------------------------------------------------------------------- #
def edge_block(*, device: str, latency_kind: str = "measured", client: dict | None = None,
               server: dict | None = None, vram_peak_gib: float | None = None, power: dict | None = None,
               budget: dict | None = None, calibration_error: float | None = None,
               note: str | None = None) -> dict:
    """The `edge` section every edge-targeted summary.json carries.

    `client` / `server` are `LatencyRecorder.summary()` dicts. `metrics` holds each
    value with its own `device` + `latency_kind`; `tracking` is the flat form the
    wrappers hand to `scripts/track.sh log` (metrics + run tags).
    """
    if latency_kind not in LATENCY_KINDS:
        raise ValueError(f"latency_kind {latency_kind!r} not in {LATENCY_KINDS}")
    if latency_kind == "predicted" and calibration_error is None:
        raise ValueError("a predicted latency must carry its calibration error (E0(c)); refusing to label "
                         "a number 'predicted' without it")
    if not device:
        raise ValueError("an edge block needs a device label")
    values: dict[str, float] = {}

    def put(name: str, value) -> None:
        if value is not None:
            values[name] = float(value)

    client, server = client or {}, server or {}
    put("action_latency_ms_p50", client.get("p50_ms"))
    put("action_latency_ms_p99", client.get("p99_ms"))
    put("server_action_latency_ms_p50", server.get("p50_ms"))
    put("server_action_latency_ms_p99", server.get("p99_ms"))
    put("control_hz", client.get("control_hz"))
    put("vram_peak_gib", vram_peak_gib)
    if power and power.get("measured"):
        put("power_w", power.get("mean_w"))
        put("power_w_max", power.get("max_w"))
    budget = budget or {"enabled": False, "fits_jetson_budget": None}
    if budget.get("enabled") and budget.get("fits_jetson_budget") is not None:
        put("fits_jetson_budget", 1.0 if budget["fits_jetson_budget"] else 0.0)

    tag = {"device": device, "latency_kind": latency_kind}
    edge_latency = latency_kind == "predicted" or is_edge_device(device)
    tags = {**tag, "edge_budget": "true" if budget.get("enabled") else "false",
            "is_edge_latency": "true" if edge_latency else "false"}
    if power and power.get("measured"):
        tags["power_source"] = str(power.get("source"))
    if calibration_error is not None:
        tags["calibration_error"] = str(calibration_error)
    block = {
        **tag,
        "is_edge_latency": edge_latency,
        "calibration_error": calibration_error,
        "metrics": {k: {"value": v, **tag} for k, v in values.items()},
        "tracking": {"metrics": values, "tags": tags},
        "latency_chunks": client.get("count"),
        "client_latency": client or None,
        "server_latency": server or None,
        "power": power or {"measured": False},
        "edge_budget": budget,
        "fits_jetson_budget": budget.get("fits_jetson_budget"),
    }
    if not edge_latency:
        block["note"] = "desktop reference: measured on " + device + ", never to be reported as edge latency"
    if note:
        block["note"] = (block.get("note", "") + "; " + note).strip("; ")
    return block


def track_args(doc: dict) -> list[str]:
    """`--metric=k=v` / `--tag=k=v` for scripts/track.sh from a summary (its `edge` key) or a bare edge block."""
    block = doc.get("edge") if isinstance(doc.get("edge"), dict) else doc
    tracking = (block or {}).get("tracking") or {}
    out = [f"--metric={k}={v}" for k, v in (tracking.get("metrics") or {}).items()]
    out += [f"--tag={k}={v}" for k, v in (tracking.get("tags") or {}).items()]
    return out


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2 or argv[0] not in ("track-args", "tegrastats"):
        print(__doc__.strip().split("CLI")[-1], file=sys.stderr)
        return 2
    if argv[0] == "tegrastats":
        with open(argv[1]) as fh:
            print(json.dumps(summarize_tegrastats(fh), indent=2))
        return 0
    try:
        with open(argv[1]) as fh:
            doc = json.load(fh)
    except (OSError, ValueError) as exc:
        print(f"edge_recorder: cannot read {argv[1]}: {exc}", file=sys.stderr)
        return 1
    print("\n".join(track_args(doc)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
