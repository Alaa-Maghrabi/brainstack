#!/usr/bin/env python3
"""Planning and subgoal switching shared by every closed loop that puts the
System 2 reasoner over the served GR00T.

Two loops use it and neither carries its own copy:

  reasoner/loop_libero.py   LIBERO (MuJoCo), `make reasoner.loop`
  isaac/brain_loop.py       the Z1 pick-and-place scene in Isaac, `make isaac.brain`

What lives here is what must be the SAME rule in both, so a result on one
bench means the same thing on the other:

* the switching rule — `subgoal_budget`, `SubgoalSchedule` (fixed step budget
  per subgoal, chunk-aligned, last subgoal keeps the remainder);
* `plan_subgoals` — which plans are issued and which fall back to the flat
  instruction;
* `InstructionFeed` — what the policy is told at env step `step` in one arm
  (`flat` or `subgoal`), and the trace of switches the episode record keeps;
* the caption an episode video carries (`caption_lines`) and the strip it is
  drawn on (`caption_strip`, `with_caption`);
* the server's batched observation (`batched_observation`), built without
  groot/policy_client.py so it is testable on a host without msgpack;
* the planner — Cosmos-Reason2-2B through plain transformers (`Planner`),
  `plan_entries` over a list of {key, instruction, start_frame} and the
  `plans.json` document (`plans_document`, `write_plans`);
* the success judge — `Planner.judge(image, goal)` and `verdict_reply`, the
  same model asked whether a goal is achieved in a frame (M5 criterion 3).

Import cost: stdlib + reasoner/subgoals.py. numpy, PIL, torch and transformers
are imported inside the functions that need them.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import textwrap
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import subgoals as sg  # noqa: E402

ARMS = ("flat", "subgoal")
LANGUAGE_KEY = "annotation.human.action.task_description"
DEFAULT_REASONER_MODEL = os.environ.get("REASONER_MODEL", "/models/cosmos-reason2-2b")
MODEL_REVISION = "9ce19a195e423419c349abfc86fd07178b230561"  # models/manifest.yaml pin
SWITCH_RULE = "fixed step budget per subgoal; last subgoal keeps the remainder"


# --------------------------------------------------------------------------- #
# the switching rule
# --------------------------------------------------------------------------- #
def subgoal_budget(n_subgoals: int, max_steps: int, n_action_steps: int,
                   steps_per_subgoal: int | None = None) -> int:
    """Env steps per subgoal: largest multiple of n_action_steps <= max_steps/n, min one chunk."""
    if n_subgoals < 1:
        raise ValueError("n_subgoals must be >= 1")
    if n_action_steps < 1 or max_steps < 1:
        raise ValueError("n_action_steps and max_steps must be >= 1")
    if steps_per_subgoal is not None:
        if steps_per_subgoal < 1:
            raise ValueError("steps_per_subgoal must be >= 1")
        return int(steps_per_subgoal)
    chunks = (max_steps // n_subgoals) // n_action_steps
    return max(1, chunks) * n_action_steps


class SubgoalSchedule:
    """Which subgoal is the instruction at env step `step` (fixed budget, last one open-ended)."""

    def __init__(self, subgoals: list[str], max_steps: int, n_action_steps: int,
                 steps_per_subgoal: int | None = None) -> None:
        if not subgoals:
            raise ValueError("a schedule needs at least one subgoal")
        self.subgoals = list(subgoals)
        self.max_steps = int(max_steps)
        self.n_action_steps = int(n_action_steps)
        self.budget = subgoal_budget(len(subgoals), max_steps, n_action_steps, steps_per_subgoal)
        self.switch_steps = [i * self.budget for i in range(len(subgoals))]

    def index_at(self, step: int) -> int:
        if step < 0:
            raise ValueError("step must be >= 0")
        return min(step // self.budget, len(self.subgoals) - 1)

    def instruction_at(self, step: int) -> str:
        return self.subgoals[self.index_at(step)]

    def reachable(self) -> int:
        """How many subgoals an episode that runs to max_steps actually gets to."""
        return self.index_at(self.max_steps - 1) + 1

    def describe(self) -> dict:
        return {"rule": SWITCH_RULE,
                "budget_steps": self.budget, "n_subgoals": len(self.subgoals),
                "switch_steps": self.switch_steps, "reachable_subgoals": self.reachable(),
                "max_steps": self.max_steps, "n_action_steps": self.n_action_steps}


def plan_subgoals(plan: dict | None) -> list[str] | None:
    """The subgoals to issue for a plan, or None when the reasoner's reply failed a check.

    A failed plan (not JSON, wrong count, blank entry, echoed instruction) is not
    rescued: the subgoal-arm episode falls back to the flat instruction and is
    flagged `fallback_flat`, so the rate still counts it and the summary reports
    `plan_failures`.
    """
    if not plan or not plan.get("valid"):
        return None
    subs = plan.get("subgoals") or []
    return list(subs) if len(subs) >= 1 else None


def caption_lines(mode: str, schedule, idx: int, text: str, step: int, max_steps: int) -> list[str]:
    """The two caption lines of a video frame: where the episode is, and what the policy was told."""
    if schedule is not None:
        return [f"subgoal {idx + 1}/{len(schedule.subgoals)}  step {step}/{max_steps}", text]
    return [f"{mode}  step {step}/{max_steps}", text]


class InstructionFeed:
    """What one episode's arm tells the policy, step by step.

    `flat`: the task instruction, always. `subgoal`: the planned subgoals on a
    `SubgoalSchedule`; with no valid plan the flat instruction instead, flagged
    `fallback_flat`. `at(step)` is read once per policy request (so a switch
    lands on a chunk boundary) and records the switch trace; `record()` is the
    part of the episode record both loops write.
    """

    def __init__(self, mode: str, instruction: str, subgoals: list[str] | None, max_steps: int,
                 n_action_steps: int, steps_per_subgoal: int | None = None) -> None:
        if mode not in ARMS:
            raise ValueError(f"mode must be one of {ARMS}, got {mode!r}")
        if n_action_steps < 1:
            raise ValueError("n_action_steps must be >= 1")
        self.mode, self.instruction = mode, instruction
        self.max_steps, self.n_action_steps = int(max_steps), int(n_action_steps)
        self.subgoals = list(subgoals) if (mode == "subgoal" and subgoals) else []
        self.schedule = (SubgoalSchedule(self.subgoals, max_steps, n_action_steps, steps_per_subgoal)
                         if self.subgoals else None)
        self.fallback_flat = mode == "subgoal" and self.schedule is None
        self.switches: list[dict] = []
        self._current = -1

    def at(self, step: int) -> tuple[int, str]:
        """`(subgoal index, instruction text)` for the request made at env step `step`."""
        if self.schedule is not None:
            idx = self.schedule.index_at(step)
            text = self.schedule.subgoals[idx]
        else:
            idx, text = 0, self.instruction
        if idx != self._current:
            self.switches.append({"step": int(step), "index": idx, "instruction": text})
            self._current = idx
        return idx, text

    def caption(self, idx: int, text: str, step: int) -> list[str]:
        return caption_lines(self.mode, self.schedule, idx, text, step, self.max_steps)

    def record(self) -> dict:
        return {"mode": self.mode,
                "instruction": self.instruction,
                "subgoals": list(self.subgoals),
                "n_subgoals": len(self.subgoals),
                "fallback_flat": self.fallback_flat,
                "schedule": self.schedule.describe() if self.schedule is not None else None,
                "switches": self.switches,
                "subgoals_issued": len(self.switches) if self.schedule is not None else 0}


# --------------------------------------------------------------------------- #
# the observation the policy server takes
# --------------------------------------------------------------------------- #
def batched_observation(images: dict, state: dict, instruction: str, *,
                        language_key: str = LANGUAGE_KEY) -> dict:
    """{cam: uint8 (H, W, 3)}, {key: (D,)}, text -> the server's batched (B=1, T=1) observation.

    Same shapes groot/policy_client.make_observation produces — uint8
    (1,1,H,W,3), float32 (1,1,D), [[instruction]] — built here without that
    module so a loop's switching logic is testable on a host without msgpack.
    """
    import numpy as np

    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("instruction must be a non-empty string")
    video, states = {}, {}
    for k, frame in images.items():
        a = np.asarray(frame)
        if a.dtype != np.uint8 or a.ndim != 3 or a.shape[-1] != 3:
            raise ValueError(f"video.{k}: expected uint8 (H, W, 3), got {a.dtype} {a.shape}")
        video[k] = np.ascontiguousarray(a[None, None])
    for k, vec in state.items():
        v = np.asarray(vec, dtype=np.float32).reshape(-1)
        states[k] = np.ascontiguousarray(v[None, None])
    return {"video": video, "state": states, "language": {language_key: [[instruction]]}}


# --------------------------------------------------------------------------- #
# the caption strip of an episode video (PIL's default bitmap font, no new dep)
# --------------------------------------------------------------------------- #
CAPTION_H = 48  # px strip under the camera view; even, so yuv420p is fine


def caption_strip(width: int, caption: list[str], height: int = CAPTION_H):
    """A dark `(height, width, 3)` uint8 strip with up to three wrapped lines of `caption`."""
    import numpy as np
    from PIL import Image, ImageDraw

    strip = Image.new("RGB", (int(width), int(height)), (16, 16, 16))
    draw = ImageDraw.Draw(strip)
    chars = max(8, int(width) // 6)  # PIL's default bitmap font is ~6 px wide
    lines: list[str] = []
    for text in caption:
        lines += textwrap.wrap(text, chars) or [""]
    for i, line in enumerate(lines[:3]):
        draw.text((3, 2 + 15 * i), line, fill=(255, 255, 255))
    return np.asarray(strip)


def with_caption(image, caption: list[str]):
    """`image` (H, W, 3) uint8 over its caption strip, padded to even sides for yuv420p."""
    import numpy as np

    img = np.asarray(image, dtype=np.uint8)
    out = np.concatenate([img, caption_strip(img.shape[1], caption)], axis=0)
    ph, pw = out.shape[0] % 2, out.shape[1] % 2
    return np.pad(out, ((0, ph), (0, pw), (0, 0)), mode="edge") if (ph or pw) else out


# --------------------------------------------------------------------------- #
# the planner
# --------------------------------------------------------------------------- #
def receipt_revision(model_dir: str) -> str | None:
    try:
        with open(os.path.join(model_dir, ".brainstack-receipt.json")) as fh:
            return json.load(fh).get("revision")
    except (OSError, ValueError):
        return None


def judge_reply(reply: str, instruction: str) -> dict:
    """The reasoner's raw reply through the prompt contract's checks (reasoner/subgoals.py)."""
    subs, checks = sg.evaluate(reply, instruction)
    return {"instruction": instruction,
            "raw_reply": reply,
            "subgoals": subs,
            "n_subgoals": len(subs),
            "checks": [{"name": c.name, "ok": c.ok, "detail": c.detail} for c in checks],
            "valid": all(c.ok for c in checks)}


JUDGE_MAX_NEW_TOKENS = 96  # one small JSON object; a longer reply is a truncated, invalid verdict


def verdict_reply(reply: str, goal: str) -> dict:
    """The judge's raw reply through the verdict contract's checks (reasoner/subgoals.py).

    `valid` False means there is no verdict: `achieved` is None and the caller must not act on it.
    """
    verdict, checks = sg.evaluate_verdict(reply)
    return {"goal": goal,
            "raw_reply": reply,
            "achieved": verdict.achieved if verdict else None,
            "remaining": verdict.remaining if verdict else "",
            "checks": [{"name": c.name, "ok": c.ok, "detail": c.detail} for c in checks],
            "valid": verdict is not None}


def edge_module(name: str):
    """groot/edge_budget.py or groot/edge_recorder.py (stdlib only), wherever groot/ is.

    Inside brainstack-groot that is /opt/brainstack (BRAINSTACK_GROOT_DIR overrides);
    on a checkout it is ../groot. A missing module means the image predates the edge
    harness: BLOCKED, rebuild it — never a silent run without the cap.
    """
    import importlib

    here = os.path.dirname(os.path.abspath(__file__))
    for d in (os.environ.get("BRAINSTACK_GROOT_DIR"), "/opt/brainstack", os.path.join(here, "..", "groot")):
        if d and os.path.isfile(os.path.join(d, f"{name}.py")):
            if d not in sys.path:
                sys.path.append(d)
            return importlib.import_module(name)
    print(f"BLOCKED: {name}.py not found (BRAINSTACK_GROOT_DIR, /opt/brainstack, ../groot) — "
          "`make groot.build` to get the edge harness into the image", file=sys.stderr)
    raise SystemExit(2)


class Planner:
    """Cosmos-Reason2-2B through plain transformers, the reasoner smoke's recipe (bf16, sdpa, greedy)."""

    name = "Cosmos-Reason2-2B"

    def __init__(self, model_dir: str, device: str, max_new_tokens: int) -> None:
        import torch
        import transformers
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        self.torch = torch
        self.device = device
        self.max_new_tokens = int(max_new_tokens)
        self.model_dir = model_dir
        self.edge_budget = {"enabled": False, "fits_jetson_budget": None}  # set by load_planner
        self.revision = receipt_revision(model_dir)
        if self.device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(model_dir)
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_dir, dtype=dtype, attn_implementation="sdpa").to(device).eval()
        if self.device == "cuda":
            torch.cuda.synchronize()
        self.load_seconds = round(time.perf_counter() - t0, 1)
        self.parameters_b = round(sum(p.numel() for p in self.model.parameters()) / 1e9, 3)
        self.transformers = transformers.__version__
        self.torch_version = torch.__version__

    def _generate(self, messages: list[dict], image, max_new_tokens: int) -> dict:
        """One greedy reply to `messages` + `image`, with its latency and token counts."""
        torch = self.torch
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(self.device)
        n_prompt = int(inputs["input_ids"].shape[-1])
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      temperature=None, top_p=None, top_k=None)
        if self.device == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        new = out[:, n_prompt:]
        return {"raw_reply": self.processor.batch_decode(new, skip_special_tokens=True)[0],
                "latency_ms": round(latency_ms, 1),
                "new_tokens": int(new.shape[-1]),
                "prompt_tokens": n_prompt,
                "truncated": int(new.shape[-1]) >= max_new_tokens}

    def plan(self, image, instruction: str) -> dict:
        gen = self._generate(sg.build_messages(instruction), image, self.max_new_tokens)
        return {**judge_reply(gen["raw_reply"], instruction), **gen}

    def judge(self, image, goal: str, max_new_tokens: int = JUDGE_MAX_NEW_TOKENS) -> dict:
        """Is `goal` achieved in `image`? The success judge's contract (reasoner/subgoals.py)."""
        gen = self._generate(sg.build_judge_messages(goal), image, max_new_tokens)
        return {**verdict_reply(gen["raw_reply"], goal), **gen}

    def vram(self) -> dict:
        torch = self.torch
        if self.device != "cuda":
            return {"measured": False, "device": "cpu"}
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        return {"measured": True, "device": torch.cuda.get_device_name(0),
                "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
                "device_used_gib": round((total - free) / 2**30, 3)}

    def describe(self) -> dict:
        return {"model": self.name, "model_dir": self.model_dir, "revision": self.revision,
                "device": self.device, "dtype": "bfloat16" if self.device == "cuda" else "float32",
                "attn": "sdpa", "max_new_tokens": self.max_new_tokens, "parameters_b": self.parameters_b,
                "load_seconds": self.load_seconds, "transformers": self.transformers,
                "torch": self.torch_version, "edge_budget": self.edge_budget}

    def close(self) -> dict:
        """Free the reasoner before the policy is driven; returns the peak VRAM it used."""
        import gc

        vram = self.vram()
        del self.model, self.processor
        gc.collect()
        if self.device == "cuda":
            self.torch.cuda.empty_cache()
        return vram


def edge_does_not_fit(record: dict, record_path: str | None, what: str = "reasoner") -> int:
    """Write the does-not-fit record (with its `edge` block), say so, return the exit code (3)."""
    eb, er = edge_module("edge_budget"), edge_module("edge_recorder")
    oom = record.get("oom") or {}
    if record_path:
        eb.write_record(record_path, {**record, "stage": what,
                                      "edge": er.edge_block(device=record.get("device_label") or "unknown",
                                                            budget=record)})
    print(f"EDGE_BUDGET_DOES_NOT_FIT: {what}: OOM during {oom.get('stage')} under the {record.get('cap_gib')} GiB "
          f"cap — fits_jetson_budget=false recorded" + (f" in {record_path}" if record_path else "")
          + "; the cap is not raised", file=sys.stderr)
    return eb.EXIT_DOES_NOT_FIT


def load_planner(model_dir: str, device: str, max_new_tokens: int, require_device: str | None = None,
                 exit_precondition: int = 2, edge_budget: bool = False,
                 edge_record: str | None = None) -> Planner:
    """The real planner or a SystemExit that says why not: no CUDA when it was
    required (1), weights not on NFS (precondition), or weights at another
    revision than the manifest pins (1). `device` is auto | cuda | cpu.

    `edge_budget`: the Jetson cap (groot/edge_budget.py, 12.5/32 of the device) is
    set BEFORE the load; one image per call is already batch 1. An OOM while
    loading is written to `edge_record` as fits_jetson_budget=false and exits 3;
    one while generating is the caller's to catch (`planner_oom`)."""
    import torch

    resolved = "cpu" if device == "cpu" else ("cuda" if torch.cuda.is_available() else "cpu")
    if require_device == "cuda" and resolved != "cuda":
        print("FAIL: --require-device cuda but no CUDA device is visible", file=sys.stderr)
        raise SystemExit(1)
    if not os.path.isfile(os.path.join(model_dir, "config.json")):
        print(f"BLOCKED: reasoner weights missing at {model_dir} (manifest entry cosmos-reason2-2b, "
              "GATED) — `HF_HUB_DISABLE_XET=1 make models.pull NAME=cosmos-reason2-2b`", file=sys.stderr)
        raise SystemExit(exit_precondition)
    budget = None
    if edge_budget:
        eb, er = edge_module("edge_budget"), edge_module("edge_recorder")
        try:
            budget = eb.apply(torch) if resolved == "cuda" else None
        except eb.EdgeBudgetError:
            budget = None
        if budget is None:
            print("FAIL: --edge-budget needs the reasoner on a CUDA device (the cap is a torch.cuda setting)",
                  file=sys.stderr)
            raise SystemExit(1)
        budget["device_label"] = er.detect_device(torch.cuda.get_device_name(0))
        print(f"reasoner: edge budget set_per_process_memory_fraction({eb.JETSON_BUDGET_GIB}/"
              f"{eb.REFERENCE_GIB:.0f}) = {budget['cap_gib']} GiB on {budget['device_label']}, before the load",
              flush=True)
    print(f"reasoner: loading {model_dir} on {resolved} ...", flush=True)
    try:
        planner = Planner(model_dir, resolved, max_new_tokens)
    except Exception as exc:  # noqa: BLE001
        if budget is not None and eb.is_oom(exc):
            raise SystemExit(edge_does_not_fit(eb.does_not_fit(budget, exc, "load"), edge_record))
        raise
    if budget is not None:
        planner.edge_budget = eb.fits(budget)
    if planner.revision and planner.revision != MODEL_REVISION:
        print(f"FAIL: receipt says revision {planner.revision[:12]}, manifest pins {MODEL_REVISION[:12]}",
              file=sys.stderr)
        raise SystemExit(1)
    print(f"reasoner: {planner.parameters_b}B params in {planner.load_seconds}s, "
          f"transformers {planner.transformers}", flush=True)
    return planner


def planner_oom(planner, exc: BaseException, stage: str = "generate") -> dict | None:
    """The does-not-fit record if `exc` is an OOM of a planner under the edge budget, else None."""
    budget = getattr(planner, "edge_budget", None) or {}
    if not budget.get("enabled"):
        return None
    eb = edge_module("edge_budget")
    if not eb.is_oom(exc):
        return None
    planner.edge_budget = eb.does_not_fit(budget, exc, stage)
    return planner.edge_budget


def plan_entries(planner, entries: list[dict], log=print) -> dict:
    """One plan per entry `{key, instruction, start_frame, ...}`: `{key: {**entry, **plan}}`.

    `planner` is anything with `plan(PIL image, instruction) -> dict` (the real
    `Planner`, or a fake). An entry marked `blank` (the sim gave no start frame)
    is not planned: there is nothing to show the reasoner, so its plan is
    recorded invalid with the reason and the subgoal arm falls back to flat.
    """
    from PIL import Image

    plans = {}
    for e in entries:
        if e.get("blank") or not e.get("start_frame"):
            plans[e["key"]] = {**e, "subgoals": [], "n_subgoals": 0, "valid": False, "raw_reply": None,
                               "checks": [{"name": "start_frame", "ok": False,
                                           "detail": "no start frame was rendered for this episode"}],
                               "latency_ms": None}
            log(f"  plan {e['key']}: SKIPPED, no start frame")
            continue
        image = Image.open(e["start_frame"]).convert("RGB")
        p = planner.plan(image, e["instruction"])
        plans[e["key"]] = {**e, **p}
        failed = [c["name"] for c in p["checks"] if not c["ok"]]
        log(f"  plan {e['key']}: {p['n_subgoals']} subgoals, {p['latency_ms']:.0f} ms"
            + (f"  FAILED {failed}" if failed else ""))
        for i, s in enumerate(p["subgoals"], 1):
            log(f"        {i}. {s}")
    return plans


def plans_document(plans: dict, reasoner: dict, **extra) -> dict:
    """The `plans.json` document: the caller's run description, the reasoner block, the plans."""
    latencies = [p["latency_ms"] for p in plans.values() if p.get("latency_ms") is not None]
    return {**extra,
            "reasoner": reasoner,
            "plans": plans,
            "n_plans": len(plans),
            "n_valid": sum(1 for p in plans.values() if p.get("valid")),
            "reasoner_latency_ms": round(statistics.median(latencies), 1) if latencies else None,
            "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


def write_plans(path: str, doc: dict, log=print) -> None:
    with open(path, "w") as fh:
        json.dump(doc, fh, indent=2)
        fh.write("\n")
    vram = (doc.get("reasoner") or {}).get("vram") or {}
    log(f"\nplans: {doc['n_valid']}/{doc['n_plans']} valid, median reasoner latency "
        f"{doc['reasoner_latency_ms']} ms, reasoner peak VRAM {vram.get('peak_allocated_gib')} GiB -> {path}")
