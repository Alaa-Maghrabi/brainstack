#!/usr/bin/env python3
"""System 2 under the edge budget: the success JUDGE and the RE-PLAN call of
Cosmos-Reason2-2B, timed one call at a time on saved frames (MILESTONES.md E0(b')).

The two calls are the contracts of reasoner/subgoals.py, asked through
subgoal_plan.Planner exactly as the M5 loop asks them (bf16, sdpa, greedy):

    judge    goal + frame         -> {"achieved": bool, "remaining": str}   (96 new tokens max)
    re-plan  instruction + frame  -> JSON list of 2..8 subgoals             (512 new tokens max)

Frames come from a finished `make reasoner.recover` run. That run saved the start
frames only, so the frame of every judge call is cut back out of the episode's
mp4: a judge call at step S saw the observation after S env steps, which is video
frame S-1; the agentview image is the left 256x256 of the composed frame. The
frames therefore went through h264 once (the v1 judge saw the raw render) — the
per-frame agreement with the v1 verdict is reported so that difference is visible.

GROUND TRUTH of the confusion matrix: `info_success` of the v1 record at that
step, i.e. LIBERO's own `check_success()` predicate on the simulator state
(info["success"]), never a human label and never the model. Mid-episode calls
were made only while it was false, so every positive is the last frame of a
successful episode. Known weakness: LIBERO's predicate fires on contact, while
the object can still be in the gripper.

Subcommands (frames / measure / coresident run in brainstack-groot, the others
are stdlib and run on the host):

    frames      SOURCE -> OUTPUT/frames/*.png + frames.json   (no GPU)
    measure     the capped planner alone on the GPU: every judge frame, then the
                re-plan frames -> results.json (one row per call) + summary.json
    coresident  the capped judge next to a resident GR00T server -> coresidency/judge.json
    report      coresidency/{judge.json, serve_check*.json, nvidia_smi.log} -> coresidency.json
    track-args  --metric=/--tag=/--param= lines for scripts/track.sh log

The memory cap (groot/edge_budget.py, 12.5/32 of the device) is set in THIS
process before the load, and probed after the run: an allocation that would
cross the cap must OOM while the device still has that much free (`cap_probe`).

Numbers measured on the 5090 are device=rtx5090 desktop references, never edge
latency. Co-residency here is informative only: the E4 gate is Jetson-only.

Exit codes: 0 ok · 1 failed · 2 precondition · 3 does not fit the Jetson budget.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

DEFAULT_SOURCE = "/checkpoints/reasoner/recover/t_705a9e7b/checkpoint-20000"
DEFAULT_OUTPUT = "/checkpoints/edge/e0/reasoner-teacher-5090"
DEFAULT_MODEL = "/models/cosmos-reason2-2b"
AGENTVIEW_PX = 256          # left AGENTVIEW_PX x AGENTVIEW_PX of a composed video frame
BUDGET_GIB = 12.5           # the Jetson budget the pair is compared with
GATE, ROW = "E0", "teacher-s2"
GROUND_TRUTH = ("info_success of the source run at that step = LIBERO check_success() on the simulator "
                "state (info['success']); positives are the last frames of successful episodes")
GIB = float(2**30)


# --------------------------------------------------------------------------- #
# frames: which calls, which video frame
# --------------------------------------------------------------------------- #
def frame_key(stem: str, step: int) -> str:
    return f"{stem}_step{int(step):03d}"


def collect_calls(episodes: list[dict]) -> list[dict]:
    """One row per judge call of the source run's episode records (`_stem` = file stem).

    A call at step S saw the observation after S env steps = video frame S-1.
    """
    rows = []
    for e in episodes:
        judge = e.get("judge") or {}
        if not judge.get("enabled"):
            continue
        replan_steps = {int(r["step"]): r for r in e.get("replans") or []}
        for c in judge.get("calls") or []:
            step = int(c["step"])
            if step < 1:
                continue  # the start frame is not in the video
            rp = replan_steps.get(step)
            rows.append({
                "key": frame_key(e["_stem"], step),
                "episode": e["_stem"],
                "arm": e.get("arm"),
                "task_id": e.get("task_id"),
                "instruction": e["instruction"],
                "step": step,
                "frame_index": step - 1,
                "video": e.get("video"),
                "final": "episode_end" in (c.get("reasons") or []),
                "after_injection": bool(c.get("after_injection")),
                "info_success": bool(c["info_success"]),
                "v1": {"valid": bool(c.get("valid")), "achieved": c.get("achieved"),
                       "latency_ms": c.get("latency_ms")},
                "v1_replan": rp is not None,
                "v1_replan_latency_ms": rp.get("latency_ms") if rp else None,
            })
    rows.sort(key=lambda r: r["key"])
    return rows


def spread(rows: list[dict], n: int) -> list[dict]:
    """`n` rows evenly spaced over `rows` (all of them when there are fewer)."""
    if n <= 0:
        return []
    if len(rows) <= n:
        return list(rows)
    return [rows[(i * len(rows)) // n] for i in range(n)]


def select_replan(rows: list[dict], n: int) -> list[dict]:
    """The frames the source run re-planned from, topped up to `n` with evenly spaced
    not-achieved frames (a re-plan is only ever asked for on a not-achieved frame)."""
    first = [r for r in rows if r["v1_replan"]]
    rest = [r for r in rows if not r["v1_replan"] and not r["info_success"]]
    return first + spread(rest, max(n - len(first), 0))


def select_coresident(rows: list[dict], n: int) -> list[dict]:
    """Every success frame plus evenly spaced others, `n` in total."""
    pos = [r for r in rows if r["info_success"]]
    neg = [r for r in rows if not r["info_success"]]
    return sorted(pos + spread(neg, max(n - len(pos), 0)), key=lambda r: r["key"])


def read_episodes(source: str) -> list[dict]:
    out = []
    for p in sorted(glob.glob(os.path.join(source, "episodes", "*.json"))):
        with open(p) as fh:
            e = json.load(fh)
        e["_stem"] = os.path.basename(p)[:-5]
        out.append(e)
    return out


def extract_frames(source: str, rows: list[dict], frames_dir: str, log=print) -> None:
    """Cut the agentview image of every row out of its episode video -> `<frames_dir>/<key>.png`."""
    import av
    from PIL import Image

    os.makedirs(frames_dir, exist_ok=True)
    by_video: dict[str, dict[int, str]] = {}
    for r in rows:
        if not r.get("video"):
            raise SystemExit(f"FAIL: {r['episode']} has no video in the source run (was it run with --no-video?)")
        by_video.setdefault(r["video"], {})[r["frame_index"]] = r["key"]
    for n, (video, wanted) in enumerate(sorted(by_video.items()), 1):
        left = dict(wanted)
        with av.open(os.path.join(source, video)) as container:
            for i, frame in enumerate(container.decode(video=0)):
                key = left.pop(i, None)
                if key is not None:
                    img = frame.to_ndarray(format="rgb24")[:AGENTVIEW_PX, :AGENTVIEW_PX]
                    if img.shape[:2] != (AGENTVIEW_PX, AGENTVIEW_PX):
                        raise SystemExit(f"FAIL: {video} frame {i} is {img.shape}, no {AGENTVIEW_PX}px agentview")
                    Image.fromarray(img).save(os.path.join(frames_dir, key + ".png"))
                if not left:
                    break
        if left:
            raise SystemExit(f"FAIL: {video} ends before frames {sorted(left)} (keys {sorted(left.values())})")
        if n % 20 == 0 or n == len(by_video):
            log(f"  frames: {n}/{len(by_video)} videos", flush=True)


def cmd_frames(args) -> int:
    if not os.path.isdir(os.path.join(args.source, "episodes")):
        print(f"BLOCKED: no episodes/ under {args.source} (a finished `make reasoner.recover` run)", file=sys.stderr)
        return 2
    rows = collect_calls(read_episodes(args.source))
    if not rows:
        print(f"BLOCKED: {args.source} has no judge calls (arms judge_replan / judge_control)", file=sys.stderr)
        return 2
    frames_dir = os.path.join(args.output, "frames")
    extract_frames(args.source, rows, frames_dir)
    for r in rows:
        r["png"] = os.path.join("frames", r["key"] + ".png")
    replan = select_replan(rows, args.replan_calls)
    doc = {"source": args.source, "ground_truth": GROUND_TRUTH,
           "frame_rule": "judge call at step S = video frame S-1, agentview = left 256x256 (h264-decoded)",
           "n_judge": len(rows), "n_success_frames": sum(1 for r in rows if r["info_success"]),
           "n_replan": len(replan), "n_replan_from_source_run": sum(1 for r in replan if r["v1_replan"]),
           "judge": rows, "replan": [r["key"] for r in replan],
           "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    write_json(os.path.join(args.output, "frames.json"), doc)
    print(f"frames: {doc['n_judge']} judge frames ({doc['n_success_frames']} success), {doc['n_replan']} re-plan "
          f"frames ({doc['n_replan_from_source_run']} from the source run's re-plans) -> {args.output}/frames.json")
    print("FRAMES_OK")
    return 0


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
def percentile(values, q: float) -> float:
    """Linear-interpolated percentile (the rule of groot/edge_recorder.py)."""
    xs = sorted(float(v) for v in values)
    if not xs:
        raise ValueError("percentile of an empty series")
    pos = (len(xs) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def latency_stats(values) -> dict:
    v = [float(x) for x in values]
    if not v:
        return {"count": 0, "p50_ms": None, "p99_ms": None, "mean_ms": None, "min_ms": None, "max_ms": None}
    return {"count": len(v), "p50_ms": round(percentile(v, 50), 1), "p99_ms": round(percentile(v, 99), 1),
            "mean_ms": round(sum(v) / len(v), 1), "min_ms": round(min(v), 1), "max_ms": round(max(v), 1)}


def tokens_per_s(calls: list[dict]) -> float | None:
    """Generated tokens per second of generate() wall time, over all calls (prompt prefill and
    the vision tower are inside that time: an end-to-end rate, not a pure decode rate)."""
    secs = sum(c["generate_ms"] for c in calls) / 1000.0
    return round(sum(c["new_tokens"] for c in calls) / secs, 1) if secs > 0 else None


def confusion(calls: list[dict]) -> dict:
    """Judge verdict (positive = achieved) against `info_success`. Invalid replies are counted
    apart: they are no verdict (reasoner/subgoals.py), so they are in neither row."""
    valid = [c for c in calls if c.get("valid")]
    tp = sum(1 for c in valid if c["achieved"] and c["info_success"])
    fp = sum(1 for c in valid if c["achieved"] and not c["info_success"])
    tn = sum(1 for c in valid if not c["achieved"] and not c["info_success"])
    fn = sum(1 for c in valid if not c["achieved"] and c["info_success"])
    n = len(valid)

    def rate(a, b):
        return round(a / b, 4) if b else None

    return {"calls": len(calls), "valid": n, "invalid": len(calls) - n,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "positives": tp + fn, "negatives": tn + fp,
            "accuracy": rate(tp + tn, n), "recall": rate(tp, tp + fn), "precision": rate(tp, tp + fp),
            "specificity": rate(tn, tn + fp),
            "always_no_accuracy": rate(tn + fp, n),
            "ground_truth": GROUND_TRUTH}


def v1_agreement(calls: list[dict]) -> dict:
    """How often this run's verdict equals the source run's verdict on the same frame."""
    both = [c for c in calls if c.get("valid") and (c.get("v1") or {}).get("valid")]
    same = sum(1 for c in both if bool(c["achieved"]) == bool(c["v1"]["achieved"]))
    return {"compared": len(both), "same": same, "differ": len(both) - same,
            "differ_keys": [c["key"] for c in both if bool(c["achieved"]) != bool(c["v1"]["achieved"])][:50]}


def merge_power(*summaries: dict) -> dict:
    """One power summary over several sampler summaries that carry their `samples_w`."""
    s = [w for p in summaries for w in (p or {}).get("samples_w") or []]
    if not s:
        return {"measured": False, "source": "nvidia-smi", "samples": 0}
    return {"measured": True, "source": "nvidia-smi", "scope": "whole GPU, all processes", "samples": len(s),
            "mean_w": round(sum(s) / len(s), 2), "max_w": round(max(s), 2), "min_w": round(min(s), 2)}


def write_json(path: str, doc: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(doc, fh, indent=1)
        fh.write("\n")
    os.replace(tmp, path)


# --------------------------------------------------------------------------- #
# the capped planner
# --------------------------------------------------------------------------- #
def cap_probe(torch, budget: dict, eb) -> dict:
    """Does the cap bite? Ask for one block that would end 1 GiB past the cap. It must OOM
    while the DEVICE still has that much free — then it was the cap that refused it."""
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    cap = int(eb.FRACTION * total)
    allocated = int(torch.cuda.memory_allocated())
    want = cap - allocated + 2**30
    out = {"cap_gib": round(cap / GIB, 3), "allocated_gib": round(allocated / GIB, 3),
           "requested_gib": round(want / GIB, 3), "device_free_gib": round(free / GIB, 3),
           "would_reach_gib": round((allocated + want) / GIB, 3), "enabled": bool(budget.get("enabled"))}
    try:
        block = torch.empty(want, dtype=torch.uint8, device="cuda")
        del block
        out["oom"] = False
    except Exception as exc:  # noqa: BLE001
        if not eb.is_oom(exc):
            raise
        out["oom"] = True
        out["message"] = str(exc)[:200]
    torch.cuda.empty_cache()
    out["device_had_room"] = free > want
    out["cap_binds"] = bool(out["oom"] and out["device_had_room"])
    return out


def timed_call(planner, kind: str, image_path: str, text: str, judge_max_new_tokens: int) -> dict:
    """One judge or plan call: `call_ms` = image decode + preprocessing + generate (what a loop
    waits for), `generate_ms` = model.generate alone (the Planner's own `latency_ms`)."""
    from PIL import Image

    t0 = time.perf_counter()
    image = Image.open(image_path).convert("RGB")
    out = planner.judge(image, text, judge_max_new_tokens) if kind == "judge" else planner.plan(image, text)
    call_ms = (time.perf_counter() - t0) * 1000.0
    row = {"call_ms": round(call_ms, 1), "generate_ms": out["latency_ms"], "new_tokens": out["new_tokens"],
           "prompt_tokens": out["prompt_tokens"], "truncated": out["truncated"], "valid": bool(out["valid"]),
           "raw_reply": out["raw_reply"]}
    if kind == "judge":
        row.update({"achieved": out["achieved"], "remaining": out["remaining"]})
    else:
        row.update({"subgoals": out["subgoals"], "n_subgoals": out["n_subgoals"],
                    "failed_checks": [c["name"] for c in out["checks"] if not c["ok"]]})
    return row


def load_capped(args):
    """(planner, sp, eb, er, torch) with the Jetson cap set before the load. Exits 3 on a load-time OOM."""
    import torch

    import subgoal_plan as sp

    eb, er = sp.edge_module("edge_budget"), sp.edge_module("edge_recorder")
    eb.check_precision(args.precision)
    planner = sp.load_planner(args.model_dir, "cuda", args.max_new_tokens, require_device="cuda",
                              edge_budget=True, edge_record=os.path.join(args.record_dir, "edge_budget_reasoner.json"))
    if not planner.edge_budget.get("enabled"):
        print("FAIL: the planner came back without the edge budget", file=sys.stderr)
        raise SystemExit(1)
    return planner, sp, eb, er, torch


class _Sampler:
    """NvidiaSmiPowerSampler whose summary keeps the raw samples (to merge phases)."""

    def __init__(self, er) -> None:
        self.s = er.NvidiaSmiPowerSampler().start()

    def stop(self) -> dict:
        out = self.s.stop()
        out["samples_w"] = list(self.s.samples)
        return out


def run_calls(planner, sp, kind: str, rows: list[dict], frames_root: str, judge_max_new_tokens: int,
              every: int = 100, log=print, on_call=None) -> list[dict]:
    """Time `kind` on every row, one at a time. An OOM under the cap raises DoesNotFit-like SystemExit(3)
    through the caller: here it is re-raised with the budget record attached."""
    out = []
    for i, r in enumerate(rows, 1):
        try:
            c = timed_call(planner, kind, os.path.join(frames_root, r["png"]), r["instruction"], judge_max_new_tokens)
        except Exception as exc:  # noqa: BLE001
            record = sp.planner_oom(planner, exc, stage=f"{kind} call {i}")
            if record is None:
                raise
            raise _DoesNotFit(record) from exc
        c = {"key": r["key"], "kind": kind, "task_id": r["task_id"], "arm": r["arm"], "step": r["step"],
             "final": r["final"], "info_success": r["info_success"], "v1": r["v1"], **c}
        out.append(c)
        if on_call is not None:
            on_call(c)
        if i % every == 0 or i == len(rows):
            log(f"  {kind}: {i}/{len(rows)}  last {c['call_ms']:.0f} ms, {c['new_tokens']} tokens", flush=True)
    return out


class _DoesNotFit(Exception):
    def __init__(self, record: dict) -> None:
        super().__init__("does not fit")
        self.record = record


def phase_block(calls: list[dict], vram_peak_gib: float, power: dict) -> dict:
    return {"calls": len(calls),
            "latency": latency_stats(c["call_ms"] for c in calls),
            "generate_latency": latency_stats(c["generate_ms"] for c in calls),
            "tokens_per_s": tokens_per_s(calls),
            "new_tokens_mean": round(sum(c["new_tokens"] for c in calls) / len(calls), 1) if calls else None,
            "prompt_tokens_mean": round(sum(c["prompt_tokens"] for c in calls) / len(calls), 1) if calls else None,
            "truncated": sum(1 for c in calls if c["truncated"]),
            "valid": sum(1 for c in calls if c["valid"]),
            "invalid": sum(1 for c in calls if not c["valid"]),
            "vram_peak_gib": vram_peak_gib,
            "power": {k: v for k, v in power.items() if k != "samples_w"}}


def tracking(summary: dict) -> dict:
    """Flat metrics / tags / params of the tracked run."""
    edge = summary["edge"]
    m = dict(edge["tracking"]["metrics"])
    for kind in ("judge", "replan"):
        b = summary.get(kind)
        if not b:
            continue
        m.update({f"{kind}_latency_ms_p50": b["latency"]["p50_ms"], f"{kind}_latency_ms_p99": b["latency"]["p99_ms"],
                  f"{kind}_generate_ms_p50": b["generate_latency"]["p50_ms"],
                  f"{kind}_generate_ms_p99": b["generate_latency"]["p99_ms"],
                  f"{kind}_tokens_per_s": b["tokens_per_s"], f"{kind}_calls": b["calls"],
                  f"{kind}_invalid": b["invalid"], f"{kind}_new_tokens_mean": b["new_tokens_mean"],
                  f"vram_peak_gib_{kind}": b["vram_peak_gib"]})
        if b["power"].get("measured"):
            m[f"power_w_{kind}"] = b["power"]["mean_w"]
    cm = (summary.get("judge") or {}).get("confusion")
    if cm:
        m.update({"judge_tp": cm["tp"], "judge_fp": cm["fp"], "judge_tn": cm["tn"], "judge_fn": cm["fn"],
                  "judge_accuracy": cm["accuracy"], "judge_recall": cm["recall"],
                  "judge_always_no_accuracy": cm["always_no_accuracy"]})
    probe = summary.get("cap_probe") or {}
    if "cap_binds" in probe:
        m["edge_cap_binds"] = 1.0 if probe["cap_binds"] else 0.0
    co = summary.get("coresidency") or {}
    for k in ("pair_torch_peak_gib", "pair_process_gib", "gpu_used_max_gib"):
        if co.get(k) is not None:
            m[f"coresident_{k}"] = co[k]
    if co.get("fits_budget") is not None:
        m["coresident_fits_budget"] = 1.0 if co["fits_budget"] else 0.0
    tags = {**edge["tracking"]["tags"], "gate": summary["gate"], "row": summary["row"],
            "precision": summary["precision"]}
    params = {"model": summary["reasoner"]["model"], "revision": (summary["reasoner"].get("revision") or "")[:12],
              "frames_source": summary["source"], "batch_size": 1, "decoding": "greedy",
              "judge_max_new_tokens": summary["judge_max_new_tokens"],
              "replan_max_new_tokens": summary["reasoner"]["max_new_tokens"],
              "ground_truth": "libero_check_success"}
    return {"metrics": {k: v for k, v in m.items() if v is not None}, "tags": tags, "params": params}


def cmd_measure(args) -> int:
    manifest_path = os.path.join(args.output, "frames.json")
    if not os.path.isfile(manifest_path):
        print(f"BLOCKED: {manifest_path} missing — run the `frames` subcommand first", file=sys.stderr)
        return 2
    with open(manifest_path) as fh:
        manifest = json.load(fh)
    judge_rows = manifest["judge"]
    if args.limit:
        judge_rows = select_coresident(judge_rows, args.limit)
    by_key = {r["key"]: r for r in manifest["judge"]}
    replan_rows = [by_key[k] for k in manifest["replan"]]
    if args.limit:
        replan_rows = replan_rows[:max(args.limit // 4, 1)]
    args.record_dir = args.output
    planner, sp, eb, er, torch = load_capped(args)
    device = er.detect_device(torch.cuda.get_device_name(0))
    print(f"measure: {len(judge_rows)} judge + {len(replan_rows)} re-plan calls, batch 1, device={device}, "
          f"cap {planner.edge_budget['cap_gib']} GiB", flush=True)
    base = {"gate": GATE, "row": ROW, "device": device, "precision": args.precision, "source": manifest["source"],
            "frames_json": manifest_path, "judge_max_new_tokens": args.judge_max_new_tokens,
            "warmup_calls": args.warmup, "batch_size": 1,
            "harness": "reasoner/edge_s2.py measure: subgoal_plan.Planner.judge / .plan on saved frames, "
                       "one call at a time, no policy server on the GPU"}
    t_start = time.time()
    try:
        for r in judge_rows[:args.warmup]:
            timed_call(planner, "judge", os.path.join(args.output, r["png"]), r["instruction"],
                       args.judge_max_new_tokens)
        if replan_rows and args.warmup:
            timed_call(planner, "replan", os.path.join(args.output, replan_rows[0]["png"]),
                       replan_rows[0]["instruction"], args.judge_max_new_tokens)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        sampler = _Sampler(er)
        judge_calls = run_calls(planner, sp, "judge", judge_rows, args.output, args.judge_max_new_tokens)
        judge_power = sampler.stop()
        judge_peak = round(torch.cuda.max_memory_allocated() / GIB, 3)
        torch.cuda.reset_peak_memory_stats()
        sampler = _Sampler(er)
        replan_calls = run_calls(planner, sp, "replan", replan_rows, args.output, args.judge_max_new_tokens, every=50)
        replan_power = sampler.stop()
        replan_peak = round(torch.cuda.max_memory_allocated() / GIB, 3)
    except _DoesNotFit as exc:
        doc = {**base, "fits_jetson_budget": False, "reasoner": planner.describe(),
               "edge": er.edge_block(device=device, budget=exc.record)}
        doc["tracking"] = {"metrics": doc["edge"]["tracking"]["metrics"],
                           "tags": {**doc["edge"]["tracking"]["tags"], "gate": GATE, "row": ROW,
                                    "precision": args.precision}, "params": {"outcome": "does_not_fit"}}
        write_json(os.path.join(args.output, "summary.json"), doc)
        print(f"EDGE_BUDGET_DOES_NOT_FIT: OOM during {exc.record['oom']['stage']} under the "
              f"{exc.record['cap_gib']} GiB cap — recorded, the cap is not raised", file=sys.stderr)
        return eb.EXIT_DOES_NOT_FIT
    vram = planner.vram()
    probe = cap_probe(torch, planner.edge_budget, eb)
    power = merge_power(judge_power, replan_power)
    peak = max(judge_peak, replan_peak)
    for c in judge_calls + replan_calls:
        c["device"], c["latency_kind"] = device, "measured"
    judge = phase_block(judge_calls, judge_peak, judge_power)
    judge["confusion"] = confusion(judge_calls)
    judge["confusion_final_frames"] = confusion([c for c in judge_calls if c["final"]])
    judge["agreement_with_source_run"] = v1_agreement(judge_calls)
    judge["per_task"] = {str(t): {k: v for k, v in confusion([c for c in judge_calls if c["task_id"] == t]).items()
                                  if k in ("tp", "fp", "tn", "fn", "invalid")}
                         for t in sorted({c["task_id"] for c in judge_calls})}
    replan = phase_block(replan_calls, replan_peak, replan_power)
    replan["n_subgoals_mean"] = (round(sum(c["n_subgoals"] for c in replan_calls) / len(replan_calls), 2)
                                 if replan_calls else None)
    replan["from_source_run_replans"] = sum(1 for c in replan_calls if by_key[c["key"]]["v1_replan"])
    summary = {**base,
               "fits_jetson_budget": True,
               "reasoner": planner.describe(),
               "judge": judge, "replan": replan,
               "vram": {**vram, "peak_allocated_gib": peak, "judge_peak_gib": judge_peak,
                        "replan_peak_gib": replan_peak},
               "cap_probe": probe,
               "measure_seconds": round(time.time() - t_start, 1),
               "edge": er.edge_block(device=device, vram_peak_gib=peak, power=power, budget=planner.edge_budget,
                                     note="judge/re-plan latencies are in the judge and replan blocks "
                                          "(ms per call, batch 1)"),
               "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    summary["tracking"] = tracking(summary)
    write_json(os.path.join(args.output, "results.json"),
               {"gate": GATE, "row": ROW, "device": device, "latency_kind": "measured",
                "is_edge_latency": summary["edge"]["is_edge_latency"], "ground_truth": GROUND_TRUTH,
                "fields": "call_ms = image decode + preprocessing + generate; generate_ms = model.generate only",
                "judge": judge_calls, "replan": replan_calls, "written_at": summary["written_at"]})
    write_json(os.path.join(args.output, "summary.json"), summary)
    print_summary(summary)
    if not probe["cap_binds"]:
        print("FAIL: the cap probe did NOT hit the cap (see cap_probe in summary.json) — the numbers above were "
              "not taken under an enforced budget", file=sys.stderr)
        return 1
    print("MEASURE_OK")
    return 0


def print_summary(s: dict) -> None:
    j, r, cm = s["judge"], s["replan"], s["judge"]["confusion"]
    print(f"\njudge:   {j['calls']} calls, p50 {j['latency']['p50_ms']} / p99 {j['latency']['p99_ms']} ms per call "
          f"(generate {j['generate_latency']['p50_ms']} / {j['generate_latency']['p99_ms']}), "
          f"{j['tokens_per_s']} tokens/s, {j['new_tokens_mean']} new tokens, VRAM peak {j['vram_peak_gib']} GiB, "
          f"power {j['power'].get('mean_w')} W over {j['power'].get('samples')} samples")
    print(f"re-plan: {r['calls']} calls, p50 {r['latency']['p50_ms']} / p99 {r['latency']['p99_ms']} ms per call "
          f"(generate {r['generate_latency']['p50_ms']} / {r['generate_latency']['p99_ms']}), "
          f"{r['tokens_per_s']} tokens/s, {r['new_tokens_mean']} new tokens, {r['valid']}/{r['calls']} valid plans, "
          f"VRAM peak {r['vram_peak_gib']} GiB, power {r['power'].get('mean_w')} W over "
          f"{r['power'].get('samples')} samples")
    print(f"confusion (positive = achieved, truth = LIBERO check_success): TP {cm['tp']}  FP {cm['fp']}  "
          f"TN {cm['tn']}  FN {cm['fn']}  invalid {cm['invalid']}  — accuracy {cm['accuracy']} "
          f"(always-no {cm['always_no_accuracy']}), recall {cm['recall']}")
    a = j["agreement_with_source_run"]
    print(f"vs source run verdicts on the same frames: {a['same']}/{a['compared']} equal")
    p = s["cap_probe"]
    print(f"cap: {p['cap_gib']} GiB; probe asked for {p['requested_gib']} GiB with {p['device_free_gib']} GiB free "
          f"on the device -> OOM {p['oom']} -> cap_binds {p['cap_binds']}")
    e = s["edge"]
    print(f"edge: device={e['device']} latency_kind={e['latency_kind']} is_edge_latency="
          f"{str(e['is_edge_latency']).lower()} fits_jetson_budget {e['fits_jetson_budget']} "
          f"vram_peak_gib {s['vram']['peak_allocated_gib']}")


# --------------------------------------------------------------------------- #
# co-residency: the capped judge next to a resident policy server
# --------------------------------------------------------------------------- #
def smi_memory() -> dict:
    """Whole-GPU memory and per-process compute memory as THIS namespace's nvidia-smi sees them (MiB)."""
    def q(*a):
        try:
            return subprocess.run(["nvidia-smi", *a, "--format=csv,noheader,nounits"], capture_output=True,
                                  text=True, timeout=10, check=False).stdout.strip()
        except Exception:  # noqa: BLE001
            return ""
    return {"gpu": q("--query-gpu=memory.used,memory.total"),
            "apps": q("--query-compute-apps=pid,process_name,used_memory")}


def cmd_coresident(args) -> int:
    with open(os.path.join(args.output, "frames.json")) as fh:
        manifest = json.load(fh)
    rows = select_coresident(manifest["judge"], args.calls)
    co_dir = os.path.join(args.output, "coresidency")
    os.makedirs(co_dir, exist_ok=True)
    args.record_dir = co_dir
    import torch

    free0, total = torch.cuda.mem_get_info()
    before = {"device_used_gib": round((total - free0) / GIB, 3), "nvidia_smi": smi_memory()}
    planner, sp, eb, er, torch = load_capped(args)
    with open(os.path.join(co_dir, "judge_loaded"), "w") as fh:
        fh.write(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
    print(f"coresident: judge loaded next to the server (device used before the load {before['device_used_gib']} "
          f"GiB); {len(rows)} judge calls", flush=True)
    used = []

    def on_call(_c):
        free, _total = torch.cuda.mem_get_info()
        used.append((total - free) / GIB)

    torch.cuda.reset_peak_memory_stats()
    sampler = _Sampler(er)
    try:
        calls = run_calls(planner, sp, "judge", rows, args.output, args.judge_max_new_tokens, every=50,
                          on_call=on_call)
    except _DoesNotFit as exc:
        write_json(os.path.join(co_dir, "judge.json"), {"fits_jetson_budget": False, "edge_budget": exc.record})
        return eb.EXIT_DOES_NOT_FIT
    power = sampler.stop()
    doc = {"device": er.detect_device(torch.cuda.get_device_name(0)), "latency_kind": "measured",
           "calls": len(calls), "latency": latency_stats(c["call_ms"] for c in calls),
           "generate_latency": latency_stats(c["generate_ms"] for c in calls),
           "tokens_per_s": tokens_per_s(calls), "confusion": confusion(calls),
           "vram": planner.vram(), "device_total_gib": round(total / GIB, 3),
           "device_used_before_load_gib": before["device_used_gib"],
           "device_used_max_gib": round(max(used), 3) if used else None,
           "nvidia_smi_before_load": before["nvidia_smi"], "nvidia_smi_after_calls": smi_memory(),
           "power": {k: v for k, v in power.items() if k != "samples_w"},
           "edge_budget": planner.edge_budget, "cap_probe": cap_probe(torch, planner.edge_budget, eb),
           "note": "latencies here are with the policy server resident (and answering a serve check for part "
                   "of the time): contended, informative only",
           "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    write_json(os.path.join(co_dir, "judge.json"), doc)
    print(f"coresident: judge p50 {doc['latency']['p50_ms']} / p99 {doc['latency']['p99_ms']} ms, torch peak "
          f"{doc['vram'].get('peak_allocated_gib')} GiB, device used max {doc['device_used_max_gib']} GiB")
    print("CORESIDENT_OK")
    return 0


def parse_smi_log(text: str) -> dict:
    """Lines `<epoch> <label> gpu <used>, <total>` and `<epoch> <label> app <pid>, <name>, <used>` (MiB)
    -> per label: max GPU used, per-pid max, sample count."""
    out: dict[str, dict] = {}
    for line in text.splitlines():
        parts = line.split(None, 3)
        if len(parts) < 4 or parts[2] not in ("gpu", "app"):
            continue
        label, kind = parts[1], parts[2]
        cells = [c.strip() for c in parts[3].split(",")]
        b = out.setdefault(label, {"gpu_used_mib_max": None, "gpu_total_mib": None, "samples": 0, "apps": {}})
        try:
            if kind == "gpu":
                used, total = float(cells[0]), float(cells[1])
                b["gpu_used_mib_max"] = max(b["gpu_used_mib_max"] or 0.0, used)
                b["gpu_total_mib"] = total
                b["samples"] += 1
            else:
                pid, name, mem = cells[0], cells[1], float(cells[-1])
                app = b["apps"].setdefault(pid, {"name": name, "used_mib_max": 0.0})
                app["used_mib_max"] = max(app["used_mib_max"], mem)
        except (ValueError, IndexError):
            continue
    return out


def coresidency_report(smi: dict, serve_check: dict | None, judge: dict | None, budget_gib: float = BUDGET_GIB) -> dict:
    """The co-residency datum from the host nvidia-smi log (labels baseline / server_only /
    coresident), the server's own VRAM record and the judge's."""
    def gib(mib):
        return round(mib / 1024.0, 3) if mib is not None else None

    base, alone, both = (smi.get(k) or {} for k in ("baseline", "server_only", "coresident"))
    base_pids = set((base.get("apps") or {}))
    server_pids = set((alone.get("apps") or {})) - base_pids
    procs = {}
    for pid, app in (both.get("apps") or {}).items():
        role = "other" if pid in base_pids else ("policy_server" if pid in server_pids else "judge")
        procs[pid] = {"role": role, "name": app["name"], "used_gib": gib(app["used_mib_max"])}
    by_role = {}
    for p in procs.values():
        by_role[p["role"]] = round(by_role.get(p["role"], 0.0) + p["used_gib"], 3)
    pair_process = (round(by_role["policy_server"] + by_role["judge"], 3)
                    if "policy_server" in by_role and "judge" in by_role else None)
    policy_peak = ((serve_check or {}).get("vram") or {}).get("peak_allocated_gib")
    judge_peak = ((judge or {}).get("vram") or {}).get("peak_allocated_gib")
    pair_torch = round(policy_peak + judge_peak, 3) if policy_peak is not None and judge_peak is not None else None
    used_max, used_base = gib(both.get("gpu_used_mib_max")), gib(base.get("gpu_used_mib_max"))
    pair_delta = round(used_max - used_base, 3) if used_max is not None and used_base is not None else None
    # The real footprint is what the processes hold on the card (CUDA contexts and allocator
    # caches included); the torch peaks are the lower bound the per-process cap counts.
    decisive = pair_process if pair_process is not None else pair_delta
    return {
        "informative_only": True,
        "note": "desktop co-residency on the rtx5090: each process is capped alone (12.5/32 of the card), the "
                "pair is NOT capped. The E4 gate is Jetson-only; this is not a gate result",
        "budget_gib": budget_gib,
        "policy_torch_peak_gib": policy_peak, "judge_torch_peak_gib": judge_peak,
        "pair_torch_peak_gib": pair_torch,
        "fits_budget_torch": (pair_torch <= budget_gib) if pair_torch is not None else None,
        "gpu_total_gib": gib(both.get("gpu_total_mib")),
        "gpu_used_baseline_gib": used_base, "gpu_used_server_only_gib": gib(alone.get("gpu_used_mib_max")),
        "gpu_used_max_gib": used_max, "pair_gpu_used_delta_gib": pair_delta,
        "processes": procs, "per_role_gib": by_role, "pair_process_gib": pair_process,
        "fits_budget_process": (pair_process <= budget_gib) if pair_process is not None else None,
        "fits_budget": (decisive <= budget_gib) if decisive is not None else None,
        "fits_budget_basis": ("nvidia-smi per-process memory of the two processes" if pair_process is not None
                              else "nvidia-smi whole-GPU used minus the baseline before the server started"
                              if pair_delta is not None else None),
        "nvidia_smi_samples": both.get("samples"),
        "policy_latency_coresident": ((serve_check or {}).get("edge") or {}).get("client_latency"),
        "judge_latency_coresident": (judge or {}).get("latency"),
        "judge_calls": (judge or {}).get("calls"),
    }


def _load(path: str) -> dict | None:
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def cmd_report(args) -> int:
    co_dir = os.path.join(args.output, "coresidency")
    smi_path = os.path.join(co_dir, "nvidia_smi.log")
    if args.smi_log:  # the host's log, kept next to the report
        with open(args.smi_log) as src, open(smi_path, "w") as dst:
            dst.write(src.read())
    try:
        with open(smi_path) as fh:
            smi = parse_smi_log(fh.read())
    except OSError:
        smi = {}
    judge = _load(os.path.join(co_dir, "judge.json"))
    serve = _load(os.path.join(co_dir, "serve_check_coresident.json")) or _load(
        os.path.join(co_dir, "serve_check_alone.json"))
    if judge is None or serve is None:
        print(f"FAIL: {co_dir} lacks judge.json or a serve_check*.json", file=sys.stderr)
        return 1
    rep = coresidency_report(smi, serve, judge)
    if rep["fits_budget"] is None:
        # no host nvidia-smi log: fall back to the device-wide figure the judge process saw
        rep["gpu_used_max_gib"] = judge.get("device_used_max_gib")
        rep["fits_budget_basis"] = "torch peaks only (no nvidia-smi log)"
        rep["fits_budget"] = rep["fits_budget_torch"]
    rep["written_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    write_json(os.path.join(co_dir, "coresidency.json"), rep)
    summary_path = os.path.join(args.output, "summary.json")
    summary = _load(summary_path)
    if summary is not None and summary.get("fits_jetson_budget"):
        summary["coresidency"] = rep
        summary["tracking"] = tracking(summary)
        write_json(summary_path, summary)
    print(f"co-residency (informative, rtx5090): policy {rep['per_role_gib'].get('policy_server')} GiB + judge "
          f"{rep['per_role_gib'].get('judge')} GiB = {rep['pair_process_gib']} GiB per-process (nvidia-smi); torch "
          f"peaks {rep['policy_torch_peak_gib']} + {rep['judge_torch_peak_gib']} = {rep['pair_torch_peak_gib']} GiB; "
          f"whole GPU max {rep['gpu_used_max_gib']} GiB (baseline {rep['gpu_used_baseline_gib']}) -> "
          f"fits {rep['budget_gib']} GiB: {rep['fits_budget']} ({rep['fits_budget_basis']})")
    print("REPORT_OK")
    return 0


def cmd_track_args(args) -> int:
    summary = _load(args.summary)
    if summary is None or "tracking" not in summary:
        print(f"edge_s2: cannot read a tracking block from {args.summary}", file=sys.stderr)
        return 1
    t = summary["tracking"]
    lines = [f"--metric={k}={float(v)}" for k, v in t["metrics"].items()]
    lines += [f"--tag={k}={v}" for k, v in t["tags"].items()]
    lines += [f"--param={k}={v}" for k, v in t["params"].items()]
    print("\n".join(lines))
    return 0


# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, gpu=False):
        p.add_argument("--output", default=DEFAULT_OUTPUT, help="run dir (frames.json, results.json, summary.json)")
        if gpu:
            p.add_argument("--model-dir", default=DEFAULT_MODEL)
            p.add_argument("--max-new-tokens", type=int, default=512, help="re-plan reply limit (the planner's)")
            p.add_argument("--judge-max-new-tokens", type=int, default=96)
            p.add_argument("--precision", default="bf16", help="label; fp8/fp4 are refused")
            p.add_argument("--warmup", type=int, default=3, help="untimed judge calls before the timed ones")

    p = sub.add_parser("frames")
    common(p)
    p.add_argument("--source", default=DEFAULT_SOURCE, help="a finished `make reasoner.recover` run dir")
    p.add_argument("--replan-calls", type=int, default=200)
    p.set_defaults(fn=cmd_frames)
    p = sub.add_parser("measure")
    common(p, gpu=True)
    p.add_argument("--limit", type=int, default=0, help="smoke: only this many judge frames (0 = all)")
    p.set_defaults(fn=cmd_measure)
    p = sub.add_parser("coresident")
    common(p, gpu=True)
    p.add_argument("--calls", type=int, default=300)
    p.set_defaults(fn=cmd_coresident)
    p = sub.add_parser("report")
    common(p)
    p.add_argument("--smi-log", default=None, help="host nvidia-smi log to copy into coresidency/ first")
    p.set_defaults(fn=cmd_report)
    p = sub.add_parser("track-args")
    p.add_argument("summary")
    p.set_defaults(fn=cmd_track_args)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
