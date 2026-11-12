#!/usr/bin/env python3
"""Failure modes of closed-loop LIBERO pick-and-place episodes, from the per-episode records.

Input: the episode records `groot/eval_paired.py` writes (`<run>/episodes/*.json`).
Each carries `success` and a `trace` sampled once per env step: `eef` (end-effector
xyz), `gripper_open` (finger opening, m), `gripper_cmd` (the policy's command,
1 = open / 0 = close), `obj_pos[name]` (xyz of every movable object), `grasped`
(the object both fingers are in contact with, robosuite's grasp check, or null),
plus the scene: `target` (the object the instruction names), `destination`.

Only failed episodes are classified. A failed episode always ran to the step
budget, so "timeout" is not a synonym of failure here: every mode says what the
episode had achieved when the budget ran out. Rules, first match wins:

  wrong_object   the gripper lifted a movable object other than the target
                 (held it >= MIN_HOLD_STEPS samples and raised it >= LIFT_M above
                 its rest height) and never lifted the target. Instruction following: the policy went
                 to the other bowl / another object.
  no_grasp       the target was never lifted in a grasp (and no other object was).
                 Grasp precision: the arm reached, closed on air or on the rim,
                 pushed the object, or never closed at all. `evidence.closed_near`
                 says whether the gripper ever closed within NEAR_M of the target
                 (a miss) or not (never got there).
  dropped        the target was lifted in a grasp and the grasp was then lost
                 away from the destination (farther than PLACE_RADIUS_M in xy
                 from it at the moment of release), and it was not re-grasped and
                 carried to the destination afterwards. `evidence.release_commanded`
                 separates a slip (the command was still "close") from an early
                 release (the policy opened the gripper there).
  misplaced      the target was lifted and let go within PLACE_RADIUS_M of the
                 destination, yet the success predicate never held: it sits on
                 the rim or off-centre and the policy hovers or re-grasps without
                 fixing it. Placement precision (`release_commanded` as above).
  timeout        the target was lifted and was still in the gripper when the step
                 budget ran out: slow, not wrong.
  unclassified   the record has no usable trace.

Rest height: LIBERO's benchmark init states start every object ~7 cm in the air
and it falls onto the table during the first few steps, so "lifted" is measured
from the object's height at sample SETTLE_STEPS, not from sample 0.

Thresholds are in metres / env steps and were set on the E0 teacher run
(LIBERO-spatial, 500 episodes, t_86fd8b6d) by reading its failed episodes' traces
against their mp4s; see that run's summary.json for the breakdown they give.
They are parameters of `classify`, not hidden constants.

Usage:
    python3 groot/failure_modes.py RUN_DIR            # print the breakdown of RUN_DIR/episodes/*.json
    python3 groot/failure_modes.py RUN_DIR --write    # ... and write it into RUN_DIR/summary.json
                                                      #     (`failure_modes`) and each failed record
Stdlib only: runs on the host and inside every image.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

MODES = ("wrong_object", "no_grasp", "dropped", "misplaced", "timeout", "unclassified")
DEFINITIONS = {
    "wrong_object": "lifted a movable object other than the target and never lifted the target",
    "no_grasp": "never lifted the target in a grasp (missed, pushed it, or never closed on it)",
    "dropped": "lifted the target, then lost the grasp away from the destination",
    "misplaced": "lifted the target and released it at the destination, but the success predicate never held",
    "timeout": "lifted the target and was still holding it when the step budget ran out",
    "unclassified": "no usable trace in the record",
}
LIFT_M = 0.03           # an object counts as lifted once it is this far above its start height
MIN_HOLD_STEPS = 3      # ... while the grasp check has held for at least this many samples
PLACE_RADIUS_M = 0.08   # xy distance to the destination that counts as "at the destination"
NEAR_M = 0.06           # end-effector to target distance that counts as "closed on it"
SETTLE_STEPS = 10       # objects have landed by this sample: the rest height is read here
CLOSE_CMD = 0.5         # gripper_cmd below this is a close command (1 = open, 0 = close)
THRESHOLDS = {"lift_m": LIFT_M, "min_hold_steps": MIN_HOLD_STEPS, "place_radius_m": PLACE_RADIUS_M,
              "near_m": NEAR_M, "close_cmd": CLOSE_CMD, "settle_steps": SETTLE_STEPS}


def _dist(a, b, dims=3) -> float:
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(dims)))


def _rest(heights: list[float], settle_steps: int) -> float:
    return heights[min(settle_steps, len(heights) - 1)]


def _lift_spans(grasped: list, heights: list[float], name: str, lift_m: float, min_hold: int,
                settle_steps: int = SETTLE_STEPS) -> list[tuple]:
    """(first, last) sample indexes of each grasp of `name` during which it rose >= lift_m above its rest height."""
    spans, start = [], None
    z0 = _rest(heights, settle_steps)
    for i in range(len(grasped) + 1):
        held = i < len(grasped) and grasped[i] == name
        if held and start is None:
            start = i
        elif not held and start is not None:
            settled = heights[max(start, settle_steps):i]  # the initial fall is not a lift
            if i - start >= min_hold and settled and max(settled) - z0 >= lift_m:
                spans.append((start, i - 1))
            start = None
    return spans


def classify(record: dict, *, lift_m: float = LIFT_M, min_hold_steps: int = MIN_HOLD_STEPS,
             place_radius_m: float = PLACE_RADIUS_M, near_m: float = NEAR_M,
             close_cmd: float = CLOSE_CMD, settle_steps: int = SETTLE_STEPS) -> dict:
    """`{"mode": one of MODES, "evidence": {...}}` for one FAILED episode record."""
    trace = record.get("trace") or {}
    target, dest = trace.get("target"), trace.get("destination")
    obj_pos, grasped = trace.get("obj_pos") or {}, trace.get("grasped") or []
    if not target or target not in obj_pos or not grasped or len(obj_pos[target]) != len(grasped):
        return {"mode": "unclassified", "evidence": {"reason": "no target trace"}}
    tpos = obj_pos[target]
    n = len(grasped)
    dpos = obj_pos.get(dest)
    cmd = trace.get("gripper_cmd") or []
    target_spans = _lift_spans(grasped, [p[2] for p in tpos], target, lift_m, min_hold_steps, settle_steps)
    other_spans = {}
    for name, pos in obj_pos.items():
        if name in (target, dest) or len(pos) != n:
            continue
        spans = _lift_spans(grasped, [p[2] for p in pos], name, lift_m, min_hold_steps, settle_steps)
        if spans:
            other_spans[name] = spans

    def to_dest(i: int) -> float | None:
        return round(_dist(tpos[i], dpos[i], dims=2), 4) if dpos and len(dpos) == n else None

    evidence = {
        "target": target, "destination": dest, "samples": n,
        "target_lifts": len(target_spans), "other_lifted": sorted(other_spans),
        "target_max_lift_m": round(max(p[2] for p in tpos[min(settle_steps, n - 1):])
                                   - _rest([p[2] for p in tpos], settle_steps), 4),
        "target_moved_xy_m": round(_dist(tpos[-1], tpos[0], dims=2), 4),
        "final_dist_to_destination_m": to_dest(n - 1),
        "held_at_end": grasped[-1],
    }
    if not target_spans:
        if other_spans:
            return {"mode": "wrong_object", "evidence": evidence}
        eef = trace.get("eef") or []
        closed_near = any(c == c and c < close_cmd and _dist(eef[i], tpos[i]) <= near_m
                          for i, c in enumerate(cmd) if i < len(eef))
        evidence["closed_near"] = bool(closed_near)
        evidence["min_eef_to_target_m"] = round(min(_dist(e, tpos[i]) for i, e in enumerate(eef[:n])), 4) \
            if eef else None
        return {"mode": "no_grasp", "evidence": evidence}
    last_start, last_end = target_spans[-1]
    evidence["last_lift_span"] = [last_start, last_end]
    if last_end >= n - 1:
        return {"mode": "timeout", "evidence": evidence}
    release = to_dest(last_end)
    evidence["release_dist_to_destination_m"] = release
    # cmd[i] is the command executed between samples i and i+1: was the gripper told to open?
    c = cmd[last_end] if last_end < len(cmd) else None
    evidence["release_commanded"] = bool(c is not None and c == c and c >= close_cmd)
    if release is not None and release <= place_radius_m:
        return {"mode": "misplaced", "evidence": evidence}
    return {"mode": "dropped", "evidence": evidence}


def breakdown(records: list[dict], **thresholds) -> dict:
    """The `failure_modes` block of a summary.json: counts over the FAILED records, per task and per episode."""
    failed = [r for r in records if not r.get("success")]
    counts = {m: 0 for m in MODES}
    by_task: dict[str, dict] = {}
    episodes = {}
    for r in failed:
        result = classify(r, **thresholds)
        mode = result["mode"]
        counts[mode] += 1
        task = str(r.get("task_id"))
        by_task.setdefault(task, {m: 0 for m in MODES})[mode] += 1
        episodes[r.get("key") or f"task{task}_seed{r.get('seed')}"] = {"mode": mode, **result["evidence"]}
    n = len(failed)
    return {
        "n_failed": n, "n_episodes": len(records),
        "counts": counts,
        "fractions_of_failures": {m: round(c / n, 4) if n else None for m, c in counts.items()},
        "by_task": by_task,
        "episodes": episodes,
        "definitions": DEFINITIONS,
        "thresholds": {**THRESHOLDS, **thresholds},
        "classifier": "groot/failure_modes.py",
    }


def load_records(run_dir: str) -> list[dict]:
    records = []
    for path in sorted(glob.glob(os.path.join(run_dir, "episodes", "*.json"))):
        with open(path) as fh:
            records.append(json.load(fh))
    return records


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="a run dir holding episodes/*.json (and summary.json for --write)")
    ap.add_argument("--write", action="store_true",
                    help="write the breakdown into summary.json and `failure_mode` into each failed record")
    args = ap.parse_args(argv)
    records = load_records(args.run_dir)
    if not records:
        print(f"no episode records under {args.run_dir}/episodes", file=sys.stderr)
        return 2
    result = breakdown(records)
    print(f"{result['n_failed']} failed of {result['n_episodes']} episodes")
    for mode in MODES:
        print(f"  {mode:13s} {result['counts'][mode]:4d}  {DEFINITIONS[mode]}")
    for task, row in sorted(result["by_task"].items(), key=lambda kv: int(kv[0])):
        print(f"  task {task}: " + ", ".join(f"{m} {c}" for m, c in row.items() if c))
    if args.write:
        path = os.path.join(args.run_dir, "summary.json")
        with open(path) as fh:
            summary = json.load(fh)
        summary["failure_modes"] = result
        with open(path, "w") as fh:
            json.dump(summary, fh, indent=2)
            fh.write("\n")
        for r in records:
            if r.get("success"):
                continue
            mode = result["episodes"][r["key"]]["mode"]
            if r.get("failure_mode") != mode:
                r["failure_mode"] = mode
                with open(os.path.join(args.run_dir, "episodes", f"{r['key']}.json"), "w") as fh:
                    json.dump(r, fh, indent=2)
                    fh.write("\n")
        print(f"written: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
