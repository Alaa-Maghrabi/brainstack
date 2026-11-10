#!/usr/bin/env python3
"""Plan phase for a loop whose start frames come from ANOTHER container.

The LIBERO loop (loop_libero.py) renders its start frames and plans in one
process, because LIBERO and the reasoner live in the same image. The Isaac loop
cannot: Isaac Sim is its own python 3.12 image with no torch. So its frames
phase writes a manifest, this script plans from it in the groot image (which
has transformers 4.57.3 and the Qwen3-VL classes), and the Isaac run phase reads
the plans back:

    isaac/z1_brain.py (frames)  ->  <run>/frames.json + frames/*.png
    reasoner/plan_frames.py     ->  <run>/plans.json          (this file)
    isaac/z1_brain.py (run)     ->  episodes/, videos/, summary.json

The planner, the prompt contract, the checks and the plans.json layout are
subgoal_plan.py's — the same code loop_libero.py plans with.

frames.json: {"entries": [{"key", "instruction", "start_frame", ...}], "scenes": {...}}.
An entry with `blank: true` (the sim rendered no start frame) is recorded as an
invalid plan, not planned. `scenes` is copied into plans.json so the run phase
can refuse plans made for other scenes.

Usage (scripts/isaac_brain.sh drives it; inside brainstack-groot, reasoner/ mounted):
    python plan_frames.py --frames /checkpoints/isaac/brain/<run>/frames.json [--require-device cuda]
    python plan_frames.py --frames X --dry-run     # list what would be planned (host ok)
Exit 0 ok · 1 failed · 2 preconditions (no manifest, weights missing, plans exist).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import subgoal_plan as sp  # noqa: E402

EXIT_PRECONDITION = 2


def load_entries(frames_path: str) -> tuple[dict, list[dict]]:
    """The manifest and its entries, each start frame resolved to a file that exists
    here: the recorded path, else <manifest dir>/frames/<name> (a run dir mounted
    somewhere else). A frame that should exist and does not raises."""
    with open(frames_path) as fh:
        doc = json.load(fh)
    entries = doc.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{frames_path}: no entries")
    base = os.path.dirname(os.path.abspath(frames_path))
    out = []
    for e in entries:
        e = dict(e)
        for required in ("key", "instruction"):
            if not e.get(required):
                raise ValueError(f"{frames_path}: an entry lacks {required!r}")
        if not e.get("blank") and e.get("start_frame"):
            candidates = [e["start_frame"], os.path.join(base, "frames", os.path.basename(e["start_frame"]))]
            path = next((c for c in candidates if os.path.isfile(c)), None)
            if path is None:
                raise FileNotFoundError(f"start frame of {e['key']} not found (tried {candidates})")
            e["start_frame"] = path
        out.append(e)
    return doc, out


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True, help="frames.json written by the sim's frames phase")
    ap.add_argument("--output", default=None, help="plans.json (default: next to --frames)")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing plans.json")
    ap.add_argument("--reasoner-model", default=sp.DEFAULT_REASONER_MODEL)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--device", default=os.environ.get("REASONER_DEVICE", "auto"), choices=["auto", "cuda", "cpu"],
                    help="reasoner device (env REASONER_DEVICE; the lab's docker shim refuses a literal --device flag)")
    ap.add_argument("--require-device", choices=["cuda"], default=None)
    ap.add_argument("--dry-run", action="store_true", help="list the entries that would be planned and exit")
    return ap.parse_args(argv)


def main(argv=None, planner=None) -> int:
    """`planner` (anything with plan/describe/close, as subgoal_plan.Planner) replaces
    the real model — the offline tests pass a fake; the CLI never does."""
    args = parse_args(argv)
    out_path = args.output or os.path.join(os.path.dirname(os.path.abspath(args.frames)), "plans.json")
    if not os.path.isfile(args.frames):
        print(f"no frames manifest at {args.frames} — run the sim's frames phase first", file=sys.stderr)
        return EXIT_PRECONDITION
    try:
        frames_doc, entries = load_entries(args.frames)
    except (OSError, ValueError) as exc:
        print(f"PLAN_FAILED: {exc}", file=sys.stderr)
        return 1
    to_plan = [e for e in entries if not e.get("blank") and e.get("start_frame")]
    if args.dry_run:
        print(json.dumps({"frames": args.frames, "output": out_path, "entries": len(entries),
                          "to_plan": [{"key": e["key"], "instruction": e["instruction"],
                                       "start_frame": e["start_frame"]} for e in to_plan],
                          "skipped_blank": [e["key"] for e in entries if e not in to_plan],
                          "reasoner": {"model": args.reasoner_model, "max_new_tokens": args.max_new_tokens,
                                       "device": args.device}}, indent=2))
        print("DRY_RUN_OK")
        return 0
    if os.path.isfile(out_path) and not args.overwrite:
        print(f"REFUSED: {out_path} exists — pass --overwrite or another --output", file=sys.stderr)
        return EXIT_PRECONDITION
    try:
        if planner is None:
            planner = sp.load_planner(args.reasoner_model, args.device, args.max_new_tokens,
                                      args.require_device, EXIT_PRECONDITION)
        plans = sp.plan_entries(planner, entries, log=lambda line: print(line, flush=True))
        reasoner = planner.describe()
        reasoner.update({"vram": planner.close(), "image": "brainstack-groot (see reasoner/README.md)"})
        doc = sp.plans_document(plans, reasoner, scenes=frames_doc.get("scenes"),
                                frames_json=os.path.abspath(args.frames),
                                source="reasoner/plan_frames.py over the sim's frames manifest")
        sp.write_plans(out_path, doc)
    except SystemExit as exc:
        return int(exc.code or 0)
    except Exception as exc:  # noqa: BLE001
        print(f"PLAN_FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1
    print("PLAN_OK")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        sys.exit(1)
