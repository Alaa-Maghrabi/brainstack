#!/usr/bin/env python3
"""Read the loss curve of a `scripts/lerobot_train.sh` run out of its log (host, stdlib).

    python3 scripts/lerobot_train_curve.py <log> [--out curve.json]

lerobot's train tracker prints `step:<N> ... loss:<x.xxx> ...` every `log_freq`
steps, but `step` goes through `format_big_number` (1K, 20K): the printed step is
rounded, so it cannot be the x axis. The wrapper therefore writes one marker line
per segment (a fresh run, or each `--resume`),

    === lerobot_train segment: start_step=<S> log_freq=<F> epoch=<unix s> ===

and the n-th loss line after it is step S + n*F. A resumed segment starts at the
checkpoint it loaded, so the points a killed segment logged past that checkpoint
are dropped in favour of the resumed ones. A finished segment also has

    === lerobot_train segment end: rc=<rc> wall=<s> ===

For a segment that was killed (no end marker) the wall clock is the span between
its first and last lerobot log timestamps — a lower bound, and flagged as such.

Prints the curve as JSON: {"points": [[step, loss], ...], "loss_first", "loss_last",
"segments": [{start_step, wall_s, wall_measured, points}], "wall_all_segments_s",
"num_learnable_params", "num_total_params"}.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime

START = re.compile(r"^=== lerobot_train segment: start_step=(\d+) log_freq=(\d+) epoch=(\d+) ===")
END = re.compile(r"^=== lerobot_train segment end: rc=(-?\d+) wall=(\d+) ===")
LOSS = re.compile(r"step:[0-9.]+[KMBTQ]? .*?\bloss:([0-9.eE+-]+)")
STAMP = re.compile(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
PARAMS = re.compile(r"num_(learnable|total)_params=(\d+)")


def parse(text: str) -> dict:
    segments: list[dict] = []
    seg: dict | None = None
    params: dict[str, int] = {}
    for line in text.splitlines():
        m = START.match(line)
        if m:
            seg = {"start_step": int(m.group(1)), "log_freq": int(m.group(2)), "losses": [],
                   "wall_s": None, "wall_measured": False, "rc": None, "stamps": []}
            segments.append(seg)
            continue
        if seg is None:
            # A log from before the markers existed: one segment from step 0, freq unknown.
            seg = {"start_step": 0, "log_freq": 0, "losses": [], "wall_s": None,
                   "wall_measured": False, "rc": None, "stamps": []}
            segments.append(seg)
        m = END.match(line)
        if m:
            seg["rc"], seg["wall_s"], seg["wall_measured"] = int(m.group(1)), int(m.group(2)), True
            continue
        for kind, n in PARAMS.findall(line):
            params[kind] = int(n)
        # tqdm rewrites its bar with \r, so one "line" can hold several tracker prints.
        hits = LOSS.findall(line)
        if hits:
            seg["losses"].extend(float(h) for h in hits)
            m = STAMP.search(line)
            if m:
                seg["stamps"].append(m.group(1))

    points: dict[int, float] = {}
    out_segments = []
    for seg in segments:
        freq = seg["log_freq"] or 1
        # Whatever an earlier (killed) segment logged past this segment's checkpoint is superseded.
        for step in [s for s in points if s > seg["start_step"]]:
            del points[step]
        for n, loss in enumerate(seg["losses"], start=1):
            points[seg["start_step"] + n * freq] = loss
        wall = seg["wall_s"]
        if wall is None and len(seg["stamps"]) >= 2:
            fmt = "%Y-%m-%d %H:%M:%S"
            wall = int((datetime.strptime(seg["stamps"][-1], fmt)
                        - datetime.strptime(seg["stamps"][0], fmt)).total_seconds())
        out_segments.append({"start_step": seg["start_step"], "log_freq": seg["log_freq"],
                             "rc": seg["rc"], "wall_s": wall, "wall_measured": seg["wall_measured"],
                             "points": len(seg["losses"])})
    curve = sorted(points.items())
    return {
        "points": [[s, l] for s, l in curve],
        "loss_first": curve[0][1] if curve else None,
        "loss_last": curve[-1][1] if curve else None,
        "segments": out_segments,
        "wall_all_segments_s": sum(s["wall_s"] or 0 for s in out_segments),
        "wall_all_measured": all(s["wall_measured"] for s in out_segments) if out_segments else False,
        "num_learnable_params": params.get("learnable"),
        "num_total_params": params.get("total"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("log")
    ap.add_argument("--out", default=None, help="also write the JSON here")
    args = ap.parse_args()
    with open(args.log, errors="replace") as fh:
        curve = parse(fh.read())
    text = json.dumps(curve)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
