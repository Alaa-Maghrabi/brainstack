#!/usr/bin/env python3
"""Log a Z1 reach check (scripts/z1_reach.sh log) to MLflow `synergy/w1/z1-reach-ik`.

    python3 scripts/z1_reach_track.py logs/z1_reach_<label>.log --commit <sha> --label <label>
                                      [--task-id t_x] [--print]

Reads the LAST ``Z1_REACH_TRACKING: {json}`` line the check printed and runs
``scripts/track.sh log`` with it. Tags per the v2 brief: git commit, split, seed,
prereg (``none`` until PREREGISTRATION.md is approved). A reach check uses no data
split (targets come from the env's own sampler), hence ``split=none``.
`--print` prints the argv instead of running it (used by the offline test).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

EXPERIMENT = "synergy/w1/z1-reach-ik"
MARKER = "Z1_REACH_TRACKING: "
SUMMARY_DIR = "/checkpoints/isaaclab/z1/reach"   # the container path track.sh mounts


def read_tracking(log_text: str) -> dict:
    lines = [ln for ln in log_text.splitlines() if ln.startswith(MARKER)]
    if not lines:
        raise ValueError(f"no '{MARKER.strip()}' line in the log")
    return json.loads(lines[-1][len(MARKER):])


def track_argv(tracking: dict, commit: str, label: str, task_id: str | None = None,
               repo: Path = Path(__file__).resolve().parents[1]) -> list[str]:
    p = tracking["params"]
    argv = ["bash", str(repo / "scripts" / "track.sh"), "log",
            "--experiment", EXPERIMENT, "--run-name", f"z1-reach-{label}-seed{p['seed']}",
            "--phase", "S3", "--status", tracking["status"],
            "--tag", f"git_commit={commit}", "--tag", "split=none", "--tag", f"seed={p['seed']}",
            "--tag", "prereg=none", "--tag", "embodiment=z1-gripper"]
    if task_id:
        argv += ["--tag", f"task_id={task_id}"]
    for k in sorted(p):
        v = p[k]
        argv += ["--param", f"{k}={','.join(map(str, v)) if isinstance(v, list) else v}"]
    for k in sorted(tracking["metrics"]):
        argv += ["--metric", f"{k}={tracking['metrics'][k]}"]
    argv += ["--artifact", f"{SUMMARY_DIR}/{label}_seed{p['seed']}.json"]
    return argv


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("log")
    ap.add_argument("--commit", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--task-id")
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args(argv)
    cmd = track_argv(read_tracking(Path(a.log).read_text(errors="replace")), a.commit, a.label, a.task_id)
    if a.print:
        print(json.dumps(cmd))
        return 0
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
