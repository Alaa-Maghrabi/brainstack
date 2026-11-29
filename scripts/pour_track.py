#!/usr/bin/env python3
"""Log a pour scene check (scripts/pour_check.sh) to MLflow `synergy/w1/pour-scene-check`.

    python3 scripts/pour_track.py [--log logs/pour_check_<label>.log] [--label check]
                                  [--task-id t_x] [--print]

Reads the LAST ``POUR_CHECK_TRACKING: {json}`` line the check printed and the wrapper's
``POUR_CHECK_RUN`` / ``POUR_CHECK_WALL_S`` lines, and runs ``scripts/track.sh log`` with one
run. Tags per the v2 brief: git commit (the one the check ran on, read from the log), seed,
split (``none``: a scene check uses no data split), prereg (``none`` until PREREGISTRATION.md
is approved).

Pour is a held-out pair and the bead fraction of the check is a FIXTURE, so the run is tagged
``result=no``, ``threshold=fixture`` and ``held_out_pair=transport+tilt``, and every outcome
metric carries the ``fixture_`` prefix: it shows that the scene and the success code work,
never how well anything pours. A failed check is logged too, as ``status=failed``.
`--print` prints the argv instead of running it (used by the offline test).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXPERIMENT = "synergy/w1/pour-scene-check"
MARKER = "POUR_CHECK_TRACKING: "


class LogError(ValueError):
    pass


def read_log(text: str) -> dict:
    lines = [ln for ln in text.splitlines() if ln.startswith(MARKER)]
    if not lines:
        raise LogError(f"no '{MARKER.strip()}' line in the log: the check did not finish")
    run = re.findall(
        r"^POUR_CHECK_RUN: label=(\S+) seed=(\d+) commit=(\S+) out=(\S+)$", text, flags=re.M
    )
    wall = re.findall(r"^POUR_CHECK_WALL_S: (\d+)$", text, flags=re.M)
    if not run or not wall:
        raise LogError("no POUR_CHECK_RUN / POUR_CHECK_WALL_S line: not a wrapper log")
    label, seed, commit, out = run[-1]
    return {
        "tracking": json.loads(lines[-1][len(MARKER) :]),
        "label": label,
        "seed": int(seed),
        "commit": commit,
        "out": out,
        "wall_s": int(wall[-1]),
    }


def track_argv(run: dict, task_id: str | None = None, repo: Path = REPO) -> list[str]:
    tracking = run["tracking"]
    params, metrics = dict(tracking["params"]), dict(tracking["metrics"])
    if int(params["seed"]) != run["seed"]:
        raise LogError(f"the check ran seed {params['seed']}, the wrapper says {run['seed']}")
    if "fixture_bead_fraction" not in params:
        raise LogError("the check did not label its bead fraction as a fixture")
    metrics["wall_s"] = run["wall_s"]
    metrics["gpu_hours"] = round(run["wall_s"] / 3600.0, 4)
    tags = {
        "git_commit": run["commit"],
        "seed": str(run["seed"]),
        "split": "none",
        "prereg": "none",
        "result": "no",
        "threshold": "fixture",
        "held_out_pair": "transport+tilt",
        "policy": "scripted",
        "start_state_id": str(params["start_state_id"]),
        "embodiment": "franka",
        "device": "rtx5090",
    }
    if task_id:
        tags["task_id"] = task_id
    argv = [
        "bash",
        str(repo / "scripts" / "track.sh"),
        "log",
        "--experiment",
        EXPERIMENT,
        "--run-name",
        f"pour-{run['label']}-seed{run['seed']}" + (f"-{task_id}" if task_id else ""),
        "--phase",
        "S1",
        "--status",
        tracking["status"],
    ]
    for k in sorted(tags):
        argv += ["--tag", f"{k}={tags[k]}"]
    for k in sorted(params):
        argv += ["--param", f"{k}={params[k]}"]
    for k in sorted(metrics):
        argv += ["--metric", f"{k}={metrics[k]}"]
    out = Path(run["out"])
    argv += [
        "--artifact",
        str(out),
        "--artifact",
        str(out.with_name(out.stem + "_traces.npz")),
        "--artifact",
        str(out.parent / "start_states" / f"{params['start_state_id']}.json"),
    ]
    return argv


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--label", default="check")
    ap.add_argument("--log")
    ap.add_argument("--task-id")
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args(argv)
    log = Path(a.log or REPO / "logs" / f"pour_check_{a.label}.log")
    try:
        cmd = track_argv(read_log(log.read_text(errors="replace")), a.task_id)
    except (LogError, OSError) as exc:
        print(f"pour track: refused — {exc}", file=sys.stderr)
        return 2
    if a.print:
        print(json.dumps(cmd))
        return 0
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
