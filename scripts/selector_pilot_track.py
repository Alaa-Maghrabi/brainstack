#!/usr/bin/env python3
"""Log one selector pilot (the report.json of scripts/selector_pilot.sh) to MLflow.

    scripts/selector_pilot_track.py --report <dir>/report.json [--task-id t_x] [--print]

One run per training seed in ``synergy/w4/selector-pilot`` (workstream W4, PLAN.md §4.9): git
commit, dataset and manifest hashes, the training settings and size report as parameters; the
full-pool coverage, set size, ECE and the recommended calib size as metrics; the curve as
metrics ``<calibrator>.<episodes>.<name>``. Split tag ``val``: every judged number is a val number.
Host, stdlib only: it calls ``scripts/track.sh log``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXPERIMENT = "synergy/w4/selector-pilot"


def metrics(net: dict) -> dict:
    out = {
        "ece": net["ece"]["decisions"]["ece"],
        "ece_by_episode": net["ece"]["episodes"]["ece"],
        "best_epoch": net["best_epoch"],
        "val_loss": min(net["val_loss"]),
        "calib_episodes_recommended": net["recommend"]["episodes"] or -1,
        "failure_target_recommended": net["failure_head"]["recommended"],
    }
    for how, r in net["full_pool"].items():
        out |= {
            f"full.{how}.coverage": r["coverage"],
            f"full.{how}.set_size": r["mean_set_size"],
            f"full.{how}.episode_coverage": r["episode_coverage"]["rate"],
        }
    for r in net["curve"]:
        key = f"{r['calibrator']}.{r['episodes']}"
        out |= {
            f"{key}.coverage": r[r["target"]]["mean"],
            f"{key}.coverage_p05": r[r["target"]]["subset_90"][0],
            f"{key}.set_size": r["set_size"]["mean"],
            f"{key}.saturated": r["saturated"],
        }
    for r in net["failure_head"]["rates"]:
        out |= {
            f"failure.{r['target']}.detected": r["detected"],
            f"failure.{r['target']}.false_alarm": r["false_alarm"],
        }
    return out


def argv_for(rep: dict, net: dict, task_id: str | None) -> list[str]:
    tags = {
        "git_commit": rep["commit"],
        "split": "val",
        "seed": net["train_seed"],
        "prereg": "none",
        "device": "rtx5090" if rep["device"] == "cuda" else rep["device"],
        "dataset": rep["name"],
    }
    if task_id:
        tags["task_id"] = task_id
    params = {
        **rep["selector"],
        **{k: net[k] for k in ("epochs", "batch_size", "lr")},
        "params": rep["size"]["params"],
        "fp16_weight_bytes": rep["size"]["fp16_weight_bytes"],
        **{f"manifest.{s}": d["manifest_hash"] for s, d in rep["datasets"].items()},
        **{f"episodes.{s}": d["episodes"] for s, d in rep["datasets"].items()},
    }
    argv = [
        "bash",
        str(REPO / "scripts" / "track.sh"),
        "log",
        "--experiment",
        EXPERIMENT,
        "--run-name",
        f"{rep['name']}-seed{net['train_seed']}",
        "--phase",
        "S1",
        "--status",
        "ok",
    ]
    for flag, d in (("--tag", tags), ("--param", params), ("--metric", metrics(net))):
        for k in sorted(d):
            argv += [flag, f"{k}={d[k]}"]
    return argv


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--task-id")
    ap.add_argument(
        "--print", action="store_true", dest="show", help="print the commands, log nothing"
    )
    a = ap.parse_args(argv)
    rep = json.loads(a.report.read_text())
    for net in rep["nets"]:
        cmd = argv_for(rep, net, a.task_id)
        if a.show:
            print(" ".join(cmd))
        elif (rc := subprocess.run(cmd, check=False).returncode) != 0:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
