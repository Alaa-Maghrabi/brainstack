#!/usr/bin/env python3
"""Log one finished `make synergy.gen` run to MLflow `synergy/w1/franka-generator`.

    python3 scripts/synergy_gen_track.py --split train [--name p0sample] [--store DIR]
                                         [--wall-s SEC] [--task-id t_x] [--print]

Reads the run summary the generator wrote after it re-validated the dataset from disk
(`<store>/lerobot/brainstack/synergy_franka_<name>_<split>/meta/synergy_run.json`,
store = $NAS_DATASETS) and logs ONE run per split: episodes written and skipped,
`task_done` (unfinished episodes are kept and counted), failures scheduled and injected,
recovery lifts started and completed and cap hits (DECISIONS.md D30), per-family
outcomes. Tags per the v2 brief: git commit, seeds, split, prereg `none`, device
`rtx5090`. The scripted expert is not a teacher and these are not results of the study.

Refused (exit 2): no summary (the run did not finish), a split other than train / val
(calib is calibration data and every `test_*` split is locked, D11), a dirty or unknown
commit, a prereg other than `none`, a summary whose counts disagree with its episode
list. `--print` prints the argv instead of running it (used by the offline test).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXPERIMENT = "synergy/w1/franka-generator"
DEFAULT_STORE = "/mnt/nas/datasets/brainstack"
SPLITS = ("train", "val")
COUNTS = (
    "episodes_written",
    "task_done",
    "frames",
    "failures_scheduled",
    "failures_injected",
    "recoveries_started",
    "recoveries_completed",
    "recovery_cap_hits",
    "episodes_with_recovery",
    "episodes_with_recovery_done",
)


class LogError(ValueError):
    pass


def summary_path(store: str, name: str, split: str) -> Path:
    return (
        Path(store)
        / "lerobot"
        / "brainstack"
        / f"synergy_franka_{name}_{split}"
        / "meta"
        / "synergy_run.json"
    )


def check(summary: dict, split: str) -> None:
    """LogError when the summary must not be logged."""
    if split not in SPLITS or summary.get("split") != split:
        raise LogError(
            f"split {summary.get('split')!r} (asked for {split!r}); only {SPLITS} runs are logged"
        )
    commit = str(summary.get("git_commit", "unknown"))
    if "dirty" in commit or commit == "unknown":
        raise LogError(f"the run is of commit {commit!r}, not a clean commit")
    if summary.get("prereg") != "none":
        raise LogError(f"prereg {summary.get('prereg')!r}: only 'none' runs are logged here")
    missing = [k for k in COUNTS if k not in summary]
    if missing:
        raise LogError(f"the summary has no {missing} (written before the recovery change?)")
    eps = summary["episodes"]
    block = 0 if split == "train" else 1_000_000
    if any(not block <= e["seed"] < block + 1_000_000 for e in eps):
        raise LogError(f"a seed outside the {split} block")
    want = {
        "episodes_written": len(eps),
        "task_done": sum(bool(e["task_done"]) for e in eps),
        "failures_scheduled": sum(e["failure_type"] != "none" for e in eps),
        "failures_injected": sum(e["failure_step"] >= 0 for e in eps),
        "recoveries_started": sum(e["recoveries_started"] for e in eps),
        "recoveries_completed": sum(e["recoveries_completed"] for e in eps),
        "recovery_cap_hits": sum(bool(e["recovery_cap_hit"]) for e in eps),
    }
    bad = {k: (summary[k], v) for k, v in want.items() if summary[k] != v}
    if bad:
        raise LogError(f"summary counts disagree with its episode list: {bad}")


def track_argv(
    summary: dict,
    artifact: str,
    name: str,
    wall_s: float | None = None,
    task_id: str | None = None,
    repo: Path = REPO,
) -> list[str]:
    split = summary["split"]
    eps = summary["episodes"]
    seeds = sorted(e["seed"] for e in eps)
    metrics = {k: summary[k] for k in COUNTS}
    metrics["episodes_skipped"] = len(summary["skipped"])
    metrics["episodes_not_done"] = summary["episodes_written"] - summary["task_done"]
    metrics["failures_not_injected"] = summary["failures_scheduled"] - summary["failures_injected"]
    metrics["hold_loss_ignored"] = len(summary["hold_loss_ignored_lengths"])
    metrics["hold_loss_ignored_max_steps"] = max(summary["hold_loss_ignored_lengths"], default=0)
    metrics["fallback_height_recoveries"] = sum(r["fallback"] for e in eps for r in e["recoveries"])
    for fam in sorted({e["family"] for e in eps}):
        rows = [e for e in eps if e["family"] == fam]
        metrics[f"n_{fam}"] = len(rows)
        metrics[f"done_{fam}"] = sum(bool(e["task_done"]) for e in rows)
        metrics[f"recoveries_started_{fam}"] = sum(e["recoveries_started"] for e in rows)
        metrics[f"recoveries_completed_{fam}"] = sum(e["recoveries_completed"] for e in rows)
    metrics["generate_wall_s"] = summary["wall_s"]  # inside the process, after Kit booted
    if wall_s is not None:
        metrics["wall_s"] = wall_s  # the whole container
        metrics["gpu_hours"] = round(wall_s / 3600.0, 4)
    tags = {
        "git_commit": summary["git_commit"],
        "seed": f"{seeds[0]}..{seeds[-1]}",
        "split": split,
        "prereg": "none",
        "embodiment": "franka",
        "device": "rtx5090",
        "expert": "scripted",
        "ik_term": summary["ik_term"],
        "schema_version": summary["schema_version"],
        "dataset_name": name,
    }
    if task_id:
        tags["task_id"] = task_id
    params = {
        "episodes": len(eps),
        "first_seed": seeds[0],
        "last_seed": seeds[-1],
        "object_instance_scale": summary["object_instance_scale"],
        **{f"recovery_{k}": v for k, v in summary["recovery_rule"].items()},
    }
    argv = [
        "bash",
        str(repo / "scripts" / "track.sh"),
        "log",
        "--experiment",
        EXPERIMENT,
        "--run-name",
        f"synergy-gen-{name}-{split}" + (f"-{task_id}" if task_id else ""),
        "--phase",
        "S1",
        "--status",
        "finished",
    ]
    for k in sorted(tags):
        argv += ["--tag", f"{k}={tags[k]}"]
    for k in sorted(params):
        argv += ["--param", f"{k}={params[k]}"]
    for k in sorted(metrics):
        argv += ["--metric", f"{k}={metrics[k]}"]
    argv += ["--artifact", artifact]
    return argv


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", required=True)
    ap.add_argument("--name", default="p0sample")
    ap.add_argument("--store", default=os.environ.get("NAS_DATASETS", DEFAULT_STORE))
    ap.add_argument(
        "--wall-s", type=float, default=None, help="wall-clock of the whole container, seconds"
    )
    ap.add_argument("--task-id")
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args(argv)
    artifact = f"logs/synergy_gen_{a.name}_{a.split}.json"
    try:
        text = summary_path(a.store, a.name, a.split).read_text()
        summary = json.loads(text)
        check(summary, a.split)
        if not a.print:  # a copy inside the repo: the tracking container mounts the repo only
            (REPO / "logs").mkdir(exist_ok=True)
            (REPO / artifact).write_text(text)
        cmd = track_argv(summary, artifact, a.name, a.wall_s, a.task_id)
    except (LogError, OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        print(f"synergy gen track: refused — {exc}", file=sys.stderr)
        return 2
    if a.print:
        print(json.dumps(cmd))
        return 0
    print(
        f"synergy gen track: {a.split} {summary['task_done']}/{summary['episodes_written']} task_done, "
        f"failures {summary['failures_injected']}/{summary['failures_scheduled']} injected, "
        f"recoveries {summary['recoveries_completed']}/{summary['recoveries_started']} completed, "
        f"cap hits {summary['recovery_cap_hits']}"
    )
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
