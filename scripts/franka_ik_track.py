#!/usr/bin/env python3
"""Log a Franka IK check PAIR (scripts/franka_ik_check.sh) to MLflow `synergy/w1/franka-ik-check`.

    python3 scripts/franka_ik_track.py [--label check] [--task-id t_x] [--print]

Reads the two wrapper logs `logs/franka_ik_check_<label>_{stock,corrected}.log` (the
``FRANKA_IK_CHECK_RUN`` / ``FRANKA_IK_CHECK_WALL_S`` lines), re-reads the two summary JSON
files from the checkpoint store ($NAS_CHECKPOINTS = /checkpoints in the logs), recomputes
the comparison with `isaaclab/ik_lab.compare` and logs ONE run holding both terms' numbers
(metrics prefixed `stock_` / `corrected_`) and the verdict (tag `verdict`). Tags per the v2
brief: git commit (the one both runs ran on), seed, split (``none``: no data split is
used), prereg ``none``, device ``rtx5090``.

Refused (exit 2): a missing or unfinished run, two runs on different commits or seeds, a
dirty commit, a seed outside the train and val blocks, a pair `ik_lab.compare` calls not
valid. `--print` prints the argv instead of running it (used by the offline test).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "isaaclab"))

import ik_lab  # noqa: E402

EXPERIMENT = "synergy/w1/franka-ik-check"
OK_MARKER = "FRANKA_IK_CHECK_OK"
DEFAULT_STORE = "/mnt/nas/checkpoints/brainstack"


class LogError(ValueError):
    pass


def read_log(text: str, term: str) -> dict:
    if not re.search(rf"^{OK_MARKER}", text, flags=re.M):
        raise LogError(f"no '{OK_MARKER}' line in the {term} log: the run did not finish")
    run = re.findall(
        r"^FRANKA_IK_CHECK_RUN: label=(\S+) term=(\S+) seed=(\d+) commit=(\S+) out=(\S+)$",
        text,
        flags=re.M,
    )
    wall = re.findall(r"^FRANKA_IK_CHECK_WALL_S: (\d+)$", text, flags=re.M)
    if not run or not wall:
        raise LogError(f"no FRANKA_IK_CHECK_RUN / FRANKA_IK_CHECK_WALL_S line in the {term} log")
    label, got_term, seed, commit, out = run[-1]
    if got_term != term:
        raise LogError(f"the {term} log is of term {got_term!r}")
    return {
        "label": label,
        "term": term,
        "seed": int(seed),
        "commit": commit,
        "out": out,
        "wall_s": int(wall[-1]),
    }


def host_path(container_path: str, store: str) -> Path:
    if not container_path.startswith("/checkpoints/"):
        raise LogError(f"summary path {container_path!r} is not under /checkpoints")
    return Path(store) / container_path[len("/checkpoints/") :]


def pair(runs: dict, summaries: dict) -> dict:
    """The comparison of two runs, or LogError when the pair must not be logged."""
    a, b = runs["stock"], runs["corrected"]
    for key in ("label", "seed", "commit"):
        if a[key] != b[key]:
            raise LogError(f"the two runs differ in {key}: {a[key]!r} vs {b[key]!r}")
    if "dirty" in a["commit"] or a["commit"] == "unknown":
        raise LogError(f"the runs are of commit {a['commit']!r}, not a clean commit")
    for term in ik_lab.TERMS:
        s = summaries[term]
        if s.get("commit") != runs[term]["commit"] or s.get("seed") != runs[term]["seed"]:
            raise LogError(f"the {term} summary is not of the run in its log")
    c = ik_lab.compare(summaries["stock"], summaries["corrected"])
    if not c["valid"]:
        raise LogError("the pair is not valid: " + "; ".join(c["problems"]))
    return c


def _flat(prefix: str, stats: dict) -> dict:
    out = {}
    for k, v in stats.items():
        if isinstance(v, dict):
            out.update({f"{prefix}_{k}_{pose}": x for pose, x in v.items()})
        else:
            out[f"{prefix}_{k}"] = v
    return out


def track_argv(
    runs: dict, comparison: dict, compare_file: str, task_id: str | None = None, repo: Path = REPO
) -> list[str]:
    a, b = runs["stock"], runs["corrected"]
    wall = a["wall_s"] + b["wall_s"]
    metrics = {**_flat("stock", comparison["stock"]), **_flat("corrected", comparison["corrected"])}
    metrics = {k: v for k, v in metrics.items() if v == v}  # a NaN median is not a metric
    metrics.update(
        wall_s=wall,
        gpu_hours=round(wall / 3600.0, 4),
        start_joint_pair_err=comparison["start_joint_pair_err"],
        tilted_poses=len(comparison["tilted_poses"]),
    )
    tags = {
        "git_commit": a["commit"],
        "seed": str(a["seed"]),
        "split": "none",
        "prereg": "none",
        "embodiment": "franka",
        "device": "rtx5090",
        "verdict": comparison["verdict"],
        "terms": "stock,corrected",
    }
    if task_id:
        tags["task_id"] = task_id
    params = {
        "task": ik_lab.TASK,
        "seed": a["seed"],
        "cases_per_term": comparison["stock"]["cases"],
        "open_steps": ik_lab.OPEN_STEPS,
        "open_delta_m": ik_lab.OPEN_DELTA_M,
        "open_delta_rad": ik_lab.OPEN_DELTA_RAD,
        "closed_steps": ik_lab.CLOSED_STEPS,
        "closed_target_m": ik_lab.CLOSED_TARGET_M,
        "closed_target_rad": ik_lab.CLOSED_TARGET_RAD,
        **{f"tol_{k}": v for k, v in comparison["tolerance"].items()},
    }
    argv = [
        "bash",
        str(repo / "scripts" / "track.sh"),
        "log",
        "--experiment",
        EXPERIMENT,
        "--run-name",
        f"franka-ik-{a['label']}-seed{a['seed']}" + (f"-{task_id}" if task_id else ""),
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
    for run in (a, b):
        out = Path(run["out"])
        argv += ["--artifact", str(out), "--artifact", str(out.with_name(out.stem + "_paths.npz"))]
    argv += ["--artifact", compare_file]
    return argv


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--label", default="check")
    ap.add_argument("--log-dir", default=str(REPO / "logs"))
    ap.add_argument("--store", default=os.environ.get("NAS_CHECKPOINTS", DEFAULT_STORE))
    ap.add_argument("--task-id")
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args(argv)
    logs = Path(a.log_dir)
    try:
        runs, summaries = {}, {}
        for term in ik_lab.TERMS:
            text = (logs / f"franka_ik_check_{a.label}_{term}.log").read_text(errors="replace")
            runs[term] = read_log(text, term)
            summaries[term] = json.loads(host_path(runs[term]["out"], a.store).read_text())
        comparison = pair(runs, summaries)
        compare_file = f"logs/franka_ik_compare_{a.label}.json"
        if not a.print:
            (REPO / compare_file).write_text(
                json.dumps(comparison, indent=2, sort_keys=True) + "\n"
            )
        cmd = track_argv(runs, comparison, compare_file, a.task_id)
    except (LogError, OSError, json.JSONDecodeError, KeyError) as exc:
        print(f"franka ik track: refused — {exc}", file=sys.stderr)
        return 2
    if a.print:
        print(json.dumps(cmd))
        return 0
    print(ik_lab.format_comparison(comparison))
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
