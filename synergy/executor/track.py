"""The MLflow record of an executor run (PLAN.md §4.9), as a ``scripts/track.sh log`` argv.

Experiments are ``synergy/w3/<short-name>`` (workstream W3, lower case like the
``synergy/w1`` and ``synergy/w2`` experiments already on the tracker). Every run carries
the tags PLAN.md §4.9 asks for (git commit, split, seed, prereg version) and, as
parameters, EVERY executor config value (condition dropout rate, null target, model size,
Euler steps), the DAgger config, the weight schedule, and the size report (parameters,
FP16 weight memory, network calls per chunk).

A test split is refused here: nothing in W3 may log a ``test_*`` run before
PREREGISTRATION.md is approved (DECISIONS.md D11), and operator choice is val only.

Pure stdlib: it builds the argv; the caller runs it (or prints it).
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WORKSTREAM = "w3"
ALLOWED_SPLITS = ("train", "val", "none")  # "none": a toy / wiring run that reads no data split
REPORT_KEYS = (
    "params",
    "fp16_weight_bytes",
    "network_calls_per_chunk",
    "rows_per_call",
    "operator",
    "n_active",
)


def experiment(short_name: str) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", short_name):
        raise ValueError(f"short name must be lower-case [a-z0-9._-], got {short_name!r}")
    return f"synergy/{WORKSTREAM}/{short_name}"


def run_params(executor_cfg, dagger_cfg=None, schedule=None, report: dict | None = None) -> dict:
    """What a tracked run logs as parameters."""
    out = dict(executor_cfg.as_params())
    out["executor.outside_plan"] = "; ".join(executor_cfg.outside_plan()) or "none"
    if dagger_cfg is not None:
        out.update(dagger_cfg.as_params())
    if schedule is not None:
        out.update(schedule.as_params())
    if report is not None:
        out.update({f"report.{k}": report[k] for k in REPORT_KEYS})
    return out


def track_argv(
    short_name: str,
    run_name: str,
    params: dict,
    metrics: dict,
    *,
    git_commit: str,
    split: str,
    seed: int,
    prereg: str = "none",
    device: str = "cpu",
    task_id: str | None = None,
    status: str = "ok",
    phase: str = "S1",
    extra_tags: dict | None = None,
    artifacts: tuple = (),
    repo: Path = REPO,
) -> list[str]:
    if split not in ALLOWED_SPLITS:
        raise ValueError(
            f"split must be one of {ALLOWED_SPLITS} (no test split in W3 runs), got {split!r}"
        )
    for key in ("executor.p_drop", "executor.euler_steps", "executor.hidden", "executor.depth"):
        if key not in params:
            raise ValueError(f"a tracked executor run must log {key} (use track.run_params)")
    tags = {
        "git_commit": git_commit,
        "split": split,
        "seed": str(seed),
        "prereg": prereg,
        "device": device,
        **(extra_tags or {}),
    }
    if task_id:
        tags["task_id"] = task_id
    argv = [
        "bash",
        str(repo / "scripts" / "track.sh"),
        "log",
        "--experiment",
        experiment(short_name),
        "--run-name",
        run_name,
        "--phase",
        phase,
        "--status",
        status,
    ]
    for k in sorted(tags):
        argv += ["--tag", f"{k}={tags[k]}"]
    for k in sorted(params):
        argv += ["--param", f"{k}={params[k]}"]
    for k in sorted(metrics):
        argv += ["--metric", f"{k}={metrics[k]}"]
    for a in artifacts:
        argv += ["--artifact", str(a)]
    return argv
