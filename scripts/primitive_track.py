#!/usr/bin/env python3
"""Log a tracked PPO run on a Synergy primitive env to MLflow `synergy/w1/franka-<primitive>-ref`.

    python3 scripts/primitive_track.py --primitive transport|tilt
                                       [--train-log logs/primitive_train_<p>.log]
                                       [--eval-log logs/primitive_eval_<p>.log]
                                       [--task-id t_x] [--store TEXT] [--print]

Reads the two logs `scripts/primitive.sh train` and `... eval` wrote and runs
`scripts/track.sh log` with one run: the training (env steps, wall-clock, GPU-hours, last
iteration) and its val score (seed block 1,000,000, Wilson 95% CI). Tags per the v2 brief:
git commit, seed (training), split, prereg (``none`` until PREREGISTRATION.md is approved),
and ``reward=handwritten`` (DECISIONS.md D19: a reference and backup teacher, never Eureka
or H3 evidence). Artifacts: the eval summary, the checkpoint and the run's params yaml.

Refuses (exit 2) a pair of logs that is not ONE finished run: no PRIMITIVE_TRAIN_OK /
PRIMITIVE_EVAL_OK, an eval of another checkpoint, another primitive, a split other than
val, a reward other than handwritten. `--print` prints the argv instead of running it.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PRIMITIVES = ("transport", "tilt")
REWARD = "handwritten"
TRAIN_SEED_DEFAULT = 42  # LiftCubePPORunnerCfg.seed, used when the run passed no --seed
STEPS_PER_ENV = 24  # LiftCubePPORunnerCfg.num_steps_per_env


def experiment(primitive: str) -> str:
    return f"synergy/w1/franka-{primitive}-ref"


class LogError(ValueError):
    pass


def _last(pattern: str, text: str, what: str, cast=str):
    found = re.findall(pattern, text, flags=re.MULTILINE)
    if not found:
        raise LogError(f"no {what} in the log")
    return cast(found[-1])


def _run_line(text: str, mode: str) -> dict:
    line = _last(r"^PRIMITIVE_RUN: (.*)$", text, "PRIMITIVE_RUN line")
    m = re.fullmatch(r"mode=(\S+) primitive=(\S+) commit=(\S+) args=(.*)", line)
    if not m or m.group(1) != mode:
        raise LogError(f"PRIMITIVE_RUN line is not a {mode} run: {line!r}")
    return {"primitive": m.group(2), "commit": m.group(3), "args": m.group(4).split()}


def _arg(args: list[str], *flags: str) -> str | None:
    value = None
    for i, a in enumerate(args):
        if a in flags and i + 1 < len(args):
            value = args[i + 1]
    return value


def read_train(text: str) -> dict:
    """What the training log says about its run (raises LogError unless it finished)."""
    if not re.search(r"^PRIMITIVE_TRAIN_OK", text, flags=re.MULTILINE):
        raise LogError("no PRIMITIVE_TRAIN_OK: the training did not finish")
    run = _run_line(text, "train")
    done, planned = _last(
        r"Learning iteration (\d+)/(\d+)",
        text,
        "'Learning iteration'",
        lambda t: (int(t[0]), int(t[1])),
    )
    if done != planned - 1:
        raise LogError(f"training stopped at iteration {done} of {planned}")
    out = {
        **run,
        "checkpoint": _last(r"^PRIMITIVE_TRAIN_CKPT: (\S+)$", text, "PRIMITIVE_TRAIN_CKPT"),
        "iterations": planned,
        "env_steps": _last(r"Total steps: (\d+)", text, "'Total steps'", int),
        "wall_s": _last(r"^PRIMITIVE_WALL_S: (\d+)$", text, "PRIMITIVE_WALL_S", int),
        "train_time_s": _last(r"^Training time: ([\d.]+) seconds", text, "'Training time'", float),
        "mean_reward": _last(r"Mean reward: (-?[\d.]+)", text, "'Mean reward'", float),
        "mean_episode_length": _last(
            r"Mean episode length: ([\d.]+)", text, "'Mean episode length'", float
        ),
        "action_std": _last(r"Mean action std: ([\d.]+)", text, "'Mean action std'", float),
        "train_success": _last(
            r"Metrics/primitive/success: ([\d.]+)", text, "train success metric", float
        ),
        "seed": int(_arg(run["args"], "--seed") or TRAIN_SEED_DEFAULT),
        "num_envs": _arg(run["args"], "--num_envs", "--num-envs"),
    }
    if out["num_envs"] is None:
        out["num_envs"] = out["env_steps"] // (STEPS_PER_ENV * planned)
    out["num_envs"] = int(out["num_envs"])
    return out


def read_eval(text: str) -> dict:
    if not re.search(r"^PRIMITIVE_EVAL_OK", text, flags=re.MULTILINE):
        raise LogError("no PRIMITIVE_EVAL_OK: the evaluation did not finish")
    return {
        "run": _run_line(text, "eval"),
        "summary": json.loads(
            _last(r"^PRIMITIVE_EVAL_SUMMARY: (.*)$", text, "PRIMITIVE_EVAL_SUMMARY")
        ),
        "tracking": json.loads(
            _last(r"^PRIMITIVE_EVAL_TRACKING: (.*)$", text, "PRIMITIVE_EVAL_TRACKING")
        ),
        "wall_s": _last(r"^PRIMITIVE_WALL_S: (\d+)$", text, "PRIMITIVE_WALL_S", int),
    }


def track_argv(
    primitive: str,
    train: dict,
    ev: dict,
    task_id: str | None = None,
    store: str | None = None,
    repo: Path = REPO,
) -> list[str]:
    """The `scripts/track.sh log` argv of one finished train + val-eval pair."""
    s, tags = ev["summary"], dict(ev["tracking"]["tags"])
    for name, got in (("train", train["primitive"]), ("eval", s["primitive"])):
        if got != primitive:
            raise LogError(f"the {name} log is a {got!r} run, not {primitive!r}")
    if s["checkpoint"] != train["checkpoint"]:
        raise LogError(
            f"the eval scored {s['checkpoint']}, the training wrote {train['checkpoint']}"
        )
    if s["split"] != "val":
        raise LogError(f"the eval used split {s['split']!r}: tracked runs are scored on val only")
    if s["reward"] != REWARD:
        raise LogError(
            f"reward tag {s['reward']!r}: this experiment holds the {REWARD} reference only"
        )

    # One `seed` tag = the training seed; the val seed block keeps its own tag.
    tags.update(
        git_commit=train["commit"],
        seed=str(train["seed"]),
        train_split="train",
        eval_seed=str(s["seed"]),
        eval_git_commit=ev["run"]["commit"],
    )
    if task_id:
        tags["task_id"] = task_id
    wall = train["wall_s"] + ev["wall_s"]
    metrics = dict(ev["tracking"]["metrics"])
    metrics.update(
        env_steps=train["env_steps"],
        iterations=train["iterations"],
        train_wall_s=train["wall_s"],
        eval_wall_s=ev["wall_s"],
        train_time_s=train["train_time_s"],
        gpu_hours=round(wall / 3600.0, 4),
        final_mean_reward=train["mean_reward"],
        final_mean_episode_length=train["mean_episode_length"],
        final_action_std=train["action_std"],
        final_train_success=train["train_success"],
        ever_success=s["ever_success"],
        error_median=s["error_median"],
    )
    params = {
        "num_envs": train["num_envs"],
        "max_iterations": train["iterations"],
        "num_steps_per_env": STEPS_PER_ENV,
        "ppo": "LiftCubePPORunnerCfg+std_type=log",
        "action": "tcp-delta-pose+gripper",
        "checkpoint": train["checkpoint"],
        "tolerance": s["tolerance"],
        "error_unit": s["error_unit"],
        "scored_at_step": s["scored_at_step"],
        "train_args": " ".join(train["args"]) or "task defaults",
    }
    if store:
        params["checkpoint_store"] = store

    argv = [
        "bash",
        str(repo / "scripts" / "track.sh"),
        "log",
        "--experiment",
        experiment(primitive),
        "--run-name",
        f"ref-ppo-seed{train['seed']}" + (f"-{task_id}" if task_id else ""),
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
    ckpt = Path(train["checkpoint"])
    stem = f"eval_{ckpt.stem}_seed{s['seed']}_n{s['episodes']}.json"
    for artifact in (
        ckpt.parent / stem,
        ckpt,
        ckpt.parent / "params/agent.yaml",
        ckpt.parent / "params/env.yaml",
    ):
        argv += ["--artifact", str(artifact)]
    return argv


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--primitive", required=True, choices=PRIMITIVES)
    ap.add_argument("--train-log")
    ap.add_argument("--eval-log")
    ap.add_argument("--task-id")
    ap.add_argument("--store", help="where /checkpoints lives on the host (recorded as a param)")
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args(argv)
    train_log = Path(a.train_log or REPO / "logs" / f"primitive_train_{a.primitive}.log")
    eval_log = Path(a.eval_log or REPO / "logs" / f"primitive_eval_{a.primitive}.log")
    try:
        cmd = track_argv(
            a.primitive,
            read_train(train_log.read_text(errors="replace")),
            read_eval(eval_log.read_text(errors="replace")),
            a.task_id,
            a.store,
        )
    except (LogError, OSError) as exc:
        print(f"primitive track: refused — {exc}", file=sys.stderr)
        return 2
    if a.print:
        print(json.dumps(cmd))
        return 0
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
