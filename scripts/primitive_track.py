#!/usr/bin/env python3
"""Log a tracked PPO run on a Synergy primitive env to MLflow `synergy/w1/franka-<primitive>-ref`.

    python3 scripts/primitive_track.py --primitive transport|tilt|push|press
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
A press run also carries tag `force_evidence=t_99625caa` and param `force_signal` (the
validated `force.normal_force` sample its post-condition reads, DECISIONS D23 / D41).

    python3 scripts/primitive_track.py --primitive transport|tilt --off-axis
                                       [--eval-log logs/primitive_offaxis_<p>.log] [--task-id t_x]

logs ONE off-axis diagnostic run (`scripts/primitive.sh eval ... --off-axis`) of a saved
teacher to `synergy/w1/franka-<primitive>-offaxis`: no training is read or implied. Tags:
git commit, checkpoint sha256, device, reward, split, prereg, seed (the val block). Metrics:
the val score and the `oa_object_*` (measured object motion) and `oa_action_*` (commanded arm
action) statistics. Artifacts: the summary JSON and the per-episode `.npz`. Refuses (exit 2)
a log without the diagnostic, a dirty or unknown commit, a split other than val, a checkpoint
whose sha256 is not the one isaaclab/README.md lists, and a per-episode file that is missing,
has another sha256 or does not reproduce the summary.

    python3 scripts/primitive_track.py --primitive transport|tilt --hold-still
                                       [--eval-log logs/primitive_holdstill_<p>.log] [--task-id t_x]

logs the hold-still baseline of that diagnostic (`scripts/primitive.sh eval ... --hold-still`:
no policy, zero arm action, gripper closed) to the same `-offaxis` experiment, tagged
`teacher=hold-still`, `policy=hold-still`, `reward=none`; there is no checkpoint to hash.

A v2 hand-written teacher (`--reward handwritten-v2` at training and at eval, DECISIONS.md
D19 as for the reference) goes to `synergy/w1/franka-<primitive>-ref-v2`; its off-axis run
goes to the `-offaxis` experiment and must carry the sha256 of the README table headed
`| handwritten-v2 | transport | tilt |`. The reference experiment holds `handwritten` only.

The off-axis run of an Eureka winner (`--reward eureka:<reward sha256[:12]>`, D48) goes to the
same `-offaxis` experiment under its own table, `| eureka:<sha12> | transport | tilt |`. Its
training is tracked by the Eureka harness, never here.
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
PRIMITIVES = ("transport", "tilt", "push", "press")
OFF_AXIS_PRIMITIVES = ("transport", "tilt")  # the diagnostic measures a HELD object
# Press is scored on the validated contact-force signal (DECISIONS D23, D41): its tracked run
# names the helper and links the independent verification (t_99625caa).
PRESS_FORCE_HELPER = 'force.normal_force(reduce="last", require_filtered=True), two finger sensors filtered against the slab'
PRESS_FORCE_EVIDENCE = "t_99625caa"
REWARD = "handwritten"  # the reference (v1); the other hand-written tags are v2 teachers
HOLD_STILL = "hold-still"  # primitive_eval.HOLD_STILL
NO_REWARD = "none"  # primitive_eval.NO_REWARD
EUREKA_REWARD = re.compile(r"eureka:[0-9a-f]{12}")  # the harness's reward tag
TRAIN_SEED_DEFAULT = 42  # LiftCubePPORunnerCfg.seed, used when the run passed no --seed
STEPS_PER_ENV = 24  # LiftCubePPORunnerCfg.num_steps_per_env


def experiment(primitive: str, reward: str = REWARD) -> str:
    """The reference teacher's experiment, or `-ref-v2` for a v2 hand-written reward."""
    return f"synergy/w1/franka-{primitive}-ref" + ("" if reward == REWARD else "-v2")


def offaxis_experiment(primitive: str) -> str:
    return f"synergy/w1/franka-{primitive}-offaxis"


def _primitive_eval(repo: Path):
    """isaaclab/primitive_eval.py (numpy only on the host): the summary and hash code."""
    for path in (repo / "isaaclab", repo):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    import primitive_eval

    return primitive_eval


def reward_tags(repo: Path) -> tuple[str, ...]:
    """The hand-written reward tags a tracked teacher may carry (primitive_lab.REWARD_TAGS)."""
    _primitive_eval(repo)
    import primitive_lab

    return tuple(primitive_lab.REWARD_TAGS)


def reward_spec(repo: Path, primitive: str, reward: str) -> str | None:
    """What a v2 reward adds to the reference, as one JSON string (None for the reference)."""
    if reward == REWARD:
        return None
    _primitive_eval(repo)
    import primitive_lab

    return json.dumps(primitive_lab.REWARD_V2_SPECS[reward][primitive], sort_keys=True)


class LogError(ValueError):
    pass


def tag_param_metric_argv(tags: dict, params: dict, metrics: dict) -> list[str]:
    """track.sh flags. A metric with no value (None: e.g. the median error of a run in which
    no episode is held at the scored step) is not logged as a number; its name goes to the
    param `metrics_undefined`, so the gap is visible and not a crash or a fake 0."""
    undefined = sorted(k for k, v in metrics.items() if v is None)
    if undefined:
        params = params | {"metrics_undefined": ",".join(undefined)}
    argv = []
    for k in sorted(tags):
        argv += ["--tag", f"{k}={tags[k]}"]
    for k in sorted(params):
        argv += ["--param", f"{k}={params[k]}"]
    for k in sorted(metrics):
        if metrics[k] is not None:
            argv += ["--metric", f"{k}={metrics[k]}"]
    return argv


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
        # what primitive_train.py printed it trains on (the reference when the line is absent)
        "reward": (
            re.findall(r"^PRIMITIVE_TRAIN: reward=(\S+)", text, flags=re.MULTILINE) or [REWARD]
        )[-1],
        "num_envs": _arg(run["args"], "--num_envs", "--num-envs"),
        # the cap on the action std (push and press since D51); None = no cap
        "max_std": (
            re.findall(r"^PRIMITIVE_TRAIN: .*\bmax_std=(\S+)", text, flags=re.MULTILINE) or [None]
        )[-1],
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
    reward = s["reward"]
    if reward not in reward_tags(repo):
        raise LogError(
            f"reward tag {reward!r}: tracked teachers are hand-written only {reward_tags(repo)}"
        )
    if train["reward"] != reward:
        raise LogError(
            f"the training ran on reward {train['reward']!r}, the eval is tagged {reward!r}"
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
    if primitive == "press":
        tags["force_evidence"] = PRESS_FORCE_EVIDENCE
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
        "ppo": "LiftCubePPORunnerCfg+std_type=log"
        + (f"+max_std={train['max_std']}" if train.get("max_std") else ""),
        "action": "tcp-delta-pose+gripper",
        "checkpoint": train["checkpoint"],
        "tolerance": s["tolerance"],
        "error_unit": s["error_unit"],
        "scored_at_step": s["scored_at_step"],
        "train_args": " ".join(train["args"]) or "task defaults",
    }
    if store:
        params["checkpoint_store"] = store
    if primitive == "press":
        params["force_signal"] = PRESS_FORCE_HELPER
    spec = reward_spec(repo, primitive, reward)
    if spec is not None:
        params["reward_added_to_reference"] = spec

    argv = [
        "bash",
        str(repo / "scripts" / "track.sh"),
        "log",
        "--experiment",
        experiment(primitive, reward),
        "--run-name",
        ("ref" if reward == REWARD else reward)
        + f"-ppo-seed{train['seed']}"
        + (f"-{task_id}" if task_id else ""),
        "--phase",
        "S1",
        "--status",
        "finished",
    ]
    argv += tag_param_metric_argv(tags, params, metrics)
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


def offaxis_argv(
    primitive: str,
    ev: dict,
    task_id: str | None = None,
    store: str | None = None,
    repo: Path = REPO,
    host_store: str | Path | None = None,
    hold_still: bool = False,
) -> list[str]:
    """The `scripts/track.sh log` argv of one finished off-axis diagnostic run.

    `host_store` is where the container's /checkpoints lives on this host (the per-episode
    file is re-read from there and must reproduce the summary). `hold_still`: the run must be
    the hold-still baseline (no policy, no checkpoint, reward none); without it, it must not."""
    pe = _primitive_eval(repo)
    s, tags = ev["summary"], dict(ev["tracking"]["tags"])
    if s["primitive"] != primitive:
        raise LogError(f"the log is a {s['primitive']!r} run, not {primitive!r}")
    if "off_axis" not in s or "off_axis_run" not in s:
        raise LogError("the log has no off-axis diagnostic (run the eval with --off-axis)")
    if s["split"] != "val":
        raise LogError(f"the run used split {s['split']!r}: the diagnostic is tracked on val only")
    reward = s["reward"]
    is_baseline = s.get("policy") == HOLD_STILL
    if is_baseline != hold_still or ("policy" in s and not is_baseline):
        raise LogError(
            f"policy {s.get('policy')!r}: "
            + ("not a hold-still baseline run" if hold_still else "use --hold-still for a baseline")
        )
    if hold_still:
        if reward != NO_REWARD or s.get("checkpoint") or "checkpoint_sha256" in s:
            raise LogError(
                f"a hold-still baseline has reward {NO_REWARD!r} and no checkpoint "
                f"(got reward {reward!r}, checkpoint {s.get('checkpoint')!r})"
            )
    elif reward not in reward_tags(repo) and not EUREKA_REWARD.fullmatch(reward):
        raise LogError(
            f"reward tag {reward!r}: neither hand-written {reward_tags(repo)} nor eureka:<sha12>"
        )
    commit = ev["run"]["commit"]
    if commit == "unknown" or commit.endswith("-dirty") or s.get("git_commit") != commit:
        raise LogError(f"git commit {commit!r} / {s.get('git_commit')!r}: not one clean commit")
    if not hold_still:
        try:
            listed = pe.readme_checkpoint_sha256(
                primitive, repo / "isaaclab" / "README.md", pe.readme_label(reward)
            )
        except (ValueError, OSError) as exc:
            raise LogError(str(exc)) from exc
        if s.get("checkpoint_sha256") != listed:
            raise LogError(
                f"checkpoint sha256 {s.get('checkpoint_sha256')!r} is not the {primitive} "
                f"{reward} teacher's in isaaclab/README.md ({listed})"
            )
    oa, run = s["off_axis"], s["off_axis_run"]
    if oa["primitive"] != primitive or oa["episodes"] != s["episodes"]:
        raise LogError("the off-axis summary is not of this run's episodes")
    per_episode = run["per_episode_file"]
    if not per_episode.startswith("/checkpoints/"):
        raise LogError(f"per-episode file {per_episode!r} is not under /checkpoints")
    host_file = (
        Path(host_store or "/mnt/nas/checkpoints/brainstack") / per_episode[len("/checkpoints/") :]
    )
    try:
        if pe.file_sha256(host_file) != run["per_episode_sha256"]:
            raise LogError(f"{host_file} is not the per-episode file of this run (sha256 differs)")
        if not pe.off_axis_reproduces(oa, pe.load_per_episode(host_file)):
            raise LogError(f"{host_file} does not reproduce the off-axis summary")
    except (OSError, KeyError, ValueError) as exc:
        if isinstance(exc, LogError):
            raise
        raise LogError(f"per-episode file {host_file}: {type(exc).__name__}: {exc}") from exc

    teacher = HOLD_STILL if hold_still else ("reference" if reward == REWARD else reward) + "-ppo"
    tags.update(eval_seed=str(s["seed"]), eval_git_commit=commit, teacher=teacher)
    if task_id:
        tags["task_id"] = task_id
    metrics = dict(ev["tracking"]["metrics"])
    metrics.update(
        eval_wall_s=ev["wall_s"],
        gpu_hours=round(ev["wall_s"] / 3600.0, 4),
        ever_success=s["ever_success"],
        error_median=s["error_median"],
        oa_action_readback_max_abs_diff=run["arm_action_readback_max_abs_diff"],
    )
    params = {
        "checkpoint": s["checkpoint"] or "none",
        "action": "tcp-delta-pose+gripper",
        "actions": run["actions"],
        "arm_action_scale": run["arm_action_scale"],
        "arm_action_max_delta": run["arm_action_max_delta"],
        "tolerance": s["tolerance"],
        "error_unit": s["error_unit"],
        "scored_at_step": s["scored_at_step"],
        "off_axis_schema": oa["schema"],
        "per_episode_sha256": run["per_episode_sha256"],
        "object_frame": oa["object_motion"]["frame"],
        "action_frame": oa["arm_action"]["frame"],
    }
    if store:
        params["checkpoint_store"] = store
    argv = [
        "bash",
        str(repo / "scripts" / "track.sh"),
        "log",
        "--experiment",
        offaxis_experiment(primitive),
        "--run-name",
        ("holdstill" if hold_still else "offaxis" if reward == REWARD else f"offaxis-{reward}")
        + f"-val-seed{s['seed']}"
        + (f"-{task_id}" if task_id else ""),
        "--phase",
        "S1",
        "--status",
        "finished",
    ]
    argv += tag_param_metric_argv(tags, params, metrics)
    for artifact in (per_episode[: -len(".npz")] + ".json", per_episode):
        argv += ["--artifact", artifact]
    return argv


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--primitive", required=True, choices=PRIMITIVES)
    ap.add_argument("--train-log")
    ap.add_argument("--eval-log")
    ap.add_argument("--task-id")
    ap.add_argument("--store", help="where /checkpoints lives on the host (recorded as a param)")
    ap.add_argument("--print", action="store_true")
    ap.add_argument(
        "--off-axis",
        action="store_true",
        help="log an off-axis diagnostic run (logs/primitive_offaxis_<p>.log) instead",
    )
    ap.add_argument(
        "--hold-still",
        action="store_true",
        help="log the hold-still baseline of the diagnostic (logs/primitive_holdstill_<p>.log)",
    )
    a = ap.parse_args(argv)
    if (a.off_axis or a.hold_still) and a.primitive not in OFF_AXIS_PRIMITIVES:
        print(
            f"primitive track: refused — the off-axis diagnostic is for {OFF_AXIS_PRIMITIVES} only",
            file=sys.stderr,
        )
        return 2
    if a.off_axis or a.hold_still:
        tag = "holdstill" if a.hold_still else "offaxis"
        log = Path(a.eval_log or REPO / "logs" / f"primitive_{tag}_{a.primitive}.log")
        try:
            cmd = offaxis_argv(
                a.primitive,
                read_eval(log.read_text(errors="replace")),
                a.task_id,
                a.store,
                host_store=os.environ.get("NAS_CHECKPOINTS"),
                hold_still=a.hold_still,
            )
        except (LogError, OSError) as exc:
            print(f"primitive track: refused — {exc}", file=sys.stderr)
            return 2
        if a.print:
            print(json.dumps(cmd))
            return 0
        return subprocess.call(cmd)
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
