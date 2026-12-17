"""RSL-RL PPO on a Synergy primitive env (make isaaclab.prim.train).

    isaaclab.sh -p primitive_train.py --task Isaac-Synergy-Transport-Franka-v0 --headless
                [--num_envs 4096] [--max_iterations 1500] [--seed 42] [train.py args...]
                [--reward handwritten|handwritten-v2|handwritten-push-v2]

Isaac Lab's own `scripts/reinforcement_learning/rsl_rl/train.py`, unchanged, run in this
process after `primitive_envs` registered the two gym ids (upstream only imports
`isaaclab_tasks`). The agent config is the task's `rsl_rl_cfg_entry_point`
(`primitive_envs.*PPORunnerCfg`: stock lift PPO + log std, DECISIONS.md D13/D20) and the
reward is the env's hand-written reference (`reward=handwritten`, D19); both are saved by
upstream in `<run>/params/{agent,env}.yaml`.

`--reward` (this script's own flag, removed before upstream parses the rest) picks the
hand-written reward: the reference (default) or `handwritten-v2` (`primitive_lab.REWARD_V2`).

The training seed must belong to the `train` block of synergy/splits.py (default 42).
Any of the four gym ids of `primitive_lab.ALL_TASKS` may be trained; press has the reference
reward only (D41), push also `handwritten-push-v2` (D51).
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import primitive_lab as lab  # noqa: E402
from synergy import splits  # noqa: E402  (primitive_lab put the tree root on sys.path)

UPSTREAM = (
    Path(os.environ.get("ISAACLAB_PATH", "/opt/IsaacLab"))
    / "scripts/reinforcement_learning/rsl_rl/train.py"
)


def cli_value(argv: list[str], flag: str) -> str | None:
    """Value of `--flag V` / `--flag=V` in argv (last one wins), else None."""
    value = None
    for i, a in enumerate(argv):
        if a == flag and i + 1 < len(argv):
            value = argv[i + 1]
        elif a.startswith(flag + "="):
            value = a.split("=", 1)[1]
    return value


def check_argv(argv: list[str]) -> str | None:
    """None when the run may start, else why not."""
    task = cli_value(argv, "--task")
    if task not in lab.ALL_TASKS.values():
        return f"--task must be one of {sorted(lab.ALL_TASKS.values())}, got {task!r}"
    seed = cli_value(argv, "--seed")
    if seed is not None:
        try:
            split = splits.split_of(int(seed))
        except ValueError as exc:
            return str(exc)
        if split != "train":
            return f"--seed {seed} belongs to {split!r}: training uses the train block [0, {splits.SEED_BLOCK})"
    reward = cli_value(argv, "--reward")
    if reward is not None and reward not in lab.REWARD_TAGS:
        return f"--reward must be one of {list(lab.REWARD_TAGS)}, got {reward!r}"
    primitive = {v: k for k, v in lab.ALL_TASKS.items()}[task]
    if reward in lab.REWARD_V2_SPECS and primitive not in lab.REWARD_V2_SPECS[reward]:
        if reward == lab.REWARD_TAG_PUSH_V2:
            why = "DECISIONS.md D51: push only"
        elif primitive in lab.CONTACT_TASKS:
            why = "a held-object reward; push and press have the reference only, D41, and push D51"
        else:
            why = "DECISIONS.md D37: tilt only"
        return f"--reward {reward} has no {primitive} variant ({why})"
    return None


def strip_flag(argv: list[str], flag: str) -> list[str]:
    """argv without `--flag V` / `--flag=V` (upstream's parser does not know the flag)."""
    out, skip = [], False
    for a in argv:
        if skip:
            skip = False
        elif a == flag:
            skip = True
        elif not a.startswith(flag + "="):
            out.append(a)
    return out


def main() -> int:
    problem = check_argv(sys.argv[1:])
    if problem:
        print(f"PRIMITIVE_TRAIN_FAIL: {problem}", flush=True)
        return 2
    reward = cli_value(sys.argv[1:], "--reward") or lab.REWARD_TAG
    sys.argv[1:] = strip_flag(sys.argv[1:], "--reward")
    import primitive_envs  # registers the gym ids before upstream resolves --task

    primitive_envs.select_reward(reward)
    task = cli_value(sys.argv[1:], "--task")
    cap = f"max_std={lab.PPO_CONTACT_MAX_STD} " if task in lab.CONTACT_TASKS.values() else ""
    print(
        f"PRIMITIVE_TRAIN: reward={reward} std_type={lab.PPO_STD_TYPE} {cap}task={task}",
        flush=True,
    )
    sys.path.insert(0, str(UPSTREAM.parent))  # upstream imports its sibling cli_args.py
    sys.argv[0] = str(UPSTREAM)
    runpy.run_path(str(UPSTREAM), run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())
