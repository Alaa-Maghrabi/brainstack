"""RSL-RL PPO on press alone or tilt alone with the held stamp (make isaaclab.stamp.prim, D49).

    isaaclab.sh -p stamp_prim_train.py --task Isaac-Synergy-StampPress-Franka-v0 --headless
                [--num_envs 4096] [--max_iterations 1500] [--seed 42]
                [--reward handwritten-stamp-v1] [train.py args...]

Upstream's `train.py`, unchanged, after `stamp_prim_env` registered the ids (as
`primitive_train.py` does for the cube envs). The seed and the episodes' seeds are of the train
block; the reward is hand-written (D19: never Eureka or H3 evidence).
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import stamp_prim_lab as plab  # noqa: E402
from primitive_train import UPSTREAM, cli_value, strip_flag  # noqa: E402
from synergy import splits  # noqa: E402

TRAIN_SEED = 42


def primitive_of(task: str) -> str:
    return next(p for p, t in plab.TASKS.items() if t == task)


def check_argv(argv: list[str]) -> str | None:
    """None when the run may start, else why not."""
    task = cli_value(argv, "--task")
    if task not in plab.TASKS.values():
        return f"--task must be one of {sorted(plab.TASKS.values())}, got {task!r}"
    seed = cli_value(argv, "--seed")
    try:
        split = splits.split_of(int(TRAIN_SEED if seed is None else seed))
    except ValueError as exc:
        return str(exc)
    if split != "train":
        return f"--seed {seed} belongs to {split!r}: training uses the train block"
    reward = cli_value(argv, "--reward")
    tags = plab.REWARD_TAGS[primitive_of(task)]
    if reward is not None and reward not in tags:
        return f"--reward must be one of {list(tags)}, got {reward!r}"
    return None


def main() -> int:
    problem = check_argv(sys.argv[1:])
    if problem:
        print(f"STAMP_PRIM_TRAIN_FAIL: {problem}", flush=True)
        return 2
    primitive = primitive_of(cli_value(sys.argv[1:], "--task"))
    reward = cli_value(sys.argv[1:], "--reward") or plab.REWARD_TAGS[primitive][0]
    sys.argv[1:] = strip_flag(sys.argv[1:], "--reward")
    import stamp_prim_env  # registers the gym ids before upstream resolves --task

    stamp_prim_env.select_reward(primitive, reward)
    print(f"STAMP_PRIM_TRAIN: reward={reward} task={cli_value(sys.argv, '--task')}", flush=True)
    sys.path.insert(0, str(UPSTREAM.parent))  # upstream imports its sibling cli_args.py
    sys.argv[0] = str(UPSTREAM)
    runpy.run_path(str(UPSTREAM), run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())
