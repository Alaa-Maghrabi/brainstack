"""State-restore fidelity of the executor's teacher adapter, headless, on the GPU.

    isaaclab.sh -p executor_restore_check.py --headless --task Isaac-Synergy-Transport-Franka-v0
                [--num_envs 4096] [--seed 0] [--warm-steps 32] [--amplitude 1.0]
                [--out /checkpoints/....json]

`executor_teacher.TeacherAdapter` rolls each teacher 16 steps in the student's own envs and
then restores them. This run says whether that restore is good enough, against the
tolerances committed in `executor_teacher.py` BEFORE this script was ever run
(`RESTORE_STATIC_TOL`, `RESTORE_REPLAY_TOL`, `TEACHER_INPUT_TOL`). One Kit boot, one env
(the task's held-object scene with the release termination removed, `dagger_env_cfg`):

  1. teacher input   `executor_teacher.teacher_input` rebuilt from simulator state against
                     the env's own 48-value observation, at the reset and after every warm
                     step (zero motion, gripper closed)
  2. from the reset  snapshot, 16 steps of seeded random arm actions, restore, read back
                     (static), the same 16 steps again (replay), restore, read back
  3. after the warm steps   the same, from a settled grasp

No policy is loaded, nothing is trained, no pour or wipe scene is opened, train / val seeds
only. Prints `EXECUTOR_RESTORE_SUMMARY: {json}` then `EXECUTOR_RESTORE_OK` or
`EXECUTOR_RESTORE_FAIL: <reasons>` (exit 1) inside the launch block. A FAIL means: do not
distil through the adapter; fix `IsaacHeldObjectPort` (snapshot / restore / `_refresh`)
or bring the result to Alaa. The tolerances are not to be changed to make it pass.

Everything after the env exists is `executor_check_lib.run_check` (offline-tested on a
fake port); `_run` only builds the env.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import executor_check_lib as check_lib  # noqa: E402  (Kit-free)
import primitive_eval  # noqa: E402  (Kit-free)
import primitive_lab as lab  # noqa: E402  (Isaac-Lab-free)


def _parse():
    from isaaclab_tasks.utils import add_launcher_args, setup_preset_cli

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--task", required=True, choices=sorted(lab.TASKS.values()))
    p.add_argument("--num_envs", type=int, default=4096)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warm-steps", type=int, default=check_lib.WARM_STEPS)
    p.add_argument("--amplitude", type=float, default=check_lib.AMPLITUDE)
    p.add_argument("--commit", default="unknown")
    p.add_argument("--out", default=None, help="write the summary JSON here (container path)")
    add_launcher_args(p)
    args, hydra_args = setup_preset_cli(p)
    sys.argv = [sys.argv[0]] + hydra_args
    return args


def main() -> int:
    t0 = time.time()
    args = _parse()
    try:
        split = primitive_eval.check_seed(args.seed)
    except ValueError as exc:
        print(f"EXECUTOR_RESTORE_FAIL: {exc}", flush=True)
        return 2
    import primitive_envs  # noqa: F401  (registers the gym ids)
    from isaaclab_tasks.utils import launch_simulation, resolve_task_config

    env_cfg, _ = resolve_task_config(args.task, "rsl_rl_cfg_entry_point")
    rc = 1
    with launch_simulation(env_cfg, args):
        try:
            rc = _run(env_cfg, args, split, t0)
        except Exception as exc:
            import traceback

            traceback.print_exc()
            print(f"EXECUTOR_RESTORE_FAIL: {type(exc).__name__}: {exc}", flush=True)
            rc = 1
        sys.stdout.flush()
    return rc


def _run(env_cfg, args, split: str, t0: float) -> int:
    import gymnasium as gym

    import executor_teacher
    import primitive_mdp

    env_cfg = executor_teacher.dagger_env_cfg(env_cfg)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    if args.device is not None:
        env_cfg.sim.device = args.device
    env = gym.make(args.task, cfg=env_cfg)
    uenv = env.unwrapped
    port = executor_teacher.IsaacHeldObjectPort(uenv, primitive_mdp)
    rc = check_lib.run_check(
        port,
        env_view=check_lib.EnvView(uenv, env_cfg.primitive),
        args=args,
        split=split,
        t0=t0,
    )
    env.close()
    return rc


if __name__ == "__main__":
    try:
        rc = main()
    except Exception as exc:
        import traceback

        traceback.print_exc()
        print(f"EXECUTOR_RESTORE_FAIL: {type(exc).__name__}: {exc}", flush=True)
        rc = 1
    sys.stdout.flush()
    os._exit(rc)
