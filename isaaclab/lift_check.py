"""make isaaclab.check — the stock Isaac Lab Franka lift task, headless, on the GPU.

    isaaclab.sh -p lift_check.py --headless [--task Isaac-Lift-Cube-Franka-v0]
                                 [--num_envs 16] [--steps 60] [--device cuda:0]

Proves, in one Kit boot, that the Isaac Lab install in brainstack-isaaclab is
usable for RL rather than just importable:

  1. import   isaaclab_tasks registers the task id (gym registry)
  2. create   gym.make builds the ManagerBasedRLEnv on the requested device
  3. reset    returns a finite policy observation of shape (num_envs, obs_dim)
  4. step     --steps steps of uniform random actions: finite obs and rewards,
              the episode counters advance and the robot's joints MOVE
              (a sim that never steps returns the reset obs forever and exits 0)

Prints one ``ISAACLAB_CHECK_SUMMARY: {json}`` line and then ``ISAACLAB_CHECK_OK``
on success, ``ISAACLAB_CHECK_FAIL: <reason>`` and exit 1 otherwise. The wrapper
greps for the marker: Kit can exit 0 after a failure.

The pure part (``evaluate``) is importable without Kit, for the offline test.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time

DEFAULT_TASK = "Isaac-Lift-Cube-Franka-v0"
# Joint travel below this (max |q_t - q_0| over all envs and joints, rad) means
# the articulation was not simulated: random actions on a Franka move it by
# tenths of a radian within a second of sim time.
MIN_JOINT_TRAVEL = 1e-3


def evaluate(stats: dict) -> list[str]:
    """Return the list of failed criteria for a run's stats (empty = pass).

    ``stats`` keys: num_envs, steps_requested, steps_done, obs_shape (list),
    obs_finite, reward_shape (list), reward_finite, joint_travel, device,
    episode_len_max.
    """
    problems = []
    n = stats.get("num_envs")
    if stats.get("steps_done") != stats.get("steps_requested"):
        problems.append(f"stepped {stats.get('steps_done')} of {stats.get('steps_requested')} steps")
    obs_shape = stats.get("obs_shape") or []
    if len(obs_shape) != 2 or obs_shape[0] != n or obs_shape[1] <= 0:
        problems.append(f"policy obs shape {obs_shape}, expected ({n}, >0)")
    if not stats.get("obs_finite"):
        problems.append("non-finite policy observation")
    if list(stats.get("reward_shape") or []) != [n]:
        problems.append(f"reward shape {stats.get('reward_shape')}, expected [{n}]")
    if not stats.get("reward_finite"):
        problems.append("non-finite reward")
    travel = stats.get("joint_travel")
    if travel is None or not math.isfinite(travel) or travel < MIN_JOINT_TRAVEL:
        problems.append(f"joint travel {travel} rad < {MIN_JOINT_TRAVEL}: the robot did not move")
    if not str(stats.get("device", "")).startswith("cuda"):
        problems.append(f"env device {stats.get('device')!r} is not a GPU")
    if not stats.get("episode_len_max"):
        problems.append("episode length buffer never advanced")
    return problems


def _parse():
    from isaaclab_tasks.utils import add_launcher_args, setup_preset_cli

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    add_launcher_args(parser)
    args, hydra_args = setup_preset_cli(parser)
    sys.argv = [sys.argv[0]] + hydra_args
    return args


def main() -> int:
    t0 = time.time()
    args = _parse()

    import gymnasium as gym
    import torch

    import isaaclab_tasks  # noqa: F401  (registers the gym ids)
    from isaaclab_tasks.utils import launch_simulation, resolve_task_config

    if args.task not in gym.registry:
        print(f"ISAACLAB_CHECK_FAIL: {args.task} is not registered by isaaclab_tasks", flush=True)
        return 1
    print(f"[check] import: {args.task} registered", flush=True)

    torch.manual_seed(args.seed)
    env_cfg, _ = resolve_task_config(args.task, "")
    stats: dict = {"task": args.task, "num_envs": args.num_envs, "steps_requested": args.steps}
    # Kit's app.close() (the context manager's exit) can end the process, so the
    # verdict is printed INSIDE the block, and an exception is reported there too
    # (otherwise it is swallowed and Kit exits 0 — seen on the first GPU run).
    rc = 1
    with launch_simulation(env_cfg, args):
        try:
            rc = _run(env_cfg, args, stats, t0)
        except Exception as exc:
            import traceback

            traceback.print_exc()
            print(f"ISAACLAB_CHECK_FAIL: {type(exc).__name__}: {exc}", flush=True)
            rc = 1
        sys.stdout.flush()
    return rc


def _run(env_cfg, args, stats: dict, t0: float) -> int:
    import gymnasium as gym
    import torch

    env_cfg.scene.num_envs = args.num_envs
    if args.device is not None:
        env_cfg.sim.device = args.device
    env_cfg.seed = args.seed
    boot_s = time.time() - t0
    env = gym.make(args.task, cfg=env_cfg)
    uenv = env.unwrapped
    stats["device"] = str(uenv.device)
    stats["physics_dt"] = float(uenv.physics_dt)
    stats["step_dt"] = float(uenv.step_dt)
    print(f"[check] create: obs space {env.observation_space}, action space {env.action_space}", flush=True)

    obs, _ = env.reset(seed=args.seed)
    policy = obs["policy"]
    robot = uenv.scene["robot"]
    q0 = robot.data.joint_pos.torch.clone() if hasattr(robot.data.joint_pos, "torch") else robot.data.joint_pos.clone()
    stats["reset_obs_shape"] = list(policy.shape)
    print(f"[check] reset: policy obs {tuple(policy.shape)}", flush=True)

    travel = 0.0
    finite_obs = bool(torch.isfinite(policy).all())
    finite_rew = True
    rew = None
    ep_len_max = 0
    steps_done = 0
    t_step = time.time()
    with torch.inference_mode():
        for _ in range(args.steps):
            act = 2 * torch.rand(env.action_space.shape, device=uenv.device) - 1
            obs, rew, terminated, truncated, _ = env.step(act)
            steps_done += 1
            policy = obs["policy"]
            finite_obs = finite_obs and bool(torch.isfinite(policy).all())
            finite_rew = finite_rew and bool(torch.isfinite(rew).all())
            q = robot.data.joint_pos
            q = q.torch if hasattr(q, "torch") else q
            travel = max(travel, float((q - q0).abs().max()))
            ep_len_max = max(ep_len_max, int(uenv.episode_length_buf.max()))
    step_s = time.time() - t_step
    stats.update({
        "steps_done": steps_done,
        "obs_shape": list(policy.shape),
        "obs_finite": finite_obs,
        "reward_shape": list(rew.shape) if rew is not None else [],
        "reward_finite": finite_rew,
        "reward_mean_last": float(rew.mean()) if rew is not None else None,
        "joint_travel": travel,
        "episode_len_max": ep_len_max,
        "boot_s": round(boot_s, 1),
        "step_s": round(step_s, 2),
        "env_steps_per_s": round(steps_done * args.num_envs / step_s, 1) if step_s > 0 else None,
    })
    try:
        stats["gpu_mem_max_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        stats["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception as exc:  # informative only
        stats["gpu_mem_note"] = repr(exc)

    # Verdict before env.close(): a crash in teardown must not eat it.
    problems = evaluate(stats)
    print("ISAACLAB_CHECK_SUMMARY: " + json.dumps(stats, sort_keys=True), flush=True)
    if problems:
        print("ISAACLAB_CHECK_FAIL: " + "; ".join(problems), flush=True)
    else:
        print(f"ISAACLAB_CHECK_OK: {args.task} imported, reset and stepped {steps_done}x{args.num_envs} "
              f"envs on {stats['device']} (joint travel {travel:.3f} rad)", flush=True)
    env.close()
    return 1 if problems else 0


if __name__ == "__main__":
    try:
        rc = main()
    except Exception as exc:  # report, then let the marker decide
        import traceback

        traceback.print_exc()
        print(f"ISAACLAB_CHECK_FAIL: {type(exc).__name__}: {exc}", flush=True)
        rc = 1
    sys.stdout.flush()
    # Kit's shutdown can hang or segfault after a clean run; the marker is printed.
    import os

    os._exit(rc)
