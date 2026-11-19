"""PPO on the Isaac Lab Franka lift with an Eureka reward, then the val-split fitness.

Runs INSIDE brainstack-isaaclab, launched by eureka/harness.py (one container per
candidate, the tree bind-mounted read-only at /opt/brainstack-tree):

    /opt/brainstack-tree/eureka/isaac_reward_train.py --headless \
        --reward-file /eureka/runs/<run>/round_1/cand_3/reward.py --expect-sha256 <hex> \
        --mode proxy --num_envs 4096 --max_iterations 750 --seed 42 \
        --val-seed 1000000 --log-dir /eureka/ppo/<run>/r1_c3_<stamp>

What changes vs the stock run (isaaclab/README.md): the reward, and the PPO std
parameterisation. ``env_cfg.rewards`` is replaced by one term (weight 1.0; Isaac Lab's
RewardManager multiplies by step_dt as it does for the stock terms) that evaluates the
candidate on eureka/lift_state.py's state dict; the stock curriculum (which only
re-weights the stock action_rate/joint_vel terms) is removed with them. Observations,
actions, terminations, events and commands are untouched; the stock
LiftCubePPORunnerCfg is untouched except ``configure_agent()``: the actor's Gaussian std
is ``std_type="log"`` (std = exp(param), never negative) instead of rsl_rl's default
``"scalar"`` (std = param, which PPO can push below 0: 7 of lift-r1c's 16 candidates
died on "normal expects all elements of std >= 0.0"). ``--stock-reward`` trains the
STOCK reward + curriculum through this same file, so the stock arm gets the identical
agent config (DECISIONS.md D13).

After training, the SAME process scores the policy on the val split: one seeded reset
of every env (seed from the val block, synergy/splits.py), the deterministic policy,
success = isaaclab/lift_eval.py's PLAN.md 4.3 #4 definition on the last step before
the time-out. The val seed never comes from a test block (asserted). Stage diagnostics
from the state at every val step (not only the final post-condition): episodes whose
TCP came within ``lift_state.REACH_TOL`` of the cube, and episodes where the cube was
held (within ``lift_state.HELD_TOL`` of the TCP) while off the table.

Prints ``EUREKA_TRAIN_RESULT: {json}`` and ``EUREKA_TRAIN_OK`` (the run finished; the
fitness is the result), or ``EUREKA_TRAIN_FAIL: <kind>: <message>`` with
kind = invalid (the static check refused it) | runtime (it raised, or produced NaN).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
sys.path.insert(0, str(TREE / "isaaclab"))

from eureka import lift_state, reward_code, stats  # noqa: E402

DEFAULT_TASK = "Isaac-Lift-Cube-Franka-v0"
VAL_BLOCK = (1_000_000, 2_000_000)   # synergy/splits.py: val = [1_000_000, 2_000_000)
# rsl-rl-lib 5.0.1 GaussianDistribution: "scalar" (std = param, can go < 0) | "log" (std = exp(param)).
PPO_STD_TYPE = "log"


def configure_agent(agent_cfg, max_iterations: int, seed: int):
    """The one place both arms (Eureka candidates and --stock-reward) get their agent config.

    Call after isaaclab_rl's handle_deprecated_rsl_rl_cfg (which builds actor.distribution_cfg
    for rsl-rl >= 5). Everything else stays the stock LiftCubePPORunnerCfg.
    """
    dist = getattr(getattr(agent_cfg, "actor", None), "distribution_cfg", None)
    if dist is None or not hasattr(dist, "std_type"):
        raise RuntimeError("agent_cfg.actor.distribution_cfg.std_type missing: is rsl-rl-lib >= 5 and "
                           "handle_deprecated_rsl_rl_cfg applied?")
    dist.std_type = PPO_STD_TYPE
    agent_cfg.max_iterations = max_iterations
    agent_cfg.seed = seed
    return agent_cfg


def ppo_summary(agent_cfg) -> dict:
    dist = agent_cfg.actor.distribution_cfg
    return {"std_type": dist.std_type, "init_std": getattr(dist, "init_std", None)}


def _parse():
    from isaaclab_tasks.utils import add_launcher_args, setup_preset_cli

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--task", default=DEFAULT_TASK)
    p.add_argument("--reward-file", default=None)
    p.add_argument("--stock-reward", action="store_true",
                   help="train the task's own reward + curriculum (the stock arm), same agent config")
    p.add_argument("--expect-sha256", default=None)
    p.add_argument("--mode", choices=("proxy", "full"), default="proxy")
    p.add_argument("--num_envs", type=int, default=4096)
    p.add_argument("--max_iterations", type=int, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-seed", type=int, required=True)
    p.add_argument("--log-dir", required=True)
    p.add_argument("--stats-points", type=int, default=10)
    add_launcher_args(p)
    args, hydra_args = setup_preset_cli(p)
    sys.argv = [sys.argv[0]] + hydra_args
    return args


def fail(kind: str, msg: str) -> int:
    print(f"EUREKA_TRAIN_FAIL: {kind}: {msg}", flush=True)
    return 1


def main() -> int:
    args = _parse()
    if not VAL_BLOCK[0] <= args.val_seed < VAL_BLOCK[1]:
        return fail("usage", f"--val-seed {args.val_seed} is not in the val block {VAL_BLOCK}")
    if bool(args.stock_reward) == bool(args.reward_file):
        return fail("usage", "give exactly one of --reward-file and --stock-reward")
    if args.stock_reward:
        code, sha = None, "stock"
    else:
        code = Path(args.reward_file).read_text()
        sha = hashlib.sha256(code.encode()).hexdigest()
        if args.expect_sha256 and sha != args.expect_sha256:
            return fail("invalid", f"reward file sha256 {sha} != expected {args.expect_sha256}")
        errors = reward_code.validate(code)
        if errors:
            return fail("invalid", "; ".join(errors))

    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils import launch_simulation, resolve_task_config

    env_cfg, agent_cfg = resolve_task_config(args.task, "rsl_rl_cfg_entry_point")
    rc = 1
    with launch_simulation(env_cfg, args):   # verdict printed INSIDE: app.close() ends the process
        try:
            rc = _run(env_cfg, agent_cfg, args, code, sha)
        except Exception as exc:  # noqa: BLE001
            tb = traceback.format_exc()
            print(tb, flush=True)
            rc = fail("runtime", f"{type(exc).__name__}: {exc} | {' / '.join(tb.strip().splitlines()[-6:])}")
        sys.stdout.flush()
    return rc


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def _run(env_cfg, agent_cfg, args, code: str, sha: str) -> int:
    import importlib.metadata as md

    import gymnasium as gym
    import torch  # noqa: F401  (unused here; kept so the import order of the recorded runs is unchanged)
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab.managers import RewardTermCfg
    from isaaclab.utils import configclass
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

    import lift_eval  # isaaclab/lift_eval.py (tree): score() and wilson() — one success definition

    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, md.version("rsl-rl-lib"))
    agent_cfg = configure_agent(agent_cfg, args.max_iterations, args.seed)
    env_cfg.seed = args.seed
    env_cfg.scene.num_envs = args.num_envs
    if args.device is not None:
        env_cfg.sim.device = args.device

    recorder = None
    if code is not None:
        fn = reward_code.compile_reward(code)
        recorder = stats.RewardRecorder(fn, steps_per_iter=agent_cfg.num_steps_per_env,
                                        success_fn=lift_state.success_now)

        def eureka_reward(env):
            return recorder(lift_state.extract(env))

        @configclass
        class EurekaRewardsCfg:
            eureka = RewardTermCfg(func=eureka_reward, weight=1.0)

        env_cfg.rewards = EurekaRewardsCfg()
        env_cfg.curriculum = None   # stock curriculum only re-weights the removed stock terms
    # else --stock-reward: the task's own rewards + curriculum, untouched
    os.makedirs(args.log_dir, exist_ok=True)
    env_cfg.log_dir = args.log_dir

    env = gym.make(args.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    uenv = env.unwrapped
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=args.log_dir, device=agent_cfg.device)
    t0 = time.time()
    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)
    train_s = time.time() - t0
    ckpts = sorted(glob.glob(os.path.join(args.log_dir, "model_*.pt")), key=os.path.getmtime)
    if recorder is not None:
        recorder.freeze()

    val = _evaluate_val(env, uenv, runner, args.val_seed, lift_eval)
    env_steps = args.num_envs * agent_cfg.num_steps_per_env * args.max_iterations
    result = {
        "ok": True,
        "mode": args.mode,
        "task": args.task,
        "reward_sha256": sha,
        "reward": "stock" if code is None else "candidate",
        "ppo": ppo_summary(agent_cfg),
        "seed": args.seed,
        "val_seed": args.val_seed,
        "num_envs": args.num_envs,
        "num_steps_per_env": agent_cfg.num_steps_per_env,
        "iterations": args.max_iterations,
        "env_steps": env_steps,
        "train_s": round(train_s, 1),
        "env_steps_per_s": round(env_steps / max(train_s, 1e-9)),
        "checkpoint": ckpts[-1] if ckpts else None,
        "log_dir": args.log_dir,
        "stats": recorder.summary(args.stats_points) if recorder is not None else
        {"components": {}, "total": None, "train_success": None, "reward_calls": 0},
        "val": val,
    }
    print("EUREKA_TRAIN_RESULT: " + json.dumps(result, sort_keys=True), flush=True)
    print(f"EUREKA_TRAIN_OK: val {val['successes']}/{val['episodes']} = {val['success_rate']:.3f} "
          f"(Wilson 95% [{val['wilson95'][0]:.3f}, {val['wilson95'][1]:.3f}])", flush=True)
    env.close()
    return 0


def _evaluate_val(env, uenv, runner, val_seed: int, lift_eval) -> dict:
    """lift_eval.py's protocol on every env of the training env, after one seeded reset."""
    import torch

    from isaaclab.utils.math import combine_frame_transforms

    policy = runner.get_inference_policy(device=uenv.device)
    robot, obj, ee = uenv.scene["robot"], uenv.scene["object"], uenv.scene["ee_frame"]
    horizon = int(uenv.max_episode_length)
    n = uenv.num_envs

    def goal_w():
        cmd = uenv.command_manager.get_command("object_pose")[:, :3]
        pos, _ = combine_frame_transforms(_t(robot.data.root_pos_w), _t(robot.data.root_quat_w), cmd)
        return pos

    t0 = time.time()
    # Everything under inference_mode: rsl_rl's rollouts ran there, so the env's buffers
    # (command metrics, ...) are inference tensors that a reset outside it cannot write.
    with torch.inference_mode():
        uenv.reset(seed=val_seed)
        if int(uenv.episode_length_buf.max()) != 0:
            raise RuntimeError("episode counters not at 0 after the val reset")
        goal0 = goal_w().clone()
        obj_z0 = _t(obj.data.root_pos_w)[:, 2].clone()
        early = torch.zeros(n, dtype=torch.bool, device=uenv.device)
        ever = torch.zeros(n, dtype=torch.bool, device=uenv.device)
        ever_near = torch.zeros(n, dtype=torch.bool, device=uenv.device)
        ever_held = torch.zeros(n, dtype=torch.bool, device=uenv.device)
        obs = env.get_observations()
        for _ in range(horizon - 1):
            obs, _, dones, _ = env.step(policy(obs))
            policy.reset(dones)
            early |= dones.bool()
            ever |= ((_t(obj.data.root_pos_w)[:, 2] - goal0[:, 2]).abs() <= lift_eval.HEIGHT_TOL) & ~early
            near, held = lift_state.stages(_t(obj.data.root_pos_w)[:, :3], _t(ee.data.target_pos_w)[..., 0, :],
                                           obj_z0)
            ever_near |= near & ~early
            ever_held |= held & ~early
        obj_w = _t(obj.data.root_pos_w)[:, :3]
        ee_w = _t(ee.data.target_pos_w)[..., 0, :]
        goal = goal_w()
    # Shared with make isaaclab.eval: a dropped cube (early end, auto-reset, new goal) is a
    # failed episode, not a broken run; only a goal change on a full-length episode raises.
    episodes = lift_eval.collect_episodes(obj_w, ee_w, goal0, goal, early, ever)
    summary = lift_eval.score(episodes)
    summary.pop("per_episode")
    summary.update({"ever_near": int(ever_near.sum()), "ever_held": int(ever_held.sum()),
                    "near_tol": lift_state.REACH_TOL, "held_lift_min": lift_state.LIFT_MIN})
    summary.update({"split": "val", "seed": val_seed, "horizon_steps": horizon,
                    "scored_at_step": horizon - 1, "eval_s": round(time.time() - t0, 1)})
    return summary


if __name__ == "__main__":
    try:
        rc = main()
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        rc = fail("runtime", f"{type(exc).__name__}: {exc}")
    sys.stdout.flush()
    os._exit(rc)
