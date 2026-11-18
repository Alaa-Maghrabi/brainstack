"""make isaaclab.eval — score an RSL-RL checkpoint on the stock Franka lift, headless.

    isaaclab.sh -p lift_eval.py --headless --checkpoint /checkpoints/.../model_1499.pt
                                [--task Isaac-Lift-Cube-Franka-v0] [--episodes 50]
                                [--seed 1000] [--out /checkpoints/.../eval.json]
                                [--trace] [--video]

One episode per env, all ``--episodes`` envs in parallel, one reset from
``--seed``, the task's own randomisation (cube pose, commanded goal), the
deterministic (mean) action. No reward or env change: this scores the policy on
exactly the task it was trained on.

SUCCESS = PLAN.md section 4.3 item 4, "lift: held object raised by the height
+-1 cm", read from simulator state on the LAST step before the episode's
time-out (the stock lift samples one goal per 5 s episode, so "the height" is
that goal's height above the table, and the object must be AT it when the
episode ends, not merely have passed through it):

  * |object_z - goal_z| <= --height-tol (0.01 m)       (raised by the height +-1 cm)
  * |object - end-effector TCP| <= --held-tol (0.05 m)  (held, not flying past)
  * the episode did not terminate early (object dropped off the table)

Also reported, never used for the verdict: the stock task's own goal criterion
(3-D distance to the goal < 0.05 m, its reward's success_threshold) and
"ever reached the height" during the episode.

``--trace`` writes ``<out>.trace.json``: object height, goal height, object-to-TCP
distance and the early-end flag of the first 4 envs at every control step (rollout.py).
``--video`` also records the Kit perspective camera aimed at env 0 to ``<out>.mp4`` (plus
``<out>.mp4.filmstrip.jpg``); it implies ``--trace`` and turns the cameras on. Neither
changes the policy, the seed or the scoring; a failed render is reported as
``video_error`` in the summary and never changes the verdict.

Prints ``ISAACLAB_EVAL_SUMMARY: {json}`` then ``ISAACLAB_EVAL_OK`` when the
evaluation RAN (a 0/50 policy still prints OK: the score is the result, not a
pass/fail). The pure part (``wilson``, ``score``) is importable without Kit.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rollout  # noqa: E402  (Kit-free at import time)

DEFAULT_TASK = "Isaac-Lift-Cube-Franka-v0"
HEIGHT_TOL = 0.01   # m, PLAN.md 4.3 item 4
HELD_TOL = 0.05     # m, object centre to the Franka TCP (ee_frame target)
STOCK_GOAL_TOL = 0.05  # m, the stock reward's object_goal_tracking success_threshold
Z95 = 1.959963984540054


def wilson(successes: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (two-sided, 95% by default)."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= successes <= n:
        raise ValueError(f"successes {successes} outside [0, {n}]")
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo = 0.0 if successes == 0 else max(0.0, centre - half)  # exact bounds at k=0 / k=n
    hi = 1.0 if successes == n else min(1.0, centre + half)
    return lo, hi


def score(episodes: list[dict], height_tol: float = HEIGHT_TOL, held_tol: float = HELD_TOL) -> dict:
    """Per-episode verdicts + the aggregate. Each episode dict carries (metres):

    object_z, goal_z, object_ee_dist, goal_dist (3-D), early_done (bool),
    ever_at_height (bool).
    """
    n = len(episodes)
    if n == 0:
        raise ValueError("no episodes")
    verdicts = []
    for ep in episodes:
        height_err = abs(ep["object_z"] - ep["goal_z"])
        ok = (not ep["early_done"]) and height_err <= height_tol and ep["object_ee_dist"] <= held_tol
        verdicts.append({**ep, "height_err": height_err, "success": bool(ok)})
    k = sum(v["success"] for v in verdicts)
    lo, hi = wilson(k, n)
    stock = sum((not v["early_done"]) and v["goal_dist"] < STOCK_GOAL_TOL for v in verdicts)
    s_lo, s_hi = wilson(stock, n)
    ever = sum(bool(v["ever_at_height"]) for v in verdicts)
    errs = sorted(v["height_err"] for v in verdicts)
    return {
        "episodes": n,
        "successes": k,
        "success_rate": k / n,
        "wilson95": [lo, hi],
        "stock_goal_successes": stock,
        "stock_goal_rate": stock / n,
        "stock_goal_wilson95": [s_lo, s_hi],
        "ever_at_height": ever,
        "early_done": sum(bool(v["early_done"]) for v in verdicts),
        "height_err_median": errs[n // 2] if n % 2 else 0.5 * (errs[n // 2 - 1] + errs[n // 2]),
        "height_tol": height_tol,
        "held_tol": held_tol,
        "per_episode": verdicts,
    }


def checkpoint_std_type(saved: dict) -> str | None:
    """rsl-rl-lib 5 GaussianDistribution std parameterisation stored in a checkpoint dict:
    actor key ``distribution.log_std_param`` -> "log", ``distribution.std_param`` -> "scalar",
    neither -> None (leave the task's config alone)."""
    keys = list((saved.get("actor_state_dict") or {}).keys())
    if any(k.endswith("log_std_param") for k in keys):
        return "log"
    if any(k.endswith("std_param") for k in keys):
        return "scalar"
    return None


def collect_episodes(obj_w, ee_w, goal0, goal, early, ever) -> list[dict]:
    """Per-env episode dicts for ``score()`` from the last step's tensors (torch, at call time).

    obj_w, ee_w, goal0, goal: (N, 3) world positions (goal0 = each episode's goal at reset,
    goal = the command now); early, ever: (N,) bool.

    An env that ended early (cube dropped) auto-reset, so its final state AND its goal
    already belong to a new episode: it is a failure (``early_done``) and is excluded from
    the goal check. Only for an env that ran the whole horizon does a changed goal mean the
    post-condition is ill-defined; that still raises. Every episode is recorded against its
    own goal, ``goal0``. (Before t_4edc9cac fix round 2 one dropped cube raised for the
    whole run: t_b3e588cb lift-r1b cand 2.)
    """
    import torch

    obj_w, ee_w, goal0, goal, early, ever = (t.detach().cpu() for t in (obj_w, ee_w, goal0, goal, early, ever))
    early, ever = early.bool(), ever.bool()
    keep = ~early
    if bool(keep.any()) and not torch.allclose(goal[keep], goal0[keep]):
        moved = int(((goal[keep] - goal0[keep]).abs().amax(dim=-1) > 1e-5).sum())
        raise RuntimeError(f"the goal was resampled mid-episode in {moved} env(s) that did not end early; "
                           "the post-condition is ill-defined")
    episodes = []
    for i in range(goal0.shape[0]):
        episodes.append({
            "env": i,
            "object_z": float(obj_w[i, 2]),
            "goal_z": float(goal0[i, 2]),
            "object_ee_dist": float(torch.linalg.norm(obj_w[i] - ee_w[i])),
            "goal_dist": float(torch.linalg.norm(obj_w[i] - goal0[i])),
            "early_done": bool(early[i]),
            "ever_at_height": bool(ever[i]),
        })
    return episodes


def _parse():
    from isaaclab_tasks.utils import add_launcher_args, setup_preset_cli

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--out", default=None, help="write the summary JSON here")
    parser.add_argument("--trace", action="store_true", help="write <out>.trace.json (first 4 envs, every step)")
    parser.add_argument("--video", action="store_true", help="record env 0 to <out>.mp4 (implies --trace)")
    add_launcher_args(parser)
    args, hydra_args = setup_preset_cli(parser)
    if (args.video or args.trace) and not args.out:
        parser.error("--trace / --video write next to --out: give --out")
    if args.video:
        args.trace = True
        args.enable_cameras = True      # as upstream play.py --video: RTX in a headless Kit
    sys.argv = [sys.argv[0]] + hydra_args
    return args


def main() -> int:
    args = _parse()
    import isaaclab_tasks  # noqa: F401  (registers the gym ids)
    from isaaclab_tasks.utils import launch_simulation, resolve_task_config

    if not os.path.isfile(args.checkpoint):
        print(f"ISAACLAB_EVAL_FAIL: checkpoint {args.checkpoint} not found", flush=True)
        return 1
    env_cfg, agent_cfg = resolve_task_config(args.task, "rsl_rl_cfg_entry_point")
    rc = 1
    # Verdict printed INSIDE the block: Kit's app.close() can end the process.
    with launch_simulation(env_cfg, args):
        try:
            rc = _run(env_cfg, agent_cfg, args)
        except Exception as exc:
            import traceback

            traceback.print_exc()
            print(f"ISAACLAB_EVAL_FAIL: {type(exc).__name__}: {exc}", flush=True)
            rc = 1
        sys.stdout.flush()
    return rc


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def _run(env_cfg, agent_cfg, args) -> int:
    import importlib.metadata as md

    import gymnasium as gym
    import torch
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab.utils.math import combine_frame_transforms
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

    t0 = time.time()
    env_cfg.scene.num_envs = args.episodes
    env_cfg.seed = args.seed
    if args.device is not None:
        env_cfg.sim.device = args.device
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, md.version("rsl-rl-lib"))
    agent_cfg.seed = args.seed
    # The actor's std parameterisation must match the checkpoint's (strict load): the stock
    # run used "scalar", Eureka runs (both arms) since t_3343dfcc use "log".
    std_type = checkpoint_std_type(torch.load(args.checkpoint, map_location="cpu", weights_only=False))
    if std_type is not None:
        agent_cfg.actor.distribution_cfg.std_type = std_type

    if args.video and getattr(env_cfg, "video_recorder", None) is not None:
        env_cfg.video_recorder.window_width, env_cfg.video_recorder.window_height = rollout.VIDEO_SIZE
    env = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array" if args.video else None)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)  # resets once
    uenv = env.unwrapped
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=uenv.device)

    robot = uenv.scene["robot"]
    obj = uenv.scene["object"]
    ee = uenv.scene["ee_frame"]
    horizon = int(uenv.max_episode_length)
    n = args.episodes

    def goal_w():
        cmd = uenv.command_manager.get_command("object_pose")[:, :3]
        pos, _ = combine_frame_transforms(_t(robot.data.root_pos_w), _t(robot.data.root_quat_w), cmd)
        return pos

    if int(uenv.episode_length_buf.max()) != 0:
        raise RuntimeError("episode counters not at 0 after reset")
    goal0 = goal_w().clone()
    early = torch.zeros(n, dtype=torch.bool, device=uenv.device)
    ever = torch.zeros(n, dtype=torch.bool, device=uenv.device)
    obs = env.get_observations()
    trace = rollout.Trace("lift", float(uenv.step_dt), n, {
        "task": args.task, "checkpoint": args.checkpoint, "seed": args.seed, "episodes": n,
        "height_tol": HEIGHT_TOL, "held_tol": HELD_TOL}) if args.trace else None
    sink, video_error = None, None
    if args.video:
        try:
            rollout.aim_camera(uenv, "lift")
            sink = rollout.FrameSink(fps=1.0 / float(uenv.step_dt), every=2)
        except Exception as exc:  # the video is an extra: the evaluation still runs
            video_error = f"{type(exc).__name__}: {exc}"
    # Step horizon-1 times: the horizon-th step times out and auto-resets, which
    # would overwrite the final state we score.
    with torch.inference_mode():
        for _ in range(horizon - 1):
            obs, _, dones, _ = env.step(policy(obs))
            policy.reset(dones)
            early |= dones.bool()
            at_h = (_t(obj.data.root_pos_w)[:, 2] - goal0[:, 2]).abs() <= HEIGHT_TOL
            ever |= at_h & ~early
            if trace is not None:
                o = _t(obj.data.root_pos_w)[:, :3]
                trace.add(object_z=o[:, 2], goal_z=goal0[:, 2], early_done=early,
                          object_ee_dist=torch.linalg.norm(o - _t(ee.data.target_pos_w)[..., 0, :], dim=-1))
            if sink is not None and video_error is None:
                try:
                    sink.offer(uenv.render())
                except Exception as exc:
                    video_error = f"{type(exc).__name__}: {exc}"
        obj_w = _t(obj.data.root_pos_w)[:, :3]
        ee_w = _t(ee.data.target_pos_w)[..., 0, :]
        goal = goal_w()
    episodes = collect_episodes(obj_w, ee_w, goal0, goal, early, ever)
    summary = score(episodes)
    summary.update({
        "task": args.task,
        "checkpoint": args.checkpoint,
        "seed": args.seed,
        "horizon_steps": horizon,
        "scored_at_step": horizon - 1,
        "step_dt": float(uenv.step_dt),
        "device": str(uenv.device),
        "eval_s": round(time.time() - t0, 1),
    })
    if trace is not None:
        video_path, trace_path = rollout.sidecar_paths(args.out)
        summary["trace"] = str(trace.write(trace_path))
        if args.video:
            if video_error is None:
                try:
                    summary["video"] = sink.write(video_path)
                except Exception as exc:
                    video_error = f"{type(exc).__name__}: {exc}"
            if video_error is not None:
                summary["video_error"] = video_error
                print(f"ISAACLAB_EVAL_VIDEO_FAIL: {video_error}", flush=True)
    text = json.dumps(summary, sort_keys=True)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            f.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print("ISAACLAB_EVAL_SUMMARY: " + text, flush=True)
    lo, hi = summary["wilson95"]
    print(f"ISAACLAB_EVAL_OK: {summary['successes']}/{n} = {summary['success_rate']:.3f} "
          f"(Wilson 95% [{lo:.3f}, {hi:.3f}]) on {args.task}", flush=True)
    env.close()
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except Exception as exc:  # report, then let the marker decide
        import traceback

        traceback.print_exc()
        print(f"ISAACLAB_EVAL_FAIL: {type(exc).__name__}: {exc}", flush=True)
        rc = 1
    sys.stdout.flush()
    os._exit(rc)
