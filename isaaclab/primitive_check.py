"""Synergy primitive env check, headless, on the GPU (make isaaclab.prim.check).

    isaaclab.sh -p primitive_check.py --headless --task Isaac-Synergy-Transport-Franka-v0
                [--num_envs 4096] [--seed 0] [--hold-steps 50] [--out /checkpoints/....json]

One Kit boot, one env build, four seeded resets:

  1. reset     the object is HELD (primitive_eval.held) in >= 95 % of the envs right after the
               reset; the primitive parameters, the object size, mass and friction and the
               start pose all vary across envs; the command term's reference is this
               episode's start pose and no episode starts solved; the action is (7,) =
               differential-IK delta pose + gripper; the reward is tagged handwritten
  2. hold      zero delta pose, gripper closed, --hold-steps steps: still held in >= 95 %
  3. scripted  a proportional controller (primitive_mdp.scripted_action) runs a full episode;
               scored by primitive_eval (last step before the time-out). Shows the sampled
               parameters are reachable through the IK (incl. the tilt range vs joint limits)
  4. release   zero delta pose, gripper OPEN for a full episode: the scorer must say no

No policy, no training. Prints ``PRIMITIVE_CHECK_SUMMARY: {json}`` then ``PRIMITIVE_CHECK_OK``
or ``PRIMITIVE_CHECK_FAIL: <reasons>`` (exit 1), INSIDE the launch block (Kit's app.close()
ends the process). The verdict logic is primitive_lab.evaluate_check (offline-tested).

PUSH and PRESS (``Isaac-Synergy-{Push,Press}-Franka-v0``, D41; t_b10c0e5c) run another
check (``_run_contact``), verdict ``primitive_lab.evaluate_contact_check``:

  1. reset     at the env count asked for (the training count, 4096): the command components,
               object size / mass / friction (+ the slab's friction), object xy and yaw and the
               TCP start, each as measured min / max / std beside the configured range; the
               invalid resets per rule (``primitive_lab.CONTACT_CHECK_INVALID``)
  2. settle    zero delta pose, gripper closed, --hold-steps steps: the object rests on its
               surface (z, xy), is not held and nothing ended early
  3. nothing   the same zero action for a full episode from a new reset: the scorer must say no
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import primitive_eval  # noqa: E402  (Kit-free)
import primitive_lab as lab  # noqa: E402  (Isaac-Lab-free)


def _parse():
    from isaaclab_tasks.utils import add_launcher_args, setup_preset_cli

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--task", required=True, choices=sorted(lab.ALL_TASKS.values()))
    p.add_argument("--num_envs", type=int, default=4096)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hold-steps", type=int, default=50)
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
        print(f"PRIMITIVE_CHECK_FAIL: {exc}", flush=True)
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
            print(f"PRIMITIVE_CHECK_FAIL: {type(exc).__name__}: {exc}", flush=True)
            rc = 1
        sys.stdout.flush()
    return rc


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def _xy_dist(a, b):
    return (((a - b) ** 2).sum(-1)) ** 0.5


def invalid_resets(
    held0,
    success0,
    obj_xy,
    tcp_xy,
    obj_z_err,
    obj_xy_moved,
    early_settle,
    point_xy=None,
    force0=None,
    xy_box=lab.OBJECT_XY_RANGES,
    tcp_clearance: float = lab.START_TCP_CLEARANCE,
    point_clearance: float = lab.PRESS_OBJECT_CLEARANCE,
    z_tol: float = lab.REST_Z_TOL,
    xy_tol: float = lab.REST_XY_TOL,
) -> dict:
    """(N,) bool masks, one per rule of ``primitive_lab.CONTACT_CHECK_INVALID`` (numpy or
    torch). Positions in the robot root frame: ``obj_xy`` / ``tcp_xy`` at the reset,
    ``point_xy`` the press point (None for push), ``force0`` the press force read right after
    the reset (None for push); ``obj_z_err`` / ``obj_xy_moved`` after the settle steps."""
    zero = held0 & ~held0
    (x0, x1), (y0, y1) = xy_box
    out = {
        "held_at_reset": held0 | zero,
        "success_at_reset": success0 | zero,
        "tcp_too_close": _xy_dist(obj_xy, tcp_xy) < tcp_clearance,
        "object_outside_box": (obj_xy[..., 0] < x0)
        | (obj_xy[..., 0] > x1)
        | (obj_xy[..., 1] < y0)
        | (obj_xy[..., 1] > y1),
        "point_too_close": zero
        if point_xy is None
        else _xy_dist(point_xy, obj_xy) < point_clearance,
        "force_at_reset": zero if force0 is None else abs(force0) > 0,
        "early_during_settle": early_settle | zero,
        "not_resting": abs(obj_z_err) > z_tol,
        "moved_during_settle": obj_xy_moved > xy_tol,
    }
    assert tuple(out) == lab.CONTACT_CHECK_INVALID
    return out


def _yaw(quat):
    """Yaw (rad) of (x, y, z, w) quaternions about the world z axis."""
    import torch

    x, y, z, w = quat.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _rng(x, k: int = 4) -> dict:
    """min / max / std per component of an (N,) or (N, D) tensor, rounded."""
    x = x.float()
    if x.dim() == 1:
        x = x[:, None]
    return {
        "min": [round(float(v), k) for v in x.min(dim=0).values.tolist()],
        "max": [round(float(v), k) for v in x.max(dim=0).values.tolist()],
        "std": [round(float(v), 6) for v in x.std(dim=0).tolist()],
    }


def _run_contact(env_cfg, args, split: str, t0: float) -> int:
    """The push / press check (module docstring): reset, settle, do nothing."""
    import gymnasium as gym
    import torch
    import warp as wp

    import primitive_mdp
    from synergy import primitives

    primitive = env_cfg.primitive
    n = args.num_envs
    env = gym.make(args.task, cfg=env_cfg)
    uenv = env.unwrapped
    robot, obj = uenv.scene["robot"], uenv.scene["object"]
    term = uenv.command_manager.get_term(primitive_eval.COMMAND_NAME)
    arm, grip = (
        uenv.action_manager.get_term("arm_action"),
        uenv.action_manager.get_term("gripper_action"),
    )
    surface_top = lab.PRESS_SURFACE_TOP if primitive == "press" else lab.TABLE_TOP
    finite = True
    steps = 0

    def step_zero():
        nonlocal finite, steps
        obs, rew, terminated, truncated, _ = env.step(primitive_mdp.hold_action(uenv, 1.0))
        steps += 1
        finite = (
            finite and bool(torch.isfinite(obs["policy"]).all()) and bool(torch.isfinite(rew).all())
        )
        return terminated | truncated

    def material(name):
        props = wp.to_torch(uenv.scene[name].root_view.get_material_properties())
        return props.reshape(n, -1, 3)[:, 0, 0]

    with torch.no_grad():
        # ---- 1. reset at the env count
        obs, _ = env.reset(seed=args.seed)
        state = primitive_mdp.sim_state(uenv)
        root = _t(robot.data.root_pos_w)[:, :3]
        size = primitive_mdp.object_size(uenv)
        obj_b = state["obj_pos"] - root
        tcp_b = state["ee_pos"] - root
        held0 = primitive_eval.held(state)
        success0 = term.success_now(state)
        cmd = term.command.clone()
        mass = _t(obj.data.body_mass).reshape(n, -1)[:, 0]
        friction = material("object")
        arm_ids, _ = robot.find_joints(lab.ARM_JOINTS)
        q_arm = _t(robot.data.joint_pos)[:, arm_ids]
        hold = torch.tensor(lab.HOLD_JOINT_POS, device=uenv.device)
        stats = {
            "task": args.task,
            "primitive": primitive,
            "seed": args.seed,
            "split": split,
            "git_commit": args.commit,
            "num_envs": n,
            "device": str(uenv.device),
            "reward_tag": env_cfg.reward_tag,
            "reward_terms": list(uenv.reward_manager.active_terms),
            "action_dim": int(uenv.action_manager.total_action_dim),
            "arm_action": [c.__name__ for c in type(arm).__mro__ if "Action" in c.__name__],
            "ik_relative": bool(arm.cfg.controller.use_relative_mode),
            "ik_method": arm.cfg.controller.ik_method,
            "gripper_action": type(grip).__name__,
            "obs_dim": int(obs["policy"].shape[-1]),
            "horizon_steps": int(uenv.max_episode_length),
            "step_dt": float(uenv.step_dt),
            "param_names": list(primitives.PARAMS[primitive]),
            "param_std": _rng(cmd)["std"],
            "param_min": _rng(cmd)["min"],
            "param_max": _rng(cmd)["max"],
            "param_unique": int(torch.unique((cmd * 1e4).round(), dim=0).shape[0]),
            "configured_ranges": {
                "command": lab.contact_param_ranges(primitive),
                "object_scale": lab.OBJECT_SCALE_RANGE,
                "object_mass_kg": lab.OBJECT_MASS_RANGE,
                "object_friction": lab.OBJECT_FRICTION_RANGE,
                "object_xy_m": lab.OBJECT_XY_RANGES,
                "object_yaw_rad": lab.OBJECT_YAW_RANGE,
                "joint_noise_rad": lab.JOINT_NOISE,
                **(
                    {"surface_friction": lab.PRESS_SURFACE_FRICTION_RANGE}
                    if primitive == "press"
                    else {}
                ),
            },
            "size_m": _rng(size),
            "size_std": _rng(size)["std"],
            "mass_kg": _rng(mass),
            "mass_std": round(float(mass.std()), 6),
            "friction": _rng(friction),
            "friction_std": round(float(friction.std()), 6),
            "object_xy_m": _rng(obj_b[:, :2]),
            "start_std": _rng(obj_b[:, :2])["std"],
            "object_yaw_rad": _rng(_yaw(state["obj_quat"])),
            "tcp_start_m": _rng(tcp_b),
            "arm_joint_offset_rad": _rng(q_arm - hold),
            "tcp_object_xy_m": _rng(_xy_dist(obj_b[:, :2], tcp_b[:, :2])),
        }
        point_xy = force0 = None
        if primitive == "push":
            # where the commanded push would leave the object (reported, not a rule)
            goal = obj_b[:, :2] + cmd[:, :2] * cmd[:, 2:3]
            (x0, x1), (y0, y1) = lab.OBJECT_XY_RANGES
            stats["push_goal_xy_m"] = _rng(goal)
            stats["push_goal_outside_object_box"] = int(
                (
                    (goal[:, 0] < x0) | (goal[:, 0] > x1) | (goal[:, 1] < y0) | (goal[:, 1] > y1)
                ).sum()
            )
            stats["push_dir_norm"] = _rng(torch.linalg.norm(cmd[:, :2], dim=-1), 6)
        else:
            point_xy = cmd[:, :2]
            force0 = state["normal_force"]
            surf = material("plate")
            stats.update(
                {
                    "surface_friction": _rng(surf),
                    "surface_friction_std": round(float(surf.std()), 6),
                    "point_object_xy_m": _rng(_xy_dist(point_xy, obj_b[:, :2])),
                    "band_width_n": _rng(cmd[:, 4] - cmd[:, 3]),
                    "force_at_reset_abs_max": float(force0.abs().max()),
                    "clock_at_reset_s": _rng(term.in_band_s),
                }
            )

        # ---- 2. settle: zero action, gripper closed
        xy0 = state["obj_pos"][:, :2].clone()
        early = torch.zeros(n, dtype=torch.bool, device=uenv.device)
        for _ in range(args.hold_steps):
            early |= step_zero().bool()
        after = primitive_mdp.sim_state(uenv)
        z_err = after["obj_pos"][:, 2] - root[:, 2] - (surface_top + size[:, 2] / 2)
        moved = _xy_dist(after["obj_pos"][:, :2], xy0)
        stats.update(
            {
                "hold_steps": args.hold_steps,
                "rest_z_err_m": _rng(z_err, 5),
                "settle_xy_moved_m": _rng(moved, 5),
                "held_after_hold": int((primitive_eval.held(after) & ~early).sum()),
            }
        )
        if primitive == "press":
            stats["force_during_settle_max"] = float(after["normal_force"].abs().max())
        masks = invalid_resets(
            held0,
            success0,
            obj_b[:, :2],
            tcp_b[:, :2],
            z_err,
            moved,
            early,
            point_xy=point_xy,
            force0=force0,
        )
        stats["invalid"] = {k: int(v.sum()) for k, v in masks.items()}
        any_bad = torch.zeros(n, dtype=torch.bool, device=uenv.device)
        for v in masks.values():
            any_bad |= v
        stats["invalid_any"] = int(any_bad.sum())

        # ---- 3. do nothing for a full episode: the scorer must say no
        env.reset(seed=args.seed + 1)
        result = primitive_eval.rollout(uenv, primitive, step_zero, primitive_mdp.sim_state)
        nothing = primitive_eval.summarise(primitive, result)
        stats.update({"do_nothing": nothing, "do_nothing_successes": nothing["successes"]})

    stats["finite"] = finite
    stats["steps"] = steps
    stats["check_s"] = round(time.time() - t0, 1)
    problems = lab.evaluate_contact_check(stats)
    stats["problems"] = problems
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            f.write(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    print("PRIMITIVE_CHECK_SUMMARY: " + json.dumps(stats, sort_keys=True), flush=True)
    print(
        f"PRIMITIVE_CHECK_CONTACT: {n} envs reset + {steps} steps; invalid resets "
        f"{stats['invalid_any']}/{n} {stats['invalid']}; do-nothing scored "
        f"{stats['do_nothing_successes']}/{n}",
        flush=True,
    )
    if problems:
        print("PRIMITIVE_CHECK_FAIL: " + "; ".join(problems), flush=True)
        rc = 1
    else:
        print(f"PRIMITIVE_CHECK_OK: {args.task}, {n} envs", flush=True)
        rc = 0
    env.close()
    return rc


def _std(x) -> list[float]:
    return [round(float(v), 6) for v in x.float().std(dim=0).flatten().tolist()]


def _run(env_cfg, args, split: str, t0: float) -> int:
    import gymnasium as gym
    import torch
    import warp as wp

    import primitive_mdp

    primitive = env_cfg.primitive
    n = args.num_envs
    env_cfg.scene.num_envs = n
    env_cfg.seed = args.seed
    if args.device is not None:
        env_cfg.sim.device = args.device
    if primitive in lab.CONTACT_TASKS:
        return _run_contact(env_cfg, args, split, t0)
    env = gym.make(args.task, cfg=env_cfg)
    uenv = env.unwrapped
    robot, obj = uenv.scene["robot"], uenv.scene["object"]
    term = uenv.command_manager.get_term(primitive_eval.COMMAND_NAME)
    arm, grip = (
        uenv.action_manager.get_term("arm_action"),
        uenv.action_manager.get_term("gripper_action"),
    )
    finite = True

    def step_with(action_fn):
        def step():
            nonlocal finite
            obs, rew, terminated, truncated, _ = env.step(action_fn(uenv))
            finite = (
                finite
                and bool(torch.isfinite(obs["policy"]).all())
                and bool(torch.isfinite(rew).all())
            )
            return terminated | truncated

        return step

    with torch.no_grad():
        # ---- 1. reset
        obs, _ = env.reset(seed=args.seed)
        state = primitive_mdp.sim_state(uenv)
        held0 = primitive_eval.held(state)
        origins = _t(uenv.scene.env_origins)
        size = primitive_mdp.object_size(uenv)
        stats = {
            "task": args.task,
            "primitive": primitive,
            "seed": args.seed,
            "split": split,
            "git_commit": args.commit,
            "num_envs": n,
            "device": str(uenv.device),
            "reward_tag": env_cfg.reward_tag,
            "reward_terms": list(uenv.reward_manager.active_terms),
            "action_dim": int(uenv.action_manager.total_action_dim),
            "arm_action": [c.__name__ for c in type(arm).__mro__ if "Action" in c.__name__],
            "ik_relative": bool(arm.cfg.controller.use_relative_mode),
            "ik_method": arm.cfg.controller.ik_method,
            "gripper_action": type(grip).__name__,
            "obs_dim": int(obs["policy"].shape[-1]),
            "horizon_steps": int(uenv.max_episode_length),
            "step_dt": float(uenv.step_dt),
            "held_at_reset": int(held0.sum()),
            "object_tcp_dist_at_reset_max": round(
                float(torch.linalg.norm(state["obj_pos"] - state["ee_pos"], dim=-1).max()), 5
            ),
            "param_std": _std(term.command),
            "param_min": [round(float(v), 4) for v in term.command.min(dim=0).values.tolist()],
            "param_max": [round(float(v), 4) for v in term.command.max(dim=0).values.tolist()],
            "param_unique": int(torch.unique((term.command * 1e4).round(), dim=0).shape[0]),
            "size_std": _std(size),
            "size_min": [round(float(v), 4) for v in size.min(dim=0).values.tolist()],
            "size_max": [round(float(v), 4) for v in size.max(dim=0).values.tolist()],
            "start_std": _std(state["obj_pos"] - origins),
            "start_min": [
                round(float(v), 3) for v in (state["obj_pos"] - origins).min(dim=0).values.tolist()
            ],
            "start_max": [
                round(float(v), 3) for v in (state["obj_pos"] - origins).max(dim=0).values.tolist()
            ],
        }
        # the command term's reference (where / how the object was when the primitive became
        # active) must be THIS episode's start pose, and no episode may start already solved
        ref_rot = torch.linalg.norm(primitive_eval.tilt_rotvec(state, term.ref_obj_quat_w), dim=-1)
        err0 = primitive_eval.error(primitive, state, term.params(), term.ref_obj_quat_w)
        stats.update(
            {
                "ref_pos_err_max": round(
                    float(torch.linalg.norm(term.ref_obj_pos_w - state["obj_pos"], dim=-1).max()), 6
                ),
                "ref_rot_err_max": round(float(ref_rot.max()), 6),
                "success_at_reset": int(
                    primitive_eval.success(
                        primitive, state, term.params(), term.ref_obj_quat_w
                    ).sum()
                ),
                "error_at_reset_min": round(float(err0.min()), 5),
                "error_at_reset_max": round(float(err0.max()), 5),
            }
        )
        mass = _t(obj.data.body_mass).reshape(n, -1)[:, 0]
        friction = wp.to_torch(obj.root_view.get_material_properties()).reshape(n, -1, 3)[:, 0, 0]
        stats.update(
            {
                "mass_std": round(float(mass.std()), 6),
                "mass_range": [float(mass.min()), float(mass.max())],
                "friction_std": round(float(friction.std()), 6),
                "friction_range": [float(friction.min()), float(friction.max())],
            }
        )

        # ---- 2. hold
        hold = step_with(lambda e: primitive_mdp.hold_action(e, 1.0))
        ended = torch.zeros(n, dtype=torch.bool, device=uenv.device)
        for _ in range(args.hold_steps):
            ended |= hold().bool()
        held1 = primitive_eval.held(primitive_mdp.sim_state(uenv)) & ~ended
        stats.update(
            {
                "hold_steps": args.hold_steps,
                "held_after_hold": int(held1.sum()),
                "released_during_hold": int(ended.sum()),
            }
        )

        # ---- 3. scripted controller, a full episode
        env.reset(seed=args.seed + 1)
        result = primitive_eval.rollout(
            uenv, primitive, step_with(primitive_mdp.scripted_action), primitive_mdp.sim_state
        )
        scripted = primitive_eval.summarise(primitive, result)
        q = _t(robot.data.joint_pos)
        limits = _t(robot.data.soft_joint_pos_limits)
        at_limit = ((q - limits[..., 0]).abs() < 1e-3) | ((q - limits[..., 1]).abs() < 1e-3)
        arm_ids, _ = robot.find_joints(lab.ARM_JOINTS)
        stats.update(
            {
                "scripted": scripted,
                "scripted_successes": scripted["successes"],
                "scripted_envs_at_arm_joint_limit": int(at_limit[:, arm_ids].any(dim=-1).sum()),
                "scripted_arm_joints_at_limit": [
                    int(v) for v in at_limit[:, arm_ids].sum(dim=0).tolist()
                ],
            }
        )

        # ---- 4. released object: the scorer must refuse it
        env.reset(seed=args.seed + 2)
        result = primitive_eval.rollout(
            uenv,
            primitive,
            step_with(lambda e: primitive_mdp.hold_action(e, 0.0)),
            primitive_mdp.sim_state,
        )
        release = primitive_eval.summarise(primitive, result)
        stats.update({"release": release, "release_successes": release["successes"]})

    stats["finite"] = finite
    stats["check_s"] = round(time.time() - t0, 1)
    problems = lab.evaluate_check(stats)
    stats["problems"] = problems
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            f.write(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    print("PRIMITIVE_CHECK_SUMMARY: " + json.dumps(stats, sort_keys=True), flush=True)
    print(
        f"PRIMITIVE_CHECK_HELD: {stats['held_at_reset']}/{n} at the reset, {stats['held_after_hold']}/{n} "
        f"after {args.hold_steps} hold steps; scripted {stats['scripted_successes']}/{n}, "
        f"released {stats['release_successes']}/{n}",
        flush=True,
    )
    if problems:
        print("PRIMITIVE_CHECK_FAIL: " + "; ".join(problems), flush=True)
        rc = 1
    else:
        print(f"PRIMITIVE_CHECK_OK: {args.task}, {n} envs", flush=True)
        rc = 0
    env.close()
    return rc


if __name__ == "__main__":
    try:
        rc = main()
    except Exception as exc:
        import traceback

        traceback.print_exc()
        print(f"PRIMITIVE_CHECK_FAIL: {type(exc).__name__}: {exc}", flush=True)
        rc = 1
    sys.stdout.flush()
    os._exit(rc)
