"""Franka IK check, headless, on the GPU (make isaaclab.ik.check): ONE term per process.

    isaaclab.sh -p franka_ik_check.py --headless --term stock|corrected [--seed 0]
                [--commit SHA] [--out /checkpoints/....json]

The stock `Isaac-Lift-Cube-Franka-IK-Rel-v0` scene (the one `synergy/franka_adapter.py`
drives), one env per case of `ik_lab.cases()` (open-loop and closed-loop x 5 hand poses x 16
commands = 160 envs), free space, gripper open, the cube left on the table:

  --term stock      the env's own arm term, untouched: `DifferentialInverseKinematicsAction`
  --term corrected  `class_type = "ik_actions:TcpDifferentialIKAction"`, nothing else changed

  1. joints written to the case's hand pose, SETTLE_STEPS zero-delta steps
  2. Jacobians at that state: the term's own, both formulas evaluated on the same PhysX body
     Jacobian, and a numerical TCP Jacobian (central difference of the simulator's forward
     kinematics, joint by joint, no physics step)
  3. joints written again, then CLOSED_STEPS control steps: the open-loop envs repeat one
     delta pose for OPEN_STEPS steps, the closed-loop envs command the clipped pose error
     to a fixed target

Prints ``FRANKA_IK_CHECK_SUMMARY: {json}``, ``FRANKA_IK_CHECK_TRACKING: {json}`` and
``FRANKA_IK_CHECK_OK`` (the run is usable) or ``FRANKA_IK_CHECK_FAIL: <reasons>`` (exit 1),
INSIDE the launch block. Whether the stock Jacobian error is CONFIRMED is decided on the
pair of runs by `ik_lab.compare` (the rule written before the first run), not here.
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

import numpy as np  # noqa: E402

import ik_lab  # noqa: E402  (Isaac-Lab-free)

CONTACT_BODIES = "panda_(link[5-7]|hand|leftfinger|rightfinger)"


def _parse():
    from isaaclab_tasks.utils import add_launcher_args, setup_preset_cli

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--term", required=True, choices=ik_lab.TERMS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--commit", default="unknown")
    p.add_argument("--out", default=None, help="write the summary JSON here (container path)")
    add_launcher_args(p)
    args, hydra_args = setup_preset_cli(p)
    sys.argv = [sys.argv[0]] + hydra_args
    return args


def configure(env_cfg, term: str, seed: int) -> None:
    """What the check changes in the stock env config, and nothing else."""
    from isaaclab.sensors import ContactSensorCfg

    env_cfg.scene.num_envs = len(ik_lab.cases())
    env_cfg.seed = int(seed)
    env_cfg.episode_length_s = 60.0  # no time-out inside the check
    env_cfg.terminations.object_dropping = None
    env_cfg.commands.object_pose.debug_vis = False
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.scene.robot.spawn.activate_contact_sensors = True
    env_cfg.scene.contact_wrist = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/" + CONTACT_BODIES, history_length=0
    )
    if term == "corrected":
        # A plain string set on a built config is not resolved by the managers: beta2 wraps
        # the "module:Class" defaults in ResolvableString when the config class is created.
        from isaaclab.utils.string import ResolvableString

        env_cfg.actions.arm_action.class_type = ResolvableString(ik_lab.CORRECTED_CLASS_TYPE)
    elif term != "stock":
        raise ValueError(f"unknown term {term!r}")


def main() -> int:
    t0 = time.time()
    args = _parse()
    try:
        ik_lab.check_seed(args.seed)
    except ValueError as exc:
        print(f"FRANKA_IK_CHECK_FAIL: {exc}", flush=True)
        return 2
    import isaaclab_tasks  # noqa: F401  (registers the gym ids)
    from isaaclab_tasks.utils import launch_simulation, resolve_task_config

    env_cfg, _ = resolve_task_config(ik_lab.TASK, None)
    configure(env_cfg, args.term, args.seed)
    if args.device is not None:
        env_cfg.sim.device = args.device
    rc = 1
    with launch_simulation(env_cfg, args):
        try:
            rc = _run(env_cfg, args, t0)
        except Exception as exc:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            print(f"FRANKA_IK_CHECK_FAIL: {type(exc).__name__}: {exc}", flush=True)
            rc = 1
        sys.stdout.flush()
    return rc


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def _run(env_cfg, args, t0: float) -> int:
    import gymnasium as gym
    import torch
    import warp as wp
    from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction

    import ik_actions

    cases = ik_lab.cases()
    n = len(cases)
    env = gym.make(ik_lab.TASK, cfg=env_cfg)
    u = env.unwrapped
    dev = u.device
    robot = u.scene["robot"]
    contact = u.scene["contact_wrist"]
    term = u.action_manager.get_term("arm_action")
    cls = type(term)
    term_class = f"{cls.__module__}.{cls.__qualname__}"
    if args.term == "stock" and cls is not DifferentialInverseKinematicsAction:
        raise RuntimeError(f"--term stock but the arm term is {term_class}")
    if args.term == "corrected" and cls is not ik_actions.TcpDifferentialIKAction:
        raise RuntimeError(f"--term corrected but the arm term is {term_class}")
    if u.num_envs != n or u.action_manager.total_action_dim != 7:
        raise RuntimeError(
            f"num_envs {u.num_envs} / action dim {u.action_manager.total_action_dim}"
        )
    offset = tuple(float(v) for v in term.cfg.body_offset.pos)
    ik_actions.require_identity_offset_rot(
        term.cfg.body_offset.rot
    )  # true for the stock Franka cfg
    scale = float(term.cfg.scale)
    hand = term._body_idx
    arm_ids, arm_names = robot.find_joints("panda_joint.*")
    finger_ids, _ = robot.find_joints("panda_finger_joint.*")
    if len(arm_ids) != 7 or len(finger_ids) != 2 or len(robot.joint_names) != 9:
        raise RuntimeError(f"unexpected Franka joints {list(robot.joint_names)}")
    all_ids = torch.arange(n, device=dev, dtype=torch.long)
    limits = (
        _t(robot.data.soft_joint_pos_limits)[0, arm_ids].detach().cpu().numpy().astype(np.float64)
    )
    lower, upper = limits[:, 0], limits[:, 1]

    q_start = _t(robot.data.default_joint_pos).clone()
    q_start[:, arm_ids] = torch.tensor(
        [c["joint_pos"] for c in cases], device=dev, dtype=torch.float32
    )
    q_start[:, finger_ids] = ik_lab.FINGER_OPEN
    unit = torch.tensor([c["u"] for c in cases], device=dev, dtype=torch.float32)
    is_rot = torch.tensor([c["kind"] == "rotation" for c in cases], device=dev)
    is_open = torch.tensor([c["mode"] == "open" for c in cases], device=dev)
    off64 = np.asarray(offset, dtype=np.float64)

    def tcp_from(link_pos_w, link_quat_w):
        """Root-frame TCP position (N, 3) and rotation (N, 3, 3), float64, from world hand poses."""
        root_p = _t(robot.data.root_pos_w).detach().cpu().numpy().astype(np.float64)
        root_q = _t(robot.data.root_quat_w).detach().cpu().numpy().astype(np.float64)
        hp = link_pos_w.detach().cpu().numpy().astype(np.float64)
        hq = link_quat_w.detach().cpu().numpy().astype(np.float64)
        pos, rot = np.zeros((n, 3)), np.zeros((n, 3, 3))
        for i in range(n):
            Rr, Rh = ik_lab.quat_to_matrix(root_q[i]), ik_lab.quat_to_matrix(hq[i])
            pos[i] = Rr.T @ (hp[i] + Rh @ off64 - root_p[i])
            rot[i] = Rr.T @ Rh
        return pos, rot

    def tcp_now():
        return tcp_from(_t(robot.data.body_pos_w)[:, hand], _t(robot.data.body_quat_w)[:, hand])

    def tcp_fresh():
        """After a joint write with no physics step: forward kinematics re-run first."""
        robot.data._physics_sim_view.update_articulations_kinematic()
        poses = wp.to_torch(robot.root_view.get_link_transforms()).view(n, -1, 7)
        return tcp_from(poses[:, hand, :3], poses[:, hand, 3:7])

    max_force = [0.0]
    finite = [True]

    def step(delta: torch.Tensor):
        action = torch.cat([delta / scale, torch.ones((n, 1), device=dev)], dim=1)  # +1 = open
        with torch.no_grad():
            _, _, term_, trunc, _ = env.step(action)
        if bool(_t(term_).any()) or bool(_t(trunc).any()):
            raise RuntimeError("the env terminated / timed out inside the check")
        f = _t(contact.data.net_forces_w)
        max_force[0] = max(max_force[0], float(torch.linalg.norm(f, dim=-1).max()))
        finite[0] &= bool(torch.isfinite(_t(robot.data.joint_pos)).all())

    zero = torch.zeros((n, 6), device=dev)

    def restore():
        env.reset()
        robot.write_joint_position_to_sim_index(position=q_start, env_ids=all_ids)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q_start), env_ids=all_ids)
        robot.set_joint_position_target_index(target=q_start, env_ids=all_ids)
        u.scene.write_data_to_sim()
        for _ in range(ik_lab.SETTLE_STEPS):
            step(zero)
        return _t(robot.data.joint_pos).clone()

    # ---- 1 + 2: Jacobians at the settled start state
    q0 = restore()
    start_joint_err = float((q0 - q_start)[:, arm_ids].abs().max())
    pos0, rot0 = tcp_now()
    own_pos, _ = term._compute_frame_pose()
    pose_self_err = float(np.abs(own_pos.detach().cpu().numpy() - pos0).max())
    J_term = term._compute_frame_jacobian().detach().cpu().numpy().astype(np.float64)
    J_stock = DifferentialInverseKinematicsAction._compute_frame_jacobian(term)
    J_stock = J_stock.detach().cpu().numpy().astype(np.float64)
    J_corr = ik_actions.TcpDifferentialIKAction._compute_frame_jacobian(term)
    J_corr = J_corr.detach().cpu().numpy().astype(np.float64)
    plus, minus = [], []
    for j in arm_ids:
        for sign, store in ((1.0, plus), (-1.0, minus)):
            q = q0.clone()
            q[:, j] += sign * ik_lab.FD_EPS
            robot.write_joint_position_to_sim_index(position=q, env_ids=all_ids)
            store.append(tcp_fresh())
    robot.write_joint_position_to_sim_index(position=q0, env_ids=all_ids)
    fd_pos, _ = tcp_fresh()
    fd_restore_err = float(np.abs(fd_pos - pos0).max())
    J_num = np.stack(
        [
            ik_lab.numerical_jacobian(
                [(p[0][i], p[1][i]) for p in plus],
                [(m[0][i], m[1][i]) for m in minus],
                ik_lab.FD_EPS,
            )
            for i in range(n)
        ]
    )
    own = J_stock if args.term == "stock" else J_corr
    home_z = None
    poses: dict = {}
    for name in ik_lab.POSES:
        idx = [i for i, c in enumerate(cases) if c["pose"] == name]
        i = idx[0]
        spread = max(float(np.abs(J_term[k] - J_term[i]).max()) for k in idx)
        z = rot0[i][:, 2]
        if name == "home":
            home_z = z
        poses[name] = {
            "joint_pos_written": list(ik_lab.POSES[name]),
            "start_joint_pos": q0[i, arm_ids].detach().cpu().numpy().astype(float).tolist(),
            "tcp_pos": pos0[i].tolist(),
            "hand_z": z.tolist(),
            "from_vertical_deg": float(np.degrees(np.arccos(np.clip(-z[2], -1, 1)))),
            "tilt_from_home_deg": float(np.degrees(np.arccos(np.clip(z @ home_z, -1, 1)))),
            "jacobian": {
                "term_vs_numerical": ik_lab.jacobian_errors(J_term[i], J_num[i]),
                "stock_formula_vs_numerical": ik_lab.jacobian_errors(J_stock[i], J_num[i]),
                "corrected_formula_vs_numerical": ik_lab.jacobian_errors(J_corr[i], J_num[i]),
                "term_vs_own_formula_max_abs": float(np.abs(J_term[i] - own[i]).max()),
                "stock_vs_corrected_formula_lin_max_abs": float(
                    np.abs(J_stock[i, :3] - J_corr[i, :3]).max()
                ),
                "same_pose_envs_max_abs": spread,
                "term": J_term[i].tolist(),
                "numerical": J_num[i].tolist(),
            },
        }

    # ---- 3: the motions
    q0b = restore()
    start_joint_err = max(start_joint_err, float((q0b - q_start)[:, arm_ids].abs().max()))
    p_start, r_start = tcp_now()
    T = ik_lab.CLOSED_STEPS
    pos = np.zeros((T + 1, n, 3))
    rot = np.zeros((T + 1, n, 3, 3))
    jp = np.zeros((T + 1, n, 7))
    pos[0], rot[0] = p_start, r_start
    jp[0] = q0b[:, arm_ids].detach().cpu().numpy()
    u_np = unit.detach().cpu().numpy().astype(np.float64)
    target_pos = p_start.copy()
    target_rot = r_start.copy()
    for i, c in enumerate(cases):
        if c["kind"] == "translation":
            target_pos[i] = p_start[i] + ik_lab.CLOSED_TARGET_M * u_np[i]
        else:
            target_rot[i] = ik_lab.rotvec_to_matrix(ik_lab.CLOSED_TARGET_RAD * u_np[i]) @ r_start[i]
    open_delta = torch.zeros((n, 6), device=dev)
    open_delta[:, :3] = torch.where(
        is_rot[:, None], torch.zeros_like(unit), ik_lab.OPEN_DELTA_M * unit
    )
    open_delta[:, 3:] = torch.where(
        is_rot[:, None], ik_lab.OPEN_DELTA_RAD * unit, torch.zeros_like(unit)
    )
    for t in range(T):
        p_now, r_now = pos[t], rot[t]
        err = np.zeros((n, 6))
        err[:, :3] = target_pos - p_now
        for i in range(n):
            err[i, 3:] = ik_lab.rotation_between(r_now[i], target_rot[i])
        for block, cap in (
            (slice(0, 3), ik_lab.CLOSED_CLIP_M),
            (slice(3, 6), ik_lab.CLOSED_CLIP_RAD),
        ):
            norm = np.linalg.norm(err[:, block], axis=1, keepdims=True)
            err[:, block] *= np.minimum(1.0, cap / np.maximum(norm, 1e-12))
        closed_delta = torch.tensor(err, device=dev, dtype=torch.float32)
        active = open_delta if t < ik_lab.OPEN_STEPS else zero
        step(torch.where(is_open[:, None], active, closed_delta))
        pos[t + 1], rot[t + 1] = tcp_now()
        jp[t + 1] = _t(robot.data.joint_pos)[:, arm_ids].detach().cpu().numpy()
    finite[0] &= bool(np.isfinite(pos).all() and np.isfinite(rot).all() and np.isfinite(jp).all())

    rows = []
    for i, c in enumerate(cases):
        m = ik_lab.case_metrics(c, pos[:, i], rot[:, i], jp[:, i], lower, upper)
        rows.append({k: c[k] for k in ("mode", "pose", "command", "kind", "axis_class")} | m)
    summary = {
        "task": ik_lab.TASK,
        "term": args.term,
        "term_class": term_class,
        "seed": args.seed,
        "commit": args.commit,
        "device": str(dev),
        "num_envs": n,
        "tcp_offset": list(offset),
        "ik_scale": scale,
        "ik_method": str(term.cfg.controller.ik_method),
        "ik_relative": bool(term.cfg.controller.use_relative_mode),
        "control_dt": float(u.step_dt),
        "arm_joints": list(arm_names),
        "soft_limits_lower": lower.tolist(),
        "soft_limits_upper": upper.tolist(),
        "finite": bool(finite[0]),
        "max_contact_force_n": max_force[0],
        "contact_bodies": list(contact.body_names),
        "start_joint_err": start_joint_err,
        "pose_self_err": pose_self_err,
        "fd_restore_err": fd_restore_err,
        "fd_eps": ik_lab.FD_EPS,
        "poses": poses,
        "cases": rows,
        "wall_s": round(time.time() - t0, 1),
    }
    stats = ik_lab.term_stats(summary)
    problems = ik_lab.run_problems(ik_lab._nan_ok(summary))
    if pose_self_err > 1e-5 or fd_restore_err > 1e-5:
        problems.append(
            f"TCP pose bookkeeping off: self {pose_self_err}, after the FD restore {fd_restore_err}"
        )
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        np.savez_compressed(
            out.with_name(out.stem + "_paths.npz"),
            tcp_pos=pos,
            tcp_rot=rot,
            joint_pos=jp,
            target_pos=target_pos,
            target_rot=target_rot,
            jacobian_term=J_term,
            jacobian_stock_formula=J_stock,
            jacobian_corrected_formula=J_corr,
            jacobian_numerical=J_num,
            case=np.array([f"{c['mode']}/{c['pose']}/{c['command']}" for c in cases]),
        )
    flat = {k: v for k, v in stats.items() if not isinstance(v, dict)}
    for k, v in stats.items():
        if isinstance(v, dict):
            flat.update({f"{k}_{pose}": x for pose, x in v.items()})
    flat.update(max_contact_force_n=max_force[0], start_joint_err=start_joint_err)
    tracking = {
        "status": "failed" if problems else "finished",
        "params": {
            "term": args.term,
            "seed": args.seed,
            "num_envs": n,
            "task": ik_lab.TASK,
            "tcp_offset_z": offset[2],
            "ik_scale": scale,
            "fd_eps": ik_lab.FD_EPS,
        },
        "metrics": flat,
    }
    brief = {k: v for k, v in summary.items() if k not in ("cases", "poses")} | {"stats": stats}
    print("FRANKA_IK_CHECK_SUMMARY: " + json.dumps(brief, sort_keys=True), flush=True)
    print("FRANKA_IK_CHECK_TRACKING: " + json.dumps(tracking, sort_keys=True), flush=True)
    if problems:
        print("FRANKA_IK_CHECK_FAIL: " + "; ".join(problems), flush=True)
        rc = 1
    else:
        print(f"FRANKA_IK_CHECK_OK: term={args.term} cases={n}", flush=True)
        rc = 0
    env.close()
    return rc


if __name__ == "__main__":
    try:
        rc = main()
    except Exception as exc:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        print(f"FRANKA_IK_CHECK_FAIL: {type(exc).__name__}: {exc}", flush=True)
        rc = 1
    sys.stdout.flush()
    os._exit(rc)
