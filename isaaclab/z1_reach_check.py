"""Z1 + gripper differential-IK reach check, headless, on the GPU (make isaaclab.z1.reach).

    isaaclab.sh -p z1_reach_check.py --headless [--num_envs 32] [--rounds 2]
                [--reach-steps 120] [--grip-steps 30] [--seed 0] [--out /checkpoints/....json]
                [--trace] [--video]

One Kit boot, env `Brainstack-Reach-Z1-IK-Rel-v0` (z1_env.py):

  1. import   the URDF (Unitree z1.urdf + gripper fragment, z1_urdf.prepare_urdf) converts
              and spawns; 7 joints, bodies link01..link06 + gripperMover; the sim's joint
              limits equal the URDF's; every link has a collision shape in the USD
              (walks UsdPhysics.CollisionAPI through instance proxies — v1 shipped link01/
              link05 bare, prepare_urdf patches them)
  2. reach    per round every env gets a random TCP pose target from the env's own
              command term (z1_lab.TARGET_RANGES); a SCRIPTED proportional controller
              (z1_lab.scripted_reach_action) sends delta-pose actions through the
              differential IK for --reach-steps steps with the jaw open (command 0);
              scored by PLAN.md §4.3 #1: within 2 cm AND 10 deg
  3. gripper  the jaw must sit at the open angle after the reach, then reach the closed
              angle after --grip-steps steps of command 1 (pose held meanwhile)
  4. limits   no joint ever leaves its URDF limits (+1 mrad)

``--trace`` writes ``<out>.trace.json`` (TCP position / rotation error, jaw angle and jaw
command of the first 4 envs at every control step of every round, rollout.py); ``--video``
also records the Kit perspective camera aimed at env 0 to ``<out>.mp4`` and implies
``--trace``. Neither changes the targets, the controller or the verdict.

Prints ``Z1_REACH_SUMMARY: {json}``, ``Z1_REACH_TRACKING: {json}`` (metrics/params for
MLflow `synergy/w1/z1-reach-ik`), then ``Z1_REACH_OK`` or ``Z1_REACH_FAIL: <reasons>``
(exit 1). The verdict is printed INSIDE the launch block: Kit's app.close() ends the
process. The verdict logic is z1_lab.evaluate_reach (offline-tested).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import rollout  # noqa: E402  (Kit-free at import time)
import z1_lab  # noqa: E402  (Isaac-Lab-free)


def _parse():
    from isaaclab_tasks.utils import add_launcher_args, setup_preset_cli

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--num_envs", type=int, default=32)
    p.add_argument("--rounds", type=int, default=2, help="targets per env (one env reset per round)")
    p.add_argument("--reach-steps", type=int, default=120, help="control steps per reach (30 Hz)")
    p.add_argument("--grip-steps", type=int, default=30, help="control steps with the jaw commanded closed")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-rate", type=float, default=z1_lab.MIN_REACH_RATE)
    p.add_argument("--out", default=None, help="write the summary JSON here (container path)")
    p.add_argument("--trace", action="store_true", help="write <out>.trace.json (first 4 envs, every step)")
    p.add_argument("--video", action="store_true", help="record env 0 to <out>.mp4 (implies --trace)")
    add_launcher_args(p)
    args, hydra_args = setup_preset_cli(p)
    if (args.video or args.trace) and not args.out:
        p.error("--trace / --video write next to --out: give --out")
    if args.video:
        args.trace = True
        args.enable_cameras = True      # as upstream play.py --video: RTX in a headless Kit
    sys.argv = [sys.argv[0]] + hydra_args
    return args


def collision_counts(stage, robot_prim_path: str, bodies: list[str]) -> dict[str, int]:
    """Number of prims with UsdPhysics.CollisionAPI belonging to each body prim
    (instance proxies included — the URDF converter makes the asset instanceable).
    The importer NESTS the links (`Geometry/world/link01/link02/...`), so the walk
    under a body stops at any other listed body: a shape counts for its own link only."""
    from pxr import Usd, UsdPhysics

    root = stage.GetPrimAtPath(robot_prim_path)
    names = set(bodies)
    counts = {b: 0 for b in bodies}
    found = {}
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.GetName() in names and prim.GetName() not in found:
            found[prim.GetName()] = prim
    for name, prim in found.items():
        walk = iter(Usd.PrimRange(prim, Usd.TraverseInstanceProxies()))
        for p in walk:
            if p != prim and p.GetName() in names:
                walk.PruneChildren()
                continue
            counts[name] += int(p.HasAPI(UsdPhysics.CollisionAPI))
    return counts


def main() -> int:
    t0 = time.time()
    args = _parse()

    import gymnasium as gym  # noqa: F401
    import torch

    import z1_env
    from isaaclab_tasks.utils import launch_simulation, resolve_task_config

    torch.manual_seed(args.seed)
    env_cfg, _ = resolve_task_config(z1_env.TASK_ID, "")
    rc = 1
    with launch_simulation(env_cfg, args):
        try:
            rc = _run(env_cfg, args, t0)
        except Exception as exc:
            import traceback

            traceback.print_exc()
            print(f"Z1_REACH_FAIL: {type(exc).__name__}: {exc}", flush=True)
            rc = 1
        sys.stdout.flush()
    return rc


def _run(env_cfg, args, t0: float) -> int:
    import gymnasium as gym
    import numpy as np
    import torch

    import z1_env
    import z1_mdp  # after launch: it loads pxr
    from isaaclab.managers import SceneEntityCfg

    steps_per_round = args.reach_steps + args.grip_steps
    env_cfg.scene.num_envs = args.num_envs
    if args.device is not None:
        env_cfg.sim.device = args.device
    env_cfg.seed = args.seed
    # One target per round: no mid-round resample, no time-out inside a round.
    env_cfg.commands.ee_pose.resampling_time_range = (1.0e6, 1.0e6)
    env_cfg.episode_length_s = (steps_per_round + 10) * env_cfg.sim.dt * env_cfg.decimation
    env_cfg.observations.policy.enable_corruption = False
    _, gaps = z1_env.prepare_z1_urdf()

    boot_s = time.time() - t0
    if args.video and getattr(env_cfg, "video_recorder", None) is not None:
        env_cfg.video_recorder.window_width, env_cfg.video_recorder.window_height = rollout.VIDEO_SIZE
    env = gym.make(z1_env.TASK_ID, cfg=env_cfg, render_mode="rgb_array" if args.video else None)
    uenv = env.unwrapped
    robot = uenv.scene["robot"]
    stats: dict = {
        "task": z1_env.TASK_ID, "num_envs": args.num_envs, "rounds": args.rounds, "seed": args.seed,
        "reach_steps": args.reach_steps, "grip_steps": args.grip_steps, "device": str(uenv.device),
        "physics_dt": float(uenv.physics_dt), "step_dt": float(uenv.step_dt),
        "action_dim": int(env.action_space.shape[-1]), "joint_names": list(robot.joint_names),
        "body_names": list(robot.body_names), "tcp_offset": list(z1_lab.TCP_OFFSET),
        "urdf_source": z1_lab.URDF_SOURCE, "urdf_gaps": gaps, "target_ranges": z1_lab.TARGET_RANGES,
        "pos_tol_m": z1_lab.REACH_POS_TOL_M, "rot_tol_deg": z1_lab.REACH_ROT_TOL_DEG,
    }
    print(f"[z1] create: action {env.action_space}, joints {stats['joint_names']}, bodies {stats['body_names']}",
          flush=True)

    jl = robot.data.joint_pos_limits.torch[0].cpu().numpy()
    stats["joint_limits_sim"] = {n: [float(jl[i, 0]), float(jl[i, 1])] for i, n in enumerate(robot.joint_names)}
    stage = uenv.scene.stage if hasattr(uenv.scene, "stage") else uenv.sim.stage
    counts = collision_counts(stage, "/World/envs/env_0/Robot", z1_lab.EXPECTED_BODIES)
    stats["collision_shapes"] = counts
    stats["links_without_collision"] = [b for b, c in counts.items() if c == 0]

    grip_idx = robot.joint_names.index(z1_lab.GRIPPER_JOINT)
    open_, closed = z1_lab.gripper_limits()
    lo = torch.tensor(jl[:, 0], device=uenv.device)
    hi = torch.tensor(jl[:, 1], device=uenv.device)
    ee = SceneEntityCfg("robot", body_names=[z1_lab.EE_BODY])
    ee.resolve(uenv.scene)

    def tcp_and_command():
        tcp = z1_mdp.tcp_pose_b(uenv, ee).cpu().numpy().astype(np.float64)
        cmd = uenv.command_manager.get_command("ee_pose").cpu().numpy().astype(np.float64)
        return tcp, cmd

    pos_errs, rot_errs, pos_after_grip, rot_after_grip = [], [], [], []
    open_err, closed_err, limit_violation, finite = 0.0, 0.0, 0.0, True
    steps_to_tol = []
    trace = rollout.Trace("z1_reach", float(uenv.step_dt), args.num_envs, {
        "task": z1_env.TASK_ID, "seed": args.seed, "rounds": args.rounds, "reach_steps": args.reach_steps,
        "grip_steps": args.grip_steps, "pos_tol_m": z1_lab.REACH_POS_TOL_M,
        "rot_tol_deg": z1_lab.REACH_ROT_TOL_DEG, "jaw_open_rad": float(open_),
        "jaw_closed_rad": float(closed)}) if args.trace else None
    sink, video_error = None, None
    if args.video:
        try:
            rollout.aim_camera(uenv, "z1_reach")
            sink = rollout.FrameSink(fps=1.0 / float(uenv.step_dt))
        except Exception as exc:  # the video is an extra: the check still runs
            video_error = f"{type(exc).__name__}: {exc}"
    t_run = time.time()
    with torch.inference_mode():
        for rnd in range(args.rounds):
            env.reset(seed=args.seed + rnd)
            first_ok = np.full(args.num_envs, -1)
            for t in range(steps_per_round):
                tcp, cmd = tcp_and_command()
                gripper = 0.0 if t < args.reach_steps else 1.0
                a = z1_lab.scripted_reach_action(tcp[:, :3], tcp[:, 3:], cmd[:, :3], cmd[:, 3:], gripper)
                env.step(torch.as_tensor(a, dtype=torch.float32, device=uenv.device))
                q = robot.data.joint_pos.torch
                finite = finite and bool(torch.isfinite(q).all())
                limit_violation = max(limit_violation, float(torch.clamp(torch.maximum(lo - q, q - hi), min=0).max()))
                if trace is not None:
                    tcp_t, cmd_t = tcp_and_command()
                    pe_t, re_t = z1_lab.reach_errors(tcp_t[:, :3], tcp_t[:, 3:], cmd_t[:, :3], cmd_t[:, 3:])
                    trace.add(pos_err_m=pe_t, rot_err_rad=re_t, jaw_rad=q[:, grip_idx], gripper_cmd=gripper)
                if sink is not None and video_error is None:
                    try:
                        sink.offer(uenv.render())
                    except Exception as exc:
                        video_error = f"{type(exc).__name__}: {exc}"
                if t < args.reach_steps:
                    tcp, cmd = tcp_and_command()
                    pe, re = z1_lab.reach_errors(tcp[:, :3], tcp[:, 3:], cmd[:, :3], cmd[:, 3:])
                    ok = z1_lab.reach_success(pe, re)
                    first_ok[(first_ok < 0) & ok] = t + 1
                if t == args.reach_steps - 1:
                    tcp, cmd = tcp_and_command()
                    finite = finite and bool(np.isfinite(tcp).all())
                    pe, re = z1_lab.reach_errors(tcp[:, :3], tcp[:, 3:], cmd[:, :3], cmd[:, 3:])
                    pos_errs.append(pe)
                    rot_errs.append(re)
                    jaw = robot.data.joint_pos.torch[:, grip_idx]
                    open_err = max(open_err, float((jaw - open_).abs().max()))
            tcp, cmd = tcp_and_command()
            pe, re = z1_lab.reach_errors(tcp[:, :3], tcp[:, 3:], cmd[:, :3], cmd[:, 3:])
            pos_after_grip.append(pe)
            rot_after_grip.append(re)
            jaw = robot.data.joint_pos.torch[:, grip_idx]
            closed_err = max(closed_err, float((jaw - closed).abs().max()))
            steps_to_tol.append(first_ok)
            print(f"[z1] round {rnd}: reach {int(z1_lab.reach_success(pos_errs[-1], rot_errs[-1]).sum())}/"
                  f"{args.num_envs}, pos err max {pos_errs[-1].max() * 100:.2f} cm, "
                  f"rot err max {math.degrees(rot_errs[-1].max()):.2f} deg", flush=True)
    run_s = time.time() - t_run

    pe, re = np.concatenate(pos_errs), np.concatenate(rot_errs)
    pg, rg = np.concatenate(pos_after_grip), np.concatenate(rot_after_grip)
    st = np.concatenate(steps_to_tol)
    ok = z1_lab.reach_success(pe, re)
    stats.update({
        "reach_total": int(ok.size), "reach_success": int(ok.sum()), "reach_rate": float(ok.mean()),
        "pos_err_cm": {"mean": float(pe.mean() * 100), "median": float(np.median(pe) * 100),
                       "max": float(pe.max() * 100)},
        "rot_err_deg": {"mean": math.degrees(float(re.mean())), "median": math.degrees(float(np.median(re))),
                        "max": math.degrees(float(re.max()))},
        "held_through_grip": int(z1_lab.reach_success(pg, rg).sum()),
        "steps_to_tolerance": {"median": float(np.median(st[st > 0])) if (st > 0).any() else None,
                               "max": int(st.max()), "never": int((st < 0).sum())},
        "gripper_open_err_max": open_err, "gripper_closed_err_max": closed_err,
        "joint_limit_violation_max": limit_violation, "finite": finite,
        "boot_s": round(boot_s, 1), "run_s": round(run_s, 1),
        "per_target": [{"pos_err_cm": round(float(a) * 100, 3), "rot_err_deg": round(math.degrees(float(b)), 3)}
                       for a, b in zip(pe, re)],
    })
    try:
        stats["gpu_mem_max_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        stats["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception as exc:  # informative only
        stats["gpu_mem_note"] = repr(exc)

    if trace is not None:
        video_path, trace_path = rollout.sidecar_paths(args.out)
        stats["trace"] = str(trace.write(trace_path))
        if args.video:
            if video_error is None:
                try:
                    stats["video"] = sink.write(video_path)
                except Exception as exc:
                    video_error = f"{type(exc).__name__}: {exc}"
            if video_error is not None:
                stats["video_error"] = video_error
                print(f"Z1_REACH_VIDEO_FAIL: {video_error}", flush=True)

    problems = z1_lab.evaluate_reach(stats, min_rate=args.min_rate)
    tracking = {
        "metrics": {"reach_rate": stats["reach_rate"], "reach_success": stats["reach_success"],
                    "reach_total": stats["reach_total"], "pos_err_cm_median": stats["pos_err_cm"]["median"],
                    "pos_err_cm_max": stats["pos_err_cm"]["max"], "rot_err_deg_median": stats["rot_err_deg"]["median"],
                    "rot_err_deg_max": stats["rot_err_deg"]["max"], "held_through_grip": stats["held_through_grip"],
                    "gripper_open_err_max_rad": open_err, "gripper_closed_err_max_rad": closed_err,
                    "joint_limit_violation_max_rad": limit_violation, "run_s": stats["run_s"]},
        "params": {"task": z1_env.TASK_ID, "num_envs": args.num_envs, "rounds": args.rounds, "seed": args.seed,
                   "reach_steps": args.reach_steps, "grip_steps": args.grip_steps, "control_hz": z1_lab.CONTROL_HZ,
                   "ik_method": z1_lab.IK_METHOD, "tcp_offset": list(z1_lab.TCP_OFFSET),
                   "urdf_commit": z1_lab.URDF_SOURCE["commit"], "min_rate": args.min_rate},
        "status": "pass" if not problems else "fail",
    }
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"stats": stats, "tracking": tracking, "problems": problems}, indent=2))
        print(f"[z1] summary -> {out}", flush=True)
    summary = {k: v for k, v in stats.items() if k != "per_target"}
    print("Z1_REACH_SUMMARY: " + json.dumps(summary, sort_keys=True), flush=True)
    print("Z1_REACH_TRACKING: " + json.dumps(tracking, sort_keys=True), flush=True)
    if problems:
        print("Z1_REACH_FAIL: " + "; ".join(problems), flush=True)
    else:
        print(f"Z1_REACH_OK: {stats['reach_success']}/{stats['reach_total']} reaches within "
              f"{z1_lab.REACH_POS_TOL_M * 100:.0f} cm / {z1_lab.REACH_ROT_TOL_DEG:.0f} deg, jaw open/close ok, "
              f"limits ok, collision on {len(counts)} links", flush=True)
    env.close()
    return 1 if problems else 0


if __name__ == "__main__":
    try:
        rc = main()
    except Exception as exc:
        import traceback

        traceback.print_exc()
        print(f"Z1_REACH_FAIL: {type(exc).__name__}: {exc}", flush=True)
        rc = 1
    sys.stdout.flush()
    import os

    os._exit(rc)
