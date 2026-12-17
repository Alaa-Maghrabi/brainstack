"""Wipe scene check, headless, on the GPU, batch 1 (make isaaclab.check TASK=wipe).

    isaaclab.sh -p wipe_check.py --headless --seed 0 --store /checkpoints/isaaclab/wipe/start_states
                [--fixture-force-band 5,12] [--variant pilot_b_v0] [--out /checkpoints/....json]

One Kit boot, one env build (`wipe_env.make_env_cfg`, 1 env), then:

  1. band      building the config without a force band raises (it has no default)
  2. start     the first reset makes the start state of `--seed`, saves it under its content
               id, and restores it; the state is read back from PhysX (saved vs read back)
  3. restore   the state is loaded from the store by id and restored again: the two
               read-backs must agree within 1e-5 (joints, object, surface)
     settle    four start-state switches in this process (three other seeds, then back),
               each through `wipe_mdp.settle_start_state`: the env is at the saved state and
               its next step leaves the box where it is. What the settling step itself
               moved is reported, no verdict. Every scripted episode below starts through it too
  4. sliding   MEASUREMENT, no verdict: the scripted wipe at several press depths and speeds
               (and twice without the swept object). Normal force, its noise and the friction
               force while the fingertips move along the path, at the physics and env rates
  5. reset     while the fingers press: `env.reset()`, and a time-out inside `env.step()` (the
               training auto-reset). Right after either, `force.normal_force`, its history and
               the policy observation must read 0, not the last episode's force
  6. demos     SCRIPTED, time-indexed episodes from that same restored state, tracked through
               the env's task-space action: `wipe`, `lift_off` (the fingertips leave the
               surface half way), `too_hard` and `too_light` (a force above / below the
               band). Each logs the PLAN.md 4.9 columns per step (`postcond.EpisodeLog`, press
               and push) and is scored by the env's own path bookkeeping. The check fails
               when a demo's first control step moves the box (`wipe_lab.SETTLE_TOL_POS`)

THE FORCE BAND USED HERE IS A FIXTURE (`--fixture-force-band`), chosen only so that the success
code can be exercised. It is not the preregistered band and not a proposal for it, and nothing
this script prints is a result: wipe is a held-out pair (DECISIONS.md D18, D25).

Prints ``WIPE_CHECK_SUMMARY: {json}``, ``WIPE_CHECK_TRACKING: {json}``, then ``WIPE_CHECK_OK``
or ``WIPE_CHECK_FAIL: <reasons>`` (exit 1), INSIDE the launch block (Kit's app.close() ends
the process). The verdict logic is wipe_lab.evaluate_check.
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

import wipe_lab  # noqa: E402  (Kit-free)

# FIXTURE, not the preregistered band and not a proposal for it. Only to exercise the
# success code. It is WIDE on purpose: at a constant commanded depth the force falls by a
# factor of 2 to 3 along the path (the arm gets softer as it reaches out), and the scripted
# wipe has no force feedback. The 8 mm and 0.5 mm wipes fall outside it.
CHECK_FIXTURE_FORCE_BAND = (2.0, 15.0)
HOLD_STEPS = 25
STEADY_SKIP = 25  # control steps (0.5 s) of a slide left out of its "steady" statistics
DEMOS = (
    ("wipe", {"depth": None, "lift_at": None, "expected_success": True}),
    ("lift_off", {"depth": None, "lift_at": 0.5, "expected_success": False}),
    ("too_hard", {"depth": 0.008, "lift_at": None, "expected_success": False}),
    ("too_light", {"depth": 0.0005, "lift_at": None, "expected_success": False}),
)
# (press depth m, slide speed m/s, with the swept object): the sliding-force measurement
SWEEP = (
    (0.0015, 0.05, True),
    (0.002, 0.05, True),
    (0.003, 0.05, True),
    (0.004, 0.05, True),
    (0.005, 0.05, True),
    (0.002, 0.025, True),
    (0.002, 0.10, True),
    (0.002, 0.05, False),
    (0.004, 0.05, False),
)


def _band(text: str) -> tuple[float, float]:
    lo, hi = text.split(",")
    return float(lo), float(hi)


def _parse():
    from isaaclab_tasks.utils import add_launcher_args, setup_preset_cli

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument(
        "--start-state-id", default=None, help="restore this saved state instead of making one"
    )
    p.add_argument("--store", required=True, help="start-state directory (container path)")
    p.add_argument("--variant", default=wipe_lab.DEFAULT_VARIANT)
    p.add_argument(
        "--fixture-force-band",
        type=_band,
        default=CHECK_FIXTURE_FORCE_BAND,
        help="f_lo,f_hi in newtons: a FIXTURE of this check",
    )
    p.add_argument("--commit", default="unknown")
    p.add_argument("--out", default=None, help="write the summary JSON here (container path)")
    add_launcher_args(p)
    args, hydra_args = setup_preset_cli(p)
    sys.argv = [sys.argv[0]] + hydra_args
    return args


def main() -> int:
    t0 = time.time()
    args = _parse()
    import wipe_env

    stats = {"band_required": _band_is_required(wipe_env, args)}
    env_cfg = wipe_env.make_env_cfg(
        success_force_band=args.fixture_force_band,
        seed=args.seed,
        variant=args.variant,
        start_state_id=args.start_state_id,
        start_state_dir=args.store,
        num_envs=1,
    )
    from isaaclab_tasks.utils import launch_simulation

    rc = 1
    with launch_simulation(env_cfg, args):
        try:
            rc = _run(env_cfg, args, stats, t0)
        except Exception as exc:
            import traceback

            traceback.print_exc()
            print(f"WIPE_CHECK_FAIL: {type(exc).__name__}: {exc}", flush=True)
            rc = 1
        sys.stdout.flush()
    return rc


def _band_is_required(wipe_env, args) -> bool:
    """True when no way of building the config works without a force band."""
    raised = 0
    try:
        wipe_env.WipeEnvCfg().validate()
    except Exception as exc:
        raised += "success_force_band" in str(exc)
    for band in (None, (None, 12.0), (5.0, None)):
        try:
            wipe_env.make_env_cfg(success_force_band=band, seed=args.seed)
        except wipe_lab.WipeConfigError:
            raised += 1
    return raised == 4


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def _round(d: dict, digits: int = 9) -> dict:
    return {k: round(float(v), digits) for k, v in d.items()}


def slide_stats(tr: dict, sched, length: float, speed: float, decim: int) -> dict:
    """The sliding part of one scripted wipe from its traces (numpy, (T,) env-rate arrays and
    `fn_phys` (T * decim,) at the physics rate). "steady" leaves out the first 0.5 s."""
    import numpy as np

    a = sched.slide_start + STEADY_SKIP
    b = sched.slide_start + sched.slide_steps(length, speed)
    fn, phys = tr["fn"][a:b], tr["fn_phys"][a * decim : b * decim]
    friction = -tr["f_along"][a:b]  # the surface drags the fingertips back along the path
    hold = tr["fn"][sched.slide_start - HOLD_STEPS : sched.slide_start]
    mean = float(fn.mean())
    start = tr["fn"][sched.slide_start : a]
    # the force drifts along the path (the arm's stiffness changes with its pose): what is
    # left around a straight line through it is the noise
    line = np.polyval(np.polyfit(np.arange(len(fn)), fn, 1), np.arange(len(fn)))
    return {
        "steps": int(b - a),
        "force_static_before_n": round(float(hold.mean()), 4),
        "force_static_std_n": round(float(hold.std()), 5),
        "force_mean_n": round(mean, 4),
        "force_min_n": round(float(fn.min()), 4),
        "force_max_n": round(float(fn.max()), 4),
        "force_std_env_rate_n": round(float(fn.std()), 5),
        "force_path_start_n": round(float(fn[:25].mean()), 4),
        "force_path_end_n": round(float(fn[-25:].mean()), 4),
        "force_noise_about_trend_n": round(float((fn - line).std()), 5),
        "force_step_to_step_std_n": round(float(np.diff(fn).std() / np.sqrt(2.0)), 5),
        "force_mean_of_env_step_std_n": round(float(tr["fn_mean"][a:b].std()), 5),
        "force_std_physics_rate_n": round(float(phys.std()), 5),
        "force_min_physics_n": round(float(phys.min()), 4),
        "force_max_physics_n": round(float(phys.max()), 4),
        "force_first_half_second_min_n": round(float(start.min()), 4),
        "force_first_half_second_max_n": round(float(start.max()), 4),
        "physics_steps_without_contact": int((phys <= 0.0).sum()),
        "physics_steps_above_1p5x_mean": int((phys > 1.5 * mean).sum()),
        "share_within_10pct_of_mean": round(float((np.abs(fn - mean) <= 0.1 * mean).mean()), 4),
        "share_within_20pct_of_mean": round(float((np.abs(fn - mean) <= 0.2 * mean).mean()), 4),
        "friction_mean_n": round(float(friction.mean()), 4),
        "friction_std_n": round(float(friction.std()), 5),
        "friction_over_normal": round(float(friction.mean() / max(mean, 1e-9)), 4),
        "side_force_abs_mean_n": round(float(np.abs(tr["f_side"][a:b]).mean()), 4),
        "tcp_lag_m_mean": round(float((tr["ref_along"][a:b] - tr["tcp_along"][a:b]).mean()), 5),
        "tcp_lateral_m_max": round(float(tr["tcp_lateral"][a:b].max()), 5),
        "tcp_z_span_m": round(float(tr["tcp_z"][a:b].max() - tr["tcp_z"][a:b].min()), 5),
    }


def _run(env_cfg, args, stats: dict, t0: float) -> int:
    import numpy as np
    import torch
    from isaaclab.envs import ManagerBasedRLEnv

    import force
    import postcond
    import primitive_eval
    import primitive_lab as lab
    import wipe_mdp

    p = wipe_lab.variant(args.variant)
    if args.device is not None:
        env_cfg.sim.device = args.device
    env = ManagerBasedRLEnv(cfg=env_cfg)
    dev = env.device
    n = env.num_envs
    robot, obj = env.scene["robot"], env.scene["object"]
    sensors = env.scene.sensors
    store = wipe_lab.WipeStartStore(args.store)
    band = wipe_lab.require_force_band(env_cfg.success_force_band)
    decim = int(env_cfg.decimation)
    origin = _t(env.scene.env_origins)
    sched = wipe_lab.WipeSchedule(dt=float(env.step_dt))
    finite = True

    def step(action):
        nonlocal finite
        obs, _, _, truncated, _ = env.step(action)
        finite = finite and bool(torch.isfinite(obs["policy"]).all())
        return obs, truncated

    def hold():
        a = torch.zeros(n, lab.ACTION_DIM, device=dev)
        a[:, 6] = 1.0
        return a

    # where the normal force sits in the policy observation
    names = env.observation_manager.active_terms["policy"]
    dims = [int(np.prod(d)) for d in env.observation_manager.group_obs_term_dim["policy"]]
    obs_at = sum(dims[: names.index("normal_force")])

    def raw_normal():
        """The sensors' own history buffer, newest sample, NOT through the helper's
        just-reset mask: the buffer Isaac Lab's reset leaves untouched."""
        total = sum(
            force.contact_force_w(sensors[k].data, history=True)[:, 0] for k in force.PRESS_SENSORS
        )
        return float((total[0] * torch.tensor(p.surface_normal, device=dev)).sum())

    def force_reading(obs) -> dict:
        hist = force.normal_force_history(env, p.surface_normal, require_filtered=True)
        return {
            "helper_n": round(float(wipe_mdp.normal_force(env)[0]), 6),
            "history_abs_max_n": round(float(hist.abs().max()), 6),
            "obs_n": round(float(obs["policy"][0, obs_at]), 6),
            "raw_history_n": round(raw_normal(), 4),
            "tcp_above_surface_m": round(float(wipe_mdp.tcp_local(env)[0, 2]) - p.surface_top, 5),
        }

    arm = env.action_manager.get_term("arm_action")
    stats.update(
        {
            "git_commit": args.commit,
            "seed": args.seed,
            "variant": args.variant,
            "task": wipe_lab.TASK,
            "num_envs": n,
            "device": str(dev),
            "physics_dt": float(env_cfg.sim.dt),
            "env_dt": float(env.step_dt),
            "decimation": decim,
            "action_dim": int(env.action_manager.total_action_dim),
            "arm_action": type(arm).__name__,
            "ik_relative": bool(arm.cfg.controller.use_relative_mode),
            "gripper_action": type(env.action_manager.get_term("gripper_action")).__name__,
            "obs_dim": int(env.observation_manager.group_obs_dim["policy"][0]),
            "force_source": "force.normal_force",
            "force_reduce": p.force_reduce,
            "force_filtered": all(force.is_filtered(sensors[k].data) for k in force.PRESS_SENSORS),
            "press_sensors": {
                k: {
                    "bodies": list(sensors[k].body_names),
                    "history_length": int(sensors[k].cfg.history_length),
                    "update_period": float(sensors[k].cfg.update_period),
                }
                for k in force.PRESS_SENSORS
            },
            "lazy_sensor_update": bool(env_cfg.scene.lazy_sensor_update),
            "fixture": True,
            "fixture_force_band": list(band),
            "fixture_note": "the force band is a FIXTURE of this scene check, not the "
            "preregistered band and not a proposal for it; nothing here is a result",
            "split": wipe_lab.CHECK_SPLIT,
            "prereg": wipe_lab.PREREG,
            "restore_tol": wipe_lab.RESTORE_TOL,
            "path_cells": wipe_lab.PATH_CELLS,
            "required_cells": wipe_lab.REQUIRED_CELLS,
            "min_path_fraction": wipe_lab.MIN_PATH_FRACTION,
            "columns": list(postcond.COLUMNS),
        }
    )

    def episode(depth=None, speed=None, lift_at=None, with_object=True, stop_at=None):
        """One scripted wipe from the settled start state. Returns (log, traces, plan, obs,
        the last action, what the first control step moved)."""
        obs, _, _ = wipe_mdp.settle_start_state(env)
        if not with_object:  # park the object on the surface, away from the path
            side = -1.0 if state.path_dir[1] >= 0 else 1.0
            park = torch.tensor(
                [
                    p.surface_pos[0] - p.surface_size[0] / 2 + 0.04,
                    side * (p.surface_size[1] / 2 - 0.05),
                    state.object_pos[2],
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ],
                device=dev,
            )[None].repeat(n, 1)
            park[:, :3] += origin
            obj.write_root_pose_to_sim_index(root_pose=park, env_ids=torch.arange(n, device=dev))
        speed_ = p.slide_speed if speed is None else speed
        plan = wipe_lab.wipe_plan(state, p, band)
        clock = postcond.PressClock(float(env.step_dt))
        refs = {"push": {"ref_pos": _t(obj.data.root_pos_w)[:, :3].clone()}, "press": {}}
        log = postcond.EpisodeLog()
        tr = {}
        ready, first_step_moved = wipe_mdp.read_back(env), None
        pushing = False
        u = torch.tensor([state.path_dir[0], state.path_dir[1], 0.0], device=dev)
        side_dir = torch.tensor([-state.path_dir[1], state.path_dir[0], 0.0], device=dev)
        total = sched.total(state.path_length, speed_) if stop_at is None else stop_at
        for t in range(total):
            ref = wipe_lab.reference(state, p, sched, t, depth=depth, speed=speed, lift_at=lift_at)
            if "push" in ref["active"] and not pushing:  # push becomes active: its reference
                pushing = True
                refs["push"]["ref_pos"] = _t(obj.data.root_pos_w)[:, :3].clone()
            if t == sched.press_start:
                clock.reset()
            tcp_pos = torch.tensor(ref["tcp_pos"], device=dev, dtype=torch.float32).expand(n, 3)
            tcp_quat = torch.tensor(ref["tcp_quat"], device=dev, dtype=torch.float32).expand(n, 4)
            action = wipe_mdp.tcp_action(
                env, tcp_pos, tcp_quat, lab.SCRIPT_MAX_DPOS, lab.SCRIPT_MAX_DROT
            )
            obs, _ = step(action)
            if t == 0:
                first_step_moved = _round(wipe_lab.restore_errors(ready, wipe_mdp.read_back(env)))
            s = wipe_mdp.sim_state(env)
            refs["press"] = clock.update(
                s["normal_force"], plan["press"]["force_min"], plan["press"]["force_max"]
            )
            ok = postcond.evaluate(s, plan, refs)
            err = postcond.errors(s, plan, refs)
            hist = force.normal_force_history(env, p.surface_normal, require_filtered=True)
            local = wipe_mdp.tcp_local(env)
            along, lateral = wipe_lab.path_progress(local, state.path_start, state.path_dir)
            obj_along, obj_lateral = postcond.push_components(s, plan["push"], refs["push"])
            margin = torch.minimum(
                _t(robot.data.joint_pos)[0, :7] - _t(robot.data.soft_joint_pos_limits)[0, :7, 0],
                _t(robot.data.soft_joint_pos_limits)[0, :7, 1] - _t(robot.data.joint_pos)[0, :7],
            ).min()
            log.append(
                state=postcond.state_row(
                    _t(robot.data.joint_pos)[0].cpu().numpy(),
                    _t(robot.data.joint_vel)[0].cpu().numpy(),
                    s["ee_pos"][0].cpu().numpy(),
                    s["ee_quat"][0].cpu().numpy(),
                    float(s["gripper_width"][0]),
                    s["obj_pos"][0].cpu().numpy(),
                    s["obj_quat"][0].cpu().numpy(),
                    _t(obj.data.root_lin_vel_w)[0].cpu().numpy(),
                    contact_force=s["contact_force"][0].cpu().numpy(),
                    origin=origin[0].cpu().numpy(),
                ),
                action=action[0].cpu().numpy(),
                active=ref["active"],
                plan=plan,
                postcond={k: bool(v[0]) for k, v in ok.items()},
                task_done=bool(wipe_mdp.wipe_success(env)[0]),
                extras={
                    "wipe.normal_force_n": float(s["normal_force"][0]),
                    "wipe.covered_cells": int(wipe_mdp.covered_cells(env)[0]),
                    "wipe.path_along_m": float(along[0]),
                    "wipe.path_lateral_m": float(lateral[0]),
                    "wipe.in_band_s": float(refs["press"]["in_band_s"][0]),
                    "wipe.press_error_n": float(err["press"][0]),
                    "wipe.push_error_m": float(err["push"][0]),
                    "wipe.object_along_m": float(obj_along[0]),
                    "wipe.object_lateral_m": float(obj_lateral[0]),
                    "wipe.held": bool(primitive_eval.held(s)[0]),
                },
            )
            for k, v in (
                ("fn", s["normal_force"][0]),
                ("fn_mean", hist[0].mean()),
                ("f_along", (s["friction_force"][0] * u).sum()),
                ("f_side", (s["friction_force"][0] * side_dir).sum()),
                ("tcp_along", along[0]),
                ("tcp_lateral", lateral[0]),
                ("tcp_z", local[0, 2]),
                ("ref_along", ref["path_s"]),
                ("tcp_error", torch.linalg.norm(local[0] - tcp_pos[0])),
                ("obj_minus_tcp_along", ((s["obj_pos"][0] - s["ee_pos"][0]) * u).sum()),
                ("joint_margin", margin),
            ):
                tr.setdefault(k, []).append(float(v))
            tr.setdefault("fn_phys", []).extend(hist[0].flip(0).tolist())  # oldest first
        tr = {k: np.asarray(v, dtype=np.float64) for k, v in tr.items()}
        return log, tr, plan, obs, action, first_step_moved

    with torch.no_grad():
        # ---- 2. the first reset makes (or loads), saves and restores the start state
        env.reset()
        state = wipe_mdp.start_state(env)
        state_id = state.id
        first = wipe_mdp.read_back(env)
        restore = {"saved_vs_readback": _round(wipe_lab.restore_errors(state, first))}
        stats["start_state"] = {
            "id": state_id,
            "seed": state.seed,
            "path_start": list(state.path_start),
            "path_dir": list(state.path_dir),
            "path_length": state.path_length,
            "object_pos": list(state.object_pos),
            "tcp_pos": list(state.tcp_pos),
            "dr": state.dr,
            "store": args.store,
            "made_here": args.start_state_id is None,
        }
        step(hold())
        one_step_a = wipe_mdp.read_back(env)

        # ---- 3. load it from the store by id, restore again, compare the two read-backs
        loaded = store.load(state_id)
        restore["id_roundtrip"] = bool(loaded == state and loaded.id == state_id)
        wipe_mdp.set_start_state(env, loaded)
        env.reset()
        second = wipe_mdp.read_back(env)
        restore["between_restores"] = _round(wipe_lab.restore_errors(first, second))
        step(hold())
        one_step_b = wipe_mdp.read_back(env)
        # information, not a criterion: PhysX after ONE control step from the same state,
        # and how far that one step moved things in each of the two episodes
        restore["after_one_step"] = _round(wipe_lab.restore_errors(one_step_a, one_step_b))
        restore["one_step_moved_first_reset"] = _round(wipe_lab.restore_errors(first, one_step_a))
        restore["one_step_moved_second_reset"] = _round(wipe_lab.restore_errors(first, one_step_b))
        # information: is the state a function of the seed alone on this machine?
        again = wipe_mdp.make_start_state(env, state.seed, state.split)
        restore["remade_from_seed_same_id"] = bool(again.id == state_id)

        # ---- every start-state switch goes through `settle_start_state`
        stats["settle"] = []
        others = [wipe_mdp.make_start_state(env, s) for s in wipe_lab.switch_seeds(state.seed)]
        for target in (*others, state):
            _, _, jump = wipe_mdp.settle_start_state(env, target, measure=True)
            ready = wipe_mdp.read_back(env)
            step(hold())  # what the first step of a scored episode would do
            moved = wipe_lab.restore_errors(ready, wipe_mdp.read_back(env))
            stats["settle"].append(
                {
                    "seed": target.seed,
                    "id": target.id,
                    "restored": _round(wipe_lab.restore_errors(target, ready)),
                    "settle_step_moved": _round(jump),
                    "moved_after_settle": _round(moved),
                }
            )

        # the arm holds still: nothing touches, the object stays where it was put
        env.reset()
        for _ in range(HOLD_STEPS):
            step(hold())
        settled = wipe_mdp.read_back(env)
        stats["hold"] = {
            "steps": HOLD_STEPS,
            "object_drift_m": round(
                float(np.abs(settled["object_pos"] - first["object_pos"]).max()), 6
            ),
            "normal_force_n": round(float(wipe_mdp.normal_force(env)[0]), 6),
            "covered_cells": int(wipe_mdp.covered_cells(env)[0]),
        }

        # ---- 4. sliding force: a measurement for the human, no verdict and no band
        traces, sliding = {}, []
        for depth, speed, with_object in SWEEP:
            _, tr, _, _, _, moved = episode(depth=depth, speed=speed, with_object=with_object)
            key = f"slide_{depth * 1000:g}mm_{speed * 100:g}cms" + ("" if with_object else "_bare")
            row = {"depth_m": depth, "speed_m_s": speed, "with_object": with_object, "key": key}
            row.update(slide_stats(tr, sched, state.path_length, speed, decim))
            row["first_step_moved"] = moved
            sliding.append(row)
            for k, v in tr.items():
                traces[f"{key}/{k}"] = v
        stats["sliding"] = sliding
        steady = [
            r for r in sliding if r["with_object"] and r["physics_steps_without_contact"] == 0
        ]
        if steady:
            stats["sliding_force_range_n"] = [
                min(r["force_min_n"] for r in steady),
                max(r["force_max_n"] for r in steady),
            ]
            stats["sliding_noise_std_n"] = [
                min(r["force_std_env_rate_n"] for r in steady),
                max(r["force_std_env_rate_n"] for r in steady),
            ]

        # ---- 5. both reset paths, while the fingers press
        reset = {}
        _, _, _, obs, _, _ = episode(stop_at=sched.slide_start)
        before = force_reading(obs)
        obs, _ = env.reset()
        reset["explicit"] = dict(force_reading(obs), force_before_n=before["helper_n"])
        obs, _ = step(hold())
        reset["explicit"]["helper_after_one_step_n"] = force_reading(obs)["helper_n"]

        _, _, _, obs, pressing, _ = episode(stop_at=sched.slide_start)
        before = force_reading(obs)
        cells_before = int(wipe_mdp.covered_cells(env)[0])
        env.episode_length_buf[:] = env.max_episode_length  # the next step times out
        obs, truncated = step(pressing)  # still pressing while the env resets itself
        reset["auto"] = dict(
            force_reading(obs),
            force_before_n=before["helper_n"],
            truncated=bool(truncated[0]),
            covered_cells_after=int(wipe_mdp.covered_cells(env)[0]),
            last_episode_cells=int(wipe_mdp.tracker(env)["last_covered"][0]),
            cells_before=cells_before,
        )
        obs, _ = step(hold())
        reset["auto"]["helper_after_one_step_n"] = force_reading(obs)["helper_n"]
        stats["reset"] = reset

        # ---- 6. the scripted demos, each from the settled start state
        demos, fixtures = {}, []
        pi = [postcond.primitives.VOCAB.index(k) for k in ("press", "push")]
        for name, spec in DEMOS:
            log, tr, plan, _, _, moved = episode(depth=spec["depth"], lift_at=spec["lift_at"])
            cols, extras, raw = log.arrays(), log.extras(), log.raw_postcond()
            try:
                log.validate()
                columns_ok, columns_error = True, None
            except ValueError as exc:
                columns_ok, columns_error = False, str(exc)
            cells = int(wipe_mdp.covered_cells(env)[0])
            success = bool(wipe_mdp.wipe_success(env)[0])
            replay = wipe_lab.coverage(
                extras["wipe.path_along_m"],
                extras["wipe.path_lateral_m"],
                extras["wipe.normal_force_n"],
                state.path_length,
                band,
                p,
            )
            a = sched.slide_start
            b = a + sched.slide_steps(state.path_length, p.slide_speed)
            slide = slide_stats(tr, sched, state.path_length, p.slide_speed, decim)
            demos[name] = {
                "expected_success": spec["expected_success"],
                "success": success,
                "covered_cells": cells,
                "covered_fraction": round(cells / wipe_lab.PATH_CELLS, 4),
                "required_cells": wipe_lab.REQUIRED_CELLS,
                "tracker_matches_trace": bool(
                    int(replay["covered_cells"][-1]) == cells
                    and np.array_equal(replay["covered_cells"], extras["wipe.covered_cells"])
                ),
                "task_done_last": bool(cols["task_done"][-1]),
                "task_done_first_step": int(np.argmax(cols["task_done"]))
                if cols["task_done"].any()
                else None,
                "steps": len(log),
                "first_step_moved": moved,
                "plan": plan,
                "depth_m": p.press_depth if spec["depth"] is None else spec["depth"],
                "lift_at": spec["lift_at"],
                "columns_ok": columns_ok,
                "columns_error": columns_error,
                "postcond_steps": {
                    "press": int(raw[:, pi[0]].sum()),
                    "push": int(raw[:, pi[1]].sum()),
                },
                "postcond_while_sliding": {
                    "press": round(float(raw[a:b, pi[0]].mean()), 4),
                    "push": round(float(raw[a:b, pi[1]].mean()), 4),
                },
                "postcond_last": {"press": bool(raw[-1, pi[0]]), "push": bool(raw[-1, pi[1]])},
                "force_while_sliding_n": [
                    slide["force_min_n"],
                    slide["force_mean_n"],
                    slide["force_max_n"],
                ],
                "path_reached_m": round(float(extras["wipe.path_along_m"].max()), 5),
                "object_along_m_last": round(float(extras["wipe.object_along_m"][-1]), 5),
                "object_lateral_m_last": round(float(extras["wipe.object_lateral_m"][-1]), 5),
                "push_error_m_last": round(float(extras["wipe.push_error_m"][-1]), 5),
                "held_steps": int(extras["wipe.held"].sum()),
                "tool_front_m": round(
                    float(tr["obj_minus_tcp_along"][b - 50 : b].mean()) - p.object_size[0] / 2, 5
                ),
                "tcp_error_m_max_while_sliding": round(float(tr["tcp_error"][a:b].max()), 5),
                "joint_limit_margin_rad_min": round(float(tr["joint_margin"].min()), 4),
            }
            for k, v in {**cols, **extras, "raw_postcond": raw}.items():
                traces[f"{name}/{k}"] = v
            traces[f"{name}/fn_phys"] = tr["fn_phys"]
            # a recorded episode for the offline tests of the success function
            fixtures.append(
                {
                    "name": f"{name}_seed{state.seed}",
                    "variant": p.name,
                    "start_state_id": state_id,
                    "path_length": state.path_length,
                    "fixture_force_band": list(band),
                    "first_step": sched.press_start,
                    "along": [
                        round(float(v), 6) for v in extras["wipe.path_along_m"][sched.press_start :]
                    ],
                    "lateral": [
                        round(float(v), 6)
                        for v in extras["wipe.path_lateral_m"][sched.press_start :]
                    ],
                    "force": [
                        round(float(v), 5)
                        for v in extras["wipe.normal_force_n"][sched.press_start :]
                    ],
                    "covered_cells": cells,
                    "success_at_fixture_band": success,
                }
            )
        env.reset()
        restore["after_episode"] = _round(wipe_lab.restore_errors(first, wipe_mdp.read_back(env)))
        stats["restore"] = restore
        stats["demos"] = demos
        stats["schedule"] = {
            k: getattr(sched, k) for k in ("settle", "approach", "descend", "press_hold", "finish")
        }
        stats["schedule"]["total"] = sched.total(state.path_length, p.slide_speed)
        stats["recorded_episodes"] = fixtures

    stats["finite"] = finite and all(
        bool(np.isfinite(np.asarray(v, dtype=float)).all())
        for k, v in traces.items()
        if not k.endswith(("conformal_set", "surprise"))
    )
    stats["check_s"] = round(time.time() - t0, 1)
    problems = wipe_lab.evaluate_check(stats)
    stats["problems"] = problems

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            f.write(json.dumps(stats, indent=2, sort_keys=True) + "\n")
        np.savez_compressed(os.path.splitext(args.out)[0] + "_traces.npz", **traces)
    print("WIPE_CHECK_SUMMARY: " + json.dumps(stats, sort_keys=True), flush=True)
    print("WIPE_CHECK_TRACKING: " + json.dumps(_tracking(stats), sort_keys=True), flush=True)
    print(
        f"WIPE_CHECK_START: seed {args.seed} -> start state {state_id} (path {state.path_length:.3f} m); "
        f"restore errors {restore}",
        flush=True,
    )
    for s in stats["settle"]:
        print(
            f"WIPE_CHECK_SETTLE: switch to seed {s['seed']} ({s['id']}): the settling step moved the box "
            f"{s['settle_step_moved']['object_pos']:.2e} m, the first step after the settle "
            f"{s['moved_after_settle']['object_pos']:.2e} m (tolerance {wipe_lab.SETTLE_TOL_POS})",
            flush=True,
        )
    for r in sliding:
        print(
            f"WIPE_CHECK_SLIDING: depth {r['depth_m'] * 1000:g} mm at {r['speed_m_s'] * 100:g} cm/s"
            f"{'' if r['with_object'] else ' (no object)'}: normal {r['force_mean_n']:.2f} N "
            f"(min {r['force_min_n']:.2f}, max {r['force_max_n']:.2f}; {r['force_path_start_n']:.2f} at the "
            f"path's start -> {r['force_path_end_n']:.2f} at its end, noise about that trend "
            f"{r['force_noise_about_trend_n']:.3f}; static before {r['force_static_before_n']:.2f}), "
            f"friction {r['friction_mean_n']:.2f} N ({r['friction_over_normal']:.2f} of normal), "
            f"{r['physics_steps_without_contact']} physics steps without contact",
            flush=True,
        )
    for path, r in reset.items():
        print(
            f"WIPE_CHECK_RESET: {path}: pressing {r['force_before_n']:.3f} N before; right after the "
            f"reset helper {r['helper_n']} N, history {r['history_abs_max_n']} N, observation "
            f"{r['obs_n']} N (the sensor's own history buffer still holds {r['raw_history_n']} N)",
            flush=True,
        )
    for name, d in demos.items():
        print(
            f"WIPE_CHECK_DEMO: {name}: in band over {d['covered_cells']}/{wipe_lab.PATH_CELLS} path cells, "
            f"FIXTURE band {list(band)} N (needs {d['required_cells']}) -> success {d['success']} "
            f"(expected {d['expected_success']}); force while sliding min/mean/max "
            f"{d['force_while_sliding_n']} N; postcond while sliding {d['postcond_while_sliding']}; "
            f"the first step moved the box {d['first_step_moved']['object_pos']:.2e} m",
            flush=True,
        )
    print("WIPE_CHECK_NOTE: " + stats["fixture_note"], flush=True)
    if problems:
        print("WIPE_CHECK_FAIL: " + "; ".join(problems), flush=True)
        rc = 1
    else:
        print(f"WIPE_CHECK_OK: start state {state_id}, {len(demos)} scripted demos", flush=True)
        rc = 0
    env.close()
    return rc


def _tracking(stats: dict) -> dict:
    """Flat tags / params / metrics for one MLflow run (scripts/wipe_track.py)."""
    start, restore = stats["start_state"], stats["restore"]
    params = {
        "seed": stats["seed"],
        "variant": stats["variant"],
        "start_state_id": start["id"],
        "path_length_m": start["path_length"],
        "num_envs": stats["num_envs"],
        "physics_dt": stats["physics_dt"],
        "env_dt": stats["env_dt"],
        "action_dim": stats["action_dim"],
        "fixture_force_band_lo_n": stats["fixture_force_band"][0],
        "fixture_force_band_hi_n": stats["fixture_force_band"][1],
        "force_source": stats["force_source"],
        "force_reduce": stats["force_reduce"],
        "path_cells": stats["path_cells"],
        "min_path_fraction": stats["min_path_fraction"],
        "restore_tol": stats["restore_tol"],
        "schedule_steps": stats["schedule"]["total"],
    }
    metrics = {"check_s": stats["check_s"]}
    for key in ("saved_vs_readback", "between_restores", "after_episode", "after_one_step"):
        metrics[f"restore_{key}_max"] = max(restore[key].values())
    metrics["restore_remade_from_seed_same_id"] = int(restore["remade_from_seed_same_id"])
    for name in ("settle_step_moved", "moved_after_settle"):
        metrics[f"settle_{name}_object_pos_max"] = max(
            s[name]["object_pos"] for s in stats["settle"]
        )
    for part, rows in (("sliding", stats["sliding"]), ("demos", stats["demos"].values())):
        metrics[f"{part}_first_step_object_pos_max"] = max(
            r["first_step_moved"]["object_pos"] for r in rows
        )
    for path, r in stats["reset"].items():
        metrics[f"reset_{path}_force_before_n"] = r["force_before_n"]
        metrics[f"reset_{path}_helper_n"] = r["helper_n"]
        metrics[f"reset_{path}_history_abs_max_n"] = r["history_abs_max_n"]
        metrics[f"reset_{path}_obs_n"] = r["obs_n"]
        metrics[f"reset_{path}_raw_history_n"] = r["raw_history_n"]
    for r in stats["sliding"]:
        k = r["key"].replace(".", "p")
        for name in (
            "force_static_before_n", "force_mean_n", "force_min_n", "force_max_n",
            "force_std_env_rate_n", "force_std_physics_rate_n", "force_path_start_n",
            "force_path_end_n", "force_noise_about_trend_n", "friction_mean_n",
            "friction_over_normal", "physics_steps_without_contact",
        ):  # fmt: skip
            metrics[f"{k}_{name}"] = r[name]
    for name, d in stats["demos"].items():
        metrics[f"fixture_{name}_success"] = int(d["success"])
        metrics[f"fixture_{name}_covered_fraction"] = d["covered_fraction"]
        metrics[f"{name}_postcond_press_while_sliding"] = d["postcond_while_sliding"]["press"]
        metrics[f"{name}_postcond_push_while_sliding"] = d["postcond_while_sliding"]["push"]
        metrics[f"{name}_columns_ok"] = int(d["columns_ok"])
    return {
        "status": "failed" if wipe_lab.evaluate_check(stats) else "passed",
        "params": params,
        "metrics": metrics,
    }


if __name__ == "__main__":
    try:
        rc = main()
    except Exception as exc:
        import traceback

        traceback.print_exc()
        print(f"WIPE_CHECK_FAIL: {type(exc).__name__}: {exc}", flush=True)
        rc = 1
    sys.stdout.flush()
    os._exit(rc)
