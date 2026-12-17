"""Pour scene check, headless, on the GPU, batch 1 (make isaaclab.check TASK=pour).

    isaaclab.sh -p pour_check.py --headless --seed 0 --store /checkpoints/isaaclab/pour/start_states
                [--fixture-bead-fraction 0.5] [--variant pilot_b_v0] [--out /checkpoints/....json]

One Kit boot, one env build (`pour_env.make_env_cfg`, 1 env), then:

  1. threshold  building the config without a bead fraction raises (it has no default)
  2. start      the first reset makes the start state of `--seed`, saves it under its content
                id, and restores it; the state is read back from PhysX (saved vs read back)
  3. restore    the state is loaded from the store by id and restored again: the two
                read-backs must agree within 1e-5 (bead positions, cup, bowl, joints)
  4. contain    the arm holds still for 11 s (`pour_lab.CONTAIN_HOLD_STEPS`): FAILS when a
                bead leaves the cup, goes further into a wall than
                `pour_lab.contain_wall_tol` at any control step, or the cup is not held.
                Judged on positions; "at rest" is a position change too (no verdict)
  5. demos      three SCRIPTED, time-indexed episodes from that same restored state, tracked
                through the env's task-space action: `pour` (transport over the bowl, tilt),
                `miss` (the same pour, beside the bowl), `no_tilt` (transport only). Each logs
                the PLAN.md 4.9 columns per step (`postcond.EpisodeLog`) and is scored by
                `pour_lab.pour_success` on the LAST step

THE BEAD FRACTION USED HERE IS A FIXTURE (`--fixture-bead-fraction`), chosen only so that the
success code can be exercised. It is not the preregistered threshold, and nothing this script
prints is a result: pour is a held-out pair (DECISIONS.md D18, D24).

Prints ``POUR_CHECK_SUMMARY: {json}``, ``POUR_CHECK_TRACKING: {json}``, then ``POUR_CHECK_OK``
or ``POUR_CHECK_FAIL: <reasons>`` (exit 1), INSIDE the launch block (Kit's app.close() ends
the process). The verdict logic is pour_lab.evaluate_check.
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

import pour_lab  # noqa: E402  (Kit-free)

# FIXTURE, not the preregistered fraction: half the beads. Only to exercise the success code.
CHECK_FIXTURE_BEAD_FRACTION = 0.5
MISS_LATERAL = 0.20  # m beside the bowl: the `miss` demo
HOLD_STEPS = 25
DEMOS = (
    ("pour", {"lateral": 0.0, "tilt": True, "expected_success": True}),
    ("miss", {"lateral": MISS_LATERAL, "tilt": True, "expected_success": False}),
    ("no_tilt", {"lateral": 0.0, "tilt": False, "expected_success": False}),
)


def _parse():
    from isaaclab_tasks.utils import add_launcher_args, setup_preset_cli

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument(
        "--start-state-id", default=None, help="restore this saved state instead of making one"
    )
    p.add_argument("--store", required=True, help="start-state directory (container path)")
    p.add_argument("--variant", default=pour_lab.DEFAULT_VARIANT)
    p.add_argument("--fixture-bead-fraction", type=float, default=CHECK_FIXTURE_BEAD_FRACTION)
    p.add_argument("--commit", default="unknown")
    p.add_argument("--out", default=None, help="write the summary JSON here (container path)")
    add_launcher_args(p)
    args, hydra_args = setup_preset_cli(p)
    sys.argv = [sys.argv[0]] + hydra_args
    return args


def main() -> int:
    t0 = time.time()
    args = _parse()
    import pour_env

    stats = {"threshold_required": _threshold_is_required(pour_env, args)}
    env_cfg = pour_env.make_env_cfg(
        success_bead_fraction=args.fixture_bead_fraction,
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
            print(f"POUR_CHECK_FAIL: {type(exc).__name__}: {exc}", flush=True)
            rc = 1
        sys.stdout.flush()
    return rc


def _threshold_is_required(pour_env, args) -> bool:
    """True when neither way of building the config works without a bead fraction."""
    raised = 0
    try:
        pour_env.PourEnvCfg().validate()
    except Exception as exc:
        raised += "success_bead_fraction" in str(exc)
    try:
        pour_env.make_env_cfg(success_bead_fraction=None, seed=args.seed)
    except pour_lab.PourConfigError:
        raised += 1
    return raised == 2


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def _round(d: dict, digits: int = 9) -> dict:
    return {k: round(float(v), digits) for k, v in d.items()}


def _run(env_cfg, args, stats: dict, t0: float) -> int:
    import numpy as np
    import torch
    from isaaclab.envs import ManagerBasedRLEnv

    import postcond
    import pour_mdp
    import primitive_eval
    import primitive_lab as lab

    p = pour_lab.variant(args.variant)
    if args.device is not None:
        env_cfg.sim.device = args.device
    env = ManagerBasedRLEnv(cfg=env_cfg)
    dev = env.device
    n = env.num_envs
    robot, cup = env.scene["robot"], env.scene["cup"]
    store = pour_lab.PourStartStore(args.store)
    fraction = pour_lab.require_bead_fraction(env_cfg.success_bead_fraction)
    finite = True

    def step(action):
        nonlocal finite
        obs, _, terminated, truncated, _ = env.step(action)
        finite = finite and bool(torch.isfinite(obs["policy"]).all())
        return bool((terminated | truncated).any())

    def hold():
        a = torch.zeros(n, lab.ACTION_DIM, device=dev)
        a[:, 6] = 1.0
        return a

    arm = env.action_manager.get_term("arm_action")
    stats.update(
        {
            "git_commit": args.commit,
            "seed": args.seed,
            "variant": args.variant,
            "task": pour_lab.TASK,
            "num_envs": n,
            "device": str(dev),
            "physics_dt": float(env_cfg.sim.dt),
            "env_dt": float(env.step_dt),
            "action_dim": int(env.action_manager.total_action_dim),
            "arm_action": type(arm).__name__,
            "ik_relative": bool(arm.cfg.controller.use_relative_mode),
            "gripper_action": type(env.action_manager.get_term("gripper_action")).__name__,
            "obs_dim": int(env.observation_manager.group_obs_dim["policy"][0]),
            "fixture": True,
            "fixture_bead_fraction": fraction,
            "fixture_note": "the bead fraction is a FIXTURE of this scene check, not the "
            "preregistered threshold; nothing here is a result",
            "split": pour_lab.CHECK_SPLIT,
            "prereg": pour_lab.PREREG,
            "restore_tol": pour_lab.RESTORE_TOL,
            "columns": list(postcond.COLUMNS),
        }
    )

    with torch.no_grad():
        # ---- 2. the first reset makes (or loads), saves and restores the start state
        env.reset()
        state = pour_mdp.start_state(env)
        state_id = state.id
        first = pour_mdp.read_back(env)
        restore = {"saved_vs_readback": _round(pour_lab.restore_errors(state, first))}
        local = pour_lab._rotate_inv(
            np.asarray(state.cup_quat)[None], np.asarray(state.bead_pos) - np.asarray(state.cup_pos)
        )
        reach = p.cup_inner_radius - p.bead_radius + 1e-6
        stats["beads_in_cup_at_start"] = bool(
            (np.abs(local[:, :2]).max() <= reach)
            and (local[:, 2].min() >= -p.cup_height / 2 + p.cup_floor + p.bead_radius - 1e-6)
            and (local[:, 2].max() <= p.cup_height / 2)
        )
        stats["start_state"] = {
            "id": state_id,
            "seed": state.seed,
            "num_beads": state.num_beads,
            "bowl_pos": list(state.bowl_pos),
            "cup_pos": list(state.cup_pos),
            "tcp_pos": list(state.tcp_pos),
            "dr": state.dr,
            "store": args.store,
            "made_here": args.start_state_id is None,
        }
        step(hold())
        one_step_a = pour_mdp.read_back(env)

        # ---- 3. load it from the store by id, restore again, compare the two read-backs
        loaded = store.load(state_id)
        restore["id_roundtrip"] = bool(loaded == state and loaded.id == state_id)
        pour_mdp.set_start_state(env, loaded)
        env.reset()
        second = pour_mdp.read_back(env)
        restore["between_restores"] = _round(pour_lab.restore_errors(first, second))
        step(hold())
        one_step_b = pour_mdp.read_back(env)
        # information, not a criterion: PhysX after ONE control step from the same state
        restore["after_one_step"] = _round(pour_lab.restore_errors(one_step_a, one_step_b))
        # information: is the state a function of the seed alone on this machine?
        again = pour_mdp.make_start_state(env, state.seed, state.split)
        restore["remade_from_seed_same_id"] = bool(again.id == state_id)

        # the cup stays in the hand and the beads in the cup while the arm holds still
        env.reset()
        for _ in range(HOLD_STEPS):
            step(hold())
        held = primitive_eval.held(pour_mdp.sim_state(env))
        settled = pour_mdp.read_back(env)
        stats["hold"] = {
            "steps": HOLD_STEPS,
            "held": int(held.sum()),
            "bead_drift_m_max": round(
                float(np.abs(settled["bead_pos"] - first["bead_pos"]).max()), 6
            ),
            "cup_drift_m": round(float(np.abs(settled["cup_pos"] - first["cup_pos"]).max()), 6),
            "beads_in_bowl": int(pour_mdp.bead_counts(env)[0]),
        }

        # ---- 4. containment: a long hold with a verdict, judged on positions
        traces = {}
        env.reset()
        watch = pour_lab.ContainmentHold(p, state.num_beads, env.step_dt)
        for _ in range(pour_lab.CONTAIN_HOLD_STEPS):
            ended = step(hold())
            back = pour_mdp.read_back(env)
            watch.add(
                back["bead_pos"],
                back["cup_pos"],
                back["cup_quat"],
                held=primitive_eval.held(pour_mdp.sim_state(env))[0],
                bead_speed=pour_mdp.bead_state(env)["bead_speed"][0, : state.num_beads]
                .cpu()
                .numpy(),
                cup_speed=torch.linalg.norm(_t(cup.data.root_lin_vel_w)[0]),
                reset=ended,
            )
        stats["containment"] = watch.summary()
        for k, v in watch.arrays().items():
            traces[f"containment/{k}"] = v

        # ---- 5. the scripted demos, each from the restored start state
        sched = pour_lab.PourSchedule()
        demos, fixtures = {}, []
        worst = dict.fromkeys(pour_lab.READBACK_KEYS, 0.0)
        for name, spec in DEMOS:
            env.reset()
            back = pour_lab.restore_errors(first, pour_mdp.read_back(env))
            worst = {k: max(worst[k], v) for k, v in back.items()}
            lateral = spec["lateral"]
            plan = pour_lab.pour_plan(state, p, lateral=lateral)
            if lateral and abs(plan["transport"]["target_y"]) > abs(
                pour_lab.pour_plan(state, p, lateral=-lateral)["transport"]["target_y"]
            ):
                plan = pour_lab.pour_plan(
                    state, p, lateral=-lateral
                )  # the side nearer the robot's axis
            refs = {"tilt": {"ref_quat": _t(cup.data.root_quat_w).clone()}}
            log = postcond.EpisodeLog()
            origin = _t(env.scene.env_origins)
            for t in range(sched.total):
                ref = pour_lab.reference(state, plan, sched, t, tilt=spec["tilt"])
                tcp_pos = torch.tensor(ref["tcp_pos"], device=dev, dtype=torch.float32).expand(n, 3)
                tcp_quat = torch.tensor(ref["tcp_quat"], device=dev, dtype=torch.float32).expand(
                    n, 4
                )
                action = pour_mdp.tcp_action(
                    env, tcp_pos, tcp_quat, lab.SCRIPT_MAX_DPOS, lab.SCRIPT_MAX_DROT
                )
                step(action)
                s = pour_mdp.sim_state(env)
                ok = postcond.evaluate(s, plan, refs)
                err = postcond.errors(s, plan, refs)
                count = pour_mdp.bead_counts(env)
                o = origin[0].cpu().numpy()
                log.append(
                    state=postcond.state_row(
                        _t(robot.data.joint_pos)[0].cpu().numpy(),
                        _t(robot.data.joint_vel)[0].cpu().numpy(),
                        s["ee_pos"][0].cpu().numpy(),
                        s["ee_quat"][0].cpu().numpy(),
                        float(s["gripper_width"][0]),
                        s["obj_pos"][0].cpu().numpy(),
                        s["obj_quat"][0].cpu().numpy(),
                        _t(cup.data.root_lin_vel_w)[0].cpu().numpy(),
                        origin=o,
                    ),
                    action=action[0].cpu().numpy(),
                    active=ref["active"],
                    plan=plan,
                    postcond={k: bool(v[0]) for k, v in ok.items()},
                    task_done=bool(pour_lab.pour_success(count, state.num_beads, fraction)[0]),
                    extras={
                        "pour.beads_in_bowl": int(count[0]),
                        "pour.bead_fraction": float(count[0]) / state.num_beads,
                        "pour.transport_error_m": float(err["transport"][0]),
                        "pour.tilt_error_rad": float(err["tilt"][0]),
                        "pour.held": bool(primitive_eval.held(s)[0]),
                        "pour.tcp_error_m": float(
                            torch.linalg.norm(s["ee_pos"][0] - origin[0] - tcp_pos[0])
                        ),
                    },
                )
            cols, extras, raw = log.arrays(), log.extras(), log.raw_postcond()
            try:
                log.validate()
                columns_ok, columns_error = True, None
            except ValueError as exc:
                columns_ok, columns_error = False, str(exc)
            b = pour_mdp.bead_state(env)
            in_bowl = pour_mdp.beads_in_bowl(env)[0, : state.num_beads]
            in_volume = pour_mdp.beads_in_bowl(env, at_rest=False)[0, : state.num_beads]
            count = int(in_bowl.sum())
            success = bool(pour_lab.pour_success(count, state.num_beads, fraction))
            ti = [postcond.primitives.VOCAB.index(k) for k in ("transport", "tilt")]
            tilt_steps = slice(sched.tilt_start + sched.tilt_ramp, sched.total)
            demos[name] = {
                "expected_success": spec["expected_success"],
                "success": success,
                "beads_in_bowl": count,
                "beads_in_volume_any_speed": int(in_volume.sum()),
                "num_beads": state.num_beads,
                "required_count": pour_lab.required_count(state.num_beads, fraction),
                "bead_fraction": round(count / state.num_beads, 6),
                "task_done_last": bool(cols["task_done"][-1]),
                "task_done_first_step": int(np.argmax(cols["task_done"]))
                if cols["task_done"].any()
                else None,
                "steps": len(log),
                "plan": plan,
                "lateral_m": lateral,
                "tilt": spec["tilt"],
                "columns_ok": columns_ok,
                "columns_error": columns_error,
                "postcond_steps": {
                    "transport": int(raw[:, ti[0]].sum()),
                    "tilt": int(raw[:, ti[1]].sum()),
                },
                "postcond_while_tilted": {
                    "transport": round(float(raw[tilt_steps, ti[0]].mean()), 4),
                    "tilt": round(float(raw[tilt_steps, ti[1]].mean()), 4),
                },
                "transport_error_m_end_of_transport": round(
                    float(extras["pour.transport_error_m"][sched.tilt_start - 1]), 5
                ),
                "transport_error_m_last": round(float(extras["pour.transport_error_m"][-1]), 5),
                "tilt_error_rad_last": round(float(extras["pour.tilt_error_rad"][-1]), 5),
                "held_last": bool(extras["pour.held"][-1]),
                "held_steps": int(extras["pour.held"].sum()),
                "tcp_error_m_max": round(float(extras["pour.tcp_error_m"].max()), 5),
                "joint_limit_margin_rad_min": round(
                    float(
                        torch.minimum(
                            _t(robot.data.joint_pos)[0, :7]
                            - _t(robot.data.soft_joint_pos_limits)[0, :7, 0],
                            _t(robot.data.soft_joint_pos_limits)[0, :7, 1]
                            - _t(robot.data.joint_pos)[0, :7],
                        ).min()
                    ),
                    4,
                ),
            }
            for k, v in {**cols, **extras, "raw_postcond": raw}.items():
                traces[f"{name}/{k}"] = v
            # a recorded state for the offline tests of the success function
            fixtures.append(
                {
                    "name": f"{name}_seed{state.seed}",
                    "variant": p.name,
                    "start_state_id": state_id,
                    "num_beads": state.num_beads,
                    "bead_pos": [
                        [round(float(v), 6) for v in row]
                        for row in (b["bead_pos"][0] - origin[0]).cpu().numpy()
                    ],
                    "bead_speed": [round(float(v), 6) for v in b["bead_speed"][0].cpu().numpy()],
                    "bowl_pos": [
                        round(float(v), 6) for v in (b["bowl_pos"][0] - origin[0]).cpu().numpy()
                    ],
                    "bowl_quat": [round(float(v), 6) for v in b["bowl_quat"][0].cpu().numpy()],
                    "beads_in_bowl": count,
                    "beads_in_volume_any_speed": int(in_volume.sum()),
                }
            )
        restore["after_episode"] = _round(worst)
        stats["restore"] = restore
        stats["demos"] = demos
        stats["schedule"] = {
            k: getattr(sched, k)
            for k in ("settle", "transport", "pause", "tilt_ramp", "tilt_hold", "rest", "total")
        }
        stats["recorded_states"] = fixtures

    stats["finite"] = finite and all(
        bool(np.isfinite(np.asarray(v, dtype=float)).all())
        for k, v in traces.items()
        if not k.endswith(("conformal_set", "surprise"))
    )
    stats["check_s"] = round(time.time() - t0, 1)
    problems = pour_lab.evaluate_check(stats)
    stats["problems"] = problems

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            f.write(json.dumps(stats, indent=2, sort_keys=True) + "\n")
        np.savez_compressed(os.path.splitext(args.out)[0] + "_traces.npz", **traces)
    print("POUR_CHECK_SUMMARY: " + json.dumps(stats, sort_keys=True), flush=True)
    print("POUR_CHECK_TRACKING: " + json.dumps(_tracking(stats), sort_keys=True), flush=True)
    print(
        f"POUR_CHECK_START: seed {args.seed} -> start state {state_id} ({state.num_beads} beads); restore errors {restore}",
        flush=True,
    )
    c = stats["containment"]
    print(
        f"POUR_CHECK_CONTAIN: {c['steps']} steps: {c['beads_left']}/{c['num_beads']} beads left the cup; "
        f"deepest wall reading {c['wall_depth_m_max'] * 1e3:.3f} mm (tolerance "
        f"{c['wall_tol_m'] * 1e3:g}) at {c['wall_worst']}; at rest by position change "
        f"{c['beads_at_rest']}/{c['num_beads']}; cup speed reported {c['reported_cup_speed_mean']:.4f}, "
        f"from positions {c['moved_cup_speed_mean']:.4f} m/s",
        flush=True,
    )
    for name, d in demos.items():
        print(
            f"POUR_CHECK_DEMO: {name}: {d['beads_in_bowl']}/{d['num_beads']} beads in the bowl, "
            f"FIXTURE fraction {fraction} (needs {d['required_count']}) -> success {d['success']} "
            f"(expected {d['expected_success']}); postcond while tilted {d['postcond_while_tilted']}; "
            f"held at the end {d['held_last']}",
            flush=True,
        )
    print("POUR_CHECK_NOTE: " + stats["fixture_note"], flush=True)
    if problems:
        print("POUR_CHECK_FAIL: " + "; ".join(problems), flush=True)
        rc = 1
    else:
        print(f"POUR_CHECK_OK: start state {state_id}, {len(demos)} scripted demos", flush=True)
        rc = 0
    env.close()
    return rc


def _tracking(stats: dict) -> dict:
    """Flat tags / params / metrics for one MLflow run (scripts/pour_track.py)."""
    start, restore = stats["start_state"], stats["restore"]
    params = {
        "seed": stats["seed"],
        "variant": stats["variant"],
        "start_state_id": start["id"],
        "num_beads": start["num_beads"],
        "num_envs": stats["num_envs"],
        "physics_dt": stats["physics_dt"],
        "env_dt": stats["env_dt"],
        "action_dim": stats["action_dim"],
        "fixture_bead_fraction": stats["fixture_bead_fraction"],
        "restore_tol": stats["restore_tol"],
        "schedule_steps": stats["schedule"]["total"],
    }
    metrics = {"check_s": stats["check_s"]}
    for key in ("saved_vs_readback", "between_restores", "after_episode", "after_one_step"):
        metrics[f"restore_{key}_max"] = max(restore[key].values())
        metrics[f"restore_{key}_bead_pos"] = restore[key]["bead_pos"]
    metrics["restore_remade_from_seed_same_id"] = int(restore["remade_from_seed_same_id"])
    metrics["hold_bead_drift_m_max"] = stats["hold"]["bead_drift_m_max"]
    c = stats["containment"]
    params["contain_hold_steps"] = c["steps"]
    params["contain_wall_tol_m"] = c["wall_tol_m"]
    for key in (
        "beads_left", "held_steps", "wall_depth_m_max", "wall_depth_m_max_after_0p5s",
        "beads_at_rest", "bead_span_m_max", "moved_bead_speed_mean", "moved_cup_speed_mean",
        "reported_bead_speed_mean", "reported_cup_speed_mean",
    ):  # fmt: skip
        metrics[f"contain_{key}"] = c[key]
    for name, d in stats["demos"].items():
        metrics[f"fixture_{name}_success"] = int(d["success"])
        metrics[f"fixture_{name}_beads_in_bowl"] = d["beads_in_bowl"]
        metrics[f"{name}_postcond_transport_while_tilted"] = d["postcond_while_tilted"]["transport"]
        metrics[f"{name}_postcond_tilt_while_tilted"] = d["postcond_while_tilted"]["tilt"]
        metrics[f"{name}_held_last"] = int(d["held_last"])
        metrics[f"{name}_columns_ok"] = int(d["columns_ok"])
    return {
        "status": "failed" if pour_lab.evaluate_check(stats) else "passed",
        "params": params,
        "metrics": metrics,
    }


if __name__ == "__main__":
    try:
        rc = main()
    except Exception as exc:
        import traceback

        traceback.print_exc()
        print(f"POUR_CHECK_FAIL: {type(exc).__name__}: {exc}", flush=True)
        rc = 1
    sys.stdout.flush()
    os._exit(rc)
