"""T7 stamp scene check, headless, on the GPU (make isaaclab.check TASK=stamp).

    isaaclab.sh -p stamp_check.py --headless --variant flat --seed 0 [--num_envs 1024]
                [--phase all|demos] [--out /checkpoints/....json]

`--phase all` (the feasibility run), in this order:

  1. known loads  the force through the stamp against a load known without any contact sensor
                  (weight + a force applied to the stamp), tolerances in `stamp_lab`:
                  `free` the stamp alone on the surface, `gripped` the closed gripper around it
                  with the arm's position gains at 0, so that the arm carries nothing, and
                  grip-only: the stamp held in the air must read 0. The reading after a reset
                  out of a press must be 0. What `force.normal_force` reads from its DEFAULT
                  finger sensors in the same steps is reported next to it.
                  A miss ENDS the check here: force-based success is never turned on
  2. sweep        `stamp_mdp.enable_success` with that record, then one scripted press + tilt
                  per env, tilt angles over `SWEEP_RANGE`, any axis. The range rule is
                  `stamp_lab.select_range`
  3. demos        fresh seeds, the selected range: `rock` must succeed; `force_only`, `tilt_only`,
                  `dropped` and `interrupted` must not

`--phase demos` is part 3 alone on the env as configured: the COMMITTED known-load record and
the variant's own tilt range.

Seeds: train or val block only. The scripted controller is not a policy and not a fusion
operator; nothing here compares operators. Prints ``STAMP_CHECK_SUMMARY: {json}`` and
``STAMP_CHECK_OK``, ``STAMP_CHECK_INFEASIBLE: <why>`` (the force check passed, the stamp does not
support a usable range) or ``STAMP_CHECK_FAIL: <why>``, INSIDE the launch block.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import stamp_lab  # noqa: E402  (Kit-free)

SETTLE, WINDOW = 75, 25  # control steps before a reading, and averaged in it (0.5 s)
PROBE_FORCE = 10.0  # N, the press before the gripped loads and before the reset probe
SEED_STRIDE = 10_000  # each demo mode runs on its own block of fresh seeds


def _parse():
    from isaaclab_tasks.utils import add_launcher_args, setup_preset_cli

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--num_envs", type=int, default=1024)
    p.add_argument("--seed", type=int, required=True, help="seed of env 0's episode")
    p.add_argument("--variant", default=stamp_lab.DEFAULT_VARIANT)
    p.add_argument("--phase", choices=("all", "demos"), default="all")
    p.add_argument("--commit", default="unknown")
    p.add_argument("--out", default=None, help="write the summary JSON here (container path)")
    add_launcher_args(p)
    args, hydra_args = setup_preset_cli(p)
    sys.argv = [sys.argv[0]] + hydra_args
    return args


def main() -> int:
    t0 = time.time()
    args = _parse()
    import stamp_env

    stamp_lab.check_seed(args.seed + SEED_STRIDE * len(stamp_lab.MODES) + args.num_envs)
    cfg = stamp_env.make_env_cfg(
        first_seed=args.seed,
        num_envs=args.num_envs,
        variant=args.variant,
        use_committed_record=args.phase == "demos",
    )
    from isaaclab_tasks.utils import launch_simulation

    rc = 1
    with launch_simulation(cfg, args):
        try:
            rc = _run(cfg, args, t0)
        except Exception as exc:
            import traceback

            traceback.print_exc()
            print(f"STAMP_CHECK_FAIL: {type(exc).__name__}: {exc}", flush=True)
            rc = 1
        sys.stdout.flush()
    return rc


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def _pct(v, digits=4) -> dict:
    import numpy as np

    v = np.asarray(v, float)
    if not len(v):
        return {}
    return {
        "median": round(float(np.median(v)), digits),
        "p95": round(float(np.percentile(v, 95)), digits),
        "max": round(float(v.max()), digits),
    }


def _run(env_cfg, args, t0: float) -> int:
    import numpy as np
    import torch
    from isaaclab.envs import ManagerBasedRLEnv

    import force
    import primitive_eval
    import primitive_lab as lab
    import stamp_mdp

    if args.device is not None:
        env_cfg.sim.device = args.device
    env = ManagerBasedRLEnv(cfg=env_cfg)
    n, dev, dt = env.num_envs, env.device, float(env.step_dt)
    robot, obj = env.scene["robot"], env.scene["object"]
    origins = _t(env.scene.env_origins)
    p = stamp_mdp.params_of(env)
    if args.phase == "all":  # the sweep draws from the whole range, not from the selected one
        p = env._stamp_params = replace(p, tilt_range=stamp_lab.SWEEP_RANGE)
    gravity = abs(float(env_cfg.sim.gravity[2]))
    arm_ids, _ = stamp_mdp._joint_ids(env, robot)
    gains = _t(robot.data.joint_stiffness)[:, arm_ids].clone()
    base = torch.tensor([*p.press_xy, p.surface_top], device=dev)

    def f32(x):
        return torch.as_tensor(np.asarray(x), device=dev, dtype=torch.float32)

    def step(action):
        """One control step. An env that resets itself inside a measurement or a scored episode
        would be read in its next episode: that is an error of this check, never a reading."""
        _, _, terminated, truncated, _ = env.step(action)
        if bool((terminated | truncated).any()):
            raise RuntimeError("an env timed out or terminated in the middle of a measurement")

    def push(newtons: float):
        """A constant force on the stamp's centre of mass, straight down."""
        f = torch.zeros(n, 1, 3, device=dev)
        f[..., 2] = -newtons
        obj.permanent_wrench_composer.set_forces_and_torques_index(forces=f, is_global=True)

    def move(height, axis, angle, gripper=None):
        """One control step towards the stamp tilted by `angle` with its foot `height` (N,)
        above the surface. `gripper` (N,): the command per env, default closed."""
        pos, quat = stamp_lab.reference(p, axis, angle)
        pos = base + f32(pos)
        pos[:, 2] += height
        action = stamp_mdp.tcp_action(env, pos, f32(quat), lab.SCRIPT_MAX_DPOS, lab.SCRIPT_MAX_DROT)
        if gripper is not None:
            action[:, 6] = gripper
        step(action)

    def lower(height, goal):
        """Integral force loop on the height of the foot."""
        v = stamp_lab.FORCE_GAIN * (goal - stamp_mdp.press_force(env))
        v = torch.clamp(v, -stamp_lab.PRESS_SPEED, stamp_lab.PRESS_SPEED)
        return torch.clamp(height - v * dt, min=-0.03)

    def approach(gap: float, axis, steps: int):
        """From the reset pose to the stamp upright, `gap` above the press point."""
        pos, _ = stamp_lab.reference(p, axis, np.zeros(n))
        z0 = _t(env.scene["ee_frame"].data.target_pos_w)[:, 0, 2] - origins[:, 2]
        z0 = z0 - p.surface_top - f32(pos)[:, 2]
        for t in range(steps):
            s = min(1.0, (t + 1) / (0.7 * steps))
            move(z0 + (gap - z0) * s, axis, np.zeros(n))
        return torch.full((n,), float(gap), device=dev)

    def window(action, steps=WINDOW):
        """`steps` control steps: the stamp force at every physics step, the grip and what the
        helper's default finger sensors read."""
        rows = {"f": [], "grip": [], "default": []}
        for _ in range(steps):
            step(action)
            src = stamp_lab.FORCE_SOURCE
            rows["f"].append(
                force.normal_force_history(env, src.surface_normal, src.sensor_names, True)
            )
            rows["grip"].append(stamp_mdp.grip_per_finger(env))
            rows["default"].append(force.normal_force(env, require_filtered=True))
        return (
            torch.cat(rows["f"], -1).cpu().numpy(),
            torch.stack(rows["grip"]).cpu().numpy(),
            torch.stack(rows["default"]).cpu().numpy(),
        )

    def known_loads() -> dict:
        rec = {
            "device": str(dev),
            "force_source": stamp_lab.FORCE_SOURCE.name,
            "fingerprint": p.fingerprint(),
            "variant": p.name,
            "envs": n,
            "seed": args.seed,
            "git_commit": args.commit,
            "tolerance": {
                "load_rel": stamp_lab.LOAD_TOL_REL,
                "load_abs_n": stamp_lab.LOAD_TOL_ABS,
                "grip_only_max_n": stamp_lab.GRIP_ONLY_MAX,
                "min_grip_n": stamp_lab.MIN_GRIP,
            },
            "loads": [],
            "grip_only": [],
        }
        upright = np.tile([1.0, 0.0], (n, 1))
        hold, let_go = stamp_mdp.hold_action(env), stamp_mdp.hold_action(env, 0.0)

        def settle(action, steps=SETTLE):
            for _ in range(steps):
                step(action)

        # free: the stamp alone on the surface, the open hand far above
        env.reset()
        weight = (stamp_mdp.stamp_mass(env) * gravity).cpu().numpy()
        spot = origins + torch.tensor([0.45, 0.20, p.surface_top + p.length + 0.001], device=dev)
        down = torch.tensor(stamp_lab.TOOL_DOWN, device=dev).expand(n, 4)
        step(let_go)
        stamp_mdp.write_stamp(env, spot, down)
        settle(let_go, 2 * SETTLE)  # the round stamp falls over: let it come to rest
        for ext in stamp_lab.EXTERNAL_LOADS:
            env.episode_length_buf[:] = 0
            push(ext)
            settle(let_go)
            f, _, _ = window(let_go)
            rec["loads"].append(stamp_lab.load_case("free", ext, f.mean(-1), weight + ext))
        push(0.0)

        # grip-only: the stamp in the closed gripper, in the air
        env.reset()
        for ext in stamp_lab.GRIP_ONLY_LOADS:
            push(ext)
            settle(hold)
            f, grip, default = window(hold)
            rec["grip_only"].append(
                {
                    "external_n": ext,
                    "envs": n,
                    "force_abs_max_n": round(float(np.abs(f).max()), 6),
                    "grip_per_finger_min_n": round(float(grip.min()), 4),
                    "grip_per_finger_mean_n": round(float(grip.mean()), 4),
                    "default_helper_abs_max_n": round(float(np.abs(default).max()), 6),
                    "gap_min_m": round(
                        float((_t(obj.data.root_pos_w)[:, 2] - origins[:, 2]).min())
                        - p.surface_top - p.length, 4,
                    ),
                }
            )  # fmt: skip
        push(0.0)

        def press_down():
            env.reset()
            h = approach(stamp_lab.HOVER, upright, 100)
            for _ in range(150):
                h = lower(h, PROBE_FORCE)
                move(h, upright, np.zeros(n))

        # a reset out of a press
        press_down()
        before = stamp_mdp.press_force(env)
        env.reset()
        src = stamp_lab.FORCE_SOURCE
        after = force.normal_force_history(env, src.surface_normal, src.sensor_names, True)
        rec["after_reset"] = {
            "before_n_min": round(float(before.min()), 4),
            "after_abs_max_n": round(float(after.abs().max()), 6),
        }

        # gripped: pressed onto the surface, then the arm's position gains go to 0
        press_down()
        robot.write_joint_stiffness_to_sim_index(
            stiffness=torch.zeros_like(gains), joint_ids=arm_ids
        )
        for ext in stamp_lab.EXTERNAL_LOADS:
            env.episode_length_buf[:] = 0  # longer than an episode: no time-out here
            push(ext)
            settle(hold)
            f, grip, default = window(hold)
            case = stamp_lab.load_case("gripped", ext, f.mean(-1), weight + ext, grip)
            case["default_helper_abs_max_n"] = round(float(np.abs(default).max()), 6)
            rec["loads"].append(case)
        push(0.0)
        robot.write_joint_stiffness_to_sim_index(stiffness=gains, joint_ids=arm_ids)
        return rec

    def rollout(mode: str, first_seed: int) -> dict:
        """One scripted episode per env -> per-env numpy columns."""
        stamp_mdp.set_episodes(env, first_seed)
        env.reset()
        q = stamp_mdp.params_of(env)
        task = env.stamp_task
        axis, goal = task[:, :2].cpu().numpy().astype(float), task[:, 2].cpu().numpy().astype(float)
        force_goal = task[:, 3:].mean(-1)
        sched = stamp_lab.schedule(q, dt)
        ev = stamp_mdp.evaluator(env)
        gap = stamp_lab.AIR_GAP if mode == "tilt_only" else stamp_lab.HOVER
        height = approach(gap, axis, sched["press"])
        tail = {"f": [], "balance": []}
        margin = torch.full((n,), 9.0, device=dev)
        hand_hit = torch.zeros(n, device=dev)
        limits = _t(robot.data.soft_joint_pos_limits)[:, arm_ids]
        first = np.full(n, -1)
        for t in range(sched["press"], sched["total"]):
            if t == sched["compound"]:
                stamp_mdp.begin_compound(env)
            since = t - sched["compound"]
            angle = np.zeros(n)
            if since >= 0 and mode != "force_only":
                angle = np.minimum(goal, stamp_lab.TILT_RATE * dt * (since + 1))
            if mode != "tilt_only":
                height = lower(height, force_goal)
            target = height
            every = round(stamp_lab.INTERRUPT_S / dt)
            if mode == "interrupted" and since >= 0 and since % every < stamp_lab.INTERRUPT_STEPS:
                target = height + stamp_lab.INTERRUPT_LIFT
            gripper = None
            if mode == "dropped":  # the hand opens half way through each env's own tilt
                gripper = f32(since < 0.5 * goal / stamp_lab.TILT_RATE / dt)
            move(target, axis, angle, gripper)
            jp = _t(robot.data.joint_pos)[:, arm_ids]
            margin = torch.minimum(
                margin, torch.minimum(jp - limits[..., 0], limits[..., 1] - jp).min(-1).values
            )
            hand_hit = torch.maximum(
                hand_hit,
                force.normal_force(env, sensor_names=("contact_hand",)).abs()
                + force.normal_force(env, require_filtered=True).abs(),
            )
            if since >= 0:
                now = ev.both.cpu().numpy()
                first = np.where((first < 0) & now, since, first)
            if t >= sched["total"] - WINDOW:
                tail["f"].append(stamp_mdp.press_force(env))
                tail["balance"].append(stamp_mdp.balance_force(env))
        s = stamp_mdp.sim_state(env)
        slip = primitive_eval._norm(
            primitive_eval.rotvec_from_quat(
                primitive_eval._quat_mul(s["obj_quat"], primitive_eval._quat_conj(s["ee_quat"]))
            )
        )
        f, bal = torch.stack(tail["f"]), torch.stack(tail["balance"])
        cols = {
            "seed": torch.arange(first_seed, first_seed + n),
            "axis_x": task[:, 0],
            "axis_y": task[:, 1],
            "angle": task[:, 2],
            "force_min": task[:, 3],
            "force_max": task[:, 4],
            "success": ev.both,
            "ever": ev.ever,
            "press": ev.last["press"],
            "tilt": ev.last["tilt"],
            "held": primitive_eval.held(s),
            "tilt_error": primitive_eval.tilt_error(s, ev._ref, task[:, :2], task[:, 2]),
            "slip": slip,
            "force_mean": f.mean(0),
            "force_std": f.std(0),
            "balance_error": (f.mean(0) - bal.mean(0)).abs(),
            "joint_margin": margin,
            "hand_or_finger_on_surface": hand_hit,
        }
        out = {k: v.cpu().numpy() for k, v in cols.items()}
        out["first_success_step"] = first
        return out

    def summary(c: dict) -> dict:
        ok = c["success"]
        about_x = np.abs(c["axis_x"]) >= math.sqrt(0.5)
        bal_ok = c["balance_error"] <= np.maximum(0.05 * c["force_mean"], 0.3)
        return {
            "first_seed": int(c["seed"][0]),
            "episodes": int(n),
            "successes": int(ok.sum()),
            "ever": int(c["ever"].sum()),
            "press_at_end": int(c["press"].sum()),
            "tilt_at_end": int(c["tilt"].sum()),
            "held_at_end": int(c["held"].sum()),
            "successes_axis_near_hand_x": [int(ok[about_x].sum()), int(about_x.sum())],
            "successes_axis_near_hand_y": [int(ok[~about_x].sum()), int((~about_x).sum())],
            "tilt_error_deg": _pct(np.degrees(c["tilt_error"]), 2),
            "slip_in_hand_deg": _pct(np.degrees(c["slip"]), 2),
            "force_std_n": _pct(c["force_std"], 3),
            "balance_error_n": _pct(c["balance_error"], 3),
            "balance_within_5pct_or_0p3n": int(bal_ok.sum()),
            "joint_margin_min_rad": round(float(c["joint_margin"].min()), 4),
            "envs_hand_or_finger_touched": int((c["hand_or_finger_on_surface"] > 0.2).sum()),
        }

    stats = {
        "git_commit": args.commit,
        "phase": args.phase,
        "task": stamp_lab.TASK,
        "variant": p.name,
        "seed": args.seed,
        "split": stamp_lab.check_seed(args.seed),
        "num_envs": n,
        "device": str(dev),
        "env_dt": dt,
        "co_active_pair": list(stamp_lab.COMPOUND),
        "policy": "scripted (no policy, no fusion operator)",
    }
    traces, problems, infeasible = {}, [], ""
    with torch.no_grad():
        if args.phase == "all":
            record = stats["force_check"] = known_loads()
            problems = stamp_lab.evaluate_force_check(record)
            print(f"STAMP_CHECK_FORCE: {json.dumps(record)}", flush=True)
            if not problems:
                stamp_mdp.enable_success(env, record)
                sweep = rollout("rock", args.seed)
                traces.update({f"sweep_{k}": v for k, v in sweep.items()})
                table = stamp_lab.bin_table(sweep["angle"], sweep["success"])
                chosen = stamp_lab.select_range(table)
                stats["sweep"] = {**summary(sweep), "bins": table, "selected_deg": chosen}
                print(f"STAMP_CHECK_SWEEP: {json.dumps(stats['sweep'])}", flush=True)
                problems += stamp_lab.thin_bins(table)
                if problems:
                    pass  # too small a run: no verdict on feasibility
                elif chosen is None:
                    infeasible = f"stamp {p.name!r}: no 10 deg wide range with 90 % per bin"
                else:
                    env._stamp_params = replace(
                        p, tilt_range=tuple(math.radians(v) for v in chosen)
                    )
        if not problems and not infeasible:
            demos = stats["demos"] = {}
            for k, mode in enumerate(stamp_lab.MODES):
                c = rollout(mode, args.seed + SEED_STRIDE * (k + 1))
                traces.update({f"{mode}_{key}": v for key, v in c.items()})
                demos[mode] = summary(c)
                print(f"STAMP_CHECK_DEMO: {mode} {json.dumps(demos[mode])}", flush=True)
            problems += stamp_lab.evaluate_demos(demos)
    stats["tilt_range_deg"] = [
        round(math.degrees(v), 2) for v in stamp_mdp.params_of(env).tilt_range
    ]
    stats["problems"], stats["infeasible"] = problems, infeasible
    stats["wall_s"] = round(time.time() - t0, 1)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(stats, indent=1) + "\n")
        np.savez_compressed(out.with_name(out.stem + "_episodes.npz"), **traces)
    print(f"STAMP_CHECK_SUMMARY: {json.dumps(stats)}", flush=True)
    if problems:
        print(f"STAMP_CHECK_FAIL: {'; '.join(problems)}", flush=True)
    elif infeasible:
        print(f"STAMP_CHECK_INFEASIBLE: {infeasible}", flush=True)
    else:
        print("STAMP_CHECK_OK", flush=True)
    return 1 if problems or infeasible else 0


if __name__ == "__main__":
    sys.exit(main())
