"""Contact-force check, headless, on the GPU (make isaaclab.force.check).

    isaaclab.sh -p force_check.py --headless [--num_envs 16] [--seed 0]
                [--depths 0.0005,0.001,0.002,0.005,0.01] [--out /checkpoints/....json]

One Kit boot, one env build (`force_env.ForceCheckEnvCfg`), then:

  1. static   three blocks of known mass rest on the sensored plate, the arm away. The normal
              force of each block's filtered sensor must equal m*g within 5 % (acceptance);
              its std over 0.5 s is reported at the physics rate and at the env rate. The
              plate's own sensor must report the same forces per block (action = reaction)
  2. touch    the closed fingertips come down slowly under differential-IK task-space
              control until the filtered finger force passes the contact threshold, then
              rest: the TCP height of contact, per env
  3. press    for each commanded depth d: reset, approach, then command the TCP to
              (touch height - d) with a proportional task-space controller and hold. Logs
              the normal force at every physics step and every env step: first contact, peak
              (the spike at first contact), settled mean, noise (std over the last 0.5 s),
              and the step at which it settles
  4. impact   one press that arrives at a constant 10 cm/s instead of slowing down: the
              first-contact spike a careless approach produces
  5. reset    while every env presses: `env.reset()`, and a time-out of half the envs inside
              `env.step()` (the training auto-reset). Right after either, `normal_force`, its
              history and the policy observation must read 0 for the reset envs (not the last
              episode's force, which the raw sensor still holds), and the envs that were not
              reset must read what their sensors say

Edge cases measured on the way: the two-finger sensor has no force matrix (unfiltered), the
net force of one finger holds the other finger's push (contact with the robot's own links),
the sensor on the hand reads zero (wrong link), the history holds physics steps.

Nothing here sets a force band: the numbers are reported so that one can be proposed.
Prints ``FORCE_CHECK_SUMMARY: {json}``, ``FORCE_CHECK_TRACKING: {json}``, then
``FORCE_CHECK_OK`` or ``FORCE_CHECK_FAIL: <reasons>`` (exit 1), INSIDE the launch block
(Kit's app.close() ends the process). The verdict logic is force.evaluate_check.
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

import force  # noqa: E402  (Kit-free)

PRE_HEIGHT = 0.04  # m above the plate: where every approach starts
PRE_STEPS = 80
STATIC_SETTLE_STEPS = 50
TOUCH_DELTA = 0.002  # m commanded offset per step while feeling for the plate (~1 cm/s)
TOUCH_MAX_STEPS = 600
TOUCH_REST_STEPS = 50
PRESS_STEPS = 200  # 4 s at 50 Hz
APPROACH_CAP = 0.02  # m: cap on the commanded offset per step (~10 cm/s)
MAX_DROT = 0.3  # rad
TOOL_DOWN_XYZW = (1.0, 0.0, 0.0, 0.0)  # hand z = world -z, hand x = world x
RESET_DEPTH = 0.003  # m: the press held while the reset paths are probed (11 N, settles)
RESET_PRESS_STEPS = 100


def _parse():
    from isaaclab_tasks.utils import add_launcher_args, setup_preset_cli

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--num_envs", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--depths", default=",".join(str(d) for d in force.DEPTHS))
    p.add_argument("--impact-depth", type=float, default=0.005)
    p.add_argument("--commit", default="unknown")
    p.add_argument("--out", default=None, help="write the summary JSON here (container path)")
    add_launcher_args(p)
    args, hydra_args = setup_preset_cli(p)
    sys.argv = [sys.argv[0]] + hydra_args
    args.depths = [float(d) for d in args.depths.split(",") if d]
    return args


def main() -> int:
    t0 = time.time()
    args = _parse()
    import force_env

    env_cfg = force_env.ForceCheckEnvCfg()
    from isaaclab_tasks.utils import launch_simulation

    rc = 1
    with launch_simulation(env_cfg, args):
        try:
            rc = _run(env_cfg, args, t0)
        except Exception as exc:
            import traceback

            traceback.print_exc()
            print(f"FORCE_CHECK_FAIL: {type(exc).__name__}: {exc}", flush=True)
            rc = 1
        sys.stdout.flush()
    return rc


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def press_action(env, goal_pos, goal_quat, cap: float, dz=None):
    """Raw (N, 7) action of a proportional task-space controller towards the env-local TCP pose
    (`goal_pos` (N, 3), `goal_quat` (N, 4)), gripper closed; `dz` (N,) overrides the z offset.
    The step is taken from the MEASURED pose (`lead_compensated_delta`, as `pour_mdp.tcp_action`
    since D44): added to the held target of D34 as it is, the error would integrate and the arm
    would press ever deeper."""
    import torch
    from isaaclab.utils.math import compute_pose_error

    import primitive_lab as lab
    from primitive_mdp import lead_compensated_delta

    ee = env.scene["ee_frame"]
    pos = _t(ee.data.target_pos_w)[:, 0, :] - _t(env.scene.env_origins)
    quat = _t(ee.data.target_quat_w)[:, 0, :]
    dpos, drot = compute_pose_error(pos, quat, goal_pos, goal_quat)
    dpos = dpos * torch.clamp(
        cap / torch.clamp(torch.linalg.norm(dpos, dim=-1, keepdim=True), min=1e-9), max=1.0
    )
    drot = torch.clamp(drot, -MAX_DROT, MAX_DROT)
    if dz is not None:
        dpos[:, 2] = dz
    held = env.action_manager.get_term("arm_action").hold_state()
    delta = lead_compensated_delta(
        torch.cat([dpos, drot], dim=-1), held["pos"], held["quat"], pos, quat, held["anchor"]
    )
    scale = torch.tensor(lab.ARM_ACTION_SCALE, device=env.device, dtype=torch.float32)
    grip = torch.ones(env.num_envs, 1, device=env.device)
    return torch.cat([delta / scale, grip], dim=-1)


def _agg(values, digits: int = 4) -> dict:
    import numpy as np

    v = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(v.mean()), digits),
        "min": round(float(v.min()), digits),
        "max": round(float(v.max()), digits),
    }


def _run(env_cfg, args, t0: float) -> int:
    import numpy as np
    import torch
    from isaaclab.envs import ManagerBasedRLEnv

    import primitive_lab as lab

    n = args.num_envs
    env_cfg.scene.num_envs = n
    env_cfg.seed = args.seed
    if args.device is not None:
        env_cfg.sim.device = args.device
    env = ManagerBasedRLEnv(cfg=env_cfg)
    dev = env.device
    sensors = env.scene.sensors
    ee = env.scene["ee_frame"]
    origins = _t(env.scene.env_origins)
    decim = int(env_cfg.decimation)
    physics_dt = float(env_cfg.sim.dt)
    env_dt = float(env.step_dt)
    gravity = abs(float(env_cfg.sim.gravity[2]))
    w_env = round(force.WINDOW_S / env_dt)
    w_phys = w_env * decim
    down = torch.tensor(TOOL_DOWN_XYZW, device=dev, dtype=torch.float32).expand(n, 4)
    press_xy = torch.tensor(force.PRESS_XY, device=dev, dtype=torch.float32)
    finger_names = list(sensors["contact_fingers_net"].body_names)
    order = [finger_names.index(force.LEFT_FINGER), finger_names.index(force.RIGHT_FINGER)]

    def tcp():
        return _t(ee.data.target_pos_w)[:, 0, :] - origins, _t(ee.data.target_quat_w)[:, 0, :]

    def action(target_z, cap: float, dz=None):
        """`press_action` with the TCP over the press point at `target_z`, tool down."""
        target = torch.cat([press_xy.expand(n, 2), target_z[:, None]], dim=-1)
        return press_action(env, target, down, cap, dz)

    def hist(name: str):
        """(N, T, 3) force on the sensor's bodies, OLDEST physics step first."""
        return force.contact_force_w(sensors[name].data, history=True).flip(1)

    class Recorder:
        """Every physics step of every env step: chronological (steps * T, N, ...) arrays."""

        def __init__(self):
            self.phys = {}
            self.env = {}

        def _add(self, store, key, value):
            store.setdefault(key, []).append(value.detach().clone())

        def sample(self):
            left, right = hist("contact_left"), hist("contact_right")
            self._add(self.phys, "fingers", left + right)
            self._add(self.phys, "per_finger", torch.stack([left, right], dim=2))
            net = _t(sensors["contact_fingers_net"].data.net_forces_w_history).flip(1)
            self._add(self.phys, "per_finger_net", net[:, :, order])
            self._add(self.phys, "hand", hist("contact_hand"))
            for name in force.BLOCKS:
                self._add(self.phys, name, hist(f"contact_{name}"))
                self._add(
                    self.phys,
                    f"{name}_net",
                    _t(sensors[f"contact_{name}"].data.net_forces_w_history).sum(-2).flip(1),
                )
            plate = _t(sensors["contact_plate"].data.force_matrix_w_history).flip(1)
            self._add(self.phys, "plate_matrix", plate.sum(2))  # (N, T, M, 3)
            self._add(self.env, "fn_last", force.normal_force(env, require_filtered=True))
            self._add(
                self.env, "fn_mean", force.normal_force(env, reduce="mean", require_filtered=True)
            )
            self._add(self.env, "tcp_z", tcp()[0][:, 2])

        def arrays(self) -> dict:
            out = {}
            for key, rows in self.phys.items():
                a = torch.stack(rows)  # (S, N, T, ...)
                a = a.transpose(1, 2).reshape(a.shape[0] * a.shape[2], n, *a.shape[3:])
                out[key] = a.cpu().numpy().astype(np.float64)
            for key, rows in self.env.items():
                out[key] = torch.stack(rows).cpu().numpy().astype(np.float64)
            return out

    traces = {}
    finite = True

    def step(act):
        nonlocal finite
        obs, _, _, _, _ = env.step(act)
        finite = finite and bool(torch.isfinite(obs["policy"]).all())

    def approach(seed: int):
        """Reset, then bring the TCP over the press point, PRE_HEIGHT above the plate."""
        env.reset(seed=seed)
        z = torch.full((n,), force.PLATE_TOP + PRE_HEIGHT, device=dev)
        for _ in range(PRE_STEPS):
            step(action(z, 0.05))
        return z

    stats = {
        "git_commit": args.commit,
        "seed": args.seed,
        "num_envs": n,
        "device": str(dev),
        "physics_dt": physics_dt,
        "env_dt": env_dt,
        "decimation": decim,
        "gravity": gravity,
        "window_s": force.WINDOW_S,
        "window_env_steps": w_env,
        "window_physics_steps": w_phys,
        "contact_threshold_n": force.CONTACT_THRESHOLD,
        "settle_band": f"max({force.SETTLE_REL:.0%} of the final mean, {force.SETTLE_ABS} N)",
        "lazy_sensor_update": bool(env_cfg.scene.lazy_sensor_update),
        "surface_normal": list(force.SURFACE_NORMAL),
        "press_sensors": list(force.PRESS_SENSORS),
        "sensors": {
            name: {
                "prim": force.SENSOR_LAYOUT[name][0],
                "filters": list(force.SENSOR_LAYOUT[name][1]),
                "bodies": list(sensors[name].body_names),
                "history_length": int(sensors[name].cfg.history_length),
                "update_period": float(sensors[name].cfg.update_period),
                "force_matrix": force.is_filtered(sensors[name].data),
            }
            for name in force.SENSOR_LAYOUT
        },
    }
    stats["multi_body_filtered"] = stats["sensors"]["contact_fingers_net"]["force_matrix"]

    with torch.no_grad():
        # ---- 1. static: blocks of known mass on the plate, the arm away
        env.reset(seed=args.seed)
        rec = Recorder()
        idle = torch.zeros(n, lab.ACTION_DIM, device=dev)
        idle[:, 6] = 1.0
        for _ in range(STATIC_SETTLE_STEPS + w_env):
            step(idle)
            rec.sample()
        a = traces["static"] = rec.arrays()
        static = {}
        for j, name in enumerate(force.BLOCKS):
            obj = env.scene[name]
            mass = float(_t(obj.data.body_mass).reshape(n, -1)[:, 0].mean())
            fz = a[name][..., 2]  # (Tp, N)
            win = force.window_stats(fz, w_phys)
            res = force.static_result(win["mean"], win["std"], mass, gravity)
            res["mass_cfg_kg"] = force.BLOCKS[name][0]
            # env rate: the newest physics step of each env step (normal_force "last")
            res["std_n_max_env_rate"] = round(
                float(force.window_stats(fz[decim - 1 :: decim], w_env)["std"].max()), 6
            )
            helper = force.normal_force(env, sensor_names=(f"contact_{name}",))
            res["helper_minus_trace_max_abs"] = float(np.abs(helper.cpu().numpy() - fz[-1]).max())
            # the plate's own sensor, filter column j: the force the block puts ON the plate
            plate_fz = -a["plate_matrix"][..., j, 2]
            res["plate_side_force_mean_n"] = round(
                float(force.window_stats(plate_fz, w_phys)["mean"].mean()), 6
            )
            res["unfiltered_minus_filtered_max_abs_n"] = round(
                float(np.abs(a[f"{name}_net"][-w_phys:, :, 2] - fz[-w_phys:]).max()), 6
            )
            res["tangential_n_max"] = round(
                float(np.linalg.norm(a[name][-w_phys:, :, :2], axis=-1).max()), 6
            )
            static[name] = res
        stats["static"] = static
        stats["static_fingers_force_max_n"] = round(float(np.abs(a["fingers"]).max()), 6)
        wrong_link = float(np.abs(a["hand"]).max())

        # ---- 2. touch: find the TCP height of contact, per env
        z_pre = approach(args.seed + 1)
        pre_err = torch.linalg.norm(
            tcp()[0] - torch.cat([press_xy.expand(n, 2), z_pre[:, None]], dim=-1), dim=-1
        )
        touched = torch.zeros(n, dtype=torch.bool, device=dev)
        rest, touch_steps = 0, 0
        zero = torch.zeros(n, device=dev)
        while touch_steps < TOUCH_MAX_STEPS and rest < TOUCH_REST_STEPS:
            touched |= force.normal_force(env, reduce="max") > force.CONTACT_THRESHOLD
            dz = torch.where(touched, zero, zero - TOUCH_DELTA)
            step(action(z_pre, 0.05, dz=dz))
            touch_steps += 1
            rest = rest + 1 if bool(touched.all()) else 0
        z_touch = tcp()[0][:, 2].clone()
        quat = tcp()[1]  # (x, y, z, w); the hand's z axis in the world is the tool direction
        tool_z = 1.0 - 2.0 * (quat[:, 0] ** 2 + quat[:, 1] ** 2)
        tilt = torch.acos(torch.clamp(-tool_z, -1.0, 1.0))
        stats["touch"] = {
            "envs_touched": int(touched.sum()),
            "steps": touch_steps,
            "pre_pose_error_m_max": round(float(pre_err.max()), 5),
            "tcp_z_at_contact_m": _agg(z_touch.cpu().numpy(), 5),
            "tcp_above_plate_at_contact_m": round(float(z_touch.mean()) - force.PLATE_TOP, 5),
            "tool_tilt_rad": _agg(tilt.cpu().numpy(), 5),
            "force_at_rest_n": _agg(force.normal_force(env).cpu().numpy()),
        }
        if not bool(touched.all()):
            raise RuntimeError(
                f"touch: {int(touched.sum())}/{n} envs reached the plate in {touch_steps} steps"
            )

        # ---- 3. press at each depth, 4. one impact
        phases = [("press", d) for d in args.depths] + [("impact", args.impact_depth)]
        press = []
        for i, (mode, depth) in enumerate(phases):
            z_pre = approach(args.seed + 2 + i)
            rec = Recorder()
            target = z_touch - depth
            touched = torch.zeros(n, dtype=torch.bool, device=dev)
            for _ in range(PRESS_STEPS):
                if mode == "impact":
                    touched |= force.normal_force(env, reduce="max") > force.CONTACT_THRESHOLD
                    pos_z = tcp()[0][:, 2]
                    dz = torch.where(
                        touched,
                        torch.clamp(target - pos_z, -APPROACH_CAP, APPROACH_CAP),
                        zero - APPROACH_CAP,
                    )
                    step(action(target, APPROACH_CAP, dz=dz))
                else:
                    step(action(target, APPROACH_CAP))
                rec.sample()
            key = f"{mode}_{depth * 1000:g}mm"
            a = traces[key] = rec.arrays()
            press.append(
                _press_stats(a, mode, depth, n, decim, w_env, w_phys, z_touch.cpu().numpy())
            )
            wrong_link = max(wrong_link, float(np.abs(a["hand"]).max()))
        stats["press"] = press

        # ---- 5. both reset paths while every env presses
        normal = torch.tensor(force.SURFACE_NORMAL, device=dev)

        def press_down(seed: int):
            approach(seed)
            target = z_touch - RESET_DEPTH
            for _ in range(RESET_PRESS_STEPS):
                step(action(target, APPROACH_CAP))
            return target

        def reading(obs) -> dict:
            """Per env: the helper, its history, the policy observation, and the sensors' own
            history buffer, newest sample (NOT through the helper's just-reset mask: the
            buffer Isaac Lab's reset leaves untouched)."""
            raw = sum(
                force.contact_force_w(sensors[k].data, history=True)[:, 0]
                for k in force.PRESS_SENSORS
            )
            return {
                "helper": force.normal_force(env, require_filtered=True),
                "history": force.normal_force_history(env, require_filtered=True).abs().amax(-1),
                "obs": obs["policy"][:, -1],  # the group's last term (force_env.PolicyCfg)
                "raw": (raw * normal).sum(-1),
            }

        def top(x) -> float:
            return round(float(x.abs().max()), 6) if x.numel() else 0.0

        press_down(args.seed + 100)
        before = reading(env.observation_manager.compute())
        obs, _ = env.reset(seed=args.seed + 101)
        after = reading(obs)
        reset = {
            "depth_m": RESET_DEPTH,
            "explicit": {
                "force_before_n_min": round(float(before["helper"].min()), 4),
                "helper_abs_max_n": top(after["helper"]),
                "history_abs_max_n": top(after["history"]),
                "obs_abs_max_n": top(after["obs"]),
                "raw_history_abs_max_n": top(after["raw"]),
            },
        }

        target = press_down(args.seed + 102)
        before = reading(env.observation_manager.compute())
        hit = torch.arange(n, device=dev) % 2 == 0  # every other env times out
        env.episode_length_buf[hit] = env.max_episode_length
        obs, _, _, truncated, _ = env.step(action(target, APPROACH_CAP))
        after = reading(obs)
        reset["auto"] = {
            "reset_envs": int(hit.sum()),
            "truncated_matches": bool((truncated == hit).all()),
            "force_before_n_min": round(float(before["helper"].min()), 4),
            "helper_abs_max_n": top(after["helper"][hit]),
            "history_abs_max_n": top(after["history"][hit]),
            "obs_abs_max_n": top(after["obs"][hit]),
            "raw_history_abs_max_n": top(after["raw"][hit]),
            # the envs that were NOT reset: still pressing, and the helper is their sensor
            "others_force_n_min": round(float(after["helper"][~hit].min()), 4) if n > 1 else None,
            "others_helper_minus_raw_abs_max_n": top((after["helper"] - after["raw"])[~hit]),
            "others_obs_minus_helper_abs_max_n": top((after["obs"] - after["helper"])[~hit]),
            "others_change_abs_max_n": top((after["helper"] - before["helper"])[~hit]),
        }
        obs, _, _, _, _ = env.step(action(target, APPROACH_CAP))
        later = reading(obs)
        # one step later the mask is off again: the helper is the sensor in every env
        reset["auto"]["helper_minus_raw_one_step_later_abs_max_n"] = top(
            later["helper"] - later["raw"]
        )
        stats["reset"] = reset

    stats["wrong_link_max_n"] = round(wrong_link, 6)
    stats["finite"] = finite and all(
        bool(np.isfinite(v).all()) for tr in traces.values() for v in tr.values()
    )
    settled = [p for p in press if p["mode"] == "press" and p["settled_envs"] == n]
    if settled:
        stats["force_range_n"] = [
            round(min(p["force_n"]["min"] for p in settled), 4),
            round(max(p["force_n"]["max"] for p in settled), 4),
        ]
        stats["noise_std_n_max"] = {
            "physics_rate": max(p["std_physics_rate_n"]["max"] for p in settled),
            "env_rate_last": max(p["std_env_rate_last_n"]["max"] for p in settled),
            "env_rate_mean": max(p["std_env_rate_mean_n"]["max"] for p in settled),
        }
    stats["check_s"] = round(time.time() - t0, 1)
    problems = force.evaluate_check(stats)
    stats["problems"] = problems

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            f.write(json.dumps(stats, indent=2, sort_keys=True) + "\n")
        flat = {f"{phase}/{k}": v for phase, tr in traces.items() for k, v in tr.items()}
        np.savez_compressed(os.path.splitext(args.out)[0] + "_traces.npz", **flat)
    print("FORCE_CHECK_SUMMARY: " + json.dumps(stats, sort_keys=True), flush=True)
    print("FORCE_CHECK_TRACKING: " + json.dumps(_tracking(stats), sort_keys=True), flush=True)
    for name, res in stats["static"].items():
        print(
            f"FORCE_CHECK_STATIC: {name} m={res['mass_kg']} kg, m*g={res['weight_n']:.4f} N, "
            f"measured {res['force_mean_n']:.4f} N (max |rel err| {res['rel_error_max_abs']:.4%}), "
            f"std over {force.WINDOW_S} s {res['std_n_max']:.5f} N",
            flush=True,
        )
    for p in press:
        print(
            f"FORCE_CHECK_PRESS: {p['mode']} depth {p['depth_m'] * 1000:g} mm: "
            f"{p['force_n']['mean']:.3f} N (envs {p['force_n']['min']:.3f}..{p['force_n']['max']:.3f}), "
            f"std physics {p['std_physics_rate_n']['max']:.4f} / env {p['std_env_rate_last_n']['max']:.4f} N, "
            f"peak {p['peak_n']['max']:.3f} N, settles {p['settle_env_steps_after_contact']['max']} env steps "
            f"after contact, contact {p['envs_in_contact']}/{n}, settled {p['settled_envs']}/{n}",
            flush=True,
        )
    for path, r in stats["reset"].items():
        if path == "depth_m":
            continue
        print(
            f"FORCE_CHECK_RESET: {path}: pressing >= {r['force_before_n_min']:.3f} N before; right "
            f"after, in the reset envs: helper {r['helper_abs_max_n']} N, history "
            f"{r['history_abs_max_n']} N, observation {r['obs_abs_max_n']} N (the sensor's own "
            f"history buffer still holds up to {r['raw_history_abs_max_n']} N)"
            + (
                f"; the {n - r['reset_envs']} other envs read >= {r['others_force_n_min']} N"
                if path == "auto"
                else ""
            ),
            flush=True,
        )
    if problems:
        print("FORCE_CHECK_FAIL: " + "; ".join(problems), flush=True)
        rc = 1
    else:
        print(f"FORCE_CHECK_OK: {n} envs, {len(press)} press phases", flush=True)
        rc = 0
    env.close()
    return rc


def _press_stats(a, mode, depth, n, decim, w_env, w_phys, z_touch) -> dict:
    """One press phase from its traces (numpy; (T, N, ...) arrays, time first)."""
    import numpy as np

    fz = a["fingers"][..., 2]  # (Tp, N) physics rate
    fn_last, fn_mean = a["fn_last"], a["fn_mean"]  # (Te, N) env rate
    contact_p = force.first_contact(fz)
    contact_e = force.first_contact(fn_last)
    final = force.window_stats(fz, w_phys)
    settle_p = force.settle_index(fz, w_phys)
    settle_e = force.settle_index(fn_last, w_env)
    ok = (contact_p >= 0) & (settle_p >= 0) & (settle_e >= 0)
    peak = fz.max(0)
    per_finger = a["per_finger"][-w_phys:]  # (w, N, 2, 3) filtered: from the plate only
    per_finger_net = a["per_finger_net"][-w_phys:]  # (w, N, 2, 3) unfiltered
    # what one finger feels that is NOT the plate: the other finger (the robot's own link)
    self_contact = np.linalg.norm(per_finger_net - per_finger, axis=-1).mean(0)  # (N, 2)
    net_sum_z = per_finger_net.sum(2)[..., 2]
    plate_side = -a["plate_matrix"][-w_phys:, :, 3:5, 2].sum(-1)  # the plate's view of the fingers
    # does the history hold physics steps? If the buffers only refreshed once per env step,
    # the older sample of step k would repeat the newest sample of step k - 1.
    chron = fz.reshape(-1, decim, n)
    moving = (np.abs(chron[1:, -1] - chron[:-1, -1]) > 1e-3) & (chron[1:, -1] > 0)
    fresh = np.abs(chron[1:, 0] - chron[:-1, -1]) > 1e-6
    out = {
        "mode": mode,
        "depth_m": depth,
        "num_envs": n,
        "steps_env": int(fn_last.shape[0]),
        "envs_in_contact": int((contact_p >= 0).sum()),
        "settled_envs": int(ok.sum()),
        "contact_env_step": _agg(contact_e, 1),
        "force_n": _agg(final["mean"]),
        "std_physics_rate_n": _agg(final["std"], 5),
        "std_env_rate_last_n": _agg(force.window_stats(fn_last, w_env)["std"], 5),
        "std_env_rate_mean_n": _agg(force.window_stats(fn_mean, w_env)["std"], 5),
        "min_in_window_n": round(float(final["min"].min()), 4),
        "max_in_window_n": round(float(final["max"].max()), 4),
        "peak_n": _agg(peak),
        "peak_over_settled": _agg(peak / np.maximum(final["mean"], 1e-9), 3),
        "peak_physics_steps_after_contact": _agg(fz.argmax(0) - contact_p, 1),
        "settle_physics_steps_after_contact": {
            k: int(v) for k, v in _agg(np.where(ok, settle_p - contact_p, -1), 0).items()
        },
        "settle_env_steps_after_contact": {
            k: int(v) for k, v in _agg(np.where(ok, settle_e - contact_e, -1), 0).items()
        },
        "tangential_n": _agg(np.linalg.norm(a["fingers"][-w_phys:, :, :2], axis=-1).mean(0)),
        "left_right_split_n": [
            round(float(per_finger[..., 0, 2].mean()), 4),
            round(float(per_finger[..., 1, 2].mean()), 4),
        ],
        "self_contact_per_finger_n": _agg(self_contact),
        "unfiltered_per_finger_norm_n": _agg(np.linalg.norm(per_finger_net, axis=-1).mean(0)),
        "filtered_per_finger_norm_n": _agg(np.linalg.norm(per_finger, axis=-1).mean(0)),
        "unfiltered_sum_minus_filtered_normal_max_abs_n": round(
            float(np.abs(net_sum_z - fz[-w_phys:]).max()), 5
        ),
        "plate_side_minus_finger_side_max_abs_n": round(
            float(np.abs(plate_side - fz[-w_phys:]).max()), 5
        ),
        "tcp_z_minus_touch_m": _agg(a["tcp_z"][-w_env:].mean(0) - z_touch, 5),
        "history_fresh_fraction": round(float(fresh[moving].mean()), 4) if moving.any() else None,
        "trace_env0_env_rate_n": [round(float(v), 3) for v in fn_last[:, 0]],
    }
    return out


def _tracking(stats: dict) -> dict:
    """Flat tags / params / metrics for one MLflow run (scripts/force_track.py)."""
    left = stats["sensors"]["contact_left"]
    params = {
        "num_envs": stats["num_envs"],
        "seed": stats["seed"],
        "physics_dt": stats["physics_dt"],
        "env_dt": stats["env_dt"],
        "decimation": stats["decimation"],
        "history_length": left["history_length"],
        "update_period": left["update_period"],
        "lazy_sensor_update": stats["lazy_sensor_update"],
        "press_sensors": ",".join(stats["press_sensors"]),
        "press_sensor_prims": "panda_leftfinger,panda_rightfinger",
        "filter": ",".join(left["filters"]),
        "window_s": stats["window_s"],
        "contact_threshold_n": stats["contact_threshold_n"],
        "static_tol": force.STATIC_TOL,
        "depths_m": ",".join(f"{p['depth_m']:g}" for p in stats["press"] if p["mode"] == "press"),
    }
    metrics = {"wrong_link_max_n": stats["wrong_link_max_n"], "check_s": stats["check_s"]}
    for name, res in stats["static"].items():
        metrics[f"static_{name}_force_n"] = res["force_mean_n"]
        metrics[f"static_{name}_weight_n"] = res["weight_n"]
        metrics[f"static_{name}_rel_error_max_abs"] = res["rel_error_max_abs"]
        metrics[f"static_{name}_std_n"] = res["std_n_max"]
    metrics["static_masses_within_tol"] = sum(v["within_tol"] for v in stats["static"].values())
    for p in stats["press"]:
        k = f"{p['mode']}_{p['depth_m'] * 1000:g}mm".replace(".", "p")
        metrics[f"{k}_force_n"] = p["force_n"]["mean"]
        metrics[f"{k}_force_min_n"] = p["force_n"]["min"]
        metrics[f"{k}_force_max_n"] = p["force_n"]["max"]
        metrics[f"{k}_std_physics_n"] = p["std_physics_rate_n"]["max"]
        metrics[f"{k}_std_env_n"] = p["std_env_rate_last_n"]["max"]
        metrics[f"{k}_std_env_mean_n"] = p["std_env_rate_mean_n"]["max"]
        metrics[f"{k}_peak_n"] = p["peak_n"]["max"]
        metrics[f"{k}_settle_env_steps"] = p["settle_env_steps_after_contact"]["max"]
        metrics[f"{k}_settle_physics_steps"] = p["settle_physics_steps_after_contact"]["max"]
        metrics[f"{k}_settled_envs"] = p["settled_envs"]
        metrics[f"{k}_self_contact_n"] = p["self_contact_per_finger_n"]["max"]
    for path in ("explicit", "auto"):
        for key, value in stats["reset"][path].items():
            if value is not None:
                metrics[f"reset_{path}_{key}"] = float(value)
    if "force_range_n" in stats:
        metrics["force_range_min_n"], metrics["force_range_max_n"] = stats["force_range_n"]
        metrics["noise_std_physics_n_max"] = stats["noise_std_n_max"]["physics_rate"]
        metrics["noise_std_env_n_max"] = stats["noise_std_n_max"]["env_rate_last"]
    return {
        "status": "failed" if force.evaluate_check(stats) else "passed",
        "params": params,
        "metrics": metrics,
    }


if __name__ == "__main__":
    try:
        rc = main()
    except Exception as exc:
        import traceback

        traceback.print_exc()
        print(f"FORCE_CHECK_FAIL: {type(exc).__name__}: {exc}", flush=True)
        rc = 1
    sys.stdout.flush()
    os._exit(rc)
