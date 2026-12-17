"""Offline (no GPU, no Kit) checks of the contact-force helper and check (press / wipe).

    python3 isaaclab/test_force_offline.py                               # host: numpy half
    isaaclab.sh -p /opt/brainstack-tree/isaaclab/test_force_offline.py --require-isaaclab
                                                    # in brainstack-isaaclab on the TREE

Host half (force.py, force_check.py's analysis, numpy; mocked sensor tensors):
  * `normal_force` on a filtered sensor pair reads `force_matrix_w` only: the other finger's
    push in `net_forces_w` (contact with the robot's own link) does not reach the result
  * the multi-body sensor (`force_matrix_w` is None) falls back to `net_forces_w`, and
    `require_filtered=True` refuses it
  * the surface normal: normalised, per env, tilted; zero or mis-shaped raises
  * the history: index 0 is the newest step; last / mean / min / max
  * after a reset (the sensor's clock at 0, or `episode_length_buf` at 0) the force, its
    history and the observation read 0 for THAT env only, until its first physics step
  * the friction force of sensors that track it; a sensor that does not raises
  * a sensor on the wrong link (all zeros) gives zero; an unknown sensor raises
  * trace analysis: window std, first contact, settle step (spike first, never settled)
  * the static verdict is pinned at 5 % (4.9 % passes, 5.1 % fails) and the check's verdict
    names each failure; the sensor layout keeps one body per filtered sensor
  * scripts/force_check.sh argv (dry run, seed and depth guards), scripts/force_track.py
In-image half (torch, Isaac Lab config classes, no Kit):
  * the same `normal_force` cases on torch tensors
  * `force_env.ForceCheckEnvCfg`: the sensors of `SENSOR_LAYOUT`, history = decimation, no
    lazy sensor update, contact reporting on the robot, a kinematic plate, the task-space action
  * the check's scripted controller through the real held-target action term: it reaches the
    goal without winding the target up, and `dz` is an offset from the measured height
"""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import force  # noqa: E402
import force_check  # noqa: E402

REQUIRE_ISAACLAB = "--require-isaaclab" in sys.argv
if REQUIRE_ISAACLAB:
    sys.argv.remove("--require-isaaclab")
try:
    # not a bare `import isaaclab`: the repo's own isaaclab/ dir is a namespace package
    import isaaclab.utils.configclass  # noqa: F401

    HAVE_ISAACLAB = True
except ImportError:
    HAVE_ISAACLAB = False
try:
    import torch

    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

WRAPPER = REPO / "scripts" / "force_check.sh"
HAVE_SCRIPTS = WRAPPER.is_file()


class Proxy:
    """Isaac Lab 3's ProxyArray: the tensor is behind `.torch`."""

    def __init__(self, array):
        self.torch = array


def sensor(net, matrix=None, wrap=True):
    """A mocked ContactSensor. `net`: (N, T, B, 3) history, index 0 newest; `matrix`:
    (N, T, B, M, 3) or None (an unfiltered sensor: `force_matrix_w` is None)."""
    w = Proxy if wrap else (lambda a: a)
    data = SimpleNamespace(
        net_forces_w=w(net[:, 0]),
        net_forces_w_history=w(net),
        force_matrix_w=None if matrix is None else w(matrix[:, 0]),
        force_matrix_w_history=None if matrix is None else w(matrix),
    )
    return SimpleNamespace(data=data)


def env_with(**sensors):
    return SimpleNamespace(scene=SimpleNamespace(sensors=sensors))


def good_reset() -> dict:
    after = {"helper_abs_max_n": 0.0, "history_abs_max_n": 0.0, "obs_abs_max_n": 0.0}
    return {
        "explicit": dict(after, force_before_n_min=11.2, raw_history_abs_max_n=11.3),
        "auto": dict(
            after,
            force_before_n_min=11.2,
            raw_history_abs_max_n=11.3,
            truncated_matches=True,
            others_force_n_min=11.1,
            others_helper_minus_raw_abs_max_n=0.0,
            others_obs_minus_helper_abs_max_n=0.0,
        ),
    }


class NormalForceNumpy(unittest.TestCase):
    """`normal_force` on mocked sensor tensors. Subclassed for torch."""

    def A(self, x):
        return np.asarray(x, dtype=np.float32)

    def L(self, x):
        return np.asarray(x, dtype=np.float64).tolist()

    def close(self, got, want, tol=1e-5):
        np.testing.assert_allclose(np.asarray(self.L(got)), np.asarray(want), atol=tol)

    def finger_env(self, n=3, t=2):
        """Two filtered finger sensors pressing with (2, 3) N on a z-up plate, squeezing
        each other with 40 N along y (the self-contact only the NET force holds)."""
        left_m = np.zeros((n, t, 1, 1, 3))
        right_m = np.zeros((n, t, 1, 1, 3))
        left_m[..., 2], right_m[..., 2] = 2.0, 3.0
        left_m[..., 0] = 0.3  # some friction along x
        left_net, right_net = left_m[:, :, :, 0].copy(), right_m[:, :, :, 0].copy()
        left_net[..., 1] += 40.0
        right_net[..., 1] -= 40.0
        return env_with(
            contact_left=sensor(self.A(left_net), self.A(left_m)),
            contact_right=sensor(self.A(right_net), self.A(right_m)),
            contact_fingers_net=sensor(self.A(np.concatenate([left_net, right_net], axis=2))),
            contact_hand=sensor(self.A(np.zeros((n, t, 1, 3))), self.A(np.zeros((n, t, 1, 1, 3)))),
        )

    def test_filtered_pair_reads_the_force_matrix_not_the_net_force(self):
        env = self.finger_env()
        got = force.normal_force(env, (0, 0, 1))
        self.assertEqual(tuple(got.shape), (3,))
        self.close(got, [5.0, 5.0, 5.0])
        # along y the filtered force is 0: the 40 N squeeze is not in the matrix
        self.close(force.normal_force(env, (0, 1, 0)), [0.0, 0.0, 0.0])
        self.close(force.normal_force(env, (0, 1, 0), sensor_names=("contact_left",)), [0.0] * 3)
        self.close(force.normal_force(env, require_filtered=True), [5.0, 5.0, 5.0])

    def test_multi_body_sensor_without_force_matrix_falls_back_to_net(self):
        env = self.finger_env()
        self.assertIsNone(env.scene.sensors["contact_fingers_net"].data.force_matrix_w)
        self.assertFalse(force.is_filtered(env.scene.sensors["contact_fingers_net"].data))
        got = force.normal_force(env, (0, 0, 1), sensor_names=("contact_fingers_net",))
        self.close(got, [5.0, 5.0, 5.0])  # summed over the two bodies
        # the squeeze cancels in the SUM over both fingers, not per finger
        self.close(
            force.normal_force(env, (0, 1, 0), sensor_names=("contact_fingers_net",)), [0.0] * 3
        )
        one = env_with(
            net=sensor(env.scene.sensors["contact_left"].data.net_forces_w_history.torch)
        )
        self.close(force.normal_force(one, (0, 1, 0), sensor_names=("net",)), [40.0] * 3)
        with self.assertRaisesRegex(ValueError, "not filtered"):
            force.normal_force(env, sensor_names=("contact_fingers_net",), require_filtered=True)

    def test_unwrapped_tensors_work_too(self):
        net = self.A(np.full((2, 1, 1, 3), 1.5))
        env = env_with(s=sensor(net, wrap=False))
        self.close(force.normal_force(env, (0, 0, 1), sensor_names=("s",)), [1.5, 1.5])

    def test_wrong_link_reads_zero_and_unknown_sensor_raises(self):
        env = self.finger_env()
        self.close(force.normal_force(env, sensor_names=("contact_hand",)), [0.0] * 3)
        with self.assertRaisesRegex(KeyError, "contact_tool"):
            force.normal_force(env, sensor_names=("contact_tool",))
        with self.assertRaises(ValueError):
            force.normal_force(env, sensor_names=())

    def test_surface_normal_is_normalised_per_env_and_validated(self):
        m = np.zeros((2, 1, 1, 1, 3))
        m[0, ..., :] = (0.0, 3.0, 4.0)
        m[1, ..., :] = (1.0, 0.0, 0.0)
        env = env_with(s=sensor(self.A(m[:, :, :, 0]), self.A(m)))
        self.close(force.normal_force(env, (0, 0, 10.0), sensor_names=("s",)), [4.0, 0.0])
        per_env = [[0.0, 0.6, 0.8], [2.0, 0.0, 0.0]]
        self.close(force.normal_force(env, per_env, sensor_names=("s",)), [5.0, 1.0])
        # a surface-side sensor: pass the negated normal
        self.close(force.normal_force(env, (0, 0, -1), sensor_names=("s",)), [-4.0, 0.0])
        with self.assertRaisesRegex(ValueError, "zero length"):
            force.normal_force(env, (0, 0, 0), sensor_names=("s",))
        with self.assertRaisesRegex(ValueError, r"\(3,\) or \(N, 3\)"):
            force.normal_force(env, (0, 1), sensor_names=("s",))

    def test_history_index_zero_is_the_newest_step(self):
        m = np.zeros((2, 3, 1, 2, 3))  # T = 3, two filter bodies
        m[:, 0, 0, :, 2] = (1.0, 2.0)  # newest: 3 N
        m[:, 1, 0, :, 2] = (4.0, 5.0)  # 9 N
        m[:, 2, 0, :, 2] = (0.0, 0.0)  # oldest: no contact yet
        env = env_with(s=sensor(self.A(m.sum(3)), self.A(m)))
        hist = force.normal_force_history(env, sensor_names=("s",))
        self.assertEqual(tuple(hist.shape), (2, 3))
        self.close(hist, [[3.0, 9.0, 0.0]] * 2)
        for reduce, want in (("last", 3.0), ("mean", 4.0), ("min", 0.0), ("max", 9.0)):
            self.close(force.normal_force(env, sensor_names=("s",), reduce=reduce), [want] * 2)
        with self.assertRaisesRegex(ValueError, "reduce"):
            force.normal_force(env, sensor_names=("s",), reduce="median")
        obs = force.normal_force_obs(env, sensor_names=("s",))
        self.assertEqual(tuple(obs.shape), (2, 1))

    # ---- the reset defect (t_33d4a51c): the raw buffers of a just-reset env still hold the
    # previous episode's force until one physics step has run
    def stale_env(self, stamps=None, steps=None, n=4):
        """Every env's sensors report 5 N (2 + 3); `stamps` is the sensors' clock (0 = reset
        and not stepped), `steps` the env's `episode_length_buf`."""
        env = self.finger_env(n=n)
        if stamps is not None:
            for name in force.PRESS_SENSORS:
                env.scene.sensors[name]._timestamp = self.A(stamps)
        if steps is not None:
            env.episode_length_buf = self.A(steps)
        return env

    def test_a_just_reset_env_reads_zero_until_its_first_physics_step(self):
        env = self.stale_env(stamps=[0.0, 0.02, 0.0, 1.5])
        self.assertEqual([bool(v) for v in force.just_reset(env)], [True, False, True, False])
        self.close(force.normal_force(env), [0.0, 5.0, 0.0, 5.0])
        for reduce in ("mean", "min", "max"):
            self.close(force.normal_force(env, reduce=reduce), [0.0, 5.0, 0.0, 5.0])
        hist = force.normal_force_history(env)
        self.assertEqual(tuple(hist.shape), (4, 2))
        self.close(hist, [[0.0, 0.0], [5.0, 5.0], [0.0, 0.0], [5.0, 5.0]])
        self.close(force.normal_force_obs(env), [[0.0], [5.0], [0.0], [5.0]])
        self.close(force.contact_force(env)[:, 2], [0.0, 5.0, 0.0, 5.0])
        # the raw sensor data is untouched: the mask is the helper's
        raw = force.contact_force_w(env.scene.sensors["contact_left"].data)
        self.close(raw[:, 2], [2.0] * 4)
        # one physics step later (the clock moved) the same env reads its sensor again
        for name in force.PRESS_SENSORS:
            env.scene.sensors[name]._timestamp = self.A([0.01, 0.03, 0.01, 1.51])
        self.close(force.normal_force(env), [5.0] * 4)

    def test_one_reset_sensor_is_enough_to_blank_the_env(self):
        env = self.stale_env(stamps=[0.02] * 4)
        env.scene.sensors["contact_right"]._timestamp = self.A([0.02, 0.0, 0.02, 0.02])
        self.close(force.normal_force(env), [5.0, 0.0, 5.0, 5.0])
        # a sensor that is not named does not decide
        self.close(force.normal_force(env, sensor_names=("contact_left",)), [2.0] * 4)

    def test_without_a_sensor_clock_the_episode_length_decides(self):
        env = self.stale_env(steps=[0, 3, 0, 1])
        self.assertEqual([bool(v) for v in force.just_reset(env)], [True, False, True, False])
        self.close(force.normal_force(env), [0.0, 5.0, 0.0, 5.0])
        # the sensors' clock wins when both exist (it is the one physics steps advance)
        env = self.stale_env(stamps=[0.02] * 4, steps=[0, 0, 0, 0])
        self.close(force.normal_force(env), [5.0] * 4)
        # neither signal (a bare mock): nothing is masked
        self.assertIsNone(force.just_reset(self.finger_env()))

    def test_friction_force_needs_sensors_that_track_it(self):
        env = self.stale_env(stamps=[0.02, 0.0, 0.02], n=3)
        with self.assertRaisesRegex(ValueError, "track friction"):
            force.friction_force(env)
        fr = np.zeros((3, 1, 1, 3))
        fr[..., 0] = -1.5
        for name in force.PRESS_SENSORS:
            env.scene.sensors[name].data.friction_forces_w = Proxy(self.A(fr))
        got = force.friction_force(env)
        self.assertEqual(tuple(got.shape), (3, 3))
        self.close(got[:, 0], [-3.0, 0.0, -3.0])  # two fingers; the just-reset env reads 0
        self.close(got[:, 2], [0.0, 0.0, 0.0])


@unittest.skipUnless(HAVE_TORCH, "torch half needs the image")
class NormalForceTorch(NormalForceNumpy):
    def A(self, x):
        return torch.as_tensor(np.asarray(x, dtype=np.float32))

    def L(self, x):
        return x.detach().cpu().numpy() if hasattr(x, "detach") else x

    def test_result_stays_a_tensor_on_the_input_device(self):
        got = force.normal_force(self.finger_env())
        self.assertIsInstance(got, torch.Tensor)
        self.assertEqual(got.dtype, torch.float32)


class TraceAnalysis(unittest.TestCase):
    def step_response(self, steps=200, contact=40, final=5.0, spike=12.0, settle_after=10):
        t = np.zeros(steps)
        t[contact] = spike
        ramp = np.linspace(spike, final, settle_after, endpoint=False)
        t[contact : contact + settle_after] = ramp
        t[contact + settle_after :] = final
        return t

    def test_first_contact_settle_and_window(self):
        a = self.step_response()
        b = self.step_response(contact=60, final=2.0, spike=2.0, settle_after=1)
        none = np.zeros(200)
        trace = np.stack([a, b, none], axis=1)
        np.testing.assert_array_equal(force.first_contact(trace), [40, 60, -1])
        settle = force.settle_index(trace, window=50)
        self.assertEqual(int(settle[1]), 60)
        self.assertTrue(41 < int(settle[0]) <= 50)  # inside the ramp, once within 5 %
        self.assertEqual(int(settle[2]), 0)  # never left the band: flat zero
        win = force.window_stats(trace, 50)
        np.testing.assert_allclose(win["mean"], [5.0, 2.0, 0.0])
        np.testing.assert_allclose(win["std"], [0.0, 0.0, 0.0])

    def test_a_trace_still_moving_in_the_window_never_settled(self):
        trace = np.linspace(0.0, 10.0, 200)[:, None]
        self.assertEqual(int(force.settle_index(trace, window=50)[0]), -1)
        noisy = 5.0 + np.where(np.arange(200) % 2 == 0, 1.0, -1.0)[:, None]  # +-20 %
        self.assertEqual(int(force.settle_index(noisy, window=50)[0]), -1)

    def test_settle_band_is_five_percent_or_fifty_millinewton(self):
        self.assertEqual((force.SETTLE_REL, force.SETTLE_ABS), (0.05, 0.05))
        small = np.full((100, 1), 0.2)
        small[10] = 0.24  # 0.04 N off a 0.2 N force: inside the absolute band
        self.assertEqual(int(force.settle_index(small, window=25)[0]), 0)
        small[10] = 0.30
        self.assertEqual(int(force.settle_index(small, window=25)[0]), 11)

    def test_static_tolerance_is_pinned_at_five_percent(self):
        self.assertEqual(force.STATIC_TOL, 0.05)
        self.assertEqual((force.MIN_MASSES, force.MIN_DEPTHS), (2, 3))
        g = 9.81
        ok = force.static_result([0.5 * g * 1.049, 0.5 * g * 0.951], [0.01, 0.02], 0.5, g)
        self.assertTrue(ok["within_tol"])
        self.assertAlmostEqual(ok["weight_n"], 4.905)
        self.assertAlmostEqual(ok["std_n_max"], 0.02)
        # the worst env decides, not the mean
        bad = force.static_result([0.5 * g, 0.5 * g * 1.051], [0.0, 0.0], 0.5, g)
        self.assertFalse(bad["within_tol"])
        self.assertAlmostEqual(bad["rel_error_max_abs"], 0.051, places=5)
        self.assertFalse(force.static_result([0.0], [0.0], 0.5, g)["within_tol"])  # no force

    def good_stats(self):
        press = [
            {"mode": "press", "depth_m": d, "num_envs": 4, "envs_in_contact": 4, "settled_envs": 4}
            for d in (0.002, 0.005, 0.01)
        ]
        return {
            "device": "cuda:0",
            "finite": True,
            "static": {
                "block_a": {"within_tol": True, "rel_error_max_abs": 0.001},
                "block_b": {"within_tol": True, "rel_error_max_abs": 0.002},
            },
            "press": press,
            "wrong_link_max_n": 0.0,
            "multi_body_filtered": False,
            "reset": good_reset(),
        }

    def test_verdict_names_the_reset_defect(self):
        self.assertEqual(force.reset_problems(good_reset()), [])
        cases = {
            # what t_99625caa measured before the fix: 10.7 N right after either reset
            "reset (explicit): helper_abs_max_n = 10.7": ("explicit", "helper_abs_max_n", 10.7),
            "reset (auto): obs_abs_max_n = 10.7": ("auto", "obs_abs_max_n", 10.7),
            "reset (auto): history_abs_max_n": ("auto", "history_abs_max_n", 0.5),
            "were not pressing": ("explicit", "force_before_n_min", 0.0),
            "not the ones chosen": ("auto", "truncated_matches", False),
            "NOT reset read 0.0 N": ("auto", "others_force_n_min", 0.0),
            "was not reset changed": ("auto", "others_helper_minus_raw_abs_max_n", 11.0),
        }
        for needle, (path, key, value) in cases.items():
            stats = self.good_stats()
            stats["reset"][path][key] = value
            self.assertIn(needle, "; ".join(force.evaluate_check(stats)), needle)
        stats = self.good_stats()
        del stats["reset"]
        self.assertIn("reset (explicit)", "; ".join(force.evaluate_check(stats)))
        self.assertEqual((force.RESET_FORCE_TOL, force.PRESSING_MIN), (1e-6, 1.0))

    def test_verdict_names_each_failure(self):
        self.assertEqual(force.evaluate_check(self.good_stats()), [])
        cases = {
            "not a GPU": lambda s: s.update(device="cpu"),
            "non-finite": lambda s: s.update(finite=False),
            "static: 1 mass": lambda s: s["static"]["block_b"].update(within_tol=False),
            "press: contact in every env at 2 depth": lambda s: s["press"][0].update(
                envs_in_contact=3
            ),
            "hand reads": lambda s: s.update(wrong_link_max_n=0.5),
            "force matrix": lambda s: s.update(multi_body_filtered=True),
        }
        for needle, mutate in cases.items():
            stats = self.good_stats()
            mutate(stats)
            problems = force.evaluate_check(stats)
            self.assertEqual(len(problems), 1, (needle, problems))
            self.assertIn(needle, problems[0])
        # an impact phase does not count as a commanded depth
        stats = self.good_stats()
        stats["press"][0]["mode"] = "impact"
        self.assertIn("2 depth", force.evaluate_check(stats)[0])


class Layout(unittest.TestCase):
    def test_every_filtered_sensor_sits_on_one_body(self):
        for name, (prim, filters) in force.SENSOR_LAYOUT.items():
            if filters:
                self.assertFalse(force.is_multi_body(prim), name)
        self.assertEqual(force.PRESS_SENSORS, ("contact_left", "contact_right"))
        for name in force.PRESS_SENSORS:
            prim, filters = force.SENSOR_LAYOUT[name]
            self.assertTrue(prim.startswith("Robot/panda_") and prim.endswith("finger"))
            self.assertEqual(filters, ("Plate",))
        prim, filters = force.SENSOR_LAYOUT["contact_fingers_net"]
        self.assertTrue(force.is_multi_body(prim))
        self.assertEqual(filters, ())

    def test_a_filtered_multi_body_sensor_is_refused(self):
        with self.assertRaisesRegex(ValueError, "many-to-one"):
            force.contact_sensor_cfg("Robot/panda_.*finger", ("Plate",))

    def test_scene_constants(self):
        self.assertAlmostEqual(force.PLATE_TOP, 0.02)
        masses = sorted(m for m, _ in force.BLOCKS.values())
        self.assertGreaterEqual(len(masses), force.MIN_MASSES)
        self.assertEqual(len(set(masses)), len(masses))
        half = force.BLOCK_EDGE / 2
        for _, (x, y) in force.BLOCKS.values():
            self.assertLess(abs(x - force.PLATE_POS[0]) + half, force.PLATE_SIZE[0] / 2)
            self.assertLess(abs(y - force.PLATE_POS[1]) + half, force.PLATE_SIZE[1] / 2)
            # clear of the press point
            self.assertGreater(np.hypot(x - force.PRESS_XY[0], y - force.PRESS_XY[1]), 0.10)
        self.assertGreaterEqual(len(force.DEPTHS), force.MIN_DEPTHS)
        self.assertEqual(list(force.PLATE_FILTER_ORDER[:3]), list(force.BLOCK_PRIMS.values()))


class CheckAnalysis(unittest.TestCase):
    """force_check.py's per-phase statistics on synthetic traces (numpy, no Kit)."""

    N, DECIM, STEPS = 2, 2, 200

    def traces(self, final=5.0, spike=9.0, contact=80, squeeze=30.0):
        tp = self.STEPS * self.DECIM
        fz = np.zeros((tp, self.N))
        fz[contact:] = final
        fz[contact] = spike
        fingers = np.zeros((tp, self.N, 3))
        fingers[..., 2] = fz
        per_finger = np.zeros((tp, self.N, 2, 3))
        per_finger[..., 0, 2], per_finger[..., 1, 2] = 0.4 * fz, 0.6 * fz
        net = per_finger.copy()
        net[..., 0, 1] += squeeze
        net[..., 1, 1] -= squeeze
        plate = np.zeros((tp, self.N, 5, 3))
        plate[..., 3, 2], plate[..., 4, 2] = -0.4 * fz, -0.6 * fz
        return {
            "fingers": fingers,
            "per_finger": per_finger,
            "per_finger_net": net,
            "hand": np.zeros((tp, self.N, 3)),
            "plate_matrix": plate,
            "fn_last": fz[self.DECIM - 1 :: self.DECIM],
            "fn_mean": fz.reshape(self.STEPS, self.DECIM, self.N).mean(1),
            "tcp_z": np.full((self.STEPS, self.N), 0.119),
        }

    def test_press_stats(self):
        p = force_check._press_stats(
            self.traces(), "press", 0.005, self.N, self.DECIM, 25, 50, np.full(self.N, 0.12)
        )
        self.assertEqual((p["envs_in_contact"], p["settled_envs"]), (2, 2))
        self.assertEqual(p["force_n"], {"mean": 5.0, "min": 5.0, "max": 5.0})
        self.assertEqual(p["peak_n"]["max"], 9.0)
        self.assertEqual(p["peak_over_settled"]["max"], 1.8)
        self.assertEqual(p["std_physics_rate_n"]["max"], 0.0)
        self.assertEqual(p["settle_physics_steps_after_contact"]["max"], 1)
        self.assertEqual(p["contact_env_step"]["mean"], 40.0)
        self.assertEqual(p["left_right_split_n"], [2.0, 3.0])
        self.assertEqual(p["self_contact_per_finger_n"]["mean"], 30.0)
        self.assertEqual(p["unfiltered_sum_minus_filtered_normal_max_abs_n"], 0.0)
        self.assertEqual(p["plate_side_minus_finger_side_max_abs_n"], 0.0)
        self.assertAlmostEqual(p["tcp_z_minus_touch_m"]["mean"], -0.001)
        self.assertEqual(len(p["trace_env0_env_rate_n"]), self.STEPS)
        json.dumps(p)

    def test_no_contact_is_reported_not_hidden(self):
        p = force_check._press_stats(
            self.traces(final=0.0, spike=0.0),
            "press",
            0.002,
            self.N,
            self.DECIM,
            25,
            50,
            np.full(self.N, 0.12),
        )
        self.assertEqual((p["envs_in_contact"], p["settled_envs"]), (0, 0))
        self.assertEqual(p["settle_env_steps_after_contact"]["max"], -1)

    def test_tracking_payload(self):
        press = [
            force_check._press_stats(
                self.traces(final=f), "press", d, self.N, self.DECIM, 25, 50, np.full(self.N, 0.12)
            )
            for d, f in ((0.002, 2.0), (0.005, 5.0), (0.01, 9.0))
        ]
        sensors = {
            name: {
                "prim": prim,
                "filters": list(filters),
                "bodies": [],
                "history_length": 2,
                "update_period": 0.0,
                "force_matrix": bool(filters),
            }
            for name, (prim, filters) in force.SENSOR_LAYOUT.items()
        }
        stats = {
            "device": "cuda:0",
            "finite": True,
            "num_envs": self.N,
            "seed": 0,
            "physics_dt": 0.01,
            "env_dt": 0.02,
            "decimation": 2,
            "window_s": 0.5,
            "contact_threshold_n": 0.2,
            "lazy_sensor_update": False,
            "check_s": 60.0,
            "press_sensors": list(force.PRESS_SENSORS),
            "sensors": sensors,
            "static": {
                "block_a": force.static_result([0.981], [0.001], 0.1, 9.81),
                "block_b": force.static_result([4.905], [0.002], 0.5, 9.81),
            },
            "press": press,
            "wrong_link_max_n": 0.0,
            "multi_body_filtered": False,
            "force_range_n": [2.0, 9.0],
            "noise_std_n_max": {"physics_rate": 0.0, "env_rate_last": 0.0, "env_rate_mean": 0.0},
            "reset": good_reset(),
        }
        t = force_check._tracking(stats)
        self.assertEqual(t["status"], "passed")
        self.assertEqual(t["params"]["history_length"], 2)
        self.assertEqual(t["params"]["depths_m"], "0.002,0.005,0.01")
        m = t["metrics"]
        self.assertEqual(m["press_5mm_force_n"], 5.0)
        self.assertEqual(m["static_masses_within_tol"], 2)
        self.assertEqual((m["force_range_min_n"], m["force_range_max_n"]), (2.0, 9.0))
        self.assertEqual(m["reset_explicit_helper_abs_max_n"], 0.0)
        self.assertEqual(m["reset_auto_raw_history_abs_max_n"], 11.3)
        self.assertEqual(m["reset_auto_truncated_matches"], 1.0)
        self.assertTrue(all("." not in k for k in m))
        self.assertFalse(any("band" in k for k in list(m) + list(t["params"])))
        stats["static"]["block_b"]["within_tol"] = False
        self.assertEqual(force_check._tracking(stats)["status"], "failed")


@unittest.skipUnless(HAVE_SCRIPTS, "needs scripts/ (host half)")
class Wrapper(unittest.TestCase):
    def run_wrapper(self, *args):
        return subprocess.run(
            ["bash", str(WRAPPER), *args], capture_output=True, text=True, timeout=60
        )

    def test_dry_run_argv(self):
        r = self.run_wrapper("--dry-run", "--seed", "3", "--label", "t1", "--num-envs", "8")
        self.assertEqual(r.returncode, 0, r.stderr)
        line = [ln for ln in r.stdout.splitlines() if ln.startswith("dry run: docker")][0]
        for needle in (
            "--gpus all",
            "/opt/brainstack-tree/isaaclab/force_check.py",
            "--headless",
            "--num_envs 8",
            "--seed 3",
            "--out /checkpoints/isaaclab/force/t1_seed3.json",
            "isaaclab:/opt/brainstack-tree/isaaclab:ro",
            "synergy:/opt/brainstack-tree/synergy:ro",
            "--name brainstack-force-check",
            ":/checkpoints",
        ):
            self.assertIn(needle, line)
        self.assertNotIn("--device", line)  # robolab-docker refuses the token

    def test_guards(self):
        for args, needle in (
            (("--seed", "2000000"), "test splits are never used"),
            (("--depths", "0.002,0.005"), "at least 3"),
            (("--depths", "2mm,5mm,1cm"), "metres"),
            (("--label", "a b"), "--label"),
            (("--num-envs", "0"), "positive integer"),
            (("--band", "1"), "unknown argument"),
        ):
            r = self.run_wrapper("--dry-run", *args)
            self.assertEqual(r.returncode, 2, args)
            self.assertIn(needle, r.stderr)

    def test_makefile_targets(self):
        mk = (REPO / "Makefile").read_text()
        for target in ("isaaclab.force.test:", "isaaclab.force.check:", "isaaclab.force.track:"):
            self.assertIn("\n" + target, mk)
        self.assertIn("bash scripts/force_check.sh $(ARGS)", mk)


@unittest.skipUnless(HAVE_SCRIPTS, "needs scripts/ (host half)")
class Tracking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(REPO / "scripts"))
        import force_track

        cls.ft = force_track

    def log(self, status="passed", seed=0):
        tracking = {
            "status": status,
            "params": {"seed": seed, "num_envs": 16, "history_length": 2},
            "metrics": {"press_5mm_force_n": 5.0, "static_block_a_rel_error_max_abs": 0.001},
        }
        return "\n".join(
            [
                "noise",
                "FORCE_CHECK_TRACKING: " + json.dumps(tracking),
                "FORCE_CHECK_OK: 16 envs",
                "FORCE_CHECK_WALL_S: 180",
                "FORCE_CHECK_RUN: label=check seed=0 commit=abc123def456 "
                "out=/checkpoints/isaaclab/force/check_seed0.json",
            ]
        )

    def test_argv(self):
        argv = self.ft.track_argv(self.ft.read_log(self.log()), "t_x")
        joined = " ".join(argv)
        self.assertEqual(self.ft.EXPERIMENT, "synergy/w1/force-check")
        for needle in (
            "--experiment synergy/w1/force-check",
            "--run-name force-check-seed0-t_x",
            "--status passed",
            "--tag git_commit=abc123def456",
            "--tag seed=0",
            "--tag split=none",
            "--tag prereg=none",
            "--tag band=none",
            "--tag task_id=t_x",
            "--param history_length=2",
            "--metric press_5mm_force_n=5.0",
            "--metric gpu_hours=0.05",
            "--metric wall_s=180",
            "--artifact /checkpoints/isaaclab/force/check_seed0.json",
            "--artifact /checkpoints/isaaclab/force/check_seed0_traces.npz",
        ):
            self.assertIn(needle, joined)
        self.assertTrue(argv[1].endswith("scripts/track.sh"))

    def test_a_failed_check_is_logged_as_failed(self):
        argv = self.ft.track_argv(self.ft.read_log(self.log(status="failed")))
        self.assertEqual(argv[argv.index("--status") + 1], "failed")

    def test_refuses_an_unfinished_or_mismatched_log(self):
        with self.assertRaisesRegex(self.ft.LogError, "did not finish"):
            self.ft.read_log("FORCE_CHECK_RUN: label=a seed=0 commit=x out=/y\n")
        with self.assertRaisesRegex(self.ft.LogError, "not a wrapper log"):
            self.ft.read_log('FORCE_CHECK_TRACKING: {"status": "passed"}\n')
        with self.assertRaisesRegex(self.ft.LogError, "seed"):
            self.ft.track_argv(self.ft.read_log(self.log(seed=5)))

    def test_cli_print(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "force.log"
            path.write_text(self.log())
            cmd = [
                sys.executable,
                str(REPO / "scripts/force_track.py"),
                "--log",
                str(path),
                "--print",
            ]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("synergy/w1/force-check", json.loads(r.stdout))
            path.write_text("nothing")
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 2)
            self.assertIn("refused", r.stderr)


@unittest.skipUnless(HAVE_ISAACLAB, "Isaac Lab half needs the image")
class SceneConfig(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import force_env

        cls.fe = force_env
        cls.cfg = force_env.ForceCheckEnvCfg()

    def test_sensors_follow_the_layout(self):
        scene = self.cfg.scene
        for name, (prim, filters) in force.SENSOR_LAYOUT.items():
            s = getattr(scene, name)
            self.assertEqual(s.prim_path, "{ENV_REGEX_NS}/" + prim)
            self.assertEqual(s.filter_prim_paths_expr, ["{ENV_REGEX_NS}/" + f for f in filters])
            self.assertEqual(s.history_length, self.cfg.decimation)
            self.assertEqual(s.update_period, 0.0)

    def test_physics_rate_history_needs_eager_sensor_updates(self):
        self.assertFalse(self.cfg.scene.lazy_sensor_update)
        self.assertEqual((self.cfg.sim.dt, self.cfg.decimation), (0.01, 2))

    def test_contact_reporting_is_on_where_a_sensor_sits(self):
        scene = self.cfg.scene
        self.assertTrue(scene.robot.spawn.activate_contact_sensors)
        self.assertTrue(scene.plate.spawn.activate_contact_sensors)
        self.assertTrue(scene.plate.spawn.rigid_props.kinematic_enabled)
        for name, (mass, _) in force.BLOCKS.items():
            block = getattr(scene, name)
            self.assertTrue(block.spawn.activate_contact_sensors)
            self.assertEqual(block.spawn.mass_props.mass, mass)
        # the shared stock config is not edited in place
        from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG

        self.assertFalse(FRANKA_PANDA_HIGH_PD_CFG.spawn.activate_contact_sensors)

    def test_action_is_the_task_space_action_of_the_primitive_envs(self):
        import primitive_lab as lab

        arm = self.cfg.actions.arm_action
        self.assertEqual(arm.class_type, "primitive_mdp:TcpDeltaPoseAction")
        self.assertTrue(arm.controller.use_relative_mode)
        self.assertEqual(tuple(arm.body_offset.pos), lab.TCP_OFFSET)
        self.assertEqual(
            self.cfg.actions.gripper_action.class_type, "primitive_mdp:GripperCommandAction"
        )
        self.assertEqual(self.cfg.observations.policy.normal_force.func, "force:normal_force_obs")


@unittest.skipUnless(HAVE_ISAACLAB and HAVE_TORCH, "needs Isaac Lab + torch (runs in the image)")
class PressActionOnTheHeldTarget(unittest.TestCase):
    """`force_check.press_action` through the real `TcpDeltaPoseAction` and Isaac Lab's own
    controller, on an arm that covers 30 % of the way to its target per step."""

    def setUp(self):
        import primitive_lab as lab
        from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
        from primitive_mdp import TcpDeltaPoseAction

        self.origin = torch.tensor([[2.5, -5.0, 0.0]])
        self.down = torch.tensor([force_check.TOOL_DOWN_XYZW])
        term = TcpDeltaPoseAction.__new__(TcpDeltaPoseAction)  # no simulator behind it
        term._raw_actions, term._processed_actions = torch.zeros(1, 6), torch.zeros(1, 6)
        term._scale = torch.tensor(lab.ARM_ACTION_SCALE)
        term._max_delta = torch.tensor(lab.ARM_MAX_DELTA).expand(1, 6)
        cfg = DifferentialIKControllerCfg(
            command_type="pose", use_relative_mode=True, ik_method="dls"
        )
        term._ik_controller = DifferentialIKController(cfg, 1, "cpu")
        term._init_hold(1, "cpu")
        self.pos, self.quat = torch.tensor([[0.45, 0.0, 0.30]]), self.down.clone()
        term._fresh_frame_pose = lambda: (self.pos, self.quat)
        self.term, self.data = term, SimpleNamespace()
        scene = type("Scene", (dict,), {"env_origins": self.origin})
        self.env = SimpleNamespace(
            num_envs=1,
            device="cpu",
            scene=scene(ee_frame=SimpleNamespace(data=self.data)),
            action_manager=SimpleNamespace(get_term=lambda name: term),
        )

    def step(self, goal, quat=None, dz=None):
        from isaaclab.utils.math import compute_pose_error, quat_from_angle_axis, quat_mul

        self.data.target_pos_w = (self.pos + self.origin)[:, None]
        self.data.target_quat_w = self.quat[:, None]
        quat = self.down if quat is None else quat
        act = force_check.press_action(self.env, goal, quat, force_check.APPROACH_CAP, dz)
        self.assertEqual((tuple(act.shape), float(act[0, 6])), ((1, 7), 1.0))
        self.term.process_actions(act[:, :6])
        held = self.term.hold_state()
        _, left = compute_pose_error(self.pos, self.quat, held["pos"], held["quat"])
        angle = torch.linalg.norm(left, dim=-1)
        axis = left / torch.clamp(angle, min=1e-9)[:, None]
        self.pos = self.pos + 0.3 * (held["pos"] - self.pos)
        self.quat = quat_mul(quat_from_angle_axis(0.3 * angle, axis), self.quat)
        return held["pos"].clone()

    def test_it_reaches_the_press_depth_without_winding_up(self):
        from isaaclab.utils.math import compute_pose_error, quat_from_angle_axis, quat_mul

        goal = self.pos + torch.tensor([[0.02, 0.0, -0.04]])
        turn = quat_from_angle_axis(torch.tensor([0.2]), torch.tensor([[0.0, 1.0, 0.0]]))
        quat = quat_mul(turn, self.down)
        for _ in range(200):
            target = self.step(goal, quat)
            self.assertGreater(float(target[0, 2]), float(goal[0, 2]) - 1e-4)
            self.assertGreater(float(self.pos[0, 2]), float(goal[0, 2]) - 1e-4)
        dpos, drot = compute_pose_error(self.pos, self.quat, goal, quat)
        self.assertLess(float(dpos.abs().max()), 1e-4)
        self.assertLess(float(drot.abs().max()), 1e-3)

    def test_each_step_starts_at_the_measured_pose(self):
        far = self.pos + torch.tensor([[0.30, 0.0, 0.0]])
        for dz in (None, None, -0.002, -0.002, -0.002, 0.0):
            measured = self.pos.clone()
            height = None if dz is None else torch.tensor([dz])
            step = (self.step(far, dz=height) - measured)[0].tolist()
            want = [force_check.APPROACH_CAP, 0.0, dz or 0.0]
            np.testing.assert_allclose(step, want, atol=1e-5)


if __name__ == "__main__":
    if REQUIRE_ISAACLAB and not (HAVE_ISAACLAB and HAVE_TORCH):
        print("force offline: FAIL — --require-isaaclab but isaaclab / torch is not importable")
        sys.exit(1)
    result = unittest.main(verbosity=0, exit=False).result
    failed = len(result.failures) + len(result.errors)
    for case, _ in result.failures + result.errors:
        print(f"  FAIL {case.id()}")
    skipped = len(result.skipped)
    print(
        f"force offline: {failed} failed, {result.testsRun - failed - skipped} passed, {skipped} skipped"
        + ("" if HAVE_ISAACLAB else " (Isaac Lab + torch half needs the image)")
    )
    sys.exit(1 if failed else 0)
