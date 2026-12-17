"""Offline (no GPU, no Kit) checks of the T7 stamp scene: press + tilt, a training compound.

    python3 isaaclab/test_stamp_offline.py                              # host: numpy half
    isaaclab.sh -p /opt/brainstack-tree/isaaclab/test_stamp_offline.py --require-isaaclab
                                                    # in brainstack-isaaclab on the TREE

Host half:
  * success needs press AND tilt at the same step: force-only, tilt-only, dropped-stamp,
    interrupted-force, one-after-the-other and slipped episodes fail; per env; the press
    clock is `synergy.primitives.Press`'s
  * the gate: no evaluator without a passing known-load record of this very stamp; every
    tolerance, every missing case; a force from another source is refused
  * the press-force interface (`force.PressForceSource`, `SimState.press_force`)
  * T7's only pair is press + tilt, it is not held out, compound_split.json is unchanged;
    calib and test seeds are refused
  * geometry of both stamps, the range and shape rules, the demo verdict, the wrapper
  * the COMMITTED known-load record and tilt range, when there are any
In-image half (torch, Isaac Lab config classes, no Kit): the evaluator on tensors, the scene
"""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
import types
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import force  # noqa: E402
import primitive_lab as lab  # noqa: E402
import stamp_check  # noqa: E402, F401  (Kit-free at import)
import stamp_lab  # noqa: E402
from synergy import primitives, splits  # noqa: E402

REQUIRE_ISAACLAB = "--require-isaaclab" in sys.argv
if REQUIRE_ISAACLAB:
    sys.argv.remove("--require-isaaclab")
try:
    import isaaclab.utils.configclass  # noqa: F401  (the repo dir is a namespace package)

    HAVE_ISAACLAB = True
except ImportError:
    HAVE_ISAACLAB = False
try:
    import torch

    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

WRAPPER = REPO / "scripts" / "stamp_check.sh"
FLAT, ROUND = stamp_lab.variant("flat"), stamp_lab.variant("round")
DT = 0.02
DOWN = np.array(stamp_lab.TOOL_DOWN)
GOAL = math.radians(25.0)
BAND = (6.0, 12.0)


def record(p=FLAT) -> dict:
    """A synthetic record that passes every tolerance."""
    loads = []
    for kind in stamp_lab.LOAD_CASES:
        for ext in stamp_lab.EXTERNAL_LOADS:
            load = np.full(4, 1.4 + ext)
            loads.append(stamp_lab.load_case(kind, ext, load * 1.001, load, [40.0]))
    return {
        "device": "cuda:0",
        "force_source": "held_stamp",
        "fingerprint": p.fingerprint(),
        "loads": loads,
        "grip_only": [
            {"external_n": e, "force_abs_max_n": 0.0, "grip_per_finger_min_n": 40.0}
            for e in stamp_lab.GRIP_ONLY_LOADS
        ],
        "after_reset": {"before_n_min": 9.0, "after_abs_max_n": 0.0},
    }


def state(force_n, angle, held=True, source="held_stamp", axis=(1.0, 0.0)) -> dict:
    """One env's row (numpy): the stamp turned by `angle` about `axis` since upright."""
    _, quat = stamp_lab.reference(FLAT, np.array([axis]), np.array([angle]))
    return {
        "ee_pos": np.zeros((1, 3)),
        "gripper_width": np.array([0.048 if held else 0.0]),
        "gripper_closed": np.array([True]),
        "obj_pos": np.array([[0.0, 0.0, 0.0 if held else -0.06]]),
        "obj_quat": quat,
        "object_width": np.array([0.048]),
        "normal_force": np.array([float(force_n)]),
        "force_source": source,
    }


def run(steps, p=FLAT) -> stamp_lab.StampEvaluator:
    """An evaluator after the episode `steps` = [(force, angle, held), ...]."""
    ev = stamp_lab.StampEvaluator(1, DT, p, record(p))
    ev.start(stamp_lab.plan(1.0, 0.0, GOAL, *BAND, p), DOWN[None])
    for f, angle, held in steps:
        ev.update(state(f, angle, held))
    return ev


class Success(unittest.TestCase):
    def check(self, steps, success, ever):
        ev = run(steps)
        self.assertEqual((bool(ev.success()[0]), bool(ev.ever[0])), (success, ever))

    def test_press_and_tilt_together(self):
        ramp = [(9.0, GOAL * k / 20, True) for k in range(20)]
        self.check(ramp + [(9.0, GOAL, True)] * 30, True, True)

    def test_needs_the_full_half_second(self):
        self.check([(9.0, GOAL, True)] * 25, False, False)  # the first sample reads 0 s
        self.check([(9.0, GOAL, True)] * 26, True, True)

    def test_force_only_fails(self):
        self.check([(9.0, 0.0, True)] * 60, False, False)
        # every angle of the task is above the tolerance: no tilt can never pass
        for p in (FLAT, ROUND):
            self.assertGreater(
                math.degrees(p.tilt_range[0]), primitives.TOL["tilt_angle_deg"] + 1.0
            )

    def test_tilt_only_fails(self):
        self.check([(0.0, GOAL, True)] * 60, False, False)
        self.check([(BAND[0] - 0.01, GOAL, True)] * 60, False, False)
        self.check([(BAND[1] + 0.01, GOAL, True)] * 60, False, False)

    def test_dropped_stamp_fails(self):
        good = [(9.0, GOAL, True)] * 40
        self.check([(9.0, GOAL, True)] * 20 + [(9.0, GOAL, False)] * 40, False, False)
        # dropped after a success: the last step decides, `ever` remembers
        self.check(good + [(1.4, GOAL, False)], False, True)
        self.check(good + [(9.0, GOAL, False)], False, True)  # the fingers press on it

    def test_interrupted_force_fails(self):
        burst = [(9.0, GOAL, True)] * 24 + [(0.0, GOAL, True)]
        self.check(burst * 5, False, False)
        self.check([(9.0, GOAL, True)] * 40 + [(0.0, GOAL, True)], False, True)
        self.check([(9.0, GOAL, True)] * 40 + [(0.0, GOAL, True)] + [(9.0, GOAL, True)] * 20,
                   False, True)  # fmt: skip

    def test_one_after_the_other_fails(self):
        self.check([(9.0, 0.0, True)] * 60 + [(0.0, GOAL, True)] * 60, False, False)
        self.check([(0.0, GOAL, True)] * 60 + [(9.0, 0.0, True)] * 60, False, False)

    def test_tilt_tolerance_and_axis(self):
        for err, ok in ((9.9, True), (-9.9, True), (10.1, False), (-10.1, False)):
            self.check([(9.0, GOAL + math.radians(err), True)] * 30, ok, ok)
        ev = stamp_lab.StampEvaluator(1, DT, FLAT, record())
        ev.start(stamp_lab.plan(0.0, 1.0, GOAL, *BAND, FLAT), DOWN[None])
        for _ in range(30):
            ev.update(state(9.0, GOAL))  # turned about x, asked about y
        self.assertFalse(ev.success()[0])

    def test_nan_force_is_out_of_band(self):
        self.check([(9.0, GOAL, True)] * 40 + [(float("nan"), GOAL, True)], False, True)

    def test_starts_are_per_env(self):
        ev = stamp_lab.StampEvaluator(2, DT, FLAT, record())
        two = {k: (np.concatenate([v, v]) if isinstance(v, np.ndarray) else v)
               for k, v in state(9.0, GOAL).items()}  # fmt: skip
        task = [np.array([v, v]) for v in (1.0, 0.0, GOAL, *BAND)]
        down = np.stack([DOWN, DOWN])
        ev.start(stamp_lab.plan(*task, FLAT), down)
        for _ in range(26):
            ev.update(two)
        self.assertEqual(ev.success().tolist(), [True, True])
        ev.start(stamp_lab.plan(*task, FLAT), down, np.array([1]))
        self.assertEqual((ev.success().tolist(), ev.ever.tolist()), ([True, False], [True, False]))
        ev.update(two)
        self.assertEqual(ev.success().tolist(), [True, False])
        # a tilt made BEFORE the compound started does not count
        ev.start(stamp_lab.plan(*task, FLAT), two["obj_quat"])
        for _ in range(40):
            ev.update(two)
        self.assertEqual((ev.last["press"].tolist(), ev.last["tilt"].tolist()),
                         ([True, True], [False, False]))  # fmt: skip

    def test_press_clock_is_the_checkers(self):
        rng = np.random.default_rng(3)
        trace = np.repeat(rng.choice([9.0, 9.0, 9.0, 3.0, 20.0], 60), rng.integers(1, 20, 60))
        ev = stamp_lab.StampEvaluator(1, DT, FLAT, record())
        ev.start(stamp_lab.plan(1.0, 0.0, GOAL, *BAND, FLAT), DOWN[None])
        press = primitives.Press(
            {"point_x": 0.5, "point_y": 0.0, "point_z": 0.02, "force_min": 6.0, "force_max": 12.0}
        )
        zero = np.zeros(3)

        def snapshot(t, f):
            # the fingertip force is a grip: the checker must read `press_force` instead
            return primitives.SimState(t, zero, DOWN, 0.048, True, zero, DOWN, zero,
                                       np.array([0.0, 0.0, 48.0]), press_force=f)  # fmt: skip

        press.start(snapshot(0.0, 0.0))
        for k, f in enumerate(trace):
            got = bool(ev.update(state(f, 0.0))["press"][0])
            self.assertEqual(got, press.update(snapshot(k * DT, float(f))), k)


class Gate(unittest.TestCase):
    def refused(self, rec, p=FLAT):
        with self.assertRaises(stamp_lab.ForceNotValidated):
            stamp_lab.StampEvaluator(1, DT, p, rec)

    def test_no_success_without_a_passing_record_of_this_stamp(self):
        stamp_lab.StampEvaluator(1, DT, FLAT, record())
        self.refused(None)
        self.refused({})
        self.refused(record(FLAT), ROUND)
        self.refused(record(), replace(FLAT, friction=0.9))
        self.refused(record(), replace(FLAT, length=0.08))
        # the task's range is not what the force check measured
        stamp_lab.StampEvaluator(1, DT, replace(FLAT, tilt_range=(0.3, 0.5)), record())

    def test_a_verdict_field_is_not_trusted(self):
        rec = record()
        rec["verdict"] = "ok"
        rec["loads"][0]["envs_outside_tol"] = 1
        self.refused(rec)

    def test_every_case_and_tolerance_counts(self):
        self.assertEqual(stamp_lab.evaluate_force_check(record()), [])

        def broken(edit):
            rec = copy.deepcopy(record())
            edit(rec)
            return stamp_lab.evaluate_force_check(rec)

        for i in range(len(record()["loads"])):
            self.assertTrue(broken(lambda r, i=i: r["loads"].pop(i)))
            self.assertTrue(broken(lambda r, i=i: r["loads"][i].update(envs_outside_tol=1)))
            self.assertTrue(broken(lambda r, i=i: r["loads"][i].update(envs=0)))
        for i in range(2):
            self.assertTrue(broken(lambda r, i=i: r["grip_only"].pop(i)))
            for bad in (0.051, float("nan"), None):
                self.assertTrue(
                    broken(lambda r, i=i, b=bad: r["grip_only"][i].update(force_abs_max_n=b)))  # fmt: skip
            self.assertTrue(
                broken(lambda r, i=i: r["grip_only"][i].update(grip_per_finger_min_n=9.0))
            )
        gripped = next(i for i, c in enumerate(record()["loads"]) if c["case"] == "gripped")
        self.assertTrue(broken(lambda r: r["loads"][gripped].update(grip_per_finger_min_n=1.0)))
        for key, bad in (
            ("after_abs_max_n", 0.5),
            ("after_abs_max_n", None),
            ("before_n_min", 0.0),
        ):
            self.assertTrue(broken(lambda r, k=key, b=bad: r["after_reset"].update({k: b})))
        self.assertTrue(broken(lambda r: r.update(device="cpu")))
        self.assertTrue(broken(lambda r: r.update(force_source="fingertips")))

    def test_load_tolerance(self):
        for load, err, bad in ((20.0, 0.99, 0), (20.0, 1.01, 1), (20.0, -1.01, 1),
                               (1.0, 0.099, 0), (1.0, 0.101, 1), (20.0, float("nan"), 1)):  # fmt: skip
            c = stamp_lab.load_case("free", 0.0, [load, load + err], [load, load])
            self.assertEqual(c["envs_outside_tol"], bad, (load, err))

    def test_other_force_sources_are_refused(self):
        ev = run([(9.0, GOAL, True)])
        for source in ("fingertips", None):
            with self.assertRaises(stamp_lab.ForceNotValidated):
                ev.update(state(9.0, GOAL, source=source))

    def test_committed_record(self):
        for name in stamp_lab.VARIANTS:
            p = stamp_lab.variant(name)
            rec = stamp_lab.require_force_check(stamp_lab.committed_record(p), p)
            self.assertNotIn("dirty", rec["git_commit"])
            self.assertEqual(stamp_lab.check_seed(rec["seed"]), "train")

    def test_range_and_shape_are_what_the_rule_selects(self):
        sweeps = json.loads(stamp_lab.RECORD_FILE.read_text())["sweeps"]
        self.assertEqual(set(sweeps), set(stamp_lab.VARIANTS))
        for name, sweep in sweeps.items():
            self.assertEqual(splits.split_of(sweep["first_seed"]), "train")
            self.assertEqual(stamp_lab.thin_bins(sweep["bins"]), [])
            got = [math.degrees(v) for v in stamp_lab.variant(name).tilt_range]
            np.testing.assert_allclose(got, stamp_lab.select_range(sweep["bins"]))
        shape, _ = stamp_lab.select_shape({k: v["bins"] for k, v in sweeps.items()})
        self.assertEqual(shape, stamp_lab.DEFAULT_VARIANT)


class ForceInterface(unittest.TestCase):
    def fake_env(self, stamp_fz, finger_fz):
        def sensor(fz):
            m = np.zeros((1, 2, 1, 1, 3))  # (N, T, B, M, 3)
            m[..., 2] = fz
            data = types.SimpleNamespace(force_matrix_w=m[:, 0], force_matrix_w_history=m)
            return types.SimpleNamespace(data=data, _timestamp=np.array([1.0]))

        sensors = {"contact_stamp": sensor(stamp_fz)}
        sensors.update({k: sensor(finger_fz) for k in force.PRESS_SENSORS})
        return types.SimpleNamespace(scene=types.SimpleNamespace(sensors=sensors))

    def test_each_source_reads_its_own_body(self):
        env = self.fake_env(9.0, 2.0)
        self.assertEqual(force.HELD_STAMP_FORCE.read(env).tolist(), [9.0])
        self.assertEqual(force.FINGERTIP_FORCE.read(env).tolist(), [4.0])
        filled = force.HELD_STAMP_FORCE.fill({"a": 1}, env)
        self.assertEqual((filled["a"], filled["normal_force"].tolist(), filled["force_source"]),
                         (1, [9.0], "held_stamp"))  # fmt: skip
        self.assertEqual(stamp_lab.FORCE_SOURCE, force.HELD_STAMP_FORCE)

    def test_reset_env_reads_zero_and_unfiltered_is_refused(self):
        env = self.fake_env(9.0, 2.0)
        env.scene.sensors["contact_stamp"]._timestamp = np.array([0.0])
        self.assertEqual(force.HELD_STAMP_FORCE.read(env).tolist(), [0.0])
        env.scene.sensors["contact_stamp"].data.force_matrix_w = None
        with self.assertRaises(ValueError):
            force.HELD_STAMP_FORCE.read(env)

    def test_press_checker_without_a_tool_is_unchanged(self):
        zero = np.zeros(3)
        s = primitives.SimState(0.0, zero, DOWN, 0.0, True, zero, DOWN, zero, np.array([0, 0, 7.0]))
        press = primitives.Press(
            {"point_x": 0, "point_y": 0, "point_z": 0, "force_min": 5.0, "force_max": 9.0}
        )
        self.assertEqual(press.normal_force(s), 7.0)
        s.press_force = 0.0  # a tool that touches nothing, whatever the fingers feel
        self.assertEqual(press.normal_force(s), 0.0)


class Splits(unittest.TestCase):
    def test_the_pair_is_a_training_pair(self):
        split = splits.load_compound_split()
        held = {tuple(sorted(x)) for x in split["held_out_pairs"]}
        self.assertNotIn(tuple(sorted(stamp_lab.COMPOUND)), held)
        for other in (("lift", "transport"), ("lift", "tilt"), ("tilt", "transport")):
            self.assertIn(other, held)
        self.assertEqual(len(held), 12)
        self.assertEqual(set(stamp_lab.plan(1.0, 0.0, GOAL, *BAND, FLAT)), {"press", "tilt"})

    def test_only_train_and_val_seeds(self):
        for split in splits.SPLITS:
            seed = splits.seed_for(split, 7)
            if split in ("train", "val"):
                self.assertEqual(stamp_lab.draw_episode(seed, FLAT).seed, seed)
            else:
                with self.assertRaises(stamp_lab.StampConfigError):
                    stamp_lab.draw_episode(seed, FLAT)

    def test_draws(self):
        eps = [stamp_lab.draw_episode(s, FLAT) for s in range(400)]
        self.assertEqual(eps[3], stamp_lab.draw_episode(3, FLAT))
        self.assertEqual(len({e.angle for e in eps}), 400)
        for e in eps:
            self.assertTrue(FLAT.tilt_range[0] <= e.angle <= FLAT.tilt_range[1])
            self.assertAlmostEqual(math.hypot(*e.axis_xy), 1.0)
            self.assertTrue(lab.PRESS_FORCE_MEASURED[0] <= e.band[0] < e.band[1]
                            <= lab.PRESS_FORCE_MEASURED[1])  # fmt: skip
            self.assertTrue(
                splits.DR_ID["object_mass"][0] <= e.mass <= splits.DR_ID["object_mass"][1]
            )
        # the range changes the angle only
        narrow = stamp_lab.draw_episode(3, replace(FLAT, tilt_range=(0.3, 0.4)))
        self.assertEqual((narrow.joint_pos, narrow.axis_xy, narrow.band, narrow.mass),
                         (eps[3].joint_pos, eps[3].axis_xy, eps[3].band, eps[3].mass))  # fmt: skip


class Geometry(unittest.TestCase):
    heading = np.linspace(0, 2 * math.pi, 41)
    axis = np.stack([np.cos(heading), np.sin(heading)], -1)

    def test_the_foot_touches_and_does_not_sink(self):
        for p in (FLAT, ROUND):
            for deg in (0.0, 5.0, 30.0, 60.0):
                angle = np.full(len(self.axis), math.radians(deg))
                pos, quat = stamp_lab.reference(p, self.axis, angle)
                if p.foot == "flat":
                    z = [
                        stamp_lab.rotate(self.axis, angle, c)[:, 2]
                        for c in stamp_lab._flat_corners(p)
                    ]
                    low = np.min(z, 0)
                else:
                    low = (
                        stamp_lab.rotate(self.axis, angle, (0, 0, -p.ball_depth))[:, 2]
                        - p.foot_radius
                    )
                np.testing.assert_allclose(pos[:, 2] + low, 0.0, atol=1e-9)
                # the quaternion is that rotation of the tool-down pose
                for a, q in zip(self.axis, quat):
                    rel = primitives.quat_mul(q, primitives.quat_conj(DOWN))
                    np.testing.assert_allclose(
                        primitives.rotvec_from_quat(rel), [*(a * math.radians(deg)), 0], atol=1e-9)  # fmt: skip

    def test_flat_pivot_and_round_roll_do_not_slip(self):
        eps, angle = 1e-5, 0.4
        n = len(self.axis)
        a = np.concatenate([self.axis, np.zeros((n, 1))], -1)
        for p in (FLAT, ROUND):
            p0, _ = stamp_lab.reference(p, self.axis, np.full(n, angle))
            p1, _ = stamp_lab.reference(p, self.axis, np.full(n, angle + eps))
            if p.foot == "flat":
                z = np.stack([stamp_lab.rotate(self.axis, np.full(n, angle), c)
                              for c in stamp_lab._flat_corners(p)], 1)  # fmt: skip
                contact = p0 + z[np.arange(n), z[..., 2].argmin(1)]
            else:
                contact = p0 + stamp_lab.rotate(self.axis, np.full(n, angle), (0, 0, -p.ball_depth))
                contact[:, 2] -= p.foot_radius
            velocity = (p1 - p0) / eps + np.cross(a, contact - p0)  # of the touching point
            np.testing.assert_allclose(velocity, 0.0, atol=1e-5)

    def test_hand_clearance_falls_with_the_angle(self):
        for p in (FLAT, ROUND):
            c = [stamp_lab.hand_clearance(p, self.axis, np.full(41, math.radians(d))).min()
                 for d in (15, 30, 45, 60)]  # fmt: skip
            self.assertGreater(c[0], 0.02)
            self.assertEqual(c, sorted(c, reverse=True))
            lo, hi = p.tilt_range
            if (lo, hi) != stamp_lab.SWEEP_RANGE:  # a SELECTED range keeps the hand off
                self.assertGreater(
                    stamp_lab.hand_clearance(p, self.axis, np.full(41, hi)).min(), 0.0)  # fmt: skip

    def test_bodies(self):
        for p in (FLAT, ROUND):
            boxes = stamp_lab.stamp_boxes(p)
            (sx, sy, sz), (_, _, cz) = boxes[0]
            self.assertEqual(sy, 0.048)  # across the fingers
            self.assertAlmostEqual(cz - sz / 2, -p.handle_top)
            self.assertAlmostEqual(cz + sz / 2, p.handle_bottom)
        size, centre = stamp_lab.stamp_boxes(FLAT)[-1]
        self.assertAlmostEqual(centre[2] + size[2] / 2, FLAT.length)
        self.assertAlmostEqual(ROUND.ball_depth + ROUND.foot_radius, ROUND.length)


class Rules(unittest.TestCase):
    def table(self, rates, n=100):
        lo = round(math.degrees(stamp_lab.SWEEP_RANGE[0]), 6)
        return [{"from_deg": lo + 5 * i, "to_deg": lo + 5 * i + 5, "episodes": n,
                 "successes": round(r * n), "rate": r} for i, r in enumerate(rates)]  # fmt: skip

    def test_range(self):
        sel = stamp_lab.select_range
        self.assertEqual(sel(self.table([1.0] * 9)), (15.0, 60.0))
        self.assertEqual(sel(self.table([1.0, 0.95, 0.9, 0.89, 1.0, 1, 1, 1, 1])), (15.0, 30.0))
        self.assertIsNone(sel(self.table([1.0, 0.89] + [1.0] * 7)))  # 5 deg wide
        self.assertIsNone(sel(self.table([0.5] + [1.0] * 8)))
        self.assertIsNone(sel(self.table([1.0] * 9, n=39)))
        # ... and a run that small is an error, not "not feasible"
        self.assertEqual(len(stamp_lab.thin_bins(self.table([1.0] * 9, n=39))), 9)
        self.assertEqual(stamp_lab.thin_bins(self.table([0.0] * 9, n=40)), [])

    def test_shape(self):
        wide, narrow = self.table([1.0] * 5 + [0.0] * 4), self.table([1.0] * 3 + [0.0] * 6)
        self.assertEqual(
            stamp_lab.select_shape({"flat": narrow, "round": wide}), ("round", (15.0, 40.0))
        )
        worse = self.table([0.95] * 5 + [0.0] * 4)
        self.assertEqual(stamp_lab.select_shape({"flat": wide, "round": worse})[0], "flat")
        self.assertIsNone(stamp_lab.select_shape({"flat": self.table([0.0] * 9)}))

    def test_bins(self):
        deg = np.array([15.0, 19.99, 20.0, 59.9])
        rows = stamp_lab.bin_table(np.radians(deg), [True, False, True, True])
        self.assertEqual(len(rows), 9)
        self.assertEqual([(r["episodes"], r["successes"]) for r in rows[:2]], [(2, 1), (1, 1)])
        self.assertEqual(rows[-1]["episodes"], 1)

    def test_demos(self):
        good = {m: {"episodes": 100, "successes": 95 if ok else 0, "ever": 95 if ok else 0}
                for m, ok in stamp_lab.MODES.items()}  # fmt: skip
        self.assertEqual(stamp_lab.evaluate_demos(good), [])
        for mode, ok in stamp_lab.MODES.items():
            self.assertTrue(stamp_lab.evaluate_demos({k: v for k, v in good.items() if k != mode}))
            bad = {"successes": 89, "ever": 95} if ok else {"successes": 0, "ever": 1}
            self.assertTrue(stamp_lab.evaluate_demos({**good, mode: {"episodes": 100, **bad}}))

    def test_schedule_fits_the_episode(self):
        for p in (FLAT, ROUND):
            s = stamp_lab.schedule(p, DT)
            self.assertLess(s["total"] * DT, p.episode_s)
            self.assertGreater((s["total"] - s["hold"]) * DT, primitives.TOL["press_hold_s"])


@unittest.skipUnless(WRAPPER.is_file(), "scripts/ is not mounted")
class Wrapper(unittest.TestCase):
    def sh(self, *argv):
        return subprocess.run(
            ["bash", str(WRAPPER), *argv], capture_output=True, text=True, cwd=REPO
        )

    def test_dry_run(self):
        r = self.sh("--dry-run", "--variant", "round", "--seed", "1000", "--num-envs", "64")
        self.assertEqual(r.returncode, 0, r.stderr)
        for part in ("stamp_check.py", "--variant round", "--seed 1000", "--num_envs 64", ":ro"):
            self.assertIn(part, r.stdout)

    def test_refusals(self):
        for argv in (("--seed", "1990000"), ("--seed", "2000000"), ("--seed", "x"),
                     ("--variant", "pen"), ("--phase", "pour"), ("--num-envs", "0"),
                     ("--label", "a/b"), ("--nope",)):  # fmt: skip
            self.assertEqual(self.sh("--dry-run", *argv).returncode, 2, argv)

    def test_make_target(self):
        r = subprocess.run(["make", "-n", "isaaclab.check", "TASK=stamp"],
                           capture_output=True, text=True, cwd=REPO)  # fmt: skip
        self.assertIn("scripts/stamp_check.sh", r.stdout)


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class Torch(unittest.TestCase):
    def test_evaluator_on_tensors(self):
        ev = stamp_lab.StampEvaluator(1, DT, FLAT, record(), like=torch.zeros(1))
        t32 = {k: (torch.as_tensor(v) if isinstance(v, np.ndarray) else v)
               for k, v in state(9.0, GOAL).items()}  # fmt: skip
        t32 = {
            k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v)
            for k, v in t32.items()
        }
        task = [torch.tensor([v]) for v in (1.0, 0.0, GOAL, *BAND)]
        ev.start(stamp_lab.plan(*task, FLAT), torch.tensor(DOWN[None]).float(), torch.tensor([0]))
        for k in range(26):
            self.assertFalse(bool(ev.success()[0]), k)
            ev.update(t32)
        self.assertTrue(bool(ev.success()[0]))
        ev.update({**t32, "gripper_closed": torch.tensor([False])})
        self.assertEqual((bool(ev.success()[0]), bool(ev.ever[0])), (False, True))


@unittest.skipUnless(HAVE_ISAACLAB and HAVE_TORCH, "needs the isaaclab image")
class Scene(unittest.TestCase):
    def test_config(self):
        import stamp_env

        for name in stamp_lab.VARIANTS:
            cfg = stamp_env.make_env_cfg(
                first_seed=5, num_envs=3, variant=name, use_committed_record=False
            )
            self.assertEqual((cfg.scene.object.spawn.variant, cfg.variant), (name, name))
            self.assertEqual((cfg.seed, cfg.first_seed, cfg.scene.num_envs), (5, 5, 3))
            s = cfg.scene.contact_stamp
            self.assertTrue(s.prim_path.endswith("/Stamp"))
            self.assertEqual([x.rsplit("/", 1)[-1] for x in s.filter_prim_paths_expr], ["Surface"])
            self.assertEqual(s.history_length, cfg.decimation)
            for k in ("grip_left", "grip_right"):
                g = getattr(cfg.scene, k)
                self.assertEqual(
                    [x.rsplit("/", 1)[-1] for x in g.filter_prim_paths_expr], ["Stamp"]
                )
                self.assertTrue(g.track_friction_forces)
            self.assertFalse(cfg.scene.lazy_sensor_update)
            self.assertTrue(cfg.scene.surface.spawn.rigid_props.kinematic_enabled)

    def test_the_committed_record_is_required_by_default(self):
        import stamp_env

        old = stamp_lab.RECORD_FILE
        for seed in (2_000_000, 1_999_999):  # calib; the last env would be calib
            with self.assertRaises(stamp_lab.StampConfigError):
                stamp_env.make_env_cfg(first_seed=seed, num_envs=4, use_committed_record=False)
        p = stamp_lab.variant()
        if stamp_lab.committed_record(p, old) is None:
            with self.assertRaises(stamp_lab.ForceNotValidated):
                stamp_env.make_env_cfg(first_seed=0)
        else:
            self.assertTrue(stamp_env.make_env_cfg(first_seed=0).use_committed_record)

    def test_gym_id_has_no_agent(self):
        import gymnasium as gym
        import stamp_env  # noqa: F401

        self.assertEqual(set(gym.spec(stamp_lab.TASK).kwargs), {"env_cfg_entry_point"})


if __name__ == "__main__":
    if REQUIRE_ISAACLAB and not (HAVE_ISAACLAB and HAVE_TORCH):
        print("stamp offline: FAIL — --require-isaaclab but isaaclab / torch is not importable")
        sys.exit(1)
    result = unittest.main(verbosity=0, exit=False).result
    failed = len(result.failures) + len(result.errors)
    for case, _ in result.failures + result.errors:
        print(f"  FAIL {case.id()}")
    skipped = len(result.skipped)
    print(
        f"stamp offline: {failed} failed, {result.testsRun - failed - skipped} passed, {skipped} skipped"
        + ("" if HAVE_ISAACLAB else " (Isaac Lab + torch half needs the image)")
    )
    sys.exit(1 if failed else 0)
