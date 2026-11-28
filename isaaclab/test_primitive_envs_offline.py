"""Offline (no GPU, no Kit) checks of the Synergy primitive envs (transport, tilt).

    python3 isaaclab/test_primitive_envs_offline.py                     # host: numpy half
    isaaclab.sh -p /opt/brainstack-tree/isaaclab/test_primitive_envs_offline.py --require-isaaclab
                                                    # in brainstack-isaaclab on the TREE

Host half (primitive_eval.py + primitive_lab.py, numpy):
  * the vectorised scorer agrees with `synergy.primitives.Transport` / `Tilt` state by
    state: hand-built pass and fail cases (too far, dropped object, open gripper, closed on
    nothing, wrong angle, wrong axis) and a random population
  * both tolerances are pinned at their boundary (2.9 / 3.1 cm, 9.9 / 10.1 deg): changing
    `TOL["transport_pos"]` or `TOL["tilt_angle_deg"]` fails a test, and the scorer has no
    constant of its own
  * the aggregate: an early end is a failure, Wilson CI, only train / val seeds
  * the randomisation stays inside the ID partition (never test_shift's)
  * the hold pose and the tilt range fit the Franka's joint limits
  * the GPU check's verdict logic names each failure
  * scripts/primitive.sh argv (dry run) and the train wrapper's seed / task guard
In-image half (primitive_envs.py, Isaac Lab config classes, no Kit; torch):
  * both gym ids register and resolve; action = relative DLS differential IK at the TCP +
    [0, 1] gripper; never the stock joint-position action
  * the reference rewards are tagged handwritten; PPO = stock lift config + log std only
  * every "primitive_mdp:<name>" string names something primitive_mdp.py defines
  * the scorer on torch tensors, and `rollout()` on a fake env: scored on the last step
    before the time-out, early ends fail, a mid-episode resample raises
"""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import primitive_eval as pe  # noqa: E402
import primitive_lab as lab  # noqa: E402
import primitive_train  # noqa: E402
from synergy import primitives, splits, stats  # noqa: E402

REQUIRE_ISAACLAB = "--require-isaaclab" in sys.argv
if REQUIRE_ISAACLAB:
    sys.argv.remove("--require-isaaclab")
try:
    # not a bare `import isaaclab`: with the tree root on sys.path (for `synergy`) the repo's
    # own isaaclab/ directory imports as an empty namespace package on the host
    import isaaclab.utils.configclass  # noqa: F401

    HAVE_ISAACLAB = True
except ImportError:
    HAVE_ISAACLAB = False
try:
    import torch

    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False
WRAPPER = REPO / "scripts" / "primitive.sh"

# Franka Emika Panda joint position limits (rad), franka_ros / the panda USD.
FRANKA_LIMITS = (
    (-2.8973, 2.8973),
    (-1.7628, 1.7628),
    (-2.8973, 2.8973),
    (-3.0718, -0.0698),
    (-2.8973, 2.8973),
    (-0.0175, 3.7525),
    (-2.8973, 2.8973),
)


# --------------------------------------------------------------------------- #
# Fake states.
# --------------------------------------------------------------------------- #
def state(
    obj_pos=(0.5, 0.0, 0.25),
    ee_offset=(0.0, 0.0, 0.0),
    width=0.048,
    closed=True,
    object_width=0.048,
    obj_quat=(0.0, 0.0, 0.0, 1.0),
) -> primitives.SimState:
    obj = np.array(obj_pos, dtype=float)
    return primitives.SimState(
        t=0.0,
        ee_pos=obj + np.array(ee_offset, dtype=float),
        ee_quat=np.array([0.0, 0.0, 0.0, 1.0]),
        gripper_width=float(width),
        gripper_closed=bool(closed),
        obj_pos=obj,
        obj_quat=np.array(obj_quat, dtype=float),
        obj_lin_vel=np.zeros(3),
        contact_force=np.zeros(3),
        object_width=float(object_width),
    )


def batch(states: list[primitives.SimState]) -> dict:
    return {
        "ee_pos": np.stack([s.ee_pos for s in states]),
        "gripper_width": np.array([s.gripper_width for s in states]),
        "gripper_closed": np.array([s.gripper_closed for s in states]),
        "obj_pos": np.stack([s.obj_pos for s in states]),
        "obj_quat": np.stack([s.obj_quat for s in states]),
        "object_width": np.array([s.object_width for s in states]),
    }


def ref_transport(s: primitives.SimState, target) -> bool:
    c = primitives.Transport(
        dict(zip(("target_x", "target_y", "target_z"), map(float, target), strict=True))
    )
    c.start(s)
    return c.update(s)


def ref_tilt(s: primitives.SimState, ref: primitives.SimState, axis_xy, angle) -> bool:
    c = primitives.Tilt(
        {"axis_x": float(axis_xy[0]), "axis_y": float(axis_xy[1]), "angle": float(angle)}
    )
    c.start(ref)
    return c.update(s)


def tilted(ref_quat, axis, angle_deg: float):
    """`ref_quat` rotated by `angle_deg` about the world `axis` (left-multiplied)."""
    rv = np.asarray(axis, dtype=float) / np.linalg.norm(axis) * math.radians(angle_deg)
    return primitives.quat_mul(primitives.quat_from_rotvec(rv), np.asarray(ref_quat, dtype=float))


REF_QUAT = primitives.quat_from_rotvec(
    np.array([math.pi, 0.0, 0.0])
)  # upside down: how the hand holds it
AXIS = (math.cos(0.7), math.sin(0.7))
AXIS3 = (AXIS[0], AXIS[1], 0.0)
TARGET = np.array([0.45, 0.10, 0.20])
DIRECTION = np.array([1.0, 2.0, -2.0]) / 3.0  # unit


def transport_cases() -> list[tuple[str, primitives.SimState, bool]]:
    """(name, state, expected) around TARGET; `expected` is written down, not computed."""
    at = lambda d: tuple(TARGET + DIRECTION * d)  # noqa: E731
    return [
        ("on the target", state(at(0.0)), True),
        ("2.9 cm off: inside 3 cm", state(at(0.029)), True),
        ("3.1 cm off: outside 3 cm", state(at(0.031)), False),
        ("10 cm off", state(at(0.10)), False),
        ("on the target, gripper open", state(at(0.0), width=0.08, closed=False), False),
        (
            "on the target, commanded open but fingers still at the object",
            state(at(0.0), closed=False),
            False,
        ),
        ("on the target, closed on nothing", state(at(0.0), width=0.002), False),
        ("on the target, fingers wider than the object + 5 mm", state(at(0.0), width=0.054), False),
        ("on the target, fingers at the object + 4 mm", state(at(0.0), width=0.052), True),
        ("on the target, 4.9 cm from the TCP", state(at(0.0), ee_offset=(0.0, 0.0, 0.049)), True),
        ("on the target, 5.1 cm from the TCP", state(at(0.0), ee_offset=(0.0, 0.0, 0.051)), False),
        (
            "DROPPED: object at the target, hand 20 cm above, fingers shut",
            state(at(0.0), ee_offset=(0.0, 0.0, 0.20), width=0.0),
            False,
        ),
        (
            "DROPPED: object on the table under a closed hand at the target",
            state(
                (TARGET[0], TARGET[1], 0.024), ee_offset=(0.0, 0.0, TARGET[2] - 0.024), width=0.0
            ),
            False,
        ),
    ]


def tilt_cases(angle_deg: float = 45.0) -> list[tuple[str, primitives.SimState, bool]]:
    perp = (-AXIS[1], AXIS[0], 0.0)
    q = lambda axis, deg: tuple(tilted(REF_QUAT, axis, deg))  # noqa: E731
    return [
        ("tilted by the angle", state(obj_quat=q(AXIS3, angle_deg)), True),
        ("9.9 deg short: inside 10 deg", state(obj_quat=q(AXIS3, angle_deg - 9.9)), True),
        ("10.1 deg short: outside 10 deg", state(obj_quat=q(AXIS3, angle_deg - 10.1)), False),
        ("9.9 deg over", state(obj_quat=q(AXIS3, angle_deg + 9.9)), True),
        ("10.1 deg over", state(obj_quat=q(AXIS3, angle_deg + 10.1)), False),
        ("not tilted", state(obj_quat=tuple(REF_QUAT)), False),
        ("tilted the other way", state(obj_quat=q(AXIS3, -angle_deg)), False),
        (
            "tilted about the perpendicular horizontal axis",
            state(obj_quat=q(perp, angle_deg)),
            False,
        ),
        ("turned about the vertical", state(obj_quat=q((0.0, 0.0, 1.0), angle_deg)), False),
        (
            "tilted by the angle, gripper open",
            state(obj_quat=q(AXIS3, angle_deg), width=0.08, closed=False),
            False,
        ),
        (
            "tilted by the angle, closed on nothing",
            state(obj_quat=q(AXIS3, angle_deg), width=0.001),
            False,
        ),
        (
            "DROPPED: tilted object 20 cm below a closed hand",
            state(obj_quat=q(AXIS3, angle_deg), ee_offset=(0.0, 0.0, 0.20), width=0.0),
            False,
        ),
    ]


def vec_transport(states, targets) -> list[bool]:
    return [bool(v) for v in pe.transport_success(batch(states), np.asarray(targets, dtype=float))]


def vec_tilt(states, refs, axes, angles) -> list[bool]:
    return [
        bool(v)
        for v in pe.tilt_success(
            batch(states),
            np.stack([r.obj_quat for r in refs]),
            np.asarray(axes, dtype=float),
            np.asarray(angles, dtype=float),
        )
    ]


def random_population(n: int, seed: int = 0):
    """States spread across both sides of every threshold of held / transport / tilt."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        ref_quat = primitives.quat_from_rotvec(rng.normal(size=3))
        heading = rng.uniform(0, 2 * math.pi)
        axis = (math.cos(heading), math.sin(heading))
        angle = rng.uniform(*lab.TILT_ANGLE_RANGE)
        done = angle + math.radians(
            rng.choice([0.0, 8.0, -8.0, 12.0, -12.0, 40.0]) + rng.uniform(-1.5, 1.5)
        )
        quat = primitives.quat_mul(
            primitives.quat_from_rotvec(np.array([axis[0], axis[1], 0.0]) * done), ref_quat
        )
        quat = primitives.quat_mul(
            primitives.quat_from_rotvec(rng.normal(size=3) * 0.05), quat
        )  # off-axis wobble
        d = rng.normal(size=3)
        target = rng.uniform([0.4, -0.25, 0.1], [0.6, 0.25, 0.3])
        obj = target + d / np.linalg.norm(d) * rng.choice(
            [0.0, 0.02, 0.028, 0.032, 0.06]
        ) * rng.uniform(0.97, 1.03)
        e = rng.normal(size=3)
        ee_offset = (
            e / np.linalg.norm(e) * rng.choice([0.0, 0.03, 0.048, 0.052]) * rng.uniform(0.98, 1.02)
        )
        object_width = rng.uniform(0.045, 0.048)
        width = rng.choice(
            [0.0, 0.003, 0.006, object_width, object_width + 0.004, object_width + 0.006, 0.08]
        )
        s = state(obj, ee_offset, width, bool(rng.random() < 0.8), object_width, quat)
        out.append((s, state(obj_quat=ref_quat), target, axis, angle))
    return out


# --------------------------------------------------------------------------- #
# Host half.
# --------------------------------------------------------------------------- #
class TolerancePinTest(unittest.TestCase):
    """PLAN.md 4.3 / DECISIONS.md D9 values. A change here is a logged decision."""

    def test_tolerances_are_the_plan_values(self):
        self.assertEqual(primitives.TOL["transport_pos"], 0.03)
        self.assertEqual(primitives.TOL["tilt_angle_deg"], 10.0)
        self.assertEqual(primitives.HELD_TOL, 0.05)
        self.assertEqual(primitives.MIN_GRASP_WIDTH, 0.005)
        self.assertEqual(primitives.GRASP_WIDTH_SLACK, 0.005)
        self.assertEqual(pe.tolerance("transport"), 0.03)
        self.assertAlmostEqual(pe.tolerance("tilt"), math.radians(10.0), places=12)

    def test_the_scorer_has_no_tolerance_of_its_own(self):
        tree = ast.parse((HERE / "primitive_eval.py").read_text())
        numbers = {
            n.value
            for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, float)
        }
        for forbidden in (0.03, 0.05, 0.005, 10.0):
            self.assertNotIn(
                forbidden,
                numbers,
                f"primitive_eval.py retypes {forbidden}: import it from synergy.primitives",
            )


class TransportScorerTest(unittest.TestCase):
    def test_hand_built_cases_match_their_written_verdicts(self):
        cases = transport_cases()
        got = vec_transport([s for _, s, _ in cases], [TARGET] * len(cases))
        for (name, _, expected), verdict in zip(cases, got, strict=True):
            self.assertEqual(verdict, expected, name)

    def test_hand_built_cases_match_the_reference_checker(self):
        cases = transport_cases()
        got = vec_transport([s for _, s, _ in cases], [TARGET] * len(cases))
        for (name, s, _), verdict in zip(cases, got, strict=True):
            self.assertEqual(verdict, ref_transport(s, TARGET), name)

    def test_random_population_matches_the_reference_checker(self):
        pop = random_population(3000, seed=1)
        got = vec_transport([p[0] for p in pop], [p[2] for p in pop])
        ref = [ref_transport(p[0], p[2]) for p in pop]
        self.assertEqual(got, ref)
        self.assertGreater(sum(ref), 100)  # both verdicts are well represented
        self.assertGreater(len(ref) - sum(ref), 100)

    def test_error_is_the_reference_error(self):
        pop = random_population(200, seed=2)
        err = pe.transport_error(batch([p[0] for p in pop]), np.stack([p[2] for p in pop]))
        for (s, _, target, _, _), e in zip(pop, err, strict=True):
            c = primitives.Transport(
                dict(zip(("target_x", "target_y", "target_z"), map(float, target), strict=True))
            )
            self.assertAlmostEqual(float(e), c.error(s), places=12)

    def test_mutating_the_transport_tolerance_changes_the_boundary_verdicts(self):
        cases = transport_cases()
        states, expected = [s for _, s, _ in cases], [e for _, _, e in cases]
        for mutated in (0.028, 0.032, 0.05, 0.01):
            with mock.patch.dict(primitives.TOL, {"transport_pos": mutated}):
                self.assertNotEqual(vec_transport(states, [TARGET] * len(cases)), expected, mutated)
        self.assertEqual(vec_transport(states, [TARGET] * len(cases)), expected)

    def test_mutating_the_held_tolerance_changes_the_verdicts(self):
        cases = transport_cases()
        states, expected = [s for _, s, _ in cases], [e for _, _, e in cases]
        for name, mutated in (
            ("HELD_TOL", 0.048),
            ("HELD_TOL", 0.06),
            ("GRASP_WIDTH_SLACK", 0.003),
            ("MIN_GRASP_WIDTH", 0.001),
        ):
            with mock.patch.object(primitives, name, mutated):
                self.assertNotEqual(
                    vec_transport(states, [TARGET] * len(cases)), expected, (name, mutated)
                )


class TiltScorerTest(unittest.TestCase):
    ANGLE = math.radians(45.0)

    def _run(self, cases):
        ref = state(obj_quat=tuple(REF_QUAT))
        n = len(cases)
        return vec_tilt([s for _, s, _ in cases], [ref] * n, [AXIS] * n, [self.ANGLE] * n), ref

    def test_hand_built_cases_match_their_written_verdicts(self):
        cases = tilt_cases()
        got, _ = self._run(cases)
        for (name, _, expected), verdict in zip(cases, got, strict=True):
            self.assertEqual(verdict, expected, name)

    def test_hand_built_cases_match_the_reference_checker(self):
        cases = tilt_cases()
        got, ref = self._run(cases)
        for (name, s, _), verdict in zip(cases, got, strict=True):
            self.assertEqual(verdict, ref_tilt(s, ref, AXIS, self.ANGLE), name)

    def test_random_population_matches_the_reference_checker(self):
        pop = random_population(3000, seed=3)
        got = vec_tilt(
            [p[0] for p in pop], [p[1] for p in pop], [p[3] for p in pop], [p[4] for p in pop]
        )
        ref = [ref_tilt(p[0], p[1], p[3], p[4]) for p in pop]
        self.assertEqual(got, ref)
        self.assertGreater(sum(ref), 100)
        self.assertGreater(len(ref) - sum(ref), 100)

    def test_tilt_angle_is_the_reference_angle(self):
        pop = random_population(200, seed=4)
        ang = pe.tilt_angle(
            batch([p[0] for p in pop]),
            np.stack([p[1].obj_quat for p in pop]),
            np.array([p[3] for p in pop]),
        )
        for (s, ref, _, axis, angle), a in zip(pop, ang, strict=True):
            c = primitives.Tilt({"axis_x": axis[0], "axis_y": axis[1], "angle": angle})
            c.start(ref)
            self.assertAlmostEqual(float(a), c.tilt_angle(s), places=10)

    def test_rotvec_takes_the_shortest_rotation_and_survives_identity(self):
        q = np.array(
            [
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, -1.0],
                list(-primitives.quat_from_rotvec(np.array([0.3, -0.2, 0.1]))),
            ]
        )
        rv = pe.rotvec_from_quat(q)
        np.testing.assert_allclose(rv[0], 0.0, atol=1e-12)
        np.testing.assert_allclose(rv[1], 0.0, atol=1e-12)
        np.testing.assert_allclose(rv[2], [0.3, -0.2, 0.1], atol=1e-12)
        self.assertTrue(np.isfinite(rv).all())

    def test_mutating_the_tilt_tolerance_changes_the_boundary_verdicts(self):
        cases = tilt_cases()
        expected = [e for _, _, e in cases]
        for mutated in (9.8, 10.2, 15.0, 5.0):
            with mock.patch.dict(primitives.TOL, {"tilt_angle_deg": mutated}):
                self.assertNotEqual(self._run(cases)[0], expected, mutated)
        self.assertEqual(self._run(cases)[0], expected)

    def test_dispatch_matches_the_named_functions(self):
        cases = tilt_cases()
        b = batch([s for _, s, _ in cases])
        n = len(cases)
        params = np.array([[AXIS[0], AXIS[1], self.ANGLE]] * n)
        ref_quat = np.array([REF_QUAT] * n)
        np.testing.assert_array_equal(
            pe.success("tilt", b, params, ref_quat),
            pe.tilt_success(b, ref_quat, params[:, :2], params[:, 2]),
        )
        tb = batch([s for _, s, _ in transport_cases()])
        targets = np.array([TARGET] * len(transport_cases()))
        np.testing.assert_array_equal(
            pe.success("transport", tb, targets), pe.transport_success(tb, targets)
        )
        with self.assertRaises(KeyError):
            pe.success("press", b, params, ref_quat)


class ProtocolTest(unittest.TestCase):
    def test_an_early_end_is_a_failure_whatever_its_final_state(self):
        s = pe.score(
            "transport",
            [True, True, False, True],
            [True, True, True, True],
            [0.01, 0.02, 0.2, 0.0],
            [False, True, False, False],
            [True, True, False, True],
        )
        self.assertEqual((s["episodes"], s["successes"], s["early_done"]), (4, 2, 1))
        self.assertEqual(s["held_final"], 3)  # of the 3 full-length episodes
        self.assertEqual(s["error_median"], 0.01)  # the early env's error is not in it
        self.assertEqual(s["tolerance"], 0.03)
        self.assertEqual(s["error_unit"], "m")

    def test_wilson_interval_is_the_project_one(self):
        s = pe.score("tilt", [True] * 37 + [False] * 13, [True] * 50, [0.0] * 50, [False] * 50)
        self.assertEqual(tuple(s["wilson95"]), stats.wilson_ci(37, 50))
        self.assertEqual(s["error_unit"], "rad")
        self.assertAlmostEqual(s["tolerance"], math.radians(10.0))
        with self.assertRaises(ValueError):
            pe.score("tilt", [], [], [], [])

    def test_only_train_and_val_seeds_are_scored(self):
        self.assertEqual(pe.VAL_SEED, 1_000_000)
        self.assertEqual(pe.check_seed(pe.VAL_SEED), "val")
        self.assertEqual(pe.check_seed(1_999_999), "val")
        self.assertEqual(pe.check_seed(42), "train")
        for split in ("calib", "test_id", "test_shift", "test_compound"):
            with self.assertRaises(splits.SplitLeakError, msg=split):
                pe.check_seed(splits.seed_for(split, 0))

    def test_tracking_payload_carries_the_run_tags(self):
        summary = {
            "git_commit": "abc",
            "split": "val",
            "seed": 1_000_000,
            "reward": "handwritten",
            "primitive": "tilt",
            "task": lab.TILT_TASK,
            "success_rate": 0.5,
            "successes": 2,
            "episodes": 4,
            "wilson95": [0.1, 0.9],
            "early_done": 1,
            "held_final": 3,
        }
        tags = pe.tracking_payload(summary)["tags"]
        self.assertEqual(
            {k: tags[k] for k in ("git_commit", "split", "seed", "prereg", "reward")},
            {
                "git_commit": "abc",
                "split": "val",
                "seed": "1000000",
                "prereg": "none",
                "reward": "handwritten",
            },
        )
        self.assertEqual(tags["device"], "rtx5090")


class LabTest(unittest.TestCase):
    def test_reference_reward_tag_and_std_type(self):
        self.assertEqual(lab.REWARD_TAG, "handwritten")  # DECISIONS.md D19
        self.assertEqual(lab.PPO_STD_TYPE, "log")  # DECISIONS.md D13

    def test_task_ids(self):
        self.assertEqual(
            lab.TASKS,
            {
                "transport": "Isaac-Synergy-Transport-Franka-v0",
                "tilt": "Isaac-Synergy-Tilt-Franka-v0",
            },
        )
        self.assertEqual(pe.TASKS, lab.TASKS)

    def test_randomisation_stays_in_the_id_partition(self):
        self.assertEqual(lab.dr_ranges_are_id_only(), [])
        self.assertEqual(lab.OBJECT_MASS_RANGE, tuple(splits.DR_ID["object_mass"]))
        self.assertEqual(lab.OBJECT_FRICTION_RANGE, tuple(splits.DR_ID["object_friction"]))
        for scale in splits.DR_ID["object_scale"]:
            self.assertTrue(lab.OBJECT_SCALE_RANGE[0] <= scale <= lab.OBJECT_SCALE_RANGE[1])
        with mock.patch.object(lab, "OBJECT_SCALE_RANGE", (0.6, 0.95)):
            self.assertEqual(len(lab.dr_ranges_are_id_only()), 2)  # both shift instances
        with mock.patch.object(lab, "OBJECT_MASS_RANGE", (0.08, 0.30)):
            self.assertIn("object_mass", lab.dr_ranges_are_id_only()[0])
        with mock.patch.object(lab, "OBJECT_FRICTION_RANGE", (0.5, 1.2)):
            self.assertIn("object_friction", lab.dr_ranges_are_id_only()[0])

    def test_object_fits_the_gripper_and_the_held_definition(self):
        lo, hi = (lab.OBJECT_BASE_EDGE * s for s in lab.OBJECT_SCALE_RANGE)
        self.assertGreater(lo, primitives.MIN_GRASP_WIDTH)
        self.assertLess(hi + 2 * lab.FINGER_CLEARANCE, 2 * lab.FINGER_OPEN)
        # at the reset the fingers are within the held definition's slack of the object
        self.assertLess(2 * lab.FINGER_CLEARANCE, primitives.GRASP_WIDTH_SLACK)
        self.assertLess(math.hypot(lab.INHAND_NOISE, lab.INHAND_NOISE), primitives.HELD_TOL)
        self.assertEqual(lab.RELEASE_DISTANCE, 2 * primitives.HELD_TOL)

    def test_hold_pose_is_inside_the_franka_limits_with_room_to_tilt(self):
        self.assertEqual(len(lab.HOLD_JOINT_POS), 7)
        for q, (lo, hi) in zip(lab.HOLD_JOINT_POS, FRANKA_LIMITS, strict=True):
            self.assertGreater(q - lab.JOINT_NOISE, lo)
            self.assertLess(q + lab.JOINT_NOISE, hi)
        # joint 6 (the wrist pitch) is what a tilt of the downward tool runs into
        q6, (lo, hi) = lab.HOLD_JOINT_POS[5], FRANKA_LIMITS[5]
        self.assertGreater(min(hi - q6, q6 - lo) - lab.JOINT_NOISE, lab.TILT_ANGLE_RANGE[1])

    def test_parameter_ranges(self):
        self.assertEqual(lab.TILT_ANGLE_RANGE, (math.radians(30.0), math.radians(60.0)))
        self.assertGreater(lab.TILT_ANGLE_RANGE[0], pe.tolerance("tilt"))  # not solved at the start
        self.assertGreater(lab.TRANSPORT_MIN_DISTANCE, pe.tolerance("transport"))
        (x, y, z) = lab.TRANSPORT_RANGES
        self.assertTrue(x[0] < x[1] and y[0] < y[1] and 0.0 < z[0] < z[1])
        self.assertLess(z[0] - lab.OBJECT_BASE_EDGE, z[0])

    def test_action_contract(self):
        self.assertEqual(lab.ACTION_DIM, 7)
        self.assertEqual(len(lab.ARM_ACTION_SCALE), 6)
        self.assertEqual(len(lab.ARM_MAX_DELTA), 6)
        for s, m in zip(lab.ARM_ACTION_SCALE, lab.ARM_MAX_DELTA, strict=True):
            self.assertTrue(0 < s <= m)
        self.assertEqual(lab.GRIPPER_CLOSED_ABOVE, 0.5)


def good_check(**over) -> dict:
    s = {
        "device": "cuda:0",
        "num_envs": 4096,
        "action_dim": 7,
        "arm_action": [
            "TcpDeltaPoseAction",
            "TcpDifferentialIKAction",
            "DifferentialInverseKinematicsAction",
        ],
        "ik_relative": True,
        "gripper_action": "GripperCommandAction",
        "reward_tag": "handwritten",
        "finite": True,
        "held_at_reset": 4096,
        "held_after_hold": 4050,
        "param_std": [0.05, 0.1, 0.05],
        "param_unique": 4096,
        "size_std": [0.0009, 0.0009, 0.0009],
        "start_std": [0.03, 0.04, 0.03],
        "mass_std": 0.03,
        "friction_std": 0.1,
        "scripted_successes": 4000,
        "release_successes": 0,
        "ref_pos_err_max": 0.0,
        "ref_rot_err_max": 0.0,
        "success_at_reset": 0,
    }
    s.update(over)
    return s


class CheckVerdictTest(unittest.TestCase):
    def test_a_good_run_passes(self):
        self.assertEqual(lab.evaluate_check(good_check()), [])

    def test_the_95_percent_bar(self):
        self.assertEqual(lab.evaluate_check(good_check(held_at_reset=3892)), [])  # 0.9502
        self.assertIn(
            "held_at_reset", lab.evaluate_check(good_check(held_at_reset=3891))[0]
        )  # 0.94995
        self.assertIn("held_after_hold", lab.evaluate_check(good_check(held_after_hold=3000))[0])
        self.assertTrue(lab.evaluate_check(good_check(held_after_hold=None)))

    def test_each_failure_is_named(self):
        for over, word in (
            ({"device": "cpu"}, "not a GPU"),
            ({"action_dim": 8}, "action dim"),
            ({"arm_action": ["JointPositionAction"]}, "differential-IK"),
            ({"ik_relative": False}, "relative"),
            ({"gripper_action": "BinaryJointPositionAction"}, "gripper"),
            ({"reward_tag": "eureka"}, "reward tag"),
            ({"finite": False}, "non-finite"),
            ({"param_std": [0.05, 0.0, 0.05]}, "param_std"),
            ({"size_std": [0.0, 0.0, 0.0]}, "size_std"),
            ({"start_std": None}, "start_std"),
            ({"mass_std": 0.0}, "mass_std"),
            ({"friction_std": None}, "friction_std"),
            ({"param_unique": 3}, "distinct"),
            ({"scripted_successes": 100}, "scripted"),
            ({"release_successes": 500}, "dropped object"),
            ({"ref_pos_err_max": 0.3}, "reference"),
            ({"ref_rot_err_max": 3.1}, "reference"),
            ({"ref_rot_err_max": None}, "reference"),
            ({"success_at_reset": 7}, "already true"),
            ({"num_envs": 0}, "no envs"),
        ):
            problems = lab.evaluate_check(good_check(**over))
            self.assertTrue(any(word in p for p in problems), (over, problems))


class TrainGuardTest(unittest.TestCase):
    def test_task_and_seed_guard(self):
        ok = ["--task", lab.TILT_TASK, "--headless"]
        self.assertIsNone(primitive_train.check_argv(ok))
        self.assertIsNone(primitive_train.check_argv(ok + ["--seed", "7"]))
        self.assertIsNone(
            primitive_train.check_argv([f"--task={lab.TRANSPORT_TASK}", "--seed=999999"])
        )
        self.assertIn("--task", primitive_train.check_argv(["--task", "Isaac-Lift-Cube-Franka-v0"]))
        self.assertIn("--task", primitive_train.check_argv([]))
        self.assertIn("'val'", primitive_train.check_argv(ok + ["--seed", "1000000"]))
        self.assertIn("'test_id'", primitive_train.check_argv(ok + ["--seed=3000000"]))
        self.assertIn("no split", primitive_train.check_argv(ok + ["--seed", "-1"]))


@unittest.skipUnless(WRAPPER.is_file(), "scripts/ is not mounted here (the host half runs these)")
class WrapperTest(unittest.TestCase):
    def run_wrapper(self, *argv):
        return subprocess.run(
            ["bash", str(WRAPPER), *argv, "--dry-run"],
            capture_output=True,
            text=True,
            timeout=60,
            cwd=REPO,
            env={
                "PATH": "/usr/bin:/bin",
                "NAS_CHECKPOINTS": "/nas/ckpt",
                "ISAACLAB_IMAGE": "brainstack-isaaclab:test",
            },
        )

    def test_check_runs_the_tree_script_with_the_three_mounts(self):
        r = self.run_wrapper("check", "--primitive", "transport", "--label", "smoke")
        self.assertEqual(r.returncode, 0, r.stderr)
        out = r.stdout
        for needle in (
            "/opt/brainstack-tree/isaaclab/primitive_check.py",
            "--task Isaac-Synergy-Transport-Franka-v0",
            "--num_envs 4096",
            "--seed 0",
            "--hold-steps 50",
            "--gpus all",
            ":/opt/brainstack-tree/isaaclab:ro",
            ":/opt/brainstack-tree/isaac:ro",
            ":/opt/brainstack-tree/synergy:ro",
            "/nas/ckpt:/checkpoints",
            "--out /checkpoints/isaaclab/primitives/check/transport_smoke_seed0.json",
            "brainstack-isaaclab:test",
        ):
            self.assertIn(needle, out)

    def test_eval_defaults_to_the_val_seed_block(self):
        r = self.run_wrapper(
            "eval", "--primitive", "tilt", "--checkpoint", "/checkpoints/x/model_9.pt"
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        for needle in (
            "primitive_eval.py",
            "--task Isaac-Synergy-Tilt-Franka-v0",
            "--seed 1000000",
            "--episodes 4096",
            "--reward handwritten",
            "--out /checkpoints/x/eval_model_9_seed1000000_n4096.json",
        ):
            self.assertIn(needle, r.stdout)

    def test_train_passes_train_py_arguments_through(self):
        r = self.run_wrapper(
            "train",
            "--primitive",
            "tilt",
            "--num-envs",
            "64",
            "--max_iterations",
            "2",
            "--seed",
            "7",
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        for needle in (
            "primitive_train.py",
            "--task Isaac-Synergy-Tilt-Franka-v0 --headless",
            "--num_envs 64",
            "--max_iterations 2",
            "--seed 7",
            "reward=handwritten",
        ):
            self.assertIn(needle, r.stdout)

    def test_usage_errors_exit_2(self):
        for argv in (
            ("check",),
            ("check", "--primitive", "press"),
            ("bogus", "--primitive", "tilt"),
            ("eval", "--primitive", "tilt", "--checkpoint", "model.pt"),
            (
                "eval",
                "--primitive",
                "tilt",
                "--checkpoint",
                "/checkpoints/m.pt",
                "--seed",
                "3000000",
            ),
            ("check", "--primitive", "tilt", "--seed", "4000000"),
            ("check", "--primitive", "tilt", "--seed", "2000000"),
            ("check", "--primitive", "tilt", "--num-envs", "0"),
            ("check", "--primitive", "tilt", "--checkpoint", "/checkpoints/m.pt"),
        ):
            r = self.run_wrapper(*argv)
            self.assertEqual(r.returncode, 2, (argv, r.stdout, r.stderr))


# --------------------------------------------------------------------------- #
# scripts/primitive_track.py: one finished train + val-eval pair -> one MLflow run.
# --------------------------------------------------------------------------- #
CKPT = (
    "/checkpoints/isaaclab/runs/logs/rsl_rl/synergy_tilt_franka/2026-11-29_10-00-00/model_1499.pt"
)


def fake_train_log(iterations=1500, last=None, ok=True, primitive="tilt"):
    last = iterations - 1 if last is None else last
    lines = [
        f"  Learning iteration {last}/{iterations}  ",
        f"                            Total steps: {4096 * 24 * (last + 1)} ",
        "                            Mean reward: 51.25",
        "                    Mean episode length: 250.00",
        "                        Mean action std: 0.31",
        "              Metrics/primitive/success: 0.9900",
        "Training time: 1400.50 seconds",
        f"PRIMITIVE_TRAIN_CKPT: {CKPT}",
    ]
    if ok:
        lines.append("PRIMITIVE_TRAIN_OK")
    lines += [
        "PRIMITIVE_WALL_S: 1500",
        f"PRIMITIVE_RUN: mode=train primitive={primitive} commit=abc123def456 "
        "args=--num_envs 4096 --max_iterations 1500 --seed 42",
    ]
    return "\n".join(lines) + "\n"


def fake_eval_log(checkpoint=CKPT, split="val", reward="handwritten", seed=1000000, ok=True):
    summary = {
        "checkpoint": checkpoint, "primitive": "tilt", "split": split, "reward": reward,
        "seed": seed, "episodes": 4096, "successes": 3000, "success_rate": 3000 / 4096,
        "wilson95": [0.7186, 0.7458], "early_done": 5, "held_final": 4000, "ever_success": 3500,
        "error_median": 0.05, "error_unit": "rad", "tolerance": 0.0873, "scored_at_step": 249,
        "task": "Isaac-Synergy-Tilt-Franka-v0", "git_commit": "abc123def456",
    }  # fmt: skip
    lines = [
        "PRIMITIVE_EVAL_SUMMARY: " + json.dumps(summary),
        "PRIMITIVE_EVAL_TRACKING: " + json.dumps(pe.tracking_payload(summary)),
    ]
    if ok:
        lines.append("PRIMITIVE_EVAL_OK: 3000/4096 = 0.732")
    lines += [
        "PRIMITIVE_WALL_S: 300",
        "PRIMITIVE_RUN: mode=eval primitive=tilt commit=abc123def456 args=",
    ]
    return "\n".join(lines) + "\n"


@unittest.skipUnless((REPO / "scripts/primitive_track.py").is_file(), "needs scripts/ (host half)")
class TrackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(REPO / "scripts"))
        import primitive_track

        cls.pt = primitive_track

    def argv(self, train=None, ev=None, primitive="tilt"):
        pt = self.pt
        return pt.track_argv(
            primitive,
            pt.read_train(train or fake_train_log()),
            pt.read_eval(ev or fake_eval_log()),
            "t_x",
            "/local/store",
        )

    def test_one_run_with_the_brief_tags_and_the_budget(self):
        argv = self.argv()
        joined = " ".join(argv)
        self.assertIn("--experiment synergy/w1/franka-tilt-ref", joined)
        self.assertIn("--run-name ref-ppo-seed42-t_x", joined)
        for tag in (
            "git_commit=abc123def456", "seed=42", "eval_seed=1000000", "split=val",
            "prereg=none", "reward=handwritten", "primitive=tilt", "device=rtx5090", "task_id=t_x",
        ):  # fmt: skip
            self.assertIn(f"--tag {tag}", joined)
        for metric in (
            "env_steps=147456000", "iterations=1500", "train_wall_s=1500", "eval_wall_s=300",
            "gpu_hours=0.5", "successes=3000", "episodes=4096", "wilson95_lo=0.7186",
            "wilson95_hi=0.7458", "final_action_std=0.31",
        ):  # fmt: skip
            self.assertIn(f"--metric {metric}", joined)
        self.assertIn("--param num_envs=4096", joined)
        self.assertIn("--param checkpoint_store=/local/store", joined)
        artifacts = [argv[i + 1] for i, a in enumerate(argv) if a == "--artifact"]
        self.assertEqual(
            artifacts,
            [
                CKPT.replace("model_1499.pt", "eval_model_1499_seed1000000_n4096.json"),
                CKPT,
                CKPT.replace("model_1499.pt", "params/agent.yaml"),
                CKPT.replace("model_1499.pt", "params/env.yaml"),
            ],
        )

    def test_a_low_score_is_logged_as_it_is(self):
        joined = " ".join(self.argv())
        self.assertIn(f"--metric success_rate={3000 / 4096}", joined)
        self.assertIn("--status finished", joined)

    def test_refuses_what_is_not_one_finished_val_run(self):
        pt = self.pt
        with self.assertRaises(pt.LogError):
            pt.read_train(fake_train_log(ok=False))
        with self.assertRaises(pt.LogError):  # stopped early: a partial run is not a result
            pt.read_train(fake_train_log(last=700))
        with self.assertRaises(pt.LogError):
            pt.read_eval(fake_eval_log(ok=False))
        with self.assertRaises(pt.LogError):
            pt.read_train(fake_eval_log())
        for bad in (
            {"ev": fake_eval_log(checkpoint=CKPT.replace("1499", "99"))},
            {"ev": fake_eval_log(split="train", seed=5)},
            {"ev": fake_eval_log(reward="eureka:0123456789ab")},
            {"train": fake_train_log(primitive="transport")},
            {"primitive": "transport"},
        ):
            with self.assertRaises(pt.LogError, msg=str(bad)[:80]):
                self.argv(**bad)

    def test_cli_prints_or_exits_2(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            train, ev = Path(tmp) / "train.log", Path(tmp) / "eval.log"
            train.write_text(fake_train_log())
            ev.write_text(fake_eval_log())
            cmd = [sys.executable, str(REPO / "scripts/primitive_track.py"), "--primitive", "tilt",
                   "--train-log", str(train), "--eval-log", str(ev), "--print"]  # fmt: skip
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("synergy/w1/franka-tilt-ref", json.loads(r.stdout))
            train.write_text(fake_train_log(ok=False))
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 2)
            self.assertIn("refused", r.stderr)

    def test_wrapper_stamps_wall_clock_and_run_identity(self):
        text = WRAPPER.read_text()
        self.assertIn('echo "PRIMITIVE_WALL_S: ', text)
        self.assertIn(
            'echo "PRIMITIVE_RUN: mode=$mode primitive=$PRIMITIVE commit=$commit args=', text
        )


# --------------------------------------------------------------------------- #
# torch half (in the image; on the host only if torch is installed).
# --------------------------------------------------------------------------- #
@unittest.skipUnless(HAVE_TORCH, "needs torch (the in-image half runs these)")
class TorchScorerTest(unittest.TestCase):
    @staticmethod
    def tensors(b: dict) -> dict:
        return {
            k: torch.as_tensor(v) if v.dtype == bool else torch.as_tensor(v, dtype=torch.float32)
            for k, v in b.items()
        }

    def test_hand_built_cases_on_float32_tensors(self):
        cases = transport_cases()
        got = pe.transport_success(
            self.tensors(batch([s for _, s, _ in cases])),
            torch.tensor(np.array([TARGET] * len(cases)), dtype=torch.float32),
        )
        self.assertEqual(got.dtype, torch.bool)
        self.assertEqual(got.tolist(), [e for _, _, e in cases])
        cases = tilt_cases()
        n = len(cases)
        got = pe.tilt_success(
            self.tensors(batch([s for _, s, _ in cases])),
            torch.tensor(np.array([REF_QUAT] * n), dtype=torch.float32),
            torch.tensor([AXIS] * n, dtype=torch.float32),
            torch.full((n,), math.radians(45.0)),
        )
        self.assertEqual(got.tolist(), [e for _, _, e in cases])

    def test_random_population_matches_the_reference_checker(self):
        pop = random_population(3000, seed=5)
        b = self.tensors(batch([p[0] for p in pop]))
        f32 = lambda x: torch.tensor(np.array(x), dtype=torch.float32)  # noqa: E731
        got_tr = pe.transport_success(b, f32([p[2] for p in pop])).tolist()
        got_ti = pe.tilt_success(
            b, f32([p[1].obj_quat for p in pop]), f32([p[3] for p in pop]), f32([p[4] for p in pop])
        ).tolist()
        # float32 vs the float64 reference: a state within 1e-4 of a threshold may round either way
        err_tr = pe.transport_error(batch([p[0] for p in pop]), np.stack([p[2] for p in pop]))
        err_ti = pe.tilt_error(
            batch([p[0] for p in pop]),
            np.stack([p[1].obj_quat for p in pop]),
            np.array([p[3] for p in pop]),
            np.array([p[4] for p in pop]),
        )
        clear = 0
        for i, p in enumerate(pop):
            s = p[0]
            dist = float(np.linalg.norm(s.obj_pos - s.ee_pos))
            margins = [
                abs(dist - primitives.HELD_TOL),
                abs(s.gripper_width - primitives.MIN_GRASP_WIDTH),
                abs(s.gripper_width - s.object_width - primitives.GRASP_WIDTH_SLACK),
            ]
            if min(margins) < 1e-4:
                continue
            if abs(float(err_tr[i]) - pe.tolerance("transport")) > 1e-4:
                self.assertEqual(got_tr[i], ref_transport(s, p[2]), i)
            if abs(float(err_ti[i]) - pe.tolerance("tilt")) > 1e-4:
                self.assertEqual(got_ti[i], ref_tilt(s, p[1], p[3], p[4]), i)
            clear += 1
        self.assertGreater(clear, 2000)


class _FakeTerm:
    def __init__(self, primitive: str, n: int):
        self.command = (
            torch.tensor([[0.45, 0.10, 0.20]] * n)
            if primitive == "transport"
            else torch.tensor([[AXIS[0], AXIS[1], math.radians(45.0)]] * n)
        )
        self.target_w = self.command.clone()
        self.ref_obj_quat_w = torch.tensor(np.array([REF_QUAT] * n), dtype=torch.float32)


class _FakeEnv:
    """4 envs, a 6-step horizon. Env 0 reaches the target at step 3 and stays; env 1 reaches
    it and LEAVES on the last scored step; env 2 never moves; env 3 is on the target but its
    episode ends early at step 2 (auto-reset)."""

    num_envs = 4
    max_episode_length = 6
    device = "cpu"

    def __init__(self):
        self.t = 0
        self.term = _FakeTerm("transport", 4)
        self.command_manager = mock.Mock()
        self.command_manager.get_term = lambda name: self.term
        self.episode_length_buf = torch.zeros(4, dtype=torch.long)
        self.resample_at = None

    def step(self):
        self.t += 1
        self.episode_length_buf += 1
        if self.resample_at == self.t:
            self.term.command = self.term.command + torch.tensor(
                [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
            )
        return torch.tensor([False, False, False, self.t == 2])

    def state(self, _uenv=None) -> dict:
        far = torch.tensor([0.3, 0.3, 0.0])
        target = torch.tensor([0.45, 0.10, 0.20])
        obj = torch.stack(
            [
                target if self.t >= 3 else target + far,
                target if 3 <= self.t < 5 else target + far,
                target + far,
                target,
            ]
        )
        return {
            "ee_pos": obj.clone(),
            "gripper_width": torch.full((4,), 0.048),
            "gripper_closed": torch.ones(4, dtype=torch.bool),
            "obj_pos": obj,
            "obj_quat": self.term.ref_obj_quat_w.clone(),
            "object_width": torch.full((4,), 0.048),
        }


@unittest.skipUnless(HAVE_TORCH, "needs torch (the in-image half runs these)")
class RolloutTest(unittest.TestCase):
    def test_scored_on_the_last_step_before_the_timeout(self):
        env = _FakeEnv()
        result = pe.rollout(env, "transport", env.step, env.state)
        self.assertEqual(env.t, 5)  # horizon - 1 steps, no time-out reset
        self.assertEqual(result["success"].tolist(), [True, False, False, False])
        # env 1 passed through; env 3 held the target for one step before its early end
        self.assertEqual(result["ever"].tolist(), [True, True, False, True])
        self.assertEqual(result["early"].tolist(), [False, False, False, True])
        self.assertEqual(
            result["held"].tolist(), [True, True, True, False]
        )  # an early end holds nothing
        s = pe.summarise("transport", result)
        self.assertEqual(
            (s["episodes"], s["successes"], s["early_done"], s["ever_success"]), (4, 1, 1, 3)
        )
        self.assertEqual((s["horizon_steps"], s["scored_at_step"]), (6, 5))
        self.assertEqual(tuple(s["wilson95"]), stats.wilson_ci(1, 4))

    def test_a_mid_episode_resample_raises(self):
        env = _FakeEnv()
        env.resample_at = 4
        with self.assertRaisesRegex(RuntimeError, "resampled mid-episode"):
            pe.rollout(env, "transport", env.step, env.state)

    def test_rollout_must_start_at_a_reset(self):
        env = _FakeEnv()
        env.episode_length_buf += 3
        with self.assertRaisesRegex(RuntimeError, "right after a reset"):
            pe.rollout(env, "transport", env.step, env.state)


# --------------------------------------------------------------------------- #
# In-image half: the real Isaac Lab config classes (no Kit).
# --------------------------------------------------------------------------- #
@unittest.skipUnless(HAVE_ISAACLAB, "needs Isaac Lab (brainstack-isaaclab)")
class EnvCfgTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import primitive_envs

        cls.envs = primitive_envs
        cls.cfgs = {p: primitive_envs.ENV_CFGS[p]() for p in pe.PRIMITIVES}

    def test_gym_ids_register_and_resolve(self):
        import gymnasium as gym

        from isaaclab_tasks.utils import resolve_task_config

        for primitive, task in lab.TASKS.items():
            self.assertIn(task, gym.registry)
            env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point")
            self.assertIsInstance(env_cfg, self.envs.ENV_CFGS[primitive])
            self.assertIsInstance(agent_cfg, self.envs.AGENT_CFGS[primitive])
            self.assertEqual(env_cfg.primitive, primitive)

    def test_action_is_the_task_space_delta_pose_plus_gripper(self):
        from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg

        for cfg in self.cfgs.values():
            arm, grip = cfg.actions.arm_action, cfg.actions.gripper_action
            self.assertIsInstance(arm, DifferentialInverseKinematicsActionCfg)
            self.assertEqual(arm.class_type, "primitive_mdp:TcpDeltaPoseAction")
            self.assertEqual(arm.controller.command_type, "pose")
            self.assertTrue(arm.controller.use_relative_mode)
            self.assertEqual(arm.controller.ik_method, "dls")
            self.assertEqual(tuple(arm.scale), lab.ARM_ACTION_SCALE)
            self.assertEqual(tuple(arm.max_delta), lab.ARM_MAX_DELTA)
            self.assertEqual(arm.body_name, "panda_hand")
            self.assertEqual(tuple(arm.body_offset.pos), lab.TCP_OFFSET)
            self.assertEqual(arm.joint_names, ["panda_joint.*"])
            self.assertEqual(grip.class_type, "primitive_mdp:GripperCommandAction")
            self.assertEqual(
                (grip.scale, grip.offset), (-lab.FINGER_OPEN, lab.FINGER_OPEN)
            )  # 0 open, 1 closed
            self.assertFalse(grip.use_default_offset)
            self.assertIsNone(grip.clip)  # the term clips the COMMAND to [0, 1]
            self.assertEqual(grip.joint_names, ["panda_finger_joint.*"])
            self.assertEqual(sorted(vars(cfg.actions)), ["arm_action", "gripper_action"])
            # one TCP for the IK, the sensor and the scorer
            self.assertEqual(tuple(cfg.scene.ee_frame.target_frames[0].offset.pos), lab.TCP_OFFSET)

    def test_reference_reward_is_tagged_handwritten(self):
        for primitive, cfg in self.cfgs.items():
            self.assertEqual(cfg.reward_tag, "handwritten")
            self.assertIn("reward=handwritten", type(cfg.rewards).__doc__)
            self.assertIn("never Eureka or H3 evidence", type(cfg.rewards).__doc__)
            terms = {k: v for k, v in vars(cfg.rewards).items() if hasattr(v, "weight")}
            self.assertLessEqual(len(terms), 8, primitive)  # short
            for name in ("holding", "post_condition"):
                self.assertGreater(terms[name].weight, 0)
        self.assertNotIn("off_axis", vars(self.cfgs["transport"].rewards))
        self.assertLess(self.cfgs["tilt"].rewards.off_axis.weight, 0)

    def test_each_env_has_its_own_command_only(self):
        tr, ti = self.cfgs["transport"].commands.primitive, self.cfgs["tilt"].commands.primitive
        self.assertEqual(tr.class_type, "primitive_mdp:TransportCommand")
        self.assertEqual(ti.class_type, "primitive_mdp:TiltCommand")
        self.assertEqual(tuple(map(tuple, tr.ranges)), tuple(map(tuple, lab.TRANSPORT_RANGES)))
        self.assertEqual(tuple(ti.angle_range), lab.TILT_ANGLE_RANGE)
        for cfg in self.cfgs.values():
            # never transport+tilt together (a held-out pair): exactly one command term
            self.assertEqual(
                [k for k in vars(cfg.commands) if not k.startswith("_")], ["primitive"]
            )
            self.assertGreater(
                cfg.commands.primitive.resampling_time_range[0], 100 * cfg.episode_length_s
            )
            self.assertEqual(cfg.observations.policy.command.params, {"command_name": "primitive"})

    def test_reset_and_randomisation(self):
        for cfg in self.cfgs.values():
            ev = cfg.events
            self.assertEqual(ev.reset_held_object.func, "primitive_mdp:reset_held_object")
            self.assertEqual(ev.reset_held_object.mode, "reset")
            order = [k for k in vars(ev) if not k.startswith("_")]
            self.assertLess(order.index("reset_all"), order.index("reset_held_object"))
            self.assertEqual(ev.object_scale.mode, "prestartup")
            self.assertEqual(
                ev.object_scale.params["scale_range"], {a: lab.OBJECT_SCALE_RANGE for a in "xyz"}
            )  # independent axes = shape
            self.assertEqual(
                ev.object_mass.params["mass_distribution_params"], lab.OBJECT_MASS_RANGE
            )
            self.assertEqual(ev.object_mass.params["operation"], "abs")
            self.assertEqual(
                ev.object_friction.params["static_friction_range"], lab.OBJECT_FRICTION_RANGE
            )
            self.assertFalse(cfg.scene.replicate_physics)
            self.assertIsNone(cfg.curriculum)
            self.assertEqual(cfg.episode_length_s, lab.EPISODE_S)
            self.assertEqual(
                cfg.terminations.object_released.params, {"max_distance": lab.RELEASE_DISTANCE}
            )
            self.assertTrue(cfg.terminations.time_out.time_out)

    def test_ppo_is_the_stock_lift_config_with_log_std_only(self):
        from isaaclab_tasks.manager_based.manipulation.lift.config.franka.agents.rsl_rl_ppo_cfg import (
            LiftCubePPORunnerCfg,
        )

        stock = LiftCubePPORunnerCfg().to_dict()
        self.assertEqual(stock["actor"]["distribution_cfg"]["std_type"], "scalar")
        for primitive, cls in self.envs.AGENT_CFGS.items():
            mine = cls().to_dict()
            self.assertEqual(mine["actor"]["distribution_cfg"]["std_type"], "log")
            self.assertEqual(mine["experiment_name"], f"synergy_{primitive}_franka")
            mine["actor"]["distribution_cfg"]["std_type"] = "scalar"
            mine["experiment_name"] = stock["experiment_name"]
            self.assertEqual(mine, stock)

    def test_every_mdp_string_names_something_primitive_mdp_defines(self):
        tree = ast.parse((HERE / "primitive_mdp.py").read_text())
        defined = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        used = set()

        def walk(obj, depth=0):
            if isinstance(obj, str):
                if obj.startswith("primitive_mdp:"):
                    used.add(obj.split(":", 1)[1])
            elif isinstance(obj, dict):
                for v in obj.values():
                    walk(v, depth + 1)
            elif isinstance(obj, (list, tuple)):
                for v in obj:
                    walk(v, depth + 1)
            elif hasattr(obj, "__dict__") and depth < 8:
                walk(vars(obj), depth + 1)

        for cfg in self.cfgs.values():
            for part in (
                cfg.actions,
                cfg.commands,
                cfg.observations,
                cfg.events,
                cfg.rewards,
                cfg.terminations,
            ):
                walk(part)
        self.assertGreaterEqual(len(used), 12)
        self.assertEqual(used - defined, set())


if __name__ == "__main__":
    if REQUIRE_ISAACLAB and not (HAVE_ISAACLAB and HAVE_TORCH):
        print("primitive offline: FAIL — --require-isaaclab but isaaclab / torch is not importable")
        sys.exit(1)
    result = unittest.main(verbosity=0, exit=False).result
    failed = len(result.failures) + len(result.errors)
    for case, _ in result.failures + result.errors:
        print(f"  FAIL {case.id()}")
    skipped = len(result.skipped)
    print(
        f"primitive offline: {failed} failed, {result.testsRun - failed - skipped} passed, {skipped} skipped"
        + ("" if HAVE_ISAACLAB else " (Isaac Lab + torch half needs the image)")
    )
    sys.exit(1 if failed else 0)
