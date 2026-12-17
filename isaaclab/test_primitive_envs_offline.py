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
  * verdict lists are compared as arrays (mismatch count), so a broken `held` FAILS at once
    instead of stalling in unittest's list diff
  * the opt-in off-axis diagnostic on known trajectories: rotation from the start (world
    frame, not the object's), off-axis tilt, displacement, units, an early end followed by
    another episode's state, non-finite values; the per-episode file reproduces the summary;
    without the flag the summary keys, tags, metrics and wrapper argv are the pinned ones
  * the checkpoint's full sha256 is checked before anything is loaded (README row parser,
    mismatch, missing file); a plain eval without --checkpoint-sha256 is not hash-checked
  * `run_eval` (everything `_run` does once the env and the policy exist) on a fake env, flag
    off and on: the default summary's exact keys, no diagnostic file or line without the flag,
    start-pose copies, the PROCESSED arm action, the observer reaching the rollout
  * the randomisation stays inside the ID partition (never test_shift's)
  * the hold pose and the tilt range fit the Franka's joint limits
  * the GPU check's verdict logic names each failure
  * scripts/primitive.sh argv (dry run) and the train wrapper's seed / task guard
  * the hold-still baseline (no checkpoint, zero arm action, gripper closed): one policy per
    evaluation, no hash, its tags, its tracking; the v2 hand-written reward terms
    (primitive_reward_v2.py) on a fake env: zero at the start pose, tanh scale, the weighted
    size and sign; `--reward` at training; the v2 teacher's experiment and README table
  * the v2 pass limits (primitive_limits.py, D33): each limit at and just above its value,
    the success bound with early ends and non-finite episodes counted, the protocol's run
    only, the hold-still baseline against half of each limit, the CLI's exit codes
In-image half (primitive_envs.py, Isaac Lab config classes, no Kit; torch):
  * both gym ids register and resolve; action = relative DLS differential IK at the TCP +
    [0, 1] gripper; never the stock joint-position action
  * the reference rewards are tagged handwritten; PPO = stock lift config + log std only
  * `select_reward("handwritten-v2")` = the reference reward plus ONE term, nothing else
    differs (actions, observations, events, terminations, commands, scene)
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
import tempfile
import types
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


def assert_same_verdicts(case: unittest.TestCase, got, ref, what: str = "") -> None:
    """Two verdict lists are equal. Compared as arrays: `assertEqual` on two long lists that
    differ in many places spends minutes in `difflib` building its message (t_b83b17fe)."""
    got, ref = np.asarray(got, dtype=bool), np.asarray(ref, dtype=bool)
    case.assertEqual(got.shape, ref.shape, what)
    if not np.array_equal(got, ref):
        wrong = np.flatnonzero(got != ref)
        case.fail(
            f"{what + ': ' if what else ''}{wrong.size} of {ref.size} verdicts differ from the "
            f"reference (first rows {wrong[:10].tolist()})"
        )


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
        assert_same_verdicts(self, got, ref, "transport")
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
        assert_same_verdicts(self, vec_transport(states, [TARGET] * len(cases)), expected)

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
        assert_same_verdicts(self, got, ref, "tilt")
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
        assert_same_verdicts(self, self._run(cases)[0], expected)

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


class VerdictComparisonTest(unittest.TestCase):
    """A wrong `held` must FAIL the suite quickly, not hang it (t_b83b17fe OPEN 1)."""

    def test_held_without_its_distance_check_fails_fast_with_a_count(self):
        import time

        def held_without_distance(state):
            width = state["gripper_width"]
            return (
                state["gripper_closed"]
                & (width >= primitives.MIN_GRASP_WIDTH)
                & (width <= state["object_width"] + primitives.GRASP_WIDTH_SLACK)
            )

        pop = random_population(3000, seed=1)
        ref = [ref_transport(p[0], p[2]) for p in pop]
        t0 = time.monotonic()
        with mock.patch.object(pe, "held", held_without_distance):
            got = vec_transport([p[0] for p in pop], [p[2] for p in pop])
            with self.assertRaisesRegex(AssertionError, r"\d+ of 3000 verdicts differ"):
                assert_same_verdicts(self, got, ref, "transport")
        self.assertLess(time.monotonic() - t0, 10.0)
        self.assertGreater(sum(g != r for g, r in zip(got, ref, strict=True)), 50)

    def test_no_long_list_goes_through_assertEqual(self):
        # the two population tests and the mutation tests compare through the helper
        text = Path(__file__).read_text()
        for bad in (
            "self.assertEqual(got, ref)",
            "self.assertEqual(self._run(cases)[0], expected)",
        ):
            self.assertEqual(text.count(bad), 1, bad)  # only this line itself


# --------------------------------------------------------------------------- #
# The opt-in off-axis diagnostic on trajectories whose numbers are written down.
# --------------------------------------------------------------------------- #
PERP3 = (-AXIS[1], AXIS[0], 0.0)
Z3 = (0.0, 0.0, 1.0)


def rotated(ref_quat, rotvec):
    """`ref_quat` followed by ONE world-frame rotation `rotvec` (left-multiplied)."""
    return primitives.quat_mul(
        primitives.quat_from_rotvec(np.asarray(rotvec, dtype=float)),
        np.asarray(ref_quat, dtype=float),
    )


def tilt_rotvec3(on: float, perp: float, yaw: float) -> np.ndarray:
    return on * np.array(AXIS3) + perp * np.array(PERP3) + yaw * np.array(Z3)


# 5 envs x 3 control steps of a TILT episode. Per env and step: (on-axis, perpendicular, yaw)
# rotation components in rad and the displacement in m.
#   env 0, 3, 4  clean, full length
#   env 1        ends early AT step 2: steps 2 and 3 show another episode (a far-away object)
#   env 2        a NaN orientation at step 2 only
OFFAXIS_ROT = [
    [(0.20, 0.01, 0.00), (0.50, 0.05, -0.03), (0.78, 0.02, 0.04)],
    [(0.10, 0.02, 0.01), (0.00, 1.00, 1.00), (0.00, 1.20, -1.10)],
    [(0.30, 0.00, 0.00), None, (0.70, 0.01, 0.01)],
    [(0.25, -0.04, 0.02), (0.55, -0.08, 0.06), (0.60, -0.03, 0.01)],
    [(0.15, 0.00, -0.01), (0.40, 0.00, -0.02), (0.52, 0.00, -0.05)],
]
OFFAXIS_DISP = [
    [(0.010, 0.000, 0.000), (0.000, -0.030, 0.000), (0.002, 0.001, -0.004)],
    [(0.001, 0.001, 0.001), (0.500, 0.500, 0.000), (0.500, -0.500, 0.200)],
    [(0.000, 0.000, 0.002), (0.000, 0.000, 0.004), (0.000, 0.000, 0.006)],
    [(0.000, 0.006, 0.000), (0.000, 0.012, 0.000), (-0.020, 0.008, 0.000)],
    [(0.003, 0.000, 0.000), (0.004, 0.000, 0.000), (0.005, 0.000, 0.001)],
]
OFFAXIS_EARLY = [(False, False, False, False, False), (False, True, False, False, False)]
OFFAXIS_EARLY.append(OFFAXIS_EARLY[1])  # the flag latches
# the bounded arm action of each step, [dx dy dz | rx ry rz] (m, rad per control step)
OFFAXIS_ACT_ENV0 = [
    (0.01, -0.02, 0.00, 0.10, 0.00, 0.00),
    (0.15, 0.00, 0.00, 0.00, 0.00, -0.60),  # dx and rz on the env's bound
    (0.00, 0.00, 0.03, 0.00, 0.20, 0.00),
]
OFFAXIS_REF_POS = np.array(
    [[0.5, 0.0, 0.25], [0.45, 0.1, 0.2], [0.55, -0.1, 0.3]] + [[0.5, 0.05, 0.22]] * 2
)


def offaxis_tilt_run(xp=None, nan_action_env: int | None = None):
    """The table above through `pe.OffAxis`; returns the per-episode columns."""
    n = len(OFFAXIS_ROT)
    conv = (lambda a: a) if xp is None else xp
    ref_quat = np.array([REF_QUAT] * n)
    params = np.array([[AXIS[0], AXIS[1], math.radians(45.0)]] * n)
    action = {"now": None}
    obs = pe.OffAxis(
        "tilt",
        conv(OFFAXIS_REF_POS.copy()),
        conv(ref_quat),
        conv(params),
        lambda: action["now"],
        max_delta=lab.ARM_MAX_DELTA,
    )
    for t in range(3):
        quat, pos = [], []
        for i in range(n):
            rv = OFFAXIS_ROT[i][t]
            quat.append(np.full(4, np.nan) if rv is None else rotated(REF_QUAT, tilt_rotvec3(*rv)))
            pos.append(OFFAXIS_REF_POS[i] + np.array(OFFAXIS_DISP[i][t]))
        act = np.zeros((n, 6))
        act[0] = OFFAXIS_ACT_ENV0[t]
        act[1] = 0.1 if t == 0 else 9.0  # after its early end: another episode's actions
        act[3] = (0.02, 0.0, 0.0, 0.0, 0.0, 0.05)
        if nan_action_env is not None and t == 1:
            act[nan_action_env, 4] = np.inf
        action["now"] = conv(act)
        obs(
            {"obj_pos": conv(np.array(pos)), "obj_quat": conv(np.array(quat))},
            conv(np.array(OFFAXIS_EARLY[t])),
        )
    result = {
        "success": conv(np.array([True, False, True, True, False])),
        "early": conv(np.array(OFFAXIS_EARLY[2])),
        "held": conv(np.array([True, False, True, True, True])),
        "error": conv(np.array([0.01, 0.5, 0.1, 0.02, 0.3])),
    }
    return obs.per_episode(result)


class OffAxisDiagnosticTest(unittest.TestCase):
    def test_transport_rotation_is_from_the_start_in_the_world_frame(self):
        # start upside down (REF_QUAT). Env 0 turns about WORLD +z by 0.1, 0.4, then back to
        # 0.2 rad; env 1 turns about the OBJECT's own z by 0.3, which upside down is world -z;
        # env 2 does not rotate at all (and moves, which transport does not report here).
        steps = [(0.1, 0.3), (0.4, 0.3), (0.2, 0.3)]
        ref = np.array([REF_QUAT] * 3)
        obs = pe.OffAxis(
            "transport", np.zeros((3, 3)), ref, np.zeros((3, 3)), lambda: np.zeros((3, 6))
        )
        for world_z, body_z in steps:
            quat = np.array(
                [
                    rotated(REF_QUAT, (0.0, 0.0, world_z)),
                    primitives.quat_mul(
                        REF_QUAT, primitives.quat_from_rotvec(np.array([0.0, 0.0, body_z]))
                    ),
                    REF_QUAT,
                ]
            )
            obs({"obj_pos": np.full((3, 3), 7.0), "obj_quat": quat}, np.zeros(3, dtype=bool))
        cols = obs.per_episode()
        np.testing.assert_allclose(cols["rot_final"][0], [0.0, 0.0, 0.2], atol=1e-12)
        np.testing.assert_allclose(cols["rot_peak"][0], [0.0, 0.0, 0.4], atol=1e-12)
        self.assertAlmostEqual(cols["rot_angle_final"][0], 0.2, places=12)
        self.assertAlmostEqual(cols["rot_angle_peak"][0], 0.4, places=12)
        np.testing.assert_allclose(
            cols["rot_final"][1], [0.0, 0.0, -0.3], atol=1e-12
        )  # world frame
        np.testing.assert_allclose(cols["rot_final"][2], 0.0, atol=1e-12)
        self.assertEqual(cols["rot_angle_peak"][2], 0.0)
        self.assertNotIn("disp_final", cols)  # transport: displacement is the controlled part
        self.assertEqual(cols["steps"].tolist(), [3, 3, 3])

    def test_tilt_off_axis_rotation_and_displacement_of_a_known_episode(self):
        cols = offaxis_tilt_run()
        # env 0: last step (0.78 on the axis, 0.02 perpendicular, 0.04 about the vertical)
        self.assertAlmostEqual(cols["tilt_angle_final"][0], 0.78, places=12)
        np.testing.assert_allclose(
            cols["offaxis_final"][0], 0.02 * np.array(PERP3) + 0.04 * np.array(Z3), atol=1e-12
        )
        self.assertAlmostEqual(cols["offaxis_final"][0][2], 0.04, places=12)  # z = the yaw
        self.assertAlmostEqual(cols["offaxis_perp_final"][0], 0.02, places=12)
        self.assertAlmostEqual(cols["offaxis_perp_peak"][0], 0.05, places=12)
        self.assertAlmostEqual(cols["offaxis_angle_final"][0], math.hypot(0.02, 0.04), places=12)
        self.assertAlmostEqual(cols["offaxis_angle_peak"][0], math.hypot(0.05, 0.03), places=12)
        # displacement in metres along the world axes: signed at the end, largest |.| per axis
        np.testing.assert_allclose(cols["disp_final"][0], [0.002, 0.001, -0.004], atol=1e-15)
        np.testing.assert_allclose(cols["disp_peak"][0], [0.010, 0.030, 0.004], atol=1e-15)
        self.assertAlmostEqual(cols["disp_norm_peak"][0], 0.030, places=15)
        self.assertAlmostEqual(
            cols["disp_norm_final"][0], math.sqrt(0.002**2 + 0.001**2 + 0.004**2), places=15
        )
        # a tilt purely about the commanded axis has no off-axis part (env 4: yaw only)
        self.assertAlmostEqual(cols["offaxis_perp_peak"][4], 0.0, places=12)
        self.assertAlmostEqual(cols["offaxis_angle_final"][4], 0.05, places=12)
        self.assertNotIn("rot_final", cols)

    def test_arm_action_channels_keep_their_order_units_and_bound(self):
        cols = offaxis_tilt_run()
        a = np.array(OFFAXIS_ACT_ENV0)
        np.testing.assert_allclose(cols["action_abs_mean"][0], np.abs(a).mean(0), atol=1e-15)
        np.testing.assert_allclose(cols["action_mean"][0], a.mean(0), atol=1e-15)
        np.testing.assert_allclose(cols["action_peak"][0], [0.15, 0.02, 0.03, 0.10, 0.20, 0.60])
        self.assertAlmostEqual(cols["action_lin_norm_peak"][0], 0.15, places=15)
        self.assertAlmostEqual(cols["action_ang_norm_peak"][0], 0.60, places=15)
        self.assertAlmostEqual(
            cols["action_lin_norm_mean"][0], (math.hypot(0.01, 0.02) + 0.15 + 0.03) / 3, places=15
        )
        self.assertEqual(cols["action_bound_steps"].tolist(), [1.0, 0.0, 0.0, 0.0, 0.0])
        s = pe.off_axis_summary("tilt", cols)
        act, obj = s["arm_action"], s["object_motion"]
        self.assertEqual(act["channels"], ["dx", "dy", "dz", "rx", "ry", "rz"])
        self.assertIn("root frame", act["frame"])
        self.assertIn("commanded", act["what"])
        self.assertEqual(obj["what"], "measured")
        self.assertIn("world axes", obj["frame"])
        for name, unit in (
            ("action_peak_dx", "m per control step"),
            ("action_abs_mean_dz", "m per control step"),
            ("action_mean_rx", "rad per control step"),
            ("action_peak_rz", "rad per control step"),
            ("action_lin_norm_mean", "m per control step"),
            ("action_ang_norm_peak", "rad per control step"),
            ("action_bound_steps", "control steps"),
        ):
            self.assertEqual(act["stats"][name]["unit"], unit, name)
        for name, unit in (
            ("disp_final_x", "m"),
            ("disp_norm_peak", "m"),
            ("offaxis_final_z", "rad"),
            ("offaxis_angle_peak", "rad"),
            ("offaxis_perp_final", "rad"),
            ("tilt_angle_final", "rad"),
        ):
            self.assertEqual(obj["stats"][name]["unit"], unit, name)
        # the two groups do not mix
        self.assertFalse([k for k in obj["stats"] if k.startswith("action_")])
        self.assertFalse([k for k in act["stats"] if not k.startswith("action_")])

    def test_an_early_end_keeps_its_own_steps_and_leaves_the_statistics(self):
        cols = offaxis_tilt_run()
        self.assertEqual(cols["steps"].tolist(), [3, 1, 3, 3, 3])
        # env 1's later states (0.5 m away, 1 rad off) and actions (9.0) are another episode's
        np.testing.assert_allclose(cols["disp_final"][1], [0.001, 0.001, 0.001], atol=1e-15)
        self.assertAlmostEqual(cols["disp_norm_peak"][1], math.sqrt(3) * 0.001, places=15)
        self.assertAlmostEqual(cols["offaxis_perp_peak"][1], 0.02, places=12)
        np.testing.assert_allclose(cols["action_peak"][1], [0.1] * 6)
        s = pe.off_axis_summary("tilt", cols)
        self.assertEqual((s["episodes"], s["early_done"], s["nonfinite"], s["used"]), (5, 1, 1, 3))
        self.assertEqual(s["successes"], 3)  # env 0, 2, 3; the scorer's count, early excluded
        self.assertLess(s["object_motion"]["stats"]["disp_norm_peak"]["max"], 0.05)
        self.assertLess(s["arm_action"]["stats"]["action_peak_dx"]["max"], 1.0)

    def test_non_finite_values_are_counted_and_kept_out_of_the_statistics(self):
        cols = offaxis_tilt_run()
        self.assertEqual(cols["nonfinite"].tolist(), [False, False, True, False, False])
        s = pe.off_axis_summary("tilt", cols)
        self.assertEqual((s["nonfinite"], s["nonfinite_full_length"], s["used"]), (1, 1, 3))
        for group in ("object_motion", "arm_action"):
            for name, entry in s[group]["stats"].items():
                for stat in ("median", "p95", "max", "mean_signed"):
                    self.assertTrue(math.isfinite(entry[stat]), (name, stat))
        json.dumps(s, allow_nan=False)  # a strict JSON document
        # an infinite ACTION is flagged the same way (env 3 this time, too)
        cols = offaxis_tilt_run(nan_action_env=3)
        self.assertEqual(cols["nonfinite"].tolist(), [False, False, True, True, False])
        s = pe.off_axis_summary("tilt", cols)
        self.assertEqual((s["nonfinite"], s["used"]), (2, 2))
        # after an early end nothing is flagged: that state is not this episode's
        cols = offaxis_tilt_run(nan_action_env=1)
        self.assertFalse(cols["nonfinite"][1])
        # no usable episode: counts, no numbers
        cols = offaxis_tilt_run()
        cols["early"] = np.ones(5, dtype=bool)
        s = pe.off_axis_summary("tilt", cols)
        self.assertEqual(s["used"], 0)
        self.assertIsNone(s["object_motion"]["stats"]["disp_norm_peak"]["median"])

    def test_summary_is_median_p95_max_over_the_used_episodes(self):
        s = pe.off_axis_summary("tilt", offaxis_tilt_run())
        # used = env 0, 3, 4. offaxis_perp_peak = 0.05, 0.08, 0.00; disp_final_x signed
        e = s["object_motion"]["stats"]["offaxis_perp_peak"]
        self.assertAlmostEqual(e["median"], 0.05, places=12)
        self.assertAlmostEqual(e["max"], 0.08, places=12)
        self.assertAlmostEqual(e["p95"], float(np.percentile([0.05, 0.08, 0.0], 95)), places=12)
        self.assertAlmostEqual(e["p95"], 0.05 + 0.9 * 0.03, places=12)  # linear interpolation
        e = s["object_motion"]["stats"]["disp_final_x"]  # 0.002, -0.020, 0.005
        self.assertAlmostEqual(e["median"], 0.005, places=15)  # of the ABSOLUTE values
        self.assertAlmostEqual(e["max"], 0.020, places=15)
        self.assertAlmostEqual(e["mean_signed"], (0.002 - 0.020 + 0.005) / 3, places=15)
        e = s["arm_action"]["stats"]["action_peak_rz"]  # 0.60, 0.05, 0.00
        self.assertAlmostEqual(e["median"], 0.05, places=15)
        self.assertAlmostEqual(e["max"], 0.60, places=15)

    def test_the_saved_per_episode_file_reproduces_the_summary(self):
        cols = offaxis_tilt_run()
        s = pe.off_axis_summary("tilt", cols)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "offaxis.npz"
            digest = pe.save_per_episode(path, cols)
            self.assertEqual(digest, pe.file_sha256(path))
            back = pe.load_per_episode(path)
        self.assertEqual(sorted(back), sorted(cols))
        self.assertTrue(pe.off_axis_reproduces(json.loads(json.dumps(s)), back))
        back["disp_norm_peak"] = back["disp_norm_peak"].copy()
        back["disp_norm_peak"][4] += 1e-6
        self.assertFalse(pe.off_axis_reproduces(s, back))
        back = dict(cols, early=np.zeros(5, dtype=bool))
        self.assertFalse(pe.off_axis_reproduces(s, back))

    def test_metrics_are_flat_and_keep_object_and_action_apart(self):
        m = pe.off_axis_metrics(pe.off_axis_summary("tilt", offaxis_tilt_run()))
        self.assertEqual((m["oa_used"], m["oa_nonfinite"]), (3, 1))
        self.assertAlmostEqual(m["oa_object_offaxis_perp_peak_max"], 0.08, places=12)
        self.assertAlmostEqual(m["oa_action_peak_rz_max"], 0.60, places=15)
        for key in m:
            self.assertRegex(
                key,
                r"^oa_(used|nonfinite|nonfinite_full_length|(object|action)_\w+_(median|p95|max))$",
            )

    def test_unknown_primitive_and_missing_columns_raise(self):
        with self.assertRaises(KeyError):
            pe.OffAxis("press", np.zeros((1, 3)), np.zeros((1, 4)), np.zeros((1, 3)), lambda: 0)
        with self.assertRaises(KeyError):
            pe.off_axis_summary("tilt", {"early": np.zeros(2, dtype=bool)})
        obs = pe.OffAxis("tilt", np.zeros((1, 3)), np.zeros((1, 4)), np.zeros((1, 3)), lambda: 0)
        with self.assertRaisesRegex(RuntimeError, "saw no step"):
            obs.per_episode()


SUMMARY_KEYS = {
    "primitive", "episodes", "successes", "success_rate", "wilson95", "early_done",
    "held_final", "error_median", "error_unit", "tolerance", "held_tol", "ever_success",
}  # fmt: skip
TRACKING_TAGS = {"git_commit", "split", "seed", "prereg", "reward", "primitive", "task", "device"}
RUN_META = {
    "task", "checkpoint", "seed", "split", "reward", "git_commit", "prereg", "step_dt", "device",
    "eval_s",
}  # fmt: skip
# every field of a plain evaluation's summary JSON (what `make isaaclab.prim.eval` wrote before)
DEFAULT_RUN_KEYS = SUMMARY_KEYS | {"horizon_steps", "scored_at_step"} | RUN_META
TRACKING_METRICS = {
    "success_rate", "successes", "episodes", "wilson95_lo", "wilson95_hi", "early_done",
    "held_final",
}  # fmt: skip


def plain_summary(**over) -> dict:
    s = pe.score("tilt", [True, True, False, True], [True] * 4, [0.01, 0.02, 0.2, 0.0],
                 [False, True, False, False], [True, True, False, True])  # fmt: skip
    s.update(git_commit="abc", split="val", seed=1_000_000, reward="handwritten",
             task=lab.TILT_TASK)  # fmt: skip
    s.update(over)
    return s


class DefaultOutputUnchangedTest(unittest.TestCase):
    """Without --off-axis the evaluation is what it was (pinned field by field)."""

    def test_score_fields_and_values(self):
        s = plain_summary()
        self.assertEqual(set(s) - {"git_commit", "split", "seed", "reward", "task"}, SUMMARY_KEYS)
        self.assertEqual(
            (s["successes"], s["early_done"], s["held_final"], s["ever_success"]), (2, 1, 3, 3)
        )
        self.assertEqual(s["error_median"], 0.01)

    def test_tracking_payload_has_no_diagnostic_field(self):
        payload = pe.tracking_payload(plain_summary())
        self.assertEqual(set(payload), {"tags", "metrics"})
        self.assertEqual(set(payload["tags"]), TRACKING_TAGS)
        self.assertEqual(set(payload["metrics"]), TRACKING_METRICS)

    def test_tracking_payload_with_the_diagnostic_adds_only_its_own_fields(self):
        oa = pe.off_axis_summary("tilt", offaxis_tilt_run())
        base = pe.tracking_payload(plain_summary())
        payload = pe.tracking_payload(plain_summary(off_axis=oa, checkpoint_sha256="ab" * 32))
        self.assertEqual(
            set(payload["tags"]) - TRACKING_TAGS, {"checkpoint_sha256", "diagnostic", "actions"}
        )
        self.assertEqual(payload["tags"]["diagnostic"], "off-axis")
        self.assertEqual(payload["tags"]["checkpoint_sha256"], "ab" * 32)
        for key in TRACKING_TAGS:
            self.assertEqual(payload["tags"][key], base["tags"][key])
        for key in TRACKING_METRICS:
            self.assertEqual(payload["metrics"][key], base["metrics"][key])
        extra = set(payload["metrics"]) - TRACKING_METRICS
        self.assertTrue(extra and all(k.startswith("oa_") for k in extra))

    def test_cli_defaults_leave_the_diagnostic_off(self):
        tree = ast.parse((HERE / "primitive_eval.py").read_text())
        calls = [
            n for n in ast.walk(tree)
            if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"
            and n.args and getattr(n.args[0], "value", "") in ("--off-axis", "--checkpoint-sha256")
        ]  # fmt: skip
        self.assertEqual(len(calls), 2)
        for call in calls:
            kw = {k.arg: getattr(k.value, "value", None) for k in call.keywords}
            if call.args[0].value == "--off-axis":
                self.assertEqual(kw.get("action"), "store_true")  # False unless given
            else:
                self.assertIsNone(kw.get("default"))
        src = (HERE / "primitive_eval.py").read_text()
        self.assertIn("rollout(uenv, primitive: str, step, sim_state, observer=None)", src)


def cli_args(checkpoint, **over):
    checkpoint = None if checkpoint is None else str(checkpoint)
    base = dict(task=lab.TILT_TASK, checkpoint=checkpoint, episodes=4, seed=pe.VAL_SEED,
                reward="handwritten", commit="abc", out="/nonexistent/out.json",
                checkpoint_sha256=None, off_axis=False)  # fmt: skip
    base.update(over)
    return types.SimpleNamespace(**base)


class CheckpointHashTest(unittest.TestCase):
    TRANSPORT = "f69e504d6049055be716c8a3f09a72d98c32285dbf5e58c831ab79f43650c523"
    TILT = "64cf2f55e59d16d82ce2e81ede2ba3bc66751a3c476b48c8c656675b7cff2a2b"

    def test_the_readme_lists_one_full_hash_per_reference_teacher(self):
        self.assertEqual(pe.readme_checkpoint_sha256("transport"), self.TRANSPORT)
        self.assertEqual(pe.readme_checkpoint_sha256("tilt"), self.TILT)
        with self.assertRaises(KeyError):
            pe.readme_checkpoint_sha256("press")

    def test_a_readme_without_exactly_one_full_hash_row_is_refused(self):
        row = f"| sha256 | `{self.TRANSPORT}` | `{self.TILT}` |"
        head = "| | transport | tilt |\n|---|---|---|\n"
        with tempfile.TemporaryDirectory() as tmp:
            readme = Path(tmp) / "README.md"
            readme.write_text(f"text\n\n{head}| run | a | b |\n{row}\n\nmore\n")
            self.assertEqual(pe.readme_checkpoint_sha256("tilt", readme), self.TILT)
            for bad in (
                "no table at all\n",
                f"{head}{row}\n\n{head}{row}\n",  # two rows: which one?
                f"{head}| sha256 | `{self.TRANSPORT[:8]}` | `{self.TILT[:8]}` |\n",  # short
                f"| | tilt | transport |\n|---|---|---|\n{row}\n",  # columns the other way
            ):
                readme.write_text(bad)
                with self.assertRaises(pe.CheckpointMismatch, msg=bad[:40]):
                    pe.readme_checkpoint_sha256("tilt", readme)

    def test_verify_checkpoint(self):
        import hashlib

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "model_1499.pt"
            ckpt.write_bytes(b"not a real checkpoint")
            good = hashlib.sha256(b"not a real checkpoint").hexdigest()
            self.assertEqual(pe.verify_checkpoint(ckpt, good), good)
            with self.assertRaisesRegex(pe.CheckpointMismatch, "not loaded"):
                pe.verify_checkpoint(ckpt, self.TILT)
            for short in (good[:8], "", None, good.upper()):
                with self.assertRaises(pe.CheckpointMismatch):
                    pe.verify_checkpoint(ckpt, short)
            with self.assertRaises(OSError):
                pe.verify_checkpoint(Path(tmp) / "missing.pt", good)

    def _main(self, args):
        import contextlib
        import io

        out = io.StringIO()
        with mock.patch.object(pe, "_parse", return_value=args), contextlib.redirect_stdout(out):
            return pe.main(), out.getvalue()

    def test_main_stops_before_loading_a_mismatched_or_missing_checkpoint(self):
        # main() returns before `import primitive_envs` / Kit / torch.load: on the host those
        # imports would raise, so reaching them fails this test.
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "model_1499.pt"
            ckpt.write_bytes(b"some other weights")
            rc, out = self._main(cli_args(ckpt, off_axis=True))  # README's tilt hash expected
            self.assertEqual(rc, 1)
            self.assertIn("PRIMITIVE_EVAL_FAIL", out)
            self.assertIn(self.TILT, out)
            self.assertIn("not loaded", out)
            rc, out = self._main(cli_args(ckpt, checkpoint_sha256="0" * 64))  # plain eval too
            self.assertEqual(rc, 1)
            self.assertIn("not loaded", out)
            rc, out = self._main(cli_args(Path(tmp) / "gone.pt", off_axis=True))
            self.assertEqual(rc, 1)
            self.assertIn("not found", out)
            rc, out = self._main(cli_args(ckpt, off_axis=True, out=None))
            self.assertEqual(rc, 2)
            self.assertIn("needs --out", out)

    def test_a_plain_eval_is_not_hash_checked(self):
        # no --off-axis, no --checkpoint-sha256: any checkpoint is scored, as before this task
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "model_7.pt"
            ckpt.write_bytes(b"an eureka candidate, not a reference teacher")
            with mock.patch.object(pe, "file_sha256", side_effect=AssertionError("hashed")):
                with mock.patch.object(
                    pe, "readme_checkpoint_sha256", side_effect=AssertionError("README read")
                ):
                    self.assertIsNone(pe.checkpoint_gate(cli_args(ckpt)))
                    self.assertIsNone(pe.checkpoint_gate(cli_args(ckpt, task=lab.TRANSPORT_TASK)))
            # asked for: the given hash, or with --off-axis the README's for THIS task
            import hashlib

            good = hashlib.sha256(ckpt.read_bytes()).hexdigest()
            self.assertEqual(pe.checkpoint_gate(cli_args(ckpt, checkpoint_sha256=good)), good)
            self.assertEqual(
                pe.checkpoint_gate(cli_args(ckpt, checkpoint_sha256=good, off_axis=True)), good
            )
            with self.assertRaisesRegex(pe.CheckpointMismatch, self.TILT):
                pe.checkpoint_gate(cli_args(ckpt, off_axis=True))
            with self.assertRaisesRegex(pe.CheckpointMismatch, self.TRANSPORT):
                pe.checkpoint_gate(cli_args(ckpt, off_axis=True, task=lab.TRANSPORT_TASK))

    def test_main_uses_the_gate_and_reports_only_a_verified_hash(self):
        src = (HERE / "primitive_eval.py").read_text()
        body = src[src.index("def main() -> int:") : src.index("def _run(")]
        self.assertIn("args.verified_sha256 = checkpoint_gate(args)", body)
        self.assertIn("if args.verified_sha256 is not None:", body)
        self.assertNotIn("verify_checkpoint(", body)  # one gate, in one place
        self.assertLess(body.index("checkpoint_gate(args)"), body.index("import primitive_envs"))

    def test_a_malformed_expected_hash_is_named_as_such(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "m.pt"
            ckpt.write_bytes(b"x")
            for short in ("64cf2f55", "", None, "G" * 64):
                with mock.patch.object(pe, "file_sha256", side_effect=AssertionError("hashed")):
                    with self.assertRaisesRegex(pe.CheckpointMismatch, "64 lower-case hex"):
                        pe.verify_checkpoint(ckpt, short)

    def test_run_meta_is_exactly_the_identity_fields(self):
        meta = pe.run_meta(cli_args("/checkpoints/m.pt"), "val", 0.02, "cuda:0", 12.3)
        self.assertEqual(tuple(meta), pe.RUN_META_KEYS)
        self.assertEqual(set(meta), RUN_META)
        self.assertEqual(
            meta,
            {
                "task": lab.TILT_TASK, "checkpoint": "/checkpoints/m.pt", "seed": 1_000_000,
                "split": "val", "reward": "handwritten", "git_commit": "abc", "prereg": "none",
                "step_dt": 0.02, "device": "cuda:0", "eval_s": 12.3,
            },
        )  # fmt: skip

    def test_a_test_split_seed_is_refused_with_the_diagnostic_too(self):
        for split in ("calib", "test_id", "test_shift", "test_compound"):
            rc, out = self._main(
                cli_args("/nonexistent.pt", off_axis=True, seed=splits.seed_for(split, 0))
            )
            self.assertEqual(rc, 2, split)
            self.assertIn("PRIMITIVE_EVAL_FAIL", out)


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
        for absent in ("--off-axis", "--checkpoint-sha256", "offaxis"):  # opt-in only
            self.assertNotIn(absent, r.stdout)
        self.assertIn('log="logs/primitive_${log_tag}_${PRIMITIVE}.log"', WRAPPER.read_text())
        self.assertIn('log_tag="$mode"', WRAPPER.read_text())

    def test_off_axis_is_opt_in_and_writes_beside_the_plain_eval(self):
        sha = "64cf2f55e59d16d82ce2e81ede2ba3bc66751a3c476b48c8c656675b7cff2a2b"
        r = self.run_wrapper(
            "eval", "--primitive", "tilt", "--checkpoint", "/checkpoints/x/model_9.pt", "--off-axis"
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        for needle in (
            "--seed 1000000",
            "--episodes 4096",
            "--out /checkpoints/x/offaxis_model_9_seed1000000_n4096.json --off-axis",
            "per-episode values -> /checkpoints/x/offaxis_model_9_seed1000000_n4096.npz",
        ):
            self.assertIn(needle, r.stdout)
        self.assertNotIn("eval_model_9", r.stdout)  # the plain eval's file is not overwritten
        r = self.run_wrapper(
            "eval", "--primitive", "tilt", "--checkpoint", "/checkpoints/x/model_9.pt",
            "--checkpoint-sha256", sha,
        )  # fmt: skip
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(f"--checkpoint-sha256 {sha}", r.stdout)
        self.assertNotIn("--off-axis", r.stdout)
        for argv in (
            ("eval", "--primitive", "tilt", "--checkpoint", "/checkpoints/m.pt",
             "--checkpoint-sha256", "64cf2f55"),
            ("eval", "--primitive", "tilt", "--checkpoint", "/checkpoints/m.pt", "--off-axis",
             "--out", "/checkpoints/x.txt"),
            ("eval", "--primitive", "tilt", "--checkpoint", "/checkpoints/m.pt", "--off-axis",
             "--seed", "2000000"),
            ("check", "--primitive", "tilt", "--off-axis"),
            ("check", "--primitive", "tilt", "--checkpoint-sha256", sha),
        ):  # fmt: skip
            r = self.run_wrapper(*argv)
            self.assertEqual(r.returncode, 2, (argv, r.stdout, r.stderr))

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
            ("check", "--primitive", "pour"),  # push / press are valid since t_b10c0e5c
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

    # ---- the off-axis diagnostic run: its own experiment, no training log
    def offaxis_log(self, store: Path, **over) -> str:
        cols = offaxis_tilt_run()
        rel = "isaaclab/runs/x/offaxis_model_1499_seed1000000_n5.npz"
        (store / rel).parent.mkdir(parents=True, exist_ok=True)
        digest = pe.save_per_episode(store / rel, cols)
        summary = plain_summary(
            checkpoint=CKPT, git_commit="abc123def456", episodes=5, scored_at_step=249,
            checkpoint_sha256=CheckpointHashTest.TILT,
            off_axis=pe.off_axis_summary("tilt", cols),
            off_axis_run={
                "per_episode_file": "/checkpoints/" + rel, "per_episode_sha256": digest,
                "actions": "deterministic", "arm_action_readback_max_abs_diff": 0.0,
                "arm_action_scale": list(lab.ARM_ACTION_SCALE),
                "arm_action_max_delta": list(lab.ARM_MAX_DELTA),
            },
        )  # fmt: skip
        commit = over.pop("commit", "abc123def456")
        for key in over.pop("drop", ()):
            del summary[key]
        summary.update(over)
        return (
            "\n".join(
                [
                    "PRIMITIVE_EVAL_SUMMARY: " + json.dumps(summary),
                    "PRIMITIVE_EVAL_TRACKING: " + json.dumps(pe.tracking_payload(summary)),
                    "PRIMITIVE_EVAL_OK: 2/5",
                    "PRIMITIVE_WALL_S: 90",
                    f"PRIMITIVE_RUN: mode=eval primitive=tilt commit={commit} args=--off-axis",
                ]
            )
            + "\n"
        )

    def test_off_axis_run_is_logged_apart_with_hash_and_labels(self):
        pt = self.pt
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp)
            argv = pt.offaxis_argv(
                "tilt", pt.read_eval(self.offaxis_log(store)), "t_x", "/local", host_store=store
            )
        joined = " ".join(argv)
        self.assertIn("--experiment synergy/w1/franka-tilt-offaxis", joined)
        self.assertNotIn("franka-tilt-ref", joined)
        self.assertIn("--run-name offaxis-val-seed1000000-t_x", joined)
        for tag in (
            "git_commit=abc123def456", "split=val", "seed=1000000", "prereg=none",
            "reward=handwritten", "primitive=tilt", "device=rtx5090", "task_id=t_x",
            "diagnostic=off-axis", "actions=deterministic",
            f"checkpoint_sha256={CheckpointHashTest.TILT}",
        ):  # fmt: skip
            self.assertIn(f"--tag {tag}", joined)
        for metric in ("episodes=5", "successes=2", "early_done=1", "oa_used=3", "oa_nonfinite=1",
                       "eval_wall_s=90", "gpu_hours=0.025"):  # fmt: skip
            self.assertIn(f"--metric {metric}", joined)
        self.assertIn("--metric oa_object_disp_norm_peak_max=", joined)
        self.assertIn("--metric oa_action_peak_rz_max=", joined)
        self.assertNotIn("env_steps", joined)  # no training is claimed
        artifacts = [argv[i + 1] for i, a in enumerate(argv) if a == "--artifact"]
        self.assertEqual(
            artifacts,
            ["/checkpoints/isaaclab/runs/x/offaxis_model_1499_seed1000000_n5.json",
             "/checkpoints/isaaclab/runs/x/offaxis_model_1499_seed1000000_n5.npz"],
        )  # fmt: skip

    def test_off_axis_run_refusals(self):
        pt = self.pt
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp)
            for bad in (
                {"commit": "abc123def456-dirty"},
                # the SAME dirty commit in the run line and the summary: only the dirty check
                # can refuse it
                {"commit": "abc123def456-dirty", "git_commit": "abc123def456-dirty"},
                {"commit": "unknown", "git_commit": "unknown"},
                {"commit": "unknown"},
                {"git_commit": "ffffffffffff"},
                {"split": "train"},
                {"reward": "eureka:0123456789ab"},
                {"checkpoint_sha256": CheckpointHashTest.TRANSPORT},
                {"drop": ("checkpoint_sha256",)},
                {"drop": ("off_axis",)},
                {"primitive": "transport"},
            ):
                with self.assertRaises(pt.LogError, msg=str(bad)):
                    pt.offaxis_argv(
                        "tilt", pt.read_eval(self.offaxis_log(store, **dict(bad))), host_store=store
                    )
            for commit, why in (("abc123def456-dirty", "not one clean commit"),
                                ("unknown", "not one clean commit")):  # fmt: skip
                log = self.offaxis_log(store, commit=commit, git_commit=commit)
                with self.assertRaisesRegex(pt.LogError, why):
                    pt.offaxis_argv("tilt", pt.read_eval(log), host_store=store)
            ev = pt.read_eval(self.offaxis_log(store))
            npz = store / "isaaclab/runs/x/offaxis_model_1499_seed1000000_n5.npz"
            cols = pe.load_per_episode(npz)
            cols["disp_norm_peak"][0] += 0.5  # a per-episode file that is not this run's
            pe.save_per_episode(npz, cols)
            with self.assertRaisesRegex(pt.LogError, "sha256 differs"):
                pt.offaxis_argv("tilt", ev, host_store=store)
            ev["summary"]["off_axis_run"]["per_episode_sha256"] = pe.file_sha256(npz)
            with self.assertRaisesRegex(pt.LogError, "does not reproduce"):
                pt.offaxis_argv("tilt", ev, host_store=store)
            npz.unlink()
            with self.assertRaisesRegex(pt.LogError, "per-episode file"):
                pt.offaxis_argv("tilt", ev, host_store=store)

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

    def test_an_observer_changes_nothing_and_sees_every_scored_step(self):
        env = _FakeEnv()
        plain = pe.rollout(env, "transport", env.step, env.state)
        env = _FakeEnv()
        seen = []
        obs = pe.OffAxis(
            "transport",
            torch.zeros(4, 3),
            env.term.ref_obj_quat_w.clone(),
            env.term.command.clone(),
            lambda: torch.full((4, 6), 0.01) * env.t,
        )

        def observer(state, early):
            seen.append((env.t, early.tolist()))
            obs(state, early)

        watched = pe.rollout(env, "transport", env.step, env.state, observer)
        self.assertEqual(sorted(watched), sorted(plain))
        for key in ("success", "held", "error", "early", "ever", "params"):
            self.assertTrue(torch.equal(watched[key], plain[key]), key)
        self.assertEqual(pe.summarise("transport", watched), pe.summarise("transport", plain))
        self.assertEqual(set(pe.summarise("transport", plain)),
                         SUMMARY_KEYS | {"horizon_steps", "scored_at_step"})  # fmt: skip
        self.assertEqual([t for t, _ in seen], [1, 2, 3, 4, 5])
        self.assertEqual(seen[1][1], [False, False, False, True])  # flagged AT its last step
        cols = obs.per_episode(watched)
        self.assertEqual(cols["steps"].tolist(), [5, 5, 5, 1])
        np.testing.assert_allclose(cols["action_peak"][:, 0], [0.05, 0.05, 0.05, 0.01], rtol=1e-6)
        s = pe.off_axis_summary("transport", cols)
        self.assertEqual((s["episodes"], s["early_done"], s["used"], s["successes"]), (4, 1, 3, 1))
        self.assertEqual(s["object_motion"]["stats"]["rot_angle_peak"]["max"], 0.0)

    def test_off_axis_on_float32_tensors_matches_numpy(self):
        ref = offaxis_tilt_run()
        got = offaxis_tilt_run(xp=lambda a: torch.as_tensor(a) if a.dtype == bool
                               else torch.as_tensor(a, dtype=torch.float32))  # fmt: skip
        self.assertEqual(sorted(got), sorted(ref))
        for key in ref:
            if ref[key].dtype == bool or key == "steps":
                self.assertEqual(got[key].tolist(), ref[key].tolist(), key)
            else:
                np.testing.assert_allclose(got[key], ref[key], atol=2e-6, err_msg=key)
        a, b = pe.off_axis_summary("tilt", got), pe.off_axis_summary("tilt", ref)
        self.assertEqual((a["used"], a["nonfinite"], a["early_done"]), (b["used"], 1, 1))
        self.assertAlmostEqual(
            a["object_motion"]["stats"]["offaxis_perp_peak"]["max"], 0.08, places=5
        )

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
# `run_eval` on a fake env: the gate, the wiring and the summary `_run` hands over to.
# --------------------------------------------------------------------------- #
RUN_ACTION = (1.0, -2.0, 0.5, 4.0, 0.0, -1.0, 1.0)  # raw policy output, every env, every step
# raw x (5 cm, 0.2 rad), bounded to (15 cm, 0.6 rad): rx 0.8 is cut to 0.6
RUN_PROCESSED = (0.05, -0.10, 0.025, 0.60, 0.0, -0.20)
RUN_REF_POS = ((0.50, 0.00, 0.25), (0.45, 0.10, 0.20), (0.55, -0.10, 0.30), (0.50, 0.05, 0.22))


class _FakeArm:
    def __init__(self, n: int, processed_is_raw: bool = False):
        self.raw_actions = torch.zeros(n, 6)
        self.processed_actions = torch.zeros(n, 6)
        self.processed_is_raw = processed_is_raw

    def apply(self, action):
        self.raw_actions[:] = action[:, :6]
        scale = torch.tensor(lab.ARM_ACTION_SCALE)
        bound = torch.tensor(lab.ARM_MAX_DELTA)
        self.processed_actions[:] = (
            self.raw_actions
            if self.processed_is_raw
            else torch.clamp(self.raw_actions * scale, -bound, bound)
        )


class _FakeRunEnv:
    """The wrapper AND the env under it: 4 envs, a 6-step horizon, 5 scored steps.

      env 0  reaches the goal at step 3 and stays
      env 1  never reaches it
      env 2  is off the goal at step 1, ENDS EARLY at step 2, and the episode that follows in
             its slot sits on the goal: neither `success` nor `ever` may count it
      env 3  on the goal from the first step

    transport: every object turns about WORLD z by 0.1 rad per step. tilt: every object moves
    1 cm per step along world x from its start position. At step 3 the command term's start
    pose buffers are overwritten in place, as an auto-reset would: a diagnostic holding the
    live buffers instead of copies reads different numbers."""

    num_envs = 4
    max_episode_length = 6
    device = "cpu"
    step_dt = 0.02

    def __init__(self, primitive: str, processed_is_raw: bool = False):
        self.primitive = primitive
        self.t = 0
        n = self.num_envs
        self.term = _FakeTerm(primitive, n)
        self.term.ref_obj_pos_w = torch.tensor(RUN_REF_POS)
        self.ref_pos = self.term.ref_obj_pos_w.clone()
        self.ref_quat = self.term.ref_obj_quat_w.clone()
        self.arm = _FakeArm(n, processed_is_raw)
        self.term_calls = []
        self.command_manager = mock.Mock()
        self.command_manager.get_term = lambda name: self.term
        self.action_manager = mock.Mock()
        self.action_manager.get_term = self._action_term
        self.episode_length_buf = torch.zeros(n, dtype=torch.long)

    def _action_term(self, name):
        self.term_calls.append(name)
        if name != pe.ARM_ACTION_TERM:
            raise KeyError(name)
        return self.arm

    # ---- the RSL-RL wrapper's side
    def get_observations(self):
        return torch.zeros(self.num_envs, 3)

    def step(self, action):
        self.t += 1
        self.episode_length_buf += 1
        self.arm.apply(action)
        if self.t == 3:  # another episode's start pose lands in the term's buffers
            self.term.ref_obj_pos_w[:] = 9.0
            self.term.ref_obj_quat_w[:] = torch.tensor([0.0, 0.0, 0.0, 1.0])
        dones = torch.tensor([False, False, self.t == 2, False])
        return self.get_observations(), None, dones, {}

    # ---- the env's side
    def on_goal(self):
        return [self.t >= 3, False, self.t >= 2, True]

    def state(self, _uenv=None) -> dict:
        n = self.num_envs
        goal = self.on_goal()
        if self.primitive == "transport":
            target = self.term.target_w
            far = torch.tensor([0.3, 0.3, 0.0])
            pos = torch.stack([target[i] if goal[i] else target[i] + far for i in range(n)])
            turn = torch.tensor(
                primitives.quat_from_rotvec(np.array([0.0, 0.0, 0.1 * self.t])), dtype=torch.float32
            )
            quat = torch.stack([_torch_quat_mul(turn, self.ref_quat[i]) for i in range(n)])
        else:
            pos = self.ref_pos + torch.tensor([0.01 * self.t, 0.0, 0.0])
            tilt = torch.tensor(
                primitives.quat_from_rotvec(np.array(AXIS3) * math.radians(45.0)),
                dtype=torch.float32,
            )
            quat = torch.stack(
                [
                    _torch_quat_mul(tilt, self.ref_quat[i]) if goal[i] else self.ref_quat[i]
                    for i in range(n)
                ]
            )
        return {
            "ee_pos": pos.clone(),
            "gripper_width": torch.full((n,), 0.048),
            "gripper_closed": torch.ones(n, dtype=torch.bool),
            "obj_pos": pos,
            "obj_quat": quat,
            "object_width": torch.full((n,), 0.048),
        }


def _torch_quat_mul(a, b):
    return torch.tensor(
        primitives.quat_mul(a.numpy().astype(float), b.numpy().astype(float)), dtype=torch.float32
    )


class _FakePolicy:
    def __init__(self):
        self.resets = 0

    def __call__(self, obs):
        return torch.tensor([RUN_ACTION] * obs.shape[0])

    def reset(self, dones):
        self.resets += 1


@unittest.skipUnless(HAVE_TORCH, "needs torch (the in-image half runs these)")
class RunEvalTest(unittest.TestCase):
    """What `_run` does after building the env and the policy, flag off and flag on."""

    def run_eval(self, primitive: str, off_axis: bool, env=None, **over):
        import contextlib
        import io

        env = env or _FakeRunEnv(primitive)
        task = lab.TRANSPORT_TASK if primitive == "transport" else lab.TILT_TASK
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        out = Path(self.tmp.name) / "sub" / "result.json"
        args = cli_args("/checkpoints/m.pt", task=task, off_axis=off_axis, out=str(out), **over)
        buf = io.StringIO()
        policy = _FakePolicy()
        with contextlib.redirect_stdout(buf):
            rc = pe.run_eval(env, env, policy, args, "val", primitive, env.state)
        self.assertEqual(rc, 0)
        self.assertEqual(policy.resets, 5)
        return env, json.loads(out.read_text()), out, buf.getvalue()

    def test_without_the_flag_the_summary_is_exactly_the_default_one(self):
        for primitive in pe.PRIMITIVES:
            env, summary, out, printed = self.run_eval(primitive, off_axis=False)
            self.assertEqual(set(summary), DEFAULT_RUN_KEYS, primitive)
            self.assertEqual(env.term_calls, [])  # the diagnostic was not even built
            self.assertEqual(sorted(f.name for f in out.parent.iterdir()), ["result.json"])
            self.assertNotIn("OFF_AXIS", printed)
            self.assertNotIn("oa_", printed)
            self.assertNotIn("CHECKPOINT_SHA256", printed)
            lines = [line.split(":")[0] for line in printed.splitlines()]
            self.assertEqual(
                lines, ["PRIMITIVE_EVAL_SUMMARY", "PRIMITIVE_EVAL_TRACKING", "PRIMITIVE_EVAL_OK"]
            )
            tracking = json.loads(printed.splitlines()[1].split(": ", 1)[1])
            self.assertEqual(set(tracking["tags"]), TRACKING_TAGS)
            self.assertEqual(set(tracking["metrics"]), TRACKING_METRICS)
            self.assertEqual(json.loads(printed.splitlines()[0].split(": ", 1)[1]), summary)
            # the score of the table in _FakeRunEnv: env 0 and 3 succeed, env 2 ended early
            self.assertEqual(
                (summary["episodes"], summary["successes"], summary["early_done"],
                 summary["ever_success"], summary["held_final"]),
                (4, 2, 1, 2, 3),
            )  # fmt: skip
            self.assertEqual((summary["split"], summary["prereg"], summary["seed"]),
                             ("val", "none", 1_000_000))  # fmt: skip

    def test_an_early_ended_env_that_succeeds_later_never_counts_as_ever_success(self):
        for primitive in pe.PRIMITIVES:
            env = _FakeRunEnv(primitive)
            policy = _FakePolicy()

            def step(env=env, policy=policy):
                return env.step(policy(env.get_observations()))[2]

            result = pe.rollout(env, primitive, step, env.state)
            self.assertEqual(result["early"].tolist(), [False, False, True, False])
            self.assertEqual(result["success"].tolist(), [True, False, False, True])
            # env 2 is on the goal from step 2 on, but that is the NEXT episode in its slot
            self.assertEqual(result["ever"].tolist(), [True, False, False, True], primitive)
            self.assertEqual(pe.summarise(primitive, result)["ever_success"], 2)

    def test_with_the_flag_only_the_diagnostic_fields_are_added_and_the_score_is_the_same(self):
        for primitive in pe.PRIMITIVES:
            _, plain, _, _ = self.run_eval(primitive, off_axis=False)
            env, summary, out, printed = self.run_eval(
                primitive, off_axis=True, verified_sha256="ab" * 32
            )
            self.assertEqual(
                set(summary) - DEFAULT_RUN_KEYS, {"off_axis", "off_axis_run", "checkpoint_sha256"}
            )
            for key in DEFAULT_RUN_KEYS - {"eval_s"}:
                self.assertEqual(summary[key], plain[key], (primitive, key))
            self.assertEqual(env.term_calls, [pe.ARM_ACTION_TERM])
            self.assertEqual(
                sorted(f.name for f in out.parent.iterdir()), ["result.json", "result.npz"]
            )
            run = summary["off_axis_run"]
            self.assertEqual(run["per_episode_file"], str(out.with_suffix(".npz")))
            self.assertEqual(run["per_episode_sha256"], pe.file_sha256(out.with_suffix(".npz")))
            self.assertTrue(
                pe.off_axis_reproduces(
                    summary["off_axis"], pe.load_per_episode(out.with_suffix(".npz"))
                )
            )
            self.assertEqual(run["arm_action_readback_max_abs_diff"], 0.0)
            self.assertIn("PRIMITIVE_EVAL_OFF_AXIS: 3/4 episodes in the statistics", printed)
            oa = summary["off_axis"]
            self.assertEqual(
                (oa["episodes"], oa["successes"], oa["early_done"], oa["nonfinite"], oa["used"]),
                (4, 2, 1, 0, 3),
            )

    def test_the_observer_reaches_the_rollout_and_reads_the_start_pose_copies(self):
        # transport: 0.1 rad about world z per step from the START orientation -> 0.5 at the
        # scored step for a full episode, 0.1 for env 2 (one own step). The term's buffers are
        # overwritten at step 3; a live reference would measure from the new orientation.
        _, _, out, _ = self.run_eval("transport", off_axis=True)
        cols = pe.load_per_episode(out.with_suffix(".npz"))
        self.assertEqual(cols["steps"].tolist(), [5, 5, 1, 5])  # every scored step was seen
        np.testing.assert_allclose(cols["rot_angle_final"], [0.5, 0.5, 0.1, 0.5], atol=1e-5)
        np.testing.assert_allclose(cols["rot_final"][0], [0.0, 0.0, 0.5], atol=1e-5)
        np.testing.assert_allclose(cols["rot_angle_peak"], [0.5, 0.5, 0.1, 0.5], atol=1e-5)
        # tilt: 1 cm per step along world x from the START position (not from the origin, not
        # from the overwritten buffer); 45 deg about the commanded axis where the goal is met
        _, _, out, _ = self.run_eval("tilt", off_axis=True)
        cols = pe.load_per_episode(out.with_suffix(".npz"))
        np.testing.assert_allclose(cols["disp_final"][:, 0], [0.05, 0.05, 0.01, 0.05], atol=1e-6)
        np.testing.assert_allclose(cols["disp_final"][:, 1:], 0.0, atol=1e-6)
        np.testing.assert_allclose(cols["disp_norm_peak"], [0.05, 0.05, 0.01, 0.05], atol=1e-6)
        np.testing.assert_allclose(
            cols["tilt_angle_final"], [math.radians(45.0), 0.0, 0.0, math.radians(45.0)], atol=1e-5
        )
        np.testing.assert_allclose(cols["offaxis_angle_peak"], 0.0, atol=1e-5)
        np.testing.assert_allclose(cols["params"][:, 2], math.radians(45.0), atol=1e-6)

    def test_the_arm_action_recorded_is_the_processed_one(self):
        env, summary, out, _ = self.run_eval("tilt", off_axis=True)
        cols = pe.load_per_episode(out.with_suffix(".npz"))
        for i in range(4):
            np.testing.assert_allclose(cols["action_mean"][i], RUN_PROCESSED, atol=1e-6)
            np.testing.assert_allclose(cols["action_peak"][i], np.abs(RUN_PROCESSED), atol=1e-6)
        self.assertEqual(cols["action_bound_steps"].tolist(), [5.0, 5.0, 1.0, 5.0])  # rx on 0.6
        self.assertFalse(np.allclose(cols["action_peak"][0], np.abs(RUN_ACTION[:6])))  # not raw
        self.assertEqual(summary["off_axis_run"]["arm_action_scale"], list(lab.ARM_ACTION_SCALE))
        self.assertEqual(summary["off_axis_run"]["arm_action_max_delta"], list(lab.ARM_MAX_DELTA))
        # the accessor itself: the term's processed tensor, not its raw one
        obs = pe.off_axis_observer(env, "tilt", True)
        self.assertTrue(torch.equal(obs.arm_action(), env.arm.processed_actions))
        self.assertFalse(torch.equal(obs.arm_action(), env.arm.raw_actions))
        self.assertIsNone(pe.off_axis_observer(env, "tilt", False))

    def test_a_term_whose_processed_action_is_not_the_contract_stops_the_run(self):
        env = _FakeRunEnv("transport", processed_is_raw=True)
        with self.assertRaisesRegex(RuntimeError, "not the processed action"):
            self.run_eval("transport", off_axis=True, env=env)
        # the same term is no obstacle to a plain evaluation: it does not look at it
        env = _FakeRunEnv("transport", processed_is_raw=True)
        _, summary, _, _ = self.run_eval("transport", off_axis=False, env=env)
        self.assertEqual(set(summary), DEFAULT_RUN_KEYS)

    def test_start_pose_references_are_copies_of_the_term_buffers(self):
        env = _FakeRunEnv("tilt")
        obs = pe.off_axis_observer(env, "tilt", True)
        for mine, theirs in (
            (obs.ref_pos, env.term.ref_obj_pos_w),
            (obs.ref_quat, env.term.ref_obj_quat_w),
            (obs.params, env.term.command),
        ):
            self.assertTrue(torch.equal(mine, theirs))
            self.assertIsNot(mine, theirs)
            before = mine.clone()
            theirs += 1.0
            self.assertTrue(torch.equal(mine, before))
        np.testing.assert_allclose(obs.ref_pos.numpy(), np.array(RUN_REF_POS), atol=1e-6)

    def test_run_is_only_kit_construction_around_run_eval(self):
        src = (HERE / "primitive_eval.py").read_text()
        body = src[src.index("def _run(") : src.index('if __name__ == "__main__":')]
        self.assertIn("rc = run_eval(", body)
        for moved in ("off_axis", "OffAxis", "rollout(", "summarise(", "json.dumps", "observer"):
            self.assertNotIn(moved, body, moved)  # nothing of the gate or the wiring is left here
        self.assertIn("primitive_mdp.sim_state,", body)
        self.assertIn("clip_actions=agent_cfg.clip_actions,", body)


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


# --------------------------------------------------------------------------- #
# t_c1c4c41e: the hold-still baseline, the v2 hand-written reward terms, their tracking.
# --------------------------------------------------------------------------- #
import primitive_reward_v2 as rv2  # noqa: E402

Q_START = primitives.quat_from_rotvec(np.array([0.3, -0.2, 0.5]))  # not the identity
P_START = np.array([0.52, -0.07, 0.24])  # not the origin


class _V2Env:
    """What a v2 reward term reads: the object's pose and the command term's start pose."""

    def __init__(self, pos, quat, ref_pos, ref_quat):
        data = types.SimpleNamespace(root_pos_w=pos, root_quat_w=quat)
        self.scene = {"object": types.SimpleNamespace(data=data)}
        self.term = types.SimpleNamespace(ref_obj_pos_w=ref_pos, ref_obj_quat_w=ref_quat)
        self.asked = []
        self.command_manager = types.SimpleNamespace(get_term=self._get_term)

    def _get_term(self, name):
        self.asked.append(name)
        return self.term


def v2_rows(rotvecs, offsets):
    """One env per row: the start pose turned by a WORLD-frame rotation vector and moved."""
    quat = np.array([primitives.quat_mul(primitives.quat_from_rotvec(np.array(r)), Q_START)
                     for r in rotvecs])  # fmt: skip
    pos = P_START + np.array(offsets, dtype=float)
    n = len(rotvecs)
    return _V2Env(pos, quat, np.tile(P_START, (n, 1)), np.tile(Q_START, (n, 1)))


def _same_rotation(test, q, q_ref, atol=1e-5):
    """q and -q are one rotation."""
    q, q_ref = np.asarray(q, dtype=float), np.asarray(q_ref, dtype=float)
    test.assertLess(min(np.abs(q - q_ref).max(), np.abs(q + q_ref).max()), atol, (q, q_ref))


@unittest.skipUnless(HAVE_ISAACLAB and HAVE_TORCH, "needs Isaac Lab + torch (brainstack-isaaclab)")
class HeldTargetTest(unittest.TestCase):
    """`primitive_mdp.TcpDeltaPoseAction` holds the commanded target (DECISIONS D34): a zero
    action keeps it where it was anchored for a whole episode while the measured TCP sags
    under it; a delta moves it by exactly the (bounded) delta; a reset re-anchors only the
    reset envs, on the pose from fresh forward kinematics. The real term class and Isaac Lab's
    own DifferentialIKController, on a stand-in for the simulator's pose readings."""

    N = 3
    SAG = np.array([0.4e-3, -0.2e-3, -1.3e-4])  # m per step, measured creep (D33 baseline)
    TILT = np.array([0.0, 1.0e-3, 0.0])  # rad per step about y

    def setUp(self):
        import primitive_mdp
        from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg

        self.mdp = primitive_mdp
        cls = primitive_mdp.TcpDeltaPoseAction
        term = cls.__new__(cls)  # no env: the attributes __init__ would build, by hand
        n = self.N
        term._raw_actions = torch.zeros(n, 6)
        term._processed_actions = torch.zeros(n, 6)
        term._scale = torch.tensor(lab.ARM_ACTION_SCALE)
        term._max_delta = torch.tensor(lab.ARM_MAX_DELTA).expand(n, 6)
        term._ik_controller = DifferentialIKController(
            DifferentialIKControllerCfg(
                command_type="pose", use_relative_mode=True, ik_method="dls"
            ),
            n,
            "cpu",
        )
        term._init_hold(n, "cpu")
        self.pos = np.array([[0.45, 0.0, 0.40], [0.50, 0.10, 0.35], [0.40, -0.15, 0.45]])
        self.quat = np.array(
            [
                primitives.quat_from_rotvec(np.array(r))
                for r in ([3.1, 0.0, 0.0], [3.0, 0.3, 0.0], [2.9, 0.0, 0.4])
            ]
        )
        self.fresh_calls = 0

        def fresh():
            self.fresh_calls += 1
            return self._measured()

        # the measured pose: what forward kinematics gives NOW (fresh) ...
        term._fresh_frame_pose = fresh
        # ... and what the cached buffers give (stale after a reset): never the anchor
        term._compute_frame_pose = lambda: (
            torch.tensor(self.pos + 0.05, dtype=torch.float32),
            torch.tensor(self.quat, dtype=torch.float32),
        )
        self.term = term

    def _measured(self):
        return (
            torch.tensor(self.pos, dtype=torch.float32),
            torch.tensor(self.quat, dtype=torch.float32),
        )

    def _sag(self):
        """One control step of the arm giving way under the object: pose and tilt creep."""
        self.pos = self.pos + self.SAG
        d = primitives.quat_from_rotvec(self.TILT)
        self.quat = np.array([primitives.quat_mul(d, q) for q in self.quat])

    def _target(self):
        c = self.term._ik_controller
        return c.ee_pos_des.numpy().astype(float), c.ee_quat_des.numpy().astype(float)

    def _step(self, raw):
        self.term.process_actions(torch.as_tensor(raw, dtype=torch.float32).expand(self.N, 6))
        self._sag()
        return self._target()

    def test_zero_action_keeps_the_target_fixed_for_a_full_episode(self):
        anchor_pos, anchor_quat = self.pos.copy(), self.quat.copy()
        for step in range(250):  # a full episode: 5 s at 50 Hz
            pos, quat = self._step(np.zeros(6))
            np.testing.assert_allclose(pos, anchor_pos, atol=1e-6, err_msg=f"step {step}")
            for i in range(self.N):
                _same_rotation(self, quat[i], anchor_quat[i])
        # the measured pose did move (> 30 mm, > 14 deg): holding is not "nothing moved"
        self.assertGreater(np.linalg.norm(self.pos - anchor_pos, axis=1).min(), 0.03)
        self.assertEqual(self.fresh_calls, 1)  # anchored once, at the first step
        np.testing.assert_allclose(self.term.hold_state()["pos"].numpy(), anchor_pos, atol=1e-6)

    def test_a_delta_moves_the_target_by_the_delta_from_the_held_target(self):
        anchor_pos, anchor_quat = self.pos.copy(), self.quat.copy()
        raw = np.array(
            [0.2, -0.4, 0.1, 0.0, 0.0, 0.5]
        )  # x scale = 1 cm, -2 cm, 5 mm, 0.1 rad about z
        d = raw * np.array(lab.ARM_ACTION_SCALE)
        k = 10
        for _ in range(k):
            pos, quat = self._step(raw)
        np.testing.assert_allclose(pos, anchor_pos + k * d[:3], atol=1e-5)
        turn = primitives.quat_from_rotvec(k * d[3:])
        for i in range(self.N):
            _same_rotation(self, quat[i], primitives.quat_mul(turn, anchor_quat[i]))
        # then zero again: it stays where the deltas put it
        for _ in range(20):
            pos2, _ = self._step(np.zeros(6))
        np.testing.assert_allclose(pos2, anchor_pos + k * d[:3], atol=1e-5)

    def test_the_bound_still_applies_to_the_delta(self):
        anchor_pos = self.pos.copy()
        pos, _ = self._step(np.array([100.0, -100.0, 0.0, 0.0, 0.0, 0.0]))
        np.testing.assert_allclose(
            pos - anchor_pos,
            np.tile([lab.ARM_MAX_DELTA[0], -lab.ARM_MAX_DELTA[1], 0.0], (self.N, 1)),
            atol=1e-6,
        )

    def test_a_reset_reanchors_only_the_reset_envs_on_the_fresh_pose(self):
        anchor_pos, anchor_quat = self.pos.copy(), self.quat.copy()
        for _ in range(30):
            self._step(np.zeros(6))
        self.term.reset(torch.tensor([1]))
        self.assertEqual(self.term.hold_state()["anchor"].tolist(), [False, True, False])
        measured_now, measured_quat = self.pos.copy(), self.quat.copy()
        pos, quat = self._step(np.zeros(6))
        np.testing.assert_allclose(pos[[0, 2]], anchor_pos[[0, 2]], atol=1e-6)
        for i in (0, 2):  # 30 mrad of measured tilt since the anchor: not taken over
            _same_rotation(self, quat[i], anchor_quat[i])
        np.testing.assert_allclose(
            pos[1], measured_now[1], atol=1e-6
        )  # fresh, not the cached +5 cm
        _same_rotation(self, quat[1], measured_quat[1])
        self.assertFalse(bool(self.term.hold_state()["anchor"].any()))
        self.term.reset()  # every env
        self.assertTrue(bool(self.term.hold_state()["anchor"].all()))
        self.assertTrue(torch.equal(self.term._raw_actions, torch.zeros(self.N, 6)))

    def test_the_scripted_delta_is_taken_from_the_measured_pose(self):
        # primitive_check's proportional controller: after it, the held target must be the
        # MEASURED pose (+) the intended delta (the pre-D34 meaning), not target (+) delta.
        for _ in range(40):
            self._step(np.zeros(6))  # the measured pose sagged away from the held target
        d = np.array([0.01, -0.02, 0.005, 0.03, -0.05, 0.1])
        st = self.term.hold_state()
        meas_pos, meas_quat = self._measured()
        anchor = torch.tensor([False, True, False])
        delta = torch.tensor(d, dtype=torch.float32).expand(self.N, 6)
        comp = self.mdp.lead_compensated_delta(
            delta, st["pos"], st["quat"], meas_pos, meas_quat, anchor
        )
        self.assertTrue(torch.equal(comp[1], delta[1]))  # re-anchoring env: unchanged
        self.term._anchor[:] = False
        self.term.process_actions(comp / torch.tensor(lab.ARM_ACTION_SCALE))
        pos, quat = self._target()
        turn = primitives.quat_from_rotvec(d[3:])
        for i in (0, 2):
            np.testing.assert_allclose(pos[i], self.pos[i] + d[:3], atol=1e-5)
            _same_rotation(self, quat[i], primitives.quat_mul(turn, self.quat[i]), atol=1e-4)
        self.assertGreater(float(np.abs(comp[0, :3].numpy() - d[:3]).max()), 5e-3)

    def test_hold_state_is_a_copy_and_restores_exactly(self):
        for _ in range(5):
            self._step(np.array([0.1, 0.0, 0.0, 0.0, 0.2, 0.0]))
        saved = self.term.hold_state()
        for _ in range(5):
            after, _ = self._step(np.array([0.0, 0.3, 0.0, 0.0, 0.0, 0.0]))
        self.assertGreater(float(np.abs(after - saved["pos"].numpy()).max()), 0.05)
        self.term.reanchor()  # live flags all set: the restore must clear them again
        self.term.set_hold_state(saved)
        state = self.term.hold_state()
        for key in ("pos", "quat", "anchor"):
            self.assertTrue(torch.equal(state[key], saved[key]), key)
        self.term.reanchor(torch.tensor([2]))
        self.assertFalse(bool(saved["anchor"].any()))  # the saved copy is not the live flag

    def test_fresh_frame_pose_is_the_tcp_in_the_root_frame(self):
        # The hand from fresh forward kinematics (world), the root rotated and moved in the
        # world: TCP = root^-1 * hand * offset, as Isaac Lab's _compute_frame_pose does it.
        mdp = self.mdp
        root_pos, root_rv = np.array([1.0, -2.0, 0.1]), np.array([0.0, 0.0, 0.7])
        hand_pos, hand_rv = np.array([1.3, -1.8, 0.6]), np.array([2.9, 0.2, -0.3])
        root_q, hand_q = primitives.quat_from_rotvec(root_rv), primitives.quat_from_rotvec(hand_rv)
        links = torch.zeros(1, 3, 7)
        links[0, 2] = torch.tensor([*hand_pos, *hand_q], dtype=torch.float32)

        class _W:
            def __init__(self, a):
                self.torch = torch.tensor(np.asarray(a), dtype=torch.float32)[None]

        asset = types.SimpleNamespace(
            data=types.SimpleNamespace(root_pos_w=_W(root_pos), root_quat_w=_W(root_q))
        )
        cls = mdp.TcpDeltaPoseAction
        term = cls.__new__(cls)
        term._asset, term._body_idx = asset, 2
        term.cfg = types.SimpleNamespace(body_offset=object())
        term._offset_pos = torch.tensor([lab.TCP_OFFSET])
        term._offset_rot = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
        real = mdp.fresh_link_poses
        mdp.fresh_link_poses = lambda robot: links
        try:
            pos, quat = term._fresh_frame_pose()
        finally:
            mdp.fresh_link_poses = real
        rinv = primitives.quat_conj(root_q)
        tcp_w = hand_pos + primitives.quat_apply(hand_q, np.array(lab.TCP_OFFSET))
        want_pos = primitives.quat_apply(rinv, tcp_w - root_pos)
        want_quat = primitives.quat_mul(rinv, hand_q)
        np.testing.assert_allclose(pos.numpy()[0], want_pos, atol=1e-5)
        _same_rotation(self, quat.numpy()[0], want_quat)


class RewardV2TermTest(unittest.TestCase):
    """The two new terms: zero at the start pose, tanh scale, sign through the weight."""

    def test_constants_are_the_written_ones(self):
        self.assertEqual(lab.REWARD_TAG_V2, "handwritten-v2")
        self.assertEqual(lab.REWARD_TAG_V2B, "handwritten-v2b")
        self.assertEqual(
            lab.REWARD_TAGS,
            (
                "handwritten",
                "handwritten-v2",
                "handwritten-v2b",
                "handwritten-v2c",
                "handwritten-push-v2",
            ),
        )
        self.assertEqual(
            lab.REWARD_V2,
            {
                "transport": {"term": "orientation_hold", "weight": -1.0, "std": 0.25},
                "tilt": {"term": "drift_fine", "weight": -2.0, "std": 0.02},
            },
        )
        self.assertEqual(  # variant 2 (D35): same terms, other weight / std
            lab.REWARD_V2B,
            {
                "transport": {"term": "orientation_hold", "weight": -2.0, "std": 0.15},
                "tilt": {"term": "drift_fine", "weight": -0.5, "std": 0.02},
            },
        )
        self.assertEqual(
            lab.REWARD_V2_SPECS,
            {
                "handwritten-v2": lab.REWARD_V2,
                "handwritten-v2b": lab.REWARD_V2B,
                "handwritten-v2c": lab.REWARD_V2C,
                "handwritten-push-v2": lab.REWARD_PUSH_V2,
            },
        )
        self.assertEqual(lab.REWARD_TAG, "handwritten")  # the default did not move

    def test_variant_2_penalties_have_the_written_size_and_stay_below_holding(self):
        tr, ti = lab.REWARD_V2B["transport"], lab.REWARD_V2B["tilt"]
        deg = math.radians
        env = v2_rows([(0, 0, 0), (0, 0, deg(5)), (0, 0, deg(11.1))], [(0, 0, 0)] * 3)
        pen = tr["weight"] * rv2.orientation_hold(env, std=tr["std"])
        self.assertEqual(pen[0], 0.0)
        np.testing.assert_allclose(pen[1:], [-1.04791, -1.71906], atol=1e-4)
        # stronger than variant 1 where variant 1 stopped (11.1 deg) and at the 5 deg limit
        v1 = lab.REWARD_V2["transport"]
        pen1 = v1["weight"] * rv2.orientation_hold(env, std=v1["std"])
        self.assertTrue(np.all(pen[1:] < pen1[1:]))
        env = v2_rows([(0, 0, 0)] * 3, [(0, 0, 0), (0.010, 0, 0), (0, 0.041, 0)])
        pen = ti["weight"] * rv2.position_hold(env, std=ti["std"])
        self.assertEqual(pen[0], 0.0)
        np.testing.assert_allclose(pen[1:], [-0.23106, -0.48370], atol=1e-4)
        # D35: the tilt hold penalties together (off_axis 0.5, drift 0.5, fine) at most 1.5 per
        # step (the reference's 1.0 trained; variant 1's 3.0 taught PPO to drop the object)
        self.assertLessEqual(0.5 + 0.5 + abs(ti["weight"]), 1.5)
        self.assertGreater(0.5 + 0.5 + abs(lab.REWARD_V2["tilt"]["weight"]), 1.5)
        for spec in (tr, ti):
            self.assertLess(spec["weight"], 0)
            self.assertGreater(spec["std"], 0)

    def test_orientation_hold_is_zero_at_the_start_pose_and_tanh_of_the_angle(self):
        std = lab.REWARD_V2["transport"]["std"]
        angles = [0.0, 0.05, std, 1.0, 2.5]
        axes = [(0, 0, 1), (1, 0, 0), (0, 1, 0), (0.6, 0.0, 0.8), (0, 0, -1)]
        env = v2_rows(
            [np.array(u) * a for u, a in zip(axes, angles, strict=True)],
            [(0.3, -0.2, 0.1)] * 5,  # a transport MOVES the object: no orientation penalty for it
        )
        got = rv2.orientation_hold(env, std=std)
        np.testing.assert_allclose(got, np.tanh(np.array(angles) / std), atol=1e-9)
        self.assertEqual(got[0], 0.0)  # exactly zero, whatever the start orientation is
        self.assertAlmostEqual(float(got[2]), math.tanh(1.0), places=9)  # the scale
        self.assertTrue(np.all(np.diff(got) > 0) and got[-1] < 1.0)  # grows, saturates below 1
        self.assertEqual(env.asked, ["primitive"])
        # measured from the START orientation: against the identity the first row is not 0
        wrong = rv2.rotation_from_start(
            env.scene["object"].data.root_quat_w, np.array([[0.0, 0, 0, 1]] * 5)
        )
        self.assertGreater(wrong[0], 0.5)
        # q and -q are one orientation
        env.scene["object"].data.root_quat_w = -env.scene["object"].data.root_quat_w
        np.testing.assert_allclose(rv2.orientation_hold(env, std=std), got, atol=1e-9)

    def test_position_hold_is_zero_at_the_start_pose_and_tanh_of_the_distance(self):
        std = lab.REWARD_V2["tilt"]["std"]
        offsets = [(0, 0, 0), (0.005, 0, 0), (0, -std, 0), (0, 0.03, 0.04), (0.2, 0.1, -0.1)]
        dist = np.linalg.norm(np.array(offsets, dtype=float), axis=1)
        env = v2_rows([(0.4, 0.3, 0.0)] * 5, offsets)  # a tilt TURNS the object: no penalty for it
        got = rv2.position_hold(env, std=std)
        np.testing.assert_allclose(got, np.tanh(dist / std), atol=1e-9)
        self.assertEqual(got[0], 0.0)
        self.assertAlmostEqual(float(got[2]), math.tanh(1.0), places=9)
        self.assertTrue(np.all(np.diff(got) > 0) and got[-1] <= 1.0)
        np.testing.assert_allclose(
            rv2.position_hold(env, std=0.10), np.tanh(dist / 0.10), atol=1e-9
        )
        self.assertEqual(env.asked, ["primitive", "primitive"])
        # measured from the START position, not from the origin
        self.assertGreater(rv2.displacement_from_start(P_START[None], np.zeros((1, 3)))[0], 0.5)

    def test_the_weighted_terms_are_penalties_of_the_written_size(self):
        tr, ti = lab.REWARD_V2["transport"], lab.REWARD_V2["tilt"]
        deg = math.radians
        env = v2_rows([(0, 0, 0), (0, 0, deg(5)), (0, 0, deg(22.7))], [(0, 0, 0)] * 3)
        pen = tr["weight"] * rv2.orientation_hold(env, std=tr["std"])
        self.assertEqual(pen[0], 0.0)
        self.assertTrue(np.all(pen[1:] < 0) and pen[2] < pen[1])  # a penalty that grows
        np.testing.assert_allclose(pen[1:], [-0.33555, -0.91934], atol=1e-4)
        env = v2_rows([(0, 0, 0)] * 3, [(0, 0, 0), (0.010, 0, 0), (0, 0.041, 0)])
        pen = ti["weight"] * rv2.position_hold(env, std=ti["std"])
        self.assertEqual(pen[0], 0.0)
        self.assertTrue(np.all(pen[1:] < 0) and pen[2] < pen[1])
        np.testing.assert_allclose(pen[1:], [-0.92423, -1.93479], atol=1e-4)
        for spec in (tr, ti):
            self.assertLess(spec["weight"], 0)
            self.assertGreater(spec["std"], 0)

    def test_a_non_positive_scale_is_refused(self):
        for std in (0.0, -0.1, float("nan")):
            with self.assertRaises(ValueError):
                rv2.saturating(np.array([0.1]), std)

    def test_the_terms_need_no_isaac_lab(self):
        tree = ast.parse((HERE / "primitive_reward_v2.py").read_text())
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add((node.module or "").split(".")[0])
        self.assertEqual(
            imported - {"__future__", "sys", "pathlib", "numpy", "torch"}, {"primitive_eval"}
        )


class HoldStillArgsTest(unittest.TestCase):
    """The baseline is one policy among two: a checkpoint, or hold-still with the diagnostic."""

    def hold(self, **over):
        base = dict(hold_still=True, off_axis=True, reward="none")
        base.update(over)
        return cli_args(base.pop("checkpoint", None), **base)

    def test_one_policy_per_evaluation(self):
        self.assertIsNone(pe.check_policy_args(cli_args("/checkpoints/m.pt")))
        self.assertIsNone(pe.check_policy_args(cli_args("/checkpoints/m.pt", hold_still=False)))
        self.assertIsNone(pe.check_policy_args(self.hold()))
        self.assertIn("--checkpoint is required", pe.check_policy_args(cli_args(None)))
        for bad, why in (
            (self.hold(checkpoint="/checkpoints/m.pt"), "takes no --checkpoint"),
            (self.hold(checkpoint_sha256="ab" * 32), "takes no --checkpoint"),
            (self.hold(off_axis=False), "needs --off-axis"),
            (self.hold(reward="handwritten"), "--reward none"),
            (self.hold(reward="handwritten-v2"), "--reward none"),
        ):
            self.assertIn(why, pe.check_policy_args(bad))

    def test_the_generator_arm_term_is_for_the_baseline_only(self):
        # t_b178938a
        self.assertIsNone(pe.check_policy_args(self.hold(arm_term="generator")))
        self.assertIsNone(pe.check_policy_args(self.hold(arm_term="primitive")))
        self.assertIn(
            "hold-still baseline only",
            pe.check_policy_args(cli_args("/checkpoints/m.pt", arm_term="generator")),
        )
        self.assertIn("--arm-term must be", pe.check_policy_args(self.hold(arm_term="stock")))
        self.assertEqual(pe.arm_term(cli_args(None)), "primitive")  # absent = the env's own

    def test_the_built_term_class_is_checked_exactly(self):
        class TcpDifferentialIKAction:
            pass

        class TcpDeltaPoseAction(TcpDifferentialIKAction):  # a subclass is another term
            pass

        for cls in (TcpDifferentialIKAction, TcpDeltaPoseAction):
            cls.__module__ = "ik_actions" if cls is TcpDifferentialIKAction else "primitive_mdp"
            cls.__qualname__ = cls.__name__
        want = "ik_actions.TcpDifferentialIKAction"
        self.assertEqual(pe.check_arm_term_class(TcpDifferentialIKAction(), want), want)
        with self.assertRaisesRegex(RuntimeError, "primitive_mdp.TcpDeltaPoseAction"):
            pe.check_arm_term_class(TcpDeltaPoseAction(), want)

    def test_the_baseline_has_no_file_to_hash(self):
        with mock.patch.object(pe, "file_sha256", side_effect=AssertionError("hashed")):
            with mock.patch.object(
                pe, "readme_checkpoint_sha256", side_effect=AssertionError("README read")
            ):
                self.assertIsNone(pe.checkpoint_gate(self.hold()))

    def test_main_refuses_a_mixed_request_before_kit(self):
        import contextlib
        import io

        for args, why in (
            (self.hold(off_axis=False), "needs --off-axis"),
            (self.hold(checkpoint="/checkpoints/m.pt"), "takes no --checkpoint"),
            (self.hold(reward="handwritten"), "--reward none"),
            (cli_args(None), "--checkpoint is required"),
        ):
            out = io.StringIO()
            with (
                mock.patch.object(pe, "_parse", return_value=args),
                contextlib.redirect_stdout(out),
            ):
                self.assertEqual(pe.main(), 2, why)
            self.assertIn("PRIMITIVE_EVAL_FAIL", out.getvalue())
            self.assertIn(why, out.getvalue())
        # a test-split seed is refused for the baseline too
        out = io.StringIO()
        args = self.hold(seed=splits.seed_for("test_id", 0))
        with mock.patch.object(pe, "_parse", return_value=args), contextlib.redirect_stdout(out):
            self.assertEqual(pe.main(), 2)

    def test_the_flag_is_off_by_default_and_run_holds_no_flag(self):
        tree = ast.parse((HERE / "primitive_eval.py").read_text())
        calls = [
            n for n in ast.walk(tree)
            if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"
            and n.args and getattr(n.args[0], "value", "") == "--hold-still"
        ]  # fmt: skip
        self.assertEqual(len(calls), 1)
        kw = {k.arg: getattr(k.value, "value", None) for k in calls[0].keywords}
        self.assertEqual(kw.get("action"), "store_true")
        src = (HERE / "primitive_eval.py").read_text()
        body = src[src.index("def _run(") : src.index('if __name__ == "__main__":')]
        self.assertIn("policy = policy_for(args, uenv, load)", body)
        self.assertNotIn("hold_still", body)
        self.assertNotIn("HoldStill", body)
        main = src[src.index("def main() -> int:") : src.index("def _run(")]
        self.assertLess(main.index("check_policy_args(args)"), main.index("import primitive_envs"))

    def test_tracking_payload_names_the_baseline(self):
        oa = pe.off_axis_summary("tilt", offaxis_tilt_run())
        payload = pe.tracking_payload(
            plain_summary(off_axis=oa, policy=pe.HOLD_STILL, reward="none", checkpoint=None)
        )
        self.assertEqual(payload["tags"]["policy"], "hold-still")
        self.assertEqual(payload["tags"]["actions"], "constant")
        self.assertEqual(payload["tags"]["reward"], "none")
        self.assertNotIn("checkpoint_sha256", payload["tags"])
        self.assertNotIn("policy", pe.tracking_payload(plain_summary(off_axis=oa))["tags"])


class ReadmeLabelTest(unittest.TestCase):
    V1 = ("1" * 64, "2" * 64)
    V2 = ("a" * 64, "b" * 64)

    def readme(self, tmp, v2=True) -> Path:
        text = (
            f"| | transport | tilt |\n|---|---|---|\n| sha256 | `{self.V1[0]}` | `{self.V1[1]}` |\n"
        )
        if v2:
            text += (
                "\ntext\n\n| handwritten-v2 | transport | tilt |\n|---|---|---|\n"
                f"| sha256 | `{self.V2[0]}` | `{self.V2[1]}` |\n"
            )
        path = Path(tmp) / "README.md"
        path.write_text(text)
        return path

    def test_each_teacher_has_its_own_table(self):
        self.assertEqual(pe.readme_label("handwritten"), "")
        self.assertEqual(pe.readme_label("handwritten-v2"), "handwritten-v2")
        with tempfile.TemporaryDirectory() as tmp:
            readme = self.readme(tmp)
            self.assertEqual(pe.readme_checkpoint_sha256("transport", readme), self.V1[0])
            self.assertEqual(pe.readme_checkpoint_sha256("tilt", readme), self.V1[1])
            self.assertEqual(
                pe.readme_checkpoint_sha256("transport", readme, "handwritten-v2"), self.V2[0]
            )
            self.assertEqual(
                pe.readme_checkpoint_sha256("tilt", readme, "handwritten-v2"), self.V2[1]
            )
            readme = self.readme(tmp, v2=False)  # no v2 table: a v2 run has no listed hash
            with self.assertRaisesRegex(pe.CheckpointMismatch, "handwritten-v2"):
                pe.readme_checkpoint_sha256("tilt", readme, "handwritten-v2")

    def test_the_gate_reads_the_table_of_the_runs_reward(self):
        with tempfile.TemporaryDirectory() as tmp:
            readme = self.readme(tmp)
            ckpt = Path(tmp) / "model.pt"
            ckpt.write_bytes(b"weights")
            real = pe.readme_checkpoint_sha256
            with mock.patch.object(
                pe, "readme_checkpoint_sha256", lambda p, r=None, label="": real(p, readme, label)
            ):
                with self.assertRaisesRegex(pe.CheckpointMismatch, self.V1[1]):
                    pe.checkpoint_gate(cli_args(ckpt, off_axis=True))
                with self.assertRaisesRegex(pe.CheckpointMismatch, self.V2[1]):
                    pe.checkpoint_gate(cli_args(ckpt, off_axis=True, reward="handwritten-v2"))


def v2c_rows(offsets, counter):
    """`v2_rows` (object turned, as a tilt does) at training env step `counter`."""
    env = v2_rows([(0.4, 0.3, 0.0)] * len(offsets), offsets)
    env.common_step_counter = counter
    return env


class RewardV2cTermTest(unittest.TestCase):
    """Variant 3, tilt only (D37): the displacement penalties ramp in from 0 by the env step
    counter, and a linear displacement term keeps a gradient where tanh is saturated."""

    SPEC = lab.REWARD_V2C["tilt"]

    def test_constants_are_the_written_ones(self):
        self.assertEqual(lab.REWARD_TAG_V2C, "handwritten-v2c")
        self.assertEqual(
            lab.REWARD_V2C,
            {
                "tilt": {
                    "ramp_steps": 12_000,
                    "drift": {"weight": -0.5, "std": 0.10},
                    "drift_fine": {"weight": -0.5, "std": 0.02},
                    "drift_linear": {"weight": -10.0},
                }
            },
        )
        self.assertNotIn("transport", lab.REWARD_V2C)  # transport keeps variant 1 (D36)
        # the ramp ends at PPO iteration 500 of 1500 (24 env steps each): full weight for 2/3
        self.assertEqual(self.SPEC["ramp_steps"], 500 * 24)
        self.assertLess(self.SPEC["ramp_steps"], 1500 * 24 / 2)  # the D35 runs' 1500 iterations
        # the two tanh terms are the reference's drift and variant 2's drift_fine
        self.assertEqual(
            self.SPEC["drift_fine"], {k: lab.REWARD_V2B["tilt"][k] for k in ("weight", "std")}
        )

    def test_ramp_is_zero_at_the_start_linear_then_one(self):
        n = self.SPEC["ramp_steps"]
        got = [rv2.ramp(s, n) for s in (-5, 0, 1, n // 4, n // 2, n - 1, n, n + 1, 3 * n)]
        want = [0.0, 0.0, 1 / n, 0.25, 0.5, (n - 1) / n, 1.0, 1.0, 1.0]
        np.testing.assert_allclose(got, want, atol=1e-12)
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                rv2.ramp(10, bad)

    def test_ramped_tanh_terms_are_position_hold_times_the_ramp(self):
        n = self.SPEC["ramp_steps"]
        offsets = [(0, 0, 0), (0.01, 0, 0), (0, 0.32, 0.0), (0.1, -0.2, 0.25)]
        for name in ("drift", "drift_fine"):
            std = self.SPEC[name]["std"]
            full = rv2.position_hold(v2c_rows(offsets, 0), std=std)
            for counter, factor in ((0, 0.0), (n // 4, 0.25), (n, 1.0), (5 * n, 1.0)):
                env = v2c_rows(offsets, counter)
                got = rv2.position_hold_ramped(env, std=std, ramp_steps=n)
                np.testing.assert_allclose(
                    got, factor * full, atol=1e-12, err_msg=f"{name} {counter}"
                )
                self.assertEqual(env.asked, ["primitive"])

    def test_linear_term_is_the_distance_does_not_saturate_and_ramps(self):
        n = self.SPEC["ramp_steps"]
        offsets = [(0, 0, 0), (0.03, 0, 0), (0, 0.3, 0), (0.12, -0.16, 0.0), (0.6, 0, 0.8)]
        dist = np.array([0.0, 0.03, 0.3, 0.2, 1.0])
        np.testing.assert_allclose(
            rv2.displacement_ramped(v2c_rows(offsets, n), ramp_steps=n), dist, atol=1e-12
        )
        np.testing.assert_allclose(
            rv2.displacement_ramped(v2c_rows(offsets, n // 2), ramp_steps=n), dist / 2, atol=1e-12
        )
        self.assertTrue(np.all(rv2.displacement_ramped(v2c_rows(offsets, 0), ramp_steps=n) == 0))
        # a tanh term barely changes between 0.3 m and 1 m; the linear one still triples
        fine = rv2.position_hold(v2c_rows(offsets, n), std=self.SPEC["drift"]["std"])
        self.assertLess(fine[4] - fine[2], 0.01)

    def test_penalty_sizes_at_full_weight(self):
        """At the stuck pose of variant 2's worst episodes (0.32 m) the linear term costs more
        than both saturated tanh terms together; at the 25 mm p95 limit it costs a quarter of
        `holding` (1.0 per step)."""
        w = self.SPEC["drift_linear"]["weight"]
        saturated = abs(self.SPEC["drift"]["weight"]) + abs(self.SPEC["drift_fine"]["weight"])
        self.assertGreater(abs(w) * 0.32, 3 * saturated)
        self.assertAlmostEqual(abs(w) * 0.025, 0.25)
        self.assertLess(w, 0)
        for name in ("drift", "drift_fine"):
            self.assertLess(self.SPEC[name]["weight"], 0)


class TrainRewardFlagTest(unittest.TestCase):
    def test_variant_3_is_tilt_only(self):
        tilt = ["--task", lab.TILT_TASK, "--reward", "handwritten-v2c"]
        self.assertIsNone(primitive_train.check_argv(tilt))
        why = primitive_train.check_argv(["--task", lab.TRANSPORT_TASK, "--reward=handwritten-v2c"])
        self.assertIn("no transport variant", why)
        for tag in ("handwritten", "handwritten-v2", "handwritten-v2b"):
            self.assertIsNone(
                primitive_train.check_argv(["--task", lab.TRANSPORT_TASK, "--reward", tag])
            )

    def test_reward_is_one_of_the_hand_written_tags(self):
        ok = ["--task", lab.TILT_TASK, "--headless"]
        self.assertIsNone(primitive_train.check_argv(ok + ["--reward", "handwritten"]))
        self.assertIsNone(primitive_train.check_argv(ok + ["--reward=handwritten-v2"]))
        for bad in ("handwritten-v3", "eureka:abc", "none", ""):
            self.assertIn("--reward", primitive_train.check_argv(ok + ["--reward", bad]), bad)

    def test_the_flag_is_removed_before_upstream_parses(self):
        strip = primitive_train.strip_flag
        argv = ["--task", "T", "--reward", "handwritten-v2", "--seed", "42", "--headless"]
        self.assertEqual(strip(argv, "--reward"), ["--task", "T", "--seed", "42", "--headless"])
        self.assertEqual(strip(["--reward=handwritten-v2", "--seed=1"], "--reward"), ["--seed=1"])
        self.assertEqual(strip(["--seed", "1"], "--reward"), ["--seed", "1"])
        src = (HERE / "primitive_train.py").read_text()
        body = src[src.index("def main() -> int:") :]
        self.assertLess(body.index("strip_flag("), body.index("runpy.run_path("))
        self.assertLess(body.index("select_reward(reward)"), body.index("runpy.run_path("))
        self.assertIn('f"PRIMITIVE_TRAIN: reward={reward} ', body)


@unittest.skipUnless(WRAPPER.is_file(), "scripts/ is not mounted here (the host half runs these)")
class WrapperV2Test(unittest.TestCase):
    run_wrapper = WrapperTest.run_wrapper

    def test_hold_still_takes_no_checkpoint_and_implies_the_diagnostic(self):
        r = self.run_wrapper("eval", "--primitive", "tilt", "--hold-still")
        self.assertEqual(r.returncode, 0, r.stderr)
        stem = "/checkpoints/isaaclab/primitives/holdstill/offaxis_holdstill_tilt_seed1000000_n4096"
        for needle in (
            "primitive_eval.py --headless --task Isaac-Synergy-Tilt-Franka-v0 --hold-still",
            "--episodes 4096 --seed 1000000 --reward none",
            f"--out {stem}.json --off-axis",
            f"per-episode values -> {stem}.npz",
        ):
            self.assertIn(needle, r.stdout)
        self.assertNotIn("--checkpoint", r.stdout)
        self.assertIn("log_tag=holdstill", WRAPPER.read_text())
        r = self.run_wrapper("eval", "--primitive", "transport", "--hold-still", "--reward", "none",
                             "--episodes", "64")  # fmt: skip
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("offaxis_holdstill_transport_seed1000000_n64.json", r.stdout)
        for argv in (
            ("eval", "--primitive", "tilt", "--hold-still", "--checkpoint", "/checkpoints/m.pt"),
            ("eval", "--primitive", "tilt", "--hold-still", "--checkpoint-sha256", "ab" * 32),
            ("eval", "--primitive", "tilt", "--hold-still", "--reward", "handwritten"),
            ("eval", "--primitive", "tilt", "--hold-still", "--seed", "2000000"),
            ("check", "--primitive", "tilt", "--hold-still"),
            ("train", "--primitive", "tilt", "--hold-still"),
            ("eval", "--primitive", "tilt"),  # neither a checkpoint nor the baseline
        ):
            r = self.run_wrapper(*argv)
            self.assertEqual(r.returncode, 2, (argv, r.stdout, r.stderr))

    def test_the_generator_arm_term_baseline_has_its_own_files(self):
        # t_b178938a: the hold-still baseline on the Synergy generator's arm term
        r = self.run_wrapper("eval", "--primitive", "transport", "--hold-still", "--arm-term",
                             "generator")  # fmt: skip
        self.assertEqual(r.returncode, 0, r.stderr)
        stem = ("/checkpoints/isaaclab/primitives/holdstill/"
                "offaxis_holdstill_generator-ik_transport_seed1000000_n4096")  # fmt: skip
        self.assertIn("--hold-still --arm-term generator --episodes 4096", r.stdout)
        self.assertIn(f"--out {stem}.json --off-axis", r.stdout)
        self.assertIn("log_tag=holdstill_generator-ik", WRAPPER.read_text())
        # the env's own term keeps the D34 baseline's argv and files
        r = self.run_wrapper("eval", "--primitive", "transport", "--hold-still", "--arm-term",
                             "primitive")  # fmt: skip
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("--arm-term", r.stdout)
        self.assertIn("offaxis_holdstill_transport_seed1000000_n4096.json", r.stdout)
        for argv in (
            ("eval", "--primitive", "tilt", "--arm-term", "generator", "--checkpoint",
             "/checkpoints/m.pt"),  # a teacher's run never swaps its term
            ("eval", "--primitive", "tilt", "--hold-still", "--arm-term", "stock"),
            ("check", "--primitive", "tilt", "--arm-term", "generator"),
        ):  # fmt: skip
            r = self.run_wrapper(*argv)
            self.assertEqual(r.returncode, 2, (argv, r.stdout, r.stderr))

    def test_the_reward_tag_reaches_the_trainer_and_the_eval(self):
        r = self.run_wrapper("train", "--primitive", "transport", "--reward", "handwritten-v2",
                             "--seed", "42")  # fmt: skip
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--headless --reward handwritten-v2 --seed 42", r.stdout)
        self.assertIn("reward=handwritten-v2", r.stdout)
        r = self.run_wrapper("train", "--primitive", "transport")
        self.assertNotIn("--reward", r.stdout)  # the reference run's argv is what it was
        r = self.run_wrapper("eval", "--primitive", "tilt", "--checkpoint", "/checkpoints/x/model_9.pt",
                             "--reward", "handwritten-v2")  # fmt: skip
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--reward handwritten-v2", r.stdout)


def fake_v2_train_log(reward="handwritten-v2"):
    return (
        f"PRIMITIVE_TRAIN: reward={reward} std_type=log task={lab.TILT_TASK}\n" + fake_train_log()
    )


@unittest.skipUnless((REPO / "scripts/primitive_track.py").is_file(), "needs scripts/ (host half)")
class TrackV2Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(REPO / "scripts"))
        import primitive_track

        cls.pt = primitive_track

    def track(self, train, ev):
        pt = self.pt
        return pt.track_argv("tilt", pt.read_train(train), pt.read_eval(ev), "t_x", "/local")

    def test_a_v2_teacher_goes_to_its_own_experiment(self):
        argv = self.track(fake_v2_train_log(), fake_eval_log(reward="handwritten-v2"))
        joined = " ".join(argv)
        self.assertEqual(argv[argv.index("--experiment") + 1], "synergy/w1/franka-tilt-ref-v2")
        self.assertEqual(argv[argv.index("--run-name") + 1], "handwritten-v2-ppo-seed42-t_x")
        self.assertIn("--tag reward=handwritten-v2", joined)
        self.assertIn("--metric env_steps=147456000", joined)
        spec = [a for a in argv if a.startswith("reward_added_to_reference=")]
        self.assertEqual(len(spec), 1)
        self.assertEqual(json.loads(spec[0].split("=", 1)[1]), lab.REWARD_V2["tilt"])
        # the reference run is where and what it was
        argv = self.track(fake_train_log(), fake_eval_log())
        self.assertEqual(argv[argv.index("--experiment") + 1], "synergy/w1/franka-tilt-ref")
        self.assertEqual(argv[argv.index("--run-name") + 1], "ref-ppo-seed42-t_x")
        self.assertNotIn("reward_added_to_reference", " ".join(argv))
        self.assertEqual(self.pt.read_train(fake_train_log())["reward"], "handwritten")
        self.assertEqual(self.pt.read_train(fake_v2_train_log())["reward"], "handwritten-v2")

    def test_an_undefined_metric_is_named_not_logged_as_a_number(self):
        # a run with no held episode at the scored step has error_median None
        argv = self.pt.tag_param_metric_argv(
            {"t": "1"}, {"p": "2"}, {"successes": 0, "error_median": None, "z": None}
        )
        self.assertEqual(
            argv,
            ["--tag", "t=1", "--param", "metrics_undefined=error_median,z", "--param", "p=2",
             "--metric", "successes=0"],
        )  # fmt: skip
        argv = self.pt.tag_param_metric_argv({}, {"p": "2"}, {"a": 0.5})
        self.assertEqual(argv, ["--param", "p=2", "--metric", "a=0.5"])
        ev = fake_eval_log(reward="handwritten-v2")
        argv = self.track(
            fake_v2_train_log(), ev.replace('"error_median": 0.', '"error_median": null, "x": 0.')
        )
        self.assertNotIn("error_median=None", " ".join(argv))

    def test_variant_3_logs_its_ramp_and_terms_to_the_v2_experiment(self):
        tag = "handwritten-v2c"
        argv = self.track(fake_v2_train_log(tag), fake_eval_log(reward=tag))
        self.assertEqual(argv[argv.index("--experiment") + 1], "synergy/w1/franka-tilt-ref-v2")
        self.assertEqual(argv[argv.index("--run-name") + 1], f"{tag}-ppo-seed42-t_x")
        spec = [a for a in argv if a.startswith("reward_added_to_reference=")]
        self.assertEqual(json.loads(spec[0].split("=", 1)[1]), lab.REWARD_V2C["tilt"])

    def test_variant_2_logs_its_own_weights_to_the_v2_experiment(self):
        tag = "handwritten-v2b"
        argv = self.track(fake_v2_train_log(tag), fake_eval_log(reward=tag))
        self.assertEqual(argv[argv.index("--experiment") + 1], "synergy/w1/franka-tilt-ref-v2")
        self.assertEqual(argv[argv.index("--run-name") + 1], f"{tag}-ppo-seed42-t_x")
        self.assertIn(f"--tag reward={tag}", " ".join(argv))
        spec = [a for a in argv if a.startswith("reward_added_to_reference=")]
        self.assertEqual(json.loads(spec[0].split("=", 1)[1]), lab.REWARD_V2B["tilt"])
        self.assertNotEqual(lab.REWARD_V2B["tilt"], lab.REWARD_V2["tilt"])

    def test_training_and_eval_must_name_the_same_hand_written_reward(self):
        pt = self.pt
        for train, ev in (
            (fake_v2_train_log(), fake_eval_log()),  # a v2 teacher logged as the reference
            (fake_train_log(), fake_eval_log(reward="handwritten-v2")),  # and the reverse
            (fake_v2_train_log("eureka:0123456789ab"), fake_eval_log(reward="eureka:0123456789ab")),
            (fake_v2_train_log("none"), fake_eval_log(reward="none")),
        ):
            with self.assertRaises(pt.LogError):
                self.track(train, ev)

    # ---- off-axis runs: the v2 teacher's own README table, and the hold-still baseline
    def repo(self, tmp) -> Path:
        repo = Path(tmp) / "repo"
        (repo / "isaaclab").mkdir(parents=True)
        v1 = f"| sha256 | `{CheckpointHashTest.TRANSPORT}` | `{CheckpointHashTest.TILT}` |"
        v2 = f"| sha256 | `{'a' * 64}` | `{'b' * 64}` |"
        (repo / "isaaclab" / "README.md").write_text(
            f"| | transport | tilt |\n|---|---|---|\n{v1}\n\n"
            f"| handwritten-v2 | transport | tilt |\n|---|---|---|\n{v2}\n"
        )
        return repo

    def log(self, store, **over):
        return TrackTest.offaxis_log(None, store, **over)

    def test_a_v2_off_axis_run_needs_the_v2_hash(self):
        pt = self.pt
        with tempfile.TemporaryDirectory() as tmp:
            store, repo = Path(tmp), self.repo(tmp)
            ev = pt.read_eval(self.log(store, reward="handwritten-v2", checkpoint_sha256="b" * 64))
            argv = pt.offaxis_argv("tilt", ev, "t_x", repo=repo, host_store=store)
            joined = " ".join(argv)
            self.assertEqual(argv[argv.index("--experiment") + 1], "synergy/w1/franka-tilt-offaxis")
            self.assertEqual(
                argv[argv.index("--run-name") + 1], "offaxis-handwritten-v2-val-seed1000000-t_x"
            )
            self.assertIn("--tag teacher=handwritten-v2-ppo", joined)
            self.assertIn("--tag reward=handwritten-v2", joined)
            self.assertIn(f"--tag checkpoint_sha256={'b' * 64}", joined)
            # the reference run keeps its name and label
            argv = pt.offaxis_argv(
                "tilt", pt.read_eval(self.log(store)), "t_x", repo=repo, host_store=store
            )
            self.assertEqual(argv[argv.index("--run-name") + 1], "offaxis-val-seed1000000-t_x")
            self.assertIn("--tag teacher=reference-ppo", " ".join(argv))
            for bad in (
                {"reward": "handwritten-v2"},  # a v2 run carrying the reference's hash
                {"checkpoint_sha256": "b" * 64},  # the reference run carrying the v2 hash
                {"reward": "handwritten-v2", "checkpoint_sha256": "a" * 64},  # transport's
                {"reward": "none"},
            ):
                with self.assertRaises(pt.LogError, msg=str(bad)):
                    pt.offaxis_argv(
                        "tilt", pt.read_eval(self.log(store, **bad)), repo=repo, host_store=store
                    )

    def test_an_eureka_off_axis_run_needs_its_own_table_and_hash(self):
        pt, tag = self.pt, "eureka:0123456789ab"
        with tempfile.TemporaryDirectory() as tmp:
            store, repo = Path(tmp), self.repo(tmp)
            readme = repo / "isaaclab" / "README.md"
            readme.write_text(
                readme.read_text()
                + f"\n| {tag} | transport | tilt |\n|---|---|---|\n| sha256 | - | `{'c' * 64}` |\n"
            )

            def argv(**over):
                ev = pt.read_eval(self.log(store, **{"checkpoint_sha256": "c" * 64, **over}))
                return pt.offaxis_argv("tilt", ev, "t_x", repo=repo, host_store=store)

            joined = " ".join(argv(reward=tag))
            for want in ("--experiment synergy/w1/franka-tilt-offaxis", f"--tag teacher={tag}-ppo",
                         f"--tag reward={tag}", f"--tag checkpoint_sha256={'c' * 64}"):  # fmt: skip
                self.assertIn(want, joined)
            for bad in (
                {"reward": tag, "checkpoint_sha256": "b" * 64},  # the hand-written checkpoint
                {"reward": "handwritten-v2"},  # the Eureka checkpoint as a hand-written teacher
                {"reward": "eureka:ba9876543210"},  # another reward's tag: no table
                {"reward": "eureka:0123"},
            ):
                with self.assertRaises(pt.LogError, msg=str(bad)):
                    argv(**bad)

    BASELINE = {"policy": "hold-still", "reward": "none", "checkpoint": None,
                "drop": ("checkpoint_sha256",)}  # fmt: skip

    def test_the_hold_still_baseline_is_logged_as_such(self):
        pt = self.pt
        with tempfile.TemporaryDirectory() as tmp:
            store, repo = Path(tmp), self.repo(tmp)
            (repo / "isaaclab" / "README.md").write_text("no table: the baseline needs none\n")
            ev = pt.read_eval(self.log(store, **dict(self.BASELINE)))
            argv = pt.offaxis_argv("tilt", ev, "t_x", repo=repo, host_store=store, hold_still=True)
        joined = " ".join(argv)
        self.assertEqual(argv[argv.index("--experiment") + 1], "synergy/w1/franka-tilt-offaxis")
        self.assertEqual(argv[argv.index("--run-name") + 1], "holdstill-val-seed1000000-t_x")
        for tag in ("teacher=hold-still", "policy=hold-still", "reward=none", "actions=constant",
                    "diagnostic=off-axis", "split=val", "git_commit=abc123def456"):  # fmt: skip
            self.assertIn(f"--tag {tag}", joined)
        self.assertNotIn("checkpoint_sha256", joined)
        self.assertIn("--param checkpoint=none", joined)
        self.assertIn("--metric oa_object_disp_norm_final_median=", joined)
        self.assertNotIn("env_steps", joined)

    def test_baseline_refusals(self):
        pt = self.pt
        with tempfile.TemporaryDirectory() as tmp:
            store, repo = Path(tmp), self.repo(tmp)
            good = dict(self.BASELINE)
            for over, flag in (
                (good, False),  # a baseline logged as a teacher's run
                ({}, True),  # a teacher's run logged as the baseline
                ({**good, "reward": "handwritten"}, True),
                ({**good, "checkpoint": CKPT}, True),
                ({**good, "drop": ()}, True),  # it carries a checkpoint hash
                ({**good, "policy": "something-else"}, True),
                ({**good, "policy": "something-else"}, False),
                (
                    {**good, "commit": "abc123def456-dirty", "git_commit": "abc123def456-dirty"},
                    True,
                ),
                ({**good, "split": "train"}, True),
            ):
                with self.assertRaises(pt.LogError, msg=str((over, flag))):
                    pt.offaxis_argv(
                        "tilt", pt.read_eval(self.log(store, **dict(over))), repo=repo,
                        host_store=store, hold_still=flag,
                    )  # fmt: skip

    def test_cli_reads_the_baseline_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp)
            log = store / "holdstill.log"
            log.write_text(self.log(store, **dict(self.BASELINE)))
            cmd = [sys.executable, str(REPO / "scripts/primitive_track.py"), "--primitive", "tilt",
                   "--eval-log", str(log), "--print"]  # fmt: skip
            env = {"PATH": "/usr/bin:/bin", "NAS_CHECKPOINTS": str(store)}
            r = subprocess.run(cmd + ["--hold-still"], capture_output=True, text=True, timeout=60,
                               env=env)  # fmt: skip
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("teacher=hold-still", json.loads(r.stdout))
            # the same log is not a teacher's off-axis run
            r = subprocess.run(cmd + ["--off-axis"], capture_output=True, text=True, timeout=60,
                               env=env)  # fmt: skip
            self.assertEqual(r.returncode, 2, r.stdout)
            self.assertIn("refused", r.stderr)
        src = (REPO / "scripts/primitive_track.py").read_text()
        self.assertIn('tag = "holdstill" if a.hold_still else "offaxis"', src)


@unittest.skipUnless(HAVE_TORCH, "needs torch (the in-image half runs these)")
class HoldStillRunTest(unittest.TestCase):
    """The baseline through `run_eval` on the fake env: no checkpoint is read, the arm action
    recorded is zero, the summary says what it is."""

    def args(self, out, **over):
        base = dict(hold_still=True, off_axis=True, reward="none", out=str(out))
        base.update(over)
        return cli_args(None, **base)

    def test_policy_for_builds_the_baseline_and_never_loads(self):
        env = _FakeRunEnv("tilt")

        def load():
            raise AssertionError("a checkpoint was loaded for the hold-still baseline")

        policy = pe.policy_for(self.args("/x.json"), env, load)
        self.assertIsInstance(policy, pe.HoldStill)
        action = policy(env.get_observations())
        self.assertEqual(tuple(action.shape), (4, lab.ACTION_DIM))
        self.assertTrue(torch.equal(action[:, :6], torch.zeros(4, 6)))  # zero TCP delta pose
        self.assertTrue(torch.equal(action[:, 6], torch.ones(4)))  # gripper commanded closed
        self.assertGreater(float(action[0, 6]), lab.GRIPPER_CLOSED_ABOVE)
        action += 5.0  # a caller writing into it does not change the next step's action
        self.assertTrue(torch.equal(policy(None)[:, :6], torch.zeros(4, 6)))
        policy.reset(torch.zeros(4, dtype=torch.bool))
        # with a checkpoint the loader's policy is the one used
        marker = object()
        self.assertIs(pe.policy_for(cli_args("/checkpoints/m.pt"), env, lambda: marker), marker)
        self.assertIs(
            pe.policy_for(cli_args("/checkpoints/m.pt", hold_still=False), env, lambda: marker),
            marker,
        )

    def test_the_baseline_summary_and_its_zero_arm_action(self):
        import contextlib
        import io

        for primitive in pe.PRIMITIVES:
            env = _FakeRunEnv(primitive)
            task = lab.TRANSPORT_TASK if primitive == "transport" else lab.TILT_TASK
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "holdstill.json"
                args = self.args(out, task=task)
                policy = pe.policy_for(args, env, None)
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    self.assertEqual(
                        pe.run_eval(env, env, policy, args, "val", primitive, env.state), 0
                    )
                summary = json.loads(out.read_text())
                cols = pe.load_per_episode(out.with_suffix(".npz"))
            self.assertEqual(
                set(summary) - DEFAULT_RUN_KEYS, {"off_axis", "off_axis_run", "policy"}, primitive
            )
            self.assertEqual(summary["policy"], "hold-still")
            self.assertIsNone(summary["checkpoint"])
            self.assertEqual(summary["reward"], "none")
            self.assertIn("constant", summary["off_axis_run"]["actions"])
            self.assertEqual(summary["off_axis_run"]["arm_action_readback_max_abs_diff"], 0.0)
            np.testing.assert_array_equal(cols["action_peak"], np.zeros((4, 6)))
            np.testing.assert_array_equal(cols["action_bound_steps"], np.zeros(4))
            tracking = json.loads(buf.getvalue().splitlines()[1].split(": ", 1)[1])
            self.assertEqual(tracking["tags"]["policy"], "hold-still")
            self.assertEqual(tracking["tags"]["actions"], "constant")
        # a teacher's run says nothing of the kind
        env = _FakeRunEnv("tilt")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "r.json"
            args = cli_args("/checkpoints/m.pt", off_axis=True, out=str(out))
            with contextlib.redirect_stdout(io.StringIO()):
                pe.run_eval(env, env, _FakePolicy(), args, "val", "tilt", env.state)
            summary = json.loads(out.read_text())
        self.assertNotIn("policy", summary)
        self.assertIn("deterministic", summary["off_axis_run"]["actions"])
        self.assertNotIn("arm_term", summary["off_axis_run"])

    def test_the_generator_arm_term_is_named_in_the_baseline_summary(self):
        # t_b178938a: the baseline on the generator's term says so; the env's own does not
        import contextlib
        import io

        env = _FakeRunEnv("transport")
        cls = "ik_actions.TcpDifferentialIKAction"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "holdstill.json"
            args = self.args(out, task=lab.TRANSPORT_TASK, arm_term="generator", arm_term_class=cls)
            self.assertIsNone(pe.check_policy_args(args))
            with contextlib.redirect_stdout(io.StringIO()):
                pe.run_eval(env, env, pe.policy_for(args, env, None), args, "val", "transport",
                            env.state)  # fmt: skip
            summary = json.loads(out.read_text())
        self.assertEqual(summary["off_axis_run"]["arm_term"], {"name": "generator", "class": cls})
        self.assertEqual(summary["policy"], "hold-still")
        env = _FakeRunEnv("transport")  # one rollout per reset
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "holdstill.json"
            args = self.args(out, task=lab.TRANSPORT_TASK)
            with contextlib.redirect_stdout(io.StringIO()):
                pe.run_eval(env, env, pe.policy_for(args, env, None), args, "val", "transport",
                            env.state)  # fmt: skip
            self.assertNotIn("arm_term", json.loads(out.read_text())["off_axis_run"])

    def test_the_v2_terms_on_float32_tensors_match_numpy(self):
        env = v2_rows(
            [(0, 0, 0), (0.05, 0.0, 0.1), (0.4, -0.3, 0.2)],
            [(0, 0, 0), (0.01, 0.0, 0.0), (0.03, 0.04, 0.1)],
        )
        want_rot = rv2.orientation_hold(env, std=0.25)
        want_pos = rv2.position_hold(env, std=0.02)
        data, term = env.scene["object"].data, env.term
        for holder, names in ((data, ("root_pos_w", "root_quat_w")),
                              (term, ("ref_obj_pos_w", "ref_obj_quat_w"))):  # fmt: skip
            for name in names:
                setattr(holder, name, torch.tensor(getattr(holder, name), dtype=torch.float32))
        got_rot, got_pos = rv2.orientation_hold(env, std=0.25), rv2.position_hold(env, std=0.02)
        self.assertTrue(torch.is_tensor(got_rot) and got_rot.dtype == torch.float32)
        np.testing.assert_allclose(got_rot.numpy(), want_rot, atol=2e-4)
        np.testing.assert_allclose(got_pos.numpy(), want_pos, atol=2e-5)
        self.assertLess(float(got_rot[0]), 2e-3)  # float32 noise of q * conj(q) only
        self.assertEqual(float(got_pos[0]), 0.0)


@unittest.skipUnless(HAVE_ISAACLAB, "needs Isaac Lab (brainstack-isaaclab)")
class GeneratorArmTermCfgTest(unittest.TestCase):
    """t_b178938a: `--arm-term generator` swaps the arm term's class through the generator's
    own `franka_adapter.select_ik_term` and changes nothing else of the env config."""

    def test_only_the_arm_class_changes(self):
        import primitive_envs

        from synergy import franka_adapter

        for p in pe.PRIMITIVES:
            ref, cfg = primitive_envs.ENV_CFGS[p](), primitive_envs.ENV_CFGS[p]()
            want = pe.use_generator_arm_term(cfg)
            self.assertEqual(want, franka_adapter.IK_TERMS["corrected"][1])  # pre-D39 default
            self.assertEqual(want, "ik_actions.TcpDifferentialIKAction")
            self.assertEqual(str(cfg.actions.arm_action.class_type),
                             "ik_actions:TcpDifferentialIKAction")  # fmt: skip
            self.assertIn("TcpDeltaPoseAction", str(ref.actions.arm_action.class_type))
            a, b = ref.actions.arm_action.to_dict(), cfg.actions.arm_action.to_dict()
            a.pop("class_type"), b.pop("class_type")
            self.assertEqual(a, b, p)  # same scale, offset, controller (relative mode), joints
            self.assertTrue(cfg.actions.arm_action.controller.use_relative_mode)
            grip = ref.actions.gripper_action.to_dict()
            self.assertEqual(grip, cfg.actions.gripper_action.to_dict())


@unittest.skipUnless(HAVE_ISAACLAB, "needs Isaac Lab (brainstack-isaaclab)")
class RewardV2CfgTest(unittest.TestCase):
    """`select_reward("handwritten-v2")`: the reference reward plus ONE term, nothing else."""

    @classmethod
    def setUpClass(cls):
        import primitive_envs

        cls.envs = primitive_envs
        cls.ref = {p: primitive_envs.ENV_CFGS[p]() for p in pe.PRIMITIVES}
        cls.variants = {}
        try:
            for tag in (lab.REWARD_TAG_V2, lab.REWARD_TAG_V2B):
                primitive_envs.select_reward(tag)
                cls.variants[tag] = {p: primitive_envs.ENV_CFGS[p]() for p in pe.PRIMITIVES}
            primitive_envs.select_reward(lab.REWARD_TAG_V2C)
            cls.v2c_tilt = primitive_envs.ENV_CFGS["tilt"]()
            try:
                primitive_envs.ENV_CFGS["transport"]()
                cls.v2c_transport_error = None
            except KeyError as exc:
                cls.v2c_transport_error = exc
        finally:
            primitive_envs.select_reward(lab.REWARD_TAG)
        cls.v2 = cls.variants[lab.REWARD_TAG_V2]

    def test_v2c_is_tilt_only_with_ramped_drift_terms_and_a_linear_one(self):
        self.assertIsInstance(self.v2c_transport_error, KeyError)  # no transport variant 3
        spec = lab.REWARD_V2C["tilt"]
        ref, v2c = self.terms(self.ref["tilt"].rewards), self.terms(self.v2c_tilt.rewards)
        self.assertEqual(set(v2c) - set(ref), {"drift_fine", "drift_linear"})
        self.assertEqual(set(ref) - set(v2c), set())
        for key, term in ref.items():  # every reference term but drift: unchanged
            if key != "drift":
                self.assertEqual(
                    (v2c[key].func, v2c[key].weight, v2c[key].params),
                    (term.func, term.weight, term.params),
                    key,
                )
        ramp = {"ramp_steps": 12_000, "command_name": "primitive"}
        for name, std in (("drift", 0.10), ("drift_fine", 0.02)):
            self.assertEqual(v2c[name].func, "primitive_reward_v2:position_hold_ramped")
            self.assertEqual(v2c[name].weight, spec[name]["weight"])
            self.assertEqual(v2c[name].params, {"std": std, **ramp})
        # drift keeps the reference's weight and std, only ramped
        self.assertEqual((v2c["drift"].weight, ref["drift"].weight), (-0.5, -0.5))
        self.assertEqual(ref["drift"].params["std"], 0.10)
        self.assertEqual(v2c["drift_linear"].func, "primitive_reward_v2:displacement_ramped")
        self.assertEqual((v2c["drift_linear"].weight, v2c["drift_linear"].params), (-10.0, ramp))
        self.assertEqual(self.v2c_tilt.reward_tag, "handwritten-v2c")
        doc = type(self.v2c_tilt.rewards).__doc__
        self.assertIn("reward=handwritten-v2c`", doc)
        self.assertIn("never Eureka or H3 evidence", doc)
        for part in ("actions", "observations", "events", "terminations", "commands", "scene"):
            self.assertEqual(
                getattr(self.v2c_tilt, part).to_dict(),
                getattr(self.ref["tilt"], part).to_dict(),
                part,
            )
        self.assertEqual(self.v2c_tilt.episode_length_s, self.ref["tilt"].episode_length_s)
        self.assertEqual(self.v2c_tilt.decimation, self.ref["tilt"].decimation)

    @unittest.skipUnless(HAVE_TORCH, "needs torch")
    def test_v2c_configured_terms_ramp_on_the_env_step_counter(self):
        import importlib

        env = v2_rows([(0, 0, 0), (0.0, 0.3, 0.0)], [(0, 0, 0), (0.0, 0.32, 0.0)])
        data, term = env.scene["object"].data, env.term
        for holder, names in ((data, ("root_pos_w", "root_quat_w")),
                              (term, ("ref_obj_pos_w", "ref_obj_quat_w"))):  # fmt: skip
            for name in names:
                setattr(holder, name, torch.tensor(getattr(holder, name), dtype=torch.float64))
        want = {"drift": -0.5 * math.tanh(3.2), "drift_fine": -0.5 * math.tanh(16.0),
                "drift_linear": -10.0 * 0.32}  # fmt: skip
        for name, full in want.items():
            cfg = getattr(self.v2c_tilt.rewards, name)
            module, func = cfg.func.split(":")
            fn = getattr(importlib.import_module(module), func)
            for counter, factor in ((0, 0.0), (3_000, 0.25), (12_000, 1.0), (36_000, 1.0)):
                env.common_step_counter = counter
                value = cfg.weight * fn(env, **cfg.params)
                self.assertAlmostEqual(float(value[0]), 0.0, places=9)
                self.assertAlmostEqual(
                    float(value[1]), factor * full, places=6, msg=(name, counter)
                )

    @staticmethod
    def terms(rewards) -> dict:
        return {k: v for k, v in vars(rewards).items() if hasattr(v, "weight")}

    def test_the_default_is_the_reference_and_unknown_tags_are_refused(self):
        self.assertEqual(self.envs.selected_reward(), "handwritten")
        for primitive in pe.PRIMITIVES:
            cfg = self.envs.ENV_CFGS[primitive]()
            self.assertEqual(cfg.reward_tag, "handwritten")
            self.assertIs(type(cfg.rewards), self.envs.REWARD_CFGS[primitive]["handwritten"])
            self.assertNotIn("orientation_hold", vars(cfg.rewards))
            self.assertNotIn("drift_fine", vars(cfg.rewards))
        for bad in ("handwritten-v3", "eureka:abc", ""):
            with self.assertRaises(KeyError):
                self.envs.select_reward(bad)
        self.assertEqual(self.envs.selected_reward(), "handwritten")  # a refusal changes nothing

    def test_v2_is_the_reference_reward_plus_one_term(self):
        added = {"transport": ("orientation_hold", "orientation_hold"),
                 "tilt": ("drift_fine", "position_hold")}  # fmt: skip
        for tag, primitive in [(t, p) for t in self.variants for p in pe.PRIMITIVES]:
            ref, v2 = (
                self.terms(self.ref[primitive].rewards),
                self.terms(self.variants[tag][primitive].rewards),
            )
            name, func = added[primitive]
            self.assertEqual(set(v2) - set(ref), {name}, primitive)
            self.assertEqual(set(ref) - set(v2), set())
            for key, term in ref.items():  # every reference term: same function, weight, params
                self.assertEqual(
                    (v2[key].func, v2[key].weight, v2[key].params),
                    (term.func, term.weight, term.params),
                    (primitive, key),
                )
            spec = lab.REWARD_V2_SPECS[tag][primitive]
            self.assertEqual(spec["term"], name)
            self.assertEqual(v2[name].func, f"primitive_reward_v2:{func}")
            self.assertEqual(v2[name].weight, spec["weight"])
            self.assertLess(v2[name].weight, 0)
            self.assertEqual(v2[name].params, {"std": spec["std"], "command_name": "primitive"})
            self.assertEqual(self.variants[tag][primitive].reward_tag, tag)
            doc = type(self.variants[tag][primitive].rewards).__doc__
            self.assertIn(f"reward={tag}`", doc)
            self.assertIn("never Eureka or H3 evidence", doc)
            # tilt keeps its two reference penalties as they were
            if primitive == "tilt":
                self.assertEqual((v2["off_axis"].weight, v2["off_axis"].params["std"]), (-0.5, 0.5))
                self.assertEqual((v2["drift"].weight, v2["drift"].params["std"]), (-0.5, 0.10))
        # the two variants differ in the added term's weight / std only
        for primitive, name in (("transport", "orientation_hold"), ("tilt", "drift_fine")):
            a = self.terms(self.variants[lab.REWARD_TAG_V2][primitive].rewards)[name]
            b = self.terms(self.variants[lab.REWARD_TAG_V2B][primitive].rewards)[name]
            self.assertEqual(a.func, b.func)
            self.assertNotEqual((a.weight, a.params["std"]), (b.weight, b.params["std"]))

    def test_nothing_but_the_reward_differs(self):
        for tag, primitive in [(t, p) for t in self.variants for p in pe.PRIMITIVES]:
            ref, v2 = self.ref[primitive], self.variants[tag][primitive]
            for part in ("actions", "observations", "events", "terminations", "commands", "scene"):
                self.assertEqual(
                    getattr(v2, part).to_dict(), getattr(ref, part).to_dict(), (primitive, part)
                )
            self.assertEqual(v2.episode_length_s, ref.episode_length_s)
            self.assertEqual(v2.decimation, ref.decimation)
            self.assertEqual(v2.primitive, primitive)
        self.assertEqual(sorted(self.envs.AGENT_CFGS), sorted(pe.PRIMITIVES))  # one PPO config each

    @unittest.skipUnless(HAVE_TORCH, "needs torch")
    def test_the_configured_term_is_zero_at_the_start_and_negative_off_it(self):
        import importlib

        env = v2_rows([(0, 0, 0), (0.0, 0.0, math.radians(10.0))], [(0, 0, 0), (0.0, 0.015, 0.0)])
        data, term = env.scene["object"].data, env.term
        for holder, names in ((data, ("root_pos_w", "root_quat_w")),
                              (term, ("ref_obj_pos_w", "ref_obj_quat_w"))):  # fmt: skip
            for name in names:
                setattr(holder, name, torch.tensor(getattr(holder, name), dtype=torch.float64))
        want = {"transport": -1.0 * math.tanh(math.radians(10.0) / 0.25),
                "tilt": -2.0 * math.tanh(0.015 / 0.02)}  # fmt: skip
        for primitive, name in (("transport", "orientation_hold"), ("tilt", "drift_fine")):
            cfg = getattr(self.v2[primitive].rewards, name)
            module, func = cfg.func.split(":")
            value = cfg.weight * getattr(importlib.import_module(module), func)(env, **cfg.params)
            self.assertAlmostEqual(float(value[0]), 0.0, places=9)
            self.assertAlmostEqual(float(value[1]), want[primitive], places=6)
            self.assertLess(float(value[1]), -0.5)


# --------------------------------------------------------------------------- #
# t_c1c4c41e: the v2 teachers' pass limits (primitive_limits.py, DECISIONS.md D33).
# --------------------------------------------------------------------------- #
import primitive_limits as pl  # noqa: E402

DEG = math.pi / 180.0
GOOD_STATS = {
    "transport": {"rot_angle_final": (2.0 * DEG, 6.0 * DEG, 12.0 * DEG)},
    "tilt": {
        "disp_norm_final": (0.004, 0.012, 0.060),
        "offaxis_angle_final": (1.5 * DEG, 5.0 * DEG, 8.0 * DEG),
    },
}


def limits_summary(
    primitive, successes=4096, early=0, nonfinite=0, policy=None, stats=None, **over
):
    """An off-axis summary as `primitive_eval.run_eval` writes it, with chosen statistics
    (column -> (median, p95, max), rad or m)."""
    cols = dict(GOOD_STATS[primitive])
    cols.update(stats or {})
    s = {
        "primitive": primitive, "split": "val", "seed": 1_000_000, "episodes": 4096,
        "successes": successes, "early_done": early, "held_final": 4096 - early,
        "reward": "none" if policy else "handwritten-v2",
        "off_axis": {
            "primitive": primitive, "episodes": 4096, "early_done": early, "nonfinite": nonfinite,
            "nonfinite_full_length": nonfinite, "used": 4096 - early - nonfinite,
            "object_motion": {"stats": {
                name: {"median": v[0], "p95": v[1], "max": v[2], "unit": "m" if "disp" in name else "rad"}
                for name, v in cols.items()
            }},
        },
    }  # fmt: skip
    if policy:
        s["policy"] = policy
    s.update(over)
    return s


class LimitsTest(unittest.TestCase):
    def failed(self, primitive, **kw):
        return [
            r["name"]
            for r in pl.evaluate(primitive, limits_summary(primitive, **kw))
            if not r["ok"]
        ]

    def test_the_limits_are_the_written_ones(self):
        self.assertEqual(pl.DECISION, "D33")
        self.assertEqual((pl.VAL_SEED, pl.VAL_EPISODES), (pe.VAL_SEED, 4096))
        self.assertEqual(pl.MIN_WILSON_LO, 0.95)
        self.assertEqual(pl.BASELINE_FRACTION, 0.5)
        self.assertEqual(pl.HOLD_STILL, pe.HOLD_STILL)
        tr, ti = pl.OFF_AXIS_LIMITS["transport"], pl.OFF_AXIS_LIMITS["tilt"]
        self.assertEqual([(c, s) for c, s, _ in tr],
                         [("rot_angle_final", "median"), ("rot_angle_final", "p95")])  # fmt: skip
        self.assertAlmostEqual(math.degrees(tr[0][2]), 5.0, places=9)
        self.assertAlmostEqual(math.degrees(tr[1][2]), 10.0, places=9)
        self.assertEqual(
            [(c, s) for c, s, _ in ti],
            [
                ("disp_norm_final", "median"),
                ("disp_norm_final", "p95"),
                ("offaxis_angle_final", "median"),
            ],
        )
        self.assertEqual((ti[0][2], ti[1][2]), (0.010, 0.025))
        self.assertAlmostEqual(math.degrees(ti[2][2]), 2.2348, places=4)  # the v1 teacher's (D28)
        self.assertEqual(sorted(pl.OFF_AXIS_LIMITS), sorted(pe.PRIMITIVES))

    def test_a_good_teacher_passes_and_each_limit_fails_alone(self):
        for primitive in pe.PRIMITIVES:
            self.assertEqual(self.failed(primitive), [], primitive)
        eps = 1e-9
        for primitive, column, stat, limit in (
            ("transport", "rot_angle_final", "median", 5.0 * DEG),
            ("transport", "rot_angle_final", "p95", 10.0 * DEG),
            ("tilt", "disp_norm_final", "median", 0.010),
            ("tilt", "disp_norm_final", "p95", 0.025),
            ("tilt", "offaxis_angle_final", "median", pl.V1_TILT_OFFAXIS_MEDIAN),
        ):
            base = list(GOOD_STATS[primitive][column])
            i = ("median", "p95").index(stat)
            at, above = list(base), list(base)
            at[i], above[i] = limit, limit + eps
            self.assertEqual(self.failed(primitive, stats={column: tuple(at)}), [], (column, stat))
            self.assertEqual(
                self.failed(primitive, stats={column: tuple(above)}), [f"{column} {stat}"]
            )
        # the maximum is reported, never a limit
        self.assertEqual(self.failed("transport", stats={"rot_angle_final": (0.01, 0.02, 3.0)}), [])

    def test_success_bound_counts_early_ends_and_non_finite_episodes(self):
        k_min = next(k for k in range(3800, 4097) if stats.wilson_ci(k, 4096)[0] >= 0.95)
        self.assertGreater(k_min / 4096, 0.95)  # the BOUND, not the rate, is what must reach 0.95
        name = "val success, Wilson 95% lower bound"
        for primitive in pe.PRIMITIVES:
            self.assertEqual(self.failed(primitive, successes=k_min), [])
            self.assertEqual(self.failed(primitive, successes=k_min - 1), [name])
            # early ends are already out of `successes`; a non-finite episode is taken out too
            self.assertEqual(self.failed(primitive, successes=k_min, early=4096 - k_min), [])
            self.assertEqual(self.failed(primitive, successes=k_min, nonfinite=1), [name])
            self.assertEqual(self.failed(primitive, successes=k_min + 1, nonfinite=1), [])
        s = pl.success_lower_bound(limits_summary("tilt", successes=4000, early=50, nonfinite=3))
        self.assertEqual((s["successes_counted"], s["episodes"], s["early_done"], s["nonfinite"]),
                         (3997, 4096, 50, 3))  # fmt: skip
        self.assertAlmostEqual(s["wilson95_lo"], stats.wilson_ci(3997, 4096)[0], places=12)

    def test_only_the_protocols_run_is_judged(self):
        good = limits_summary("tilt")
        for over in (
            {"split": "train"}, {"seed": 1_000_001}, {"episodes": 4095}, {"primitive": "transport"},
            {"policy": "hold-still"}, {"off_axis": None},
        ):  # fmt: skip
            with self.assertRaises(pl.NotTheProtocol, msg=str(over)):
                pl.evaluate("tilt", {**good, **over})
        bad = limits_summary("tilt")
        bad["off_axis"]["used"] -= 1  # an episode that is neither used, early nor non-finite
        with self.assertRaises(pl.NotTheProtocol):
            pl.evaluate("tilt", bad)
        bad = limits_summary("tilt")
        del bad["off_axis"]["object_motion"]["stats"]["offaxis_angle_final"]
        with self.assertRaises(pl.NotTheProtocol):
            pl.evaluate("tilt", bad)
        with self.assertRaises(pl.NotTheProtocol):
            pl.evaluate("press", good)

    def test_the_baseline_stops_the_task_at_half_of_a_limit(self):
        quiet = {"transport": {"rot_angle_final": (0.5 * DEG, 1.0 * DEG, 2.0 * DEG)},
                 "tilt": {"disp_norm_final": (0.001, 0.002, 0.004),
                          "offaxis_angle_final": (0.2 * DEG, 0.5 * DEG, 1.0 * DEG)}}  # fmt: skip
        for primitive in pe.PRIMITIVES:
            base = limits_summary(
                primitive, successes=0, policy="hold-still", stats=quiet[primitive]
            )
            lines, stop = pl.baseline_report(primitive, base)
            self.assertEqual(stop, [], lines)
            for column, stat, limit in pl.OFF_AXIS_LIMITS[primitive]:
                i = ("median", "p95").index(stat)
                for value, stops in ((0.5 * limit, True), (0.5 * limit * (1 - 1e-9), False)):
                    row = list(quiet[primitive][column])
                    row[i] = value
                    b = limits_summary(primitive, successes=0, policy="hold-still",
                                       stats={**quiet[primitive], column: tuple(row)})  # fmt: skip
                    _, stop = pl.baseline_report(primitive, b)
                    self.assertEqual(len(stop), int(stops), (column, stat, value))
                    if stops:
                        self.assertIn(f"{column} {stat}", stop[0])
            # an object that was not held to the end is no hold-still baseline
            dropped = limits_summary(primitive, successes=0, early=3, policy="hold-still",
                                     stats=quiet[primitive])  # fmt: skip
            self.assertIn("hold-still", pl.baseline_report(primitive, dropped)[1][0])
            with self.assertRaises(pl.NotTheProtocol):  # a teacher's run is not a baseline
                pl.baseline_report(primitive, limits_summary(primitive, stats=quiet[primitive]))

    def test_report_puts_the_reference_and_the_baseline_beside_each_number(self):
        v1 = limits_summary("tilt", reward="handwritten",
                            stats={"disp_norm_final": (0.041, 0.085, 0.225)})  # fmt: skip
        base = limits_summary("tilt", successes=0, policy="hold-still",
                              stats={"disp_norm_final": (0.001, 0.002, 0.004)})  # fmt: skip
        lines, failed = pl.report("tilt", limits_summary("tilt"), base, v1)
        self.assertEqual(failed, [])
        text = "\n".join(lines)
        self.assertIn(
            "PASS  disp_norm_final median: 4.00 <= 10.00 mm  [reference v1 41.00, hold-still 1.00]",
            text,
        )
        self.assertIn("disp_norm_final max: 60.00 mm  [reference v1 225.00, hold-still 4.00]", text)
        self.assertIn("reward=handwritten-v2", lines[0])
        lines, failed = pl.report("tilt", v1)
        self.assertEqual(failed, ["disp_norm_final median", "disp_norm_final p95"])
        self.assertIn("FAIL  disp_norm_final p95: 85.00 <= 25.00 mm  [reference v1 -, hold-still -]",
                      "\n".join(lines))  # fmt: skip

    def test_the_teacher_rule(self):
        """D48: every limit, or the success bound and a p95 no worse than the hand-written one."""
        k_min = next(k for k in range(3800, 4097) if stats.wilson_ci(k, 4096)[0] >= 0.95)
        self.assertEqual(
            pl.TEACHER_COLUMN, {"transport": "rot_angle_final", "tilt": "disp_norm_final"}
        )
        tag = "eureka:0123456789ab"
        for primitive, column in pl.TEACHER_COLUMN.items():

            def pick(motion, successes=4096, hand_p95=0.30, primitive=primitive, column=column):
                eureka = limits_summary(
                    primitive, successes=successes, reward=tag, stats={column: motion}
                )
                hand = limits_summary(primitive, stats={column: (0.001, hand_p95, 0.4)})
                return pl.choose_teacher(primitive, eureka, hand)[0]

            # equal = no worse; the medians (0.2 against 0.001) are not compared
            self.assertEqual(pick((0.2, 0.30, 0.9)), "eureka")
            self.assertEqual(pick((0.2, 0.30 + 1e-9, 0.9)), "handwritten")
            self.assertEqual(pick((0.2, 0.25, 0.9), successes=k_min), "eureka")
            self.assertEqual(pick((0.2, 0.25, 0.9), successes=k_min - 1), "handwritten")
            # every limit met: used even when the hand-written teacher moves less
            good = GOOD_STATS[primitive][column]
            self.assertEqual(pick(good, hand_p95=1e-4), "eureka")
            self.assertEqual(pick(good, hand_p95=1e-4, successes=k_min - 1), "handwritten")
            hand, eureka = limits_summary(primitive), limits_summary(primitive, reward=tag)
            for a, b in (
                (hand, eureka), (hand, hand), (eureka, eureka),
                (eureka, {**hand, "split": "train"}), ({**eureka, "seed": 1_000_001}, hand),
            ):  # fmt: skip
                with self.assertRaises(pl.NotTheProtocol):
                    pl.choose_teacher(primitive, a, b)

    def test_cli_names_the_teacher_only_when_asked(self):
        import contextlib
        import io

        def run(*argv):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                return pl.main(list(argv)), out.getvalue()

        with tempfile.TemporaryDirectory() as tmp:
            eu, hand = Path(tmp) / "eu.json", Path(tmp) / "hand.json"
            wide = {"rot_angle_final": (0.2, 0.3, 0.8)}
            tag = "eureka:0123456789ab"
            eu.write_text(json.dumps(limits_summary("transport", reward=tag, stats=wide)))
            hand.write_text(json.dumps(limits_summary("transport", stats=wide)))
            argv = ("--primitive", "transport", "--summary", str(eu))
            rc, out = run(*argv, "--handwritten", str(hand))
            self.assertEqual(rc, 1)  # the limits' own verdict
            self.assertIn("PRIMITIVE_TEACHER: transport: eureka\n", out)
            self.assertNotIn("PRIMITIVE_TEACHER", run(*argv)[1])
            self.assertEqual(run(*argv, "--handwritten", str(eu))[0], 2)

    def test_cli_exit_codes_and_markers(self):
        import contextlib
        import io

        def run(*argv):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                return pl.main(list(argv)), out.getvalue()

        with tempfile.TemporaryDirectory() as tmp:
            paths = {}
            for name, summary in (
                ("good", limits_summary("transport")),
                ("bad", limits_summary("transport", stats={"rot_angle_final": (0.4, 0.6, 0.8)})),
                ("base", limits_summary("transport", successes=0, policy="hold-still",
                                        stats={"rot_angle_final": (0.001, 0.002, 0.003)})),
                ("loud", limits_summary("transport", successes=0, policy="hold-still",
                                        stats={"rot_angle_final": (4.0 * DEG, 6.0 * DEG, 9.0 * DEG)})),
            ):  # fmt: skip
                paths[name] = str(Path(tmp) / f"{name}.json")
                Path(paths[name]).write_text(json.dumps(summary))
            rc, out = run("--primitive", "transport", "--summary", paths["good"],
                          "--baseline", paths["base"], "--v1", paths["bad"])  # fmt: skip
            self.assertEqual(rc, 0, out)
            self.assertIn("PRIMITIVE_LIMITS_PASS: transport", out)
            rc, out = run("--primitive", "transport", "--summary", paths["bad"])
            self.assertEqual(rc, 1)
            self.assertIn(
                "PRIMITIVE_LIMITS_FAIL: transport: rot_angle_final median; rot_angle_final p95", out
            )
            rc, out = run(
                "--primitive", "transport", "--baseline-only", "--baseline", paths["base"]
            )
            self.assertEqual(rc, 0, out)
            self.assertIn("PRIMITIVE_BASELINE_OK", out)
            rc, out = run(
                "--primitive", "transport", "--baseline-only", "--baseline", paths["loud"]
            )
            self.assertEqual(rc, 1)
            self.assertIn("PRIMITIVE_BASELINE_STOP: transport: rot_angle_final median", out)
            for argv in (
                ("--primitive", "tilt", "--summary", paths["good"]),  # another primitive's run
                ("--primitive", "transport", "--summary", paths["base"]),  # a baseline as a teacher
                (
                    "--primitive",
                    "transport",
                    "--summary",
                    paths["good"],
                    "--baseline",
                    paths["good"],
                ),
                ("--primitive", "transport", "--baseline-only", "--baseline", paths["good"]),
                ("--primitive", "transport", "--baseline-only"),
                ("--primitive", "transport"),
                ("--primitive", "transport", "--summary", str(Path(tmp) / "missing.json")),
            ):
                rc, out = run(*argv)
                self.assertEqual(rc, 2, (argv, out))
                self.assertNotIn("PRIMITIVE_LIMITS_PASS", out)
                self.assertNotIn("PRIMITIVE_BASELINE_OK", out)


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
