"""Offline (no GPU, no Kit) checks of the Synergy PUSH and PRESS primitive envs (DECISIONS D41).

    python3 isaaclab/test_primitive_push_press_offline.py                 # host: numpy half
    isaaclab.sh -p /opt/brainstack-tree/isaaclab/test_primitive_push_press_offline.py --require-isaaclab
                                                    # in brainstack-isaaclab on the TREE

Host half (primitive_eval.py + primitive_lab.py + postcond.py, numpy):
  * the vectorised push scorer agrees with `synergy.primitives.Push` state by state: hand-built
    pass / fail / boundary cases (distance 80 % / 120 %, lateral 2 cm, held object, backwards,
    diagonal direction) and a random population; its error is the reference error
  * the vectorised press scorer + `PressTimer` agree with `synergy.primitives.Press` sample by
    sample on force sequences: steady in band (pass at exactly 0.5 s, not one sample before),
    leaving the band and RESTARTING the 0.5 s timer, both band ends inside, just outside,
    NaN, and a random population of sequences with a different band per env
  * every tolerance is the reference's: mutating `TOL["push_rel"]`, `TOL["push_lateral"]`,
    `TOL["press_hold_s"]` or `HELD_TOL` flips a boundary verdict (the scorer has no constant
    of its own)
  * per-env press timers: resetting some envs restarts only theirs; shapes are checked
  * dispatch (`success` / `error` / `tolerance` / units), and the wipe's post-conditions
    (postcond.py) are the same functions
  * test-split seeds are refused; the push / press ranges stay inside the ID partition, every
    press training band inside the measured holdable force range, the push ranges are the
    task generator's; push / press are not in the held-object `TASKS`
In-image half (Isaac Lab config classes + primitive_mdp terms on fakes, torch, no Kit):
  * both gym ids register; action, PPO and reward tag as the held envs; push and press are
    separate envs, never co-active, no wipe scene; press has the slab and one filtered sensor
    per finger (history = decimation, eager sensor updates, contact reporting on)
  * the commands draw different parameters per env inside their ranges (push direction
    towards the centre +- 60 deg; press point >= 12 cm from the object, band inside the
    measured range), and the parameters ARE the observation's command rows
  * the press clock inside the env: the termination term advances it once per step, a reset
    restarts only the reset envs' clocks, the observation shows it, the post-condition reads it
  * the shared observation (priv-v1) of a push / press env from fake simulator buffers:
    contact force present only with the sensors; the last command is the reset command
    right after a reset
  * `rollout()` scores push / press on the last step before the time-out on a fake env
"""

from __future__ import annotations

import ast
import math
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import postcond  # noqa: E402
import primitive_eval as pe  # noqa: E402
import primitive_lab as lab  # noqa: E402
from synergy import generator, primitives, splits, start_states  # noqa: E402

REQUIRE_ISAACLAB = "--require-isaaclab" in sys.argv
if REQUIRE_ISAACLAB:
    sys.argv.remove("--require-isaaclab")
try:
    import isaaclab.utils.configclass  # noqa: F401  (not a bare `import isaaclab`: see sibling tests)

    HAVE_ISAACLAB = True
except ImportError:
    HAVE_ISAACLAB = False
try:
    import torch

    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False
NEED_IMAGE = unittest.skipUnless(
    HAVE_ISAACLAB and HAVE_TORCH, "needs Isaac Lab + torch (brainstack-isaaclab)"
)
DT = 0.02  # s, the envs' control step (100 Hz physics, decimation 2)


# --------------------------------------------------------------------------- #
# Fake states and the reference checkers.
# --------------------------------------------------------------------------- #
def sim_state(obj_pos, held=False, force_z=0.0, t=0.0, object_width=0.048) -> primitives.SimState:
    """An object at `obj_pos`; `held` = the closed fingers on it at the TCP, else the fingers
    closed on nothing 10 cm above it (what the push env starts with)."""
    obj = np.asarray(obj_pos, dtype=float)
    return primitives.SimState(
        t=float(t),
        ee_pos=obj if held else obj + np.array([0.0, 0.0, 0.10]),
        ee_quat=np.array([0.0, 0.0, 0.0, 1.0]),
        gripper_width=object_width if held else 0.0,
        gripper_closed=True,
        obj_pos=obj,
        obj_quat=np.array([0.0, 0.0, 0.0, 1.0]),
        obj_lin_vel=np.zeros(3),
        contact_force=np.array([0.0, 0.0, float(force_z)]),
        object_width=float(object_width),
    )


def batch(states, force=None) -> dict:
    out = {
        "ee_pos": np.stack([s.ee_pos for s in states]),
        "gripper_width": np.array([s.gripper_width for s in states]),
        "gripper_closed": np.array([s.gripper_closed for s in states]),
        "obj_pos": np.stack([s.obj_pos for s in states]),
        "obj_quat": np.stack([s.obj_quat for s in states]),
        "object_width": np.array([s.object_width for s in states]),
    }
    if force is not None:
        out["normal_force"] = np.asarray(force, dtype=float)
    return out


START = np.array([0.50, -0.05, 0.024])


def push_params(heading_deg: float, distance: float) -> dict:
    h = math.radians(heading_deg)
    return {"dir_x": math.cos(h), "dir_y": math.sin(h), "distance": distance}


def moved(params: dict, along: float, lateral: float = 0.0, dz: float = 0.0) -> np.ndarray:
    u = np.array([params["dir_x"], params["dir_y"], 0.0])
    left = np.array([-params["dir_y"], params["dir_x"], 0.0])
    return START + along * u + lateral * left + np.array([0.0, 0.0, dz])


def ref_push(s, params) -> bool:
    c = primitives.Push(params)
    c.start(sim_state(START))
    return c.update(s)


def vec_push(states, params_list) -> np.ndarray:
    p = np.array([[q["dir_x"], q["dir_y"], q["distance"]] for q in params_list])
    ref = np.array([START] * len(states))
    return pe.success("push", batch(states), p, ref_pos=ref)


def push_cases():
    """(name, state, params, written verdict)."""
    d = 0.10
    p0 = push_params(30.0, d)
    pb = push_params(-135.0, 0.07)
    return [
        ("exact distance", sim_state(moved(p0, d)), p0, True),
        ("81 % of the distance", sim_state(moved(p0, 0.81 * d)), p0, True),
        ("79 % of the distance", sim_state(moved(p0, 0.79 * d)), p0, False),
        ("119 % of the distance", sim_state(moved(p0, 1.19 * d)), p0, True),
        ("121 % of the distance", sim_state(moved(p0, 1.21 * d)), p0, False),
        ("lateral 1.9 cm", sim_state(moved(p0, d, 0.019)), p0, True),
        ("lateral -1.9 cm", sim_state(moved(p0, d, -0.019)), p0, True),
        ("lateral 2.1 cm", sim_state(moved(p0, d, 0.021)), p0, False),
        ("lateral exactly 2 cm (strict <)", sim_state(moved(p0, d, 0.02)), p0, False),
        ("height change does not count", sim_state(moved(p0, d, 0.0, 0.05)), p0, True),
        ("not moved", sim_state(START), p0, False),
        ("pushed backwards", sim_state(moved(p0, -d)), p0, False),
        ("held object at the right place", sim_state(moved(p0, d), held=True), p0, False),
        ("other direction, other distance", sim_state(moved(pb, 0.07, 0.01)), pb, True),
        ("pushed the wrong way round", sim_state(moved(pb, -0.07)), pb, False),
    ]


def ref_press_sequence(forces, params) -> list[bool]:
    """`primitives.Press` over one env's per-step forces (t = k * DT)."""
    c = primitives.Press(params)
    c.start(sim_state(START, t=0.0))
    return [c.update(sim_state(START, force_z=f, t=k * DT)) for k, f in enumerate(forces)]


def vec_press_sequences(force_rows, params_rows) -> np.ndarray:
    """(T, N) verdicts of the vectorised press scorer: one PressTimer, one update per step."""
    forces = np.asarray(force_rows, dtype=float)  # (T, N)
    n = forces.shape[1]
    p = np.array(
        [[0.5, 0.0, lab.PRESS_SURFACE_TOP, q["force_min"], q["force_max"]] for q in params_rows]
    )
    timer = pe.PressTimer(n, DT)
    out = []
    for row in forces:
        state = batch([sim_state(START)] * n, force=row)
        in_band_s = timer.update(row, p[:, 3], p[:, 4])
        out.append(pe.success("press", state, p, in_band_s=in_band_s))
    return np.array(out)


BAND = {"point_x": 0.5, "point_y": 0.0, "point_z": 0.02, "force_min": 8.0, "force_max": 14.0}
HOLD_SAMPLES = 26  # 0.5 s / 0.02 s = 25 intervals = 26 samples, the first reading 0 s


def press_cases():
    """(name, per-step forces, written verdict per step) for BAND."""
    inb, lo, hi = 11.0, BAND["force_min"], BAND["force_max"]
    steady = [inb] * 40
    restart = [inb] * 20 + [7.9] + [inb] * 30
    return [
        ("steady in band", steady, [k >= HOLD_SAMPLES - 1 for k in range(40)]),
        ("at force_min exactly", [lo] * 30, [k >= HOLD_SAMPLES - 1 for k in range(30)]),
        ("at force_max exactly", [hi] * 30, [k >= HOLD_SAMPLES - 1 for k in range(30)]),
        ("just below the band", [lo - 1e-6] * 30, [False] * 30),
        ("just above the band", [hi + 1e-6] * 30, [False] * 30),
        (
            "leaves the band, the timer restarts",
            restart,
            [False] * 21 + [k >= 21 + HOLD_SAMPLES - 1 for k in range(21, 51)],
        ),
        (
            "passes, leaves, passes again only after a new 0.5 s",
            [inb] * 30 + [20.0] + [inb] * 30,
            [k >= HOLD_SAMPLES - 1 for k in range(30)]
            + [False]
            + [k >= 31 + HOLD_SAMPLES - 1 for k in range(31, 61)],
        ),
        ("NaN breaks the run", [inb] * 20 + [float("nan")] + [inb] * 10, [False] * 31),
        ("no contact", [0.0] * 30, [False] * 30),
    ]


def assert_same(case: unittest.TestCase, got, ref, what: str = "") -> None:
    got, ref = np.asarray(got, dtype=bool), np.asarray(ref, dtype=bool)
    case.assertEqual(got.shape, ref.shape, what)
    bad = np.flatnonzero(got.ravel() != ref.ravel())
    case.assertEqual(len(bad), 0, f"{what}: {len(bad)} mismatches, first at {bad[:5].tolist()}")


# --------------------------------------------------------------------------- #
# Host half
# --------------------------------------------------------------------------- #
class TolerancePinTest(unittest.TestCase):
    def test_tolerances_are_the_plan_values(self):
        self.assertEqual(primitives.TOL["push_rel"], 0.20)
        self.assertEqual(primitives.TOL["push_lateral"], 0.02)
        self.assertEqual(primitives.TOL["press_hold_s"], 0.5)
        self.assertEqual(pe.tolerance("push"), 0.20)
        self.assertEqual(pe.tolerance("press"), 0.5)

    def test_the_scorer_has_no_push_or_press_constant_of_its_own(self):
        src = (HERE / "primitive_eval.py").read_text()
        tree = ast.parse(src)
        fns = {"push_components", "push_error", "push_success", "press_in_band", "press_error",
               "press_success"}  # fmt: skip
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in fns:
                body = node.body[1:] if ast.get_docstring(node) else node.body
                roots = {  # `x ** 0.5` is a square root, not a tolerance
                    id(b.right)
                    for stmt in body
                    for b in ast.walk(stmt)
                    if isinstance(b, ast.BinOp) and isinstance(b.op, ast.Pow)
                }
                consts = [
                    c.value
                    for stmt in body
                    for c in ast.walk(stmt)
                    if isinstance(c, ast.Constant)
                    and isinstance(c.value, float)
                    and id(c) not in roots
                ]
                self.assertTrue(set(consts) <= {1e-9}, f"{node.name}: float literals {consts}")
                fns.discard(node.name)
        self.assertEqual(fns, set())
        for key in ("push_rel", "push_lateral", "press_hold_s"):
            self.assertIn(f'primitives.TOL["{key}"]', src)


class PushScorerTest(unittest.TestCase):
    def test_hand_built_cases_match_their_written_verdicts(self):
        cases = push_cases()
        got = vec_push([s for _, s, _, _ in cases], [p for _, _, p, _ in cases])
        assert_same(self, got, [v for *_, v in cases], "written")

    def test_hand_built_cases_match_the_reference_checker(self):
        cases = push_cases()
        got = vec_push([s for _, s, _, _ in cases], [p for _, _, p, _ in cases])
        assert_same(self, got, [ref_push(s, p) for _, s, p, _ in cases], "reference")

    def test_random_population_matches_the_reference_checker(self):
        rng = np.random.default_rng(0)
        states, params = [], []
        for _ in range(3000):
            p = push_params(float(rng.uniform(-180, 180)), float(rng.uniform(0.03, 0.15)))
            along = p["distance"] * float(rng.uniform(0.6, 1.4))
            lateral = float(rng.uniform(-0.035, 0.035))
            states.append(sim_state(moved(p, along, lateral), held=bool(rng.random() < 0.1)))
            params.append(p)
        got = vec_push(states, params)
        ref = [ref_push(s, p) for s, p in zip(states, params, strict=True)]
        assert_same(self, got, ref, "population")
        self.assertGreater(int(got.sum()), 300)
        self.assertGreater(int((~got).sum()), 300)

    def test_error_and_components_are_the_reference_ones(self):
        cases = push_cases()
        states = [s for _, s, _, _ in cases]
        p = np.array([[q["dir_x"], q["dir_y"], q["distance"]] for _, _, q, _ in cases])
        ref_pos = np.array([START] * len(cases))
        err = pe.error("push", batch(states), p, ref_pos=ref_pos)
        along, lateral = pe.push_components(batch(states), p, ref_pos)
        for i, (_, s, q, _) in enumerate(cases):
            c = primitives.Push(q)
            c.start(sim_state(START))
            self.assertAlmostEqual(float(err[i]), c.error(s), places=12)
            a, lat = c.components(s)
            self.assertAlmostEqual(float(along[i]), a, places=12)
            self.assertAlmostEqual(float(lateral[i]), lat, places=12)

    def test_mutating_a_push_tolerance_changes_the_boundary_verdicts(self):
        cases = push_cases()
        states, params = [s for _, s, _, _ in cases], [p for _, _, p, _ in cases]
        base = vec_push(states, params)
        for key, value in (("push_rel", 0.22), ("push_rel", 0.18), ("push_lateral", 0.022),
                           ("push_lateral", 0.018)):  # fmt: skip
            with mock.patch.dict(primitives.TOL, {key: value}):
                self.assertFalse(
                    np.array_equal(vec_push(states, params), base), f"{key}={value} unnoticed"
                )

    def test_a_held_object_never_passes_and_held_tol_matters(self):
        p = push_params(0.0, 0.10)
        # fingers open 2 cm around a 2 cm-wide... object 6 cm below the TCP: not held at 5 cm
        s = sim_state(moved(p, 0.10), held=True)
        s.ee_pos = s.obj_pos + np.array([0.0, 0.0, 0.06])
        self.assertTrue(bool(vec_push([s], [p])[0]))
        with mock.patch.object(primitives, "HELD_TOL", 0.07):
            self.assertFalse(bool(vec_push([s], [p])[0]))

    def test_exact_boundaries_match_the_reference(self):
        """Along exactly 80 % of the distance is IN (<=); lateral exactly 2 cm is OUT (strict <).
        Exact in floating point: start at the origin, direction +x."""
        p = {"dir_x": 1.0, "dir_y": 0.0, "distance": 0.1}
        cases = [((0.08, 0.0), True), ((0.1, 0.02), False), ((0.1, 0.0199), True)]
        for (x, y), written in cases:
            s = sim_state((x, y, 0.0))
            c = primitives.Push(p)
            c.start(sim_state((0.0, 0.0, 0.0)))
            self.assertEqual(c.update(s), written, (x, y))
            got = pe.success(
                "push", batch([s]), np.array([[1.0, 0.0, 0.1]]), ref_pos=np.zeros((1, 3))
            )
            self.assertEqual(bool(got[0]), written, (x, y))

    def test_push_needs_its_reference_position(self):
        p = np.array([[1.0, 0.0, 0.1]])
        with self.assertRaises(KeyError):
            pe.success("push", batch([sim_state(START)]), p)
        with self.assertRaises(KeyError):
            pe.error("push", batch([sim_state(START)]), p)


class PressScorerTest(unittest.TestCase):
    def test_hand_built_sequences_match_their_written_verdicts(self):
        for name, forces, written in press_cases():
            got = vec_press_sequences(np.array(forces)[:, None], [BAND])[:, 0]
            assert_same(self, got, written, name)

    def test_hand_built_sequences_match_the_reference_checker(self):
        for name, forces, _ in press_cases():
            got = vec_press_sequences(np.array(forces)[:, None], [BAND])[:, 0]
            assert_same(self, got, ref_press_sequence(forces, BAND), name)

    def test_the_timer_restarts_when_the_force_leaves_the_band(self):
        timer = pe.PressTimer(1, DT)
        lo, hi = np.array([8.0]), np.array([14.0])
        seen = [float(timer.update(np.array([f]), lo, hi)[0]) for f in [10.0] * 20 + [7.0, 10.0]]
        self.assertAlmostEqual(seen[0], 0.0)
        self.assertAlmostEqual(seen[19], 19 * DT)
        self.assertAlmostEqual(seen[20], -DT)  # out of band
        self.assertAlmostEqual(seen[21], 0.0)  # in band again: 0 s, not 19 * DT

    def test_random_sequences_with_a_band_per_env_match_the_reference(self):
        rng = np.random.default_rng(1)
        n, steps = 64, 120
        bands = []
        for _ in range(n):
            lo = float(rng.uniform(*lab.PRESS_FORCE_MIN_RANGE))
            bands.append(
                {
                    **BAND,
                    "force_min": lo,
                    "force_max": lo + float(rng.uniform(*lab.PRESS_BAND_WIDTH_RANGE)),
                }
            )
        forces = np.empty((steps, n))
        for j, b in enumerate(bands):  # long in-band runs broken by short excursions
            mid = 0.5 * (b["force_min"] + b["force_max"])
            f = mid + rng.normal(0.0, 0.2, steps)
            for k in rng.choice(steps, size=int(rng.integers(0, 5)), replace=False):
                f[k] = b["force_max"] + float(rng.uniform(0.01, 3.0)) * (
                    1 if rng.random() < 0.5 else -1
                )
                if f[k] < b["force_max"]:
                    f[k] = b["force_min"] - float(rng.uniform(0.01, 3.0))
            forces[:, j] = f
        got = vec_press_sequences(forces, bands)
        ref = np.array([ref_press_sequence(forces[:, j], bands[j]) for j in range(n)]).T
        assert_same(self, got, ref, "population")
        self.assertGreater(int(got.sum()), 500)
        self.assertGreater(int((~got).sum()), 500)

    def test_mutating_the_hold_time_changes_the_verdicts(self):
        forces = np.array([11.0] * 40)[:, None]
        base = vec_press_sequences(forces, [BAND])
        for value in (0.48, 0.52):
            with mock.patch.dict(primitives.TOL, {"press_hold_s": value}):
                self.assertFalse(
                    np.array_equal(vec_press_sequences(forces, [BAND]), base), f"hold {value}"
                )

    def test_error_is_newtons_outside_the_band(self):
        p = np.array([[0.5, 0.0, 0.02, 8.0, 14.0]] * 4)
        f = np.array([5.0, 8.0, 14.0, 15.5])
        err = pe.error("press", batch([sim_state(START)] * 4, force=f), p)
        np.testing.assert_allclose(err, [3.0, 0.0, 0.0, 1.5])
        for fi, e in zip(f, err, strict=True):
            c = primitives.Press(BAND)
            self.assertAlmostEqual(c.error(sim_state(START, force_z=fi)), float(e))

    def test_press_needs_the_force_and_this_steps_clock(self):
        p = np.array([[0.5, 0.0, 0.02, 8.0, 14.0]])
        with self.assertRaises(KeyError):
            pe.success("press", batch([sim_state(START)], force=[10.0]), p)
        with self.assertRaises(KeyError):
            pe.success("press", batch([sim_state(START)]), p, in_band_s=np.array([1.0]))

    def test_out_of_band_now_fails_whatever_the_clock_says(self):
        p = np.array([[0.5, 0.0, 0.02, 8.0, 14.0]] * 3)
        s = batch([sim_state(START)] * 3, force=[7.0, 14.5, 10.0])
        got = pe.success("press", s, p, in_band_s=np.array([2.0, 2.0, 2.0]))
        np.testing.assert_array_equal(got, [False, False, True])

    def test_the_surface_point_is_not_part_of_the_post_condition(self):
        far = np.array([[9.0, 9.0, 9.0, 8.0, 14.0]])
        near = np.array([[0.5, 0.0, 0.02, 8.0, 14.0]])
        s = batch([sim_state(START)], force=[10.0])
        np.testing.assert_array_equal(
            pe.success("press", s, far, in_band_s=np.array([0.6])),
            pe.success("press", s, near, in_band_s=np.array([0.6])),
        )


class PressTimerTest(unittest.TestCase):
    def test_per_env_reset_restarts_only_those_envs(self):
        n = 4
        timer = pe.PressTimer(n, DT)
        lo, hi = np.full(n, 8.0), np.full(n, 14.0)
        for _ in range(30):
            timer.update(np.full(n, 10.0), lo, hi)
        timer.reset(np.array([1, 3]))
        np.testing.assert_allclose(timer.in_band_s, [29 * DT, -DT, 29 * DT, -DT])
        s = timer.update(np.full(n, 10.0), lo, hi)
        np.testing.assert_allclose(s, [30 * DT, 0.0, 30 * DT, 0.0])
        timer.reset()
        np.testing.assert_allclose(timer.in_band_s, [-DT] * n)

    def test_one_env_out_of_band_does_not_touch_the_others(self):
        timer = pe.PressTimer(3, DT)
        lo, hi = np.full(3, 8.0), np.full(3, 14.0)
        for k in range(10):
            f = np.array([10.0, 20.0 if k == 5 else 10.0, 10.0])
            s = timer.update(f, lo, hi)
        np.testing.assert_allclose(s, [9 * DT, 3 * DT, 9 * DT])

    def test_bands_are_per_env(self):
        timer = pe.PressTimer(2, DT)
        s = timer.update(np.array([10.0, 10.0]), np.array([8.0, 11.0]), np.array([14.0, 15.0]))
        np.testing.assert_allclose(s, [0.0, -DT])

    def test_shapes_and_dt_are_checked(self):
        with self.assertRaises(ValueError):
            pe.PressTimer(2, 0.0)
        timer = pe.PressTimer(2, DT)
        with self.assertRaises(ValueError):
            timer.update(np.array([10.0, 10.0, 10.0]), 8.0, 14.0)


class DispatchTest(unittest.TestCase):
    def test_units_and_the_primitive_sets(self):
        self.assertEqual(
            pe.ERROR_UNITS, {"transport": "m", "tilt": "rad", "push": "m", "press": "N"}
        )
        self.assertEqual(pe.PRIMITIVES, ("transport", "tilt"))  # the held pair is unchanged
        self.assertEqual(pe.CONTACT_PRIMITIVES, ("push", "press"))
        self.assertEqual(pe.CONTACT_TASKS, lab.CONTACT_TASKS)
        self.assertEqual(pe.PARAM_DIMS["press"], 5)
        self.assertEqual(pe.PARAM_DIMS["push"], 3)
        with self.assertRaises(KeyError):
            pe.tolerance("lift")
        with self.assertRaises(KeyError):
            pe.error("lift", {}, None)

    def test_score_reports_the_push_and_press_units(self):
        out = pe.score("press", [True, False], [False, False], [0.0, 2.0], [False, False])
        self.assertEqual(out["error_unit"], "N")
        self.assertEqual(out["tolerance"], 0.5)
        out = pe.score("push", [True], [False], [0.01], [False])
        self.assertEqual(out["error_unit"], "m")

    def test_the_wipe_post_conditions_are_the_same_functions(self):
        rng = np.random.default_rng(2)
        states = [sim_state(START + np.r_[rng.uniform(-0.15, 0.15, 2), 0.0]) for _ in range(200)]
        b = batch(states)
        plan = push_params(20.0, 0.09)
        ref = {"ref_pos": np.array([START] * len(states))}
        p = np.array([[plan["dir_x"], plan["dir_y"], plan["distance"]]] * len(states))
        np.testing.assert_array_equal(
            postcond.CHECKS["push"](b, plan, ref), pe.push_success(b, p, ref["ref_pos"])
        )
        f = np.r_[
            rng.uniform(0.0, 20.0, 200), 8.0, 14.0, np.nextafter(8.0, 0), np.nextafter(14.0, 20)
        ]
        np.testing.assert_array_equal(
            postcond.in_band(f, 8.0, 14.0), pe.press_in_band(f, 8.0, 14.0)
        )
        np.testing.assert_array_equal(
            postcond.in_band(f[-4:], 8.0, 14.0), [True, True, False, False]
        )

    def test_mask_reset_command(self):
        cmd = np.arange(21, dtype=np.float32).reshape(3, 7)
        out = pe.mask_reset_command(cmd, np.array([False, True, False]), (0, 0, 0, 0, 0, 0, 1))
        np.testing.assert_array_equal(out[0], cmd[0])
        np.testing.assert_array_equal(out[1], [0, 0, 0, 0, 0, 0, 1])
        np.testing.assert_array_equal(out[2], cmd[2])


class SeedAndRangeTest(unittest.TestCase):
    def test_test_split_seeds_are_refused(self):
        self.assertEqual(pe.check_seed(splits.seed_for("val", 0)), "val")
        self.assertEqual(pe.check_seed(splits.seed_for("train", 7)), "train")
        for split in ("calib", "test_id", "test_shift", "test_compound"):
            for k in (0, 999_999):
                with self.assertRaises(splits.SplitLeakError, msg=split):
                    pe.check_seed(splits.seed_for(split, k))

    def test_randomisation_stays_in_the_id_partition(self):
        self.assertEqual(lab.dr_ranges_are_id_only(), [])
        lo, hi = splits.DR_SHIFT["object_friction"]
        self.assertTrue(
            lab.PRESS_SURFACE_FRICTION_RANGE[0] > hi or lab.PRESS_SURFACE_FRICTION_RANGE[1] < lo
        )
        with mock.patch.object(lab, "PRESS_SURFACE_FRICTION_RANGE", (0.5, 1.0)):
            self.assertTrue(lab.dr_ranges_are_id_only())

    def test_the_surface_friction_is_not_the_wipes(self):
        import wipe_lab  # Kit-free

        wipe = wipe_lab.variant().surface_friction
        lo, hi = lab.PRESS_SURFACE_FRICTION_RANGE
        self.assertFalse(lo <= wipe <= hi)
        self.assertTrue(lo <= 1.0 <= hi)  # the contact-force check's measured surface (D23)

    def test_every_press_band_lies_in_the_measured_force_range(self):
        self.assertEqual(lab.PRESS_FORCE_MEASURED, (5.4, 19.0))
        self.assertEqual(lab.press_band_problems(), [])
        self.assertLessEqual(lab.PRESS_FORCE_MIN_RANGE[1] + lab.PRESS_BAND_WIDTH_RANGE[1], 19.0)
        self.assertGreaterEqual(lab.PRESS_FORCE_MIN_RANGE[0], 5.4)
        for name, value in (("PRESS_FORCE_MIN_RANGE", (5.0, 11.0)),
                            ("PRESS_BAND_WIDTH_RANGE", (4.0, 9.0)),
                            ("PRESS_BAND_WIDTH_RANGE", (0.0, 8.0))):  # fmt: skip
            with mock.patch.object(lab, name, value):
                self.assertTrue(lab.press_band_problems(), f"{name}={value} unnoticed")

    def test_push_ranges_are_the_task_generators(self):
        self.assertEqual(lab.PUSH_DISTANCE_RANGE, (0.05, 0.12))
        self.assertAlmostEqual(lab.PUSH_DIR_SPREAD, math.pi / 3)
        self.assertEqual(lab.PUSH_CENTRE, (0.5, 0.0))
        src = (REPO / "synergy" / "generator.py").read_text()
        self.assertIn("p_dist = float(rng.uniform(0.05, 0.12))", src)
        self.assertIn("rng.uniform(-math.pi / 3, math.pi / 3)", src)
        self.assertIn("centre = math.atan2(0.0 - oy, 0.5 - ox)", src)
        self.assertEqual(lab.PRESS_OBJECT_CLEARANCE, 0.12)
        self.assertTrue(hasattr(generator, "make_plan"))

    def test_pushed_objects_and_press_points_stay_on_their_surface(self):
        # furthest a pushed object can go from the start box: 12 cm towards the centre
        (x0, x1), (y0, y1) = lab.OBJECT_XY_RANGES
        sx, sy = lab.PRESS_SURFACE_SIZE[:2]
        cx, cy = lab.PRESS_SURFACE_POS[:2]
        self.assertTrue(cx - sx / 2 < x0 and x1 < cx + sx / 2)
        self.assertTrue(cy - sy / 2 < y0 - 0.04 and y1 + 0.04 < cy + sy / 2)  # a 4.8 cm object fits
        self.assertEqual(lab.PRESS_POINT_RANGES, (start_states.OBJECT_X, start_states.OBJECT_Y))
        self.assertAlmostEqual(lab.PRESS_SURFACE_TOP, 0.02)

    def test_push_and_press_are_not_in_the_held_object_tasks(self):
        self.assertEqual(set(lab.TASKS), {"transport", "tilt"})
        self.assertEqual(set(lab.CONTACT_TASKS), {"push", "press"})
        self.assertEqual(lab.ALL_TASKS, {**lab.TASKS, **lab.CONTACT_TASKS})
        self.assertEqual(len(set(lab.ALL_TASKS.values())), 4)


# --------------------------------------------------------------------------- #
# Part 2 wiring (t_b10c0e5c): train guard, wrapper, eval CLI guard, GPU-check verdict and
# invalid-reset rules, tracking of a press run. Host half.
# --------------------------------------------------------------------------- #
WRAPPER = REPO / "scripts" / "primitive.sh"


def good_contact_check(primitive="push", **over):
    ranges = lab.contact_param_ranges(primitive)
    names = list(ranges)
    stats = {
        "primitive": primitive,
        "device": "cuda:0",
        "num_envs": 4096,
        "action_dim": 7,
        "arm_action": ["TcpDeltaPoseAction", "TcpDifferentialIKAction"],
        "ik_relative": True,
        "gripper_action": "GripperCommandAction",
        "reward_tag": "handwritten",
        "finite": True,
        "steps": 299,
        "param_names": names,
        "param_std": [
            0.0 if i in lab.CONSTANT_PARAMS[primitive] else 0.1 for i in range(len(names))
        ],
        "param_min": [ranges[k][0] for k in names],
        "param_max": [ranges[k][1] for k in names],
        "param_unique": 4096,
        "size_std": [0.0005, 0.0005, 0.0005],
        "start_std": [0.05, 0.14],
        "mass_std": 0.03,
        "friction_std": 0.1,
        "surface_friction_std": 0.1,
        "invalid": {k: 0 for k in lab.CONTACT_CHECK_INVALID},
        "invalid_any": 0,
        "do_nothing_successes": 0,
    }
    stats.update(over)
    return stats


class ContactCheckVerdictTest(unittest.TestCase):
    def test_a_good_run_passes_for_both(self):
        for p in ("push", "press"):
            self.assertEqual(lab.evaluate_contact_check(good_contact_check(p)), [], p)

    def test_each_criterion_fails_on_its_own(self):
        cases = {
            "device": "cpu",
            "action_dim": 8,
            "arm_action": ["DifferentialInverseKinematicsAction"],
            "ik_relative": False,
            "gripper_action": "JointPositionAction",
            "reward_tag": "eureka:abc",
            "finite": False,
            "steps": 0,
            "param_unique": 10,
            "size_std": [0.0, 0.0005, 0.0005],
            "start_std": [0.05, 0.0],
            "mass_std": 0.0,
            "friction_std": None,
            "do_nothing_successes": 100,
            "invalid_any": 100,
        }
        for key, value in cases.items():
            self.assertTrue(lab.evaluate_contact_check(good_contact_check(**{key: value})), key)
        self.assertTrue(
            lab.evaluate_contact_check(good_contact_check("press", surface_friction_std=0.0))
        )
        # push has no slab: its friction key is not required
        self.assertEqual(
            lab.evaluate_contact_check(good_contact_check("push", surface_friction_std=None)), []
        )

    def test_held_or_solved_at_reset_fails_even_below_the_invalid_rate(self):
        for key in ("held_at_reset", "success_at_reset"):
            inv = {k: 0 for k in lab.CONTACT_CHECK_INVALID}
            inv[key] = 1
            why = lab.evaluate_contact_check(good_contact_check(invalid=inv, invalid_any=1))
            self.assertTrue(any(key in w for w in why), why)
        inv = {k: 0 for k in lab.CONTACT_CHECK_INVALID}
        inv["not_resting"] = 81  # 81 / 4096 < 2 %: reported, passes
        self.assertEqual(
            lab.evaluate_contact_check(good_contact_check(invalid=inv, invalid_any=81)), []
        )
        self.assertTrue(lab.evaluate_contact_check(good_contact_check(invalid_any=82)))
        missing = {k: 0 for k in lab.CONTACT_CHECK_INVALID[1:]}
        self.assertTrue(lab.evaluate_contact_check(good_contact_check(invalid=missing)))

    def test_command_ranges_and_variation(self):
        g = good_contact_check("press")
        lo = list(g["param_min"])
        lo[3] = lab.PRESS_FORCE_MIN_RANGE[0] - 0.1  # a band below the measured range
        self.assertTrue(lab.evaluate_contact_check(dict(g, param_min=lo)))
        hi = list(g["param_max"])
        hi[4] = 19.5
        self.assertTrue(lab.evaluate_contact_check(dict(g, param_max=hi)))
        std = list(g["param_std"])
        std[0] = 0.0  # point_x constant: refused; point_z constant: by design
        self.assertTrue(lab.evaluate_contact_check(dict(g, param_std=std)))
        self.assertEqual(lab.contact_param_ranges("press")["point_z"], (lab.PRESS_SURFACE_TOP,) * 2)
        self.assertEqual(lab.contact_param_ranges("press")["force_max"], (9.4, 19.0))
        self.assertEqual(lab.contact_param_ranges("push")["distance"], lab.PUSH_DISTANCE_RANGE)
        self.assertTrue(lab.evaluate_contact_check(dict(g, param_names=["a"])))
        self.assertTrue(lab.evaluate_contact_check(dict(good_contact_check(), primitive="tilt")))
        with self.assertRaises(KeyError):
            lab.contact_param_ranges("transport")
        self.assertEqual(list(lab.contact_param_ranges("press")), list(primitives.PARAMS["press"]))
        self.assertEqual(list(lab.contact_param_ranges("push")), list(primitives.PARAMS["push"]))


class InvalidResetRulesTest(unittest.TestCase):
    """`primitive_check.invalid_resets` on numpy rows, one env per rule."""

    @classmethod
    def setUpClass(cls):
        import primitive_check

        cls.f = staticmethod(primitive_check.invalid_resets)

    def test_one_env_per_rule(self):
        n = 10
        held = np.zeros(n, bool)
        succ = np.zeros(n, bool)
        obj = np.tile([0.5, 0.0], (n, 1))
        tcp = np.tile([0.3, 0.0], (n, 1))  # 20 cm away
        point = np.tile([0.5, 0.2], (n, 1))  # 20 cm away
        force = np.zeros(n)
        z_err = np.zeros(n)
        moved = np.zeros(n)
        early = np.zeros(n, bool)
        held[0] = True
        succ[1] = True
        tcp[2] = [0.5, 0.0799]  # 7.99 cm
        obj[3] = [0.61, 0.0]  # outside x 0.40..0.60
        tcp[3] = [0.3, 0.0]
        point[3] = [0.61, 0.2]
        point[4] = [0.5, 0.1199]
        force[5] = 0.01
        early[6] = True
        z_err[7] = -0.0101
        moved[8] = 0.0101
        m = self.f(held, succ, obj, tcp, z_err, moved, early, point_xy=point, force0=force)
        self.assertEqual(tuple(m), lab.CONTACT_CHECK_INVALID)
        hits = {k: [int(i) for i in np.flatnonzero(v)] for k, v in m.items()}
        self.assertEqual(
            hits,
            {
                "held_at_reset": [0],
                "success_at_reset": [1],
                "tcp_too_close": [2],
                "object_outside_box": [3],
                "point_too_close": [4],
                "force_at_reset": [5],
                "early_during_settle": [6],
                "not_resting": [7],
                "moved_during_settle": [8],
            },
        )

    def test_limits_themselves_are_valid_and_push_has_no_point_or_force(self):
        n = 2
        obj = np.array([[0.40, -0.25], [0.60, 0.25]])
        tcp = obj + [lab.START_TCP_CLEARANCE + 1e-9, 0.0]
        z = np.array([lab.REST_Z_TOL, -lab.REST_Z_TOL])
        m = self.f(np.zeros(n, bool), np.zeros(n, bool), obj, tcp, z, np.full(n, lab.REST_XY_TOL),
                   np.zeros(n, bool))  # fmt: skip
        self.assertFalse(any(v.any() for v in m.values()), m)


class ContactWiringTest(unittest.TestCase):
    def test_train_guard_accepts_push_and_press_with_the_reference_only(self):
        import primitive_train

        for task in (lab.PUSH_TASK, lab.PRESS_TASK):
            self.assertIsNone(primitive_train.check_argv(["--task", task, "--seed", "42"]))
            self.assertIsNone(
                primitive_train.check_argv(["--task", task, "--reward", "handwritten"])
            )
            for tag in (lab.REWARD_TAG_V2, lab.REWARD_TAG_V2B, lab.REWARD_TAG_V2C):
                why = primitive_train.check_argv(["--task", task, "--reward", tag])
                self.assertIn("reference only", why)
            self.assertIn(
                "'val'", primitive_train.check_argv(["--task", task, "--seed", "1000000"])
            )
            self.assertIn(
                "'test_id'", primitive_train.check_argv(["--task", task, "--seed=3000000"])
            )
        self.assertIn(
            "--task", primitive_train.check_argv(["--task", "Isaac-Synergy-Wipe-Franka-v0"])
        )
        tag = lab.REWARD_TAG_PUSH_V2  # D51: push, and nothing else
        self.assertIsNone(primitive_train.check_argv(["--task", lab.PUSH_TASK, "--reward", tag]))
        for task in set(lab.ALL_TASKS.values()) - {lab.PUSH_TASK}:
            why = primitive_train.check_argv(["--task", task, "--reward", tag])
            self.assertIn("push only", why)

    def test_the_push_variant_reaches_the_start_pose_and_keeps_the_slope_at_contact(self):
        self.assertEqual(
            lab.REWARD_PUSH_V2,
            {"push": {"term": "approach", "replaces": "approach", "weight": 3.0, "std": 0.30}},
        )
        v2 = lab.REWARD_PUSH_V2["push"]

        def pays(d, weight, std):
            return weight * (1 - np.tanh(d / std))

        gain = [
            pays(0.26, w, s) - pays(0.31, w, s) for w, s in ((1.0, 0.10), (v2["weight"], v2["std"]))
        ]
        self.assertLess(gain[0], 0.01)  # the reference at the measured median start distance
        self.assertGreater(gain[1], 0.2)
        self.assertAlmostEqual(v2["weight"] / v2["std"], 1.0 / 0.10)
        # waiting at the contact point stays far below what a finished push earns (4 + 4 + 2)
        self.assertLess(v2["weight"], 0.5 * (4 + 4 + 2))

    def test_eval_cli_refuses_the_held_object_diagnostics_on_push_and_press(self):
        args = types.SimpleNamespace(
            task=lab.PRESS_TASK, checkpoint="/c/model_1.pt", checkpoint_sha256=None,
            off_axis=False, hold_still=False, arm_term="primitive", reward="handwritten",
        )  # fmt: skip
        self.assertIsNone(pe.check_policy_args(args))
        for over in ({"off_axis": True}, {"hold_still": True, "checkpoint": None}):
            why = pe.check_policy_args(types.SimpleNamespace(**{**vars(args), **over}))
            self.assertIn("transport and tilt only", why)
        held = types.SimpleNamespace(**{**vars(args), "task": lab.TILT_TASK, "off_axis": True})
        self.assertIsNone(pe.check_policy_args(held))

    @unittest.skipUnless(WRAPPER.is_file(), "scripts/ is not mounted here")
    def test_wrapper_runs_check_train_and_eval_on_push_and_press(self):
        import subprocess

        def run(*argv):
            return subprocess.run(
                ["bash", str(WRAPPER), *argv, "--dry-run"],
                capture_output=True,
                text=True,
                timeout=60,
                cwd=REPO,
                env={"PATH": "/usr/bin:/bin", "NAS_CHECKPOINTS": "/nas/ckpt",
                     "ISAACLAB_IMAGE": "brainstack-isaaclab:test"},
            )  # fmt: skip

        for p, task in lab.CONTACT_TASKS.items():
            r = run("check", "--primitive", p)
            self.assertEqual(r.returncode, 0, r.stderr)
            for needle in ("primitive_check.py", f"--task {task}", "--num_envs 4096",
                           f"--out /checkpoints/isaaclab/primitives/check/{p}_check_seed0.json"):  # fmt: skip
                self.assertIn(needle, r.stdout)
            r = run("train", "--primitive", p, "--max_iterations", "1500", "--seed", "42")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn(
                f"primitive-train --task {task} --headless --max_iterations 1500", r.stdout
            )
            r = run("eval", "--primitive", p, "--checkpoint", "/checkpoints/x/model_1499.pt")
            self.assertEqual(r.returncode, 0, r.stderr)
            for needle in (
                f"--task {task}",
                "--seed 1000000",
                "--episodes 4096",
                "--reward handwritten",
            ):
                self.assertIn(needle, r.stdout)
            for extra in (("--off-axis",), ("--hold-still",)):
                argv = ["eval", "--primitive", p, *extra]
                if extra == ("--off-axis",):
                    argv += ["--checkpoint", "/checkpoints/x/model_1499.pt"]
                r = run(*argv)
                self.assertEqual(r.returncode, 2, r.stdout)
                self.assertIn("transport and tilt only", r.stderr)
        r = run("check", "--primitive", "wipe")
        self.assertEqual(r.returncode, 2)

    @unittest.skipUnless((REPO / "scripts/primitive_track.py").is_file(), "needs scripts/")
    def test_a_tracked_press_run_names_the_force_helper_and_its_evidence(self):
        import json as _json

        sys.path.insert(0, str(REPO / "scripts"))
        import primitive_track as pt

        ckpt = "/checkpoints/isaaclab/runs/logs/rsl_rl/synergy_press_franka/x/model_1499.pt"

        def logs(p, *said):
            train = "\n".join([
                *said,
                "  Learning iteration 1499/1500  ", f"  Total steps: {4096 * 24 * 1500} ",
                "  Mean reward: 1.0", "  Mean episode length: 250.00", "  Mean action std: 0.3",
                "  Metrics/primitive/success: 0.5", "Training time: 1400.0 seconds",
                f"PRIMITIVE_TRAIN_CKPT: {ckpt.replace('press', p)}", "PRIMITIVE_TRAIN_OK",
                "PRIMITIVE_WALL_S: 1500",
                f"PRIMITIVE_RUN: mode=train primitive={p} commit=abc123def456 args=--seed 42",
            ])  # fmt: skip
            s = {"checkpoint": ckpt.replace("press", p), "primitive": p, "split": "val",
                 "reward": "handwritten", "seed": 1000000, "episodes": 4096, "successes": 10,
                 "success_rate": 10 / 4096, "wilson95": [0.001, 0.004], "early_done": 0,
                 "held_final": 0, "ever_success": 20, "error_median": 1.0, "error_unit": "N",
                 "tolerance": 0.5, "scored_at_step": 249, "task": lab.ALL_TASKS[p],
                 "git_commit": "abc123def456"}  # fmt: skip
            ev = "\n".join([
                "PRIMITIVE_EVAL_SUMMARY: " + _json.dumps(s),
                "PRIMITIVE_EVAL_TRACKING: " + _json.dumps(pe.tracking_payload(s)),
                "PRIMITIVE_EVAL_OK: 10/4096", "PRIMITIVE_WALL_S: 60",
                f"PRIMITIVE_RUN: mode=eval primitive={p} commit=abc123def456 args=",
            ])  # fmt: skip
            return pt.read_train(train), pt.read_eval(ev)

        for p in ("push", "press"):
            joined = " ".join(pt.track_argv(p, *logs(p), task_id="t_x"))
            self.assertIn(f"--experiment synergy/w1/franka-{p}-ref", joined)
            self.assertIn("reward=handwritten", joined)
            self.assertIn("gpu_hours=0.4333", joined)
            self.assertEqual("force_evidence=t_99625caa" in joined, p == "press")
            self.assertEqual("force_signal=force.normal_force(" in joined, p == "press")
            self.assertNotIn("max_std", joined)  # a run from before the cap does not claim it
        capped, _ = logs("push", "PRIMITIVE_TRAIN: reward=handwritten-push-v2 max_std=1.0 x=1")
        self.assertEqual((capped["reward"], capped["max_std"]), ("handwritten-push-v2", "1.0"))
        self.assertEqual(pt.main(["--primitive", "press", "--off-axis"]), 2)


# --------------------------------------------------------------------------- #
# In-image half
# --------------------------------------------------------------------------- #
def _press_scorer_torch(forces, bands):
    n = forces.shape[1]
    p = torch.tensor([[0.5, 0.0, 0.02, b["force_min"], b["force_max"]] for b in bands])
    timer = pe.PressTimer(n, DT, like=p)
    out = []
    for row in forces:
        f = torch.tensor(row, dtype=torch.float32)
        state = {"normal_force": f}
        out.append(pe.success("press", state, p, in_band_s=timer.update(f, p[:, 3], p[:, 4])))
    return torch.stack(out).numpy()


@NEED_IMAGE
class TorchScorerTest(unittest.TestCase):
    def test_press_on_float32_tensors_matches_the_reference(self):
        for name, forces, _ in press_cases():
            got = _press_scorer_torch(np.array(forces)[:, None], [BAND])[:, 0]
            assert_same(self, got, ref_press_sequence(forces, BAND), name)

    def test_push_on_float32_tensors_matches_the_reference(self):
        cases = [c for c in push_cases() if "exactly" not in c[0]]  # float32 at the boundary
        b = {
            k: torch.tensor(v, dtype=torch.float32)
            for k, v in batch([s for _, s, _, _ in cases]).items()
        }
        b["gripper_closed"] = b["gripper_closed"].bool()
        p = torch.tensor(
            [[q["dir_x"], q["dir_y"], q["distance"]] for _, _, q, _ in cases], dtype=torch.float32
        )
        ref_pos = torch.tensor(np.array([START] * len(cases)), dtype=torch.float32)
        got = pe.success("push", b, p, ref_pos=ref_pos).numpy()
        assert_same(self, got, [ref_push(s, q) for _, s, q, _ in cases], "torch")

    def test_torch_timer_reset_by_index_tensor(self):
        like = torch.zeros(3)
        timer = pe.PressTimer(3, DT, like=like)
        for _ in range(5):
            timer.update(torch.full((3,), 10.0), torch.full((3,), 8.0), torch.full((3,), 14.0))
        timer.reset(torch.tensor([2]))
        torch.testing.assert_close(timer.in_band_s.float(), torch.tensor([4 * DT, 4 * DT, -DT]))


def _cfgs():
    import primitive_envs

    return primitive_envs


@NEED_IMAGE
class CappedGaussianTest(unittest.TestCase):
    """The std PPO acts with (D51), driven by rsl_rl's loss terms on the real class."""

    def step(self, dist, opt, pull):
        """One Adam step on -0.006 entropy - pull . log_std (`pull` = the surrogate's part)."""
        import torch

        dist.update(torch.zeros(4, 7))
        acted = dist.std[0].detach().clone()
        loss = -0.006 * dist.entropy.mean() - (torch.tensor(pull) * dist.log_std_param).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        return acted

    def test_the_entropy_bonus_alone_cannot_raise_a_std_above_the_cap(self):
        import torch
        from rsl_rl.modules.distribution import GaussianDistribution

        import primitive_ppo

        top = {}
        for cls in (GaussianDistribution, primitive_ppo.CappedGaussianDistribution):
            dist = cls(7, init_std=1.0, std_type="log")
            opt = torch.optim.Adam(dist.parameters(), lr=1e-2)
            for _ in range(300):
                acted = self.step(dist, opt, [0.0] * 7)
            top[cls.__name__] = float(acted.max())
        self.assertGreater(top["GaussianDistribution"], 10.0)  # what happened to the gripper
        self.assertLessEqual(top["CappedGaussianDistribution"], 1.0 + 1e-6)

    def test_a_capped_dimension_still_shrinks_when_the_reward_asks_for_it(self):
        import torch

        import primitive_ppo

        dist = primitive_ppo.CappedGaussianDistribution(7)
        opt = torch.optim.Adam(dist.parameters(), lr=1e-2)
        for _ in range(100):
            self.step(dist, opt, [0.0] * 7)  # sits on the cap
        for _ in range(100):
            acted = self.step(dist, opt, [-0.05] + [0.0] * 6)
        self.assertLess(float(acted[0]), 0.7)
        self.assertAlmostEqual(float(acted[1]), 1.0, places=5)

    def test_it_samples_like_the_stock_gaussian_and_loads_its_checkpoints(self):
        import torch
        from rsl_rl.modules.distribution import GaussianDistribution

        import primitive_ppo

        stock = GaussianDistribution(7, init_std=1.0, std_type="log")
        with torch.no_grad():  # arm dims below the cap, the gripper as the first push run left it
            stock.log_std_param[:] = torch.tensor([-1.0] * 6 + [14.7])
        mine = primitive_ppo.CappedGaussianDistribution(7)
        mine.load_state_dict(stock.state_dict())  # strict: the same parameter name and shape
        mean = torch.randn(5, 7)
        stock.update(mean)
        with torch.inference_mode():  # how rsl_rl collects its rollouts
            mine.update(mean)
        torch.testing.assert_close(mine.std[:, :6], stock.std[:, :6])
        self.assertTrue(bool((mine.std[:, 6] == 1.0).all()))
        torch.testing.assert_close(mine.deterministic_output(mean), mean)

    def test_settings_that_make_no_sense_are_refused(self):
        import primitive_ppo

        for kw in ({"std_type": "scalar"}, {"init_std": 2.0}, {"max_std": 0.5}, {"init_std": 0.0}):
            with self.assertRaises(ValueError):
                primitive_ppo.CappedGaussianDistribution(7, **kw)


@NEED_IMAGE
class EnvConfigTest(unittest.TestCase):
    def test_both_gym_ids_register_with_their_configs(self):
        import gymnasium as gym

        pe_mod = _cfgs()
        for prim, task in lab.CONTACT_TASKS.items():
            spec = gym.spec(task)
            self.assertTrue(
                spec.kwargs["env_cfg_entry_point"].endswith(pe_mod.CONTACT_ENV_CFGS[prim].__name__)
            )
            self.assertTrue(
                spec.kwargs["rsl_rl_cfg_entry_point"].endswith(
                    pe_mod.CONTACT_AGENT_CFGS[prim].__name__
                )
            )
        for task in lab.TASKS.values():  # the held pair still registered, unchanged
            self.assertIn(task, gym.registry)

    def test_action_reward_tag_and_ppo_are_the_held_envs(self):
        m = _cfgs()
        for prim, cls in m.CONTACT_ENV_CFGS.items():
            cfg = cls()
            self.assertEqual(cfg.primitive, prim)
            self.assertEqual(cfg.reward_tag, lab.REWARD_TAG)
            self.assertEqual(cfg.actions.arm_action.class_type, "primitive_mdp:TcpDeltaPoseAction")
            self.assertEqual(tuple(cfg.actions.arm_action.scale), lab.ARM_ACTION_SCALE)
            self.assertEqual(tuple(cfg.actions.arm_action.max_delta), lab.ARM_MAX_DELTA)
            self.assertEqual(
                cfg.actions.gripper_action.class_type, "primitive_mdp:GripperCommandAction"
            )
            self.assertEqual(cfg.episode_length_s, lab.EPISODE_S)
            self.assertEqual(m.CONTACT_AGENT_CFGS[prim]().actor.distribution_cfg.std_type, "log")

    def test_ppo_is_the_stock_lift_config_with_a_capped_log_std_only(self):
        from isaaclab_tasks.manager_based.manipulation.lift.config.franka.agents.rsl_rl_ppo_cfg import (
            LiftCubePPORunnerCfg,
        )

        m = _cfgs()
        stock = LiftCubePPORunnerCfg().to_dict()
        for prim, cls in m.CONTACT_AGENT_CFGS.items():
            mine = cls().to_dict()
            dist = mine["actor"].pop("distribution_cfg")
            self.assertEqual(dist, {
                "class_name": "primitive_ppo:CappedGaussianDistribution",
                "init_std": stock["actor"]["distribution_cfg"]["init_std"],
                "std_type": "log", "max_std": 1.0,
            })  # fmt: skip
            self.assertEqual(dist["max_std"], dist["init_std"])  # no new constant
            want = {
                **stock,
                "actor": {k: v for k, v in stock["actor"].items() if k != "distribution_cfg"},
            }
            self.assertEqual(mine.pop("experiment_name"), f"synergy_{prim}_franka")
            want.pop("experiment_name")
            self.assertEqual(mine, want)
        for cls in m.AGENT_CFGS.values():  # the held pair is untouched
            self.assertNotIn("max_std", cls().to_dict()["actor"]["distribution_cfg"])

    def test_only_the_reference_reward_exists_for_push_and_press(self):
        m = _cfgs()
        try:
            m.select_reward(lab.REWARD_TAG_V2)
            for cls in m.CONTACT_ENV_CFGS.values():
                with self.assertRaises(KeyError):
                    cls()
        finally:
            m.select_reward(lab.REWARD_TAG)

    def test_the_push_variant_changes_the_approach_term_and_nothing_else(self):
        m = _cfgs()
        ref = m.PushEnvCfg()
        self.assertIs(type(ref.rewards), m.PushRewardsCfg)  # the default did not move
        self.assertEqual(
            (ref.rewards.approach.weight, ref.rewards.approach.params["std"]), (1.0, 0.10)
        )
        try:
            m.select_reward(lab.REWARD_TAG_PUSH_V2)
            v2 = m.PushEnvCfg()
            for cls in (m.PressEnvCfg, m.TransportEnvCfg, m.TiltEnvCfg):
                with self.assertRaises(KeyError):
                    cls()
        finally:
            m.select_reward(lab.REWARD_TAG)
        self.assertEqual(v2.reward_tag, "handwritten-push-v2")
        a, b = ref.to_dict(), v2.to_dict()
        self.assertEqual(
            (a.pop("reward_tag"), b.pop("reward_tag")), ("handwritten", "handwritten-push-v2")
        )
        self.assertEqual(
            (b["rewards"]["approach"]["weight"], b["rewards"]["approach"]["params"]["std"]),
            (3.0, 0.30),
        )
        b["rewards"]["approach"]["weight"], b["rewards"]["approach"]["params"]["std"] = 1.0, 0.10
        self.assertEqual(a, b)
        self.assertIn("never Eureka or H3 evidence", " ".join(m.PushRewardsV2Cfg.__doc__.split()))

    def test_one_primitive_per_env_and_no_wipe_scene(self):
        m = _cfgs()
        for prim, cls in m.CONTACT_ENV_CFGS.items():
            cfg = cls()
            terms = [k for k in vars(cfg.commands) if not k.startswith("_")]
            self.assertEqual(terms, ["primitive"])
            self.assertEqual(
                cfg.commands.primitive.class_type, f"primitive_mdp:{prim.capitalize()}Command"
            )
        src = (HERE / "primitive_envs.py").read_text() + (HERE / "primitive_mdp.py").read_text()
        tree = ast.parse(src.replace("from __future__ import annotations", "", 1))
        imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        imported |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
        self.assertFalse([i for i in imported if "wipe" in i])
        self.assertNotIn("Wipe", src.replace("wipe scene", ""))

    def test_press_scene_has_the_slab_and_one_filtered_sensor_per_finger(self):
        m = _cfgs()
        cfg = m.PressEnvCfg()
        self.assertTrue(cfg.scene.robot.spawn.activate_contact_sensors)
        self.assertFalse(cfg.scene.lazy_sensor_update)
        self.assertEqual(cfg.decimation, m.PRESS_HISTORY_LENGTH)
        plate = cfg.scene.plate
        self.assertEqual(plate.prim_path, "{ENV_REGEX_NS}/Plate")
        self.assertTrue(plate.spawn.rigid_props.kinematic_enabled)
        self.assertEqual(tuple(plate.spawn.size), lab.PRESS_SURFACE_SIZE)
        self.assertEqual(tuple(plate.init_state.pos), lab.PRESS_SURFACE_POS)
        for name, finger in (
            ("contact_left", "panda_leftfinger"),
            ("contact_right", "panda_rightfinger"),
        ):
            s = getattr(cfg.scene, name)
            self.assertEqual(s.prim_path, "{ENV_REGEX_NS}/Robot/" + finger)
            self.assertEqual(list(s.filter_prim_paths_expr), ["{ENV_REGEX_NS}/Plate"])
            self.assertEqual(s.history_length, cfg.decimation)
            self.assertEqual(s.update_period, 0.0)
        ev = cfg.events.surface_friction
        self.assertEqual(ev.params["asset_cfg"].name, "plate")
        self.assertEqual(ev.params["static_friction_range"], lab.PRESS_SURFACE_FRICTION_RANGE)
        self.assertEqual(ev.mode, "startup")
        self.assertEqual(cfg.events.reset_object.params["surface_top"], lab.PRESS_SURFACE_TOP)
        self.assertEqual(cfg.terminations.press_clock.func, "primitive_mdp:press_clock")
        push = m.PushEnvCfg()
        self.assertFalse(hasattr(push.scene, "plate"))
        self.assertFalse(hasattr(push.scene, "contact_left"))
        self.assertEqual(push.events.reset_object.params["surface_top"], lab.TABLE_TOP)

    def test_randomisation_terms_use_the_lab_ranges(self):
        m = _cfgs()
        for cls in m.CONTACT_ENV_CFGS.values():
            ev = cls().events
            self.assertEqual(ev.object_scale.params["scale_range"]["x"], lab.OBJECT_SCALE_RANGE)
            self.assertEqual(
                ev.object_friction.params["static_friction_range"], lab.OBJECT_FRICTION_RANGE
            )
            self.assertEqual(
                ev.object_mass.params["mass_distribution_params"], lab.OBJECT_MASS_RANGE
            )
            self.assertEqual(ev.object_mass.mode, "reset")
            self.assertEqual(ev.reset_object.params["joint_noise"], lab.JOINT_NOISE)
        cmd = m.PressEnvCfg().commands.primitive
        self.assertEqual(cmd.force_min_range, lab.PRESS_FORCE_MIN_RANGE)
        self.assertEqual(cmd.band_width_range, lab.PRESS_BAND_WIDTH_RANGE)
        self.assertEqual(cmd.object_clearance, lab.PRESS_OBJECT_CLEARANCE)
        cmd = m.PushEnvCfg().commands.primitive
        self.assertEqual(cmd.distance_range, lab.PUSH_DISTANCE_RANGE)
        self.assertEqual(cmd.direction_spread, lab.PUSH_DIR_SPREAD)

    def test_the_observation_is_the_shared_one_plus_the_command(self):
        m = _cfgs()
        push = m.PushEnvCfg().observations.policy
        press = m.PressEnvCfg().observations.policy
        self.assertEqual(push.shared.func, "primitive_mdp:shared_observation")
        self.assertEqual(push.command.params, {"command_name": "primitive"})
        self.assertEqual(press.press_clock.func, "primitive_mdp:press_clock_obs")
        for g in (push, press):
            self.assertFalse(g.enable_corruption)

    def test_every_mdp_string_names_something_primitive_mdp_defines(self):
        tree = ast.parse((HERE / "primitive_mdp.py").read_text())
        defined = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        m = _cfgs()

        def strings(obj, seen):
            if id(obj) in seen:
                return
            seen.add(id(obj))
            if isinstance(obj, str):
                if obj.startswith("primitive_mdp:"):
                    yield obj.split(":", 1)[1]
                return
            if isinstance(obj, dict):
                for v in obj.values():
                    yield from strings(v, seen)
            elif isinstance(obj, (list, tuple)):
                for v in obj:
                    yield from strings(v, seen)
            elif hasattr(obj, "__dict__") and not isinstance(obj, type):
                for v in vars(obj).values():
                    yield from strings(v, seen)

        for cls in m.CONTACT_ENV_CFGS.values():
            names = set(strings(cls(), set()))
            self.assertTrue(names)
            self.assertFalse(names - defined, f"{cls.__name__}: undefined {names - defined}")


# ---------------------------------------------------------------- terms on fakes
def _mdp():
    import primitive_mdp

    return primitive_mdp


def _fake_command(kind: str, n: int, obj_xy, seed: int = 0):
    """A real PushCommand / PressCommand without an env: the attributes __init__ builds."""
    m, cfgs = _mdp(), _cfgs()
    torch.manual_seed(seed)
    cls = m.PushCommand if kind == "push" else m.PressCommand
    term = cls.__new__(cls)
    term.cfg = (cfgs.PushCommandCfg if kind == "push" else cfgs.PressCommandCfg)(
        resampling_time_range=cfgs.NEVER_RESAMPLE
    )
    term._env = None
    term.robot = types.SimpleNamespace(data=types.SimpleNamespace(root_pos_w=torch.zeros(n, 3)))
    pos = torch.zeros(n, 3)
    pos[:, :2] = torch.tensor(obj_xy, dtype=torch.float32)
    pos[:, 2] = 0.024
    term.obj = types.SimpleNamespace(
        data=types.SimpleNamespace(root_pos_w=pos, root_quat_w=torch.tensor([[0.0, 0, 0, 1]] * n))
    )
    type(term).num_envs = property(lambda self: n)
    type(term).device = property(lambda self: "cpu")
    term._command = torch.zeros(n, cls.dim)
    term.ref_obj_pos_w = torch.zeros(n, 3)
    term.ref_obj_quat_w = torch.zeros(n, 4)
    term.metrics = {}
    if kind == "press":
        term.timer = pe.PressTimer(n, DT, like=term._command)
    return term


@NEED_IMAGE
class CommandTermTest(unittest.TestCase):
    N = 512

    def setUp(self):
        rng = np.random.default_rng(3)
        self.obj_xy = np.stack(
            [
                rng.uniform(*start_states.OBJECT_X, self.N),
                rng.uniform(*start_states.OBJECT_Y, self.N),
            ],
            -1,
        )
        self.ids = torch.arange(self.N)

    def tearDown(self):
        m = _mdp()
        for cls in (m.PushCommand, m.PressCommand):  # drop the fake properties
            for attr in ("num_envs", "device"):
                if attr in cls.__dict__:
                    delattr(cls, attr)

    def test_push_parameters_vary_per_env_inside_their_ranges(self):
        term = _fake_command("push", self.N, self.obj_xy)
        term._resample_command(self.ids)
        c = term.command.numpy()
        np.testing.assert_allclose(np.hypot(c[:, 0], c[:, 1]), 1.0, atol=1e-6)
        lo, hi = lab.PUSH_DISTANCE_RANGE
        self.assertTrue(((c[:, 2] >= lo) & (c[:, 2] <= hi)).all())
        to_centre = np.arctan2(0.0 - self.obj_xy[:, 1], 0.5 - self.obj_xy[:, 0])
        off = np.angle(np.exp(1j * (np.arctan2(c[:, 1], c[:, 0]) - to_centre)))
        self.assertLessEqual(float(np.abs(off).max()), lab.PUSH_DIR_SPREAD + 1e-5)
        self.assertGreater(
            float(np.abs(off).max()), 0.9 * lab.PUSH_DIR_SPREAD
        )  # the spread is used
        self.assertGreater(len(np.unique(c.round(6), axis=0)), self.N - 2)
        self.assertGreater(float(c[:, 2].std()), 0.01)
        np.testing.assert_allclose(term.ref_obj_pos_w[:, :2].numpy(), self.obj_xy, atol=1e-6)
        # the post-condition's params are the command (frame-free)
        torch.testing.assert_close(term.params(), term.command)

    def test_press_parameters_vary_per_env_inside_their_ranges(self):
        term = _fake_command("press", self.N, self.obj_xy)
        term._resample_command(self.ids)
        c = term.command.numpy()
        (x0, x1), (y0, y1) = lab.PRESS_POINT_RANGES
        self.assertTrue(
            ((c[:, 0] >= x0) & (c[:, 0] <= x1) & (c[:, 1] >= y0) & (c[:, 1] <= y1)).all()
        )
        np.testing.assert_allclose(c[:, 2], lab.PRESS_SURFACE_TOP)
        gap = np.hypot(c[:, 0] - self.obj_xy[:, 0], c[:, 1] - self.obj_xy[:, 1])
        self.assertGreaterEqual(float((gap >= lab.PRESS_OBJECT_CLEARANCE).mean()), 0.999)
        lo, hi = lab.PRESS_FORCE_MEASURED
        self.assertTrue(
            ((c[:, 3] >= lo) & (c[:, 4] <= hi + 1e-5) & (c[:, 4] - c[:, 3] >= 4.0 - 1e-5)).all()
        )
        for col in range(5):
            if col != 2:
                self.assertGreater(float(c[:, col].std()), 1e-3, f"column {col} does not vary")
        self.assertEqual(tuple(term.params().shape), (self.N, 5))

    def test_the_command_is_what_the_observation_reads(self):
        from isaaclab_tasks.manager_based.manipulation.lift import mdp as lift_mdp

        for kind in ("push", "press"):
            term = _fake_command(kind, 8, self.obj_xy[:8])
            term._resample_command(torch.arange(8))
            env = types.SimpleNamespace(
                command_manager=types.SimpleNamespace(get_command=lambda name, t=term: t.command)
            )
            obs = lift_mdp.generated_commands(env, "primitive")
            torch.testing.assert_close(obs, term.command)
            self.assertEqual(len({tuple(r) for r in obs.tolist()}), 8, kind)

    def test_press_clock_resets_only_the_resampled_envs(self):
        n = 4
        term = _fake_command("press", n, self.obj_xy[:n])
        term._resample_command(torch.arange(n))
        mid = 0.5 * (term.command[:, 3] + term.command[:, 4])
        for _ in range(30):
            term.update_clock(mid)
        term._resample_command(torch.tensor([0, 2]))  # what a reset of envs 0 and 2 does
        torch.testing.assert_close(
            term.in_band_s.float(), torch.tensor([-DT, 29 * DT, -DT, 29 * DT])
        )
        mid = 0.5 * (term.command[:, 3] + term.command[:, 4])  # envs 0, 2 have new bands
        term.update_clock(mid)
        torch.testing.assert_close(
            term.in_band_s.float(), torch.tensor([0.0, 30 * DT, 0.0, 30 * DT])
        )

    def test_the_termination_term_advances_the_clock_and_never_terminates(self):
        m = _mdp()
        n = 3
        term = _fake_command("press", n, self.obj_xy[:n])
        term._resample_command(torch.arange(n))
        env = types.SimpleNamespace(
            num_envs=n,
            device="cpu",
            command_manager=types.SimpleNamespace(get_term=lambda name: term),
        )
        f = 0.5 * (term.command[:, 3] + term.command[:, 4])
        f[1] = 0.0
        with mock.patch.object(m, "press_normal_force", return_value=f):
            for k in range(HOLD_SAMPLES):
                done = m.press_clock(env)
                self.assertFalse(bool(done.any()))
        torch.testing.assert_close(
            term.in_band_s.float(),
            torch.tensor([(HOLD_SAMPLES - 1) * DT, -DT, (HOLD_SAMPLES - 1) * DT]),
        )
        torch.testing.assert_close(m.press_clock_obs(env)[:, 0], term.in_band_s.float())
        state = {"normal_force": f}
        torch.testing.assert_close(term.success_now(state), torch.tensor([True, False, True]))


class _Data(types.SimpleNamespace):
    pass


def _fake_env(n: int, kind: str, steps):
    """Enough of a ManagerBasedRLEnv for `sim_state` / `shared_state` / `last_command`."""
    m = _mdp()
    g = torch.Generator().manual_seed(4)
    term = _fake_command(kind, n, np.stack([np.linspace(0.42, 0.58, n), np.zeros(n)], -1))
    term._resample_command(torch.arange(n))
    robot = types.SimpleNamespace(
        data=_Data(
            joint_pos=torch.rand(n, 9, generator=g),
            joint_vel=torch.rand(n, 9, generator=g),
            root_pos_w=torch.zeros(n, 3),
            root_quat_w=torch.tensor([[0.0, 0, 0, 1]] * n),
        )
    )
    ee = types.SimpleNamespace(
        data=_Data(
            target_pos_w=torch.rand(n, 1, 3, generator=g),
            target_quat_w=torch.tensor([[[1.0, 0, 0, 0]]] * n),
        )
    )
    arm = types.SimpleNamespace(processed_actions=torch.full((n, 6), 0.01))
    grip = types.SimpleNamespace(
        raw_actions=torch.full((n, 1), 1.7), closed=torch.ones(n, dtype=torch.bool)
    )
    sensors = {"contact_left": object(), "contact_right": object()} if kind == "press" else {}
    env = types.SimpleNamespace(
        num_envs=n,
        device="cpu",
        scene=types.SimpleNamespace(
            sensors=sensors,
            __getitem__=None,
        ),
        action_manager=types.SimpleNamespace(
            get_term=lambda name: arm if name == "arm_action" else grip
        ),
        command_manager=types.SimpleNamespace(get_term=lambda name: term),
        episode_length_buf=torch.tensor(steps),
        _synergy_object_size=torch.full((n, 3), 0.048),
        _synergy_finger_ids=[7, 8],
        _synergy_franka_joint_ids=list(range(9)),
    )
    items = {"robot": robot, "object": term.obj, "ee_frame": ee}

    class Scene(types.SimpleNamespace):
        def __getitem__(self, key):
            return items[key]

    env.scene = Scene(sensors=sensors)
    return env, term, m


@NEED_IMAGE
class SharedObservationTest(unittest.TestCase):
    def tearDown(self):
        CommandTermTest.tearDown(self)

    def test_push_observation_has_no_contact_force_and_reset_rows_get_the_reset_command(self):
        from synergy.executor import observation

        env, term, m = _fake_env(3, "push", [0, 5, 9])
        state = m.shared_state(env)
        self.assertIsNone(state["contact_force"])
        self.assertNotIn("normal_force", m.sim_state(env))
        lc = state["last_command"]
        torch.testing.assert_close(lc[0], torch.tensor(observation.RESET_COMMAND))
        torch.testing.assert_close(lc[1], torch.tensor([0.01] * 6 + [1.0]))  # gripper clipped
        obs = m.shared_observation(env)
        self.assertEqual(tuple(obs.shape), (3, observation.OBS_DIM))
        parts = observation.split(obs)
        torch.testing.assert_close(parts["force_valid"], torch.zeros(3, 1))
        torch.testing.assert_close(parts["obj_pos"], term.obj.data.root_pos_w)

    def test_press_observation_carries_the_measured_contact_force(self):
        from synergy.executor import observation

        env, term, m = _fake_env(2, "press", [3, 3])
        f3 = torch.tensor([[0.0, 0.0, 9.0], [0.0, 0.0, 12.5]])
        with mock.patch.object(m.force, "normal_force", return_value=f3[:, 2]) as nf, \
                mock.patch.object(m.force, "contact_force", return_value=f3):  # fmt: skip
            state = m.sim_state(env)
            torch.testing.assert_close(state["normal_force"], f3[:, 2])
            kwargs = nf.call_args.kwargs
            self.assertEqual(kwargs["reduce"], lab.PRESS_FORCE_REDUCE)
            self.assertTrue(kwargs["require_filtered"])
            parts = observation.split(m.shared_observation(env))
        torch.testing.assert_close(parts["contact_force"], f3)
        torch.testing.assert_close(parts["force_valid"], torch.ones(2, 1))


class _RolloutTerm:
    def __init__(self, kind, n):
        self.primitive = kind
        self.ref_obj_pos_w = torch.zeros(n, 3)
        self.ref_obj_quat_w = torch.tensor([[0.0, 0, 0, 1]] * n)
        if kind == "push":
            self.command = torch.tensor([[1.0, 0.0, 0.10]] * n)
        else:
            self.command = torch.tensor([[0.5, 0.0, 0.02, 8.0, 14.0]] * n)
        self.timer = pe.PressTimer(n, DT, like=self.command)

    def params(self):
        return self.command

    @property
    def in_band_s(self):
        return self.timer.in_band_s


class _RolloutEnv:
    """Fake env: object x moves 1 mm per step (push), force per env per step (press)."""

    def __init__(self, kind, n, horizon, forces=None, early_at=None):
        self.kind, self.num_envs, self.device = kind, n, "cpu"
        self.max_episode_length = horizon
        self.episode_length_buf = torch.zeros(n, dtype=torch.long)
        self.term = _RolloutTerm(kind, n)
        self.command_manager = types.SimpleNamespace(get_term=lambda name: self.term)
        self.k = 0
        self.forces = forces
        self.early_at = early_at or {}

    def step(self):
        self.k += 1
        done = torch.zeros(self.num_envs, dtype=torch.bool)
        for env_id, k in self.early_at.items():
            done[env_id] = self.k == k
        if self.kind == "press":
            f = torch.tensor(self.forces[self.k - 1], dtype=torch.float32)
            self.term.timer.update(f, self.term.command[:, 3], self.term.command[:, 4])
        return done

    def state(self, _env):
        n = self.num_envs
        x = torch.full((n,), 0.001 * self.k)
        out = {
            "ee_pos": torch.tensor([[0.0, 0.0, 0.1]] * n),
            "gripper_width": torch.zeros(n),
            "gripper_closed": torch.ones(n, dtype=torch.bool),
            "obj_pos": torch.stack([x, torch.zeros(n), torch.zeros(n)], -1),
            "obj_quat": torch.tensor([[0.0, 0, 0, 1]] * n),
            "object_width": torch.full((n,), 0.048),
        }
        if self.kind == "press":
            out["normal_force"] = torch.tensor(self.forces[max(self.k - 1, 0)], dtype=torch.float32)
        return out


@NEED_IMAGE
class RolloutTest(unittest.TestCase):
    def test_push_is_scored_on_the_last_step_before_the_time_out(self):
        # 100 steps of horizon: 99 taken -> x = 9.9 cm: in 20 % of 10 cm. An early end fails.
        env = _RolloutEnv("push", 3, 100, early_at={2: 50})
        r = pe.rollout(env, "push", env.step, env.state)
        self.assertEqual(r["success"].tolist(), [True, True, False])
        self.assertAlmostEqual(float(r["error"][0]), 0.001, places=6)
        self.assertEqual(env.k, 99)
        # ever: x reached 8 cm (>= 80 %) at step 80
        self.assertEqual(r["ever"].tolist(), [True, True, False])

    def test_press_reads_the_clock_of_the_scored_step(self):
        horizon = 60
        steps = horizon - 1
        f = np.full((steps, 3), 11.0)
        f[steps - 10, 1] = 20.0  # env 1 left the band 10 steps before the end: < 0.5 s since
        f[:, 2] = 3.0  # env 2 never in band
        env = _RolloutEnv("press", 3, horizon, forces=f.tolist())
        r = pe.rollout(env, "press", env.step, env.state)
        self.assertEqual(r["success"].tolist(), [True, False, False])
        self.assertEqual(r["ever"].tolist(), [True, True, False])
        self.assertEqual(r["error"].tolist(), [0.0, 0.0, 5.0])
        self.assertEqual(tuple(r["params"].shape), (3, 5))
        out = pe.summarise("press", r)
        self.assertEqual(out["successes"], 1)
        self.assertEqual(out["error_unit"], "N")


if __name__ == "__main__":
    if REQUIRE_ISAACLAB and not (HAVE_ISAACLAB and HAVE_TORCH):
        print("push/press offline: Isaac Lab + torch required (--require-isaaclab) but missing")
        sys.exit(1)
    prog = unittest.main(exit=False, verbosity=1)
    r = prog.result
    failed = len(r.failures) + len(r.errors)
    skipped = len(r.skipped)
    passed = r.testsRun - failed - skipped
    tail = (
        ""
        if not skipped
        else (
            f", {skipped} skipped"
            + ("" if HAVE_ISAACLAB else " (Isaac Lab + torch half needs the image)")
        )
    )
    print(f"push/press offline: {failed} failed, {passed} passed{tail}")
    sys.exit(1 if failed else 0)
