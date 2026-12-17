"""Offline (no GPU, no Kit) checks of the Pilot B wipe scene and its press / push post-conditions.

    python3 isaaclab/test_wipe_offline.py                               # host: numpy half
    isaaclab.sh -p /opt/brainstack-tree/isaaclab/test_wipe_offline.py --require-isaaclab
                                                    # in brainstack-isaaclab on the TREE

Host half (wipe_lab.py, postcond.py, numpy):
  * the success function on hand-built episodes: the whole path in band, 79 % vs 81 % of it,
    the force above and below a FIXTURE band, the band's edges, no contact, off the line, a
    stretch crossed in the air and wiped later, an approach over the path; and on episodes
    RECORDED by the GPU check (fixtures/wipe_states.json)
  * no force band configured -> WipeConfigError (None, MISSING, half a band, out of order)
  * start states: the draw is a function of the seed, the path is at least 20 cm and stays on
    the surface with the object, calib / test seeds and every split but `none` are refused
    (test_compound until the preregistration is approved), save / load / edited file,
    restore errors at the 1e-5 tolerance
  * the wipe as primitive parameters, the scripted reference
  * postcond.py: press / push against synergy.primitives' checkers, the press clock, the
    PLAN.md 4.9 column names, schema validation of a press + push episode
  * `settle_start_state` (reset, one hold step, reset before every scored episode) on a fake
    env with the measured box jump, its verdict, and that the check's episodes start with it
  * the check's verdict, scripts/wipe_check.sh argv, the Makefile switch, scripts/wipe_track.py
In-image half (torch, Isaac Lab config classes, no Kit):
  * `WipeEnvCfg` without a force band does not validate; `make_env_cfg` builds the scene of
    the variant with the finger sensors of the force check and the task-space action of the
    primitive envs; the gym id has no RL agent
  * the success function and the post-conditions on torch tensors
"""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
import tempfile
import unittest
from dataclasses import MISSING, fields, replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import force  # noqa: E402
import postcond  # noqa: E402
import primitive_lab as lab  # noqa: E402
import wipe_check  # noqa: E402
import wipe_lab  # noqa: E402
from synergy import primitives, schema, splits  # noqa: E402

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

WRAPPER = REPO / "scripts" / "wipe_check.sh"
HAVE_SCRIPTS = WRAPPER.is_file()
RECORDED = HERE / "fixtures" / "wipe_states.json"
P = wipe_lab.variant()
# FIXTURE bands for these tests only. The preregistered band is not set anywhere.
BAND = (5.0, 12.0)
OTHER_BANDS = ((2.0, 4.0), (5.0, 12.0), (15.0, 25.0))
L = 0.20
TCP_DOWN = (1.0, 0.0, 0.0, 0.0)  # tool axis = -z, hand x = world x
IDENT = np.array([0.0, 0.0, 0.0, 1.0])
BAD_BANDS = (
    None, MISSING, (None, 12.0), (5.0, None), (MISSING, 12.0), (0.0, 12.0), (-1.0, 12.0),
    (12.0, 5.0), (5.0, 5.0), (5.0,), (5.0, 12.0, 20.0), "5,12", ("a", "b"), 7.0, (True, 12.0),
    (5.0, float("nan")), (5.0, float("inf")),
)  # fmt: skip


def sweep(force_fn, lateral=0.0, lo=-0.01, hi=None, step=0.001, length=L):
    """A TCP moving along the path by `step` per control step from `lo` to `hi`:
    (along, lateral, force) traces with force = force_fn(along)."""
    hi = length + 0.01 if hi is None else hi
    along = np.arange(lo, hi + 1e-12, step) if step > 0 else np.arange(lo, hi - 1e-12, step)
    return along, np.full(len(along), lateral), np.array([force_fn(a) for a in along], dtype=float)


def cells(along, lateral, force_n, band=BAND, length=L, p=P) -> int:
    return int(wipe_lab.coverage(along, lateral, force_n, length, band, p)["covered_cells"][-1])


def start(seed: int = 0) -> wipe_lab.WipeStartState:
    return wipe_lab.realise(wipe_lab.draw_start(seed, P), (0.45, -0.02, 0.24), TCP_DOWN, P)


class SuccessFunction(unittest.TestCase):
    def test_constants_are_the_plan_s(self):
        self.assertEqual(wipe_lab.MIN_PATH_LENGTH, 0.20)  # PLAN.md 9.3: at least 20 cm
        self.assertEqual(wipe_lab.MIN_PATH_FRACTION, 0.80)  # PLAN.md 9.3: at least 80 %
        self.assertEqual((wipe_lab.PATH_CELLS, wipe_lab.REQUIRED_CELLS), (200, 160))
        centres = wipe_lab.cell_centres(L)
        self.assertEqual(len(centres), 200)
        self.assertAlmostEqual(centres[0], 0.0005)
        self.assertAlmostEqual(centres[-1], 0.1995)

    def test_whole_path_in_band(self):
        for band in OTHER_BANDS:
            mid = sum(band) / 2
            c = cells(*sweep(lambda a: mid), band=band)
            self.assertEqual(c, 200)
            self.assertTrue(wipe_lab.wipe_success(c, band))
            self.assertEqual(float(wipe_lab.covered_fraction(c)), 1.0)

    def test_79_percent_fails_and_81_percent_passes(self):
        for frac, n_cells, ok in ((0.79, 158, False), (0.81, 162, True), (0.80, 160, True)):
            c = cells(*sweep(lambda a: 8.0 if a <= frac * L + 1e-9 else 0.0))
            self.assertEqual(c, n_cells, frac)
            self.assertEqual(bool(wipe_lab.wipe_success(c, BAND)), ok, frac)
        self.assertFalse(wipe_lab.wipe_success(159, BAND))
        self.assertTrue(wipe_lab.wipe_success(160, BAND))
        # the same with the gap at the START of the path, and with a longer path
        c = cells(*sweep(lambda a: 8.0 if a >= 0.21 * L - 1e-9 else 0.0))
        self.assertEqual((c, bool(wipe_lab.wipe_success(c, BAND))), (158, False))
        long = 0.24
        c = cells(*sweep(lambda a: 8.0 if a <= 0.79 * long else 0.0, length=long), length=long)
        self.assertFalse(wipe_lab.wipe_success(c, BAND))
        c = cells(*sweep(lambda a: 8.0 if a <= 0.81 * long else 0.0, length=long), length=long)
        self.assertTrue(wipe_lab.wipe_success(c, BAND))

    def test_force_above_and_below_the_band(self):
        for f, n_cells in ((12.5, 0), (40.0, 0), (4.5, 0), (0.0, 0), (5.0, 200), (12.0, 200)):
            c = cells(*sweep(lambda a, f=f: f))
            self.assertEqual(c, n_cells, f)
            self.assertEqual(bool(wipe_lab.wipe_success(c, BAND)), n_cells == 200)
        # in the band for 81 % of the path, then pressing too hard: still a success ...
        c = cells(*sweep(lambda a: 8.0 if a <= 0.81 * L else 30.0))
        self.assertTrue(wipe_lab.wipe_success(c, BAND))
        # ... and too hard on every fourth millimetre: 75 % at best
        c = cells(*sweep(lambda a: 30.0 if int(round(a * 1000)) % 4 == 0 else 8.0))
        self.assertFalse(wipe_lab.wipe_success(c, BAND))
        self.assertEqual(wipe_lab.in_band(np.array([4.99, 5.0, 12.0, 12.01]), BAND).tolist(),
                         [False, True, True, False])  # fmt: skip

    def test_no_configured_band_raises(self):
        along, lateral, f = sweep(lambda a: 8.0)
        for bad in BAD_BANDS:
            with self.assertRaises(wipe_lab.WipeConfigError, msg=repr(bad)):
                wipe_lab.require_force_band(bad)
            with self.assertRaises(wipe_lab.WipeConfigError, msg=repr(bad)):
                wipe_lab.wipe_success(200, bad)
            with self.assertRaises(wipe_lab.WipeConfigError, msg=repr(bad)):
                wipe_lab.in_band(f, bad)
            with self.assertRaises(wipe_lab.WipeConfigError, msg=repr(bad)):
                wipe_lab.coverage(along, lateral, f, L, bad, P)
            with self.assertRaises(wipe_lab.WipeConfigError, msg=repr(bad)):
                wipe_lab.wipe_plan(start(), P, bad)
        with self.assertRaisesRegex(wipe_lab.WipeConfigError, "no default"):
            wipe_lab.require_force_band(None)
        self.assertEqual(wipe_lab.require_force_band([5, 12]), (5.0, 12.0))

    def test_no_default_band_in_the_scene_parameters(self):
        names = [f.name for f in fields(wipe_lab.WipeSceneParams)]
        self.assertFalse([n for n in names if "band" in n or n.startswith(("f_lo", "f_hi"))])
        self.assertFalse([n for n in names if "force" in n and n != "force_reduce"])
        self.assertEqual(P.force_reduce, "last")

    def test_off_the_line_does_not_count(self):
        self.assertEqual(cells(*sweep(lambda a: 8.0, lateral=0.019)), 200)
        self.assertEqual(cells(*sweep(lambda a: 8.0, lateral=0.021)), 0)
        self.assertEqual(P.path_lateral_tol, 0.02)

    def test_a_stretch_crossed_in_the_air_can_be_wiped_later(self):
        gap = lambda a: 0.0 if 0.0505 < a < 0.1495 else 8.0  # noqa: E731
        there = sweep(gap)
        self.assertEqual(cells(*there), 100)
        back = sweep(lambda a: 8.0, lo=L + 0.01, hi=-0.01, step=-0.001)
        both = [np.concatenate([a, b]) for a, b in zip(there, back)]
        self.assertEqual(cells(*both), 200)
        # wiping the same stretch again and again never counts it twice
        again = [np.concatenate([a, b, a]) for a, b in zip(sweep(lambda a: 8.0), back)]
        self.assertEqual(cells(*again), 200)

    def test_the_approach_over_the_path_covers_nothing(self):
        # the TCP flies from the far end to the start in the air, then wipes 81 % in band
        fly = sweep(lambda a: 0.0, lo=L, hi=0.0, step=-0.005)
        wipe = sweep(lambda a: 8.0 if a <= 0.81 * L else 0.0)
        both = [np.concatenate([a, b]) for a, b in zip(fly, wipe)]
        self.assertEqual(cells(*both), 162)

    def test_a_jump_needs_the_force_in_band_at_both_ends(self):
        along = np.array([0.0, 0.10, 0.20])
        zero = np.zeros(3)
        self.assertEqual(cells(along, zero, np.array([8.0, 8.0, 8.0])), 200)
        self.assertEqual(cells(along, zero, np.array([8.0, 0.0, 8.0])), 0)
        self.assertEqual(cells(along, zero, np.array([0.0, 8.0, 8.0])), 100)
        # standing still in band covers nothing: a wipe is a movement along the path
        self.assertEqual(cells(np.full(50, 0.1), np.zeros(50), np.full(50, 8.0)), 0)

    def test_batched_rows(self):
        n = 4
        cover = np.zeros((n, wipe_lab.PATH_CELLS), dtype=bool)
        prev_along, prev_ok = np.zeros(n), np.zeros(n, dtype=bool)
        f = np.array([8.0, 8.0, 30.0, 0.0])
        for t in range(221):
            along = np.full(n, -0.01 + 0.001 * t)
            along[1] = min(along[1], 0.1)  # env 1 stops half way
            cover, prev_ok = wipe_lab.advance(
                cover, prev_along, prev_ok, along, np.zeros(n), f, L, BAND, P
            )
            prev_along = along
        self.assertEqual(cover.sum(-1).tolist(), [200, 100, 0, 0])
        self.assertEqual(wipe_lab.wipe_success(cover.sum(-1), BAND).tolist(), [True, False, False, False])  # fmt: skip

    def test_path_progress(self):
        along, lateral = wipe_lab.path_progress(
            np.array([[0.5, 0.1, 0.3], [0.4, 0.0, 0.0]]), (0.4, 0.0, 0.02), (0.0, 1.0)
        )
        np.testing.assert_allclose(along, [0.1, 0.0], atol=1e-12)
        np.testing.assert_allclose(lateral, [0.1, 0.0], atol=1e-12)

    @unittest.skipUnless(RECORDED.is_file(), "no recorded episodes yet (the GPU check writes them)")
    def test_recorded_episodes(self):
        doc = json.loads(RECORDED.read_text())
        self.assertIn("FIXTURE", doc["note"])
        eps = doc["episodes"]
        self.assertGreaterEqual(len(eps), 2)
        outcomes = set()
        for e in eps:
            band = tuple(e["fixture_force_band"])
            self.assertGreaterEqual(e["path_length"], wipe_lab.MIN_PATH_LENGTH)
            c = cells(e["along"], e["lateral"], e["force"], band=band, length=e["path_length"],
                      p=wipe_lab.variant(e["variant"]))  # fmt: skip
            # traces are rounded to 1e-6 m: a centre within that of a step may flip one cell
            self.assertLessEqual(abs(c - e["covered_cells"]), 2, e["name"])
            self.assertEqual(bool(wipe_lab.wipe_success(c, band)), e["success_at_fixture_band"], e["name"])  # fmt: skip
            outcomes.add(e["success_at_fixture_band"])
            with self.assertRaises(wipe_lab.WipeConfigError):
                wipe_lab.coverage(e["along"], e["lateral"], e["force"], e["path_length"], None, P)
        self.assertEqual(outcomes, {True, False})  # the recording holds a success and a failure


class StartStates(unittest.TestCase):
    def test_the_variant_is_sound_and_inside_the_id_partition(self):
        self.assertEqual(P.problems(), [])
        self.assertEqual(wipe_lab.dr_is_id_only(P), [])
        self.assertGreaterEqual(P.path_length_range[0], 0.20)
        self.assertEqual(P.surface_top, 0.02)  # the plate of the contact-force check
        self.assertLess(P.surface_friction, force.PLATE_FRICTION)  # 1.0 jams the fingertips
        short = replace(P, name="short", path_length_range=(0.19, 0.24))
        self.assertTrue(any("0.2" in m for m in short.problems()))
        self.assertTrue(replace(P, name="wide", path_start_y=(-0.25, 0.25)).problems())
        self.assertTrue(wipe_lab.dr_is_id_only(replace(P, name="heavy", object_mass_range=(0.1, 0.3))))  # fmt: skip
        wipe_lab.VARIANTS["short"] = short
        try:
            with self.assertRaises(wipe_lab.WipeConfigError):
                wipe_lab.variant("short")
        finally:
            del wipe_lab.VARIANTS["short"]
        with self.assertRaises(wipe_lab.WipeConfigError):
            wipe_lab.variant("nope")

    def test_the_draw_is_a_function_of_the_seed(self):
        self.assertEqual(wipe_lab.draw_start(3, P), wipe_lab.draw_start(3, P))
        self.assertEqual(start(3).id, start(3).id)
        ids = {start(s).id for s in range(20)}
        self.assertEqual(len(ids), 20)
        a, b = wipe_lab.draw_start(0, P), wipe_lab.draw_start(1, P)
        for key in ("joint_pos", "path_start", "path_dir", "path_length", "object_pos", "object_quat"):  # fmt: skip
            self.assertNotEqual(getattr(a, key), getattr(b, key), key)
        self.assertNotEqual(a.dr["object_mass"], b.dr["object_mass"])

    def test_every_path_is_long_enough_and_on_the_surface(self):
        half = np.asarray(P.surface_size[:2]) / 2
        centre = np.asarray(P.surface_pos[:2])
        for seed in range(200):
            d = wipe_lab.draw_start(seed, P)
            self.assertGreaterEqual(d.path_length, wipe_lab.MIN_PATH_LENGTH)
            self.assertLessEqual(d.path_length, P.path_length_range[1])
            u = np.asarray(d.path_dir)
            self.assertAlmostEqual(float(np.linalg.norm(u)), 1.0, places=8)
            a = np.asarray(d.path_start[:2])
            for point in (a, a + d.path_length * u, np.asarray(d.object_pos[:2]) + d.path_length * u):  # fmt: skip
                self.assertTrue((np.abs(point - centre) <= half - P.edge_margin + 1e-9).all(), seed)
            self.assertEqual(d.path_start[2], P.surface_top)
            # the object lies on the path ahead of the start, resting on the surface
            ahead, off = wipe_lab.path_progress(np.asarray(d.object_pos), d.path_start, d.path_dir)
            self.assertAlmostEqual(float(ahead), P.object_ahead, places=6)
            self.assertLessEqual(float(off), P.object_lateral_noise + 1e-9)
            self.assertAlmostEqual(d.object_pos[2], P.surface_top + P.object_size[2] / 2 + P.object_clearance)  # fmt: skip
            self.assertEqual(d.joint_pos[7:], (0.0, 0.0))  # fingers closed: the fingertips wipe
            m_lo, m_hi = splits.DR_ID["object_mass"]
            self.assertTrue(m_lo <= d.dr["object_mass"] <= m_hi)

    def test_only_scene_check_seeds_until_the_preregistration(self):
        for split in ("calib", "test_id", "test_shift", "test_compound"):
            with self.assertRaises(splits.SplitLeakError):
                wipe_lab.draw_start(splits.seed_for(split, 0), P)
        wipe_lab.draw_start(splits.seed_for("val", 0), P)  # a val-block seed is a scene check's
        for split in ("train", "val", "calib"):
            with self.assertRaises(splits.SplitLeakError):
                wipe_lab.draw_start(splits.seed_for(split, 0), P, split=split)
        with self.assertRaises(Exception):  # locked: the preregistration is a draft
            wipe_lab.draw_start(splits.seed_for("test_compound", 0), P, split="test_compound")

    def test_store_roundtrip_and_tamper(self):
        s = start(5)
        with tempfile.TemporaryDirectory() as d:
            store = wipe_lab.WipeStartStore(d)
            self.assertEqual(store.save(s), s.id)
            self.assertEqual(store.save(s), s.id)  # saving again is a no-op
            loaded = store.load(s.id)
            self.assertEqual(loaded, s)
            self.assertEqual(loaded.id, s.id)
            path = store.path(s.id)
            doc = json.loads(path.read_text())
            doc["path_length"] = 0.30
            path.write_text(json.dumps(doc, sort_keys=True, separators=(",", ":")))
            with self.assertRaisesRegex(RuntimeError, "edited"):
                store.load(s.id)
        self.assertEqual(wipe_lab.WipeStartState.from_json(s.to_json()), s)
        self.assertRegex(s.id, r"^[0-9a-f]{16}$")
        self.assertEqual((s.embodiment, s.split, s.variant), ("franka", "none", "pilot_b_v0"))

    def test_restore_errors_at_the_tolerance(self):
        s = start(2)
        back = wipe_lab.state_arrays(s)
        self.assertEqual(set(back), set(wipe_lab.READBACK_KEYS))
        self.assertEqual(max(wipe_lab.assert_restored(s, back).values()), 0.0)
        near = {k: v.copy() for k, v in back.items()}
        near["object_pos"][0] += 0.9e-5
        wipe_lab.assert_restored(s, near)
        far = {k: v.copy() for k, v in back.items()}
        far["joint_pos"][3] += 1.1e-5
        with self.assertRaisesRegex(RuntimeError, "joint_pos"):
            wipe_lab.assert_restored(s, far)
        flipped = {k: v.copy() for k, v in back.items()}
        flipped["object_quat"] *= -1  # q and -q are one rotation
        self.assertLess(wipe_lab.restore_errors(s, flipped)["object_quat"], 1e-12)
        self.assertEqual(wipe_lab.RESTORE_TOL, 1e-5)


class PlanAndReference(unittest.TestCase):
    def test_the_plan_is_press_plus_push(self):
        s = start(0)
        plan = wipe_lab.wipe_plan(s, P, BAND)
        self.assertEqual(set(plan), set(wipe_lab.COMPOUND))
        self.assertEqual(wipe_lab.COMPOUND, ("press", "push"))
        self.assertIn(wipe_lab.COMPOUND, splits.load_compound_split()["held_out_pairs"])
        self.assertEqual((plan["press"]["force_min"], plan["press"]["force_max"]), BAND)
        self.assertEqual(
            (plan["press"]["point_x"], plan["press"]["point_y"], plan["press"]["point_z"]),
            s.path_start,
        )
        self.assertEqual((plan["push"]["dir_x"], plan["push"]["dir_y"]), s.path_dir)
        # the fingertips close the gap to the object's rear face first
        gap = P.object_ahead - P.object_size[0] / 2 - wipe_lab.TOOL_FRONT
        self.assertAlmostEqual(plan["push"]["distance"], s.path_length - gap, places=6)
        self.assertGreater(plan["push"]["distance"], 0.15)

    def test_wipe_quat_points_the_tool_down_and_the_hand_along_the_path(self):
        for yaw in (-0.5, 0.0, 0.4):
            u = (math.cos(yaw), math.sin(yaw))
            q = wipe_lab.wipe_quat(u)
            np.testing.assert_allclose(primitives.quat_apply(q, np.array([0, 0, 1.0])), [0, 0, -1], atol=1e-9)  # fmt: skip
            np.testing.assert_allclose(primitives.quat_apply(q, np.array([1.0, 0, 0])), [u[0], u[1], 0], atol=1e-9)  # fmt: skip

    def test_reference_phases(self):
        s, sched = start(1), wipe_lab.WipeSchedule()
        speed = P.slide_speed
        total = sched.total(s.path_length, speed)
        self.assertEqual(sched.slide_steps(0.20, 0.05), 200)
        self.assertLessEqual(total * sched.dt, P.episode_s)  # the episode holds the script
        ref = lambda t, **kw: wipe_lab.reference(s, P, sched, t, **kw)  # noqa: E731
        np.testing.assert_allclose(ref(0)["tcp_pos"], s.tcp_pos)
        self.assertEqual(ref(0)["active"], ())
        contact_z = s.path_start[2] + wipe_lab.TCP_CONTACT_HEIGHT
        pre = ref(sched.press_start)
        np.testing.assert_allclose(pre["tcp_pos"], [s.path_start[0], s.path_start[1], contact_z + P.pre_height], atol=1e-9)  # fmt: skip
        self.assertEqual(pre["active"], ("press",))
        down = ref(sched.slide_start)
        self.assertAlmostEqual(down["tcp_pos"][2], contact_z - P.press_depth)
        self.assertEqual(down["active"], ("press", "push"))  # co-active from here on
        self.assertEqual(down["path_s"], 0.0)
        end = ref(total - 1)
        np.testing.assert_allclose(end["tcp_pos"][:2], np.asarray(s.path_start[:2]) + s.path_length * np.asarray(s.path_dir), atol=1e-9)  # fmt: skip
        self.assertAlmostEqual(end["tcp_pos"][2], contact_z - P.press_depth)
        self.assertAlmostEqual(end["path_s"], s.path_length)
        # constant speed along the path
        a, b = ref(sched.slide_start + 50), ref(sched.slide_start + 51)
        self.assertAlmostEqual(b["path_s"] - a["path_s"], speed * sched.dt)
        self.assertAlmostEqual(ref(sched.slide_start, depth=0.005)["tcp_pos"][2], contact_z - 0.005)
        # lift_off: the same until half way, then 3 cm higher, off the surface
        lifted = ref(total - 1, lift_at=0.5)
        self.assertAlmostEqual(lifted["tcp_pos"][2], contact_z - P.press_depth + 0.03)
        np.testing.assert_allclose(lifted["tcp_pos"][:2], end["tcp_pos"][:2])
        early = sched.slide_start + 20
        np.testing.assert_allclose(ref(early, lift_at=0.5)["tcp_pos"], ref(early)["tcp_pos"])
        # the scripted wipe, replayed with a force in the band while it is down, covers the path
        along, lateral, f = [], [], []
        for t in range(total):
            r = ref(t)
            x, y = wipe_lab.path_progress(r["tcp_pos"], s.path_start, s.path_dir)
            along.append(x), lateral.append(y), f.append(8.0 if t >= sched.slide_start - 5 else 0.0)
        self.assertEqual(cells(along, lateral, f, length=s.path_length), 200)

    def test_franka_contact_height_is_the_measured_one(self):
        self.assertEqual(wipe_lab.TCP_CONTACT_HEIGHT, 0.00894)  # t_4c690eba, 16 envs
        self.assertEqual(wipe_lab.TOOL_DOWN_XYZW, TCP_DOWN)


def unheld_state(n: int = 3, force_n=8.0) -> dict:
    """`n` rows: closed fingers on the surface, the object 3 cm ahead of the TCP."""
    ee = np.tile(np.array([0.5, 0.0, 0.03]), (n, 1))
    return {
        "ee_pos": ee,
        "ee_quat": np.tile(np.array(TCP_DOWN), (n, 1)),
        "gripper_width": np.zeros(n),
        "gripper_closed": np.ones(n, dtype=bool),
        "obj_pos": ee + np.array([0.03, 0.0, 0.005]),
        "obj_quat": np.tile(IDENT, (n, 1)),
        "object_width": np.full(n, P.object_width),
        "normal_force": np.full(n, float(force_n)),
    }


class PostConditions(unittest.TestCase):
    PLAN = {
        "press": {"point_x": 0.4, "point_y": 0.0, "point_z": 0.02, "force_min": 5.0, "force_max": 12.0},
        "push": {"dir_x": 1.0, "dir_y": 0.0, "distance": 0.20},
    }  # fmt: skip

    def test_press_and_push_are_plan_4_3_items_11_and_7(self):
        self.assertEqual(primitives.VOCAB.index("push") + 1, 7)
        self.assertEqual(primitives.VOCAB.index("press") + 1, 11)
        self.assertIn("press", postcond.CHECKS)
        self.assertIn("push", postcond.CHECKS)
        self.assertEqual(postcond.COLUMNS, schema.EXTRA_COLUMNS)
        self.assertEqual(
            postcond.COLUMNS,
            ("active_primitives", "weights", "params", "postcond", "task_done",
             "failure_injected", "failure_type", "conformal_set", "surprise"),
        )  # fmt: skip

    def test_press_agrees_with_synergy_primitives_on_a_force_trace(self):
        rng = np.random.default_rng(0)
        dt = 0.02
        # in and out of the band in runs of random length, some longer than 0.5 s
        f = np.concatenate([np.full(int(k), v) for k, v in zip(rng.integers(3, 60, 40), rng.choice([2.0, 8.0, 5.0, 12.0, 20.0], 40))])  # fmt: skip
        ref = primitives.Press(self.PLAN["press"])
        clock = postcond.PressClock(dt)
        s0 = primitives.SimState(0.0, np.zeros(3), IDENT, 0.0, True, np.zeros(3), IDENT, np.zeros(3), np.zeros(3))  # fmt: skip
        ref.start(s0)
        got, want, seen = [], [], set()
        for i, v in enumerate(f):
            state = unheld_state(1, v)
            refs = {"press": clock.update(state["normal_force"], 5.0, 12.0)}
            got.append(bool(postcond.evaluate(state, {"press": self.PLAN["press"]}, refs)["press"][0]))  # fmt: skip
            want.append(ref.update(replace(s0, t=i * dt, contact_force=np.array([0.0, 0.0, v]))))
            seen.add(got[-1])
        self.assertEqual(got, want)
        self.assertEqual(seen, {True, False})

    def test_press_needs_half_a_second_without_a_break(self):
        clock = postcond.PressClock(0.02)
        held = [float(clock.update(np.array([8.0]), 5.0, 12.0)["in_band_s"][0]) for _ in range(26)]
        self.assertAlmostEqual(held[0], 0.0)
        self.assertAlmostEqual(held[25], 0.5)
        plan = {"press": self.PLAN["press"]}
        ok = lambda s, f=8.0: bool(
            postcond.evaluate(unheld_state(1, f), plan, {"press": {"in_band_s": np.array([s])}})[
                "press"
            ][0]
        )  # noqa: E731, fmt: skip
        self.assertEqual((ok(0.48), ok(0.5), ok(2.0)), (False, True, True))
        self.assertFalse(ok(2.0, f=12.5))  # out of the band now: the clock alone is not enough
        self.assertLess(float(clock.update(np.array([20.0]), 5.0, 12.0)["in_band_s"][0]), 0.0)
        self.assertAlmostEqual(float(clock.update(np.array([8.0]), 5.0, 12.0)["in_band_s"][0]), 0.0)
        clock.reset()
        self.assertIsNone(clock.count)
        self.assertEqual(primitives.TOL["press_hold_s"], 0.5)
        with self.assertRaises(KeyError):
            postcond.evaluate(unheld_state(), plan, {})

    def test_push_follows_the_tolerances(self):
        plan = {"push": self.PLAN["push"]}
        s = unheld_state(6)
        ref = s["obj_pos"].copy()
        s["obj_pos"] = ref + np.array(
            [[0.20, 0, 0], [0.161, 0, 0], [0.159, 0, 0], [0.241, 0, 0], [0.20, 0.019, 0], [0.20, 0.021, 0]]
        )  # fmt: skip
        s["ee_pos"] = s["obj_pos"] - np.array([0.03, 0.0, 0.005])
        got = postcond.evaluate(s, plan, {"push": {"ref_pos": ref}})["push"]
        self.assertEqual(got.tolist(), [True, True, False, False, True, False])
        err = postcond.errors(s, plan, {"push": {"ref_pos": ref}})["push"]
        np.testing.assert_allclose(err, [0, 0.039, 0.041, 0.041, 0, 0], atol=1e-9)
        self.assertEqual((primitives.TOL["push_rel"], primitives.TOL["push_lateral"]), (0.20, 0.02))
        with self.assertRaises(KeyError):
            postcond.evaluate(s, plan, {})

    def test_push_agrees_with_synergy_primitives(self):
        rng = np.random.default_rng(1)
        n = 400
        yaw = rng.uniform(-math.pi, math.pi)
        params = {"dir_x": math.cos(yaw), "dir_y": math.sin(yaw), "distance": 0.2}
        s = unheld_state(n)
        ref = s["obj_pos"].copy()
        u = np.array([params["dir_x"], params["dir_y"], 0.0])
        side = np.array([-u[1], u[0], 0.0])
        s["obj_pos"] = ref + rng.uniform(0.12, 0.28, (n, 1)) * u + rng.uniform(-0.03, 0.03, (n, 1)) * side  # fmt: skip
        s["ee_pos"] = s["obj_pos"] - 0.03 * u
        # a third of the rows hold the object: push is for an UNHELD object
        s["gripper_width"] = np.where(np.arange(n) % 3 == 0, P.object_width, 0.0)
        held = postcond.primitive_eval.held(s)
        self.assertTrue(0 < held.sum() < n)
        got = postcond.evaluate(s, {"push": params}, {"push": {"ref_pos": ref}})["push"]
        want = []
        for i in range(n):
            chk = primitives.Push(params)
            mk = lambda pos, i=i: primitives.SimState(
                0.0,
                s["ee_pos"][i],
                IDENT,
                float(s["gripper_width"][i]),
                True,
                pos,
                IDENT,
                np.zeros(3),
                np.zeros(3),
                object_width=P.object_width,
            )  # noqa: E731, fmt: skip
            chk.start(mk(ref[i]))
            want.append(chk.update(mk(s["obj_pos"][i])))
        self.assertEqual(got.tolist(), want)
        self.assertTrue(0 < sum(want) < n)
        self.assertFalse(got[held].any())  # a held object is never pushed

    def test_errors_of_press_are_newtons_outside_the_band(self):
        s = unheld_state(4)
        s["normal_force"] = np.array([3.0, 5.0, 12.0, 15.5])
        err = postcond.errors(s, {"press": self.PLAN["press"]}, {})["press"]
        np.testing.assert_allclose(err, [2.0, 0.0, 0.0, 3.5])

    def test_a_press_plus_push_episode_matches_the_schema(self):
        log = postcond.EpisodeLog()
        row = postcond.state_row(np.zeros(9), np.zeros(9), [0.5, 0, 0.03], TCP_DOWN, 0.0, [0.53, 0, 0.035], IDENT, np.zeros(3), contact_force=(-5.0, 0.1, 8.0))  # fmt: skip
        steps = [
            ((), {"press": False, "push": False}, False),
            (("press",), {"press": True, "push": True}, False),
            (("press", "push"), {"press": True, "push": False}, False),
            (("press", "push"), {"press": True, "push": True}, True),
        ]
        for active, pc, done in steps:
            log.append(state=row, action=np.zeros(7), active=active, plan=self.PLAN, postcond=pc, task_done=done)  # fmt: skip
        log.validate()
        cols = log.arrays()
        pr, pu = primitives.VOCAB.index("press"), primitives.VOCAB.index("push")
        self.assertEqual(cols["postcond"][:, pr].tolist(), [0, 1, 1, 1])
        self.assertEqual(cols["postcond"][:, pu].tolist(), [0, 0, 0, 1])  # masked while inactive
        self.assertEqual(log.raw_postcond()[:, pu].tolist(), [0, 1, 0, 1])
        self.assertEqual(cols["active_primitives"][3, [pr, pu]].tolist(), [1.0, 1.0])
        got = primitives.unpack_params(cols["params"][3], "press")
        self.assertEqual((got["force_min"], got["force_max"]), (5.0, 12.0))
        self.assertEqual(primitives.unpack_params(cols["params"][1], "push")["distance"], 0.0)
        names = schema.STATE_NAMES
        self.assertEqual(cols["observation.state"][0, names.index("contact_force.z")], 8.0)
        self.assertEqual(cols["observation.state"][0, names.index("contact_force.x")], -5.0)
        self.assertEqual(cols["task_done"].tolist(), [False, False, False, True])
        self.assertEqual(
            splits.coactive_pairs(schema.active_sets_of(cols["active_primitives"])),
            {("press", "push")},
        )


class FakeWipeEnv:
    """The measured defect, nothing else: the first step after a start state was put in moves
    the box 0.55 mm, and so does the first step after a reset that ends an episode in which the
    arm pushed the box (`t_53777b87`, seed 7); a reset puts the box back; a moving arm (non-zero
    action) pushes it."""

    def __init__(self):
        self.calls, self.state, self.fresh, self.pushed = [], start(0), True, False
        self.box = None

    def install(self, state):
        self.calls.append("install")
        self.state, self.fresh = state, True

    def reset(self):
        self.calls.append("reset")
        self.fresh, self.pushed = self.fresh or self.pushed, False
        self.box = np.array(self.state.object_pos)
        return {"policy": len(self.calls)}, {}

    def step(self, action):
        self.calls.append("step")
        self.box = self.box + np.array([5.5e-4 if self.fresh else 4e-7, 0.0, 0.0])
        push = float(np.abs(np.asarray(action)[:6]).sum())
        self.box[1] += push
        self.pushed = self.pushed or push > 0
        self.fresh = False

    def read_back(self):
        return dict(wipe_lab.state_arrays(self.state), object_pos=self.box.copy())


HOLD = np.array([0.0] * 6 + [1.0])
PUSH = np.array([0.02] + [0.0] * 5 + [1.0])


class SettleBeforeEveryEpisode(unittest.TestCase):
    def moved_by_next_step(self, env) -> float:
        before = env.box.copy()
        env.step(HOLD)
        return float(np.abs(env.box - before).max())

    def test_without_it_the_scored_episode_starts_with_the_jump(self):
        env = FakeWipeEnv()
        env.install(start(1))
        env.reset()
        self.assertGreater(self.moved_by_next_step(env), wipe_lab.SETTLE_TOL_POS)

    def test_every_switch_is_settled(self):
        env = FakeWipeEnv()
        for seed in (1, 2, 3, 0):
            env.calls.clear()
            target = start(seed)
            obs, info, moved = wipe_lab.settle_start_state(
                env, HOLD, install=lambda s=target: env.install(s), watch=env.read_back
            )
            self.assertEqual(env.calls, ["install", "reset", "step", "reset"])
            self.assertEqual((obs, info), ({"policy": 4}, {}))  # the LAST reset's observation
            self.assertIs(env.state, target)
            self.assertAlmostEqual(moved["object_pos"], 5.5e-4)  # the jump, taken off the record
            np.testing.assert_array_equal(env.box, target.object_pos)  # back at the saved state
            self.assertLess(self.moved_by_next_step(env), wipe_lab.SETTLE_TOL_POS)

    def test_an_episode_that_pushed_the_box_brings_the_jump_back(self):
        env = FakeWipeEnv()
        wipe_lab.settle_start_state(env, HOLD)
        self.assertLess(self.moved_by_next_step(env), wipe_lab.SETTLE_TOL_POS)
        env.reset()  # the box was left alone: a plain reset is fine (96 of 96 on the GPU)
        self.assertLess(self.moved_by_next_step(env), wipe_lab.SETTLE_TOL_POS)
        env.step(PUSH)
        env.reset()  # same state, settled before: NOT enough after a push
        self.assertGreater(self.moved_by_next_step(env), wipe_lab.SETTLE_TOL_POS)

    def test_settling_before_every_episode_keeps_it_away(self):
        env = FakeWipeEnv()
        for _ in range(4):
            wipe_lab.settle_start_state(env, HOLD)
            self.assertLess(self.moved_by_next_step(env), wipe_lab.SETTLE_TOL_POS)
            env.step(PUSH)

    def test_the_checks_episodes_start_with_it(self):
        tree = ast.parse(Path(wipe_check.__file__).read_text())
        (episode,) = (
            f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name == "episode"
        )
        calls = [ast.unparse(c.func) for c in ast.walk(episode) if isinstance(c, ast.Call)]
        self.assertEqual(calls.count("wipe_mdp.settle_start_state"), 1)
        self.assertNotIn("env.reset", calls)

    def test_first_step_verdict(self):
        ok = {"object_pos": 5.1e-7, "object_quat": 9.2e-6, "joint_pos": 0.1}  # the arm may move
        self.assertEqual(wipe_lab.first_step_problems("x", ok), [])
        for key, value in (
            ("object_pos", 6.17e-4), ("object_pos", 1.1e-5), ("object_pos", float("nan")),
            ("object_pos", None), ("object_quat", 1.1e-4), ("object_quat", float("nan")),
        ):  # fmt: skip
            (problem,) = wipe_lab.first_step_problems("x", dict(ok, **{key: value}))
            self.assertIn(f"x: the first step moved {key}", problem)
        self.assertEqual(len(wipe_lab.first_step_problems("x", None)), 2)

    def test_the_first_reset_of_a_process(self):
        env = FakeWipeEnv()
        _, _, moved = wipe_lab.settle_start_state(env, HOLD)
        self.assertEqual(env.calls, ["reset", "step", "reset"])
        self.assertIsNone(moved)
        self.assertLess(self.moved_by_next_step(env), wipe_lab.SETTLE_TOL_POS)

    def test_switch_seeds_stay_in_the_scene_check_blocks(self):
        for seed in (0, 5, 999_999, 1_999_999):
            seeds = wipe_lab.switch_seeds(seed)
            self.assertEqual(len(set(seeds) - {seed}), 3)
            for s in seeds:
                wipe_lab.check_split("none", s)  # raises for a calib or test seed

    def test_verdict(self):
        good = good_stats()["settle"]
        self.assertEqual(wipe_lab.evaluate_settle(good), [])
        # the recorded jumps (4.4e-4 to 7.9e-4 m) are far above the tolerance, the recorded
        # later steps (up to 5.1e-7 m, 9.2e-6) below it
        self.assertEqual((wipe_lab.SETTLE_TOL_POS, wipe_lab.SETTLE_TOL_QUAT), (1e-5, 1e-4))
        for value in (4.4e-4, 1.1e-5, float("nan"), None):
            bad = good_stats()["settle"]
            bad[2]["moved_after_settle"]["object_pos"] = value
            self.assertIn("moved object_pos", "; ".join(wipe_lab.evaluate_settle(bad)))
        bad = good_stats()["settle"]
        bad[0]["moved_after_settle"]["object_quat"] = 1.1e-4
        self.assertIn("moved object_quat", "; ".join(wipe_lab.evaluate_settle(bad)))
        bad = good_stats()["settle"]
        bad[1]["restored"]["object_pos"] = 5.5e-4
        self.assertIn("not at the saved state", "; ".join(wipe_lab.evaluate_settle(bad)))
        self.assertIn("3 start-state switches", "; ".join(wipe_lab.evaluate_settle(good[:3])))
        self.assertIn("0 start-state switches", "; ".join(wipe_lab.evaluate_settle(None)))
        # what the settling step itself moved is information
        bad = good_stats()["settle"]
        bad[1]["settle_step_moved"]["object_pos"] = 7.9e-4
        self.assertEqual(wipe_lab.evaluate_settle(bad), [])


def good_stats() -> dict:
    zero = dict.fromkeys(wipe_lab.READBACK_KEYS, 0.0)
    demo = {"columns_ok": True, "tracker_matches_trace": True, "covered_fraction": 1.0,
            "first_step_moved": dict(zero, object_pos=5e-7, joint_pos=1e-3)}  # fmt: skip
    reset = {
        "force_before_n": 7.4,
        "helper_n": 0.0,
        "history_abs_max_n": 0.0,
        "obs_n": 0.0,
        "raw_history_n": 7.4,
    }
    return {
        "device": "cuda:0", "num_envs": 1, "action_dim": 7, "arm_action": "TcpDeltaPoseAction", "ik_relative": True,
        "finite": True, "band_required": True, "fixture": True, "fixture_force_band": [5.0, 12.0],
        "force_source": "force.normal_force", "force_filtered": True,
        "start_state": {"path_length": 0.21},
        "restore": {"saved_vs_readback": dict(zero, object_pos=2e-8), "between_restores": zero, "after_episode": zero, "id_roundtrip": True},
        "reset": {"explicit": dict(reset), "auto": dict(reset)},
        "settle": [
            {"seed": s, "restored": dict(zero), "settle_step_moved": dict(zero), "moved_after_settle": dict(zero, object_pos=5e-7)}
            for s in (1, 2, 3, 0)
        ],
        "sliding": [{"depth_m": 0.002, "force_mean_n": 7.0}],
        "demos": {
            "wipe": dict(demo, success=True, expected_success=True),
            "lift_off": dict(demo, success=False, expected_success=False, covered_fraction=0.5),
            "too_hard": dict(demo, success=False, expected_success=False, covered_fraction=0.0),
        },
    }  # fmt: skip


class CheckVerdict(unittest.TestCase):
    def broken(self, **changes) -> str:
        stats = good_stats()
        for path, value in changes.items():
            node = stats
            keys = path.split("__")
            for k in keys[:-1]:
                node = node[k]
            node[keys[-1]] = value
        return "; ".join(wipe_lab.evaluate_check(stats))

    def test_good_run_passes(self):
        self.assertEqual(wipe_lab.evaluate_check(good_stats()), [])

    def test_each_failure_is_named(self):
        self.assertIn("not a GPU", self.broken(device="cpu"))
        self.assertIn("batch 1", self.broken(num_envs=16))
        self.assertIn("action dim", self.broken(action_dim=8))
        self.assertIn("task-space", self.broken(arm_action="JointPositionAction"))
        self.assertIn("without a force band", self.broken(band_required=False))
        self.assertIn("fixture", self.broken(fixture=False))
        self.assertIn("fixture", self.broken(fixture_force_band=None))
        self.assertIn("force.normal_force", self.broken(force_source="net_forces_w"))
        self.assertIn("force.normal_force", self.broken(force_filtered=False))
        self.assertIn("below 0.2", self.broken(start_state__path_length=0.19))
        self.assertIn("between_restores", self.broken(restore__between_restores__object_pos=2e-5))
        self.assertIn("after_episode", self.broken(restore__after_episode__joint_pos=float("nan")))
        self.assertIn("not the one saved", self.broken(restore__id_roundtrip=False))
        # the defect this check guards: the last episode's force read right after a reset
        self.assertIn("reset (explicit): helper_n = 10.7", self.broken(reset__explicit__helper_n=10.7))  # fmt: skip
        self.assertIn("reset (auto): obs_n", self.broken(reset__auto__obs_n=10.7))
        self.assertIn("history_abs_max_n", self.broken(reset__auto__history_abs_max_n=0.3))
        self.assertIn("were not pressing", self.broken(reset__auto__force_before_n=0.0))
        self.assertIn("reset (auto)", self.broken(reset__auto={}))
        self.assertIn("no sliding-force", self.broken(sliding=[]))
        self.assertIn("0 start-state switches", self.broken(settle=[]))
        self.assertIn("no scripted demo succeeded", self.broken(demos__wipe__success=False))
        self.assertIn(
            "no scripted demo failed",
            self.broken(demos__lift_off__success=True, demos__too_hard__success=True),
        )
        # `t_53777b87`: seed 7's lift_off began with a 0.617 mm jump and the check said OK
        for moved in ({"object_pos": 6.17e-4, "object_quat": 0.0}, {"object_quat": 0.0}, None):
            self.assertIn(
                "demo lift_off: the first step moved object_pos",
                self.broken(demos__lift_off__first_step_moved=moved),
            )
        self.assertIn("columns", self.broken(demos__lift_off__columns_ok=False))
        self.assertIn("coverage differs", self.broken(demos__wipe__tracker_matches_trace=False))
        self.assertIn("expected False", self.broken(demos__too_hard__success=True))
        self.assertEqual(wipe_lab.evaluate_check({}) != [], True)

    def test_the_check_fixture_is_labelled(self):
        self.assertEqual(wipe_lab.require_force_band(wipe_check.CHECK_FIXTURE_FORCE_BAND),
                         wipe_check.CHECK_FIXTURE_FORCE_BAND)  # fmt: skip
        self.assertIn("FIXTURE", wipe_check.__doc__)
        self.assertIn("not a proposal", wipe_check.__doc__)
        names = [d[0] for d in wipe_check.DEMOS]
        self.assertEqual(names[:2], ["wipe", "lift_off"])
        expected = [d[1]["expected_success"] for d in wipe_check.DEMOS]
        self.assertIn(True, expected)
        self.assertIn(False, expected)
        self.assertGreaterEqual(len({d for d, _, _ in wipe_check.SWEEP}), 3)  # depths measured
        depths = {d[0]: d[1]["depth"] for d in wipe_check.DEMOS}
        self.assertGreater(depths["too_hard"], P.press_depth)
        self.assertLess(depths["too_light"], P.press_depth)

    def test_slide_stats(self):
        sched = wipe_lab.WipeSchedule()
        total, decim = sched.total(0.20, 0.05), 2
        rng = np.random.default_rng(0)
        fn = np.zeros(total)
        fn[sched.slide_start - 60 : sched.slide_start] = 7.0
        fn[sched.slide_start :] = 8.0 + 0.1 * rng.standard_normal(total - sched.slide_start)
        tr = {
            "fn": fn, "fn_mean": fn, "fn_phys": np.repeat(fn, decim), "f_along": -0.5 * fn,
            "f_side": np.zeros(total), "ref_along": np.zeros(total), "tcp_along": np.zeros(total),
            "tcp_lateral": np.zeros(total), "tcp_z": np.full(total, 0.027),
        }  # fmt: skip
        s = wipe_check.slide_stats(tr, sched, 0.20, 0.05, decim)
        self.assertEqual(s["steps"], 175)  # 200 slide steps minus the first 0.5 s
        self.assertAlmostEqual(s["force_static_before_n"], 7.0)
        self.assertAlmostEqual(s["force_mean_n"], 8.0, delta=0.05)
        self.assertAlmostEqual(s["force_std_env_rate_n"], 0.1, delta=0.03)
        self.assertAlmostEqual(s["friction_over_normal"], 0.5, places=3)
        self.assertEqual(s["physics_steps_without_contact"], 0)
        self.assertEqual(s["share_within_10pct_of_mean"], 1.0)
        self.assertAlmostEqual(s["force_noise_about_trend_n"], 0.1, delta=0.03)
        # a force that falls along the path: the spread is large, the noise about the trend not
        tr["fn"] = tr["fn"].copy()
        tr["fn"][sched.slide_start :] = np.linspace(9.0, 3.0, total - sched.slide_start)
        s = wipe_check.slide_stats(tr, sched, 0.20, 0.05, decim)
        self.assertGreater(s["force_std_env_rate_n"], 1.0)
        self.assertLess(s["force_noise_about_trend_n"], 1e-6)
        self.assertGreater(s["force_path_start_n"], s["force_path_end_n"] + 3.0)


@unittest.skipUnless(HAVE_SCRIPTS, "scripts/ not mounted")
class Wrapper(unittest.TestCase):
    def run_wrapper(self, *args):
        return subprocess.run(
            ["bash", str(WRAPPER), *args], capture_output=True, text=True, cwd=REPO
        )

    def test_dry_run_argv(self):
        r = self.run_wrapper("--dry-run", "--seed", "3", "--label", "x")
        self.assertEqual(r.returncode, 0, r.stderr)
        line = [ln for ln in r.stdout.splitlines() if ln.startswith("dry run: docker")][0]
        for token in (
            "--gpus all", "/opt/brainstack-tree/isaaclab/wipe_check.py", "--headless", "--seed 3",
            "--store /checkpoints/isaaclab/wipe/start_states", "--out /checkpoints/isaaclab/wipe/x_seed3.json",
            "--variant pilot_b_v0", "/isaaclab:/opt/brainstack-tree/isaaclab:ro", "/synergy:/opt/brainstack-tree/synergy:ro",
        ):  # fmt: skip
            self.assertIn(token, line)
        self.assertNotIn("--fixture-force-band", line)  # the check's own labelled default
        self.assertNotIn("--num_envs", line)  # batch 1 is not an option
        self.assertIn("FIXTURE", r.stdout)
        r = self.run_wrapper(
            "--dry-run", "--fixture-force-band", "4,9.5", "--start-state-id", "0123456789abcdef"
        )
        self.assertIn("--fixture-force-band 4\\,9.5", r.stdout.replace("4,9.5", "4\\,9.5"))
        self.assertIn("--start-state-id 0123456789abcdef", r.stdout)

    def test_guards(self):
        for args in (
            ("--seed", "2000000"),  # calib
            ("--seed", "5000000"),  # test_compound
            ("--seed", "-1"),
            ("--fixture-force-band", "12,5"),
            ("--fixture-force-band", "0,5"),
            ("--fixture-force-band", "5"),
            ("--fixture-force-band", "a,b"),
            ("--start-state-id", "xyz"),
            ("--label", "a b"),
            ("--num-envs", "16"),
            ("--timeout", "0"),
        ):
            r = self.run_wrapper("--dry-run", *args)
            self.assertEqual(r.returncode, 2, args)
        self.assertIn(
            "test splits are never used", self.run_wrapper("--dry-run", "--seed", "5000000").stderr
        )
        self.assertEqual(
            self.run_wrapper("--dry-run", "--seed", "1000000").returncode, 0
        )  # val block

    def test_makefile_switch(self):
        wipe = subprocess.run(
            ["make", "-n", "isaaclab.check", "TASK=wipe", "ARGS=--seed 3"],
            capture_output=True,
            text=True,
            cwd=REPO,
        )
        self.assertIn("scripts/wipe_check.sh --seed 3", wipe.stdout)
        self.assertNotIn("isaaclab.sh", wipe.stdout)
        self.assertNotIn("pour_check", wipe.stdout)
        for task, script in (("pour", "pour_check.sh"), (None, "isaaclab.sh check")):
            cmd = ["make", "-n", "isaaclab.check"] + ([f"TASK={task}"] if task else [])
            out = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO).stdout
            self.assertIn(f"scripts/{script}", out)
            self.assertNotIn("wipe_check", out)

    def test_track_argv(self):
        sys.path.insert(0, str(REPO / "scripts"))
        import wipe_track

        tracking = {
            "status": "passed",
            "params": {
                "seed": 0,
                "start_state_id": "0123456789abcdef",
                "fixture_force_band_lo_n": 5.0,
                "fixture_force_band_hi_n": 12.0,
                "path_length_m": 0.21,
            },
            "metrics": {"fixture_wipe_success": 1, "reset_auto_helper_n": 0.0},
        }
        text = "\n".join(
            [
                "noise",
                "WIPE_CHECK_TRACKING: " + json.dumps(tracking),
                "WIPE_CHECK_OK: ...",
                "WIPE_CHECK_WALL_S: 90",
                "WIPE_CHECK_RUN: label=check seed=0 commit=abc123 out=/checkpoints/isaaclab/wipe/check_seed0.json",
            ]
        )
        run = wipe_track.read_log(text)
        argv = wipe_track.track_argv(run, "t_x")
        joined = " ".join(argv)
        self.assertIn("--experiment synergy/w1/wipe-scene-check", joined)
        for tag in (
            "git_commit=abc123", "seed=0", "split=none", "prereg=none", "result=no", "threshold=fixture",
            "held_out_pair=press+push", "policy=scripted", "start_state_id=0123456789abcdef", "task_id=t_x",
        ):  # fmt: skip
            self.assertIn(f"--tag {tag}", joined)
        self.assertIn("--param fixture_force_band_lo_n=5.0", joined)
        self.assertIn("--metric fixture_wipe_success=1", joined)
        self.assertIn("--metric gpu_hours=0.025", joined)
        self.assertIn("--artifact /checkpoints/isaaclab/wipe/check_seed0_traces.npz", joined)
        self.assertIn(
            "--artifact /checkpoints/isaaclab/wipe/start_states/0123456789abcdef.json", joined
        )
        self.assertEqual(argv[argv.index("--status") + 1], "passed")
        with self.assertRaises(wipe_track.LogError):
            wipe_track.read_log("WIPE_CHECK_FAIL: x")
        with self.assertRaises(wipe_track.LogError):
            wipe_track.read_log("WIPE_CHECK_TRACKING: {}")  # not a wrapper log
        del tracking["params"]["fixture_force_band_hi_n"]
        with self.assertRaises(wipe_track.LogError):
            wipe_track.track_argv(dict(run, tracking=tracking))
        with self.assertRaises(wipe_track.LogError):
            wipe_track.track_argv(dict(run, seed=1))


@unittest.skipUnless(HAVE_TORCH, "torch not installed (runs in the image)")
class TorchParity(unittest.TestCase):
    def test_success_function(self):
        n = 3
        cover = torch.zeros(n, wipe_lab.PATH_CELLS, dtype=torch.bool)
        prev_along, prev_ok = torch.zeros(n), torch.zeros(n, dtype=torch.bool)
        for t in range(221):
            a = -0.01 + 0.001 * t
            along = torch.full((n,), a)
            f = torch.tensor([8.0, 8.0 if a <= 0.79 * L + 1e-6 else 0.0, 30.0])
            cover, prev_ok = wipe_lab.advance(
                cover, prev_along, prev_ok, along, torch.zeros(n), f, L, BAND, P
            )
            prev_along = along
        count = cover.sum(-1)
        self.assertEqual(count.tolist(), [200, 158, 0])
        self.assertEqual(wipe_lab.wipe_success(count, BAND).tolist(), [True, False, False])
        self.assertEqual(wipe_lab.covered_fraction(count).tolist()[0], 1.0)
        with self.assertRaises(wipe_lab.WipeConfigError):
            wipe_lab.wipe_success(count, None)
        along, lateral = wipe_lab.path_progress(torch.tensor([[0.5, 0.1, 0.3]]), (0.4, 0.0), (0.0, 1.0))  # fmt: skip
        self.assertAlmostEqual(float(along[0]), 0.1, places=6)
        self.assertAlmostEqual(float(lateral[0]), 0.1, places=6)

    def test_post_conditions(self):
        s = {k: torch.as_tensor(v) for k, v in unheld_state(4).items()}
        s["normal_force"] = torch.tensor([8.0, 8.0, 13.0, 8.0])
        ref = s["obj_pos"].clone()
        s["obj_pos"] = ref + torch.tensor([[0.2, 0, 0], [0.2, 0, 0], [0.2, 0, 0], [0.1, 0, 0]])
        s["ee_pos"] = s["obj_pos"] - torch.tensor([0.03, 0.0, 0.005])
        clock = postcond.PressClock(0.02)
        for _ in range(26):
            press_ref = clock.update(s["normal_force"], 5.0, 12.0)
        press_ref["in_band_s"][1] = 0.2
        got = postcond.evaluate(s, PostConditions.PLAN, {"press": press_ref, "push": {"ref_pos": ref}})  # fmt: skip
        self.assertEqual(got["press"].tolist(), [True, False, False, True])
        self.assertEqual(got["push"].tolist(), [True, True, True, False])
        err = postcond.errors(s, PostConditions.PLAN, {"push": {"ref_pos": ref}})
        self.assertAlmostEqual(float(err["press"][2]), 1.0, places=5)
        self.assertAlmostEqual(float(err["push"][3]), 0.1, places=5)


@unittest.skipUnless(HAVE_ISAACLAB and HAVE_TORCH, "Isaac Lab not importable (runs in the image)")
class EnvConfig(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import wipe_env

        cls.we = wipe_env

    def test_no_force_band_no_env(self):
        with self.assertRaisesRegex(Exception, "success_force_band"):
            self.we.WipeEnvCfg().validate()
        for bad in BAD_BANDS:
            with self.assertRaises(wipe_lab.WipeConfigError, msg=repr(bad)):
                self.we.make_env_cfg(success_force_band=bad, seed=0)
        with self.assertRaises(TypeError):
            self.we.make_env_cfg(seed=0)  # no default
        with self.assertRaises(TypeError):
            self.we.make_env_cfg(success_force_band=BAND)  # the seed is explicit too
        with self.assertRaises(splits.SplitLeakError):
            self.we.make_env_cfg(success_force_band=BAND, seed=splits.seed_for("test_compound", 0))

    def test_scene_of_the_variant(self):
        cfg = self.we.make_env_cfg(
            success_force_band=BAND, seed=7, start_state_id="0123456789abcdef", start_state_dir="/x"
        )
        cfg.validate()
        self.assertEqual(tuple(cfg.success_force_band), BAND)
        self.assertEqual(
            (cfg.seed, cfg.start_state_id, cfg.start_state_dir, cfg.start_split),
            (7, "0123456789abcdef", "/x", "none"),
        )
        self.assertEqual(cfg.scene.num_envs, 1)  # evaluation runs at batch 1
        surface, obj = cfg.scene.surface.spawn, cfg.scene.object.spawn
        self.assertEqual(tuple(surface.size), P.surface_size)
        self.assertTrue(surface.rigid_props.kinematic_enabled)  # a rigid body: a filter target
        self.assertTrue(surface.activate_contact_sensors)
        self.assertEqual(surface.physics_material.static_friction, P.surface_friction)
        self.assertEqual(tuple(obj.size), P.object_size)
        self.assertFalse(bool(obj.rigid_props.kinematic_enabled))  # unheld and free: push's object
        self.assertEqual(cfg.episode_length_s, P.episode_s)
        self.assertEqual((cfg.sim.dt, cfg.decimation), (0.01, 2))
        self.assertEqual(str(cfg.events.restore_start.func), "wipe_mdp:reset_to_start_state")
        self.assertEqual(str(cfg.terminations.wipe_progress.func), "wipe_mdp:track_progress")
        self.assertFalse(cfg.terminations.wipe_progress.time_out)
        self.assertEqual([k for k in vars(cfg.rewards) if not k.startswith("_")], [])  # no training

    def test_force_comes_from_the_validated_sensors(self):
        cfg = self.we.make_env_cfg(success_force_band=BAND, seed=0)
        self.assertEqual(force.PRESS_SENSORS, ("contact_left", "contact_right"))
        for name, finger in zip(force.PRESS_SENSORS, (force.LEFT_FINGER, force.RIGHT_FINGER)):
            sensor = getattr(cfg.scene, name)
            self.assertEqual(sensor.prim_path, "{ENV_REGEX_NS}/Robot/" + finger)
            self.assertEqual(sensor.filter_prim_paths_expr, ["{ENV_REGEX_NS}/Surface"])
            self.assertEqual(sensor.history_length, cfg.decimation)
            self.assertEqual(sensor.update_period, 0.0)
        self.assertFalse(cfg.scene.lazy_sensor_update)
        self.assertTrue(cfg.scene.robot.spawn.activate_contact_sensors)
        self.assertEqual(cfg.scene.robot.init_state.joint_pos["panda_finger_joint.*"], 0.0)
        self.assertEqual(
            str(cfg.observations.policy.normal_force.func), "wipe_mdp:normal_force_obs"
        )
        self.assertEqual(tuple(P.surface_normal), force.SURFACE_NORMAL)

    def test_action_is_the_task_space_action_of_the_primitive_envs(self):
        cfg = self.we.make_env_cfg(success_force_band=BAND, seed=0)
        arm = cfg.actions.arm_action
        self.assertEqual(str(arm.class_type), "primitive_mdp:TcpDeltaPoseAction")
        self.assertTrue(arm.controller.use_relative_mode)
        self.assertEqual(tuple(arm.scale), lab.ARM_ACTION_SCALE)
        self.assertEqual(tuple(arm.body_offset.pos), lab.TCP_OFFSET)
        self.assertEqual(
            str(cfg.actions.gripper_action.class_type), "primitive_mdp:GripperCommandAction"
        )

    def test_variant_rebuilds_the_scene(self):
        other = replace(P, name="test_other", object_size=(0.04, 0.04, 0.02), surface_friction=0.6)
        wipe_lab.VARIANTS["test_other"] = other
        try:
            cfg = self.we.make_env_cfg(success_force_band=BAND, seed=0, variant="test_other")
            self.assertEqual(cfg.variant, "test_other")
            self.assertEqual(tuple(cfg.scene.object.spawn.size), (0.04, 0.04, 0.02))
            self.assertEqual(cfg.scene.surface.spawn.physics_material.dynamic_friction, 0.6)
        finally:
            del wipe_lab.VARIANTS["test_other"]

    def test_gym_id_has_no_rl_agent(self):
        import gymnasium as gym

        spec = gym.registry[wipe_lab.TASK]
        self.assertEqual(wipe_lab.TASK, "Isaac-Synergy-Wipe-Franka-v0")
        self.assertEqual(list(spec.kwargs), ["env_cfg_entry_point"])


@unittest.skipUnless(HAVE_ISAACLAB and HAVE_TORCH, "needs Isaac Lab + torch (runs in the image)")
class SettleInTheEnvTerms(unittest.TestCase):
    """`wipe_mdp.settle_start_state`, the function the arm runner calls, on the fake env."""

    def test_it_switches_holds_still_one_step_and_resets(self):
        import types

        import wipe_mdp

        env = FakeWipeEnv()
        env.num_envs, env.device = 2, "cpu"
        env.cfg = types.SimpleNamespace(variant=P.name)
        seen = []
        fake_step = env.step
        env.step = lambda action: (seen.append(action.clone()), fake_step(action[0].numpy()))
        target = start(1)
        wipe_mdp.settle_start_state(env, target)
        self.assertIs(env.wipe_start, target)
        self.assertEqual(env.calls, ["reset", "step", "reset"])
        self.assertTrue(torch.equal(seen[0], torch.tensor([[0.0] * 6 + [1.0]] * 2)))
        env.calls.clear()
        wipe_mdp.settle_start_state(env)  # the process's first reset: the env's own state
        self.assertIs(env.wipe_start, target)
        self.assertEqual(env.calls, ["reset", "step", "reset"])


if __name__ == "__main__":
    if REQUIRE_ISAACLAB and not (HAVE_ISAACLAB and HAVE_TORCH):
        print("wipe offline: FAIL — --require-isaaclab but isaaclab / torch is not importable")
        sys.exit(1)
    result = unittest.main(verbosity=0, exit=False).result
    failed = len(result.failures) + len(result.errors)
    for case, _ in result.failures + result.errors:
        print(f"  FAIL {case.id()}")
    skipped = len(result.skipped)
    print(
        f"wipe offline: {failed} failed, {result.testsRun - failed - skipped} passed, {skipped} skipped"
        + ("" if HAVE_ISAACLAB else " (Isaac Lab + torch half needs the image)")
    )
    sys.exit(1 if failed else 0)
