"""Offline (no GPU, no Kit) checks of the Pilot B pour scene and the shared post-condition module.

    python3 isaaclab/test_pour_offline.py                               # host: numpy half
    isaaclab.sh -p /opt/brainstack-tree/isaaclab/test_pour_offline.py --require-isaaclab
                                                    # in brainstack-isaaclab on the TREE

Host half (pour_lab.py, postcond.py, numpy):
  * the success function on hand-built states: all beads in, none in, just above and just below
    a FIXTURE fraction, the edges of the bowl volume, a moved and a tilted bowl, beads still
    moving, parked beads; and on states RECORDED by the GPU check (fixtures/pour_states.json)
  * no bead fraction configured -> PourConfigError (None, MISSING, out of range)
  * start states: the draw is a function of the seed, beads start inside the cup without
    overlap, the held mass and width stay in the ID partition, calib / test seeds and every
    split but `none` are refused (test_compound until the preregistration is approved),
    save / load / edited file, restore errors at the 1e-5 tolerance
  * the pour as primitive parameters (the lip ends over the bowl), the scripted reference,
    the cup and bowl geometry
  * postcond.py: transport / tilt against synergy.primitives' checkers, the PLAN.md 4.9
    column names, masking by the active set, the task_done latch, schema validation
  * the containment hold: a bead out of the cup, a bead too far into each wall, a short or
    interrupted hold and a dropped cup each fail; at rest = position change
  * the check's verdict, scripts/pour_check.sh argv, the Makefile switch, scripts/pour_track.py
In-image half (torch, Isaac Lab config classes, no Kit):
  * `PourEnvCfg` without a bead fraction does not validate; `make_env_cfg` builds the scene of
    the variant with the task-space action of the primitive envs; the gym id has no RL agent
  * the success function and the post-conditions on torch tensors
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from dataclasses import MISSING, replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import postcond  # noqa: E402
import pour_check  # noqa: E402
import pour_lab  # noqa: E402
import primitive_lab as lab  # noqa: E402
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

WRAPPER = REPO / "scripts" / "pour_check.sh"
HAVE_SCRIPTS = WRAPPER.is_file()
RECORDED = HERE / "fixtures" / "pour_states.json"
P = pour_lab.variant()
# FIXTURE fractions for these tests only. The preregistered fraction is not set anywhere.
FIXTURE_FRACTIONS = (0.5, 0.7, 1.0)
IDENT = np.array([0.0, 0.0, 0.0, 1.0])
BOWL = np.array([0.55, 0.10, P.bowl_center_z])
FLOOR_Z = BOWL[2] - P.bowl_height / 2 + P.bowl_floor + P.bead_radius  # a bead resting in the bowl
TCP_DOWN = (1.0, 0.0, 0.0, 0.0)  # tool axis = -z, hand x = world x


def beads_at(n_in: int, n: int, total: int = P.max_beads) -> np.ndarray:
    """(total, 3): the first `n_in` beads rest in the bowl, the next `n - n_in` lie on the
    table beside it, the rest are parked."""
    pos = pour_lab.parked_positions(P).copy()
    for i in range(n):
        ang = 2 * math.pi * i / max(n, 1)
        if i < n_in:
            pos[i] = BOWL + np.array([0.03 * math.cos(ang), 0.03 * math.sin(ang), 0.0])
            pos[i, 2] = FLOOR_Z
        else:
            pos[i] = np.array(
                [BOWL[0] + 0.15 * math.cos(ang), BOWL[1] + 0.15 * math.sin(ang), P.bead_radius]
            )
    return pos[:total]


def count(pos, n, bowl=BOWL, quat=IDENT, speed=None) -> int:
    return int(pour_lab.bead_count(pour_lab.beads_in_bowl(pos, bowl, quat, P, speed), n))


def start(seed: int = 0) -> pour_lab.PourStartState:
    return pour_lab.realise(pour_lab.draw_start(seed, P), (0.45, -0.02, 0.24), TCP_DOWN, P)


class SuccessFunction(unittest.TestCase):
    def test_all_beads_in(self):
        for n in (10, 14, 20):
            c = count(beads_at(n, n), n)
            self.assertEqual(c, n)
            for f in FIXTURE_FRACTIONS:
                self.assertTrue(pour_lab.pour_success(c, n, f))
            self.assertEqual(
                float(
                    pour_lab.bead_fraction(
                        pour_lab.beads_in_bowl(beads_at(n, n), BOWL, IDENT, P), n
                    )
                ),
                1.0,
            )

    def test_no_bead_in(self):
        for n in (10, 14, 20):
            c = count(beads_at(0, n), n)
            self.assertEqual(c, 0)
            for f in FIXTURE_FRACTIONS:
                self.assertFalse(pour_lab.pour_success(c, n, f))

    def test_just_above_and_just_below_a_fixture_fraction(self):
        # (beads, FIXTURE fraction, fewest beads that pass)
        for n, f, need in (
            (14, 0.5, 7),
            (10, 0.7, 7),
            (15, 0.5, 8),
            (20, 0.8, 16),
            (10, 1.0, 10),
            (13, 0.3, 4),
        ):
            self.assertEqual(pour_lab.required_count(n, f), need)
            self.assertTrue(pour_lab.pour_success(count(beads_at(need, n), n), n, f), (n, f))
            self.assertFalse(pour_lab.pour_success(count(beads_at(need - 1, n), n), n, f), (n, f))

    def test_a_fraction_met_exactly_passes_whatever_the_float(self):
        for n in range(10, 21):
            for k in range(1, n + 1):
                self.assertTrue(pour_lab.pour_success(k, n, k / n), (k, n))
                self.assertFalse(pour_lab.pour_success(k - 1, n, k / n), (k, n))

    def test_no_configured_fraction_raises(self):
        for bad in (None, MISSING, 0.0, -0.1, 1.01, "half", True, float("nan")):
            with self.assertRaises(pour_lab.PourConfigError, msg=repr(bad)):
                pour_lab.pour_success(7, 14, bad)
            with self.assertRaises(pour_lab.PourConfigError, msg=repr(bad)):
                pour_lab.required_count(14, bad)
        with self.assertRaises(TypeError):
            pour_lab.pour_success(7, 14)  # no default
        self.assertIn("no default", str(self._error(None)))

    @staticmethod
    def _error(value):
        try:
            pour_lab.require_bead_fraction(value)
        except pour_lab.PourConfigError as exc:
            return exc

    def test_no_default_fraction_in_the_scene_parameters(self):
        fields = set(pour_lab.PourSceneParams.__dataclass_fields__)
        self.assertFalse({f for f in fields if "fraction" in f or "threshold" in f})

    def test_volume_edges(self):
        r, lo, hi = P.bowl_inner_radius, -P.bowl_height / 2 + P.bowl_floor, P.bowl_height / 2
        cases = (
            ((r - 1e-4, 0, lo + 0.006), True),
            ((r + 1e-4, 0, lo + 0.006), False),  # over the wall
            ((0, -(r - 1e-4), lo + 0.006), True),
            ((0, 0, lo - 1e-4), False),  # under the floor
            ((0, 0, lo + 1e-4), True),
            ((0, 0, hi - 1e-4), True),
            ((0, 0, hi + 1e-4), False),  # heaped above the rim
            ((0.03, 0.03, hi + 0.05), False),  # falling towards the bowl
        )
        for local, want in cases:
            pos = (BOWL + np.asarray(local, dtype=float))[None]
            self.assertEqual(count(pos, 1), int(want), local)

    def test_volume_follows_the_bowl(self):
        pos = beads_at(14, 14)
        self.assertEqual(count(pos, 14, bowl=BOWL + np.array([0.3, 0.0, 0.0])), 0)
        shift = np.array([0.3, -0.2, 0.0])
        self.assertEqual(count(pos + shift, 14, bowl=BOWL + shift), 14)
        yaw = primitives.quat_from_rotvec(np.array([0.0, 0.0, 1.0]))
        self.assertEqual(count(pos, 14, quat=yaw), 14)  # a turned bowl holds the same beads
        # the volume is the BOWL's: tip the bowl on its side and a bead that lay on its floor,
        # 5 cm off the axis, is 5 cm behind that floor
        one = (BOWL + np.array([0.0, 0.05, FLOOR_Z - BOWL[2]]))[None]
        tipped = primitives.quat_from_rotvec(np.array([math.pi / 2, 0.0, 0.0]))
        self.assertEqual((count(one, 1), count(one, 1, quat=tipped)), (1, 0))

    def test_a_moving_bead_is_not_in_the_bowl(self):
        pos = beads_at(14, 14)
        speed = np.zeros(P.max_beads)
        speed[:3] = P.rest_speed + 0.01
        self.assertEqual(count(pos, 14, speed=speed), 11)
        speed[:3] = P.rest_speed
        self.assertEqual(count(pos, 14, speed=speed), 14)

    def test_parked_beads_never_count(self):
        pos = beads_at(10, 10)
        pos[10:] = BOWL + np.array([0.0, 0.0, FLOOR_Z - BOWL[2]])  # even if one were in the bowl
        self.assertEqual(count(pos, 10), 10)
        self.assertFalse(pour_lab.beads_in_bowl(pour_lab.parked_positions(P), BOWL, IDENT, P).any())

    def test_batched_rows(self):
        pos = np.stack([beads_at(14, 14), beads_at(6, 14), beads_at(0, 14)])
        bowl = np.stack([BOWL] * 3)
        got = pour_lab.bead_count(pour_lab.beads_in_bowl(pos, bowl, np.stack([IDENT] * 3), P), 14)
        self.assertEqual(got.tolist(), [14, 6, 0])
        self.assertEqual(pour_lab.pour_success(got, 14, 0.5).tolist(), [True, False, False])

    @unittest.skipUnless(RECORDED.is_file(), "no recorded states (fixtures/pour_states.json)")
    def test_recorded_states(self):
        data = json.loads(RECORDED.read_text())
        self.assertGreaterEqual(len(data["states"]), 3)
        outcomes = set()
        for rec in data["states"]:
            p = pour_lab.variant(rec["variant"])
            pos = np.asarray(rec["bead_pos"], dtype=float)
            bowl = np.asarray(rec["bowl_pos"], dtype=float)
            quat = np.asarray(rec["bowl_quat"], dtype=float)
            n = rec["num_beads"]
            in_any = pour_lab.beads_in_bowl(pos, bowl, quat, p)
            in_rest = pour_lab.beads_in_bowl(pos, bowl, quat, p, np.asarray(rec["bead_speed"]))
            self.assertEqual(
                int(pour_lab.bead_count(in_any, n)), rec["beads_in_volume_any_speed"], rec["name"]
            )
            self.assertEqual(
                int(pour_lab.bead_count(in_rest, n)), rec["beads_in_bowl"], rec["name"]
            )
            self.assertFalse(in_any[n:].any(), rec["name"])  # parked beads
            outcomes.add(
                bool(pour_lab.pour_success(rec["beads_in_bowl"], n, data["fixture_bead_fraction"]))
            )
        self.assertEqual(outcomes, {True, False})  # the recording holds a success and a failure
        self.assertIn("FIXTURE", data["note"])


class StartStates(unittest.TestCase):
    def test_the_variant_is_sound_and_inside_the_id_partition(self):
        self.assertEqual(P.problems(), [])
        self.assertEqual(pour_lab.dr_is_id_only(P), [])
        self.assertEqual(P.num_beads_range, (10, 20))
        self.assertGreaterEqual(pour_lab.lattice_capacity(P), P.num_beads_range[1])
        # the scripted pour asks nothing of tilt that its teachers were not trained on
        self.assertLessEqual(P.pour_angle, lab.TILT_ANGLE_RANGE[1] + 1e-9)
        self.assertGreater(P.pour_angle + P.cup_spout_angle, math.pi / 2)  # the spout slopes down
        self.assertLessEqual(P.grasp_offset, primitives.HELD_TOL)
        wide = replace(P, cup_inner_radius=0.05)
        self.assertTrue(any("gripper" in m for m in wide.problems()))
        heavy = replace(P, bead_mass_range=(0.02, 0.03))
        self.assertTrue(pour_lab.dr_is_id_only(heavy))
        with self.assertRaises(pour_lab.PourConfigError):
            pour_lab.variant("nope")

    def test_the_draw_is_a_function_of_the_seed(self):
        a, b = pour_lab.draw_start(5, P), pour_lab.draw_start(5, P)
        self.assertEqual(a, b)
        self.assertEqual(start(5).id, start(5).id)
        ids = {start(s).id for s in range(12)}
        self.assertEqual(len(ids), 12)
        counts = {pour_lab.draw_start(s, P).num_beads for s in range(200)}
        self.assertEqual((min(counts), max(counts)), P.num_beads_range)
        for s in range(40):
            d = pour_lab.draw_start(s, P)
            self.assertTrue(P.bowl_x[0] <= d.bowl_pos[0] <= P.bowl_x[1])
            self.assertTrue(P.bowl_y[0] <= d.bowl_pos[1] <= P.bowl_y[1])
            self.assertTrue(P.cup_mass_range[0] <= d.dr["cup_mass"] <= P.cup_mass_range[1])
            self.assertTrue(P.bead_mass_range[0] <= d.dr["bead_mass"] <= P.bead_mass_range[1])
            self.assertLessEqual(
                np.abs(np.asarray(d.joint_pos[:7]) - lab.HOLD_JOINT_POS).max(), P.joint_noise
            )
            self.assertAlmostEqual(d.joint_pos[7], P.cup_width / 2 + P.finger_clearance)

    def test_beads_start_inside_the_cup_without_overlap(self):
        for seed in range(60):
            d = pour_lab.draw_start(seed, P)
            b = np.asarray(d.bead_local)
            self.assertEqual(len(b), d.num_beads)
            self.assertLessEqual(np.abs(b[:, :2]).max(), P.cup_inner_radius - P.bead_radius)
            self.assertGreaterEqual(b[:, 2].min(), -P.cup_height / 2 + P.cup_floor + P.bead_radius)
            self.assertLessEqual(b[:, 2].max() + P.bead_radius, P.cup_height / 2)
            dist = np.linalg.norm(b[:, None] - b[None], axis=-1) + np.eye(len(b))
            self.assertGreaterEqual(dist.min(), 2 * P.bead_radius, seed)
        with self.assertRaises(pour_lab.PourConfigError):
            pour_lab.bead_lattice(P, pour_lab.lattice_capacity(P) + 1, np.random.default_rng(0))

    def test_only_scene_check_seeds_until_the_preregistration(self):
        pour_lab.draw_start(0, P)
        pour_lab.draw_start(splits.seed_for("val", 3), P)
        for split in ("calib", "test_id", "test_shift", "test_compound"):
            with self.assertRaises(splits.SplitLeakError, msg=split):
                pour_lab.draw_start(splits.seed_for(split, 0), P)
        for split in ("train", "val", "calib", "test_id", "test_shift"):  # pour is held out
            with self.assertRaises(splits.SplitLeakError, msg=split):
                pour_lab.draw_start(splits.seed_for(split, 0), P, split=split)
        seed = splits.seed_for("test_compound", 0)
        for prereg in ("none", "", "v1-draft"):
            with self.assertRaises(splits.SplitLeakError, msg=prereg):
                pour_lab.draw_start(seed, P, split="test_compound", prereg_version=prereg)
        with self.assertRaises(splits.SplitLeakError):
            pour_lab.draw_start(
                0, P, split="test_compound", prereg_version="v1"
            )  # wrong seed block
        self.assertEqual(pour_lab.PREREG, "none")

    def test_realise_puts_the_cup_under_the_tcp_and_the_beads_in_it(self):
        s = start(3)
        d = pour_lab.draw_start(3, P)
        cup, tcp = np.asarray(s.cup_pos), np.asarray(s.tcp_pos)
        self.assertAlmostEqual(tcp[2] - cup[2], P.grasp_offset + d.inhand[1], places=8)
        self.assertAlmostEqual(cup[0] - tcp[0], d.inhand[0], places=8)
        up = primitives.quat_apply(np.asarray(s.cup_quat), np.array([0.0, 0.0, 1.0]))
        np.testing.assert_allclose(up, [0, 0, 1], atol=1e-9)  # the opening faces up
        local = pour_lab._rotate_inv(np.asarray(s.cup_quat)[None], np.asarray(s.bead_pos) - cup)
        np.testing.assert_allclose(local, np.asarray(d.bead_local), atol=1e-8)
        self.assertEqual((s.split, s.embodiment, s.variant, s.seed), ("none", "franka", P.name, 3))
        self.assertLessEqual(np.linalg.norm(cup - tcp), primitives.HELD_TOL)

    def test_store_roundtrip_and_tamper(self):
        s = start(4)
        with tempfile.TemporaryDirectory() as tmp:
            store = pour_lab.PourStartStore(Path(tmp) / "start_states")
            sid = store.save(s)
            self.assertEqual(sid, s.id)
            self.assertEqual(store.save(s), sid)  # written once
            self.assertEqual(store.load(sid), s)
            self.assertIsInstance(store.load(sid), pour_lab.PourStartState)
            self.assertEqual(pour_lab.PourStartState.from_json(s.to_json()).id, s.id)
            # an edited BEAD position (not only another seed) must be noticed
            d = json.loads(store.path(sid).read_text())
            d["bead_pos"][0][0] += 1e-6
            store.path(sid).write_text(json.dumps(d, sort_keys=True, separators=(",", ":")))
            with self.assertRaises(RuntimeError):
                store.load(sid)
        moved = replace(
            s, bead_pos=((s.bead_pos[0][0] + 1e-6, *s.bead_pos[0][1:]), *s.bead_pos[1:])
        )
        self.assertNotEqual(moved.id, s.id)
        self.assertNotEqual(
            replace(s, joint_pos=(s.joint_pos[0] + 1e-6, *s.joint_pos[1:])).id, s.id
        )

    def test_restore_errors_at_the_tolerance(self):
        s = start(6)
        back = pour_lab.state_arrays(s)
        self.assertEqual(max(pour_lab.assert_restored(s, back).values()), 0.0)
        self.assertEqual(pour_lab.RESTORE_TOL, 1.0e-5)
        near = {k: v.copy() for k, v in back.items()}
        near["bead_pos"][2, 1] += 5e-6
        self.assertAlmostEqual(pour_lab.assert_restored(s, near)["bead_pos"], 5e-6, places=9)
        for key in pour_lab.READBACK_KEYS:
            far = {k: v.copy() for k, v in back.items()}
            far[key].flat[0] += 2e-5
            with self.assertRaises(RuntimeError, msg=key):
                pour_lab.assert_restored(s, far)
        flipped = dict(back, cup_quat=-back["cup_quat"])  # q and -q are one rotation
        self.assertEqual(pour_lab.restore_errors(s, flipped)["cup_quat"], 0.0)
        with self.assertRaises(ValueError):
            pour_lab.restore_errors(s, dict(back, bead_pos=back["bead_pos"][:-1]))
        self.assertEqual(
            pour_lab.restore_errors(back, near)["bead_pos"],
            pour_lab.restore_errors(s, near)["bead_pos"],
        )


class PlanAndGeometry(unittest.TestCase):
    def test_the_tilted_lip_hangs_over_the_bowl(self):
        for seed in range(10):
            s = start(seed)
            plan = pour_lab.pour_plan(s, P)
            t, tl = plan["transport"], plan["tilt"]
            self.assertAlmostEqual(math.hypot(tl["axis_x"], tl["axis_y"]), 1.0, places=9)
            self.assertEqual(tl["angle"], P.pour_angle)
            target = np.array([t["target_x"], t["target_y"], t["target_z"]])
            rot = primitives.quat_from_rotvec(
                np.array([tl["axis_x"], tl["axis_y"], 0.0]) * tl["angle"]
            )
            lip0 = primitives.quat_apply(
                np.asarray(s.cup_quat), np.array([P.cup_lip_x, 0.0, P.cup_height / 2])
            )
            lip = target + primitives.quat_apply(rot, lip0)
            bowl = np.asarray(s.bowl_pos)
            self.assertAlmostEqual(np.linalg.norm(lip[:2] - bowl[:2]), P.lip_back, places=6)
            self.assertAlmostEqual(
                lip[2] - (bowl[2] + P.bowl_height / 2), P.lip_clearance, places=6
            )
            self.assertLess(lip[2], target[2])  # the spout points down
            miss = pour_lab.pour_plan(s, P, lateral=0.2)["transport"]
            self.assertAlmostEqual(
                math.hypot(miss["target_x"] - t["target_x"], miss["target_y"] - t["target_y"]),
                0.2,
                places=6,
            )

    def test_reference_phases(self):
        s = start(1)
        plan = pour_lab.pour_plan(s, P)
        sched = pour_lab.PourSchedule()
        target = np.array([plan["transport"][k] for k in ("target_x", "target_y", "target_z")])
        r0 = pour_lab.reference(s, plan, sched, 0)
        np.testing.assert_allclose(r0["tcp_pos"], s.tcp_pos, atol=1e-9)
        np.testing.assert_allclose(r0["tcp_quat"], s.tcp_quat, atol=1e-9)
        self.assertEqual(r0["active"], ())
        self.assertEqual(pour_lab.reference(s, plan, sched, sched.settle)["active"], ("transport",))
        before = pour_lab.reference(s, plan, sched, sched.tilt_start - 1)
        np.testing.assert_allclose(before["cup_pos"], target, atol=1e-9)
        self.assertEqual((before["angle"], before["active"]), (0.0, ("transport",)))
        angles = []
        for t in range(sched.tilt_start, sched.total):
            r = pour_lab.reference(s, plan, sched, t)
            self.assertEqual(r["active"], ("transport", "tilt"))
            np.testing.assert_allclose(
                r["cup_pos"], target, atol=1e-9
            )  # tilts about the cup's centre
            arm = np.linalg.norm(r["tcp_pos"] - r["cup_pos"])
            self.assertAlmostEqual(
                arm, np.linalg.norm(np.asarray(s.tcp_pos) - np.asarray(s.cup_pos)), places=9
            )
            angles.append(r["angle"])
        self.assertTrue(all(b >= a for a, b in zip(angles, angles[1:])))
        self.assertAlmostEqual(angles[-1], P.pour_angle, places=9)
        last = pour_lab.reference(s, plan, sched, sched.total - 1, tilt=False)
        self.assertEqual((last["angle"], last["active"]), (0.0, ("transport",)))
        self.assertLess(sched.total * 0.02, P.episode_s)  # the demo ends before the time-out

    def test_vessel_parts(self):
        cup = pour_lab.vessel_parts(
            P.cup_sides,
            P.cup_inner_radius,
            P.cup_wall,
            P.cup_floor,
            P.cup_height,
            P.cup_spout_angle,
        )
        bowl = pour_lab.vessel_parts(
            P.bowl_sides, P.bowl_inner_radius, P.bowl_wall, P.bowl_floor, P.bowl_height
        )
        self.assertEqual((len(cup), len(bowl)), (1 + 4, 4 + 8))
        size, pos, quat = cup[1]  # the spout
        top = np.asarray(pos) + primitives.quat_apply(
            np.asarray(quat), np.array([-size[0] / 2, 0.0, size[2] / 2])
        )
        np.testing.assert_allclose(top, [P.cup_lip_x, 0.0, P.cup_height / 2], atol=1e-9)
        for i in (2, 4):  # the flanks reach past the spout's lip; the fingers' faces stay put
            size, pos, _ = cup[i]
            self.assertGreaterEqual(pos[0] + size[1] / 2, P.cup_lip_x)
            self.assertAlmostEqual(abs(pos[1]) + size[0] / 2, P.cup_width / 2)
        straight = pour_lab.vessel_parts(4, 0.02, 0.004, 0.004, 0.05)
        self.assertEqual({round(abs(p[1][0]) + abs(p[1][1]), 6) for p in straight[1:]}, {0.022})
        for size, _, _ in cup + bowl:
            self.assertTrue(all(d > 0 for d in size))
        parked = pour_lab.parked_positions(P)
        self.assertEqual(parked.shape, (P.max_beads, 3))
        self.assertGreaterEqual(np.diff(-parked[:, 0]).min(), 2 * P.bead_radius)


def held_state(n: int = 3) -> dict:
    """`n` rows of a cup held at the TCP, upright."""
    ee = np.tile(np.array([0.5, 0.0, 0.2]), (n, 1))
    return {
        "ee_pos": ee,
        "ee_quat": np.tile(np.array(TCP_DOWN), (n, 1)),
        "gripper_width": np.full(n, 0.044),
        "gripper_closed": np.ones(n, dtype=bool),
        "obj_pos": ee - np.array([0.0, 0.0, P.grasp_offset]),
        "obj_quat": np.tile(IDENT, (n, 1)),
        "object_width": np.full(n, P.cup_width),
    }


class PostConditions(unittest.TestCase):
    PLAN = {
        "transport": {"target_x": 0.5, "target_y": 0.0, "target_z": 0.2 - P.grasp_offset},
        "tilt": {"axis_x": 0.0, "axis_y": 1.0, "angle": math.radians(60.0)},
    }

    def refs(self, n=3):
        return {"tilt": {"ref_quat": np.tile(IDENT, (n, 1))}}

    def test_column_names_are_plan_4_9(self):
        self.assertEqual(
            postcond.COLUMNS,
            (
                "active_primitives",
                "weights",
                "params",
                "postcond",
                "task_done",
                "failure_injected",
                "failure_type",
                "conformal_set",
                "surprise",
            ),
        )
        # pour's pair, and the wipe scene's (press, push: test_wipe_offline.py)
        self.assertEqual(sorted(postcond.CHECKS), ["press", "push", "tilt", "transport"])
        self.assertEqual(primitives.VOCAB.index("transport") + 1, 5)  # PLAN.md 4.3 item 5
        self.assertEqual(primitives.VOCAB.index("tilt") + 1, 10)  # PLAN.md 4.3 item 10

    def test_transport_and_tilt_follow_the_tolerances(self):
        s = held_state()
        s["obj_pos"][1, 0] += 0.029  # inside 3 cm
        s["obj_pos"][2, 0] += 0.031  # outside
        s["ee_pos"][1:, 0] = s["obj_pos"][1:, 0]
        for i, deg in enumerate((60.0, 51.0, 71.0)):
            s["obj_quat"][i] = primitives.quat_from_rotvec(np.array([0.0, math.radians(deg), 0.0]))
        ok = postcond.evaluate(s, self.PLAN, self.refs())
        self.assertEqual(ok["transport"].tolist(), [True, True, False])
        self.assertEqual(ok["tilt"].tolist(), [True, True, False])
        err = postcond.errors(s, self.PLAN, self.refs())
        np.testing.assert_allclose(err["transport"], [0.0, 0.029, 0.031], atol=1e-9)
        np.testing.assert_allclose(np.degrees(err["tilt"]), [0.0, 9.0, 11.0], atol=1e-6)

    def test_agrees_with_synergy_primitives(self):
        rng = np.random.default_rng(0)
        s = held_state(64)
        s["obj_pos"] += rng.uniform(-0.04, 0.04, (64, 3))
        s["ee_pos"] = s["obj_pos"] + rng.uniform(-0.03, 0.03, (64, 3))
        s["gripper_closed"] = rng.random(64) > 0.2
        for i in range(64):
            s["obj_quat"][i] = primitives.quat_from_rotvec(
                np.array([0.0, rng.uniform(0.6, 1.5), 0.0])
            )
        ok = postcond.evaluate(s, self.PLAN, self.refs(64))
        for i in range(64):
            row = primitives.SimState(
                t=0.0, ee_pos=s["ee_pos"][i], ee_quat=s["ee_quat"][i], gripper_width=s["gripper_width"][i],
                gripper_closed=bool(s["gripper_closed"][i]), obj_pos=s["obj_pos"][i], obj_quat=s["obj_quat"][i],
                obj_lin_vel=np.zeros(3), contact_force=np.zeros(3), object_width=P.cup_width,
            )  # fmt: skip
            ref = primitives.SimState(
                t=0.0, ee_pos=row.ee_pos, ee_quat=row.ee_quat, gripper_width=0.044, gripper_closed=True,
                obj_pos=row.obj_pos, obj_quat=IDENT, obj_lin_vel=np.zeros(3), contact_force=np.zeros(3),
            )  # fmt: skip
            for prim in ("transport", "tilt"):
                checker = primitives.make_checker(prim, self.PLAN[prim])
                checker.start(ref)
                self.assertEqual(bool(ok[prim][i]), checker.update(row), (prim, i))
        self.assertTrue(ok["transport"].any() and not ok["transport"].all())
        self.assertTrue(ok["tilt"].any() and not ok["tilt"].all())

    def test_a_released_cup_meets_nothing(self):
        s = held_state()
        s["gripper_closed"][:] = False
        s["obj_quat"][:] = primitives.quat_from_rotvec(np.array([0.0, math.radians(60.0), 0.0]))
        ok = postcond.evaluate(s, self.PLAN, self.refs())
        self.assertFalse(ok["transport"].any() or ok["tilt"].any())

    def test_missing_checker_or_reference_raises(self):
        with self.assertRaises(KeyError):
            postcond.evaluate(held_state(), {"press": {}}, {})
        with self.assertRaises(KeyError):
            postcond.evaluate(held_state(), self.PLAN, {})  # tilt without its reference
        with self.assertRaises(KeyError):
            postcond.register("stir", lambda s, p, r: None)

    def test_register_adds_a_checker(self):
        self.assertNotIn("lift", postcond.CHECKS)
        try:
            postcond.register("lift", lambda s, p, r: s["gripper_closed"])
            ok = postcond.evaluate(held_state(), {"lift": {}}, {})
            self.assertTrue(ok["lift"].all())
        finally:
            postcond.CHECKS.pop("lift", None)
        with self.assertRaises(KeyError):
            postcond.register("wipe", lambda s, p, r: None)  # not a primitive of the vocabulary

    def _log(self, steps):
        log = postcond.EpisodeLog()
        state = postcond.state_row(
            np.zeros(9),
            np.zeros(9),
            [0.5, 0, 0.2],
            TCP_DOWN,
            0.044,
            [0.5, 0, 0.18],
            IDENT,
            np.zeros(3),
        )
        for active, pc, done in steps:
            log.append(
                state=state,
                action=np.zeros(7),
                active=active,
                plan=self.PLAN,
                postcond=pc,
                task_done=done,
            )
        return log

    def test_episode_log_matches_the_schema(self):
        steps = [
            ((), {"transport": False, "tilt": False}, False),
            (("transport",), {"transport": True, "tilt": True}, False),
            (("transport", "tilt"), {"transport": True, "tilt": False}, True),
            (
                ("transport", "tilt"),
                {"transport": False, "tilt": True},
                False,
            ),  # done stays latched
        ]
        log = self._log(steps)
        cols = log.arrays()
        self.assertEqual(set(cols), set(schema.FEATURES))
        self.assertTrue(set(postcond.COLUMNS) <= set(cols))
        log.validate()
        schema.validate_episode_arrays(cols)
        ti, tl = primitives.VOCAB.index("transport"), primitives.VOCAB.index("tilt")
        self.assertEqual(cols["postcond"].shape, (4, len(primitives.VOCAB)))
        self.assertEqual(cols["postcond"][:, ti].tolist(), [0, 1, 1, 0])
        self.assertEqual(
            cols["postcond"][:, tl].tolist(), [0, 0, 0, 1]
        )  # masked while tilt is inactive
        self.assertEqual(
            log.raw_postcond()[:, tl].tolist(), [0, 1, 0, 1]
        )  # the unmasked value is kept
        self.assertEqual(cols["task_done"].tolist(), [False, False, True, True])
        self.assertEqual(cols["task_done"].dtype, np.bool_)
        self.assertEqual(cols["active_primitives"].sum(1).tolist(), [0, 1, 2, 2])
        self.assertEqual(cols["weights"][2, [ti, tl]].tolist(), [1.0, 1.0])
        self.assertEqual(
            primitives.unpack_params(cols["params"][2], "tilt")["angle"],
            np.float32(self.PLAN["tilt"]["angle"]),
        )
        self.assertFalse(
            cols["params"][1, primitives.PARAM_OFFSETS["tilt"] :][:3].any()
        )  # inactive -> 0
        self.assertTrue(np.isnan(cols["conformal_set"]).all() and np.isnan(cols["surprise"]).all())
        self.assertFalse(cols["failure_injected"].any())
        self.assertEqual(cols["observation.state"].shape, (4, schema.STATE_DIM))

    def test_episode_log_refuses_a_bad_step(self):
        log = postcond.EpisodeLog()
        state = np.zeros(schema.STATE_DIM)
        with self.assertRaises(KeyError):
            log.append(
                state=state,
                action=np.zeros(7),
                active=("press",),
                plan=self.PLAN,
                postcond={},
                task_done=False,
            )
        with self.assertRaises(ValueError):
            log.append(
                state=state,
                action=np.zeros(7),
                active=("tilt",),
                plan=self.PLAN,
                postcond={},
                task_done=False,
                weights={"transport": 1.0},
            )
        self.assertEqual(len(log), 0)


def contain_run(steps=pour_lab.CONTAIN_HOLD_STEPS, edit=None, held=None, quat=IDENT, **kw) -> dict:
    """Summary of a hold in which 9 beads lie on the cup's floor; `edit(local, t)` moves them
    (cup frame), `held(t)` says whether the cup is in the hand."""
    rest = np.array([[0.013 * i, 0.013 * j, 0.0] for i in (-1, 0, 1) for j in (-1, 0, 1)])
    rest[:, 2] = -P.cup_height / 2 + P.cup_floor + P.bead_radius
    cup = np.array([0.45, -0.02, 0.22])
    watch = pour_lab.ContainmentHold(P, len(rest), 0.02)
    for t in range(steps):
        local = rest.copy()
        if edit is not None:
            edit(local, t)
        world = cup + np.stack([primitives.quat_apply(quat, v) for v in local])
        watch.add(world, cup, quat, held=True if held is None else held(t), **kw)
    return watch.summary()


def contain_problems(**kw) -> str:
    return "; ".join(pour_lab.evaluate_containment(contain_run(**kw), P))


class Containment(unittest.TestCase):
    """The long hold of the scene check: every way it must fail."""

    TOL = pour_lab.contain_wall_tol(P)

    def test_the_committed_numbers(self):
        self.assertEqual(self.TOL, 0.002)  # half of the 4 mm wall (D43)
        self.assertEqual(pour_lab.CONTAIN_HOLD_STEPS, 550)
        self.assertGreaterEqual(pour_lab.CONTAIN_HOLD_STEPS, pour_lab.PourSchedule().total)
        # shorter than the episode: the env never resets itself during the hold
        self.assertLess(pour_lab.CONTAIN_HOLD_STEPS * 0.02, P.episode_s)
        self.assertEqual((pour_lab.REST_WINDOW, pour_lab.REST_MOVE), (25, 0.001))

    def test_beads_at_rest_in_the_cup_pass(self):
        for quat in (IDENT, np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.6, 0.8])):
            c = contain_run(quat=quat)
            self.assertEqual(pour_lab.evaluate_containment(c, P), [])
            self.assertEqual((c["beads_left"], c["beads_at_rest"]), (0, 9))
            self.assertAlmostEqual(c["wall_depth_m_max"], 0.0, places=9)  # touching the floor

    def test_the_start_lattice_is_inside(self):
        for seed in range(40):
            s = start(seed)
            local = pour_lab.cup_local(
                np.array(s.bead_pos), np.array(s.cup_pos), np.array(s.cup_quat)
            )
            depth = np.stack(list(pour_lab.cup_face_depths(local, P).values()))
            self.assertLess(depth.max(), 0.0)
            self.assertLess(local[:, 2].max(), P.cup_height / 2)

    def test_every_face_on_both_sides_of_the_tolerance(self):
        a = P.cup_spout_angle
        r, ri, h = P.bead_radius, P.cup_inner_radius, P.cup_height
        mid = np.array([ri, 0.0, -h / 2]) + 0.03 * np.array([math.sin(a), 0.0, math.cos(a)])
        touching = {  # (a centre whose surface touches the face, the way out of the cup)
            "floor": ((0.0, 0.0, -h / 2 + P.cup_floor + r), (0.0, 0.0, -1.0)),
            "wall_0": (
                mid - r * np.array([math.cos(a), 0, -math.sin(a)]),
                (math.cos(a), 0.0, -math.sin(a)),
            ),
            "wall_1": ((0.0, ri - r, 0.0), (0.0, 1.0, 0.0)),
            "wall_2": ((-(ri - r), 0.0, 0.0), (-1.0, 0.0, 0.0)),
            "wall_3": ((0.0, -(ri - r), 0.0), (0.0, -1.0, 0.0)),
        }
        for face, (pos, way) in touching.items():
            for depth, bad in ((self.TOL - 1e-5, False), (self.TOL + 1e-5, True), (0.0032, True)):

                def edit(local, t, pos=pos, way=way, depth=depth):
                    if t == 1:  # ONE control step, right after the start
                        local[4] = np.asarray(pos) + depth * np.asarray(way)

                c = contain_run(edit=edit)
                found = "; ".join(pour_lab.evaluate_containment(c, P))
                self.assertEqual("into a wall" in found, bad, (face, depth))
                self.assertEqual(c["beads_left"], 0)
                self.assertEqual((c["wall_worst"]["face"], c["wall_worst"]["step"], c["wall_worst"]["bead"]), (face, 2, 4))  # fmt: skip
                self.assertAlmostEqual(c["wall_depth_m_max"], depth, places=8)
                self.assertEqual(c["wall_over_tol_count"], int(bad))

    def test_a_bead_that_leaves_fails_even_for_one_step(self):
        def over_the_rim(local, t):
            if t == 300:
                local[2, 2] = P.cup_height / 2 + 1e-4

        c = contain_run(edit=over_the_rim)
        self.assertIn("1 bead(s) left", "; ".join(pour_lab.evaluate_containment(c, P)))
        self.assertEqual((c["first_left"]["step"], c["first_left"]["bead"]), (301, 2))
        self.assertEqual(c["beads_out_last"], 0)  # it came back, and it still fails

        def just_below(local, t):
            local[2] = (0.0, 0.0, P.cup_height / 2 - 1e-4)

        self.assertEqual(contain_problems(edit=just_below), "")

        def on_the_table(local, t):
            if t >= 400:
                local[:2] = ((0.10, 0.0, -0.2), (0.0, 0.10, -0.2))

        self.assertIn("2 bead(s) left", contain_problems(edit=on_the_table))

    def test_a_short_hold_a_reset_a_dropped_cup_or_nan_fails(self):
        self.assertIn("549 steps, needs 550", contain_problems(steps=549))
        self.assertIn("held for 549/550", contain_problems(held=lambda t: t != 7))
        self.assertIn("550 resets", contain_problems(reset=True))

        def nan(local, t):
            if t == 9:
                local[0] = np.nan

        self.assertIn("into a wall", contain_problems(edit=nan))
        self.assertEqual(pour_lab.evaluate_containment(None, P), ["no containment hold"])

    def test_the_tolerance_is_the_module_s_not_the_file_s(self):
        c = dict(contain_run(), wall_depth_m_max=0.0025, wall_tol_m=1.0)
        self.assertIn("above 0.002", "; ".join(pour_lab.evaluate_containment(c, P)))

    def test_at_rest_is_a_position_change_not_a_reported_speed(self):
        # PhysX says 0.3 m/s and nothing moves: at rest
        c = contain_run(bead_speed=np.full(9, 0.3), cup_speed=0.05)
        self.assertEqual(c["beads_at_rest"], 9)
        self.assertAlmostEqual(c["reported_bead_speed_mean"], 0.3)
        self.assertAlmostEqual(c["reported_cup_speed_mean"], 0.05)
        self.assertEqual(c["moved_cup_speed_mean"], 0.0)

        # PhysX says 0 and one bead creeps 2 mm in the last half second: not at rest
        def creep(local, t):
            local[4, 0] += 0.002 * max(t - (pour_lab.CONTAIN_HOLD_STEPS - 26), 0) / 25

        c = contain_run(edit=creep, bead_speed=np.zeros(9))
        self.assertEqual(c["beads_at_rest"], 8)
        self.assertEqual(pour_lab.evaluate_containment(c, P), [])  # information, no verdict


def good_stats() -> dict:
    zero = dict.fromkeys(pour_lab.READBACK_KEYS, 0.0)
    demo = {"columns_ok": True, "beads_in_bowl": 14, "num_beads": 14}
    return {
        "device": "cuda:0", "num_envs": 1, "action_dim": 7, "arm_action": "TcpDeltaPoseAction", "ik_relative": True,
        "finite": True, "threshold_required": True, "fixture": True, "fixture_bead_fraction": 0.5,
        "beads_in_cup_at_start": True,
        "containment": contain_run(),
        "restore": {"saved_vs_readback": dict(zero, bead_pos=2e-8), "between_restores": zero, "after_episode": zero, "id_roundtrip": True},
        "demos": {
            "pour": dict(demo, success=True, expected_success=True),
            "miss": dict(demo, success=False, expected_success=False, beads_in_bowl=0),
            "no_tilt": dict(demo, success=False, expected_success=False, beads_in_bowl=0),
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
        return "; ".join(pour_lab.evaluate_check(stats))

    def test_good_run_passes(self):
        self.assertEqual(pour_lab.evaluate_check(good_stats()), [])

    def test_each_failure_is_named(self):
        self.assertIn("not a GPU", self.broken(device="cpu"))
        self.assertIn("batch 1", self.broken(num_envs=16))
        self.assertIn("action dim", self.broken(action_dim=8))
        self.assertIn("task-space", self.broken(arm_action="JointPositionAction"))
        self.assertIn("without a bead fraction", self.broken(threshold_required=False))
        self.assertIn("fixture", self.broken(fixture=False))
        self.assertIn("fixture", self.broken(fixture_bead_fraction=None))
        self.assertIn("between_restores", self.broken(restore__between_restores__bead_pos=2e-5))
        self.assertIn("after_episode", self.broken(restore__after_episode__cup_pos=float("nan")))
        self.assertIn("not the one saved", self.broken(restore__id_roundtrip=False))
        self.assertIn("outside the cup", self.broken(beads_in_cup_at_start=False))
        self.assertIn("left the cup", self.broken(containment__beads_left=1))
        self.assertIn("into a wall", self.broken(containment__wall_depth_m_max=0.0032))
        self.assertIn("no containment hold", self.broken(containment=None))
        self.assertIn("no scripted demo succeeded", self.broken(demos__pour__success=False))
        self.assertIn(
            "no scripted demo failed",
            self.broken(demos__miss__success=True, demos__no_tilt__success=True),
        )
        self.assertIn("columns", self.broken(demos__miss__columns_ok=False))
        self.assertIn("expected False", self.broken(demos__miss__success=True))
        self.assertEqual(pour_lab.evaluate_check({}) != [], True)

    def test_the_check_fixture_is_labelled(self):
        self.assertEqual(pour_check.CHECK_FIXTURE_BEAD_FRACTION, 0.5)
        self.assertIn("FIXTURE", pour_check.__doc__)
        self.assertEqual([d[0] for d in pour_check.DEMOS], ["pour", "miss", "no_tilt"])
        self.assertEqual([d[1]["expected_success"] for d in pour_check.DEMOS], [True, False, False])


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
            "--gpus all", "/opt/brainstack-tree/isaaclab/pour_check.py", "--headless", "--seed 3",
            "--store /checkpoints/isaaclab/pour/start_states", "--out /checkpoints/isaaclab/pour/x_seed3.json",
            "--variant pilot_b_v0", "/isaaclab:/opt/brainstack-tree/isaaclab:ro", "/synergy:/opt/brainstack-tree/synergy:ro",
        ):  # fmt: skip
            self.assertIn(token, line)
        self.assertNotIn("--fixture-bead-fraction", line)  # the check's own labelled default
        self.assertNotIn("--num_envs", line)  # batch 1 is not an option
        self.assertIn("FIXTURE", r.stdout)
        r = self.run_wrapper(
            "--dry-run", "--fixture-bead-fraction", "0.7", "--start-state-id", "0123456789abcdef"
        )
        self.assertIn("--fixture-bead-fraction 0.7", r.stdout)
        self.assertIn("--start-state-id 0123456789abcdef", r.stdout)

    def test_guards(self):
        for args in (
            ("--seed", "2000000"),  # calib
            ("--seed", "5000000"),  # test_compound
            ("--seed", "-1"),
            ("--fixture-bead-fraction", "1.5"),
            ("--fixture-bead-fraction", "0"),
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
        pour = subprocess.run(
            ["make", "-n", "isaaclab.check", "TASK=pour", "ARGS=--seed 3"],
            capture_output=True,
            text=True,
            cwd=REPO,
        )
        self.assertIn("scripts/pour_check.sh --seed 3", pour.stdout)
        self.assertNotIn("isaaclab.sh", pour.stdout)
        stock = subprocess.run(
            ["make", "-n", "isaaclab.check"], capture_output=True, text=True, cwd=REPO
        )
        self.assertIn("scripts/isaaclab.sh check", stock.stdout)
        self.assertNotIn("pour_check", stock.stdout)

    def test_track_argv(self):
        sys.path.insert(0, str(REPO / "scripts"))
        import pour_track

        tracking = {
            "status": "passed",
            "params": {
                "seed": 0,
                "start_state_id": "0123456789abcdef",
                "fixture_bead_fraction": 0.5,
                "num_beads": 14,
            },
            "metrics": {"fixture_pour_success": 1, "restore_between_restores_max": 0.0},
        }
        text = "\n".join(
            [
                "noise",
                "POUR_CHECK_TRACKING: " + json.dumps(tracking),
                "POUR_CHECK_OK: ...",
                "POUR_CHECK_WALL_S: 62",
                "POUR_CHECK_RUN: label=check seed=0 commit=abc123 out=/checkpoints/isaaclab/pour/check_seed0.json",
            ]
        )
        run = pour_track.read_log(text)
        argv = pour_track.track_argv(run, "t_x")
        joined = " ".join(argv)
        self.assertIn("--experiment synergy/w1/pour-scene-check", joined)
        for tag in (
            "git_commit=abc123", "seed=0", "split=none", "prereg=none", "result=no", "threshold=fixture",
            "held_out_pair=transport+tilt", "policy=scripted", "start_state_id=0123456789abcdef", "task_id=t_x",
        ):  # fmt: skip
            self.assertIn(f"--tag {tag}", joined)
        self.assertIn("--param fixture_bead_fraction=0.5", joined)
        self.assertIn("--metric fixture_pour_success=1", joined)
        self.assertIn("--metric gpu_hours=0.0172", joined)
        self.assertIn("--artifact /checkpoints/isaaclab/pour/check_seed0_traces.npz", joined)
        self.assertIn(
            "--artifact /checkpoints/isaaclab/pour/start_states/0123456789abcdef.json", joined
        )
        self.assertEqual(argv[argv.index("--status") + 1], "passed")
        with self.assertRaises(pour_track.LogError):
            pour_track.read_log("POUR_CHECK_FAIL: x")
        with self.assertRaises(pour_track.LogError):
            pour_track.read_log("POUR_CHECK_TRACKING: {}")  # not a wrapper log
        del tracking["params"]["fixture_bead_fraction"]
        with self.assertRaises(pour_track.LogError):
            pour_track.track_argv(dict(run, tracking=tracking))
        with self.assertRaises(pour_track.LogError):
            pour_track.track_argv(dict(run, seed=1))


@unittest.skipUnless(HAVE_TORCH, "torch not installed (runs in the image)")
class TorchParity(unittest.TestCase):
    def test_success_function(self):
        pos = np.stack([beads_at(14, 14), beads_at(7, 14), beads_at(6, 14)])
        bowl, quat = np.stack([BOWL] * 3), np.stack([IDENT] * 3)
        speed = np.zeros((3, P.max_beads))
        speed[0, :2] = 1.0
        want = pour_lab.bead_count(pour_lab.beads_in_bowl(pos, bowl, quat, P, speed), 14)
        got = pour_lab.bead_count(
            pour_lab.beads_in_bowl(
                torch.tensor(pos), torch.tensor(bowl), torch.tensor(quat), P, torch.tensor(speed)
            ),
            14,
        )
        self.assertEqual(got.tolist(), want.tolist())
        self.assertEqual(got.tolist(), [12, 7, 6])
        self.assertEqual(pour_lab.pour_success(got, 14, 0.5).tolist(), [True, True, False])
        with self.assertRaises(pour_lab.PourConfigError):
            pour_lab.pour_success(got, 14, None)

    def test_post_conditions(self):
        s = held_state()
        s["obj_pos"][2, 0] += 0.05
        s["obj_quat"][1] = primitives.quat_from_rotvec(np.array([0.0, 1.0, 0.0]))
        refs = {"tilt": {"ref_quat": np.tile(IDENT, (3, 1))}}
        want = postcond.evaluate(s, PostConditions.PLAN, refs)
        ts = {k: torch.tensor(v) for k, v in s.items()}
        got = postcond.evaluate(
            ts, PostConditions.PLAN, {"tilt": {"ref_quat": torch.tensor(refs["tilt"]["ref_quat"])}}
        )
        for prim in want:
            self.assertEqual(got[prim].tolist(), want[prim].tolist())


@unittest.skipUnless(HAVE_ISAACLAB, "Isaac Lab not installed (runs in the image)")
class EnvConfig(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import pour_env

        cls.pe = pour_env

    def test_no_bead_fraction_no_env(self):
        with self.assertRaises(Exception) as ctx:
            self.pe.PourEnvCfg().validate()
        self.assertIn("success_bead_fraction", str(ctx.exception))
        for bad in (None, MISSING, 0.0, 1.5):
            with self.assertRaises(pour_lab.PourConfigError):
                self.pe.make_env_cfg(success_bead_fraction=bad, seed=0)
        with self.assertRaises(TypeError):
            self.pe.make_env_cfg(seed=0)  # no default
        with self.assertRaises(TypeError):
            self.pe.make_env_cfg(success_bead_fraction=0.5)  # the seed is explicit too
        with self.assertRaises(splits.SplitLeakError):
            self.pe.make_env_cfg(
                success_bead_fraction=0.5, seed=splits.seed_for("test_compound", 0)
            )

    def test_scene_of_the_variant(self):
        cfg = self.pe.make_env_cfg(
            success_bead_fraction=0.5,
            seed=7,
            start_state_id="0123456789abcdef",
            start_state_dir="/x",
        )
        cfg.validate()
        self.assertEqual(
            (cfg.seed, cfg.start_state_id, cfg.start_state_dir, cfg.start_split),
            (7, "0123456789abcdef", "/x", "none"),
        )
        self.assertEqual(cfg.scene.num_envs, 1)  # evaluation runs at batch 1
        self.assertEqual(len(cfg.scene.beads.rigid_objects), P.max_beads)
        bead = cfg.scene.beads.rigid_objects[self.pe.bead_name(0)]
        self.assertEqual(bead.spawn.radius, P.bead_radius)
        cup, bowl = cfg.scene.cup.spawn, cfg.scene.bowl.spawn
        self.assertEqual(str(cup.func), "pour_mdp:spawn_vessel")
        self.assertEqual(
            (cup.sides, cup.inner_radius, cup.height, cup.spout_angle),
            (P.cup_sides, P.cup_inner_radius, P.cup_height, P.cup_spout_angle),
        )
        self.assertEqual(
            (bowl.sides, bowl.inner_radius, bowl.spout_angle),
            (P.bowl_sides, P.bowl_inner_radius, 0.0),
        )
        self.assertTrue(bowl.rigid_props.kinematic_enabled)
        self.assertFalse(cup.rigid_props.kinematic_enabled)
        self.assertEqual(cfg.episode_length_s, P.episode_s)
        self.assertEqual((cfg.sim.dt, cfg.decimation), (0.01, 2))
        self.assertEqual(str(cfg.events.restore_start.func), "pour_mdp:reset_to_start_state")
        self.assertEqual(
            [k for k in vars(cfg.rewards) if not k.startswith("_")], []
        )  # nothing is trained here

    def test_action_is_the_task_space_action_of_the_primitive_envs(self):
        cfg = self.pe.make_env_cfg(success_bead_fraction=0.5, seed=0)
        arm = cfg.actions.arm_action
        self.assertEqual(str(arm.class_type), "primitive_mdp:TcpDeltaPoseAction")
        self.assertTrue(arm.controller.use_relative_mode)
        self.assertEqual(tuple(arm.scale), lab.ARM_ACTION_SCALE)
        self.assertEqual(tuple(arm.body_offset.pos), lab.TCP_OFFSET)
        self.assertEqual(
            str(cfg.actions.gripper_action.class_type), "primitive_mdp:GripperCommandAction"
        )
        joints = cfg.scene.robot.init_state.joint_pos
        self.assertEqual(joints["panda_joint6"], lab.HOLD_JOINT_POS[5])

    def test_variant_rebuilds_the_scene(self):
        small = replace(
            P, name="test_small", max_beads=12, num_beads_range=(10, 12), bowl_inner_radius=0.05
        )
        pour_lab.VARIANTS["test_small"] = small
        try:
            cfg = self.pe.make_env_cfg(success_bead_fraction=0.5, seed=0, variant="test_small")
            self.assertEqual(cfg.variant, "test_small")
            self.assertEqual(len(cfg.scene.beads.rigid_objects), 12)
            self.assertEqual(cfg.scene.bowl.spawn.inner_radius, 0.05)
        finally:
            del pour_lab.VARIANTS["test_small"]

    def test_gym_id_has_no_rl_agent(self):
        import gymnasium as gym

        spec = gym.registry[pour_lab.TASK]
        self.assertEqual(pour_lab.TASK, "Isaac-Synergy-Pour-Franka-v0")
        self.assertEqual(list(spec.kwargs), ["env_cfg_entry_point"])


@unittest.skipUnless(HAVE_ISAACLAB and HAVE_TORCH, "needs Isaac Lab + torch (runs in the image)")
class ScriptedControllerOnTheHeldTarget(unittest.TestCase):
    """`pour_mdp.tcp_action` (pour and wipe checks) through the real `TcpDeltaPoseAction` and
    Isaac Lab's own controller, on an arm that covers 30 % of the way to its target per step."""

    ORIGIN = np.array([2.5, -5.0, 0.0])

    def setUp(self):
        import types

        import pour_mdp
        from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
        from primitive_mdp import TcpDeltaPoseAction

        self.mdp = pour_mdp
        term = TcpDeltaPoseAction.__new__(TcpDeltaPoseAction)  # no simulator behind it
        term._raw_actions, term._processed_actions = torch.zeros(1, 6), torch.zeros(1, 6)
        term._scale = torch.tensor(lab.ARM_ACTION_SCALE)
        term._max_delta = torch.tensor(lab.ARM_MAX_DELTA).expand(1, 6)
        cfg = DifferentialIKControllerCfg(
            command_type="pose", use_relative_mode=True, ik_method="dls"
        )
        term._ik_controller = DifferentialIKController(cfg, 1, "cpu")
        term._init_hold(1, "cpu")
        self.pos, self.quat = np.array([0.45, 0.0, 0.30]), np.array(TCP_DOWN)

        def f32(x):
            return torch.tensor(x, dtype=torch.float32)[None]

        term._fresh_frame_pose = lambda: (f32(self.pos), f32(self.quat))
        self.term, data = term, types.SimpleNamespace()
        self.env = types.SimpleNamespace(
            num_envs=1,
            device="cpu",
            action_manager=types.SimpleNamespace(get_term=lambda name: term),
            scene=types.SimpleNamespace(env_origins=f32(self.ORIGIN)),
        )
        scene = {"ee_frame": types.SimpleNamespace(data=data)}
        self.env.scene = type("Scene", (dict,), {"env_origins": f32(self.ORIGIN)})(scene)

        def measure():
            data.target_pos_w = f32(self.pos + self.ORIGIN)[:, None]
            data.target_quat_w = f32(self.quat)[:, None]

        self.measure = measure

    def step(self, goal_pos, goal_quat):
        self.measure()
        action = self.mdp.tcp_action(
            self.env,
            torch.tensor(goal_pos, dtype=torch.float32)[None],
            torch.tensor(goal_quat, dtype=torch.float32)[None],
            lab.SCRIPT_MAX_DPOS,
            lab.SCRIPT_MAX_DROT,
        )
        self.assertEqual(float(action[0, 6]), 1.0)
        self.term.process_actions(action[:, :6])
        held = self.term.hold_state()
        target, turn = held["pos"][0].double().numpy(), held["quat"][0].double().numpy()
        left = primitives.quat_mul(turn, self.quat * np.array([-1.0, -1.0, -1.0, 1.0]))
        left = left if left[3] >= 0 else -left
        angle = 2 * math.atan2(np.linalg.norm(left[:3]), left[3])
        rotvec = left[:3] / max(np.linalg.norm(left[:3]), 1e-12) * angle
        self.pos = self.pos + 0.3 * (target - self.pos)
        self.quat = primitives.quat_mul(primitives.quat_from_rotvec(0.3 * rotvec), self.quat)
        return target

    def test_it_reaches_the_goal_without_overshoot(self):
        start_pos = self.pos.copy()
        goal = start_pos + np.array([0.02, 0.0, -0.04])
        goal_quat = primitives.quat_mul(
            primitives.quat_from_rotvec(np.array([0.0, 0.2, 0.0])), np.array(TCP_DOWN)
        )
        lowest, furthest = 1.0, -1.0
        for _ in range(200):
            target = self.step(goal, goal_quat)
            lowest, furthest = min(lowest, self.pos[2]), max(furthest, self.pos[0])
            # the held target never winds up past the goal
            self.assertGreater(target[2], goal[2] - 1e-4)
        self.assertGreater(lowest, goal[2] - 1e-4)  # a press 1 mm too deep is newtons
        self.assertLess(furthest, goal[0] + 1e-4)
        np.testing.assert_allclose(self.pos, goal, atol=1e-4)
        self.assertGreater(abs(float(self.quat @ goal_quat)), 1 - 1e-6)

    def test_a_step_is_the_measured_pose_plus_the_capped_error(self):
        far = self.pos + np.array([0.30, 0.0, 0.0])
        self.step(far, TCP_DOWN)
        for _ in range(5):
            measured = self.pos.copy()
            target = self.step(far, TCP_DOWN)
            np.testing.assert_allclose(target - measured, [lab.SCRIPT_MAX_DPOS, 0, 0], atol=1e-5)


if __name__ == "__main__":
    if REQUIRE_ISAACLAB and not (HAVE_ISAACLAB and HAVE_TORCH):
        print("pour offline: FAIL — --require-isaaclab but isaaclab / torch is not importable")
        sys.exit(1)
    result = unittest.main(verbosity=0, exit=False).result
    failed = len(result.failures) + len(result.errors)
    for case, _ in result.failures + result.errors:
        print(f"  FAIL {case.id()}")
    skipped = len(result.skipped)
    print(
        f"pour offline: {failed} failed, {result.testsRun - failed - skipped} passed, {skipped} skipped"
        + ("" if HAVE_ISAACLAB else " (Isaac Lab + torch half needs the image)")
    )
    sys.exit(1 if failed else 0)
