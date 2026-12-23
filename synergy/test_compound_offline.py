"""Offline (no GPU, no Kit) checks of the T7 generator family, held starts and compound evaluator.

    python3 synergy/test_compound_offline.py                          # host
    isaaclab.sh -p /opt/brainstack-tree/synergy/test_compound_offline.py --require-pyarrow
                                          # in brainstack-isaaclab on the TREE (synergy/, isaac/,
                                          # isaaclab/): adds the dataset half of the runner

The simulator is ``fake_sim.FakeStampScene``: it exercises the code paths and says nothing about
Isaac Lab physics. Needs ``isaaclab/`` beside ``synergy/`` (the Kit-free ``stamp_lab``).
"""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "isaaclab"))
import stamp_lab  # noqa: E402

from synergy import compound_eval as ce  # noqa: E402
from synergy import (  # noqa: E402
    compound_run,
    failures,
    fake_sim,
    franka_adapter,
    generator,
    held_tool,
    primitives,
    schema,
    splits,
    start_states,
    stats,
)

REQUIRE_PYARROW = "--require-pyarrow" in sys.argv
if REQUIRE_PYARROW:
    sys.argv.remove("--require-pyarrow")
try:
    import pyarrow  # noqa: F401

    HAVE_PYARROW = True
except ImportError:
    HAVE_PYARROW = False
try:
    import torch
except ImportError:
    torch = None

HELD = splits.load_compound_split()["held_out_pairs"]
PARAMS = stamp_lab.variant()
PROVENANCE = {"git_commit": "fixture", "device": "fake", "policy": "scripted"}
WRAPPER = REPO / "scripts" / "synergy_compound.sh"
POLICY_WRAPPER = REPO / "scripts" / "synergy_policy.sh"


def held_start(seed: int = 0, **edit) -> start_states.HeldStartState:
    """What the scene makes, without a simulator: the seed's draw, the stamp at a fixed TCP."""
    ep = stamp_lab.draw_episode(seed, PARAMS)
    readback = {
        "joint_pos": [*ep.joint_pos, 0.0241, 0.0241],
        "gripper_target": 0.0,
        "gripper_closed": True,
        "object_pos": [0.49, 0.01, 0.20],
        "object_quat": list(stamp_lab.TOOL_DOWN),
        "object_mass": ep.mass,
        "object_inertia": [1e-4, 0, 0, 0, 1e-4, 0, 0, 0, 5e-5],
        "object_friction": np.full((5, 2), PARAMS.friction),
    }
    fields = stamp_lab.held_fields(ep, PARAMS)
    readback.update(edit)
    settled = {k: readback[k] for k in ("object_pos", "object_quat")}
    settled["gripper_width"] = sum(readback["joint_pos"][7:])
    return start_states.make_held_start(seed=seed, readback=readback, settled=settled, **fields)


def readback_of(s) -> dict:
    return {**{k: getattr(s, k) for k in start_states.HELD_KEYS}, "velocity": np.zeros(15)}


class FakeStampSim(fake_sim.FakeStampScene):
    """The scene's `make_start_state` on the fake."""

    bad_seeds = ()

    def make_start_state(self, seed):
        return held_start(seed)

    def restore(self, s):
        if s.seed in self.bad_seeds:
            raise start_states.InvalidHeldStart(f"{s.id}: not held")
        return super().restore(s)


class Family(unittest.TestCase):
    def test_offered_for_train_and_val_only(self):
        pool = generator.COMPOUND_FAMILIES
        for split in splits.SPLITS:
            want = ["rock_stamp"] if split in ("train", "val") else []
            self.assertEqual(generator.families_for(split, HELD, pool), want, split)
            self.assertNotIn("rock_stamp", generator.families_for(split, HELD))
        self.assertNotIn("rock_stamp", generator.ALL_FAMILIES)
        for split in ("calib", "test_id", "test_shift", "test_compound"):
            with self.assertRaises(ValueError):
                generator.episode_specs(split, 1, HELD, pool=pool)
            with self.assertRaises(splits.SplitLeakError):
                generator.check_family_split("rock_stamp", split)

    def test_press_tilt_is_the_only_coactive_pair_and_not_held_out(self):
        self.assertEqual(generator.family_pairs("rock_stamp"), {("press", "tilt")})
        self.assertNotIn(("press", "tilt"), HELD)
        stages = generator.family_spec("rock_stamp")["stages"]
        for split in ("train", "val"):
            splits.check_episode_split(split, stages, HELD)
        with self.assertRaises(splits.SplitLeakError):  # were it held out, the rule would bite
            splits.check_episode_split("train", stages, {("press", "tilt")})
        self.assertEqual(
            generator.families_for("train", {("press", "tilt")}, generator.COMPOUND_FAMILIES), []
        )

    def test_plan_takes_the_saved_task(self):
        s = held_start(7)
        plan = generator.make_plan("rock_stamp", 7, s)
        self.assertEqual([st.active for st in plan.stages], [("press",), ("press", "tilt")])
        self.assertEqual(plan.stages[1].params, s.task)
        for seed, start in ((8, s), (7, object.__new__(start_states.StartState))):
            with self.assertRaises((ValueError, AttributeError)):
                generator.make_plan("rock_stamp", seed, start)
        with self.assertRaises(ValueError):
            generator.make_plan("rock_stamp", 7, replace(s, scene="cube"))

    def test_episodes_are_labelled_and_complete(self):
        for k in range(6):
            s = held_start(k)
            r = generator.run_episode(FakeStampSim(), s, s.id, "rock_stamp")
            schema.validate_episode_arrays(r.data)
            schema.validate_meta(r.meta)
            self.assertTrue(r.meta["task_done"], k)
            active = {tuple(sorted(a)) for a in schema.active_sets_of(r.data["active_primitives"])}
            self.assertEqual(active - {()}, {("press",), ("press", "tilt")})
            json.dumps(r.meta)

    def test_the_expert_does_not_follow_a_stamp_that_turns_in_the_hand(self):
        s0 = held_start(0)
        sim = FakeStampSim()
        s, _ = sim.restore(s0)
        goals = []
        for slip in (0.0, 0.3):
            e = held_tool.HeldToolExpert(s0.tool, 0.02)
            e.start_stage(generator.make_plan("rock_stamp", 0, s0).stages[0], s)
            e.act(s)
            turn = primitives.quat_from_rotvec(np.array([0.0, slip, 0.0]))
            slipped = replace(s, obj_quat=primitives.quat_mul(turn, s.obj_quat))
            e.act(slipped)
            goals.append(e.goal_pos)
        np.testing.assert_allclose(goals[0], goals[1], atol=1e-12)

    def test_contact_loss_fires(self):
        s = held_start(3)
        r = generator.run_episode(FakeStampSim(), s, s.id, "rock_stamp", "contact_loss_press")
        k = r.meta["failure_step"]
        self.assertGreaterEqual(k, 0)
        self.assertTrue(r.data["failure_injected"].any())
        # it breaks a contact (D50): the stamp pressed on the surface on the row it fires
        load = r.data["observation.state"][:, schema.STATE_NAMES.index("contact_force.z")]
        self.assertGreater(load[k], failures.CONTACT_MIN_N)
        self.assertEqual(
            r.meta["failure"]["anchor_step"], int(np.argmax(load >= failures.CONTACT_MIN_N))
        )
        self.assertLess(load[k : k + 12].min(), failures.CONTACT_MIN_N)


class HeldStarts(unittest.TestCase):
    def test_round_trip_keeps_every_quantity(self):
        s = held_start(5)
        with tempfile.TemporaryDirectory() as d:
            store = start_states.HeldStartStore(d)
            sid = store.save(s)
            self.assertEqual(store.load(sid), s)
            store.path(sid).write_text(s.to_json().replace('"seed":5', '"seed":6'))
            with self.assertRaises(RuntimeError):
                store.load(sid)
        self.assertEqual(s.split, "train")
        self.assertEqual(held_start(1_000_005).split, "val")
        self.assertEqual(s.dr["object_mass"], s.object_mass)

    def test_every_quantity_is_checked(self):
        s = held_start(5)
        self.assertEqual(max(start_states.assert_held_restored(s, readback_of(s)).values()), 0.0)
        flipped = {**readback_of(s), "object_quat": -np.array(s.object_quat)}
        start_states.assert_held_restored(s, flipped)  # q and -q are one rotation
        for key, tol in start_states.HELD_RESTORE_TOL.items():
            scale = max(map(abs, s.object_inertia)) if key == "object_inertia" else 1.0
            for bad in (max(2 * tol, 0.5 if key == "gripper_closed" else 0) * scale, float("nan")):
                rb = readback_of(s)
                value = np.array(rb[key], dtype=float).ravel()
                value[-1] += bad
                rb[key] = value if np.ndim(getattr(s, key, value)) else value[0]
                with self.assertRaises(RuntimeError, msg=f"{key} {bad}"):
                    start_states.assert_held_restored(s, rb)
        rb = readback_of(s)
        del rb["object_mass"]
        with self.assertRaises(KeyError):
            start_states.assert_held_restored(s, rb)

    def test_a_state_that_settles_elsewhere_is_an_error(self):
        s = held_start(5)
        start_states.assert_held_settled(s, s.settled)
        moved = {**s.settled, "object_pos": [0.49, 0.0106, 0.20]}
        with self.assertRaises(RuntimeError):
            start_states.assert_held_settled(s, moved)
        with self.assertRaises(RuntimeError):  # ... and it stops the episode
            FakeStampSim().restore(replace(s, settled=moved))
        with tempfile.TemporaryDirectory() as d, self.assertRaises(ValueError):
            start_states.HeldStartStore(d).save(replace(s, settled=None))

    def test_a_settled_pose_that_is_not_a_number_is_refused(self):
        """Proposed by t_52ecb418 (D60, mutant S1)."""
        s = held_start(0)
        good = {
            "object_pos": list(s.object_pos),
            "object_quat": list(s.object_quat),
            "gripper_width": 0.02,
        }
        s = replace(s, settled=good)
        start_states.assert_held_settled(s, good)
        nan = float("nan")
        for bad in ({"object_pos": [nan] * 3}, {"object_quat": [nan] * 4}, {"gripper_width": nan}):
            with self.assertRaises(start_states.SettledElsewhere):
                start_states.assert_held_settled(s, {**good, **bad})

    def test_mixed_friction_is_refused(self):
        with self.assertRaises(ValueError):
            held_start(0, object_friction=[[1.0, 1.0], [1.0, 0.9]])

    def test_settled_spread(self):
        one = {"object_pos": [0, 0, 0], "object_quat": [1, 0, 0, 0], "gripper_width": 0.048}
        a = math.radians(0.3) / 2
        turned = {**one, "object_quat": [math.cos(a), math.sin(a), 0, 0]}
        same = start_states.settled_spread([one, {**one, "object_quat": [-1, 0, 0, 0]}])
        self.assertEqual(start_states.settled_problems(same), [])
        spread = start_states.settled_spread([one, one, turned])
        self.assertAlmostEqual(spread["object_rot_deg"], 0.3, places=6)
        self.assertEqual(len(start_states.settled_problems(spread)), 1)
        moved = {**one, "object_pos": [0, 0, 3e-4], "gripper_width": 0.0482}
        self.assertEqual(
            len(start_states.settled_problems(start_states.settled_spread([one, moved]))), 2
        )
        with self.assertRaises(ValueError):
            start_states.settled_spread([one])

    def test_the_scene_refuses_a_foreign_state(self):
        s = held_start(0)
        stamp_lab.check_held_start(s, PARAMS)
        other = next(v for k, v in stamp_lab.VARIANTS.items() if k != PARAMS.name)
        for bad in (replace(s, scene="cube"), replace(s, fingerprint="x"), replace(s, split="val"),
                    replace(s, seed=2_000_000, split="calib")):  # fmt: skip
            with self.assertRaises(stamp_lab.StampConfigError):
                stamp_lab.check_held_start(bad, PARAMS)
        with self.assertRaises(stamp_lab.StampConfigError):
            stamp_lab.check_held_start(s, other)


class AdapterRestore(unittest.TestCase):
    """``FrankaStampAdapter.restore`` without Kit: the scene's calls are stubs."""

    def adapter(self, start, settles_at):
        calls = []
        a = object.__new__(franka_adapter.FrankaStampAdapter)
        a.u, a.lab, a.restore_log = None, stamp_lab, []
        a.mdp = SimpleNamespace(
            set_start_states=lambda env, states: None,
            clean_reset=lambda env, first: calls.append(first),
            read_back=lambda env: readback_of(start),
        )
        a._step_env = lambda action: None
        a._in_hand = lambda pos: np.zeros(3)
        state = FakeStampSim().restore(replace(start, settled=None))[0]
        a.observe = lambda: replace(state, obj_pos=np.array(settles_at(len(calls))))
        return a, calls

    def test_a_restore_that_misses_is_repeated_from_the_other_finger(self):
        s = held_start(0)
        other = np.add(s.object_pos, [0, 6e-4, 0])
        a, calls = self.adapter(s, lambda n: other if n < 2 else s.object_pos)
        out, _ = a.restore(s)
        self.assertEqual((calls, a.restore_log[0]["tries"]), ([1.0, -1.0], 2))
        np.testing.assert_array_equal(out.obj_pos, s.object_pos)
        a, calls = self.adapter(s, lambda n: s.object_pos)
        a.restore(s)
        self.assertEqual((calls, a.restore_log[0]["tries"]), ([1.0], 1))

    def test_it_gives_up_loudly(self):
        s = held_start(0)
        a, calls = self.adapter(s, lambda n: np.add(s.object_pos, [0, 6e-4, 0]))
        with self.assertRaises(start_states.SettledElsewhere):
            a.restore(s)
        self.assertEqual((calls, a.restore_log), (list(stamp_lab.RESTORE_FIRST_FINGER), []))

    def test_every_try_resets_with_another_offset(self):
        offsets = stamp_lab.RESTORE_FIRST_FINGER
        self.assertEqual(offsets[:2], (1.0, -1.0))  # D47's two tries first (D58)
        self.assertEqual((len(set(offsets)), stamp_lab.RESTORE_TRIES), (len(offsets), len(offsets)))
        s = held_start(0)
        other = np.add(s.object_pos, [0, 6e-4, 0])
        for n in range(1, len(offsets) + 1):
            a, calls = self.adapter(s, lambda k, n=n: other if k < n else s.object_pos)
            a.restore(s)
            self.assertEqual(calls, list(offsets[:n]))
            self.assertEqual(
                (a.restore_log[0]["tries"], a.restore_log[0]["first_finger"]), (n, offsets[n - 1])
            )

    def test_a_wrong_read_back_stops_the_restore(self):
        s = held_start(0)
        a, calls = self.adapter(s, lambda n: s.object_pos)
        off = {**readback_of(s), "object_mass": s.object_mass + 0.01}
        a.mdp.read_back = lambda env: off
        with self.assertRaisesRegex(RuntimeError, "not restored.*object_mass"):
            a.restore(s)
        self.assertEqual((len(calls), a.restore_log), (1, []))

    def test_a_dropped_stamp_is_not_a_start(self):
        s = held_start(0)
        a, calls = self.adapter(s, lambda n: np.add(s.object_pos, [0, 0, -0.1]))
        with self.assertRaises(start_states.InvalidHeldStart):
            a.restore(s)
        self.assertEqual(len(calls), 1)

    def test_the_saved_start_is_set_then_held_still_with_a_closed_hand(self):
        s = held_start(0)
        a, calls = self.adapter(s, lambda n: s.object_pos)
        order, steps = [], []
        a.mdp.set_start_states = lambda env, states: order.append(("set", [x.id for x in states]))
        a.mdp.clean_reset = lambda env, first: order.append(("reset", first))
        a._step_env = lambda action: steps.append(np.array(action))
        a.restore(s)
        self.assertEqual(order, [("set", [s.id]), ("reset", 1.0)])
        self.assertEqual(len(steps), stamp_lab.SETTLE_STEPS)
        np.testing.assert_array_equal(steps, [[0, 0, 0, 0, 0, 0, 1]] * stamp_lab.SETTLE_STEPS)

    def test_a_stamp_already_pressing_on_the_surface_is_no_start(self):
        s = held_start(0)
        a, _ = self.adapter(s, lambda n: s.object_pos)
        state = a.observe()
        self.assertEqual(state.press_force, 0.0)
        a.observe = lambda: replace(state, press_force=0.5)
        with self.assertRaises(start_states.InvalidHeldStart):
            a.restore(s)
        self.assertEqual(a.restore_log, [])

    def test_a_stamp_that_moved_in_the_hand_is_no_start(self):
        s = held_start(0)
        for moved, refused in (
            (stamp_lab.HELD_DRIFT_MAX + 1e-4, True),
            (stamp_lab.HELD_DRIFT_MAX - 1e-4, False),
        ):
            a, _ = self.adapter(s, lambda n: s.object_pos)
            seen = iter([np.zeros(3), np.array([0, 0, moved])])
            a._in_hand = lambda pos, seen=seen: next(seen)
            if refused:
                with self.assertRaises(start_states.InvalidHeldStart):
                    a.restore(s)
                self.assertEqual(a.restore_log, [])
            else:
                a.restore(s)
                self.assertAlmostEqual(a.restore_log[0]["in_hand_drift_m"], moved)


class Evaluator(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = start_states.HeldStartStore(self.root / "starts")
        self.ids = [self.store.save(held_start(k)) for k in range(4)]

    def evaluate(self, ids=None, arms=None, split="train", **kw):
        arms = arms or dict.fromkeys(compound_run.SCRIPTED_ARMS, compound_run.scripted_policy)
        kw = {"provenance": PROVENANCE, **kw}
        return ce.evaluate(FakeStampSim(), self.store, ids or self.ids, arms, split, **kw)

    def test_fixture_run_to_rows_to_paired_statistics(self):
        path = ce.write_rows(self.root / "rows.jsonl", self.evaluate())
        rows = ce.read_rows(path)
        self.assertEqual(len(rows), 16)
        c = ce.counts(rows)
        self.assertEqual(
            [c[a]["successes"] for a in compound_run.SCRIPTED_ARMS],
            [4, c["sequencing"]["successes"], 0, 0],
        )
        self.assertEqual(ce.evaluate_demo(rows), [])
        p = ce.paired_outcomes(rows, "scripted", "press_only")
        self.assertEqual(list(p.start_state_ids), self.ids)
        out = stats.effect_size(p.a, p.b)
        self.assertEqual(float(np.mean(p.a - p.b)), 1.0)
        self.assertTrue(out)
        with self.assertRaises(FileExistsError):
            ce.write_rows(path, rows)

    def test_calib_and_test_splits_are_refused(self):
        rows = self.evaluate(arms={"scripted": compound_run.scripted_policy})
        for split in ("calib", "test_id", "test_shift", "test_compound"):
            with self.assertRaises(splits.SplitLeakError):
                self.evaluate(split=split)
            seed = splits.seed_for(split, 0)
            with self.assertRaises(splits.SplitLeakError):  # a forged row
                ce.check_rows([{**rows[0], "split": split, "seed": seed}])
            with self.assertRaises((splits.SplitLeakError, ValueError)):  # its seed betrays it
                ce.check_rows([{**rows[0], "seed": seed}])
            # a saved state of that split, offered under an allowed name
            sid = self.store.save(replace(held_start(0), seed=seed, split=split))
            with self.assertRaises((splits.SplitLeakError, ValueError)):
                self.evaluate(ids=[sid])
        with self.assertRaises(
            (splits.SplitLeakError, ValueError)
        ):  # a train state is not a val state
            self.evaluate(split="val")

    def test_a_foreign_seed_under_an_allowed_name_never_reaches_the_scene(self):
        restored = []

        class Scene(FakeStampSim):
            def restore(self, s):
                restored.append(s.seed)
                return super().restore(s)

        arms = {"scripted": compound_run.scripted_policy}
        for split in ("calib", "test_id", "test_shift", "test_compound", "val"):
            # the state still says train: only its seed betrays it
            sid = self.store.save(replace(held_start(0), seed=splits.seed_for(split, 0)))
            self.assertEqual(self.store.load(sid).split, "train")
            with self.assertRaises((splits.SplitLeakError, ValueError), msg=split):
                ce.evaluate(Scene(), self.store, [sid], arms, "train", provenance=PROVENANCE)
        self.assertEqual(restored, [])

    def test_held_out_pair_stops_every_compound_arm(self):
        with self.assertRaises(splits.SplitLeakError):
            self.evaluate(held_out_pairs={("press", "tilt")})
        for arm in ce.ARMS:
            self.assertTrue(splits.coactive_pairs(ce.check_arm(arm, HELD)) <= {("press", "tilt")})

    def test_scripted_expert_is_never_an_operator(self):
        for arm in ce.OPERATORS:
            with self.assertRaises(ValueError):
                self.evaluate(arms={arm: compound_run.scripted_policy})

    def test_a_held_frame_policy_is_not_converted(self):
        seen = []

        class Scene(FakeStampSim):
            def contract_action(self, a):
                seen.append(1)
                return a

        class Still:
            kind, action_frame = "fixture", "held"

            def start_stage(self, stage, s):
                pass

            def act(self, s):
                return np.array([0, 0, 0, 0, 0, 0, 1.0])

        s = held_start(0)
        row = ce.run_arm(Scene(), s, "F2", Still())
        self.assertEqual((seen, row["approach_done"], row["success"]), ([], 0, 0))
        self.assertEqual((row["steps"], row["tilt_error_deg"]), (ce.APPROACH_STEPS, None))
        ce.run_arm(Scene(), s, "scripted", compound_run.scripted_policy(s, 0.02))
        self.assertTrue(seen)
        Still.action_frame = "world"
        with self.assertRaises(ValueError):
            ce.run_arm(Scene(), s, "F2", Still())

    def test_the_last_step_decides(self):
        class LetsGo(held_tool.HeldToolExpert):
            n = 0

            def act(self, s):
                self.n += "tilt" in self.params
                a = super().act(s)
                a[6] = float(self.n < ce.PHASE_STEPS)
                return a

        s = held_start(0)
        row = ce.run_arm(FakeStampSim(), s, "scripted", LetsGo(s.tool, 0.02))
        self.assertEqual((row["ever"], row["success"], row["held_at_end"]), (1, 0, 0))

    def test_pairing_refuses_what_does_not_match(self):
        rows = self.evaluate()
        bad = {
            "a start state only one arm has": [r for r in rows if r is not rows[0]],
            "two code versions": [{**r, "git_commit": r["arm"]} for r in rows],
            "two devices": [{**rows[0], "device": "cpu"}, *rows[1:]],
            "a duplicate": [*rows, rows[0]],
        }
        for why, broken in bad.items():
            with self.assertRaises(ValueError, msg=why):
                ce.paired_outcomes(broken, "scripted", "tilt_only")
        for key in (*ce.ROW_KEYS, *ce.PROVENANCE_KEYS):
            with self.assertRaises(ValueError, msg=key):
                ce.check_rows([{k: v for k, v in rows[0].items() if k != key}])
        with self.assertRaises(ValueError):
            ce.paired_outcomes(rows, "scripted", "scripted")
        shuffled = ce.paired_outcomes(rows[::-1], "scripted", "tilt_only")
        self.assertEqual(shuffled.start_state_ids, tuple(self.ids))

    def refusing(self, at: dict, error=start_states.SettledElsewhere):
        """A scene that refuses the restore number `at[seed]` (from 1) of a start."""

        class Sim(FakeStampSim):
            seen: dict = {}

            def restore(self, s):
                self.seen[s.seed] = self.seen.get(s.seed, 0) + 1
                if at.get(s.seed) == self.seen[s.seed]:
                    raise error(s.id)
                return super().restore(s)

        return Sim()

    def test_a_refused_start_is_dropped_for_every_arm(self):
        ids = self.ids + [self.store.save(held_start(k)) for k in range(4, 20)]
        arms = dict.fromkeys(("scripted", "press_only", "tilt_only"), compound_run.scripted_policy)
        full = ce.evaluate(FakeStampSim(), self.store, ids, arms, "train", PROVENANCE)
        self.assertEqual((ce.max_dropped(19), ce.max_dropped(20), ce.max_dropped(200)), (0, 1, 10))
        for nth, error in ((1, start_states.SettledElsewhere), (3, start_states.InvalidHeldStart)):
            dropped, shown = [], []
            sim = self.refusing({7: nth}, error)
            rows = ce.evaluate(sim, self.store, ids, arms, "train", PROVENANCE,
                               dropped=dropped, log=shown.append)  # fmt: skip
            # the start is gone for every arm, the others are what they are without the refusal
            self.assertEqual(rows, [r for r in full if r["start_state_id"] != ids[7]])
            self.assertEqual(shown, rows)
            self.assertEqual(sim.seen[7], nth)  # no arm after the refusal
            self.assertEqual(len(dropped), 1)
            d = dropped[0]
            self.assertEqual(
                (d["start_state_id"], d["seed"], d["arm"], d["rows_removed"], d["split"]),
                (ids[7], 7, list(arms)[nth - 1], nth - 1, "train"),
            )
            self.assertIn(error.__name__, d["reason"])
            json.dumps(dropped)
            p = ce.paired_outcomes(ce.check_rows(rows), "scripted", "press_only")
            self.assertEqual(list(p.start_state_ids), [i for i in ids if i != ids[7]])

    def test_without_the_list_or_above_the_cap_a_refusal_stops_the_run(self):
        ids = self.ids + [self.store.save(held_start(k)) for k in range(4, 20)]
        arms = {"scripted": compound_run.scripted_policy}
        with self.assertRaises(start_states.SettledElsewhere):
            ce.evaluate(self.refusing({7: 1}), self.store, ids, arms, "train", PROVENANCE)
        dropped = []
        with self.assertRaises(ce.TooManyDropped):  # 2 of 20 is more than 5 %
            ce.evaluate(self.refusing({7: 1, 9: 1}), self.store, ids, arms, "train", PROVENANCE,
                        dropped=dropped)  # fmt: skip
        self.assertEqual([d["seed"] for d in dropped], [7, 9])
        with self.assertRaises(ce.TooManyDropped):  # 1 of 19
            ce.evaluate(self.refusing({7: 1}), self.store, ids[:19], arms, "train", PROVENANCE,
                        dropped=[])  # fmt: skip

        class Broken(FakeStampSim):
            def restore(self, s):
                raise ZeroDivisionError("anything else is not a reason to drop a start")

        dropped = []
        with self.assertRaises(ZeroDivisionError):
            ce.evaluate(Broken(), self.store, ids, arms, "train", PROVENANCE, dropped=dropped)
        self.assertEqual(dropped, [])

    def test_a_failed_read_back_never_drops_a_start(self):
        """`assert_held_restored` raises a plain RuntimeError, the base of the two refusals."""
        self.assertEqual(
            ce.RESTORE_REFUSALS, (start_states.SettledElsewhere, start_states.InvalidHeldStart)
        )

        class Wrong(FakeStampSim):
            def restore(self, s):
                start_states.assert_held_restored(
                    s, {**readback_of(s), "object_mass": s.object_mass * 2}
                )

        ids = self.ids + [self.store.save(held_start(k)) for k in range(4, 20)]
        arms = {"scripted": compound_run.scripted_policy}
        dropped = []
        with self.assertRaises(RuntimeError) as caught:
            ce.evaluate(Wrong(), self.store, ids, arms, "train", PROVENANCE, dropped=dropped)
        self.assertNotIsInstance(caught.exception, (*ce.RESTORE_REFUSALS, ce.TooManyDropped))
        self.assertEqual(dropped, [])

    def test_nothing_after_the_restore_drops_a_start(self):
        """Proposed by t_52ecb418 (D60, mutant E5): a bad action or an aborted episode stops the
        run, even under the cap; it never removes the start."""

        class Bad:
            kind, action_frame = "executor", "held"

            def start_stage(self, stage, state):
                pass

            def act(self, state):
                return np.full(7, np.nan)

        class Aborts(FakeStampSim):
            def step(self, action):
                raise franka_adapter.EpisodeAborted("the env ended the episode")

        ids = self.ids + [self.store.save(held_start(k)) for k in range(4, 20)]
        for sim, make, error in (
            (FakeStampSim(), lambda start, dt: Bad(), ValueError),
            (Aborts(), compound_run.scripted_policy, franka_adapter.EpisodeAborted),
        ):
            dropped, n = [], []

            def once(start, dt, make=make, n=n):  # only the first start fails
                n.append(start)
                return make(start, dt) if len(n) == 1 else compound_run.scripted_policy(start, dt)

            with self.assertRaises(error):
                ce.evaluate(
                    sim, self.store, ids, {"press_only": once}, "train", PROVENANCE, dropped=dropped
                )
            self.assertEqual(dropped, [])

    def test_bad_calls(self):
        for kw in (
            {"provenance": {}},
            {"ids": [self.ids[0]] * 2},
            {"provenance": {**PROVENANCE, "seed": 1}},
        ):
            with self.assertRaises(ValueError):
                self.evaluate(**kw)
        with self.assertRaises(KeyError):
            self.evaluate(arms={"F4": compound_run.scripted_policy})


class Verdicts(unittest.TestCase):
    def log(self, n=ce.MIN_RESTORES, **edit):
        ok = {"start_state_id": "a", "errors": dict.fromkeys(start_states.HELD_RESTORE_TOL, 0.0),
              "settled": {"object_pos": [0, 0, 0], "object_quat": [1, 0, 0, 0], "gripper_width": 0.05}}  # fmt: skip
        return [ok] * (n - 1) + [{**ok, **edit}]

    def test_restores(self):
        def verdict(log, ids=("a",)):
            return ce.evaluate_restores(ce.restore_summary(log), ids)

        self.assertEqual(verdict(self.log()), [])
        self.assertTrue(verdict([]))
        self.assertTrue(verdict([], ()))
        self.assertTrue(verdict(self.log(ce.MIN_RESTORES - 1)))
        self.assertTrue(verdict(self.log(), ("a", "b")))
        zero = dict.fromkeys(start_states.HELD_RESTORE_TOL, 0.0)
        for k in zero:
            for bad in (1.0, float("nan")):
                self.assertTrue(verdict(self.log(errors={**zero, k: bad})), (k, bad))
        settled = {"object_pos": [0, 0, 1e-3], "object_quat": [1, 0, 0, 0], "gripper_width": 0.05}
        self.assertEqual(len(verdict(self.log(settled=settled))), 1)

    def test_demo(self):
        base = {
            **dict.fromkeys(ce.ROW_KEYS, 0),
            **PROVENANCE,
            "split": "train",
            "family": ce.FAMILY,
        }

        def rows(**arms):
            return [{**base, "start_state_id": "a", "arm": a, "success": s, "ever": e}
                    for a, (s, e) in arms.items()]  # fmt: skip

        none = (0, 0)
        self.assertEqual(
            ce.evaluate_demo(rows(scripted=(1, 1), press_only=none, tilt_only=none)), []
        )
        self.assertTrue(ce.evaluate_demo(rows(scripted=none, press_only=none, tilt_only=none)))
        self.assertTrue(ce.evaluate_demo(rows(scripted=(1, 1), press_only=(0, 1), tilt_only=none)))
        self.assertTrue(ce.evaluate_demo(rows(scripted=(1, 1), tilt_only=none)))
        self.assertIn("no episode failed", ce.evaluate_demo(rows(scripted=(1, 1))))


class Runner(unittest.TestCase):
    def test_rejected_starts_are_listed_and_replaced(self):
        sim = FakeStampSim()
        sim.bad_seeds = (1,)
        with tempfile.TemporaryDirectory() as d:
            store = start_states.HeldStartStore(d)
            ids, rejected = compound_run.make_starts(sim, store, "train", 3, log=lambda m: None)
            self.assertEqual([store.load(i).seed for i in ids], [0, 2, 3])
            self.assertEqual([r["seed"] for r in rejected], [1])
            self.assertEqual(len(list(Path(d).glob("*.json"))), 3)
            sim.bad_seeds = range(100)
            self.assertEqual(
                compound_run.make_starts(sim, store, "train", 3, log=lambda m: None)[0], []
            )

    def test_starts_only_saves_and_restores_and_runs_no_arm(self):
        class Sim(FakeStampSim):
            """Seed 1 is never held; seed 3 settles elsewhere from its third restore on."""

            bad_seeds = (splits.seed_for("val", 1),)
            seen: dict = {}

            def step(self, action):
                raise AssertionError("an arm acted")

            def restore(self, s):
                self.seen[s.seed] = self.seen.get(s.seed, 0) + 1
                if s.seed == splits.seed_for("val", 3) and self.seen[s.seed] > 2:
                    raise start_states.SettledElsewhere(s.id)
                return super().restore(s)

        with tempfile.TemporaryDirectory() as d:
            out = compound_run.paths(d, "fixture", "val")
            summary, problems = compound_run.save_starts(
                Sim(), out, "val", 4, 0, log=lambda m: None
            )
            self.assertEqual(problems, [])
            store = start_states.HeldStartStore(out["starts"])
            ids = json.loads((out["rows"] / "starts.json").read_text())["start_state_ids"]
            self.assertEqual(ids, summary["start_state_ids"])
            numbers = [store.load(i).seed - splits.seed_for("val", 0) for i in ids]
            self.assertEqual(numbers, [0, 2, 4, 5])
            self.assertEqual(
                {v["restores"] for v in summary["restores"]["per_state"].values()}, {4})  # fmt: skip
            self.assertEqual(len(summary["starts_rejected"]), 2)
            self.assertFalse(out["dataset"].exists())
        with tempfile.TemporaryDirectory() as d, self.assertRaises(splits.SplitLeakError):
            compound_run.save_starts(Sim(), compound_run.paths(d, "x", "calib"), "calib", 4, 0)

    @unittest.skipUnless(HAVE_PYARROW, "needs pyarrow (the Isaac Lab image)")
    def test_the_whole_run_on_the_fake(self):
        for split in ("train", "val"):
            with tempfile.TemporaryDirectory() as d:
                out = compound_run.paths(d, "fixture", split)
                summary, problems = compound_run.run(
                    FakeStampSim(), out, split, 4, 0, 0.5, PROVENANCE, log=lambda m: None)  # fmt: skip
                self.assertEqual(problems, [])
                self.assertEqual(summary["generator"]["episodes"], 4)
                self.assertEqual(summary["scripted_repeat"], {"starts": 4, "outcome_changed": 0})
                self.assertEqual(
                    {v["restores"] for v in summary["restores"]["per_state"].values()}, {7})  # fmt: skip
                self.assertEqual(len(ce.read_rows(out["rows"] / "rows.jsonl")), 16)
                json.dumps(summary)
        with tempfile.TemporaryDirectory() as d, self.assertRaises(splits.SplitLeakError):
            compound_run.run(
                FakeStampSim(), compound_run.paths(d, "x", "calib"), "calib", 4, 0, 0.5, PROVENANCE
            )


@unittest.skipUnless(WRAPPER.is_file(), "scripts/ is not mounted")
class Wrapper(unittest.TestCase):
    def sh(self, *argv):
        return subprocess.run(
            ["bash", str(WRAPPER), *argv], capture_output=True, text=True, cwd=REPO
        )

    def test_dry_run(self):
        for split in ("train", "val"):
            r = self.sh("--dry-run", "--split", split, "--name", "t", "--starts", "4")
            self.assertEqual(r.returncode, 0, r.stderr)
            for part in (
                "synergy/compound_run.py",
                f"--split {split}",
                "--starts 4",
                "isaaclab:ro",
            ):
                self.assertIn(part, r.stdout)
            self.assertNotIn("--starts-only", r.stdout)
        only = self.sh("--dry-run", "--split", "val", "--name", "t", "--starts-only")
        self.assertIn("--starts-only", only.stdout)

    def test_refusals(self):
        ok = ("--split", "train", "--name", "t")
        for argv in (*(("--split", s, "--name", "t") for s in ("calib", "test_id", "test_shift", "test_compound", "")),
                     ("--split", "train"), (*ok, "--starts", "1"), (*ok, "--first", "x"),
                     (*ok, "--failure-fraction", "2"), ("--split", "train", "--name", "a/b"),
                     (*ok, "--nope")):  # fmt: skip
            self.assertEqual(self.sh("--dry-run", *argv).returncode, 2, argv)

    def test_make_target(self):
        r = subprocess.run(
            ["make", "-n", "synergy.compound"], capture_output=True, text=True, cwd=REPO
        )
        self.assertIn("scripts/synergy_compound.sh", r.stdout)


def tiny_net(seed=0, **kw):
    from synergy.executor import model, observation

    torch.manual_seed(seed)
    return model.ExecutorNet(model.ExecutorConfig(obs_dim=observation.OBS_DIM, **kw)).eval()


SIZE, BOUND = (0.048, 0.048, 0.09), (0.15,) * 3 + (0.6,) * 3


@unittest.skipUnless(torch is not None, "needs torch (the Isaac Lab image)")
class Executor(unittest.TestCase):
    def policy(self, operator=None, net=None, **kw):
        from synergy import executor_policy

        return executor_policy.ExecutorPolicy(net or tiny_net(), operator, 0, SIZE, BOUND, **kw)

    def stage(self, *names):
        return ce._stage(names, held_start(0).task)

    def test_every_arm_gives_rows_on_the_fake(self):
        from synergy import compound_policy_run as cpr
        from synergy import executor_policy

        arms = cpr.parse_arms(cpr.DEFAULT_ARMS)
        with tempfile.TemporaryDirectory() as d:
            made = compound_run.paths(d, "s", "train")
            compound_run.save_starts(FakeStampSim(), made, "train", 2, 0, log=lambda m: None)
            out = cpr.paths(d, "s", "exec", "train")
            ids = cpr.load_ids(out["ids"], "train", 0, 2)
            policies = executor_policy.factories(tiny_net(), arms, SIZE, BOUND)
            lines = []
            summary = cpr.run(FakeStampSim(), out, ids, "train", policies, PROVENANCE, lines.append)
            rows = ce.read_rows(out["rows"] / "rows.jsonl")
            self.assertEqual((summary["rows"], len(rows)), (12, 12))
            self.assertEqual((summary["dropped"], summary["start_state_ids"]), ([], ids))
            self.assertEqual((out["rows"] / "dropped.jsonl").read_text(), "")
            self.assertEqual({r["policy_kind"] for r in rows}, {"executor"})
            self.assertNotIn("success", json.dumps(summary) + " ".join(lines))
            with self.assertRaises(ValueError):
                cpr.load_ids(out["ids"], "val")
            with self.assertRaises(splits.SplitLeakError):
                cpr.load_ids(out["ids"], "test_compound")
        for bad in ("scripted", "F4", "F1,F1"):
            with self.assertRaises(ValueError):
                cpr.parse_arms(bad)

    def test_a_dropped_start_is_written_down(self):
        from synergy import compound_policy_run as cpr
        from synergy import executor_policy

        class Sim(FakeStampSim):
            seen: dict = {}

            def restore(self, s):
                self.seen[s.seed] = self.seen.get(s.seed, 0) + 1
                if (s.seed, self.seen[s.seed]) == (5, 2):
                    raise start_states.SettledElsewhere(s.id)
                return super().restore(s)

        arms = ["F2", "press_only"]
        with tempfile.TemporaryDirectory() as d:
            made = compound_run.paths(d, "s", "train")
            compound_run.save_starts(FakeStampSim(), made, "train", 20, 0, log=lambda m: None)
            out = cpr.paths(d, "s", "exec", "train")
            ids = cpr.load_ids(out["ids"], "train")
            policies = executor_policy.factories(tiny_net(), arms, SIZE, BOUND)
            summary = cpr.run(Sim(), out, ids, "train", policies, PROVENANCE, lambda m: None)
            rows = ce.read_rows(out["rows"] / "rows.jsonl")
            gone = [json.loads(x) for x in (out["rows"] / "dropped.jsonl").read_text().splitlines()]
        self.assertEqual((summary["rows"], len(rows), summary["max_dropped"]), (38, 38, 1))
        self.assertEqual(summary["dropped"], gone)
        self.assertEqual(
            [(g["seed"], g["arm"], g["rows_removed"]) for g in gone], [(5, "press_only", 1)]
        )
        self.assertEqual(
            summary["start_state_ids"], [i for i in ids if i != gone[0]["start_state_id"]]
        )
        self.assertNotIn(gone[0]["start_state_id"], {r["start_state_id"] for r in rows})

    def test_the_observation_is_the_training_one(self):
        from synergy.executor import observation

        s = FakeStampSim().restore(held_start(0))[0]
        p = self.policy()
        p.start_stage(self.stage("press"), s)
        parts = {k: v[0] for k, v in observation.split(p.observe(s)).items()}
        np.testing.assert_allclose(parts["obj_size"], SIZE, atol=1e-6)
        np.testing.assert_allclose(parts["obj_disp"], 0, atol=1e-6)
        np.testing.assert_allclose(parts["last_command"], observation.RESET_COMMAND)
        self.assertEqual(float(parts["force_valid"][0]), 1.0)
        a = p.act(s)
        moved = replace(s, obj_pos=s.obj_pos + [0.01, 0, 0], contact_force=np.array([0, 0, 7.0]))
        parts = {k: v[0] for k, v in observation.split(p.observe(moved)).items()}
        np.testing.assert_allclose(parts["obj_disp"], [0.01, 0, 0], atol=1e-6)
        np.testing.assert_allclose(parts["contact_force"], [0, 0, 7.0])
        np.testing.assert_allclose(parts["last_command"], a, atol=1e-6)
        p.start_stage(self.stage("tilt"), moved)  # a new stage: new reference, same last command
        parts = {k: v[0] for k, v in observation.split(p.observe(moved)).items()}
        np.testing.assert_allclose(parts["obj_disp"], 0, atol=1e-6)
        np.testing.assert_allclose(parts["last_command"], a, atol=1e-6)

    def test_chunks_operators_and_weights(self):
        from synergy.executor import fusion, sample

        s = FakeStampSim().restore(held_start(0))[0]
        net = tiny_net()
        for op in ce.OPERATORS:
            p = self.policy(op, net)
            with unittest.mock.patch.object(sample, "sample", wraps=sample.sample) as alone, \
                    unittest.mock.patch.object(fusion, "fuse", wraps=fusion.fuse) as fused:  # fmt: skip
                p.start_stage(self.stage("press"), s)
                [p.act(s) for _ in range(17)]
                self.assertEqual((alone.call_count, fused.call_count), (2, 0))
                p.start_stage(self.stage("press", "tilt"), s)
                p.act(s)  # the old chunk is dropped
                self.assertEqual(fused.call_count, 1)
                self.assertEqual(fused.call_args.args[1:4:2], (op, ("tilt", "press")))
                self.assertEqual(list(fused.call_args.args[5]), [0.5, 0.5])
            own = self.policy(op, net, weights={"press": 0.25, "tilt": 0.75})
            own.start_stage(self.stage("press", "tilt"), s)
            self.assertEqual(dict(zip(own.names, own.w)), {"press": 0.25, "tilt": 0.75})
        with self.assertRaises(ValueError):
            self.policy(None, net).start_stage(self.stage("press", "tilt"), s)
        with self.assertRaises(ValueError):
            self.policy("scripted", net)
        with self.assertRaises(RuntimeError):
            self.policy(None, net).act(s)

    def test_the_arms_of_a_start_draw_the_same_noise_and_stay_in_the_bound(self):
        s = FakeStampSim().restore(held_start(0))[0]
        net = tiny_net()
        acts = []
        for op in (None, "F1", "F2"):
            p = self.policy(op, net)
            p.start_stage(self.stage("press"), s)
            acts.append([p.act(s) for _ in range(20)])
        np.testing.assert_array_equal(acts[0], acts[1])
        np.testing.assert_array_equal(acts[0], acts[2])
        p = self.policy(None, net)
        p.start_stage(self.stage("press"), s)
        p.chunk, p.pos = np.array([[9, -9, 0, 9, 0, -9, 0.6]] * 2, np.float32), 0
        np.testing.assert_allclose(p.act(s), [0.15, -0.15, 0, 0.6, 0, -0.6, 1.0], atol=1e-6)


def distinct_state():
    """A held start in which no two quantities are equal and none is zero."""
    s = FakeStampSim().restore(held_start(0))[0]

    def unit(*v):
        return np.array(v) / np.linalg.norm(v)

    return replace(
        s,
        ee_pos=np.array([0.41, 0.02, 0.21]),
        ee_quat=unit(0.99, 0.05, 0.08, 0.03),
        obj_pos=np.array([0.43, -0.01, 0.24]),
        obj_quat=unit(0.97, -0.11, 0.04, 0.12),
        joint_pos=np.arange(1, 10) / 10,
        joint_vel=-np.arange(1, 10) / 7,
        contact_force=np.array([0.3, -0.4, 7.0]),
    )


@unittest.skipUnless(torch is not None, "needs torch (the Isaac Lab image)")
class PolicyFrames(unittest.TestCase):
    """Each field of the policy's observation, and what a single stage asks the net for
    (proposed by t_52ecb418 after its mutants of `executor_policy` survived, D56(g))."""

    def policy(self, net=None):
        from synergy import executor_policy

        return executor_policy.ExecutorPolicy(net or tiny_net(), None, 0, SIZE, BOUND)

    def stage(self, *names):
        return ce._stage(names, held_start(0).task)

    def test_every_field_is_its_own_quantity(self):
        from synergy.executor import observation

        s, p = distinct_state(), self.policy()
        self.assertEqual(p.action_frame, "held")
        p.start_stage(self.stage("press"), s)
        got = {k: v[0] for k, v in observation.split(p.observe(s)).items()}
        want = {
            "joint_pos": s.joint_pos,
            "joint_vel": s.joint_vel,
            "tcp_pos": s.ee_pos,
            "obj_pos": s.obj_pos,
            "tcp_rot6": observation.rot6(s.ee_quat),
            "obj_rot6": observation.rot6(s.obj_quat),
            "obj_disp": np.zeros(3),
            "obj_rotvec": np.zeros(3),
            "contact_force": s.contact_force,
        }
        for k, v in want.items():
            np.testing.assert_allclose(got[k], v, atol=1e-6, err_msg=k)

    def test_a_single_stage_runs_its_own_primitive_from_the_first_step(self):
        from synergy.executor import sample

        s, net = distinct_state(), tiny_net()
        for name in ("press", "tilt"):
            p = self.policy(net)
            with unittest.mock.patch.object(sample, "sample", wraps=sample.sample) as call:
                stage = self.stage(name)
                p.start_stage(stage, s)
                first = p.act(s)
            _net, _obs, k, theta = call.call_args.args
            self.assertEqual(k, primitives.VOCAB.index(name))
            want = primitives.pack_params({name: stage.params[name]})
            np.testing.assert_allclose(theta[0].numpy(), want, atol=1e-6)
            self.assertTrue(np.any(want != 0))
            np.testing.assert_allclose(
                first[:6], np.clip(p.chunk[0][:6], -p.bound, p.bound), atol=1e-7
            )

    def seen(self, p, s):
        from synergy.executor import observation

        return {k: v[0] for k, v in observation.split(p.observe(s)).items()}

    def started(self, name):
        s = FakeStampSim().restore(held_start(0))[0]
        p = self.policy()
        p.start_stage(self.stage(name), s)
        return p, s

    def test_the_motion_since_the_stage_started_is_observed(self):
        p, s = self.started("tilt")
        a, step = 0.3, np.array([0.01, -0.02, 0.03])
        turn = np.array([np.sin(a / 2), 0, 0, np.cos(a / 2)])  # about the root's x
        now = replace(s, obj_pos=s.obj_pos + step, obj_quat=primitives.quat_mul(turn, s.obj_quat))
        got = self.seen(p, now)
        np.testing.assert_allclose(got["obj_rotvec"], [a, 0, 0], atol=1e-6)
        np.testing.assert_allclose(got["obj_disp"], step, atol=1e-6)

    def test_a_chunk_is_executed_whole(self):
        from synergy.executor import sample

        p, s = self.started("press")
        with unittest.mock.patch.object(sample, "sample", wraps=sample.sample) as call:
            calls = []
            for _ in range(33):
                p.act(s)
                calls.append(call.call_count)
        self.assertEqual(calls, [1] * 16 + [2] * 16 + [3])

    def test_the_reference_stays_the_stage_start_over_many_chunks(self):
        """Proposed by t_52ecb418 (D60, mutant Q3)."""
        p, s = self.started("tilt")
        step = np.array([0.001, -0.002, 0.003])
        for i in range(40):  # three chunks of 16
            now = replace(s, obj_pos=s.obj_pos + i * step)
            p.act(now)
            np.testing.assert_allclose(self.seen(p, now)["obj_disp"], i * step, atol=1e-6)

    def test_every_chunk_continues_the_noise_stream(self):
        """Proposed by t_52ecb418 (D60, mutant Q7)."""
        from synergy.executor import sample

        p, s = self.started("tilt")
        seen, real = [], sample.sample

        def spy(*a, generator=None, **kw):
            seen.append(generator.get_state().numpy().tobytes())
            return real(*a, generator=generator, **kw)

        with unittest.mock.patch.object(sample, "sample", spy):
            for _ in range(33):
                p.act(s)
        self.assertEqual((len(seen), len(set(seen))), (3, 3))

    def test_the_seed_decides_the_noise_of_single_and_fused_stages(self):
        from synergy import executor_policy

        s, net = distinct_state(), tiny_net()

        def chunk(seed, op, *names):
            p = executor_policy.ExecutorPolicy(net, op, seed, SIZE, BOUND)
            p.start_stage(self.stage(*names), s)
            p.act(s)
            return p.chunk

        for op, names in ((None, ("press",)), ("F2", ("press", "tilt")), ("F3", ("press", "tilt"))):
            np.testing.assert_array_equal(chunk(3, op, *names), chunk(3, op, *names))
            self.assertGreater(
                float(np.abs(chunk(3, op, *names) - chunk(4, op, *names)).max()), 1e-6
            )

    def test_the_factories_hand_each_arm_its_operator_seed_and_weights(self):
        from synergy import executor_policy

        own = {"press": 0.25, "tilt": 0.75}
        arms = ("F1", "F2", "F3", "sequencing", "press_only", "tilt_only")
        made = executor_policy.factories(tiny_net(), arms, SIZE, BOUND, weights={"F2": own})
        self.assertEqual(tuple(made), arms)
        for start in (held_start(5), held_start(6)):
            want = torch.Generator().manual_seed(start.seed).get_state()
            for arm in arms:
                p = made[arm](start, 0.02)
                self.assertEqual(p.operator, arm if arm in ce.OPERATORS else None, arm)
                self.assertEqual(p.weights, own if arm == "F2" else None, arm)
                self.assertTrue(torch.equal(p.generator.get_state(), want), arm)
                np.testing.assert_allclose(p.size, SIZE)
                np.testing.assert_allclose(p.bound, BOUND)
        other = torch.Generator().manual_seed(held_start(6).seed).get_state()
        self.assertFalse(torch.equal(made["F1"](held_start(5), 0.02).generator.get_state(), other))

    def test_what_the_policy_cannot_run_is_refused(self):
        from synergy import executor_policy
        from synergy.executor import model, observation

        s, task = distinct_state(), held_start(0).task
        unknown = generator.Stage(
            params={"press": dict(task["press"]), "dance": {}}, weights={"press": 0.5, "dance": 0.5}
        )
        for op in (None, "F2"):
            with self.assertRaises(ValueError):
                self.policy_of(op).start_stage(unknown, s)
        with self.assertRaises(ValueError):
            self.policy().start_stage(generator.Stage(params={}, weights={}), s)
        torch.manual_seed(0)
        wide = model.ExecutorNet(model.ExecutorConfig(obs_dim=observation.OBS_DIM + 1))
        with self.assertRaises(ValueError):
            executor_policy.ExecutorPolicy(wide, None, 0, SIZE, BOUND)

    def policy_of(self, op):
        from synergy import executor_policy

        return executor_policy.ExecutorPolicy(tiny_net(), op, 0, SIZE, BOUND)

    def test_the_observed_gripper_command_is_the_applied_one(self):
        for raw, applied in ((0.6, 1.0), (0.4, 0.0)):
            p, s = self.started("press")
            p.chunk, p.pos = np.array([[0, 0, 0, 0, 0, 0, raw]] * 2, np.float32), 0
            self.assertEqual(float(p.act(s)[6]), applied)
            self.assertEqual(float(self.seen(p, s)["last_command"][6]), applied)


@unittest.skipUnless(torch is not None, "needs torch (the Isaac Lab image)")
class Trace(unittest.TestCase):
    """D61: what a co-active chunk leaves in the trace, and that tracing changes no action."""

    def run_arm(self, op, net, trace, steps=40, weights=None):
        from synergy import executor_policy, pilot_b

        s = distinct_state()
        own = pilot_b.WEIGHTS[op] if weights is None else weights
        p = executor_policy.ExecutorPolicy(net, op, 7, SIZE, BOUND, own, trace=trace)
        p.start_stage(ce._stage(("press",), held_start(0).task), s)
        before = [p.act(s) for _ in range(20)]
        p.start_stage(ce._stage(("press", "tilt"), held_start(0).task), s)
        return p, before + [p.act(s) for _ in range(steps)]

    def test_tracing_changes_no_action(self):
        net = tiny_net()
        for op in ce.OPERATORS:
            trace = []
            _, plain = self.run_arm(op, net, None)
            p, traced = self.run_arm(op, net, trace)
            np.testing.assert_array_equal(plain, traced, err_msg=op)
            self.assertEqual([c["executed"] for c in trace], [16, 16, 8], op)
            self.assertIs(p._traced, trace[-1])

    def test_an_entry_holds_the_fused_chunk_its_cost_and_each_primitive_alone(self):
        from synergy import executor_policy, pilot_b

        net, s = tiny_net(), distinct_state()
        for op in ce.OPERATORS:
            trace = []
            p, _ = self.run_arm(op, net, trace, steps=1)
            (c,) = trace
            np.testing.assert_array_equal(c["fused"], p.chunk)
            self.assertEqual(c["operator"], op)
            self.assertEqual(c["weights"], pilot_b.WEIGHTS[op])
            self.assertEqual(c["network_calls"] * c["rows_per_call"], pilot_b.PASSES[op])
            self.assertEqual(c["network_calls"], pilot_b.EULER_STEPS)
            self.assertEqual(set(c["alone"]), {"press", "tilt"})
            self.assertEqual(c["alone"]["press"].shape, (16, 7))
            self.assertGreater(float(np.abs(c["alone"]["press"] - c["alone"]["tilt"]).max()), 1e-4)
            if op == "F3":  # the sum of the two mean actions, in the arm's axes
                both = c["alone"]["press"] + c["alone"]["tilt"]
                np.testing.assert_allclose(c["fused"][:, :6], both[:, :6], atol=1e-5)
                continue
            # F1 / F2 draw one noise chunk: the one a single stage draws from the same stream
            for name in ("press", "tilt"):
                alone = executor_policy.ExecutorPolicy(net, None, 7, SIZE, BOUND)
                alone.start_stage(ce._stage(("press",), held_start(0).task), s)
                [alone.act(s) for _ in range(20)]  # the same two draws as before the fused stage
                alone.start_stage(ce._stage((name,), held_start(0).task), s)
                alone.act(s)
                np.testing.assert_allclose(c["alone"][name], alone.chunk, atol=1e-6, err_msg=name)

    def test_f1_at_equal_weights_is_the_mean_and_a_single_stage_is_not_traced(self):
        from synergy import executor_policy

        net, s = tiny_net(), distinct_state()
        trace = []
        p = executor_policy.ExecutorPolicy(net, "F2", 7, SIZE, BOUND, trace=trace)
        p.start_stage(ce._stage(("press",), held_start(0).task), s)
        [p.act(s) for _ in range(20)]
        self.assertEqual(trace, [])
        # F2 with weights that sum to 1 is F1 (why D61 gives F2 the weights 1, 1)
        half = {"press": 0.5, "tilt": 0.5}
        one, two = [], []
        self.run_arm("F1", net, one, steps=1, weights=half)
        self.run_arm("F2", net, two, steps=1, weights=half)
        np.testing.assert_allclose(one[0]["fused"], two[0]["fused"], atol=1e-5)
        three = []
        self.run_arm("F2", net, three, steps=1)
        self.assertGreater(float(np.abs(three[0]["fused"] - two[0]["fused"]).max()), 1e-4)

    def test_the_factories_trace_the_operators_arms_only(self):
        from synergy import executor_policy, pilot_b

        arms = ("F1", "F2", "F3", "sequencing", "press_only", "tilt_only")
        traces = {}
        made = executor_policy.factories(
            tiny_net(), arms, SIZE, BOUND, weights=pilot_b.WEIGHTS, traces=traces
        )
        start = held_start(5)
        got = {arm: made[arm](start, 0.02) for arm in arms}
        self.assertEqual(set(traces), {(start.id, op) for op in ce.OPERATORS})
        for arm in arms:
            self.assertIs(got[arm].trace, traces.get((start.id, arm)), arm)
            self.assertEqual(got[arm].weights, pilot_b.WEIGHTS.get(arm), arm)
        plain = executor_policy.factories(tiny_net(), arms, SIZE, BOUND)
        self.assertIsNone(plain["F2"](start, 0.02).trace)

    def test_three_runs_on_the_fake_give_a_pilot_b_report(self):
        from synergy import compound_policy_run as cpr
        from synergy import executor_policy, pilot_b

        class Sim(FakeStampSim):
            seen: dict = {}

            def restore(self, s):
                self.seen[s.seed] = self.seen.get(s.seed, 0) + 1
                if (s.seed, self.seen[s.seed]) == (5, 4):  # F1, F2, F3 ran; sequencing is refused
                    raise start_states.SettledElsewhere(s.id)
                return super().restore(s)

        arms = cpr.parse_arms(cpr.DEFAULT_ARMS)
        commit = {**PROVENANCE, "git_commit": "abc123abc123"}
        with tempfile.TemporaryDirectory() as d:
            made = compound_run.paths(d, "s", "train")
            compound_run.save_starts(FakeStampSim(), made, "train", 20, 0, log=lambda m: None)
            dirs = {}
            for null in pilot_b.EXECUTORS:
                out = cpr.paths(d, "s", null, "train")
                ids = cpr.load_ids(out["ids"], "train")
                traces = {}
                policies = executor_policy.factories(
                    tiny_net(null_target=null), arms, SIZE, BOUND, pilot_b.WEIGHTS, traces
                )
                prov = {
                    **commit,
                    "policy": f"executor null={null} sha256={pilot_b.CHECKPOINTS[null]}",
                }
                sim = Sim() if null == "idle" else FakeStampSim()
                # an untrained net never ends the approach: here the operators' arms start fused
                fused = dict.fromkeys(ce.OPERATORS, (("press", "tilt"),))
                with unittest.mock.patch.dict(ce.ARMS, fused):
                    summary = cpr.run(
                        sim, out, ids, "train", policies, prov, lambda m: None, traces,
                        {"weights": pilot_b.WEIGHTS},
                    )  # fmt: skip
                self.assertEqual(summary["traced_chunks"], 3 * 10 * len(summary["start_state_ids"]))
                dirs[null] = out["rows"]
                (out["rows"] / "summary.json").write_text(json.dumps(summary))
                packed = dict(np.load(out["rows"] / "fusion.npz"))
                self.assertEqual(summary["traced_chunks"], len(packed["chunk"]))
                self.assertEqual(summary["weights"], pilot_b.WEIGHTS)
                self.assertEqual(set(packed["start_state_id"]), set(summary["start_state_ids"]))
                self.assertEqual(set(packed["arm"]), set(ce.OPERATORS))
                self.assertEqual(packed["fused"].shape[1:], (16, 7))
                self.assertEqual(packed["weights"].shape[1], 2)
                self.assertTrue(np.all(packed["executed"] >= 1))
            out = cpr.paths(d, "s", "script", "train")
            policies = dict.fromkeys(cpr.SCRIPTED_ARMS, compound_run.scripted_policy)
            prov = {**commit, "policy": compound_run.POLICY_NAME}
            summary = cpr.run(FakeStampSim(), out, ids, "train", policies, prov, lambda m: None)
            self.assertFalse((out["rows"] / "fusion.npz").exists())
            self.assertNotIn("weights", summary)
            (out["rows"] / "summary.json").write_text(json.dumps(summary))
            dirs["scripted"] = out["rows"]
            rep = pilot_b.report(dirs, "train")
        self.assertEqual((rep["starts_asked"], rep["starts_used"]), (20, 19))
        self.assertEqual(len(rep["dropped"]["idle"]), 1)
        self.assertEqual([r["arm"] for r in rep["table"]], list(pilot_b.ARMS))
        self.assertEqual({r["episodes"] for r in rep["table"]}, {19})
        self.assertEqual(rep["dropped"]["dropout"], [])
        for name in pilot_b.CANDIDATES:  # the dropped start's chunks are not in the idle file
            chunks = rep["overlap"][name]["chunks"]
            self.assertGreater(chunks, 0, name)
            self.assertLessEqual(chunks, rep["traced_chunks"][name], name)
        self.assertEqual(rep["overlap"]["F2@idle"]["chunks"], rep["traced_chunks"]["F2@idle"])
        self.assertLess(rep["overlap"]["F2@idle"]["chunks"], rep["traced_chunks"]["F2@dropout"])
        self.assertLess(rep["overlap"]["F3@dropout"]["gap_weighted"]["z"], 1e-5)

    def test_the_file_keeps_press_and_tilt_apart(self):  # D62: T7
        from synergy import compound_policy_run as cpr

        full = lambda x: np.full((16, 7), x, np.float32)  # noqa: E731
        chunk = {"executed": 3, "network_calls": 8, "rows_per_call": 3, "fused": full(3.0),
                 "weights": {"tilt": 0.75, "press": 0.25}, "alone": {"tilt": full(2.0), "press": full(1.0)}}  # fmt: skip
        got = cpr.pack_traces({("a", "F2"): [chunk], ("b", "F2"): [chunk]}, ["a"])
        self.assertEqual(
            [float(got[k][0, 0, 0]) for k in ("press", "tilt", "fused")], [1.0, 2.0, 3.0]
        )
        self.assertEqual(got["weights"].tolist(), [[0.25, 0.75]])
        self.assertEqual(got["start_state_id"].tolist(), ["a"])


@unittest.skipUnless(POLICY_WRAPPER.is_file(), "scripts/ is not mounted")
class PolicyWrapper(unittest.TestCase):
    OK = ("--split", "train", "--starts", "s", "--name", "n",
          "--executor", "/checkpoints/e.pt", "--sha256", "a" * 64)  # fmt: skip

    def sh(self, *argv):
        return subprocess.run(
            ["bash", str(POLICY_WRAPPER), "--dry-run", *argv], capture_output=True, text=True
        )

    def test_dry_run_and_refusals(self):
        r = self.sh(*self.OK, "--limit", "2")
        self.assertEqual(r.returncode, 0, r.stderr)
        for part in ("compound_policy_run.py", "--limit 2", "/checkpoints:ro"):
            self.assertIn(part, r.stdout)
        self.assertNotIn("--pilot-b", r.stdout)
        self.assertNotIn("--scripted", r.stdout)
        for extra in (("--split", "test_compound"), ("--split", "calib"), ("--sha256", "x"),
                      ("--executor", "e.pt"), ("--limit", "0"), ("--nope",),
                      ("--scripted",), ("--scripted", "--pilot-b")):  # fmt: skip
            self.assertEqual(self.sh(*self.OK, *extra).returncode, 2, extra)

    def test_pilot_b_and_scripted_modes(self):
        r = self.sh(*self.OK, "--pilot-b")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(
            "--arms F1\\,F2\\,F3\\,sequencing\\,press_only\\,tilt_only --pilot-b", r.stdout
        )
        r = self.sh(*self.OK[:6], "--scripted", "--limit", "3")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--name n --scripted --first 0", r.stdout)
        for part in ("--executor", "--sha256", "--arms", "--pilot-b"):
            self.assertNotIn(part, r.stdout)
        self.assertIn("arms=scripted", r.stdout)
        self.assertEqual(self.sh(*self.OK[:6], "--scripted", "--pilot-b").returncode, 2)
        self.assertEqual(self.sh(*self.OK[:6]).returncode, 2)  # neither an executor nor --scripted
        for target in ("synergy.pilotb", "synergy.pilotb.test"):
            m = subprocess.run(["make", "-n", target], capture_output=True, text=True, cwd=REPO)
            self.assertIn("synergy/", m.stdout, target)


class Hygiene(unittest.TestCase):
    def test_pure_modules_never_import_isaac(self):
        banned = {"isaacsim", "isaaclab", "isaaclab_tasks", "omni", "carb", "pxr", "torch", "warp"}
        for name in (
            "compound_eval.py",
            "held_tool.py",
            "start_states.py",
            "generator.py",
            "fake_sim.py",
        ):
            for node in ast.walk(ast.parse((HERE / name).read_text())):
                mods = ([a.name for a in node.names] if isinstance(node, ast.Import)
                        else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])  # fmt: skip
                self.assertFalse({m.split(".")[0] for m in mods} & banned, name)

    def test_force_checker_reads_the_tool_not_the_grip(self):
        s = FakeStampSim().restore(held_start(0))[0]
        press = primitives.make_checker("press", held_start(0).task["press"])
        self.assertEqual(press.normal_force(s), 0.0)


if __name__ == "__main__":
    if REQUIRE_PYARROW and not HAVE_PYARROW:
        print("compound offline: FAIL — --require-pyarrow but pyarrow is not importable")
        sys.exit(1)
    result = unittest.main(verbosity=0, exit=False).result
    failed = len(result.failures) + len(result.errors)
    for case, _ in result.failures + result.errors:
        print(f"  FAIL {case.id()}")
    skipped = len(result.skipped)
    print(
        f"compound offline: {failed} failed, {result.testsRun - failed - skipped} passed, {skipped} skipped"
    )
    sys.exit(1 if failed else 0)
