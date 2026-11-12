#!/usr/bin/env python3
"""Offline tests of groot/failure_modes.py — host python3, stdlib only.

    python3 groot/test_failure_modes_offline.py

Two layers: synthetic traces that pin each rule (and each rule's boundary), and
`fixtures/failure_modes_e0_teacher.json` — real episode records of the E0 teacher
run (GR00T checkpoint-20000, LIBERO-spatial), whose modes were read off their
mp4s before being frozen as `expected_mode`.

Prints "  ok <test>" per case and "failure_modes: N failed, M passed".
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import failure_modes as fm  # noqa: E402

FIXTURE = HERE / "fixtures" / "failure_modes_e0_teacher.json"
TABLE, AIR = 0.90, 0.97
PLATE = (0.30, 0.0, TABLE)
N = 60


def trace(*, bowl=None, other=None, grasped=None, cmd=None, eef=None, n=N):
    """A scene with a target bowl at the origin, a second bowl and a plate 0.30 m away; every object
    starts in the air and has landed by sample 4, as LIBERO's benchmark init states do."""
    def settle(i, z):
        return max(z, AIR - 0.02 * i) if i < 4 else z

    bowl = bowl or [(0.0, 0.0, TABLE)] * n
    other = other or [(0.0, 0.2, TABLE)] * n
    return {
        "objects": ["bowl_1", "bowl_2", "plate_1"], "target": "bowl_1", "destination": "plate_1",
        "goal": [["on", "bowl_1", "plate_1"]], "step": list(range(n)),
        "eef": eef or [(0.0, 0.0, TABLE + 0.2)] * n,
        "gripper_open": [0.04] * n,
        "gripper_cmd": cmd or [1.0] * (n - 1),
        "grasped": grasped or [None] * n,
        "obj_pos": {"bowl_1": [(x, y, settle(i, z)) for i, (x, y, z) in enumerate(bowl)],
                    "bowl_2": [(x, y, settle(i, z)) for i, (x, y, z) in enumerate(other)],
                    "plate_1": [(PLATE[0], PLATE[1], settle(i, TABLE)) for i in range(n)]},
    }


def rec(key="task00_seed7", task_id=0, success=False, **kw):
    return {"key": key, "task_id": task_id, "success": success, "trace": trace(**kw)}


def carried(release_at, x_release, *, hold_to_end=False, n=N):
    """Bowl grasped at sample 20, lifted 8 cm, carried towards x_release, let go at `release_at`."""
    bowl, grasped = [], []
    for i in range(n):
        if i < 20:
            bowl.append((0.0, 0.0, TABLE))
            grasped.append(None)
        elif i <= release_at or hold_to_end:
            f = min(1.0, (i - 20) / max(1, release_at - 20))
            bowl.append((x_release * f, 0.0, TABLE + 0.08))
            grasped.append("bowl_1")
        else:
            bowl.append((x_release, 0.0, TABLE + 0.01))
            grasped.append(None)
    return bowl, grasped


class RuleTest(unittest.TestCase):
    def mode(self, record, **kw):
        return fm.classify(record, **kw)["mode"]

    def test_never_touched_is_no_grasp_and_says_it_never_closed_near(self):
        out = fm.classify(rec())
        self.assertEqual(out["mode"], "no_grasp")
        self.assertFalse(out["evidence"]["closed_near"])
        self.assertEqual(out["evidence"]["target_lifts"], 0)

    def test_the_initial_fall_onto_the_table_is_not_a_lift(self):
        # held from sample 0 while the object drops from 0.97 to the table: measured from the rest height, no lift
        r = rec(grasped=["bowl_1"] * 8 + [None] * (N - 8))
        self.assertEqual(self.mode(r), "no_grasp")
        self.assertLess(fm.classify(r)["evidence"]["target_max_lift_m"], fm.LIFT_M)

    def test_closing_next_to_the_target_without_lifting_is_a_miss(self):
        cmd = [1.0] * 20 + [0.0] * 10 + [1.0] * (N - 31)
        eef = [(0.0, 0.0, TABLE + 0.2)] * 20 + [(0.01, 0.0, TABLE + 0.03)] * (N - 20)
        out = fm.classify(rec(cmd=cmd, eef=eef))
        self.assertEqual(out["mode"], "no_grasp")
        self.assertTrue(out["evidence"]["closed_near"])
        self.assertLessEqual(out["evidence"]["min_eef_to_target_m"], fm.NEAR_M)

    def test_a_brief_or_low_grasp_is_still_no_grasp(self):
        low = [(0.0, 0.0, TABLE + (0.02 if 20 <= i < 40 else 0.0)) for i in range(N)]
        self.assertEqual(self.mode(rec(bowl=low, grasped=[("bowl_1" if 20 <= i < 40 else None) for i in range(N)])),
                         "no_grasp")
        brief = [(0.0, 0.0, TABLE + (0.08 if 20 <= i < 22 else 0.0)) for i in range(N)]
        self.assertEqual(self.mode(rec(bowl=brief, grasped=[("bowl_1" if 20 <= i < 22 else None) for i in range(N)])),
                         "no_grasp")

    def test_lifting_the_other_bowl_only_is_wrong_object(self):
        other = [(0.0, 0.2, TABLE + (0.08 if 20 <= i < 40 else 0.0)) for i in range(N)]
        out = fm.classify(rec(other=other, grasped=[("bowl_2" if 20 <= i < 40 else None) for i in range(N)]))
        self.assertEqual(out["mode"], "wrong_object")
        self.assertEqual(out["evidence"]["other_lifted"], ["bowl_2"])

    def test_touching_the_destination_is_not_a_wrong_object(self):
        self.assertEqual(self.mode(rec(grasped=[("plate_1" if 20 <= i < 40 else None) for i in range(N)])), "no_grasp")

    def test_lifting_the_target_too_outranks_a_wrong_object(self):
        bowl, grasped = carried(40, 0.10)
        other = [(0.0, 0.2, TABLE + (0.08 if 5 <= i < 15 else 0.0)) for i in range(N)]
        grasped = [("bowl_2" if 5 <= i < 15 else g) for i, g in enumerate(grasped)]
        self.assertEqual(self.mode(rec(bowl=bowl, other=other, grasped=grasped)), "dropped")

    def test_grasp_lost_on_the_way_is_dropped_and_tells_slip_from_release(self):
        bowl, grasped = carried(40, 0.10)
        slip = fm.classify(rec(bowl=bowl, grasped=grasped, cmd=[1.0] * 18 + [0.0] * (N - 19)))
        self.assertEqual(slip["mode"], "dropped")
        self.assertFalse(slip["evidence"]["release_commanded"])
        self.assertAlmostEqual(slip["evidence"]["release_dist_to_destination_m"], 0.20, places=3)
        opened = fm.classify(rec(bowl=bowl, grasped=grasped, cmd=[1.0] * 18 + [0.0] * 22 + [1.0] * (N - 41)))
        self.assertEqual(opened["mode"], "dropped")
        self.assertTrue(opened["evidence"]["release_commanded"])

    def test_released_at_the_destination_without_success_is_misplaced(self):
        bowl, grasped = carried(40, PLATE[0] - 0.05)
        out = fm.classify(rec(bowl=bowl, grasped=grasped))
        self.assertEqual(out["mode"], "misplaced")
        self.assertLessEqual(out["evidence"]["release_dist_to_destination_m"], fm.PLACE_RADIUS_M)

    def test_place_radius_is_the_boundary_between_misplaced_and_dropped(self):
        bowl, grasped = carried(40, PLATE[0] - 0.10)
        r = rec(bowl=bowl, grasped=grasped)
        self.assertEqual(self.mode(r), "dropped")
        self.assertEqual(self.mode(r, place_radius_m=0.12), "misplaced")

    def test_still_holding_at_the_end_is_timeout(self):
        bowl, grasped = carried(N - 1, 0.20, hold_to_end=True)
        out = fm.classify(rec(bowl=bowl, grasped=grasped))
        self.assertEqual(out["mode"], "timeout")
        self.assertEqual(out["evidence"]["held_at_end"], "bowl_1")

    def test_the_last_lift_decides(self):
        # dropped half way, picked up again and still held at the end
        bowl, grasped = carried(30, 0.10)
        for i in range(45, N):
            bowl[i], grasped[i] = (0.10, 0.0, TABLE + 0.08), "bowl_1"
        self.assertEqual(self.mode(rec(bowl=bowl, grasped=grasped)), "timeout")

    def test_a_record_without_a_trace_is_unclassified(self):
        self.assertEqual(self.mode({"success": False}), "unclassified")
        self.assertEqual(self.mode({"success": False, "trace": {"target": "bowl_1", "obj_pos": {}, "grasped": []}}),
                         "unclassified")


class BreakdownTest(unittest.TestCase):
    def records(self):
        b1, g1 = carried(40, 0.10)
        b2, g2 = carried(40, PLATE[0] - 0.05)
        return [rec("task00_seed7", 0, success=True), rec("task00_seed8", 0), rec("task01_seed1007", 1),
                rec("task01_seed1008", 1, bowl=b1, grasped=g1), rec("task02_seed2007", 2, bowl=b2, grasped=g2)]

    def test_counts_only_failures_per_task_and_per_episode(self):
        out = fm.breakdown(self.records())
        self.assertEqual((out["n_failed"], out["n_episodes"]), (4, 5))
        self.assertEqual(out["counts"], {"wrong_object": 0, "no_grasp": 2, "dropped": 1, "misplaced": 1,
                                         "timeout": 0, "unclassified": 0})
        self.assertEqual(sum(out["counts"].values()), out["n_failed"])
        self.assertEqual(out["by_task"]["1"]["dropped"], 1)
        self.assertEqual(out["episodes"]["task02_seed2007"]["mode"], "misplaced")
        self.assertNotIn("task00_seed7", out["episodes"])
        self.assertEqual(out["fractions_of_failures"]["no_grasp"], 0.5)
        self.assertEqual(set(out["definitions"]), set(fm.MODES))
        self.assertEqual(out["thresholds"]["lift_m"], fm.LIFT_M)

    def test_no_failures_gives_zero_counts_and_no_division(self):
        out = fm.breakdown([rec(success=True)])
        self.assertEqual(out["n_failed"], 0)
        self.assertEqual(set(out["counts"].values()), {0})
        self.assertIsNone(out["fractions_of_failures"]["no_grasp"])

    def test_cli_writes_the_breakdown_into_summary_and_the_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "episodes").mkdir()
            for r in self.records():
                r["failure_mode"] = "stale"
                (run / "episodes" / f"{r['key']}.json").write_text(json.dumps(r))
            (run / "summary.json").write_text(json.dumps({"libero_success_rate": 0.2, "failure_modes": {}}))
            self.assertEqual(fm.main([str(run)]), 0)
            self.assertEqual(json.loads((run / "summary.json").read_text())["failure_modes"], {})  # no --write
            self.assertEqual(fm.main([str(run), "--write"]), 0)
            summary = json.loads((run / "summary.json").read_text())
            self.assertEqual(summary["libero_success_rate"], 0.2)
            self.assertEqual(summary["failure_modes"]["counts"]["no_grasp"], 2)
            self.assertEqual(json.loads((run / "episodes" / "task01_seed1008.json").read_text())["failure_mode"],
                             "dropped")
            self.assertEqual(fm.main([str(run / "nothing")]), 2)


@unittest.skipUnless(FIXTURE.is_file(), f"{FIXTURE.name} missing")
class TeacherFixtureTest(unittest.TestCase):
    """Real records of the E0 teacher run: the classifier must keep giving the modes read off their videos."""

    @classmethod
    def setUpClass(cls):
        cls.doc = json.loads(FIXTURE.read_text())
        cls.episodes = cls.doc["episodes"]

    def test_every_failed_fixture_episode_gets_its_frozen_mode(self):
        failed = [e for e in self.episodes if not e["success"]]
        self.assertGreaterEqual(len(failed), 4)
        for e in failed:
            self.assertEqual(fm.classify(e)["mode"], e["expected_mode"], e["key"])

    def test_the_fixture_covers_more_than_one_mode_and_has_none_unclassified(self):
        modes = {e["expected_mode"] for e in self.episodes if not e["success"]}
        self.assertGreaterEqual(len(modes), 3, modes)
        self.assertNotIn("unclassified", modes)

    def test_breakdown_over_the_fixture_skips_the_successes(self):
        out = fm.breakdown(self.episodes)
        n_failed = sum(1 for e in self.episodes if not e["success"])
        self.assertLess(n_failed, len(self.episodes))
        self.assertEqual(out["n_failed"], n_failed)
        for e in self.episodes:
            if not e["success"]:
                self.assertEqual(out["episodes"][e["key"]]["mode"], e["expected_mode"])

    def test_real_objects_start_in_the_air_so_sample_zero_is_not_the_rest_height(self):
        e = self.episodes[0]
        z = [p[2] for p in e["trace"]["obj_pos"][e["trace"]["destination"]]]
        self.assertGreater(z[0] - z[fm.SETTLE_STEPS], 0.03)


class _Result(unittest.TextTestResult):
    def addSuccess(self, test):
        super().addSuccess(test)
        print(f"  ok {test.id().rsplit('.', 1)[-1]}")

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        print(f"  skip {test.id().rsplit('.', 1)[-1]} ({reason})")


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    res = unittest.TextTestRunner(resultclass=_Result, verbosity=0).run(suite)
    failed = len(res.failures) + len(res.errors)
    passed = res.testsRun - failed - len(res.skipped)
    print(f"failure_modes: {failed} failed, {passed} passed" + (f", {len(res.skipped)} skipped" if res.skipped else ""))
    sys.exit(1 if failed else 0)
