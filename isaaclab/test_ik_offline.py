"""Offline (no GPU, no Kit boot) checks of the shared IK term and the Franka IK check.

    python3 isaaclab/test_ik_offline.py                      # host: numpy half
    isaaclab.sh -p /opt/brainstack-tree/isaaclab/test_ik_offline.py --require-isaaclab

Host (numpy): the check's cases, the metrics on hand-built paths, the confirmation rule on
hand-built summaries (confirmed, not confirmed, inconclusive, invalid pairs), the wrapper's
argv and refusals, the tracking argv. In the image (torch + Isaac Lab, no Kit):
`ik_actions.offset_jacobian` against a numerical TCP Jacobian of a random serial chain with a
non-identity body orientation (it must FAIL without the body-to-root rotation), the refusal of
a rotated offset, and that the Z1 and primitive terms are this one implementation.
"""

from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ik_lab  # noqa: E402

REPO = HERE.parent
SCRIPTS = REPO / "scripts"
REQUIRE_ISAACLAB = "--require-isaaclab" in sys.argv
if REQUIRE_ISAACLAB:
    sys.argv.remove("--require-isaaclab")
try:
    import isaaclab.utils.configclass  # noqa: F401  (the repo dir alone is an empty namespace)

    HAVE_ISAACLAB = True
except Exception:  # noqa: BLE001
    HAVE_ISAACLAB = False


# ------------------------------------------------------------------ fixtures
def straight_path(case: dict, lateral=0.0, rot_leak=0.0, leak=0.0, reach=True):
    """A path that does what the case commands, plus the named errors at the last step."""
    end = ik_lab.OPEN_STEPS if case["mode"] == "open" else ik_lab.CLOSED_STEPS
    u = np.asarray(case["u"], dtype=float)
    side = np.cross(u, [0.3, 0.5, 0.8])
    side /= np.linalg.norm(side)
    pos = np.zeros((end + 1, 3))
    rot = np.tile(np.eye(3), (end + 1, 1, 1))
    for t in range(end + 1):
        f = t / end
        if case["kind"] == "translation":
            dist = 0.08 if (case["mode"] == "open" or reach) else 0.04
            pos[t] = f * dist * u + f * lateral * side
            rot[t] = ik_lab.rotvec_to_matrix(f * rot_leak * side)
        else:
            ang = 0.4 if (case["mode"] == "open" or reach) else 0.2
            rot[t] = ik_lab.rotvec_to_matrix(f * ang * u)
            pos[t] = f * leak * side
    jp = np.tile(np.asarray(case["joint_pos"], dtype=float), (end + 1, 1))
    return pos, rot, jp


LOWER = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
UPPER = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])


def fake_summary(term: str, jac_lin_rel: float, leak_m: float, **over) -> dict:
    rows = []
    for c in ik_lab.cases():
        pos, rot, jp = straight_path(c, leak=leak_m)
        m = ik_lab.case_metrics(c, pos, rot, jp, LOWER, UPPER)
        rows.append({k: c[k] for k in ("mode", "pose", "command", "kind", "axis_class")} | m)
    err = {
        "lin_rel": jac_lin_rel,
        "lin_max_abs": jac_lin_rel / 2,
        "ang_rel": 1e-4,
        "ang_max_abs": 1e-4,
    }
    poses = {
        name: {
            "start_joint_pos": list(q),
            "tilt_from_home_deg": 0.0 if name == "home" else 40.0,
            "jacobian": {
                "term_vs_numerical": dict(err),
                "stock_formula_vs_numerical": dict(err),
                "corrected_formula_vs_numerical": dict(err),
                "term_vs_own_formula_max_abs": 0.0,
            },
        }
        for name, q in ik_lab.POSES.items()
    }
    s = {
        "task": ik_lab.TASK,
        "term": term,
        "seed": 0,
        "commit": "abcdef012345",
        "device": "cuda:0",
        "term_class": ik_lab.STOCK_CLASS if term == "stock" else ik_lab.CORRECTED_CLASS,
        "finite": True,
        "max_contact_force_n": 0.0,
        "start_joint_err": 1e-6,
        "poses": poses,
        "cases": rows,
    }
    s.update(over)
    return s


def good_pair():
    return fake_summary("stock", 0.35, 0.060), fake_summary("corrected", 0.002, 0.001)


# ---------------------------------------------------------------------- cases
class CasesTest(unittest.TestCase):
    def test_every_command_and_pose_in_both_modes(self):
        cases = ik_lab.cases()
        self.assertEqual(len(cases), 2 * 5 * 16)
        self.assertEqual(len({(c["mode"], c["pose"], c["command"]) for c in cases}), len(cases))
        cmds = ik_lab.commands()
        self.assertEqual(sum(c["kind"] == "translation" for c in cmds), 6)
        self.assertEqual(sum(c["axis_class"] == "horizontal" for c in cmds), 8)
        self.assertEqual(sum(c["axis_class"] == "vertical" for c in cmds), 2)
        for c in cmds:
            self.assertAlmostEqual(float(np.linalg.norm(c["u"])), 1.0, places=12)
            if c["axis_class"] == "horizontal":
                self.assertEqual(c["u"][2], 0.0)
        # every direction has its opposite
        us = {tuple(np.round(c["u"], 9)) for c in cmds if c["kind"] == "rotation"}
        self.assertTrue(all(tuple(np.round(-np.array(u), 9) + 0.0) in us for u in us))

    def test_poses_are_home_hold_and_three_tilted(self):
        self.assertEqual(list(ik_lab.POSES), ["home", "hold", "tilt_j6", "tilt_j5", "tilt_mixed"])
        self.assertEqual(ik_lab.HOME, (0.0, -0.569, 0.0, -2.810, 0.0, 3.037, 0.741))
        import primitive_lab  # the Pilot A hold pose, not a copy that can drift

        self.assertEqual(ik_lab.HOLD, primitive_lab.HOLD_JOINT_POS)
        for q in ik_lab.POSES.values():
            self.assertTrue(
                np.all(np.array(q) > LOWER + 0.2) and np.all(np.array(q) < UPPER - 0.2), q
            )

    def test_the_rule_is_the_one_written_before_the_run(self):
        self.assertEqual(
            ik_lab.tolerance(),
            {
                "jac_ok": 0.02,
                "jac_wrong": 0.10,
                "leak_mm": 10.0,
                "leak_ratio": 0.5,
                "tilt_deg": 15.0,
                "min_tilted_poses": 2,
                "start_joint": 1e-4,
                "contact_n": 0.01,
                "self_jac": 1e-5,
            },
        )

    def test_test_split_seeds_are_refused(self):
        ik_lab.check_seed(0)
        ik_lab.check_seed(1_999_999)
        for seed in (2_000_000, 3_000_000, 5_500_000, -1):
            with self.assertRaises(ValueError):
                ik_lab.check_seed(seed)


class RotationTest(unittest.TestCase):
    def test_rotvec_roundtrip_and_quaternion(self):
        rng = np.random.default_rng(3)
        for _ in range(50):
            v = rng.normal(size=3)
            v *= rng.uniform(0.0, 3.1) / np.linalg.norm(v)
            np.testing.assert_allclose(
                ik_lab.matrix_to_rotvec(ik_lab.rotvec_to_matrix(v)), v, atol=1e-9
            )
        np.testing.assert_allclose(
            ik_lab.quat_to_matrix((0, 0, math.sin(0.3), math.cos(0.3))),
            ik_lab.rotvec_to_matrix((0, 0, 0.6)),
            atol=1e-12,
        )
        v = np.array([math.pi, 0, 0])
        np.testing.assert_allclose(
            np.abs(ik_lab.matrix_to_rotvec(ik_lab.rotvec_to_matrix(v))), v, atol=1e-6
        )

    def test_rotation_between_is_left_multiplied(self):
        A = ik_lab.rotvec_to_matrix((0.2, -0.4, 0.1))
        d = np.array([0.0, 0.3, 0.0])
        np.testing.assert_allclose(
            ik_lab.rotation_between(A, ik_lab.rotvec_to_matrix(d) @ A), d, atol=1e-12
        )


class MetricsTest(unittest.TestCase):
    def case(self, mode, command):
        return next(c for c in ik_lab.cases() if c["mode"] == mode and c["command"] == command)

    def test_open_translation(self):
        c = self.case("open", "t+x")
        m = ik_lab.case_metrics(c, *straight_path(c, lateral=0.006, rot_leak=0.05), LOWER, UPPER)
        self.assertAlmostEqual(m["along_mm"], 80.0, places=6)
        self.assertAlmostEqual(m["lateral_mm"], 6.0, places=6)
        self.assertAlmostEqual(m["direction_err_deg"], math.degrees(math.atan2(6, 80)), places=6)
        self.assertAlmostEqual(m["rot_leak_deg"], math.degrees(0.05), places=6)

    def test_open_rotation_leak(self):
        c = self.case("open", "r+h045")
        m = ik_lab.case_metrics(c, *straight_path(c, leak=0.03), LOWER, UPPER)
        self.assertAlmostEqual(m["about_deg"], math.degrees(0.4), places=6)
        self.assertAlmostEqual(m["leak_mm"], 30.0, places=6)
        self.assertAlmostEqual(m["leak_peak_mm"], 30.0, places=6)
        self.assertAlmostEqual(m["leak_mm_per_rad"], 75.0, places=6)
        self.assertLess(m["off_axis_deg"], 1e-6)
        clean = ik_lab.case_metrics(c, *straight_path(c), LOWER, UPPER)
        self.assertEqual(clean["leak_mm"], 0.0)

    def test_open_metrics_ignore_the_steps_after_the_command_stops(self):
        c = self.case("open", "r+h000")
        pos, rot, jp = straight_path(c)
        tail = ik_lab.CLOSED_STEPS - ik_lab.OPEN_STEPS
        pos = np.concatenate([pos, np.full((tail, 3), 9.0)])
        rot = np.concatenate([rot, np.tile(rot[-1], (tail, 1, 1))])
        jp = np.concatenate([jp, np.tile(UPPER, (tail, 1))])
        m = ik_lab.case_metrics(c, pos, rot, jp, LOWER, UPPER)
        self.assertEqual(m["leak_mm"], 0.0)
        self.assertEqual(m["joints_at_limit"], [])

    def test_closed_reach_and_miss(self):
        for command in ("t-z", "r-v"):
            c = self.case("closed", command)
            m = ik_lab.case_metrics(c, *straight_path(c), LOWER, UPPER)
            self.assertLess(m["pos_err_mm"], 1e-6)
            self.assertLess(m["rot_err_deg"], 1e-6)
            self.assertGreater(m["steps_to_reach"], 0)
            miss = ik_lab.case_metrics(c, *straight_path(c, reach=False), LOWER, UPPER)
            self.assertEqual(miss["steps_to_reach"], -1)
            if c["kind"] == "translation":
                self.assertAlmostEqual(miss["pos_err_mm"], 40.0, places=6)
            else:
                self.assertAlmostEqual(miss["rot_err_deg"], math.degrees(0.2), places=6)

    def test_closed_rotation_path_deviation_is_the_tcp_displacement(self):
        c = self.case("closed", "r+h090")
        m = ik_lab.case_metrics(c, *straight_path(c, leak=0.02), LOWER, UPPER)
        self.assertAlmostEqual(m["path_dev_mm"], 20.0, places=6)
        self.assertAlmostEqual(m["pos_err_mm"], 20.0, places=6)

    def test_joint_margins_name_the_joint_at_its_limit(self):
        c = self.case("open", "r+h000")
        pos, rot, jp = straight_path(c)
        jp[20, 5] = UPPER[5] - 0.004
        m = ik_lab.case_metrics(c, pos, rot, jp, LOWER, UPPER)
        self.assertAlmostEqual(m["margin_j6_rad"], 0.004, places=9)
        self.assertEqual((m["margin_joint"], m["joints_at_limit"]), (6, [6]))
        self.assertAlmostEqual(m["margin_min_rad"], 0.004, places=9)

    def test_short_path_is_refused(self):
        c = self.case("closed", "t+x")
        pos, rot, jp = straight_path(c)
        with self.assertRaises(ValueError):
            ik_lab.case_metrics(c, pos[:-1], rot[:-1], jp[:-1], LOWER, UPPER)

    def test_jacobian_errors_and_numerical_jacobian(self):
        J = np.arange(42, dtype=float).reshape(6, 7) + 1
        e = ik_lab.jacobian_errors(J, J)
        self.assertEqual((e["lin_rel"], e["ang_rel"]), (0.0, 0.0))
        K = J.copy()
        K[:3] *= 1.1
        e = ik_lab.jacobian_errors(K, J)
        self.assertAlmostEqual(e["lin_rel"], 0.1, places=12)
        self.assertEqual(e["ang_rel"], 0.0)
        # one revolute joint about z through the origin, TCP at (0.3, 0, 0)
        eps = ik_lab.FD_EPS

        def tcp(q):
            R = ik_lab.rotvec_to_matrix((0, 0, q))
            return R @ np.array([0.3, 0, 0]), R

        Jn = ik_lab.numerical_jacobian([tcp(eps)], [tcp(-eps)], eps)
        np.testing.assert_allclose(Jn[:, 0], [0, 0.3, 0, 0, 0, 1], atol=1e-5)


class VerdictTest(unittest.TestCase):
    def test_confirmed(self):
        c = ik_lab.compare(*good_pair())
        self.assertTrue(c["valid"], c["problems"])
        self.assertEqual(c["verdict"], "CONFIRMED")
        self.assertTrue(all(r.startswith("met: ") for r in c["reasons"]))
        self.assertAlmostEqual(c["stock"]["open_rot_horizontal_leak_mm_median"], 60.0, places=6)
        self.assertIn("FRANKA_IK_VERDICT: CONFIRMED", ik_lab.format_comparison(c))

    def test_not_confirmed_when_the_stock_jacobian_is_right(self):
        c = ik_lab.compare(
            fake_summary("stock", 0.004, 0.001), fake_summary("corrected", 0.004, 0.001)
        )
        self.assertEqual((c["valid"], c["verdict"]), (True, "NOT_CONFIRMED"))

    def test_inconclusive_at_each_threshold(self):
        for stock, corr in (
            ((0.35, 0.009), (0.002, 0.001)),  # wrong Jacobian, but the TCP moves under 10 mm
            ((0.35, 0.060), (0.002, 0.040)),  # corrected leak above half the stock's
            ((0.35, 0.060), (0.05, 0.001)),  # the corrected Jacobian is not right either
            ((0.06, 0.060), (0.002, 0.001)),  # stock between "ok" and "wrong"
        ):
            c = ik_lab.compare(fake_summary("stock", *stock), fake_summary("corrected", *corr))
            self.assertEqual((c["valid"], c["verdict"]), (True, "INCONCLUSIVE"), (stock, corr))
            self.assertTrue(any(r.startswith("NOT met: ") for r in c["reasons"]))

    def test_one_good_pose_does_not_confirm_or_clear(self):
        s, k = good_pair()
        s["poses"]["hold"]["jacobian"]["term_vs_numerical"]["lin_rel"] = 0.01
        self.assertEqual(ik_lab.compare(s, k)["verdict"], "INCONCLUSIVE")

    def test_boundaries(self):
        s, k = fake_summary("stock", 0.10, 0.010), fake_summary("corrected", 0.02, 0.005)
        self.assertEqual(ik_lab.compare(s, k)["verdict"], "CONFIRMED")
        s, k = fake_summary("stock", 0.02, 0.010), fake_summary("corrected", 0.02, 0.005)
        self.assertEqual(ik_lab.compare(s, k)["verdict"], "NOT_CONFIRMED")

    def test_invalid_pairs_are_inconclusive_and_say_why(self):
        def broken(**edit):
            s, k = good_pair()
            for path, value in edit.items():
                who, key = path.split("__")
                (s if who == "s" else k)[key] = value
            return ik_lab.compare(s, k)

        for edit, word in (
            ({"k__commit": "ffffff000000"}, "commit differs"),
            (
                {"s__commit": "abcdef012345-dirty", "k__commit": "abcdef012345-dirty"},
                "clean commit",
            ),
            ({"k__seed": 7}, "seed differs"),
            ({"s__seed": 2_000_000, "k__seed": 2_000_000}, "test splits"),
            ({"s__device": "cpu"}, "not the GPU"),
            ({"s__term_class": ik_lab.CORRECTED_CLASS}, "expected"),
            ({"k__term_class": ik_lab.STOCK_CLASS}, "expected"),
            ({"s__max_contact_force_n": 0.5}, "contact force"),
            ({"k__finite": False}, "non-finite"),
            ({"s__start_joint_err": 0.01}, "start joints"),
            ({"s__task": "Isaac-Lift-Cube-Franka-v0"}, "task"),
        ):
            c = broken(**edit)
            self.assertEqual((c["valid"], c["verdict"]), (False, "INCONCLUSIVE"), edit)
            self.assertTrue(any(word in p for p in c["problems"]), (edit, c["problems"]))

    def test_swapped_missing_or_edited_runs(self):
        s, k = good_pair()
        self.assertFalse(ik_lab.compare(k, s)["valid"])
        s2 = copy.deepcopy(s)
        s2["cases"] = s2["cases"][:-1]
        self.assertFalse(ik_lab.compare(s2, k)["valid"])
        s3 = copy.deepcopy(s)
        s3["cases"][5]["leak_mm"] = float("nan") if "leak_mm" in s3["cases"][5] else None
        s3["cases"][7]["margin_min_rad"] = float("inf")
        self.assertFalse(ik_lab.compare(s3, k)["valid"])
        s4 = copy.deepcopy(s)
        s4["poses"]["hold"]["jacobian"]["term_vs_own_formula_max_abs"] = 1e-3
        self.assertFalse(ik_lab.compare(s4, k)["valid"])

    def test_start_joints_must_match_between_the_runs_and_poses_must_be_tilted(self):
        s, k = good_pair()
        k["poses"]["tilt_j5"]["start_joint_pos"][3] += 0.001
        c = ik_lab.compare(s, k)
        self.assertFalse(c["valid"])
        self.assertTrue(any("start joints differ" in p for p in c["problems"]))
        s, k = good_pair()
        for name in ("hold", "tilt_j6", "tilt_j5"):
            s["poses"][name]["tilt_from_home_deg"] = 5.0
        c = ik_lab.compare(s, k)
        self.assertFalse(c["valid"])
        self.assertTrue(any("from home" in p for p in c["problems"]))

    def test_cli_writes_the_comparison(self):
        with tempfile.TemporaryDirectory() as d:
            s, k = good_pair()
            (Path(d) / "s.json").write_text(json.dumps(s))
            (Path(d) / "k.json").write_text(json.dumps(k))
            r = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "ik_lab.py"),
                    f"{d}/s.json",
                    f"{d}/k.json",
                    "--out",
                    f"{d}/c.json",
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("FRANKA_IK_VERDICT: CONFIRMED", r.stdout)
            self.assertEqual(json.loads((Path(d) / "c.json").read_text())["verdict"], "CONFIRMED")
            r = subprocess.run(
                [sys.executable, str(HERE / "ik_lab.py"), f"{d}/k.json", f"{d}/s.json"],
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(r.returncode, 1)
            self.assertIn("INCONCLUSIVE", r.stdout)


# -------------------------------------------------------------- host wrappers
@unittest.skipUnless(
    (SCRIPTS / "franka_ik_check.sh").is_file(), "scripts/ not mounted (in-image run)"
)
class WrapperTest(unittest.TestCase):
    def run_sh(self, *argv, env=None):
        return subprocess.run(
            ["bash", str(SCRIPTS / "franka_ik_check.sh"), *argv],
            capture_output=True,
            text=True,
            timeout=60,
            env={**os.environ, **(env or {})},
        )

    def test_dry_run_runs_both_terms_from_the_tree(self):
        r = self.run_sh("--dry-run", "--label", "t1", env={"NAS_CHECKPOINTS": "/nowhere"})
        self.assertEqual(r.returncode, 0, r.stderr)
        runs = [ln for ln in r.stdout.splitlines() if ln.startswith("dry run: docker")]
        self.assertEqual(len(runs), 2)
        for line, term in zip(runs, ("stock", "corrected")):
            self.assertIn(f"--term {term} --seed 0", line)
            self.assertIn(f"--out /checkpoints/isaaclab/ik/t1_seed0_{term}.json", line)
            self.assertIn("/opt/brainstack-tree/isaaclab/franka_ik_check.py --headless", line)
            self.assertIn("--gpus all", line)
            self.assertIn("-v /nowhere:/checkpoints", line)
            for d in ("isaaclab", "isaac", "synergy"):
                self.assertIn(f"/{d}:/opt/brainstack-tree/{d}:ro", line)
            self.assertNotIn("--device", line)  # robolab-docker refuses any --device token

    def test_refusals(self):
        for argv in (
            ["--seed", "2000000"],
            ["--seed", "5000000"],
            ["--seed", "x"],
            ["--terms", "both"],
            ["--label", "a b"],
            ["--label", "a_b"],
            ["--timeout", "0"],
            ["--nope"],
        ):
            r = self.run_sh("--dry-run", *argv)
            self.assertEqual(r.returncode, 2, argv)
        self.assertIn(
            "test splits are never used", self.run_sh("--dry-run", "--seed", "2000000").stderr
        )

    def test_one_term_and_val_seed(self):
        r = self.run_sh("--dry-run", "--terms", "corrected", "--seed", "1000003")
        self.assertEqual(r.returncode, 0, r.stderr)
        runs = [ln for ln in r.stdout.splitlines() if ln.startswith("dry run: docker")]
        self.assertEqual(len(runs), 1)
        self.assertIn("--term corrected --seed 1000003", runs[0])


@unittest.skipUnless(
    (SCRIPTS / "franka_ik_track.py").is_file(), "scripts/ not mounted (in-image run)"
)
class TrackTest(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(SCRIPTS))
        import franka_ik_track

        self.t = franka_ik_track
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)

    def write(self, stock=None, corrected=None, commit="abcdef012345", ok=True, seed=0):
        s, k = good_pair()
        summaries = {"stock": stock or s, "corrected": corrected or k}
        (self.d / "logs").mkdir(exist_ok=True)
        (self.d / "store/isaaclab/ik").mkdir(parents=True, exist_ok=True)
        for term, summary in summaries.items():
            summary = {**summary, "commit": commit, "seed": seed}
            (self.d / f"store/isaaclab/ik/lab_seed{seed}_{term}.json").write_text(
                json.dumps(summary)
            )
            (self.d / f"logs/franka_ik_check_lab_{term}.log").write_text(
                "noise\n"
                + (f"FRANKA_IK_CHECK_OK: term={term} cases=160\n" if ok else "")
                + "FRANKA_IK_CHECK_WALL_S: 61\n"
                + f"FRANKA_IK_CHECK_RUN: label=lab term={term} seed={seed} commit={commit} "
                + f"out=/checkpoints/isaaclab/ik/lab_seed{seed}_{term}.json\n"
            )

    def call(self):
        return subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "franka_ik_track.py"),
                "--label",
                "lab",
                "--print",
                "--log-dir",
                str(self.d / "logs"),
                "--store",
                str(self.d / "store"),
                "--task-id",
                "t_x",
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )

    def test_argv_holds_both_terms_the_verdict_and_the_tags(self):
        self.write()
        r = self.call()
        self.assertEqual(r.returncode, 0, r.stderr)
        argv = json.loads(r.stdout)
        pairs = {argv[i + 1] for i, a in enumerate(argv) if a in ("--tag", "--metric", "--param")}
        for want in (
            "git_commit=abcdef012345",
            "device=rtx5090",
            "split=none",
            "prereg=none",
            "seed=0",
            "verdict=CONFIRMED",
            "task_id=t_x",
            "embodiment=franka",
            "wall_s=122",
            "tol_leak_mm=10.0",
            "tol_jac_wrong=0.1",
            "cases_per_term=160",
        ):
            self.assertIn(want, pairs)
        metrics = {p.split("=")[0] for p in pairs}
        for term in ("stock", "corrected"):
            for k in (
                "jac_lin_rel_home",
                "jac_lin_rel_tilt_mixed",
                "open_rot_horizontal_leak_mm_median",
                "margin_j6_min_rad",
                "closed_rot_pos_err_mm_max",
            ):
                self.assertIn(f"{term}_{k}", metrics)
        self.assertEqual(argv[argv.index("--experiment") + 1], "synergy/w1/franka-ik-check")
        arts = [argv[i + 1] for i, a in enumerate(argv) if a == "--artifact"]
        self.assertEqual(
            arts,
            [
                "/checkpoints/isaaclab/ik/lab_seed0_stock.json",
                "/checkpoints/isaaclab/ik/lab_seed0_stock_paths.npz",
                "/checkpoints/isaaclab/ik/lab_seed0_corrected.json",
                "/checkpoints/isaaclab/ik/lab_seed0_corrected_paths.npz",
                "logs/franka_ik_compare_lab.json",
            ],
        )

    def test_refused(self):
        self.write(ok=False)
        self.assertEqual(self.call().returncode, 2)
        self.write(commit="abcdef012345-dirty")
        r = self.call()
        self.assertEqual(r.returncode, 2)
        self.assertIn("clean commit", r.stderr)
        self.write(stock=fake_summary("stock", 0.35, 0.06, max_contact_force_n=3.0))
        r = self.call()
        self.assertEqual(r.returncode, 2)
        self.assertIn("not valid", r.stderr)
        self.write()
        (self.d / "logs/franka_ik_check_lab_corrected.log").unlink()
        self.assertEqual(self.call().returncode, 2)

    def test_runs_on_different_commits_or_a_swapped_log_are_refused(self):
        self.write()
        log = self.d / "logs/franka_ik_check_lab_corrected.log"
        log.write_text(log.read_text().replace("commit=abcdef012345", "commit=000000111111"))
        r = self.call()
        self.assertEqual(r.returncode, 2)
        self.assertIn("differ in commit", r.stderr)
        self.write()
        log.write_text((self.d / "logs/franka_ik_check_lab_stock.log").read_text())
        self.assertEqual(self.call().returncode, 2)

    def test_summary_of_another_run_is_refused(self):
        self.write()
        f = self.d / "store/isaaclab/ik/lab_seed0_stock.json"
        f.write_text(json.dumps({**json.loads(f.read_text()), "commit": "999999999999"}))
        r = self.call()
        self.assertEqual(r.returncode, 2)
        self.assertIn("not of the run in its log", r.stderr)


# ---------------------------------------------------------------- image half
def _random_chain(rng, dof=7):
    """A random serial chain of revolute joints: (axis, origin) of each joint in its parent."""
    joints = []
    for _ in range(dof):
        axis = rng.normal(size=3)
        joints.append(
            (
                axis / np.linalg.norm(axis),
                rng.uniform(-0.3, 0.3, size=3),
                ik_lab.rotvec_to_matrix(rng.normal(size=3)),
            )
        )
    return joints


def _chain_fk(joints, q):
    """Root-frame (R, p) of the last body, and each joint's world axis and position."""
    R, p = np.eye(3), np.zeros(3)
    axes, points = [], []
    for (axis, origin, R_fixed), qi in zip(joints, q):
        p = p + R @ origin
        R = R @ R_fixed
        axes.append(R @ axis)
        points.append(p.copy())
        R = R @ ik_lab.rotvec_to_matrix(qi * axis)
    return R, p, axes, points


def _matrix_to_quat_xyzw(R):
    v = ik_lab.matrix_to_rotvec(R)
    a = float(np.linalg.norm(v))
    if a < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    return np.concatenate([math.sin(a / 2) * v / a, [math.cos(a / 2)]])


@unittest.skipUnless(HAVE_ISAACLAB, "isaaclab not importable (host) — runs in brainstack-isaaclab")
class OffsetJacobianTest(unittest.TestCase):
    def setUp(self):
        import torch

        import ik_actions

        self.torch, self.ik = torch, ik_actions

    def chain_case(self, seed, offset):
        """(body Jacobian, body quat, analytic-free numerical TCP Jacobian, body R) of one state."""
        rng = np.random.default_rng(seed)
        joints = _random_chain(rng)
        q = rng.uniform(-1.5, 1.5, size=7)
        R, p, axes, points = _chain_fk(joints, q)
        J = np.zeros((6, 7))
        for j in range(7):
            J[:3, j] = np.cross(axes[j], p - points[j])
            J[3:, j] = axes[j]
        eps = 1e-6
        plus, minus = [], []
        for j in range(7):
            for sign, store in ((1, plus), (-1, minus)):
                d = np.zeros(7)
                d[j] = sign * eps
                Rj, pj, _, _ = _chain_fk(joints, q + d)
                store.append((pj + Rj @ offset, Rj))
        return J, R, ik_lab.numerical_jacobian(plus, minus, eps)

    def test_matches_the_numerical_tcp_jacobian_and_needs_the_body_rotation(self):
        # Random chains, so the body's orientation in the root frame is never the identity:
        # the corrected formula must equal a finite difference of the TCP itself, and the
        # same formula WITHOUT the body-to-root rotation (beta2's) must not.
        torch = self.torch
        for seed, offset in (
            (1, (0.0, 0.0, 0.107)),
            (2, (0.0, 0.0, 0.1034)),
            (3, (0.185, 0.0, -0.009)),
            (4, (0.05, -0.08, 0.12)),
        ):
            r = np.array(offset)
            J, R, J_num = self.chain_case(seed, r)
            self.assertGreater(np.linalg.norm(ik_lab.matrix_to_rotvec(R)), 0.3)  # non-identity
            quat = torch.tensor(_matrix_to_quat_xyzw(R))[None]
            out = self.ik.offset_jacobian(torch.tensor(J)[None], quat, torch.tensor(r)).numpy()[0]
            np.testing.assert_allclose(out[:3], J_num[:3], atol=1e-6)
            np.testing.assert_allclose(out[3:], J_num[3:], atol=1e-6)
            np.testing.assert_array_equal(out[3:], J[3:])  # angular rows untouched
            self.assertLess(ik_lab.jacobian_errors(out, J_num)["lin_rel"], 1e-6)
            # the rotation removed = the identity quaternion = the stock formula
            identity = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float64)
            unrotated = self.ik.offset_jacobian(
                torch.tensor(J)[None], identity, torch.tensor(r)
            ).numpy()[0]
            skew = np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
            np.testing.assert_allclose(unrotated[:3], J[:3] - skew @ J[3:], atol=1e-12)
            self.assertGreater(
                ik_lab.jacobian_errors(unrotated, J_num)["lin_rel"], ik_lab.TOL_JAC_OK
            )
            self.assertGreater(np.abs(unrotated[:3] - J_num[:3]).max(), 0.02)

    def test_term_method_uses_the_measured_body_rotation(self):
        # The action term's own method on a stand-in asset whose hand is rotated in the root
        # frame AND whose root is rotated in the world: a term that dropped
        # subtract_frame_transforms, or used the world orientation, would fail here.
        torch = self.torch
        r = np.array((0.0, 0.0, 0.107))
        J, R, J_num = self.chain_case(7, r)
        R_root = ik_lab.rotvec_to_matrix((0.2, -0.3, 0.9))

        class _W:
            def __init__(self, a):
                self.torch = torch.tensor(np.asarray(a))[None]

        class _Data:
            root_pos_w = _W([0.4, -0.2, 0.1])
            root_quat_w = _W(_matrix_to_quat_xyzw(R_root))
            body_pos_w = _W(np.zeros((2, 3)))
            body_quat_w = _W(np.stack([[0, 0, 0, 1.0], _matrix_to_quat_xyzw(R_root @ R)]))

        class _Asset:
            data = _Data()

        class _Term:
            jacobian_b = torch.tensor(J)[None]
            _asset = _Asset()
            _body_idx = 1
            _offset_pos = torch.tensor(r)[None]

            class cfg:
                body_offset = object()

        out = self.ik.TcpDifferentialIKAction._compute_frame_jacobian(_Term()).numpy()[0]
        np.testing.assert_allclose(out, J_num, atol=1e-6)
        _Term.cfg.body_offset = None
        self.assertIs(
            self.ik.TcpDifferentialIKAction._compute_frame_jacobian(_Term()), _Term.jacobian_b
        )

    def test_stock_formula_is_the_unrotated_one(self):
        # What "stock" means in the check: beta2's method, on the same stand-in, equals the
        # body-frame formula. If upstream ever fixes it, this fails and the term can go.
        torch = self.torch
        from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction

        r = np.array((0.0, 0.0, 0.107))
        J, R, J_num = self.chain_case(7, r)

        class _Term:
            jacobian_b = torch.tensor(J)[None]
            _offset_pos = torch.tensor(r)[None]
            _offset_rot = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float64)

            class cfg:
                body_offset = object()

        out = DifferentialInverseKinematicsAction._compute_frame_jacobian(_Term()).numpy()[0]
        skew = np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
        np.testing.assert_allclose(out[:3], J[:3] - skew @ J[3:], atol=1e-12)
        self.assertGreater(ik_lab.jacobian_errors(out, J_num)["lin_rel"], ik_lab.TOL_JAC_WRONG)


@unittest.skipUnless(HAVE_ISAACLAB, "isaaclab not importable (host) — runs in brainstack-isaaclab")
class OffsetRotationTest(unittest.TestCase):
    def test_identity_is_accepted(self):
        import ik_actions

        ik_actions.require_identity_offset_rot((0.0, 0.0, 0.0, 1.0))
        ik_actions.require_identity_offset_rot([0.0, 0.0, 0.0, -1.0])  # the same rotation
        ik_actions.require_identity_offset_rot((1e-8, 0.0, 0.0, 1.0))

    def test_any_other_rotation_raises_a_clear_error(self):
        import ik_actions

        for rot in (
            (0.0, 0.0, math.sin(0.4), math.cos(0.4)),
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 1e-3, 1.0),
            (1.0, 0.0, 0.0, 1.0),
            (0.0, 0.0, 1.0),
        ):
            with self.assertRaises(ValueError) as ctx:
                ik_actions.require_identity_offset_rot(rot)
            self.assertIn("body_offset.rot", str(ctx.exception))

    def test_the_term_refuses_a_rotated_offset_before_it_touches_the_env(self):
        import ik_actions
        from isaaclab.envs.mdp.actions.actions_cfg import (
            DifferentialInverseKinematicsActionCfg as Cfg,
        )

        class _Cfg:
            body_offset = Cfg.OffsetCfg(pos=(0.0, 0.0, 0.107), rot=(0.0, 0.0, 0.7071068, 0.7071068))

        with self.assertRaises(ValueError) as ctx:
            ik_actions.TcpDifferentialIKAction(_Cfg(), None)
        self.assertIn("identity", str(ctx.exception))
        self.assertEqual(
            tuple(Cfg.OffsetCfg().rot), ik_actions.IDENTITY_QUAT_XYZW
        )  # beta2 is (x, y, z, w)


def _resolve(class_type):
    """beta2 configs name a term class lazily, as a "module:Class" string."""
    from isaaclab.utils.string import string_to_callable

    return string_to_callable(class_type) if isinstance(class_type, str) else class_type


@unittest.skipUnless(HAVE_ISAACLAB, "isaaclab not importable (host) — runs in brainstack-isaaclab")
class OneImplementationTest(unittest.TestCase):
    def test_z1_and_primitive_terms_are_this_class(self):
        from isaaclab.utils.string import string_to_callable

        import ik_actions
        import primitive_mdp
        import z1_mdp

        self.assertIs(z1_mdp.TcpDifferentialIKAction, ik_actions.TcpDifferentialIKAction)
        self.assertIs(z1_mdp.offset_jacobian, ik_actions.offset_jacobian)
        self.assertTrue(
            issubclass(primitive_mdp.TcpDeltaPoseAction, ik_actions.TcpDifferentialIKAction)
        )
        self.assertIs(
            string_to_callable(ik_lab.CORRECTED_CLASS_TYPE), ik_actions.TcpDifferentialIKAction
        )
        self.assertIs(
            string_to_callable("z1_mdp:TcpDifferentialIKAction"), ik_actions.TcpDifferentialIKAction
        )
        cls = ik_actions.TcpDifferentialIKAction
        self.assertEqual(f"{cls.__module__}.{cls.__qualname__}", ik_lab.CORRECTED_CLASS)
        self.assertNotIn("_compute_frame_jacobian", vars(primitive_mdp.TcpDeltaPoseAction))

    def test_the_stock_franka_ik_scene_is_what_the_check_assumes(self):
        import isaaclab_tasks  # noqa: F401
        from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction
        from isaaclab_tasks.utils import resolve_task_config

        cfg, _ = resolve_task_config(ik_lab.TASK, None)
        arm = cfg.actions.arm_action
        self.assertEqual(tuple(arm.body_offset.pos), (0.0, 0.0, 0.107))
        self.assertEqual(tuple(arm.body_offset.rot), (0.0, 0.0, 0.0, 1.0))
        self.assertEqual((arm.scale, arm.body_name), (0.5, "panda_hand"))
        self.assertTrue(arm.controller.use_relative_mode)
        self.assertIs(_resolve(arm.class_type), DifferentialInverseKinematicsAction)
        cls = DifferentialInverseKinematicsAction
        self.assertEqual(f"{cls.__module__}.{cls.__qualname__}", ik_lab.STOCK_CLASS)
        home = cfg.scene.robot.init_state.joint_pos
        self.assertEqual(tuple(home[f"panda_joint{i + 1}"] for i in range(7)), ik_lab.HOME)

    def test_check_config_switches_the_term_only(self):
        import isaaclab_tasks  # noqa: F401
        from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction
        from isaaclab_tasks.utils import resolve_task_config

        import franka_ik_check

        out = {}
        for term in ik_lab.TERMS:
            cfg, _ = resolve_task_config(ik_lab.TASK, None)
            franka_ik_check.configure(cfg, term, 3)
            self.assertEqual((cfg.scene.num_envs, cfg.seed), (160, 3))
            self.assertIsNone(cfg.terminations.object_dropping)
            out[term] = cfg.actions.arm_action
        self.assertIs(_resolve(out["stock"].class_type), DifferentialInverseKinematicsAction)
        self.assertEqual(out["corrected"].class_type, "ik_actions:TcpDifferentialIKAction")
        # the action manager CALLS class_type: a plain str here failed the first GPU run
        import ik_actions

        for term in ik_lab.TERMS:
            self.assertTrue(callable(out[term].class_type), term)
        with self.assertRaises(
            ValueError
        ):  # calling it builds the term, which checks its offset first
            bad = type("Cfg", (), {"body_offset": type("O", (), {"rot": (1.0, 0.0, 0.0, 0.0)})()})()
            out["corrected"].class_type(bad, None)
        self.assertIs(_resolve(out["corrected"].class_type), ik_actions.TcpDifferentialIKAction)
        a, b = out["stock"].to_dict(), out["corrected"].to_dict()
        a.pop("class_type"), b.pop("class_type")
        self.assertEqual(a, b)
        with self.assertRaises(ValueError):
            franka_ik_check.configure(resolve_task_config(ik_lab.TASK, None)[0], "other", 0)


@unittest.skipUnless(HAVE_ISAACLAB, "isaaclab not importable (host) — runs in brainstack-isaaclab")
class AdapterTermTest(unittest.TestCase):
    """synergy/franka_adapter.configure on the REAL stock scene config (D29)."""

    def cfg(self, **kw):
        import isaaclab_tasks  # noqa: F401
        from isaaclab_tasks.utils import resolve_task_config

        if str(REPO) not in sys.path:
            sys.path.insert(0, str(REPO))
        from synergy import franka_adapter

        cfg, _ = resolve_task_config(franka_adapter.TASK, None)
        before = cfg.actions.arm_action.to_dict()
        franka_adapter.configure(cfg, 0.8, 10.0, **kw)
        return franka_adapter, cfg, before

    def test_default_is_the_held_target_term_and_nothing_else_moves(self):
        # D39 (t_b178938a): the D34 term, with the stock scene's offset, scale, DLS and
        # controller, plus the D20 bound its config carries
        import primitive_lab
        import primitive_mdp

        fa, cfg, before = self.cfg()
        arm = cfg.actions.arm_action
        self.assertTrue(callable(arm.class_type))
        self.assertIs(_resolve(arm.class_type), primitive_mdp.TcpDeltaPoseAction)
        cls = primitive_mdp.TcpDeltaPoseAction
        self.assertEqual(f"{cls.__module__}.{cls.__qualname__}", fa.IK_TERMS["held"][1])
        self.assertEqual(fa.DEFAULT_IK_TERM, "held")
        after = arm.to_dict()
        self.assertEqual(tuple(after.pop("max_delta")), tuple(primitive_lab.ARM_MAX_DELTA))
        before.pop("class_type"), after.pop("class_type")
        self.assertEqual(after, before)
        self.assertEqual((tuple(arm.body_offset.pos), arm.scale), ((0.0, 0.0, 0.107), fa.IK_SCALE))
        self.assertTrue(arm.controller.use_relative_mode)

    def test_corrected_is_the_shared_corrected_term_and_nothing_else_moves(self):
        import ik_actions

        fa, cfg, before = self.cfg(ik_term="corrected")
        arm = cfg.actions.arm_action
        self.assertTrue(callable(arm.class_type))
        self.assertIs(_resolve(arm.class_type), ik_actions.TcpDifferentialIKAction)
        cls = ik_actions.TcpDifferentialIKAction
        self.assertEqual(f"{cls.__module__}.{cls.__qualname__}", fa.IK_TERMS["corrected"][1])
        self.assertEqual(fa.IK_TERMS["corrected"][0], ik_lab.CORRECTED_CLASS_TYPE)
        self.assertEqual(fa.TASK, ik_lab.TASK)
        after = arm.to_dict()
        before.pop("class_type"), after.pop("class_type")
        self.assertEqual(
            after, before
        )  # offset 0.107, scale 0.5, DLS, relative: the action's meaning
        self.assertEqual((tuple(arm.body_offset.pos), arm.scale), ((0.0, 0.0, 0.107), fa.IK_SCALE))

    def test_stock_is_kept_only_when_asked(self):
        from isaaclab.envs.mdp.actions.task_space_actions import (
            DifferentialInverseKinematicsAction as Stock,
        )

        fa, cfg, _ = self.cfg(ik_term="stock")
        self.assertIs(_resolve(cfg.actions.arm_action.class_type), Stock)
        self.assertEqual(f"{Stock.__module__}.{Stock.__qualname__}", fa.IK_TERMS["stock"][1])
        with self.assertRaises(ValueError):
            self.cfg(ik_term="pinv")

    def test_adapter_refuses_an_env_whose_term_is_not_the_one_asked_for(self):
        import ik_actions
        from isaaclab.envs.mdp.actions.task_space_actions import (
            DifferentialInverseKinematicsAction as Stock,
        )

        if str(REPO) not in sys.path:
            sys.path.insert(0, str(REPO))
        from synergy import franka_adapter as fa

        def fake_env(term_cls):
            import torch

            term = object.__new__(term_cls)
            robot = type(
                "R",
                (),
                {
                    "joint_names": [f"panda_joint{i}" for i in range(1, 8)]
                    + ["panda_finger_joint1", "panda_finger_joint2"]
                },
            )()
            scene = {"robot": robot, "object": None, "ee_frame": None, "contact_fingers": None}
            u = type("U", (), {})()
            u.scene = type("S", (dict,), {"env_origins": torch.zeros((1, 3))})(scene)
            u.device, u.step_dt = "cpu", 0.02
            u.action_manager = type("A", (), {"get_term": lambda self, name: term})()
            return type("E", (), {"unwrapped": u})()

        import primitive_mdp

        a = fa.FrankaLiftAdapter(fake_env(primitive_mdp.TcpDeltaPoseAction), 0.8)
        self.assertEqual((a.ik_term, a.ik_term_class), ("held", "primitive_mdp.TcpDeltaPoseAction"))
        a = fa.FrankaLiftAdapter(
            fake_env(ik_actions.TcpDifferentialIKAction), 0.8, ik_term="corrected"
        )
        self.assertEqual(
            (a.ik_term, a.ik_term_class), ("corrected", "ik_actions.TcpDifferentialIKAction")
        )
        self.assertEqual(
            fa.FrankaLiftAdapter(fake_env(Stock), 0.8, ik_term="stock").ik_term_class,
            fa.IK_TERMS["stock"][1],
        )
        for cls, term in (
            (Stock, "corrected"),
            (ik_actions.TcpDifferentialIKAction, "stock"),
            (primitive_mdp.TcpDeltaPoseAction, "corrected"),
            (ik_actions.TcpDifferentialIKAction, "held"),
            (Stock, "held"),
        ):
            with self.assertRaises(RuntimeError):
                fa.FrankaLiftAdapter(fake_env(cls), 0.8, ik_term=term)


@unittest.skipUnless(HAVE_ISAACLAB, "isaaclab not importable (host) — runs in brainstack-isaaclab")
class AdapterContractActionTest(unittest.TestCase):
    """D39 (t_b178938a): `FrankaLiftAdapter.contract_action` on the REAL held-target term
    (`primitive_mdp.TcpDeltaPoseAction` with Isaac Lab's own DifferentialIKController, the
    generator's scale 0.5) over a stand-in for the pose readings that sags each step: the
    expert's offset from the MEASURED pose reaches the same goal as before D39, the row is
    what the term applies (bounded), a re-anchoring term gets the offset unchanged, and the
    pre-D39 terms are not touched."""

    SAG = np.array([0.4e-3, -0.2e-3, -1.3e-4])  # m per step (D33 creep)
    TILT = np.array([0.0, 1.0e-3, 0.0])  # rad per step

    def setUp(self):
        import torch
        from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg

        import primitive_lab
        import primitive_mdp

        if str(REPO) not in sys.path:
            sys.path.insert(0, str(REPO))
        from synergy import franka_adapter as fa
        from synergy import primitives

        self.torch, self.fa, self.pr, self.lab = torch, fa, primitives, primitive_lab
        cls = primitive_mdp.TcpDeltaPoseAction
        term = cls.__new__(cls)  # no env: what __init__ builds, by hand (as HeldTargetTest)
        term._raw_actions = torch.zeros(1, 6)
        term._processed_actions = torch.zeros(1, 6)
        term._scale = torch.tensor(fa.IK_SCALE)
        term._max_delta = torch.tensor(primitive_lab.ARM_MAX_DELTA).expand(1, 6)
        term._ik_controller = DifferentialIKController(
            DifferentialIKControllerCfg(
                command_type="pose", use_relative_mode=True, ik_method="dls"
            ),
            1,
            "cpu",
        )
        term._init_hold(1, "cpu")
        self.pos = np.array([0.45, 0.02, 0.40])
        self.quat = primitives.quat_from_rotvec(np.array([3.0, 0.2, 0.0]))
        measured = lambda: (  # noqa: E731
            torch.tensor(self.pos[None], dtype=torch.float32),
            torch.tensor(self.quat[None], dtype=torch.float32),
        )
        term._fresh_frame_pose = measured
        term._compute_frame_pose = measured  # after a physics step the cache is current
        self.term = term
        ad = object.__new__(fa.FrankaLiftAdapter)
        ad.torch, ad.dev, ad.ik_term = torch, "cpu", "held"
        ad.u = type("U", (), {})()
        ad.u.action_manager = type("A", (), {"get_term": lambda s, name: term})()
        self.ad = ad

    def send(self, action):
        """What `_step_env` does with the arm part: / 0.5 into the term (x 0.5, bounded)."""
        a = np.asarray(action, dtype=np.float32)
        self.term.process_actions(self.torch.tensor(a[None, :6] / self.fa.IK_SCALE))
        self.pos = self.pos + self.SAG
        self.quat = self.pr.quat_mul(self.pr.quat_from_rotvec(self.TILT), self.quat)

    def target(self):
        c = self.term._ik_controller
        return c.ee_pos_des.numpy()[0].astype(float), c.ee_quat_des.numpy()[0].astype(float)

    def same_rotation(self, q1, q2, atol=1e-4):
        self.assertGreater(abs(float(np.dot(q1, q2))), 1.0 - atol)

    def test_an_expert_offset_reaches_the_measured_pose_plus_the_offset(self):
        for _ in range(40):
            self.send(np.zeros(7))  # the term's own zero: anchors, then holds
        lead = np.linalg.norm(self.target()[0] - self.pos)
        self.assertGreater(lead, 5e-3)  # the arm sagged > 5 mm under the held target
        offset = np.array([0.02, -0.01, 0.005, 0.03, -0.05, 0.1, 1.0], dtype=np.float32)
        meas_pos, meas_quat = self.pos.copy(), self.quat.copy()
        row = self.ad.contract_action(offset)
        self.assertEqual(row[6], 1.0)  # the gripper is not touched
        self.assertGreater(float(np.abs(row[:3] - offset[:3]).max()), 5e-3)  # not the raw offset
        self.send(row)
        pos, quat = self.target()
        np.testing.assert_allclose(pos, meas_pos + offset[:3], atol=1e-5)
        goal = self.pr.quat_mul(self.pr.quat_from_rotvec(offset[3:6].astype(float)), meas_quat)
        self.same_rotation(quat, goal)

    def test_a_zero_contract_action_holds_and_a_zero_offset_retargets_the_measured_pose(self):
        self.send(self.ad.contract_action(np.zeros(7)))
        anchor = self.target()[0]
        for _ in range(30):
            self.send(np.zeros(7))  # the term's own zero: held
        np.testing.assert_allclose(self.target()[0], anchor, atol=1e-6)
        meas = self.pos.copy()
        self.send(self.ad.contract_action(np.zeros(7)))  # an expert's "stay where you are"
        np.testing.assert_allclose(self.target()[0], meas, atol=1e-5)

    def test_a_reanchoring_term_gets_the_offset_unchanged_and_the_bound_holds(self):
        offset = np.array([0.01, 0.0, -0.02, 0.0, 0.1, 0.0, 0.0], dtype=np.float32)
        self.assertTrue(bool(self.term._anchor.all()))
        np.testing.assert_array_equal(self.ad.contract_action(offset), offset)
        self.send(offset)
        big = np.array([1.0, -1.0, 0.0, 0.0, 0.0, 2.0, 0.0], dtype=np.float32)
        row = self.ad.contract_action(big)
        bound = np.asarray(self.lab.ARM_MAX_DELTA, dtype=np.float32)
        self.assertTrue(np.all(np.abs(row[:6]) <= bound + 1e-7))
        self.assertEqual((row[0], row[1], row[5]), (bound[0], -bound[1], bound[5]))

    def test_the_pre_d39_terms_are_not_touched(self):
        offset = np.array([0.01, 0.0, -0.02, 0.0, 0.1, 0.0, 1.0], dtype=np.float32)
        for term in ("corrected", "stock"):
            self.ad.ik_term = term
            self.ad.u.action_manager = None  # never read
            np.testing.assert_array_equal(self.ad.contract_action(offset), offset)


if __name__ == "__main__":
    if REQUIRE_ISAACLAB and not HAVE_ISAACLAB:
        print("ik offline: FAIL — --require-isaaclab but isaaclab is not importable")
        sys.exit(1)
    program = unittest.main(exit=False, verbosity=1)
    ok = program.result.wasSuccessful()
    print(
        "ik offline: "
        + ("all checks passed" if ok else "FAILED")
        + ("" if HAVE_ISAACLAB else " (Isaac Lab half needs the image)")
    )
    sys.exit(0 if ok else 1)
