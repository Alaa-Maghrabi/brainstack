"""Offline (no GPU, no Kit) checks of the Z1 + gripper Isaac Lab import and IK env.

    python3 isaaclab/test_z1_offline.py                         # host: numpy half
    isaaclab.sh -p /opt/brainstack-tree/isaaclab/test_z1_offline.py --require-isaaclab
                                                               # in brainstack-isaaclab on the TREE

Host half (z1_lab.py, numpy only):
  * robot facts are READ from the vendored Unitree files: 7 joint limits, the jaw's
    open/closed angles, the TCP between the jaw pads, the URDF commit/licence
  * the prepared URDF: link01/link05 collision patched, gripper meshes -> boxes,
    every link collides
  * gripper [0, 1] -> joint map (0 open, 1 closed, clipped) and its inverse
  * home pose: inside the limits, TCP where it is documented
  * the reach target distribution is REACHABLE (URDF IK, sampled)
  * the scripted controller converges under Isaac Lab's delta-pose convention and
    respects its per-step clips
  * PLAN.md §4.3 #1 tolerances and the GPU check's verdict logic
In-image half (z1_env.py, Isaac Lab beta2.patch1 config classes, no Kit):
  * the gym id registers and `resolve_task_config` resolves it (presets included)
  * articulation: URDF spawner with the harvest's import settings, actuators cover
    each joint once, URDF effort limits, home inside limits
  * env: relative-pose DLS IK on link06 + TCP offset, scale 1; affine clipped jaw
    action; TCP pose command with z1_lab.TARGET_RANGES; TCP rewards; 30 Hz
  * conventions against Isaac Lab's own math: euler xyz order, apply_delta_pose
  * the USD collision walk on a synthetic stage
"""

from __future__ import annotations

import math
import re
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import z1_lab  # noqa: E402
import z1_urdf  # noqa: E402  (z1_lab put isaac/ on sys.path)

REQUIRE_ISAACLAB = "--require-isaaclab" in sys.argv
if REQUIRE_ISAACLAB:
    sys.argv.remove("--require-isaaclab")
try:
    import isaaclab  # noqa: F401

    HAVE_ISAACLAB = True
except ImportError:
    HAVE_ISAACLAB = False


class RobotFactsTest(unittest.TestCase):
    def test_seven_joints_with_urdf_limits(self):
        limits = z1_lab.joint_limits()
        self.assertEqual(sorted(limits), sorted(z1_lab.JOINTS))
        self.assertEqual(z1_lab.JOINTS[-1], "jointGripper")
        self.assertAlmostEqual(limits["joint2"][1], 2.9671, places=4)
        self.assertAlmostEqual(limits["joint4"][1], 1.5184, places=4)
        self.assertAlmostEqual(limits["jointGripper"][0], -math.pi / 2, places=6)
        self.assertEqual(limits["jointGripper"][1], 0.0)

    def test_gripper_open_is_lower_limit_closed_is_zero(self):
        self.assertEqual(z1_lab.gripper_limits(), (-math.pi / 2, 0.0))

    def test_urdf_source_matches_provenance(self):
        prov = (z1_urdf.HERE / "assets" / "z1" / "PROVENANCE.md").read_text()
        self.assertGreaterEqual(prov.count(z1_lab.URDF_SOURCE["commit"]), 2)  # arm + gripper, same commit
        self.assertEqual(z1_lab.URDF_SOURCE["licence"], "BSD-3-Clause")
        self.assertIn("BSD-3-Clause", prov)

    def test_tcp_is_between_the_closed_pads(self):
        g = z1_lab.pad_geometry()
        # Closed jaw: both pad faces meet in one plane (boxes measured off the STLs).
        self.assertLess(abs(g["stator_face_z"] - g["mover_face_z"]), 5e-4)
        self.assertLess(abs(g["stator_centre"][0] - g["mover_centre"][0]), 5e-4)
        x, y, z = z1_lab.TCP_OFFSET
        self.assertAlmostEqual(x, 0.185, places=3)   # 0.051 mount + 0.134 pad centre
        self.assertEqual(y, 0.0)
        self.assertAlmostEqual(z, -0.009, places=3)
        self.assertEqual(z1_lab.TCP_ROT_XYZW, (0.0, 0.0, 0.0, 1.0))

    def test_prepared_urdf_has_collision_on_every_link(self):
        with tempfile.TemporaryDirectory() as d:
            path, gaps = z1_urdf.prepare_urdf(d, gripper=True)
            self.assertEqual(sorted(gaps["links_collision_added"]), ["link01", "link05"])
            self.assertEqual(sorted(gaps["links_collision_substituted"]), ["gripperMover", "gripperStator"])
            self.assertEqual(gaps["links_without_collision"], [])
            root = ET.parse(path).getroot()
            for link in root.findall("link"):
                if link.find("inertial") is not None:
                    self.assertTrue(link.findall("collision"), link.get("name"))
            self.assertNotIn("package://", Path(path).read_text())
            joints = [j.get("name") for j in root.findall("joint") if j.get("type") == "revolute"]
            self.assertEqual(joints, z1_lab.JOINTS)


class GripperMapTest(unittest.TestCase):
    def test_affine_map(self):
        scale, offset = z1_lab.gripper_affine()
        self.assertAlmostEqual(scale, math.pi / 2)
        self.assertAlmostEqual(offset, -math.pi / 2)
        np.testing.assert_allclose(z1_lab.gripper_target([0.0, 0.5, 1.0]), [-math.pi / 2, -math.pi / 4, 0.0])

    def test_clipped_outside_unit_interval(self):
        np.testing.assert_allclose(z1_lab.gripper_target([-3.0, 7.0]), [-math.pi / 2, 0.0])

    def test_inverse(self):
        c = np.linspace(0, 1, 11)
        np.testing.assert_allclose(z1_lab.gripper_command(z1_lab.gripper_target(c)), c, atol=1e-12)


class RotationTest(unittest.TestCase):
    def test_quat_is_xyzw(self):
        s = math.sqrt(0.5)
        R = z1_lab.quat_xyzw_to_matrix([0.0, 0.0, s, s])          # +90 deg about z
        np.testing.assert_allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-12)

    def test_rotvec_roundtrip_including_near_pi(self):
        rng = np.random.default_rng(3)
        vs = [rng.normal(size=3) for _ in range(20)] + [np.array([0, 0, math.pi - 1e-6]), np.zeros(3)]
        for v in vs:
            if np.linalg.norm(v) > math.pi:
                v = v / np.linalg.norm(v) * (2 * math.pi - np.linalg.norm(v)) * -1
            R = z1_lab.rotvec_to_matrix(v)
            back = z1_lab.rotvec_to_matrix(z1_lab.matrix_to_rotvec(R))
            np.testing.assert_allclose(back, R, atol=1e-6)

    def test_euler_xyz_is_extrinsic(self):
        R = z1_lab.euler_xyz_matrix(0.0, math.pi / 2, 0.0)        # tool x -> straight down
        np.testing.assert_allclose(R @ [1, 0, 0], [0, 0, -1], atol=1e-12)


class ReachContractTest(unittest.TestCase):
    def test_tolerances_are_plan_4_3(self):
        self.assertEqual(z1_lab.REACH_POS_TOL_M, 0.02)
        self.assertEqual(z1_lab.REACH_ROT_TOL_DEG, 10.0)
        ok = z1_lab.reach_success([0.02, 0.0201, 0.0, 0.0], [0.0, 0.0, math.radians(10), math.radians(10.01)])
        self.assertEqual(ok.tolist(), [True, False, True, False])

    def test_action_layout_and_rate(self):
        self.assertEqual(z1_lab.ACTION_DIM, 7)
        self.assertEqual(z1_lab.ARM_ACTION_SCALE, 1.0)
        self.assertAlmostEqual(z1_lab.CONTROL_HZ, 30.0)
        self.assertTrue(20 <= z1_lab.CONTROL_HZ <= 50)            # PLAN.md §4.2

    def test_reach_errors(self):
        s = math.sqrt(0.5)
        pe, re_ = z1_lab.reach_errors([[0, 0, 0]], [[0, 0, 0, 1]], [[0.03, 0.04, 0]], [[0, 0, s, s]])
        self.assertAlmostEqual(float(pe[0]), 0.05)
        self.assertAlmostEqual(float(re_[0]), math.pi / 2)

    def test_scripted_controller_converges_and_clips(self):
        rng = np.random.default_rng(0)
        for _ in range(10):
            p = rng.uniform(-0.2, 0.2, 3)
            R = z1_lab.rotvec_to_matrix(rng.normal(size=3))
            pt, Rt = rng.uniform(-0.2, 0.2, 3), z1_lab.rotvec_to_matrix(rng.normal(size=3))
            qt = _matrix_to_quat_xyzw(Rt)
            for _ in range(120):
                a = z1_lab.scripted_reach_action(p, _matrix_to_quat_xyzw(R), pt, qt, 0.3)[0]
                self.assertLessEqual(np.linalg.norm(a[:3]), z1_lab.REACH_MAX_DPOS_M + 1e-12)
                self.assertLessEqual(np.linalg.norm(a[3:6]), z1_lab.REACH_MAX_DROT_RAD + 1e-12)
                self.assertEqual(a[6], 0.3)
                p, R = z1_lab.apply_delta_pose(p, R, a)
            pe, re_ = z1_lab.reach_errors(p, _matrix_to_quat_xyzw(R), pt, qt)
            self.assertLess(pe[0], 1e-3)
            self.assertLess(re_[0], math.radians(0.1))

    def test_gripper_column_is_clipped(self):
        a = z1_lab.scripted_reach_action(np.zeros((2, 3)), np.tile([0, 0, 0, 1.0], (2, 1)),
                                         np.zeros((2, 3)), np.tile([0, 0, 0, 1.0], (2, 1)), [-1.0, 2.0])
        self.assertEqual(a.shape, (2, 7))
        self.assertEqual(a[:, 6].tolist(), [0.0, 1.0])


class KinematicsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kin = z1_lab.TcpKinematics()

    def test_home_inside_limits_and_tcp_where_documented(self):
        q = np.array(z1_lab.HOME_ARM)
        # joint1/5/6 = 0 sit mid-range; joint2..4 keep >= 0.4 rad to their limits.
        margin = np.minimum(q - self.kin.lower, self.kin.upper - q)
        self.assertGreaterEqual(float(margin[[1, 2, 3]].min()), 0.4)
        T = self.kin.tcp(q)
        np.testing.assert_allclose(T[:3, 3], [0.30, 0.0, 0.20], atol=2e-3)
        tool = T[:3, 0]
        self.assertAlmostEqual(math.degrees(math.asin(-tool[2])), 45.0, delta=0.5)   # 45 deg below the horizon

    def test_target_distribution_is_reachable(self):
        rng = np.random.default_rng(2026)
        for T in z1_lab.sample_targets(rng, 24):
            q, pe, re_ = self.kin.solve(T)
            self.assertLess(pe, 0.005, (T[:3, 3], q))
            self.assertLess(re_, math.radians(2), (T[:3, 3], q))
            self.assertTrue(np.all(q >= self.kin.lower - 1e-9) and np.all(q <= self.kin.upper + 1e-9))

    def test_straight_down_close_in_is_not_reachable(self):
        # Why the distribution is pitched 30..60 deg: joint4 (+-1.518) runs out first.
        T = np.eye(4)
        T[:3, :3] = z1_lab.euler_xyz_matrix(0.0, math.pi / 2, 0.0)
        T[:3, 3] = [0.30, 0.0, 0.20]
        _, pe, re_ = self.kin.solve(T)
        self.assertFalse(pe < 0.005 and re_ < math.radians(2))


def good_stats(**over):
    s = {"device": "cuda:0", "action_dim": 7, "joint_names": list(z1_lab.JOINTS),
         "body_names": ["world"] + z1_lab.EXPECTED_BODIES,
         "joint_limits_sim": {k: list(v) for k, v in z1_lab.joint_limits().items()},
         "reach_success": 63, "reach_total": 64, "gripper_open_err_max": 0.01, "gripper_closed_err_max": 0.02,
         "joint_limit_violation_max": 0.0, "links_without_collision": [], "finite": True}
    s.update(over)
    return s


class EvaluateReachTest(unittest.TestCase):
    def test_good_run_passes(self):
        self.assertEqual(z1_lab.evaluate_reach(good_stats()), [])

    def test_each_failure_is_named(self):
        cases = {
            "not a GPU": {"device": "cpu"},
            "action dim": {"action_dim": 6},
            "joints": {"joint_names": z1_lab.ARM_JOINTS},
            "bodies missing": {"body_names": ["link01"]},
            "!= URDF": {"joint_limits_sim": {**good_stats()["joint_limits_sim"], "joint2": [0.0, 3.1]}},
            "non-finite": {"finite": False},
            "reach success": {"reach_success": 50},
            "no reach target": {"reach_total": 0, "reach_success": 0},
            "gripper_closed_err_max": {"gripper_closed_err_max": 0.3},
            "gripper_open_err_max": {"gripper_open_err_max": float("nan")},
            "joint limit violated": {"joint_limit_violation_max": 0.01},
            "without a collision": {"links_without_collision": ["link05"]},
        }
        for needle, over in cases.items():
            problems = z1_lab.evaluate_reach(good_stats(**over))
            self.assertTrue(any(needle in p for p in problems), (needle, problems))

    def test_min_rate_is_inclusive(self):
        self.assertEqual(z1_lab.evaluate_reach(good_stats(reach_success=95, reach_total=100)), [])
        self.assertTrue(z1_lab.evaluate_reach(good_stats(reach_success=94, reach_total=100)))


SCRIPTS = HERE.parent / "scripts"


class IdealRolloutTest(unittest.TestCase):
    """z1_lab.ideal_reach_rollout / gripper_joint_types (notebook 05's CPU half)."""

    def test_the_gripper_has_one_fixed_and_one_revolute_jaw(self):
        j = z1_lab.gripper_joint_types()
        self.assertEqual({k: v["type"] for k, v in j.items()},
                         {"gripperStator": "fixed", z1_lab.GRIPPER_JOINT: "revolute"})
        self.assertEqual(j[z1_lab.GRIPPER_JOINT]["child"], "gripperMover")
        self.assertEqual(j["gripperStator"]["parent"], z1_lab.EE_BODY)
        self.assertEqual(z1_lab.JOINTS.index(z1_lab.GRIPPER_JOINT), 6)       # the 7th joint

    def test_the_ideal_rollout_reaches_every_sampled_target_and_then_closes_the_jaw(self):
        kin = z1_lab.TcpKinematics()
        start = kin.tcp(np.array(z1_lab.HOME_ARM))
        open_, closed = z1_lab.gripper_limits()
        for target in z1_lab.sample_targets(np.random.default_rng(3), 6):
            r = z1_lab.ideal_reach_rollout(start, target, reach_steps=120, grip_steps=30)
            self.assertEqual(len(r["actions"]), 150)
            self.assertTrue(all(len(a) == z1_lab.ACTION_DIM for a in r["actions"]))
            self.assertTrue(bool(z1_lab.reach_success(r["pos_err_m"][119], r["rot_err_rad"][119])))
            self.assertLess(r["pos_err_m"][-1], 1e-6)
            self.assertLess(r["rot_err_rad"][-1], 1e-6)
            np.testing.assert_allclose(r["T"], target, atol=1e-6)
            # each step respects the controller's per-step clips
            a = np.array(r["actions"])
            self.assertLessEqual(np.linalg.norm(a[:, :3], axis=1).max(), z1_lab.REACH_MAX_DPOS_M + 1e-12)
            self.assertLessEqual(np.linalg.norm(a[:, 3:6], axis=1).max(), z1_lab.REACH_MAX_DROT_RAD + 1e-12)
            # jaw: open during the reach, closed afterwards
            self.assertEqual(set(r["gripper_cmd"][:120]), {0.0})
            self.assertEqual(set(r["gripper_cmd"][120:]), {1.0})
            self.assertAlmostEqual(r["jaw_rad"][0], open_)
            self.assertAlmostEqual(r["jaw_rad"][-1], closed)

    def test_the_ideal_rollout_does_not_reach_in_too_few_steps(self):
        kin = z1_lab.TcpKinematics()
        start = kin.tcp(np.array(z1_lab.HOME_ARM))
        target = start.copy()
        target[:3, 3] += [0.2, 0.0, 0.0]            # 20 cm away at <= 2 cm per step
        r = z1_lab.ideal_reach_rollout(start, target, reach_steps=5, grip_steps=0)
        self.assertFalse(bool(z1_lab.reach_success(r["pos_err_m"][-1], r["rot_err_rad"][-1])))
        self.assertAlmostEqual(r["pos_err_m"][-1], 0.2 - 5 * z1_lab.REACH_MAX_DPOS_M, places=9)


@unittest.skipUnless((SCRIPTS / "z1_reach.sh").is_file(), "scripts/ not mounted (in-image run)")
class WrapperTest(unittest.TestCase):
    def _dry(self, *extra):
        import subprocess

        return subprocess.run(["bash", str(SCRIPTS / "z1_reach.sh"), "--dry-run", *extra],
                              capture_output=True, text=True, timeout=60)

    def test_dry_run_mounts_the_tree_and_forwards_flags(self):
        r = self._dry("--num-envs", "8", "--rounds", "1", "--seed", "7", "--label", "smoke", "--min-rate", "0.9",
                      "--log", "--task-id", "t_x")
        self.assertEqual(r.returncode, 0, r.stderr)
        out = r.stdout
        for needle in ["/isaaclab:/opt/brainstack-tree/isaaclab:ro", "/isaac:/opt/brainstack-tree/isaac:ro",
                       "/opt/brainstack-tree/isaaclab/z1_reach_check.py --headless --num_envs 8 --rounds 1",
                       "--seed 7", "--out /checkpoints/isaaclab/z1/reach/smoke_seed7.json", "--min-rate 0.9",
                       "--gpus all", "scripts/z1_reach_track.py", "--task-id t_x"]:
            self.assertIn(needle, out)

    def test_trace_and_video_flags_are_forwarded_and_off_by_default(self):
        r = self._dry("--label", "nb", "--seed", "3", "--video", "--trace")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--out /checkpoints/isaaclab/z1/reach/nb_seed3.json --video --trace", r.stdout)
        plain = self._dry("--label", "nb").stdout
        self.assertNotIn("--video", plain)
        self.assertNotIn("--trace", plain)

    def test_bad_arguments_exit_2(self):
        for bad in (["--num-envs", "0"], ["--seed", "-1"], ["--label", "a/b"], ["--min-rate", "1.5"], ["--bogus"]):
            self.assertEqual(self._dry(*bad).returncode, 2, bad)

    def test_track_argv_tags_and_metrics(self):
        sys.path.insert(0, str(SCRIPTS))
        import z1_reach_track as zt

        tracking = {"metrics": {"reach_rate": 0.97, "pos_err_cm_max": 1.2},
                    "params": {"seed": 3, "num_envs": 32, "tcp_offset": [0.185, 0.0, -0.009]}, "status": "pass"}
        log = "noise\nZ1_REACH_TRACKING: " + __import__("json").dumps(tracking) + "\nZ1_REACH_OK: ...\n"
        argv = zt.track_argv(zt.read_tracking(log), "abc123", "smoke", "t_y")
        s = " ".join(argv)
        for needle in ["--experiment synergy/w1/z1-reach-ik", "--run-name z1-reach-smoke-seed3", "--status pass",
                       "--tag git_commit=abc123", "--tag split=none", "--tag seed=3", "--tag prereg=none",
                       "--tag task_id=t_y", "--param tcp_offset=0.185,0.0,-0.009", "--metric reach_rate=0.97",
                       "--artifact /checkpoints/isaaclab/z1/reach/smoke_seed3.json"]:
            self.assertIn(needle, s)
        with self.assertRaises(ValueError):
            zt.read_tracking("Z1_REACH_OK only")


def _matrix_to_quat_xyzw(R):
    v = z1_lab.matrix_to_rotvec(R)
    a = float(np.linalg.norm(v))
    if a < 1e-12:
        return np.array([0, 0, 0, 1.0])
    k = v / a
    return np.concatenate([k * math.sin(a / 2), [math.cos(a / 2)]])


@unittest.skipUnless(HAVE_ISAACLAB, "isaaclab not importable (host) — runs in brainstack-isaaclab")
class IsaacLabConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import os

        cls.tmp = tempfile.TemporaryDirectory()
        os.environ["BRAINSTACK_Z1_CACHE"] = cls.tmp.name
        import z1_env

        cls.z1_env = z1_env
        cls.cfg = z1_env.Z1ReachIkRelEnvCfg()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_gym_id_registered(self):
        import gymnasium as gym

        self.assertIn(self.z1_env.TASK_ID, gym.registry)
        self.assertEqual(gym.registry[self.z1_env.TASK_ID].kwargs["env_cfg_entry_point"],
                         "z1_env:Z1ReachIkRelEnvCfg")

    def test_resolve_task_config_resolves_presets(self):
        from isaaclab_tasks.utils import resolve_task_config
        from isaaclab_tasks.utils import PresetCfg

        env_cfg, _ = resolve_task_config(self.z1_env.TASK_ID, "")
        self.assertNotIsInstance(env_cfg.scene.table, PresetCfg)
        self.assertEqual(env_cfg.decimation, z1_lab.DECIMATION)
        # Hydra may store callables as lazily-resolved strings; either way they must
        # still name OUR TCP terms, not the stock link-origin ones.
        self.assertIn("TcpPoseCommand", str(env_cfg.commands.ee_pose.class_type))
        self.assertIn("tcp_position_error", str(env_cfg.rewards.end_effector_position_tracking.func))
        self.assertIn("TcpDifferentialIKAction", str(env_cfg.actions.arm_action.class_type))
        self.assertEqual(tuple(env_cfg.actions.arm_action.body_offset.pos), z1_lab.TCP_OFFSET)

    def test_articulation_spawns_the_prepared_urdf_with_harvest_settings(self):
        robot = self.cfg.scene.robot
        spawn = robot.spawn
        self.assertEqual(type(spawn).__name__, "UrdfFileCfg")
        self.assertTrue(Path(spawn.asset_path).is_file())
        self.assertIn("jointGripper", Path(spawn.asset_path).read_text())
        s = z1_urdf.USD_IMPORT_SETTINGS
        self.assertEqual(spawn.fix_base, s["fix_base"])
        self.assertEqual(spawn.merge_fixed_joints, s["merge_fixed_joints"])
        self.assertEqual(spawn.self_collision, s["allow_self_collision"])
        self.assertEqual(spawn.collision_type, s["collision_type"])
        self.assertEqual(spawn.joint_drive.target_type, "position")
        self.assertTrue(str(spawn.usd_dir).startswith(self.tmp.name))

    def test_actuators_cover_each_joint_once_with_urdf_efforts(self):
        robot = self.cfg.scene.robot
        hits = {j: 0 for j in z1_lab.JOINTS}
        for act in robot.actuators.values():
            for j in z1_lab.JOINTS:
                if any(re.fullmatch(e, j) for e in act.joint_names_expr):
                    hits[j] += 1
        self.assertEqual(set(hits.values()), {1}, hits)
        arm, grip = robot.actuators["arm"], robot.actuators["gripper"]
        self.assertEqual(arm.effort_limit_sim["joint2"], 60.0)
        self.assertEqual(arm.effort_limit_sim["joint1"], 30.0)
        self.assertEqual(grip.effort_limit_sim, 30.0)
        self.assertAlmostEqual(arm.velocity_limit_sim, 3.1415)
        self.assertEqual((grip.stiffness, grip.damping), (z1_lab.GRIPPER_STIFFNESS, z1_lab.GRIPPER_DAMPING))

    def test_home_state_inside_limits_jaw_open(self):
        limits = z1_lab.joint_limits()
        jp = self.cfg.scene.robot.init_state.joint_pos
        self.assertEqual(sorted(jp), sorted(z1_lab.JOINTS))
        for j, v in jp.items():
            self.assertTrue(limits[j][0] <= v <= limits[j][1], (j, v))
        self.assertEqual(jp["jointGripper"], z1_lab.gripper_limits()[0])

    def test_arm_action_is_relative_pose_dls_at_the_tcp(self):
        a = self.cfg.actions.arm_action
        self.assertEqual(type(a).__name__, "DifferentialInverseKinematicsActionCfg")
        self.assertEqual(a.class_type, "z1_mdp:TcpDifferentialIKAction")
        self.assertEqual(a.controller.command_type, "pose")
        self.assertTrue(a.controller.use_relative_mode)
        self.assertEqual(a.controller.ik_method, "dls")
        self.assertEqual(a.body_name, "link06")
        self.assertEqual(tuple(a.body_offset.pos), z1_lab.TCP_OFFSET)
        self.assertEqual(tuple(a.body_offset.rot), (0.0, 0.0, 0.0, 1.0))
        self.assertEqual(a.scale, 1.0)
        self.assertEqual(a.joint_names, ["joint[1-6]"])

    def test_gripper_action_maps_unit_interval_to_open_closed(self):
        g = self.cfg.actions.gripper_action
        self.assertEqual(type(g).__name__, "JointPositionActionCfg")
        self.assertFalse(g.use_default_offset)
        self.assertEqual(g.joint_names, ["jointGripper"])
        self.assertAlmostEqual(g.offset + g.scale * 0.0, -math.pi / 2)
        self.assertAlmostEqual(g.offset + g.scale * 1.0, 0.0)
        self.assertEqual(tuple(g.clip["jointGripper"]), (-math.pi / 2, 0.0))

    def test_command_is_tcp_pose_with_reachable_ranges(self):
        c = self.cfg.commands.ee_pose
        self.assertEqual(c.class_type, "z1_mdp:TcpPoseCommand")
        self.assertEqual(c.body_name, "link06")
        for k, v in z1_lab.TARGET_RANGES.items():
            self.assertEqual(tuple(getattr(c.ranges, k)), tuple(v), k)
        self.assertEqual(c.position_success_threshold, z1_lab.REACH_POS_TOL_M)
        self.assertFalse(c.debug_vis)

    def test_rewards_are_tcp_terms(self):
        r = self.cfg.rewards
        self.assertEqual(r.end_effector_position_tracking.func, "z1_mdp:tcp_position_error")
        self.assertEqual(r.end_effector_orientation_tracking.func, "z1_mdp:tcp_orientation_error")
        self.assertEqual(r.end_effector_position_tracking_fine_grained.func, "z1_mdp:tcp_position_error_tanh")

    def test_string_terms_resolve_to_z1_mdp(self):
        # What the managers do at env build time (after Kit): string_to_callable.
        from isaaclab.envs.mdp.commands.pose_command import UniformPoseCommand
        from isaaclab.utils import string_to_callable

        import z1_mdp

        from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction

        cmd = string_to_callable(self.cfg.commands.ee_pose.class_type)
        self.assertIs(cmd, z1_mdp.TcpPoseCommand)
        self.assertTrue(issubclass(cmd, UniformPoseCommand))
        act = string_to_callable(self.cfg.actions.arm_action.class_type)
        self.assertIs(act, z1_mdp.TcpDifferentialIKAction)
        self.assertTrue(issubclass(act, DifferentialInverseKinematicsAction))
        for term in ("end_effector_position_tracking", "end_effector_position_tracking_fine_grained",
                     "end_effector_orientation_tracking"):
            f = string_to_callable(getattr(self.cfg.rewards, term).func)
            self.assertIs(f, getattr(z1_mdp, f.__name__))

    def test_spawn_turns_gravity_off_on_every_nested_link(self):
        # GPU diag_c: Isaac Lab's rigid_props reached only .../Geometry/world; the nested
        # link01..gripperMover kept gravity and the IK sagged (0/8 reaches).
        from pxr import Usd, UsdGeom, UsdPhysics
        from isaaclab.utils import string_to_callable

        import z1_mdp

        spawn = self.cfg.scene.robot.spawn
        self.assertEqual(spawn.func, "z1_mdp:spawn_z1_from_urdf")
        self.assertIs(string_to_callable(spawn.func), z1_mdp.spawn_z1_from_urdf)
        self.assertTrue(spawn.rigid_props.disable_gravity)

        stage = Usd.Stage.CreateInMemory()
        path = "/World/envs/env_0/Robot/Geometry/world"
        bodies = [path]
        for link in ["link01", "link02", "link03", "link04", "link05", "link06", "gripperMover"]:
            path += "/" + link
            bodies.append(path)
        for p in bodies:
            UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(stage, p).GetPrim())
        UsdGeom.Xform.Define(stage, bodies[-1] + "/visuals")          # not a rigid body
        done = z1_mdp.disable_gravity_under(stage.GetPrimAtPath("/World/envs/env_0/Robot"))
        self.assertEqual(sorted(done), sorted(bodies))
        for p in bodies:
            self.assertIs(stage.GetPrimAtPath(p).GetAttribute("physxRigidBody:disableGravity").Get(), True)
        self.assertFalse(stage.GetPrimAtPath(bodies[-1] + "/visuals").GetAttribute(
            "physxRigidBody:disableGravity").IsValid())

    def test_offset_jacobian_is_the_true_tcp_jacobian(self):
        # The fix for beta2's body-frame offset (0/8 reaches on GPU, smoke2): the TCP
        # Jacobian built from link06's Jacobian must equal the URDF TCP Jacobian, and
        # the stock (unrotated) formula must NOT — else this test proves nothing.
        import torch

        import z1_mdp

        kin = z1_lab.TcpKinematics()
        r = np.array(z1_lab.TCP_OFFSET)

        def link(q):
            return kin.kin.frames(q)[-1]

        rng = np.random.default_rng(11)
        for q in [np.array(z1_lab.HOME_ARM), np.array([0.582, 1.695, -1.248, 0.677, -0.469, 0.986])] + \
                [rng.uniform(kin.lower * 0.6, kin.upper * 0.6) for _ in range(3)]:
            J = np.zeros((6, 6))
            Jt = np.zeros((3, 6))
            R0 = link(q)[:3, :3]
            for i in range(6):
                d = np.zeros(6)
                d[i] = 1e-6
                J[:3, i] = (link(q + d)[:3, 3] - link(q - d)[:3, 3]) / 2e-6
                J[3:, i] = z1_lab.matrix_to_rotvec(link(q + d)[:3, :3] @ R0.T) / 1e-6
                Jt[:, i] = (kin.tcp(q + d)[:3, 3] - kin.tcp(q - d)[:3, 3]) / 2e-6
            quat = torch.tensor(_matrix_to_quat_xyzw(R0))[None]
            out = z1_mdp.offset_jacobian(torch.tensor(J)[None], quat, torch.tensor(r)).numpy()[0]
            np.testing.assert_allclose(out[:3], Jt, atol=1e-5)
            np.testing.assert_allclose(out[3:], J[3:], atol=1e-12)
            skew = np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
            self.assertGreater(np.abs((J[:3] - skew @ J[3:]) - Jt).max(), 0.02)   # stock formula is wrong here

    def test_env_config_import_does_not_load_pxr(self):
        # Regression: pxr loaded before SimulationApp aborts Kit at startup
        # ("free(): invalid pointer", first GPU smoke of t_f47d5026). The reach check
        # imports z1_env (via resolve_task_config) BEFORE launching Kit.
        import subprocess

        code = ("import sys; sys.path.insert(0, %r); import z1_env, z1_reach_check; "
                "from isaaclab_tasks.utils import resolve_task_config; "
                "resolve_task_config(z1_env.TASK_ID, ''); "
                "bad = sorted(m for m in sys.modules if m == 'pxr' or m.startswith('pxr.')); "
                "print('PXR_MODULES', len(bad), bad[:5])") % str(HERE)
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300,
                           env={**__import__("os").environ, "BRAINSTACK_Z1_CACHE": self.tmp.name})
        line = [ln for ln in r.stdout.splitlines() if ln.startswith("PXR_MODULES")]
        self.assertTrue(line, r.stdout[-2000:] + r.stderr[-2000:])
        self.assertTrue(line[0].startswith("PXR_MODULES 0 "), line[0])

    def test_timing_is_30_hz(self):
        self.assertAlmostEqual(self.cfg.sim.dt * self.cfg.decimation, 1 / 30)

    def test_reset_jitters_the_arm_only(self):
        e = self.cfg.events.reset_robot_joints
        self.assertEqual(e.params["asset_cfg"].joint_names, ["joint[1-6]"])
        self.assertEqual(e.params["position_range"], (-0.1, 0.1))

    def test_euler_order_matches_isaaclab(self):
        import torch
        from isaaclab.utils.math import matrix_from_quat, quat_from_euler_xyz

        for r, p, y in [(0.3, 0.7, -0.2), (-0.7, math.pi / 3, 0.4), (0.0, math.pi / 2, 0.0)]:
            q = quat_from_euler_xyz(torch.tensor([r]), torch.tensor([p]), torch.tensor([y]))
            np.testing.assert_allclose(matrix_from_quat(q)[0].double().numpy(), z1_lab.euler_xyz_matrix(r, p, y),
                                       atol=1e-6)
            np.testing.assert_allclose(z1_lab.quat_xyzw_to_matrix(q[0].double().numpy()),
                                       z1_lab.euler_xyz_matrix(r, p, y), atol=1e-6)

    def test_apply_delta_pose_matches_isaaclab(self):
        import torch
        from isaaclab.utils.math import apply_delta_pose, matrix_from_quat

        rng = np.random.default_rng(5)
        for _ in range(5):
            p, R = rng.normal(size=3), z1_lab.rotvec_to_matrix(rng.normal(size=3))
            a = np.concatenate([rng.normal(size=3) * 0.02, rng.normal(size=3) * 0.1, [0.5]])
            q = torch.tensor(_matrix_to_quat_xyzw(R), dtype=torch.float64)[None]
            tp, tq = apply_delta_pose(torch.tensor(p)[None], q, torch.tensor(a[:6])[None])
            np_p, np_R = z1_lab.apply_delta_pose(p, R, a)
            np.testing.assert_allclose(tp[0].numpy(), np_p, atol=1e-9)
            np.testing.assert_allclose(matrix_from_quat(tq)[0].numpy(), np_R, atol=1e-6)

    def test_collision_walk_on_a_synthetic_stage(self):
        from pxr import Usd, UsdGeom, UsdPhysics

        sys.path.insert(0, str(HERE))
        import z1_reach_check

        # NESTED like the importer's USD (Geometry/world/link01/.../link06/gripperMover):
        # a bare link06 must count 0 even though its child gripperMover collides.
        stage = Usd.Stage.CreateInMemory()
        path, own = "/World/envs/env_0/Robot/Geometry/world", {"link01": 2, "link06": 0, "gripperMover": 3}
        for body in ["link01", "link06", "gripperMover"]:
            path += "/" + body
            UsdGeom.Xform.Define(stage, path)
            for i in range(own[body]):
                cube = UsdGeom.Cube.Define(stage, f"{path}/collisions/c{i}")
                UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        counts = z1_reach_check.collision_counts(stage, "/World/envs/env_0/Robot", ["link01", "link06",
                                                                                  "gripperMover", "link05"])
        self.assertEqual(counts, {"link01": 2, "link06": 0, "gripperMover": 3, "link05": 0})


if __name__ == "__main__":
    if REQUIRE_ISAACLAB and not HAVE_ISAACLAB:
        print("z1 offline: FAIL — --require-isaaclab but isaaclab is not importable")
        sys.exit(1)
    result = unittest.main(verbosity=0, exit=False).result
    failed = len(result.failures) + len(result.errors)
    for case, _ in result.failures + result.errors:
        print(f"  FAIL {case.id()}")
    skipped = len(result.skipped)
    print(f"z1 offline: {failed} failed, {result.testsRun - failed - skipped} passed, {skipped} skipped"
          + ("" if HAVE_ISAACLAB else " (Isaac Lab half needs the image)"))
    sys.exit(1 if failed else 0)
