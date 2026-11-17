"""Offline (no GPU, no Kit boot) checks of the Isaac Lab install in brainstack-isaaclab.

    isaaclab.sh -p /opt/brainstack-isaaclab/test_isaaclab_offline.py

Runs as the image's build gate and in `make test`. Proves the PAIRING and the
INSTALL, not the simulation (that is lift_check.py on the GPU):

  * Isaac Sim is 6.0.1 and the Isaac Lab checkout is the pinned sha/tag that
    declares isaacsim==6.0.1.0
  * torch is Isaac Lab's 2.10.0+cu128 and was compiled for sm_120 (Blackwell)
  * rsl_rl is installed at Isaac Lab's pin
  * the Franka lift task is registered with an rsl_rl runner config
  * lift_check.evaluate() accepts a good run and names each failure
  * lift_eval.wilson()/score(): the Wilson CI and the PLAN.md 4.3 lift post-condition
"""

from __future__ import annotations

import ast
import importlib.metadata as md
import os
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lift_check  # noqa: E402
import lift_eval  # noqa: E402

ISAACLAB = Path(os.environ.get("ISAACLAB_PATH", "/opt/IsaacLab"))
TASK = lift_check.DEFAULT_TASK
FRANKA_INIT = ISAACLAB / "source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/lift/config/franka/__init__.py"


def good_stats(**over):
    s = {"num_envs": 4, "steps_requested": 10, "steps_done": 10, "obs_shape": [4, 36],
         "obs_finite": True, "reward_shape": [4], "reward_finite": True, "joint_travel": 0.3,
         "device": "cuda:0", "episode_len_max": 10}
    s.update(over)
    return s


class PairingTest(unittest.TestCase):
    def test_isaac_sim_is_6_0_1(self):
        version = Path("/isaac-sim/VERSION").read_text().strip()
        self.assertTrue(version.startswith("6.0.1"), version)

    def test_isaaclab_checkout_is_the_pinned_sha_and_pairs_with_6_0_1(self):
        self.assertEqual(os.environ.get("BRAINSTACK_ISAACLAB_TAG"), "v3.0.0-beta2.patch1")
        self.assertEqual(os.environ.get("BRAINSTACK_ISAACLAB_SHA"), "ffff603eafc6b74264a5261cc0183d6a65390d78")
        setup_py = (ISAACLAB / "source/isaaclab/setup.py").read_text()
        self.assertIn('"isaacsim[all,extscache]==6.0.1.0"', setup_py)

    def test_isaaclab_packages_are_installed_from_the_checkout(self):
        for dist in ("isaaclab", "isaaclab_tasks", "isaaclab_rl", "isaaclab_physx", "isaaclab_assets"):
            self.assertTrue(md.version(dist), dist)
        import isaaclab

        self.assertTrue(str(Path(isaaclab.__file__).resolve()).startswith(str(ISAACLAB)), isaaclab.__file__)

    def test_python_is_kits_3_12(self):
        self.assertEqual(sys.version_info[:2], (3, 12))


class TorchTest(unittest.TestCase):
    def test_torch_is_isaaclabs_cu128_pin(self):
        import torch

        self.assertEqual(torch.__version__, "2.10.0+cu128")
        self.assertEqual(torch.version.cuda, "12.8")

    def test_torch_was_compiled_for_blackwell(self):
        # get_arch_list() is [] until CUDA initialises (no GPU at build time);
        # the compiled arch flags are available without a device.
        import torch

        flags = torch._C._cuda_getArchFlags()
        self.assertIn("sm_120", flags)


class RlTest(unittest.TestCase):
    def test_rsl_rl_at_isaaclabs_pin(self):
        self.assertEqual(md.version("rsl-rl-lib"), "5.0.1")
        import rsl_rl  # noqa: F401


class TaskRegistrationTest(unittest.TestCase):
    def test_franka_lift_registered_with_rsl_rl_config(self):
        # Static: the registration call in the pinned source (no Kit needed).
        tree = ast.parse(FRANKA_INIT.read_text())
        ids = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "register":
                kw = {k.arg: k.value for k in node.keywords}
                if isinstance(kw.get("id"), ast.Constant):
                    ids[kw["id"].value] = ast.unparse(kw.get("kwargs"))
        self.assertIn(TASK, ids)
        self.assertIn("rsl_rl_cfg_entry_point", ids[TASK])
        self.assertIn("ManagerBasedRLEnv", ast.unparse(tree))

    def test_franka_spawns_from_the_6_0_bucket_legacy_path(self):
        # beta2.patch1's path is 404 in the Isaac 6.0 asset bucket; the Dockerfile
        # re-points it at .../FrankaEmika/Legacy/ (where stable v3.0.0 points).
        src = (ISAACLAB / "source/isaaclab_assets/isaaclab_assets/robots/franka.py").read_text()
        self.assertIn("/Robots/FrankaEmika/Legacy/panda_instanceable.usd", src)
        self.assertNotIn("/Robots/FrankaEmika/panda_instanceable.usd", src)
        from isaaclab_assets.robots.franka import FRANKA_PANDA_CFG

        self.assertTrue(FRANKA_PANDA_CFG.spawn.usd_path.endswith("/FrankaEmika/Legacy/panda_instanceable.usd"))
        self.assertIn("/Assets/Isaac/6.0/", FRANKA_PANDA_CFG.spawn.usd_path)

    def test_rsl_rl_train_script_present(self):
        self.assertTrue((ISAACLAB / "scripts/reinforcement_learning/rsl_rl/train.py").is_file())


class EvaluateTest(unittest.TestCase):
    def test_good_run_passes(self):
        self.assertEqual(lift_check.evaluate(good_stats()), [])

    def test_frozen_robot_fails(self):
        problems = lift_check.evaluate(good_stats(joint_travel=0.0))
        self.assertTrue(any("did not move" in p for p in problems), problems)

    def test_cpu_device_fails(self):
        self.assertTrue(any("not a GPU" in p for p in lift_check.evaluate(good_stats(device="cpu"))))

    def test_short_run_nonfinite_and_shapes_fail(self):
        problems = lift_check.evaluate(good_stats(steps_done=3, obs_finite=False, reward_finite=False,
                                                  obs_shape=[2, 36], reward_shape=[4, 1],
                                                  episode_len_max=0))
        self.assertEqual(len(problems), 6, problems)

    def test_nan_travel_fails(self):
        self.assertTrue(lift_check.evaluate(good_stats(joint_travel=float("nan"))))


def ep(**over):
    e = {"object_z": 0.30, "goal_z": 0.305, "object_ee_dist": 0.01, "goal_dist": 0.02,
         "early_done": False, "ever_at_height": True}
    e.update(over)
    return e


class LiftEvalScoreTest(unittest.TestCase):
    def test_wilson_matches_known_values(self):
        # Reference values (Wilson 1927 score interval, z=1.96).
        lo, hi = lift_eval.wilson(25, 50)
        self.assertAlmostEqual(lo, 0.3664, places=3)
        self.assertAlmostEqual(hi, 0.6336, places=3)
        lo, hi = lift_eval.wilson(0, 50)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.0713, places=3)
        lo, hi = lift_eval.wilson(50, 50)
        self.assertAlmostEqual(lo, 0.9287, places=3)
        self.assertEqual(hi, 1.0)
        with self.assertRaises(ValueError):
            lift_eval.wilson(3, 0)

    def test_post_condition(self):
        s = lift_eval.score([ep(), ep(object_z=0.29),  # 1.5 cm low: fail
                             ep(object_ee_dist=0.2),    # at height but not held: fail
                             ep(early_done=True),       # dropped: fail
                             ep(object_z=0.296)])       # 0.9 cm: pass
        self.assertEqual([v["success"] for v in s["per_episode"]], [True, False, False, False, True])
        self.assertEqual(s["successes"], 2)
        self.assertEqual(s["episodes"], 5)
        self.assertEqual(s["early_done"], 1)
        self.assertEqual(s["stock_goal_successes"], 4)
        self.assertEqual(s["wilson95"], list(lift_eval.wilson(2, 5)))

    def test_no_episodes_is_an_error(self):
        with self.assertRaises(ValueError):
            lift_eval.score([])

    def test_a_dropped_cube_with_a_new_goal_is_a_failure_not_an_error(self):
        # t_b3e588cb lift-r1b cand 2: an env that drops its cube ends early, auto-resets and
        # gets a NEW goal; that used to raise "goal resampled" for the whole evaluation.
        import torch

        goal0 = torch.tensor([[0.5, 0.0, 0.30]] * 3)
        goal = goal0.clone()
        goal[1, 2] = 0.45
        obj = torch.tensor([[0.5, 0.0, 0.302], [0.5, 0.0, 0.055], [0.5, 0.0, 0.30]])
        early = torch.tensor([False, True, False])
        eps = lift_eval.collect_episodes(obj, obj.clone(), goal0, goal, early, torch.zeros(3, dtype=torch.bool))
        s = lift_eval.score(eps)
        self.assertEqual([v["success"] for v in s["per_episode"]], [True, False, True])
        self.assertEqual(s["early_done"], 1)
        self.assertAlmostEqual(eps[1]["goal_z"], 0.30, places=5)   # scored against its own episode's goal

    def test_a_goal_change_without_an_early_end_still_raises(self):
        import torch

        goal0 = torch.tensor([[0.5, 0.0, 0.30]] * 2)
        goal = goal0.clone()
        goal[0, 2] = 0.40
        obj = goal0.clone()
        with self.assertRaises(RuntimeError):
            lift_eval.collect_episodes(obj, obj, goal0, goal, torch.zeros(2, dtype=torch.bool),
                                       torch.zeros(2, dtype=torch.bool))

    def test_checkpoint_std_type_follows_the_saved_actor(self):
        # t_3343dfcc: Eureka arms train with std_type="log"; the stock run is "scalar". The
        # eval's strict load needs the matching parameterisation, read from rsl_rl's own state dict.
        from rsl_rl.modules.distribution import GaussianDistribution

        for std_type in ("log", "scalar"):
            sd = {f"distribution.{k}": v for k, v in GaussianDistribution(8, std_type=std_type).state_dict().items()}
            self.assertEqual(lift_eval.checkpoint_std_type({"actor_state_dict": sd}), std_type)
        self.assertIsNone(lift_eval.checkpoint_std_type({"actor_state_dict": {"mlp.0.weight": 0}}))


if __name__ == "__main__":
    result = unittest.main(verbosity=0, exit=False).result
    failed = len(result.failures) + len(result.errors)
    for case, _ in result.failures + result.errors:
        print(f"  FAIL {case.id()}")
    print(f"isaaclab offline: {failed} failed, {result.testsRun - failed} passed")
    sys.exit(1 if failed else 0)
