"""Offline (no GPU, no Kit) checks of press alone / tilt alone on the held stamp (D49).

    python3 isaaclab/test_stamp_prim_offline.py                         # host: numpy half
    isaaclab.sh -p /opt/brainstack-tree/isaaclab/test_stamp_prim_offline.py --require-isaaclab

Host half: the gate's boundary, episodes (a function of the seed, calib / test refused), the
surface starts (the foot where it should be, the kinematics against a start PhysX read back),
press and tilt never co-active, the argv guards and the wrapper.
In-image half (torch, config classes, no Kit): the env configs, the command term and the terms on
a fake env, data collection by taking turns, the two fits, the chunk policy, the teacher loader.
"""

from __future__ import annotations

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
import stamp_lab  # noqa: E402
import stamp_prim_lab as plab  # noqa: E402
import stamp_prim_train  # noqa: E402
from synergy import primitives, splits  # noqa: E402

REQUIRE_ISAACLAB = "--require-isaaclab" in sys.argv
if REQUIRE_ISAACLAB:
    sys.argv.remove("--require-isaaclab")
try:
    import isaaclab.utils.configclass  # noqa: F401  (the repo dir is a namespace package)

    HAVE_ISAACLAB = True
except ImportError:
    HAVE_ISAACLAB = False
try:
    import torch
except ImportError:
    torch = None

NEED_IMAGE = unittest.skipUnless(HAVE_ISAACLAB, "needs Isaac Lab (in-image)")
WRAPPER = REPO / "scripts" / "stamp_prim.sh"
ROUND = stamp_lab.variant("round")
VAL = splits.SEED_BLOCKS["val"][0] if hasattr(splits, "SEED_BLOCKS") else 1_000_000
SHA = "a" * 64


def theta_row(press=None, tilt=None) -> np.ndarray:
    out = np.zeros(primitives.PARAM_DIM)
    if press is not None:
        out[plab._slots("press")] = press
    if tilt is not None:
        out[plab._slots("tilt")] = tilt
    return out


PRESS = (0.5, 0.0, 0.02, 6.0, 12.0)
TILT = (1.0, 0.0, 0.5)


class GateTest(unittest.TestCase):
    def test_the_lower_bound_decides_not_the_rate(self):
        self.assertFalse(plab.gate(3482, 4096)["passed"])  # 0.8501, its lower bound is below
        first = next(k for k in range(3482, 4097) if plab.gate(k, 4096)["passed"])
        self.assertGreaterEqual(plab.gate(first, 4096)["wilson95"][0], 0.85)
        self.assertLess(plab.gate(first - 1, 4096)["wilson95"][0], 0.85)

    def test_fewer_episodes_never_pass(self):
        self.assertFalse(plab.gate(4095, 4095)["passed"])
        self.assertTrue(plab.gate(4096, 4096)["passed"])


class CoactiveTest(unittest.TestCase):
    def test_counted_and_refused(self):
        alone = np.stack([theta_row(press=PRESS), theta_row(tilt=TILT)])
        self.assertEqual(plab.check_alone(alone, ["press", "tilt"]), 0)
        both = np.concatenate([alone, theta_row(PRESS, TILT)[None]])
        self.assertEqual(plab.coactive_rows(both), 1)
        with self.assertRaises(RuntimeError):
            plab.check_alone(both)
        with self.assertRaises(RuntimeError):
            plab.check_alone(alone, ["tilt", "press"])

    def test_envs_have_one_primitive(self):
        self.assertFalse(plab.tilt_envs("press", 6).any())
        self.assertTrue(plab.tilt_envs("tilt", 6).all())
        self.assertEqual(int(plab.tilt_envs(plab.MIXED, 6).sum()), 3)
        with self.assertRaises(KeyError):
            plab.tilt_envs("wipe", 6)


class EpisodeTest(unittest.TestCase):
    def test_a_function_of_the_seed(self):
        a, b = plab.episodes(100, 8, ROUND), plab.episodes(104, 8, ROUND)
        for k in a:
            np.testing.assert_allclose(a[k][4:], b[k][:4], atol=1e-5, err_msg=k)
        self.assertEqual(a["surface"].tolist(), [False, True] * 4)

    def test_calib_and_test_seeds_are_refused(self):
        for first, n in ((2_000_000, 1), (1_999_999, 2)):
            with self.assertRaises((ValueError, splits.SplitLeakError)):
                plab.episodes(first, n, ROUND)

    def test_surface_starts_put_the_foot_at_the_press_point(self):
        e = plab.episodes(VAL, 256, ROUND)
        air, low = ~e["surface"], e["surface"]
        np.testing.assert_array_equal(e["tilt_joint_pos"][air], e["joint_pos"][air])
        pos, rot = plab.tcp_pose(e["tilt_joint_pos"][low])
        foot = plab.foot_centre(ROUND, pos, rot, e["inhand_xz"][low])
        gap = foot[:, 2] - ROUND.foot_radius - ROUND.surface_top
        np.testing.assert_allclose(gap, plab.SURFACE_GAP, atol=2e-4)
        off = np.abs(foot[:, :2] - np.array(ROUND.press_xy))
        self.assertLessEqual(off.max(), plab.SURFACE_XY + 2e-4)
        self.assertGreater(off.max(), 0.5 * plab.SURFACE_XY)
        _, before = plab.tcp_pose(e["joint_pos"][low])
        np.testing.assert_allclose(rot, before, atol=1e-3)  # the hand keeps its attitude

    def test_kinematics_against_a_start_physx_read_back(self):
        # seed 302 of the D47 run: joints and stamp pose as PhysX returned them; the stamp sits at
        # the TCP up to the in-hand draw (hand x, z) and its settling
        q = [0.03014916, -0.214978069, -0.149572968, -2.526361942, -0.017517412, 2.342945814,
             0.705850661]  # fmt: skip
        pos, rot = plab.tcp_pose(np.array([q]))
        x, z = stamp_lab.draw_episode(302, ROUND).inhand_xz
        local = rot[0].T @ (np.array([0.440154195, -0.050325725, 0.252712131]) - pos[0])
        np.testing.assert_allclose(local, [x, 0.0, z], atol=1.5e-3)

    def test_jacobian_is_the_derivative(self):
        q = np.array([[0.1, -0.3, 0.2, -2.4, 0.1, 2.2, 0.6]])
        pos, rot, jac = plab.tcp_pose(q, jacobian=True)
        for i in range(7):
            d = np.zeros((1, 7))
            d[0, i] = 1e-6
            p2, r2 = plab.tcp_pose(q + d)
            np.testing.assert_allclose((p2 - pos)[0] / 1e-6, jac[0, :3, i], atol=1e-5)
            np.testing.assert_allclose(plab._rot_error(r2, rot)[0] / 1e-6, jac[0, 3:, i], atol=1e-5)

    def test_unreachable_start_is_refused(self):
        with self.assertRaises(RuntimeError):
            plab.solve_ik(np.zeros((1, 7)), np.array([[2.0, 0.0, 0.1]]), np.eye(3)[None])


class ColumnsTest(unittest.TestCase):
    def test_success_is_split_by_start_and_early_is_not_a_success(self):
        n = 4
        cols = {k: np.arange(n) / 10 for k in ("disp", "rot", "off_axis", "force")}
        cols.update(
            success=np.array([True, True, False, True]),
            early=np.array([False, False, False, True]),
            surface=np.array([False, True, False, True]),
        )
        out = plab.summary_columns(cols)
        self.assertEqual(out["by_start"]["air"]["successes"], 1)
        self.assertEqual(out["by_start"]["surface"]["successes"], 1)
        self.assertEqual(out["by_start"]["surface"]["early"], 1)


class GuardTest(unittest.TestCase):
    def test_train_argv(self):
        ok = ["--task", plab.TASKS["press"]]
        self.assertIsNone(stamp_prim_train.check_argv(ok))
        for bad in (
            ["--task", "Isaac-Synergy-Stamp-Franka-v0"],
            [*ok, "--seed", "1000000"],
            [*ok, "--seed", "x"],
            [*ok, "--reward", "eureka"],
        ):
            self.assertIsNotNone(stamp_prim_train.check_argv(bad), bad)


@unittest.skipUnless(WRAPPER.exists(), "scripts/ not mounted")
class WrapperTest(unittest.TestCase):
    def sh(self, *argv):
        return subprocess.run(["bash", str(WRAPPER), *argv], capture_output=True, text=True)

    def test_dry_runs(self):
        for argv, want in (
            (("train", "--primitive", "press", "--num_envs", "64"), "stamp_prim_train.py"),
            (("eval", "--primitive", "tilt", "--checkpoint", "/checkpoints/a.pt", "--sha256", SHA),
             "stamp_eval_tilt_a_seed1000000_n4096.json"),
            (("eval", "--primitive", "press", "--executor", "/checkpoints/e.pt", "--sha256", SHA),
             "--executor /checkpoints/e.pt"),
            (("eval", "--primitive", "press", "--checkpoint", "/checkpoints/a.pt", "--sha256", SHA,
              "--reward", "eureka:13a01192d7d6"), "--reward eureka:13a01192d7d6"),
            (("eval", "--primitive", "press", "--scripted", "--out", "/checkpoints/s.json"),
             "--out /checkpoints/s.json --commit"),
            (("stamp", "--label", "x", "--teacher", f"press=/checkpoints/a.pt:{SHA}"), "--mode stamp"),
            (("stamp", "--label", "x", "--teacher", "press=scripted"), "--teacher press=scripted"),
            (("fit", "--label", "x"), "executor/stamp/x"),
        ):  # fmt: skip
            r = self.sh(*argv, "--dry-run")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn(want, r.stdout)

    def test_refusals(self):
        ck = ("--checkpoint", "/checkpoints/a.pt", "--sha256", SHA)
        for argv in (
            (),
            ("train", "--primitive", "wipe"),
            ("eval", "--primitive", "press", *ck, "--seed", "2000000"),
            ("eval", "--primitive", "press", "--checkpoint", "/checkpoints/a.pt"),
            ("eval", "--primitive", "press", *ck, "--executor", "/checkpoints/e.pt"),
            ("eval", "--primitive", "press", "--checkpoint", "a.pt", "--sha256", SHA),
            ("eval", "--primitive", "tilt", "--scripted", "--out", "/checkpoints/s.json"),
            ("eval", "--primitive", "press", "--scripted"),
            ("eval", "--primitive", "press", "--scripted", *ck, "--out", "/checkpoints/s.json"),
            ("fit",),
            ("fit", "--label", "x", "--split", "val"),
        ):
            self.assertEqual(self.sh(*argv, "--dry-run").returncode, 2, argv)


# --------------------------------------------------------------------------- in the image
def _env(mode: str, n: int = 4, forces=None, first_seed: int = 0):
    """A real `StampCommand` on a fake env whose stamp hangs upright in the hand."""
    import stamp_prim_mdp as pmdp

    import primitive_eval

    down = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1)
    pos = torch.tensor([[0.5, 0.0, 0.2]]).repeat(n, 1)
    obj = types.SimpleNamespace(
        data=types.SimpleNamespace(root_pos_w=pos, root_quat_w=down.clone())
    )
    robot = types.SimpleNamespace(
        data=types.SimpleNamespace(
            root_pos_w=torch.zeros(n, 3), root_quat_w=torch.tensor([[0.0, 0, 0, 1]]).repeat(n, 1)
        )
    )
    items = {"robot": robot, "object": obj}

    class Scene:
        sensors = {}

        def __getitem__(self, k):
            return items[k]

    eps = plab.episodes(first_seed, n, ROUND)
    env = types.SimpleNamespace(
        num_envs=n,
        device="cpu",
        step_dt=0.02,
        scene=Scene(),
        cfg=types.SimpleNamespace(primitive=mode, variant="round"),
        stamp_task=torch.as_tensor(eps["task"], dtype=torch.float32),
    )
    cls = type("FakeStampCommand", (pmdp.StampCommand,), {"num_envs": n, "device": "cpu"})
    term = cls.__new__(cls)
    term._env, term.robot, term.obj = env, robot, obj
    term.primitive = mode
    term.dim = {"press": 5, "tilt": 3, plab.MIXED: 8}[mode]
    term.is_tilt = pmdp.is_tilt(env)
    term.press_cmd, term.tilt_cmd = torch.zeros(n, 5), torch.zeros(n, 3)
    term.rows = term.coactive = 0
    term._command = torch.zeros(n, term.dim)
    term.ref_obj_pos_w, term.ref_obj_quat_w = torch.zeros(n, 3), torch.zeros(n, 4)
    term.timer = primitive_eval.PressTimer(n, 0.02, like=term._command)
    env.command_manager = types.SimpleNamespace(get_term=lambda name: term)
    state = {
        "ee_pos": pos.clone(),
        "gripper_width": torch.full((n,), 0.048),
        "gripper_closed": torch.ones(n, dtype=torch.bool),
        "obj_pos": pos,
        "obj_quat": obj.data.root_quat_w,
        "object_width": torch.full((n,), 0.048),
        "normal_force": torch.zeros(n) if forces is None else forces,
        "force_source": "held_stamp",
    }
    patch = mock.patch.object(pmdp.stamp_mdp, "sim_state", lambda _env: dict(state))
    return env, term, state, pmdp, patch


@NEED_IMAGE
class TermsTest(unittest.TestCase):
    def test_one_primitive_per_env_and_the_count(self):
        for mode, tilts in (("press", 0), ("tilt", 4), (plab.MIXED, 2)):
            env, term, *_ = _env(mode)
            term._resample_command(torch.arange(4))
            theta = term.theta()
            self.assertEqual(int((theta[:, plab._slots("tilt")] != 0).any(-1).sum()), tilts)
            self.assertEqual(int((theta[:, plab._slots("press")] != 0).any(-1).sum()), 4 - tilts)
            self.assertEqual((term.rows, term.coactive), (4, 0))
            packed = primitives.pack_params(
                {"press": dict(zip(primitives.PARAMS["press"], term.press_cmd[0].tolist()))}
                if tilts != 4
                else {"tilt": dict(zip(primitives.PARAMS["tilt"], term.tilt_cmd[0].tolist()))}
            )
            np.testing.assert_allclose(theta[0].numpy(), packed, atol=1e-6)

    def test_a_coactive_row_stops_the_run(self):
        env, term, *_ = _env("press")
        term.tilt_cmd[2] = torch.tensor(TILT)
        term.is_tilt = torch.tensor([False, False, True, False])
        term.theta = lambda: torch.as_tensor(np.stack([theta_row(PRESS, TILT)] * 4))
        with self.assertRaises(RuntimeError):
            term._resample_command(torch.arange(4))

    def test_the_press_counts_only_while_the_stamp_is_held(self):
        env, term, state, pmdp, patch = _env("press")
        term._resample_command(torch.arange(4))
        state["normal_force"] = term.press_cmd[:, 3:].mean(-1)
        state["ee_pos"][1, 2] += 0.2  # env 1 lost the stamp, which lies on the surface
        with patch:
            for _ in range(26):
                self.assertFalse(bool(pmdp.press_clock(env).any()))
            ok = term.success_now(pmdp.prim_state(env))
            self.assertEqual(ok.tolist(), [True, False, True, True])
            self.assertEqual(pmdp.post_condition(env).tolist(), [1, 0, 1, 1])
            self.assertEqual(pmdp.press_band(env, 5.0).tolist(), [1, 0, 1, 1])

    def test_tilt_success_and_mixed_success(self):
        import stamp_mdp  # noqa: F401
        from isaaclab.utils.math import quat_from_angle_axis, quat_mul

        for mode in ("tilt", plab.MIXED):
            env, term, state, pmdp, patch = _env(mode)
            term._resample_command(torch.arange(4))
            axis = torch.cat([env.stamp_task[:, :2], torch.zeros(4, 1)], -1)
            turn = quat_from_angle_axis(env.stamp_task[:, 2], axis)
            with patch:
                self.assertFalse(bool(term.success_now(pmdp.prim_state(env)).any()))
                state["obj_quat"] = quat_mul(turn, term.ref_obj_quat_w)
                ok = term.success_now(pmdp.prim_state(env))
            self.assertEqual(ok.tolist(), term.is_tilt.tolist())

    def test_v2_pays_for_an_upright_stamp_in_the_middle_of_the_band(self):
        from isaaclab.utils.math import quat_from_angle_axis, quat_mul

        env, term, state, pmdp, patch = _env("press")
        term._resample_command(torch.arange(4))
        lo, hi = term.press_cmd[:, 3], term.press_cmd[:, 4]
        state["normal_force"] = torch.stack([(lo + hi)[0] / 2, lo[1], (lo + hi)[2] / 2, 0 * lo[3]])
        turn = torch.tensor([0.0, 0.0, 1.7, 0.0])
        axis = torch.tensor([[1.0, 0.0, 0.0]]).repeat(4, 1)
        state["obj_quat"] = quat_mul(quat_from_angle_axis(turn, axis), term.ref_obj_quat_w)
        with patch:
            up, centre = pmdp.upright(env), pmdp.upright_band_centre(env, 2.0)
            self.assertAlmostEqual(float(up[0]), 1.0, places=3)
            self.assertLess(float(up[2]), 0.05)
            self.assertAlmostEqual(float(centre[0]), 1.0, places=3)
            self.assertLess(float(centre[1]), 0.5)  # at the edge
            self.assertEqual(float(centre[3]), 0.0)  # no contact
            self.assertLess(float(pmdp.upright_band(env, 5.0)[2]), 0.05)
            state["ee_pos"][0, 2] += 0.2  # let go
            self.assertEqual(float(pmdp.upright(env)[0]), 0.0)

    def test_the_foot_is_below_the_hand(self):
        env, term, state, pmdp, _ = _env("press", 2)
        foot = pmdp.foot_w(env)
        want = 0.2 - ROUND.ball_depth - ROUND.foot_radius
        torch.testing.assert_close(foot[:, 2], torch.full((2,), want))
        term._resample_command(torch.arange(2))
        torch.testing.assert_close(
            term.params()[0, :3], torch.tensor([*ROUND.press_xy, ROUND.surface_top])
        )


@NEED_IMAGE
class ConfigTest(unittest.TestCase):
    def test_the_envs(self):
        import gymnasium as gym

        import primitive_envs
        import stamp_prim_env as pe

        for prim, task in plab.TASKS.items():
            self.assertIn(task, gym.registry)
            cfg = pe.ENV_CFGS[prim]()
            self.assertEqual(cfg.primitive, prim)
            self.assertEqual((cfg.scene.num_envs, cfg.bank_size), (4096, plab.TRAIN_BANK))
            self.assertIsNotNone(cfg.scene.contact_stamp)
            self.assertIsNone(cfg.scene.contact_left)
            self.assertFalse(cfg.use_committed_record)  # T7's own evaluator stays off
            self.assertIsNone(getattr(cfg.terminations, "success_tracker", None))
            agent = pe.AGENT_CFGS[prim]()
            self.assertEqual(agent.actor.distribution_cfg.std_type, "log")
            steps = cfg.scene.num_envs * agent.num_steps_per_env * agent.max_iterations
            self.assertEqual(steps, 147_456_000)
        self.assertIsInstance(pe.StampTiltEnvCfg().rewards, primitive_envs.TiltRewardsV2bCfg)

    def test_named_terms_exist(self):
        import ast

        import stamp_prim_env as pe

        tree = ast.parse((HERE / "stamp_prim_mdp.py").read_text())
        have = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        v2 = pe.StampPressEnvCfg()
        v2.rewards = pe.PressRewardsV2Cfg()
        for cfg in (pe.StampPressEnvCfg(), pe.StampTiltEnvCfg(), v2):
            found = []

            def walk(x):
                if isinstance(x, str) and x.startswith("stamp_prim_mdp:"):
                    found.append(x.split(":")[1])
                elif isinstance(x, dict):
                    [walk(v) for v in x.values()]
                elif hasattr(x, "__dict__") and not isinstance(x, type):
                    [walk(v) for v in vars(x).values()]

            for part in (cfg.commands, cfg.events, cfg.terminations, cfg.rewards, cfg.observations):
                walk(part)
            self.assertGreaterEqual(len(found), 4)
            self.assertFalse(set(found) - have)

    def test_score_and_collect(self):
        import stamp_prim_env as pe

        cfg = pe.score_cfg(pe.StampTiltEnvCfg(), VAL, 64)
        self.assertEqual((cfg.bank_size, cfg.first_seed, cfg.scene.num_envs), (0, VAL, 64))
        with self.assertRaises((ValueError, splits.SplitLeakError)):
            pe.score_cfg(pe.StampTiltEnvCfg(), 1_999_999, 2)
        cfg = pe.collect_cfg(pe.StampTiltEnvCfg(), 32, 0)
        self.assertEqual((cfg.primitive, cfg.terminations.object_released), (plab.MIXED, None))
        with self.assertRaises(KeyError):
            pe.select_reward("press", "eureka")
        with self.assertRaises(KeyError):
            pe.select_reward("tilt", "handwritten-stamp-v2")
        try:
            pe.select_reward("press", "handwritten-stamp-v2")
            self.assertIsInstance(pe.StampPressEnvCfg().rewards, pe.PressRewardsV2Cfg)
            self.assertEqual(pe.StampTiltEnvCfg().reward_tag, "handwritten-stamp-v1")
        finally:
            pe.select_reward("press", "handwritten-stamp-v1")


class _Scene:
    """The collection env's interface: the observation counts the steps, the teacher's raw action
    names the step, so a row's chunk must be the next 16 steps of its own env."""

    def __init__(self, n):
        from synergy.executor import observation

        self.n, self.device, self.t, self.dim = n, "cpu", 0, observation.OBS_DIM
        self.log = []

    def reset(self):
        self.t = 0

    def observe(self):
        out = torch.zeros(self.n, self.dim)
        out[:, 0], out[:, 1] = self.t, torch.arange(self.n)
        return out

    def k(self):
        press, tilt = (primitives.VOCAB.index(p) for p in plab.PRIMITIVES)
        return torch.where(torch.arange(self.n) % 2 == 1, tilt, press)

    def theta(self):
        rows = [theta_row(tilt=TILT) if i % 2 else theta_row(press=PRESS) for i in range(self.n)]
        return torch.as_tensor(np.stack(rows), dtype=torch.float32)

    def held(self):
        return torch.ones(self.n, dtype=torch.bool)

    def teacher_raw(self):
        out = torch.zeros(self.n, 7)
        out[:, 0], out[:, 6] = self.t / 1000, 1.0
        return out

    def step(self, raw):
        self.log.append(raw.clone())
        self.t += 1


def _tiny(**kw):
    from synergy.executor import model, observation

    cfg = model.ExecutorConfig(obs_dim=observation.OBS_DIM, **kw)
    torch.manual_seed(0)
    return model.ExecutorNet(cfg)


@NEED_IMAGE
class ExecutorTest(unittest.TestCase):
    def test_only_executed_teacher_chunks_are_rows(self):
        import executor_teacher as et
        import stamp_exec_lib as sl
        from synergy.executor import dagger

        cfg = dagger.DaggerConfig(n_envs=8, chunks_per_episode=3)
        scene, data = _Scene(8), dagger.Dataset()
        g = torch.Generator().manual_seed(1)
        seen = sl.collect_takeover(scene, _tiny(), cfg, 0.5, g, data)
        self.assertEqual(seen["rows"] + seen["student_chunks"], 24)
        self.assertGreater(seen["student_chunks"], 0)
        obs, k, theta, action = data.tensors()
        self.assertEqual(len(obs), seen["rows"])
        for row in range(len(obs)):
            t0, env = int(obs[row, 0]), int(obs[row, 1])
            ran = et.to_command(torch.stack([scene.log[t0 + i][env] for i in range(16)]))
            torch.testing.assert_close(action[row], ran)
            want = torch.arange(t0, t0 + 16) / 1000 * 0.05
            torch.testing.assert_close(action[row, :, 0], want)
            self.assertEqual(int(k[row]), int(scene.k()[env]))
        self.assertEqual(sl.counts(data, primitives.VOCAB)["coactive_rows"], 0)

    def test_takeover_run_save_load_and_the_two_fits(self):
        import stamp_exec_lib as sl
        from synergy.executor import dagger

        self.assertEqual([sl.teacher_share(i) for i in range(4)], [1.0, 0.5, 0.5, 0.5])
        cube = dagger.Dataset()
        g = torch.Generator().manual_seed(2)
        n, k = 32, primitives.VOCAB.index("transport")
        cube.add(
            torch.randn(n, 56, generator=g),
            torch.full((n,), k),
            torch.zeros(n, primitives.PARAM_DIM),
            torch.randn(n, 16, 7, generator=g) * 0.01,
        )
        cfg = dagger.DaggerConfig(
            iterations=2, n_envs=8, chunks_per_episode=2, train_steps=3, batch_size=8
        )
        stamp, rec = sl.run_takeover(_Scene(8), cube, cfg, log=lambda m: None)
        self.assertEqual(rec[0]["rows"], 16)
        self.assertIsNone(rec[-1]["loss"])
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "x.pt"
            with self.assertRaises(splits.SplitLeakError):
                sl.save_rows(f, stamp, {"split": "val"})
            sl.save_rows(f, stamp, {"split": "train"})
            back, _ = sl.load_rows(f)
        both = sl.merge(cube, back)
        self.assertEqual(len(both), n + len(stamp))
        nets = [sl.fit(both, null, steps=4)[0] for null in sl.NULLS]
        self.assertEqual([x.cfg.null_target for x in nets], list(sl.NULLS))
        a, b = (dict(x.named_buffers()) for x in nets)
        for name in a:
            torch.testing.assert_close(a[name], b[name])  # same normalisation
        self.assertEqual(*(sum(p.numel() for p in x.parameters()) for x in nets))

    def test_a_row_with_the_other_primitives_parameters_is_refused(self):
        import stamp_exec_lib as sl
        from synergy.executor import dagger

        d = dagger.Dataset()
        theta = torch.as_tensor(theta_row(tilt=TILT), dtype=torch.float32)[None]
        press = torch.tensor([primitives.VOCAB.index("press")])
        d.add(torch.zeros(1, 56), press, theta, torch.zeros(1, 16, 7))
        with self.assertRaises(RuntimeError):
            sl.counts(d, primitives.VOCAB)

    def test_a_coactive_row_of_any_primitive_is_refused(self):
        """Also a row that is neither a press nor a tilt row (t_52ecb418, D56(g))."""
        import stamp_exec_lib as sl
        from synergy.executor import dagger

        d = dagger.Dataset()
        theta = torch.as_tensor(theta_row(press=PRESS, tilt=TILT), dtype=torch.float32)[None]
        transport = torch.tensor([primitives.VOCAB.index("transport")])
        d.add(torch.zeros(1, 56), transport, theta, torch.zeros(1, 16, 7))
        with self.assertRaises(RuntimeError):
            sl.counts(d, primitives.VOCAB)

    def test_collection_stops_before_the_first_step_of_a_coactive_command(self):
        import stamp_exec_lib as sl
        from synergy.executor import dagger

        class Both(_Scene):
            def theta(self):
                out = super().theta()
                out[3] = torch.as_tensor(theta_row(press=PRESS, tilt=TILT), dtype=torch.float32)
                return out

        cfg = dagger.DaggerConfig(n_envs=8, chunks_per_episode=3)
        scene, data = Both(8), dagger.Dataset()
        with self.assertRaises(RuntimeError):
            sl.collect_takeover(scene, _tiny(), cfg, 1.0, torch.Generator().manual_seed(1), data)
        self.assertEqual((len(scene.log), len(data)), (0, 0))

    def test_rows_of_another_split_are_not_loaded(self):
        import stamp_exec_lib as sl

        rows = {
            "obs": torch.zeros(1, 56),
            "k": torch.zeros(1, dtype=torch.long),
            "theta": torch.zeros(1, primitives.PARAM_DIM),
            "action": torch.zeros(1, 16, 7),
        }
        with tempfile.TemporaryDirectory() as d:
            for split in ("val", "train", None):
                meta = {} if split is None else {"split": split}
                torch.save({**rows, "meta": meta}, f"{d}/{split}.pt")
            self.assertEqual(len(sl.load_rows(f"{d}/train.pt")[0]), 1)
            for other in ("val", None):
                with self.assertRaises(splits.SplitLeakError):
                    sl.load_rows(f"{d}/{other}.pt")

    def test_chunk_policy_replans_per_env(self):
        import stamp_exec_lib as sl

        scene, net = _Scene(4), _tiny()
        calls = []
        real = sl.sample.sample
        with mock.patch.object(
            sl.sample, "sample", lambda *a, **k: calls.append(len(a[1])) or real(*a, **k)
        ):
            policy = sl.ChunkPolicy(net, "press", scene.observe, scene.theta, seed=0)
            policy.reset(torch.ones(4, dtype=torch.bool))
            for _ in range(16):
                self.assertEqual(tuple(policy().shape), (4, 7))
            self.assertEqual(calls, [4])
            policy()
            policy.reset(torch.tensor([False, True, False, False]))
            policy()
        self.assertEqual(calls, [4, 4, 1])

    def test_the_teacher_loader_is_the_actor(self):
        import stamp_exec

        torch.manual_seed(0)
        mlp = torch.nn.Sequential(torch.nn.Linear(62, 256), torch.nn.ELU(), torch.nn.Linear(256, 7))
        state = {f"mlp.{k}": v for k, v in mlp.state_dict().items()}
        state["distribution.log_std_param"] = torch.zeros(7)
        x = torch.randn(5, 62)
        with tempfile.TemporaryDirectory() as d:
            torch.save({"actor_state_dict": state}, f"{d}/a.pt")
            torch.testing.assert_close(stamp_exec.load_actor(f"{d}/a.pt", "cpu")(x), mlp(x))
            state["obs_normalizer._mean"] = torch.zeros(62)
            torch.save({"actor_state_dict": state}, f"{d}/b.pt")
            with self.assertRaises(RuntimeError):
                stamp_exec.load_actor(f"{d}/b.pt", "cpu")

    def test_teacher_argv(self):
        import stamp_exec

        with self.assertRaises(ValueError):
            stamp_exec.teachers(["press=/a.pt", "tilt=/b.pt"], "stamp")  # no sha256
        with self.assertRaises(ValueError):
            stamp_exec.teachers([f"press=/a.pt:{SHA}"], "cube")
        with self.assertRaises(ValueError):  # only the press has a script
            stamp_exec.teachers(["press=scripted", "tilt=scripted"], "stamp")
        with self.assertRaisesRegex(ValueError, "needs the teachers"):
            stamp_exec.teachers(["press=scripted"], "stamp")


@unittest.skipUnless(torch is not None, "needs torch")
class PressScriptTest(unittest.TestCase):
    """The batched press law is `synergy/held_tool.py`'s, env by env (D55)."""

    def test_it_is_the_host_law_step_by_step(self):
        import stamp_press_script as sp
        from synergy import held_tool

        tool = {"foot": "round", "foot_radius": ROUND.foot_radius, "ball_depth": ROUND.ball_depth}
        rng = np.random.default_rng(0)
        n, dt = 6, 0.02
        law = sp.PressScript(n, dt, ROUND.foot_radius)
        band = np.array([[6.0, 12.0]] * n)
        point = np.array([[0.5, 0.0, 0.02]] * n)
        start = point + np.array([0.03, -0.02, 0.10]) + rng.uniform(-0.01, 0.01, (n, 3))
        hosts, down = [], held_tool.TOOL_DOWN
        for i in range(n):
            h = held_tool.HeldToolExpert(tool, dt)
            h.params = {"press": dict(zip(primitives.PARAMS["press"], (*point[i], *band[i])))}
            h.goal_quat, h.foot_in_hand = down.copy(), np.zeros(3)
            hosts.append(h)
        centre = start.copy()
        for step in range(200):
            force = np.where(
                centre[:, 2] - ROUND.foot_radius - point[:, 2] < 0.001, rng.uniform(0, 20, n), 0.0
            )
            got = law.target(
                *(torch.as_tensor(x) for x in (centre, point, force, band[:, 0], band[:, 1]))
            )
            for i, h in enumerate(hosts):
                state = types.SimpleNamespace(
                    obj_pos=centre[i] - np.array([0, 0, ROUND.ball_depth]),
                    obj_quat=np.array([0.0, 0, 0, 1]),
                    press_force=float(force[i]),
                )
                want = h._press(state, h.params["press"])  # foot_in_hand = 0: the centre's goal
                np.testing.assert_allclose(got[i].numpy(), want, atol=1e-9, err_msg=f"step {step}")
            centre = centre + np.clip(
                got.numpy() - centre, -0.003, 0.003
            )  # the foot follows slowly
        self.assertTrue((law.height.numpy() < sp.HOVER).any())  # the force loop was reached

    def test_reset_restarts_one_env_only(self):
        import stamp_press_script as sp

        law = sp.PressScript(2, 0.02, 0.012)
        z = lambda h: torch.tensor([[0.5, 0.0, 0.02 + 0.012 + h]] * 2, dtype=torch.float64)  # noqa: E731
        point, f = (
            torch.tensor([[0.5, 0.0, 0.02]] * 2, dtype=torch.float64),
            torch.zeros(2, dtype=torch.float64),
        )
        law.target(z(0.10), point, f, f + 6, f + 12)
        law.target(z(0.10), point, f, f + 6, f + 12)
        before = law.height.clone()
        law.reset(torch.tensor([True, False]))
        law.target(z(0.05), point, f, f + 6, f + 12)
        self.assertAlmostEqual(float(law.height[0]), 0.05 - sp.DESCENT * 0.02, places=9)
        self.assertAlmostEqual(float(law.height[1]), float(before[1]) - sp.DESCENT * 0.02, places=9)


def main() -> int:
    if REQUIRE_ISAACLAB and not HAVE_ISAACLAB:
        print("stamp prim offline: Isaac Lab is missing")
        return 1
    res = unittest.TextTestRunner(verbosity=1).run(
        unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    )
    bad, skipped = len(res.failures) + len(res.errors), len(res.skipped)
    print(
        f"stamp prim offline: {bad} failed, {res.testsRun - bad - skipped} passed, {skipped} skipped"
    )
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
