"""Offline (no GPU, no Kit) checks of Pilot B step 2: the DAgger distillation, the executor
as a single-primitive policy, the student / teacher pairing and the MLflow record.

    python3 isaaclab/test_executor_distill_offline.py                  # host: numpy half
    isaaclab.sh -p /opt/brainstack-tree/isaaclab/test_executor_distill_offline.py --require-torch
                                                    # in brainstack-isaaclab on the TREE (CPU)

Host half:
  * the teachers are D36 / D37's: transport handwritten-v2, tilt handwritten-v2b, hashes =
    the README rows
  * `check_fits`: 14 chunks x 16 steps + a teacher chunk fit in 250 steps, 15 do not
  * `paired`: refuses different episodes, the 2 x 2 table, Wilson, McNemar, error stats
    without early ends
  * `executor_track`: the refusals (dirty commit, another commit, teacher hash, reward, split,
    another executor) and the argv of a good run (experiment, tags, metrics)
  * scripts/executor_distill.sh dry run: argv and its guards
In-image half (torch on CPU, the adapter tests' fake port):
  * `run_distill`: rows per primitive, train seeds, the record, a config that does not fit is
    refused before any reset
  * `ExecutorPolicy`: one chunk per `execute_steps` calls, raw = to_raw(chunk step), the
    primitive's k and theta slots, `reset(dones)` re-plans only those envs and resets the last
    command, clip_actions
  * the executor through `primitive_eval.run_eval` (what `_eval` does once the env exists)
  * `actor_policy` feeds ONE observation group as a TensorDict
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for _p in (HERE, REPO):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import executor_distill_lib as dl  # noqa: E402
import executor_teacher as et  # noqa: E402
import executor_track  # noqa: E402
import primitive_eval as pe  # noqa: E402
import primitive_lab as lab  # noqa: E402
from synergy import primitives  # noqa: E402

try:
    import torch

    HAVE_TORCH = True
except ModuleNotFoundError:
    torch = None
    HAVE_TORCH = False

REQUIRE_TORCH = "--require-torch" in sys.argv
if REQUIRE_TORCH:
    sys.argv.remove("--require-torch")
needs_torch = unittest.skipUnless(HAVE_TORCH, "torch is not installed here (runs in the image)")

SHA_T = "445f535593f1292af65813f25b89e035df135ce6ff505d9104bbdbc27f0df028"
SHA_R = "f010f0d145705435544ee13b5f382ce1293b7a80751816fd11f991089810a6f0"


class Teachers(unittest.TestCase):
    def test_the_teachers_are_d36_and_d37_with_their_readme_hashes(self):
        self.assertEqual(
            dl.TEACHER_REWARDS, {"transport": "handwritten-v2", "tilt": "handwritten-v2b"}
        )
        self.assertEqual(dl.teacher_sha256("transport"), SHA_T)
        self.assertEqual(dl.teacher_sha256("tilt"), SHA_R)
        with self.assertRaises(KeyError):
            dl.teacher_sha256("pour")

    def test_the_distillation_settings_are_pinned(self):
        self.assertEqual(
            dl.DISTILL_DAGGER,
            {"iterations": 10, "n_envs": 4096, "chunks_per_episode": 14, "execute_steps": None,
             "beta0": 1.0, "beta_decay": 0.5, "train_steps": 4000, "batch_size": 1024,
             "lr": 1e-3, "seed": 0},
        )  # fmt: skip
        self.assertEqual(dl.DISTILL_SPLIT, "train")


class Fits(unittest.TestCase):
    def cfg(self, chunks, execute=None):
        return types.SimpleNamespace(chunks_per_episode=chunks, execute_steps=execute)

    def test_fourteen_chunks_fit_fifteen_do_not(self):
        self.assertEqual(dl.check_fits(self.cfg(14), 16, 250), 224)
        with self.assertRaisesRegex(ValueError, "do not fit"):
            dl.check_fits(self.cfg(15), 16, 250)

    def test_the_boundary_and_execute_steps(self):
        self.assertEqual(dl.check_fits(self.cfg(29, 8), 16, 250), 232)  # 232 + 16 = 248 < 250
        with self.assertRaises(ValueError):
            dl.check_fits(self.cfg(30, 8), 16, 250)  # 240 + 16 = 256
        self.assertEqual(dl.check_fits(self.cfg(2, 100), 16, 49), 32)  # 32 + 16 = 48 < 49
        with self.assertRaises(ValueError):
            dl.check_fits(self.cfg(2, None), 16, 48)  # 48 >= 48


def _cols(success, early, error, params=None):
    n = len(success)
    return {
        "success": np.array(success, dtype=bool),
        "early": np.array(early, dtype=bool),
        "error": np.array(error, dtype=np.float64),
        "params": np.arange(3 * n, dtype=np.float64).reshape(n, 3) if params is None else params,
    }


class Paired(unittest.TestCase):
    def test_table_rates_and_errors(self):
        s = _cols([1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 0, 0], [0.01, -0.02, 0.2, 5.0, 0.03, np.nan])
        t = _cols([1, 0, 1, 0, 1, 1], [0, 0, 0, 0, 0, 0], [0.005, 0.1, 0.01, 0.3, 0.02, 0.01])
        out = dl.paired("transport", s, t)
        self.assertEqual(
            out["table"], {"both": 3, "student_only": 1, "teacher_only": 1, "neither": 1}
        )
        self.assertEqual(out["student"]["successes"], 4)
        self.assertEqual(out["teacher"]["successes"], 4)
        self.assertEqual(out["student"]["early_done"], 1)
        # early end (5.0) and the non-finite one are not in the error statistics
        self.assertEqual(out["student"]["error"]["used"], 4)
        self.assertAlmostEqual(out["student"]["error"]["max"], 0.2)
        self.assertAlmostEqual(out["student"]["error"]["median"], 0.025)
        self.assertEqual(out["teacher"]["error"]["used"], 6)
        lo, hi = out["student"]["wilson95"]
        self.assertTrue(0 < lo < 4 / 6 < hi < 1)
        self.assertEqual(out["mcnemar_exact_p"], 1.0)
        self.assertEqual(out["error_unit"], "m")
        self.assertEqual(out["tolerance"], pe.tolerance("transport"))

    def test_an_early_end_is_never_a_success(self):
        s = _cols([1, 1], [1, 0], [0.0, 0.0])
        t = _cols([1, 1], [0, 0], [0.0, 0.0])
        out = dl.paired("tilt", s, t)
        self.assertEqual(out["student"]["successes"], 1)
        self.assertEqual(out["table"]["teacher_only"], 1)
        self.assertEqual(out["error_unit"], "rad")

    def test_other_episodes_are_refused(self):
        s = _cols([1, 1], [0, 0], [0.0, 0.0])
        t = _cols([1, 1], [0, 0], [0.0, 0.0])
        t["params"] = t["params"].copy()
        t["params"][1, 2] += 1e-3
        with self.assertRaisesRegex(ValueError, "not the same val episodes"):
            dl.paired("transport", s, t)
        with self.assertRaisesRegex(ValueError, "not the same val episodes"):
            dl.paired("transport", s, _cols([1], [0], [0.0]))

    def test_mcnemar_on_a_lopsided_table(self):
        s = _cols([0] * 10, [0] * 10, [0.1] * 10)
        t = _cols([1] * 10, [0] * 10, [0.0] * 10)
        out = dl.paired("transport", s, t)
        self.assertAlmostEqual(out["mcnemar_exact_p"], 2 / 2**10)


# --------------------------------------------------------------------------- tracker
COMMIT = "abcdef123456"


def _write_run(
    root: Path, *, student_over=None, teacher_over=None, distill_over=None, commit=COMMIT
):
    """A fake store: distill.json, student and teacher summaries with their .npz, every file
    stamped with `commit`."""
    d = root / "isaaclab/executor/distill/run1"
    d.mkdir(parents=True)
    tdir = root / "teachers"
    tdir.mkdir()
    distill = {
        "git_commit": commit, "checkpoint_sha256": "e" * 64, "split": "train",
        "seeds": [0, 9], "env_seed": 0, "task": lab.TASKS["transport"], "clip_actions": None,
        "obs_version": "priv-v1", "rows": [10, 20], "losses": [0.5, 0.2], "dagger_s": 12.0,
        "dagger": {"seed": 0}, "adapter": {"not_held_rows": 3},
        "size": {"alone": {"params": 494576, "fp16_weight_bytes": 989152, "network_calls_per_chunk": 8}},
        "params": {"executor.p_drop": 0.15, "executor.euler_steps": 8, "executor.hidden": 256,
                   "executor.depth": 3, "executor.null_target": "dropout"},
        "teachers": {"transport": {"sha256": SHA_T}, "tilt": {"sha256": SHA_R}},
    }  # fmt: skip
    distill.update(distill_over or {})
    (d / "distill.json").write_text(json.dumps(distill))
    files = {}
    for prim, sha in (("transport", SHA_T), ("tilt", SHA_R)):
        cols = _cols([1, 0, 1], [0, 0, 0], [0.01, 0.2, 0.02])
        for who, folder in (("student", d), ("teacher", tdir)):
            npz = folder / f"{who}_{prim}.npz"
            pe.save_per_episode(str(npz), cols)
            summ = {
                "split": "val", "git_commit": commit, "primitive": prim, "seed": 1000000,
                "episodes": 3, "scored_at_step": 249,
                "off_axis_run": {"per_episode_file": "/checkpoints/" + str(npz.relative_to(root))},
            }  # fmt: skip
            if who == "student":
                summ.update(checkpoint_sha256="e" * 64, reward=f"executor:{dl.TEACHER_REWARDS[prim]}",
                            executor={"execute_steps": 16})  # fmt: skip
                summ.update((student_over or {}).get(prim, {}))
            else:
                summ.update(checkpoint_sha256=sha, reward=dl.TEACHER_REWARDS[prim])
                summ.update((teacher_over or {}).get(prim, {}))
            path = folder / f"{who}_{prim}.json"
            path.write_text(json.dumps(summ))
            files[f"{who}_{prim}"] = "/checkpoints/" + str(path.relative_to(root))
    argv = ["--distill", "/checkpoints/isaaclab/executor/distill/run1/distill.json",
            "--wall-s", "1800", "--store", str(root), "--task-id", "t_x", "--dry-run"]  # fmt: skip
    for key, path in files.items():
        who, prim = key.split("_")
        argv += [f"--{who}-{prim}", path]
    return argv


class Track(unittest.TestCase):
    def run_track(self, **over):
        with tempfile.TemporaryDirectory() as tmp:
            argv = _write_run(Path(tmp), **over)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = executor_track.main(argv)
            paired = Path(tmp) / "isaaclab/executor/distill/run1/val_paired.json"
            return rc, buf.getvalue(), (json.loads(paired.read_text()) if paired.exists() else None)

    def test_a_good_run_is_one_argv_under_synergy_w3(self):
        rc, out, pairs = self.run_track()
        self.assertEqual(rc, 0, out)
        cmd = out.split("dry run: ", 1)[1]
        self.assertIn("--experiment synergy/w3/franka-executor", cmd)
        for tag in ("reward=handwritten", "device=rtx5090", "split=val", f"git_commit={COMMIT}",
                    f"teacher_sha256_transport={SHA_T}", f"teacher_sha256_tilt={SHA_R}",
                    "seed=0", "task_id=t_x"):  # fmt: skip
            self.assertIn(f"--tag {tag}", cmd)
        for metric in (
            "gpu_hours=0.5",
            "transport_student_successes=2",
            "tilt_teacher_successes=2",
            "params=494576",
            "network_calls_per_chunk=8",
            "fp16_weight_bytes=989152",
        ):
            self.assertIn(f"--metric {metric}", cmd)
        self.assertIn("--param teacher.tilt.reward=handwritten-v2b", cmd)
        self.assertIn("--param executor.null_target=dropout", cmd)
        self.assertEqual(pairs["transport"]["table"]["both"], 2)

    def test_refusals(self):
        # each case names the reason it must be refused for, so it cannot pass on another check
        cases = {
            "dirty, every file": (dict(commit=COMMIT + "-dirty"), "-dirty"),
            "unknown commit": (dict(commit="unknown"), "unknown"),
            "dirty distill only": (dict(distill_over={"git_commit": COMMIT + "-dirty"}), "-dirty"),
            "another commit": (dict(student_over={"tilt": {"git_commit": "0" * 12}}), "commit"),
            "teacher hash": (dict(teacher_over={"transport": {"checkpoint_sha256": "0" * 64}}), "README row"),
            "teacher reward": (dict(teacher_over={"tilt": {"reward": "handwritten"}}), "reward"),
            "another executor": (dict(student_over={"tilt": {"checkpoint_sha256": "f" * 64}}), "another executor"),
            "seed": (dict(teacher_over={"tilt": {"seed": 1000001}}), "seeds"),
        }  # fmt: skip
        for split in ("train", "calib", "test_id", "test_compound"):
            cases[f"student split {split}"] = (
                dict(student_over={"transport": {"split": split}}),
                "not val",
            )
            cases[f"teacher split {split}"] = (
                dict(teacher_over={"tilt": {"split": split}}),
                "not val",
            )
        for name, (over, why) in cases.items():
            with self.subTest(name):
                rc, out, pairs = self.run_track(**over)
                self.assertEqual(rc, 2, out)
                self.assertIn("EXECUTOR_TRACK_REFUSED", out)
                self.assertIn(why, out)
                self.assertIsNone(pairs)


@unittest.skipUnless((REPO / "scripts" / "executor_distill.sh").exists(), "scripts/ is not mounted")
class Wrapper(unittest.TestCase):
    def run_sh(self, *argv):
        env = {"PATH": "/usr/bin:/bin", "NAS_CHECKPOINTS": "/tmp/none", "HOME": "/tmp"}
        p = subprocess.run(["bash", str(REPO / "scripts/executor_distill.sh"), *argv],
                           capture_output=True, text=True, env=env, cwd=REPO)  # fmt: skip
        return p.returncode, p.stdout + p.stderr

    def test_dry_run_argv(self):
        rc, out = self.run_sh("train", "--teacher", "transport=/checkpoints/a/m.pt", "--teacher",
                              "tilt=/checkpoints/b/m.pt", "--label", "x1", "--dry-run")  # fmt: skip
        self.assertEqual(rc, 0, out)
        for part in ("executor_distill.py --headless --mode train --seed 0",
                     "--teacher transport=/checkpoints/a/m.pt", "--teacher tilt=/checkpoints/b/m.pt",
                     "--out-dir /checkpoints/isaaclab/executor/distill/x1", "--iterations 10",
                     "--chunks 14", "--train-steps 4000", "--batch-size 1024",
                     ":/opt/brainstack-tree/synergy:ro"):  # fmt: skip
            self.assertIn(part, out)
        rc, out = self.run_sh("eval", "--primitive", "tilt", "--executor", "/checkpoints/d/executor.pt",
                              "--executor-sha256", "a" * 64, "--dry-run")  # fmt: skip
        self.assertEqual(rc, 0, out)
        self.assertIn("--mode eval --seed 1000000", out)
        self.assertIn("--out /checkpoints/d/eval_tilt_seed1000000_n4096.json", out)

    def test_guards(self):
        t = ["--teacher", "transport=/checkpoints/a.pt", "--teacher", "tilt=/checkpoints/b.pt"]
        bad = [
            ["train", *t, "--seed", "2000000", "--dry-run"],
            ["train", "--teacher", "transport=/checkpoints/a.pt", "--dry-run"],
            ["train", "--teacher", "pour=/checkpoints/a.pt", "--teacher", "tilt=/checkpoints/b.pt", "--dry-run"],
            ["train", "--teacher", "transport=/tmp/a.pt", "--teacher", "tilt=/checkpoints/b.pt", "--dry-run"],
            ["eval", "--primitive", "tilt", "--executor", "/checkpoints/e.pt", "--executor-sha256",
             "a" * 64, "--seed", "5", "--dry-run"],
            ["eval", "--primitive", "pour", "--executor", "/checkpoints/e.pt", "--executor-sha256",
             "a" * 64, "--dry-run"],
            ["eval", "--primitive", "tilt", "--executor", "/checkpoints/e.pt", "--dry-run"],
            ["eval", "--primitive", "tilt", "--executor", "/checkpoints/e.pt", "--executor-sha256",
             "a" * 64, "--seed", "3000000", "--dry-run"],
            ["wipe"],
        ]  # fmt: skip
        for argv in bad:
            with self.subTest(argv):
                rc, out = self.run_sh(*argv)
                self.assertEqual(rc, 2, out)


# --------------------------------------------------------------------------- torch half
if HAVE_TORCH:
    import test_executor_teacher_offline as tet  # the fake port and fake teachers


class _Term:
    """A command term over a fake port: command (N, 3), reference pose of the episode."""

    def __init__(self, port, primitive, seed=0):
        g = torch.Generator().manual_seed(seed)
        s = port.state()
        start_b = s["obj_pos"] - s["root_pos"]
        self.command = et.sample_command(primitive, start_b, g)
        self.ref_obj_pos_w = s["obj_pos"].clone()
        self.ref_obj_quat_w = s["obj_quat"].clone()
        self.target_w = s["root_pos"] + self.command


def _small_net(seed=0):
    from synergy.executor import model

    torch.manual_seed(seed)
    return model.ExecutorNet(model.ExecutorConfig(obs_dim=56, hidden=32, depth=1, euler_steps=2))


@needs_torch
class Distill(unittest.TestCase):
    def test_run_distill_through_the_adapter(self):
        from synergy.executor import dagger, model

        port = tet.FakePort(n=16)
        cfg = dagger.DaggerConfig(iterations=2, n_envs=16, chunks_per_episode=3, train_steps=10,
                                  batch_size=32, seed=3)  # fmt: skip
        ecfg = model.ExecutorConfig(obs_dim=56, hidden=32, depth=1)
        logs = []
        net, rec = dl.run_distill(port, dict(tet.POLICIES), cfg, ecfg, log=logs.append)
        self.assertFalse(net.training)
        self.assertEqual(rec["rows"], [48, 96])
        self.assertEqual(sum(rec["rows_per_primitive"].values()), 96)
        self.assertEqual(set(rec["rows_per_primitive"]), {"transport", "tilt"})
        self.assertEqual(rec["seeds"], [0, 1])
        self.assertEqual(rec["episodes"], 2)
        self.assertEqual(rec["split"], "train")
        self.assertEqual(rec["obs_version"], "priv-v1")
        self.assertEqual(rec["adapter"]["teacher_calls"], 6)
        self.assertEqual(rec["dagger"]["seed"], 3)
        self.assertEqual(rec["executor"]["executor.null_target"], "dropout")
        self.assertEqual(rec["executor"]["executor.prediction"], "x1")
        self.assertEqual(len(logs), 2)
        json.dumps(rec)  # JSON-able
        # the gripper labels of the fake teachers are closed: the record says so
        self.assertEqual(rec["label_gripper_closed_frac"], 1.0)

    def test_a_config_that_does_not_fit_or_another_size_is_refused_before_any_reset(self):
        from synergy.executor import dagger, model

        port = tet.FakePort(n=4, episode_steps=40)
        port.log.clear()
        cfg = dagger.DaggerConfig(iterations=1, n_envs=4, chunks_per_episode=2, train_steps=1)
        with self.assertRaisesRegex(ValueError, "do not fit"):
            dl.run_distill(port, dict(tet.POLICIES), cfg)
        cfg = dagger.DaggerConfig(iterations=1, n_envs=8, chunks_per_episode=1, train_steps=1)
        with self.assertRaisesRegex(ValueError, "n_envs"):
            dl.run_distill(port, dict(tet.POLICIES), cfg)
        cfg = dagger.DaggerConfig(iterations=1, n_envs=4, chunks_per_episode=1, train_steps=1)
        with self.assertRaisesRegex(ValueError, "obs_dim"):
            dl.run_distill(port, dict(tet.POLICIES), cfg, model.ExecutorConfig(obs_dim=48))
        self.assertEqual(port.log, [])

    def test_the_default_size_at_priv_v1(self):
        from synergy.executor import model

        net = model.ExecutorNet(model.ExecutorConfig(obs_dim=56))
        rep = dl.size_report(net)
        self.assertEqual(rep["alone"]["params"], 492528 + 8 * 256)
        self.assertEqual(rep["alone"]["network_calls_per_chunk"], 8)
        self.assertEqual(rep["alone"]["rows_per_call"], 1)
        self.assertEqual(rep["f2_pair"]["rows_per_call"], 3)
        self.assertEqual(rep["alone"]["fp16_weight_bytes"], 2 * rep["alone"]["params"])


@needs_torch
class Policy(unittest.TestCase):
    def setUp(self):
        self.port = tet.FakePort(n=6)
        self.term = _Term(self.port, "tilt")

    def test_one_chunk_per_horizon_and_the_raw_action_is_its_step(self):
        net = _small_net()
        pol = dl.ExecutorPolicy(net, self.port, self.term, "tilt", seed=1)
        first = None
        for i in range(20):
            raw = pol(None)
            if i == 0:
                first = pol.chunk.clone()
            if i < 16:
                torch.testing.assert_close(raw, et.to_raw(first[:, i]))
            self.port.apply(raw)
            pol.reset(torch.zeros(6, dtype=torch.bool))
        self.assertEqual(pol.stats["chunks"], 12)  # 6 envs x 2 chunks in 20 steps
        self.assertFalse(torch.equal(pol.chunk, first))
        torch.testing.assert_close(pol.last_command, et.to_command(raw))

    def test_k_theta_and_the_observation(self):
        from synergy.executor import sample

        net = _small_net()
        seen = {}

        def spy(n, obs, k, theta, generator=None):
            seen.update(obs=obs.clone(), k=k, theta=theta.clone())
            return torch.zeros(obs.shape[0], 16, 7)

        orig = sample.sample
        sample.sample = spy
        try:
            pol = dl.ExecutorPolicy(net, self.port, self.term, "tilt")
            pol(None)
        finally:
            sample.sample = orig
        self.assertEqual(seen["k"], net.cfg.index("tilt"))
        off = primitives.PARAM_OFFSETS["tilt"]
        torch.testing.assert_close(seen["theta"][:, off : off + 3], self.term.command)
        rest = seen["theta"].clone()
        rest[:, off : off + 3] = 0
        self.assertEqual(float(rest.abs().sum()), 0.0)
        want = et.observation.build(
            et.priv_state(self.port.state(), self.term.ref_obj_pos_w, self.term.ref_obj_quat_w,
                          torch.tensor(et.observation.RESET_COMMAND).repeat(6, 1))
        )  # fmt: skip
        torch.testing.assert_close(seen["obs"], want)

    def test_reset_replans_only_those_envs_and_resets_the_last_command(self):
        net = _small_net()
        pol = dl.ExecutorPolicy(net, self.port, self.term, "tilt", seed=2)
        for _ in range(3):
            self.port.apply(pol(None))
        before = pol.chunk.clone()
        dones = torch.tensor([False, True, False, False, True, False])
        pol.reset(dones)
        # after a reset: no motion and the gripper CLOSED (1), as written, not read from the module
        closed = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        torch.testing.assert_close(pol.last_command[1], closed)
        torch.testing.assert_close(pol.last_command[4], closed)
        self.assertNotEqual(float(pol.last_command[0, 6]), -1.0)  # untouched rows keep theirs
        self.assertEqual(pol.stats["resets"], 2)
        pol(None)
        self.assertEqual(pol.stats["chunks"], 6 + 2)
        same = [torch.equal(pol.chunk[i], before[i]) for i in range(6)]
        self.assertEqual(same, [True, False, True, True, False, True])
        self.assertEqual(pol.pos.tolist(), [4, 1, 4, 4, 1, 4])

    def test_the_first_observation_has_no_motion_and_the_gripper_closed(self):
        net = _small_net()
        pol = dl.ExecutorPolicy(net, self.port, self.term, "tilt")
        closed = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        torch.testing.assert_close(pol.last_command, closed.repeat(6, 1))
        last = et.observation.split(pol.observe())["last_command"]
        torch.testing.assert_close(torch.as_tensor(last), closed.repeat(6, 1))

    def test_execute_steps_and_clip(self):
        net = _small_net()
        pol = dl.ExecutorPolicy(net, self.port, self.term, "transport", execute_steps=4,
                                clip_actions=0.5)  # fmt: skip
        for _ in range(9):
            raw = pol(None)
            self.assertLessEqual(float(raw.abs().max()), 0.5)
        self.assertEqual(pol.stats["chunks"], 6 * 3)
        with self.assertRaises(KeyError):
            dl.ExecutorPolicy(net, self.port, self.term, "pour")


class _RunEnv:
    """A fake RSL-RL wrapper + env over the fake port, for `primitive_eval.run_eval`."""

    step_dt = 0.02

    def __init__(self, port, primitive, horizon=40):
        from unittest import mock

        self.port, self.num_envs, self.device = port, port.num_envs, "cpu"
        self.max_episode_length = horizon
        self.term = _Term(port, primitive)
        self.arm = types.SimpleNamespace(processed_actions=torch.zeros(port.num_envs, 6))
        self.command_manager = mock.Mock()
        self.command_manager.get_term = lambda name: self.term
        self.action_manager = mock.Mock()
        self.action_manager.get_term = lambda name: self.arm
        self.episode_length_buf = torch.zeros(port.num_envs, dtype=torch.long)
        self.unwrapped = self

    def get_observations(self):
        return torch.zeros(self.num_envs, 48)

    def step(self, raw):
        self.port.apply(raw)
        self.arm.processed_actions = et.to_command(raw)[:, :6]
        self.episode_length_buf += 1
        return self.get_observations(), None, torch.zeros(self.num_envs, dtype=torch.bool), {}

    def sim_state(self, _uenv=None):
        s = self.port.state()
        return {**et.held_state(s), "obj_quat": s["obj_quat"]}


@needs_torch
class Eval(unittest.TestCase):
    def test_the_executor_is_scored_like_a_teacher(self):
        from synergy.executor import dagger

        port = tet.FakePort(n=8)
        cfg = dagger.DaggerConfig(iterations=2, n_envs=8, chunks_per_episode=3, train_steps=50,
                                  batch_size=64)  # fmt: skip
        from synergy.executor import model

        net, _rec = dl.run_distill(port, dict(tet.POLICIES), cfg,
                                   model.ExecutorConfig(obs_dim=56, hidden=32, depth=1))  # fmt: skip
        port.reset(1_000_000)
        env = _RunEnv(port, "transport")
        pol = dl.ExecutorPolicy(net, port, env.term, "transport", seed=1_000_000)
        with tempfile.TemporaryDirectory() as tmp:
            ns = types.SimpleNamespace(
                task=lab.TASKS["transport"], checkpoint="/x/executor.pt", seed=1_000_000,
                reward="executor:handwritten-v2", commit="c", out=f"{tmp}/eval.json",
                off_axis=True, hold_still=False, verified_sha256="e" * 64,
            )  # fmt: skip
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = pe.run_eval(env, env, pol, ns, "val", "transport", env.sim_state)
            self.assertEqual(rc, 0)
            summ = json.loads(Path(ns.out).read_text())
            cols = pe.load_per_episode(f"{tmp}/eval.npz")
        self.assertEqual(summ["episodes"], 8)
        self.assertEqual(summ["checkpoint_sha256"], "e" * 64)
        self.assertEqual(summ["reward"], "executor:handwritten-v2")
        self.assertEqual(cols["params"].shape, (8, 3))
        self.assertEqual(pol.stats["chunks"], 8 * math.ceil(39 / 16))
        self.assertIn("PRIMITIVE_EVAL_OK", buf.getvalue())


@needs_torch
class Actor(unittest.TestCase):
    def test_one_group_as_a_tensordict(self):
        got = {}

        class A:
            obs_groups = ["policy"]

            def __call__(self, td):
                got["keys"] = list(td.keys())
                got["batch"] = tuple(td.batch_size)
                return td["policy"][:, :7] * 2

        pol = dl.actor_policy(A())
        x = torch.arange(3 * 48, dtype=torch.float32).reshape(3, 48)
        torch.testing.assert_close(pol(x), x[:, :7] * 2)
        self.assertEqual(got, {"keys": ["policy"], "batch": (3,)})

        class B(A):
            obs_groups = ["policy", "extra"]

        with self.assertRaisesRegex(ValueError, "ONE"):
            dl.actor_policy(B())


if __name__ == "__main__":
    if REQUIRE_TORCH and not HAVE_TORCH:
        print("executor distill offline: FAIL — --require-torch but torch is not importable")
        sys.exit(1)
    result = unittest.main(verbosity=0, exit=False).result
    failed = len(result.failures) + len(result.errors)
    for case, _ in result.failures + result.errors:
        print(f"  FAIL {case.id()}")
    skipped = len(result.skipped)
    print(
        f"executor distill offline: {failed} failed, {result.testsRun - failed - skipped} passed, "
        f"{skipped} skipped" + ("" if HAVE_TORCH else " (the torch half needs the image)")
    )
    sys.exit(1 if failed else 0)
