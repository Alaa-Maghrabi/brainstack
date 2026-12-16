"""Offline (no GPU, no Kit) checks of the executor's shared observation and teacher adapter.

    python3 isaaclab/test_executor_teacher_offline.py                  # host: numpy half
    isaaclab.sh -p /opt/brainstack-tree/isaaclab/test_executor_teacher_offline.py --require-torch
                                                    # in brainstack-isaaclab on the TREE (CPU)

Host half (synergy/executor/observation.py, numpy; the torch-free parts of
executor_teacher.py):
  * the layout: 56 values, contiguous named fields, version `priv-v1`
  * every field of the observation against values computed by hand with
    `synergy.primitives`' own quaternion code, with the robot root moved AND turned, so a
    world-frame value in a root-frame field fails; units (a 3 cm move reads 0.03)
  * orientations: the same 6 numbers for q and -q, and no jump through w = 0
  * no contact sensor = zero force with the flag at 0; a measured zero has the flag at 1
  * malformed states are refused by key
  * the pour mapping on a start state drawn offline (`pour_lab.draw_start` + `realise`): the
    cup is the object; nothing of the bowl or the beads reaches the observation
  * calib and every test_* split are refused; the committed restore tolerances are pinned
    and each limit is tested at and just above its value
  * scripts/executor_check.sh argv (dry run) and its seed guard
In-image half (torch on CPU, fake port):
  * numpy and torch give the same observation
  * raw action <-> command: scale, per-step bound, gripper clamp, the inverse
  * the teacher's 48 values, term by term, for transport and tilt
  * parameters: the training distribution, the 10 cm rule, theta slots
  * the adapter: call order, seeds of the split, chunk shape, step order and units, one
    primitive's teacher per row, the gripper, mean actions only, the envs untouched after a
    chunk, a restore that loses something raises, an env that resets by itself raises
  * the restore-fidelity check: passes on an exact port, fails (static) on a restore that
    skips the object, fails (replay only) on a hidden state the snapshot does not hold
  * `run_check` (everything executor_restore_check.py does once the env exists)
  * `IsaacHeldObjectPort` on a fake env: joint order, snapshot and restore write-backs
  * DAgger (`synergy.executor.dagger.run_dagger`) through the adapter
"""

from __future__ import annotations

import ast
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

import executor_teacher as et  # noqa: E402
import pour_lab  # noqa: E402
import primitive_lab as lab  # noqa: E402
from synergy import primitives, splits  # noqa: E402
from synergy.executor import observation as ob  # noqa: E402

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


# --------------------------------------------------------------------------- #
# Hand-built states (numpy), checked with synergy.primitives' scalar quaternion code
# --------------------------------------------------------------------------- #
def _q(axis, deg):
    axis = np.asarray(axis, dtype=float)
    return primitives.quat_from_rotvec(axis / np.linalg.norm(axis) * math.radians(deg))


def _state(n=3, seed=0, force=True):
    """A random but well-formed world-frame state with a root that is moved and turned."""
    rng = np.random.default_rng(seed)

    def quats():
        q = rng.normal(size=(n, 4))
        return q / np.linalg.norm(q, axis=-1, keepdims=True)

    return {
        "joint_pos": rng.uniform(-2, 2, (n, 9)),
        "joint_vel": rng.uniform(-1, 1, (n, 9)),
        "root_pos": rng.uniform(-3, 3, (n, 3)),
        "root_quat": quats(),
        "ee_pos": rng.uniform(-3, 3, (n, 3)),
        "ee_quat": quats(),
        "obj_pos": rng.uniform(-3, 3, (n, 3)),
        "obj_quat": quats(),
        "obj_size": rng.uniform(0.04, 0.05, (n, 3)),
        "ref_obj_pos": rng.uniform(-3, 3, (n, 3)),
        "ref_obj_quat": quats(),
        "contact_force": rng.uniform(-5, 5, (n, 3)) if force else None,
        "last_command": rng.uniform(-0.1, 0.1, (n, 7)),
    }


def _expected_row(s, i):
    """The observation of row i, field by field, with the scalar reference code."""
    inv = primitives.quat_conj(s["root_quat"][i])

    def vec(v):
        return primitives.quat_apply(inv, np.asarray(v, dtype=float))

    def rot6(q):
        qb = primitives.quat_mul(inv, q)
        return np.concatenate(
            [
                primitives.quat_apply(qb, np.array([1.0, 0, 0])),
                primitives.quat_apply(qb, np.array([0, 1.0, 0])),
            ]
        )

    turned = primitives.quat_mul(s["obj_quat"][i], primitives.quat_conj(s["ref_obj_quat"][i]))
    force = s["contact_force"]
    return {
        "joint_pos": s["joint_pos"][i],
        "joint_vel": s["joint_vel"][i],
        "tcp_pos": vec(s["ee_pos"][i] - s["root_pos"][i]),
        "tcp_rot6": rot6(s["ee_quat"][i]),
        "obj_pos": vec(s["obj_pos"][i] - s["root_pos"][i]),
        "obj_rot6": rot6(s["obj_quat"][i]),
        "obj_size": s["obj_size"][i],
        "obj_disp": vec(s["obj_pos"][i] - s["ref_obj_pos"][i]),
        "obj_rotvec": vec(primitives.rotvec_from_quat(turned)),
        "contact_force": vec(force[i]) if force is not None else np.zeros(3),
        "force_valid": np.array([1.0 if force is not None else 0.0]),
        "last_command": s["last_command"][i],
    }


class ObservationLayout(unittest.TestCase):
    def test_layout_is_56_contiguous_named_fields(self):
        self.assertEqual(ob.OBS_VERSION, "priv-v1")
        self.assertEqual(ob.OBS_DIM, 56)
        self.assertEqual(
            [(f.name, f.dim) for f in ob.FIELDS],
            [
                ("joint_pos", 9),
                ("joint_vel", 9),
                ("tcp_pos", 3),
                ("tcp_rot6", 6),
                ("obj_pos", 3),
                ("obj_rot6", 6),
                ("obj_size", 3),
                ("obj_disp", 3),
                ("obj_rotvec", 3),
                ("contact_force", 3),
                ("force_valid", 1),
                ("last_command", 7),
            ],
        )
        stop = 0
        for f in ob.FIELDS:
            self.assertEqual(ob.SLICES[f.name], slice(stop, stop + f.dim))
            self.assertTrue(f.unit and f.frame and f.what, f.name)
            stop += f.dim
        self.assertEqual(stop, ob.OBS_DIM)
        table = ob.table()
        for f in ob.FIELDS:
            self.assertIn(f"`{f.name}`", table)

    def test_no_command_or_task_quantity_is_part_of_the_state(self):
        for word in ("command", "target", "theta", "bowl", "bead", "path", "progress"):
            for key in ob.STATE_KEYS:
                if key == "last_command":
                    continue
                self.assertNotIn(word, key)
            for f in ob.FIELDS:
                if f.name == "last_command":
                    continue
                self.assertNotIn(word, f.name)

    def test_every_field_against_the_scalar_reference_with_a_moved_and_turned_root(self):
        s = _state(n=5, seed=1)
        obs = ob.build(s)
        self.assertEqual(obs.shape, (5, 56))
        self.assertEqual(obs.dtype, np.float32)
        fields = ob.split(obs)
        for i in range(5):
            want = _expected_row(s, i)
            self.assertEqual(set(want), set(fields))
            for name, value in want.items():
                np.testing.assert_allclose(fields[name][i], value, atol=2e-5, err_msg=name)

    def test_a_world_frame_value_in_a_root_frame_field_would_be_caught(self):
        # the reference above is only a test if the root really changes the numbers
        s = _state(n=2, seed=2)
        moved = dict(s, root_pos=s["root_pos"] + 1.0)
        turned = dict(s, root_quat=np.roll(s["root_quat"], 1, axis=0))
        a, b, c = (ob.split(ob.build(x)) for x in (s, moved, turned))
        for name in ("tcp_pos", "obj_pos"):
            self.assertGreater(np.abs(a[name] - b[name]).max(), 0.5, name)
        for name in ("obj_disp", "obj_rotvec", "contact_force", "tcp_rot6", "obj_rot6"):
            np.testing.assert_allclose(a[name], b[name], atol=1e-6, err_msg=name)
            self.assertGreater(np.abs(a[name] - c[name]).max(), 1e-2, name)
        for name in ("joint_pos", "joint_vel", "obj_size", "last_command", "force_valid"):
            np.testing.assert_array_equal(a[name], c[name], err_msg=name)

    def test_units_metres_radians_newtons_on_a_plain_case(self):
        s = _state(n=1, seed=3)
        ident = np.array([[0.0, 0.0, 0.0, 1.0]])
        s.update(
            root_pos=np.zeros((1, 3)),
            root_quat=ident,
            ee_pos=np.array([[0.5, 0.0, 0.3]]),
            ee_quat=np.array([[1.0, 0.0, 0.0, 0.0]]),  # tool pointing down: 180 deg about x
            ref_obj_pos=np.array([[0.5, 0.0, 0.3]]),
            ref_obj_quat=ident,
            obj_pos=np.array([[0.53, 0.0, 0.3]]),  # moved 3 cm along x
            obj_quat=_q((0, 1, 0), 30.0)[None],  # tilted 30 deg about y
            contact_force=np.array([[0.0, 0.0, 7.5]]),
        )
        f = ob.split(ob.build(s))
        np.testing.assert_allclose(f["tcp_pos"][0], [0.5, 0.0, 0.3], atol=1e-6)
        np.testing.assert_allclose(f["tcp_rot6"][0], [1, 0, 0, 0, -1, 0], atol=1e-6)
        np.testing.assert_allclose(f["obj_disp"][0], [0.03, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(f["obj_rotvec"][0], [0.0, math.radians(30.0), 0.0], atol=1e-6)
        np.testing.assert_allclose(f["contact_force"][0], [0.0, 0.0, 7.5], atol=1e-6)
        self.assertEqual(float(f["force_valid"][0, 0]), 1.0)

    def test_orientation_is_the_same_for_q_and_minus_q_and_continuous_through_w_zero(self):
        s = _state(n=4, seed=4)
        flipped = dict(s, ee_quat=-s["ee_quat"], obj_quat=-s["obj_quat"])
        a, b = ob.split(ob.build(s)), ob.split(ob.build(flipped))
        for name in ("tcp_rot6", "obj_rot6", "obj_rotvec"):
            np.testing.assert_allclose(a[name], b[name], atol=1e-6, err_msg=name)
        # tool down = 180 deg about x: w crosses zero between these two orientations
        near = [_q((1, 0, 0), deg) for deg in (179.9, 180.1)]
        self.assertLess(near[0][3] * near[1][3], 0.0)
        r = [ob.rot6(q[None])[0] for q in near]
        self.assertLess(np.abs(r[0] - r[1]).max(), 5e-3)
        self.assertGreater(np.abs(near[0] - near[1]).max(), 1e-3)  # the quaternion is fine too,
        self.assertGreater(np.abs(near[0] + near[1]).max(), 1.9)  # but its sign is not unique

    def test_missing_sensor_is_zero_force_with_the_flag_down(self):
        s = _state(n=2, seed=5, force=False)
        f = ob.split(ob.build(s))
        np.testing.assert_array_equal(f["contact_force"], np.zeros((2, 3), np.float32))
        np.testing.assert_array_equal(f["force_valid"], np.zeros((2, 1), np.float32))
        s["contact_force"] = np.zeros((2, 3))
        f = ob.split(ob.build(s))
        np.testing.assert_array_equal(f["contact_force"], np.zeros((2, 3), np.float32))
        np.testing.assert_array_equal(f["force_valid"], np.ones((2, 1), np.float32))

    def test_malformed_states_are_refused_by_key(self):
        s = _state(n=2, seed=6)
        for key in ob.STATE_KEYS:
            broken = {k: v for k, v in s.items() if k != key}
            with self.assertRaisesRegex(KeyError, key):
                ob.build(broken)
        with self.assertRaisesRegex(ValueError, "obj_quat"):
            ob.build(dict(s, obj_quat=s["obj_quat"][:, :3]))
        with self.assertRaisesRegex(ValueError, "joint_pos"):
            ob.build(dict(s, joint_pos=s["joint_pos"][:, :7]))  # an arm without fingers
        with self.assertRaisesRegex(ValueError, "ref_obj_pos"):
            ob.build(dict(s, ref_obj_pos=None))
        with self.assertRaisesRegex(ValueError, "56"):
            ob.split(np.zeros((1, 48)))

    def test_rotvec_matches_the_scalar_reference(self):
        rng = np.random.default_rng(7)
        q = rng.normal(size=(50, 4))
        got = ob.rotvec_from_quat(q)
        for i in range(50):
            np.testing.assert_allclose(got[i], primitives.rotvec_from_quat(q[i]), atol=1e-9)
        np.testing.assert_array_equal(
            ob.rotvec_from_quat(np.array([[0.0, 0, 0, 1.0]])), np.zeros((1, 3))
        )


class PourMapping(unittest.TestCase):
    def _start(self, seed=3, bowl_shift=0.0):
        p = pour_lab.variant()
        draw = pour_lab.draw_start(seed, p)
        tcp_pos, tcp_quat = (0.45, 0.02, 0.28), _q((1, 0.02, 0), 178.0)
        start = pour_lab.realise(draw, tcp_pos, tcp_quat, p)
        if bowl_shift:
            d = json.loads(start.to_json())
            d["bowl_pos"][0] += bowl_shift
            d["bead_pos"] = [[b[0] + bowl_shift, b[1], b[2]] for b in d["bead_pos"]]
            start = pour_lab.PourStartState.from_json(json.dumps(d))
        return start, p

    def test_the_cup_is_the_object_and_the_observation_is_the_shared_one(self):
        start, p = self._start()
        state = et.pour_state(start)
        obs = ob.build(state)
        self.assertEqual(obs.shape, (1, ob.OBS_DIM))
        self.assertTrue(np.isfinite(obs).all())
        f = ob.split(obs)
        np.testing.assert_allclose(f["joint_pos"][0], start.joint_pos, atol=1e-6)
        np.testing.assert_array_equal(f["joint_vel"], np.zeros((1, 9), np.float32))
        np.testing.assert_allclose(f["tcp_pos"][0], start.tcp_pos, atol=1e-6)
        np.testing.assert_allclose(f["obj_pos"][0], start.cup_pos, atol=1e-6)
        np.testing.assert_allclose(
            f["obj_size"][0], [p.cup_width, p.cup_width, p.cup_height], atol=1e-7
        )
        # the cup hangs below the TCP by the grasp offset: held, in metres
        gap = np.linalg.norm(f["obj_pos"][0] - f["tcp_pos"][0])
        self.assertAlmostEqual(gap, p.grasp_offset, delta=2 * p.inhand_noise)
        self.assertLess(gap, primitives.HELD_TOL)
        # the cup's axis is minus the tool axis (pour_lab.realise): z columns opposed
        tcp_x, tcp_y = f["tcp_rot6"][0, :3], f["tcp_rot6"][0, 3:]
        cup_x, cup_y = f["obj_rot6"][0, :3], f["obj_rot6"][0, 3:]
        np.testing.assert_allclose(np.cross(cup_x, cup_y), -np.cross(tcp_x, tcp_y), atol=1e-5)
        np.testing.assert_allclose(cup_x, tcp_x, atol=1e-5)
        np.testing.assert_array_equal(f["obj_disp"], np.zeros((1, 3), np.float32))
        np.testing.assert_allclose(f["obj_rotvec"], np.zeros((1, 3)), atol=1e-6)
        np.testing.assert_array_equal(f["contact_force"], np.zeros((1, 3), np.float32))
        self.assertEqual(float(f["force_valid"][0, 0]), 0.0)  # the pour scene has no sensor
        np.testing.assert_array_equal(f["last_command"][0], np.float32(ob.RESET_COMMAND))

    def test_nothing_of_the_bowl_or_the_beads_reaches_the_observation(self):
        a, _ = self._start()
        b, _ = self._start(bowl_shift=0.07)
        self.assertNotEqual(a.bowl_pos, b.bowl_pos)
        np.testing.assert_array_equal(ob.build(et.pour_state(a)), ob.build(et.pour_state(b)))

    def test_the_mapping_reads_a_saved_state_and_never_opens_the_scene(self):
        tree = ast.parse((HERE / "executor_teacher.py").read_text())
        top = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                top |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                top.add((node.module or "").split(".")[0])
        self.assertLessEqual(
            top,
            {"__future__", "math", "sys", "pathlib", "primitive_eval", "primitive_lab", "synergy"},
        )
        src = (HERE / "executor_teacher.py").read_text()
        for name in ("pour_mdp", "pour_env", "wipe_", "gym.make"):
            self.assertNotIn(name, src)


class SplitsAndTolerances(unittest.TestCase):
    def test_calib_and_every_test_split_are_refused(self):
        self.assertEqual(et.ALLOWED_SPLITS, ("train", "val"))
        for split in ("train", "val"):
            self.assertEqual(et.check_split(split), split)
        for split in ("calib", "test_id", "test_shift", "test_compound", "none", ""):
            with self.assertRaises(splits.SplitLeakError, msg=split):
                et.check_split(split)
            with self.assertRaises(splits.SplitLeakError, msg=split):
                et.TeacherAdapter(None, {}, split=split)  # before anything else is looked at
        self.assertTrue({"calib"} | set(splits.TEST_SPLITS) <= set(splits.SPLITS))

    def test_only_the_two_teachers_that_exist_are_accepted(self):
        self.assertEqual(et.PRIMITIVES, ("transport", "tilt"))
        for name in ("pour", "wipe", "lift", "push", "press", "null", "transport+tilt"):
            with self.assertRaises(KeyError, msg=name):
                et.check_primitive(name)

    def test_the_committed_tolerances_are_these(self):
        self.assertEqual(
            et.RESTORE_STATIC_TOL,
            {
                "obj_pos": 1e-5,
                "obj_rot": 1e-5,
                "tcp_pos": 1e-5,
                "tcp_rot": 1e-5,
                "arm_joint_pos": 1e-5,
                "finger_joint_pos": 1e-5,
                "joint_vel": 1e-4,
                "obj_lin_vel": 1e-4,
                "obj_ang_vel": 1e-3,
            },
        )
        self.assertEqual(
            et.RESTORE_REPLAY_TOL,
            {
                "obj_pos": 1e-3,
                "obj_rot": math.radians(0.5),
                "tcp_pos": 1e-3,
                "tcp_rot": math.radians(0.5),
            },
        )
        self.assertEqual(
            (et.REPLAY_STEPS, et.REPLAY_MAX_FACTOR, et.REPLAY_HELD_MISMATCH), (16, 5.0, 0.001)
        )
        self.assertEqual((et.TEACHER_INPUT_TOL, et.MIN_FIDELITY_ENVS, et.HORIZON), (1e-4, 256, 16))
        self.assertEqual(et.RESTORE_STATIC_TOL["obj_pos"], pour_lab.RESTORE_TOL)
        t = et.tolerances()
        self.assertEqual(t["static"], et.RESTORE_STATIC_TOL)
        self.assertEqual(t["replay_p99"], et.RESTORE_REPLAY_TOL)

    @staticmethod
    def _summary(**over):
        s = {"num_envs": 4096, "steps": 16, "ended": 0, "replay_held_mismatch": 0}
        for prefix in ("static", "static2"):
            for name in et.RESTORE_STATIC_TOL:
                s[f"{prefix}_{name}"] = {"max": 0.0, "p99": 0.0}
        for name in et.RESTORE_REPLAY_TOL:
            s[f"replay_{name}"] = {"max": 0.0, "p99": 0.0}
        s.update(over)
        return s

    def test_verdict_each_limit_at_and_just_above_its_value(self):
        self.assertEqual(et.evaluate_fidelity(self._summary()), [])
        for prefix in ("static", "static2"):
            for name, limit in et.RESTORE_STATIC_TOL.items():
                key = f"{prefix}_{name}"
                self.assertEqual(
                    et.evaluate_fidelity(self._summary(**{key: {"max": limit, "p99": 0}})), []
                )
                bad = et.evaluate_fidelity(self._summary(**{key: {"max": limit * 1.01, "p99": 0}}))
                self.assertEqual(len(bad), 1, bad)
                self.assertIn(f"{prefix} {name}", bad[0])
        for name, limit in et.RESTORE_REPLAY_TOL.items():
            key = f"replay_{name}"
            ok = {"p99": limit, "max": 5 * limit}
            self.assertEqual(et.evaluate_fidelity(self._summary(**{key: ok})), [])
            bad = et.evaluate_fidelity(
                self._summary(**{key: {"p99": limit * 1.01, "max": limit * 1.01}})
            )
            self.assertEqual(len(bad), 1, bad)
            self.assertIn("p99", bad[0])
            bad = et.evaluate_fidelity(self._summary(**{key: {"p99": limit, "max": 5.01 * limit}}))
            self.assertEqual(len(bad), 1, bad)
            self.assertIn("max", bad[0])

    def test_verdict_counts_flags_and_missing_values(self):
        self.assertEqual(
            et.evaluate_fidelity(self._summary(replay_held_mismatch=4)), []
        )  # 4/4096 < 0.1 %
        self.assertTrue(et.evaluate_fidelity(self._summary(replay_held_mismatch=5)))
        self.assertTrue(et.evaluate_fidelity(self._summary(ended=1)))
        self.assertTrue(et.evaluate_fidelity(self._summary(num_envs=255)))
        self.assertTrue(et.evaluate_fidelity(self._summary(steps=8)))
        nan = {"max": float("nan"), "p99": float("nan")}
        self.assertTrue(et.evaluate_fidelity(self._summary(static_obj_pos=nan)))
        self.assertTrue(et.evaluate_fidelity(self._summary(replay_obj_rot=nan)))
        missing = self._summary()
        del missing["static2_tcp_pos"]
        self.assertTrue(et.evaluate_fidelity(missing))
        self.assertEqual(et.evaluate_fidelity(self._summary(), 1e-4), [])
        bad = et.evaluate_fidelity(self._summary(), 1.1e-4)
        self.assertEqual(len(bad), 1)
        self.assertIn("teacher input", bad[0])
        self.assertTrue(et.evaluate_fidelity(self._summary(), float("nan")))


class Wrapper(unittest.TestCase):
    SCRIPT = REPO / "scripts" / "executor_check.sh"

    def _run(self, *argv):
        r = subprocess.run(
            ["bash", str(self.SCRIPT), *argv], capture_output=True, text=True, timeout=60
        )
        return r.returncode, r.stdout + r.stderr

    @unittest.skipUnless(
        (REPO / "scripts" / "executor_check.sh").exists(), "scripts/ is not mounted"
    )
    def test_dry_run_argv_and_guards(self):
        rc, out = self._run(
            "--primitive", "tilt", "--num-envs", "512", "--seed", "1000003", "--dry-run"
        )
        self.assertEqual(rc, 0, out)
        for token in (
            "executor_restore_check.py",
            "--task Isaac-Synergy-Tilt-Franka-v0",
            "--num_envs 512",
            "--seed 1000003",
            "--warm-steps 32",
            "--gpus all",
            "/checkpoints/isaaclab/executor/restore/tilt_check_seed1000003.json",
        ):
            self.assertIn(token, out)
        for token in ("pour", "wipe", "--checkpoint "):
            self.assertNotIn(token, out.split("dry run:")[1])
        for seed in ("2000000", "3000000", "5999999"):  # calib and the test blocks
            rc, out = self._run("--primitive", "transport", "--seed", seed, "--dry-run")
            self.assertEqual(rc, 2, out)
            self.assertNotIn("dry run", out)
        for argv in (("--primitive", "pour"), (), ("--primitive", "tilt", "--bogus")):
            rc, out = self._run(*argv, "--dry-run")
            self.assertEqual(rc, 2, out)


# --------------------------------------------------------------------------- #
# Torch half: a fake port
# --------------------------------------------------------------------------- #
def _quat_from_rotvec(rv):
    angle = torch.linalg.norm(rv, dim=-1, keepdim=True)
    axis = rv / torch.clamp(angle, min=1e-12)
    return torch.cat([axis * torch.sin(angle / 2), torch.cos(angle / 2)], dim=-1)


class FakePort:
    """A deterministic kinematic stand-in for the held-object scene: the TCP moves by the
    whole command each step, a closed gripper carries the object rigidly, an open one lets
    it fall. Envs sit at different origins (the root is NOT the world origin).

    leak     restore() does not write the object back
    hidden   a lagging drive state the snapshot does not hold (replay differs, static does not)
    end_at   env 0 reports the end of an episode at this step
    """

    DT = 0.02

    def __init__(self, n=8, episode_steps=250, leak=False, hidden=False, end_at=None):
        self.num_envs, self.device, self.episode_steps = n, torch.device("cpu"), episode_steps
        self.leak, self.hidden, self.end_at = leak, hidden, end_at
        g = torch.Generator().manual_seed(123)
        self.size = 0.045 + 0.003 * torch.rand(n, 3, generator=g)
        self.origin = torch.stack(
            [2.0 * torch.arange(n), torch.ones(n), torch.zeros(n)], -1
        ).float()
        self.default_joint_pos = torch.cat(
            [torch.tensor(lab.HOLD_JOINT_POS).repeat(n, 1), torch.full((n, 2), 0.04)], -1
        )
        self.log: list = []
        self.trace: list = []
        self.reset(0)
        self.log.clear()

    def reset(self, seed: int) -> None:
        n = self.num_envs
        g = torch.Generator().manual_seed(int(seed))
        self.v = {
            "joint_pos": self.default_joint_pos + 0.1 * (2 * torch.rand(n, 9, generator=g) - 1),
            "joint_vel": torch.zeros(n, 9),
            "tcp_pos": torch.tensor([0.5, 0.0, 0.3])
            + 0.05 * (2 * torch.rand(n, 3, generator=g) - 1),
            "tcp_quat": torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(n, 1),
            "obj_lin_vel": torch.zeros(n, 3),
            "obj_ang_vel": torch.zeros(n, 3),
            "closed": torch.ones(n, dtype=torch.bool),
            "last_raw": torch.zeros(n, 7),
            "steps": torch.zeros(n, dtype=torch.long),
        }
        self.v["joint_pos"][:, 7:] = self.size[:, 1:2] / 2
        offset = torch.zeros(n, 3)
        offset[:, [0, 2]] = 0.004 * (2 * torch.rand(n, 2, generator=g) - 1)
        self.v["obj_pos"] = self.v["tcp_pos"] + offset
        self.v["obj_quat"] = self.v["tcp_quat"].clone()
        self.drive = torch.zeros(n, 3)
        self.log.append(("reset", int(seed)))

    def apply(self, raw):
        v = self.v
        c = et.to_command(raw)
        dpos = c[:, :3].clone()
        if self.hidden:
            self.drive = 0.5 * self.drive + 0.3 * c[:, :3]
            dpos = dpos + self.drive
        dq = _quat_from_rotvec(c[:, 3:6])
        old = v["tcp_pos"].clone()
        v["tcp_pos"] = old + dpos
        v["tcp_quat"] = ob.quat_mul(dq, v["tcp_quat"])
        closed = raw[:, 6] > lab.GRIPPER_CLOSED_ABOVE
        carried = v["tcp_pos"] + ob.quat_apply(dq, v["obj_pos"] - old)
        dropped = v["obj_pos"] - torch.tensor([0.0, 0.0, 0.02])
        new_obj = torch.where(closed[:, None], carried, dropped)
        v["obj_lin_vel"] = (new_obj - v["obj_pos"]) / self.DT
        v["obj_ang_vel"] = torch.where(closed[:, None], c[:, 3:6] / self.DT, torch.zeros(1, 3))
        v["obj_quat"] = torch.where(closed[:, None], ob.quat_mul(dq, v["obj_quat"]), v["obj_quat"])
        v["obj_pos"] = new_obj
        delta = torch.zeros_like(v["joint_pos"])
        delta[:, :6] = 0.1 * c[:, :6]
        v["joint_pos"] = v["joint_pos"] + delta
        v["joint_vel"] = delta / self.DT
        v["closed"], v["last_raw"] = closed, raw.clone()
        v["steps"] = v["steps"] + 1
        self.log.append(("apply",))
        self.trace.append(v["obj_pos"].clone())
        done = v["steps"] >= self.episode_steps
        if self.end_at is not None:
            done = done | ((v["steps"] == self.end_at) & (torch.arange(self.num_envs) == 0))
        return done

    def state(self) -> dict:
        v = self.v
        return {
            "joint_pos": v["joint_pos"].clone(),
            "joint_vel": v["joint_vel"].clone(),
            "root_pos": self.origin.clone(),
            "root_quat": torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(self.num_envs, 1),
            "ee_pos": v["tcp_pos"] + self.origin,
            "ee_quat": v["tcp_quat"].clone(),
            "obj_pos": v["obj_pos"] + self.origin,
            "obj_quat": v["obj_quat"].clone(),
            "obj_lin_vel": v["obj_lin_vel"].clone(),
            "obj_ang_vel": v["obj_ang_vel"].clone(),
            "obj_size": self.size.clone(),
            "gripper_width": self.size[:, 1].clone(),
            "gripper_closed": v["closed"].clone(),
            "contact_force": None,
        }

    def snapshot(self):
        self.log.append(("snapshot",))
        return {k: x.clone() for k, x in self.v.items()}

    def restore(self, snap) -> None:
        self.log.append(("restore",))
        keep = {k: self.v[k] for k in ("obj_pos", "obj_quat")} if self.leak else {}
        self.v = {k: x.clone() for k, x in snap.items()}
        self.v.update(keep)


# indices of the teacher's 48 values
T_COMMAND, T_PROGRESS = slice(35, 38), slice(38, 41)
GRIP_RAW = 5.0  # the fake teachers ask for "more than closed": the env clamps it to 1


def transport_policy(inp):
    raw = torch.zeros(inp.shape[0], 7)
    raw[:, :3] = inp[:, T_PROGRESS] / 0.05  # the whole way in one step: beyond the bound
    raw[:, 6] = GRIP_RAW
    return raw


def tilt_policy(inp):
    raw = torch.zeros(inp.shape[0], 7)
    axis = torch.cat([inp[:, 35:37], torch.zeros(inp.shape[0], 1)], -1)
    done = (inp[:, T_PROGRESS] * axis).sum(-1)
    left = torch.clamp(inp[:, 37] - done, -0.1, 0.1)
    raw[:, 3:6] = axis * left[:, None] / 0.2
    raw[:, 6] = GRIP_RAW
    return raw


POLICIES = {"transport": transport_policy, "tilt": tilt_policy}


def _adapter(n=8, split="train", **port_kw):
    port = FakePort(n=n, **port_kw)
    return et.TeacherAdapter(port, dict(POLICIES), split=split), port


def _start(adapter, seed=0):
    g = torch.Generator().manual_seed(seed)
    k, theta = adapter.sample_task(adapter.n, g)
    return k, theta, adapter.reset(adapter.n, g)


@needs_torch
class ObservationTorch(unittest.TestCase):
    def test_numpy_and_torch_give_the_same_observation(self):
        for force in (True, False):
            s = _state(n=6, seed=11, force=force)
            t = {k: (None if v is None else torch.tensor(v)) for k, v in s.items()}
            got = ob.build(t)
            self.assertEqual(got.dtype, torch.float32)
            np.testing.assert_allclose(got.numpy(), ob.build(s), atol=3e-5)


@needs_torch
class CommandUnits(unittest.TestCase):
    def test_raw_to_command_is_scale_then_bound_and_the_gripper_is_clamped(self):
        raw = torch.tensor(
            [
                [1.0, -1.0, 0.5, 1.0, -0.5, 0.25, 0.7],
                [3.0, -3.0, 4.0, 3.0, -4.0, 10.0, 3.7],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.0],
            ]
        )
        c = et.to_command(raw)
        np.testing.assert_allclose(c[0], [0.05, -0.05, 0.025, 0.2, -0.1, 0.05, 0.7], atol=1e-7)
        np.testing.assert_allclose(c[1], [0.15, -0.15, 0.15, 0.6, -0.6, 0.6, 1.0], atol=1e-7)
        np.testing.assert_allclose(c[2], [0, 0, 0, 0, 0, 0, 0.0], atol=1e-7)
        self.assertEqual(tuple(lab.ARM_ACTION_SCALE), (0.05, 0.05, 0.05, 0.2, 0.2, 0.2))
        self.assertEqual(tuple(lab.ARM_MAX_DELTA), (0.15, 0.15, 0.15, 0.6, 0.6, 0.6))

    def test_to_raw_is_the_inverse_inside_the_bound(self):
        g = torch.Generator().manual_seed(0)
        cmd = (2 * torch.rand(64, 7, generator=g) - 1) * torch.tensor(lab.ARM_MAX_DELTA + (1.0,))
        cmd[:, 6] = torch.rand(64, generator=g)
        np.testing.assert_allclose(et.to_command(et.to_raw(cmd)), cmd, atol=1e-6)
        zero = torch.zeros(1, 7)
        self.assertTrue(torch.equal(et.to_raw(zero), zero))  # zero stays zero
        far = torch.tensor([[1.0, 0, 0, 0, 0, 0, 2.0]])
        np.testing.assert_allclose(et.to_command(et.to_raw(far))[0, [0, 6]], [0.15, 1.0], atol=1e-7)
        with self.assertRaises(ValueError):
            et.to_raw(torch.tensor([[float("nan")] * 7]))
        with self.assertRaises(ValueError):
            et.to_raw(torch.zeros(2, 8))
        with self.assertRaises(ValueError):
            et.to_command(torch.zeros(2, 6))


@needs_torch
class TeacherInput(unittest.TestCase):
    def _case(self):
        port = FakePort(n=4)
        port.apply(torch.tensor([[0.3, -0.2, 0.1, 0.5, -0.4, 0.2, 1.0]]).repeat(4, 1))
        state = port.state()
        ref = torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(4, 1)  # the reset orientation
        last = torch.arange(28, dtype=torch.float32).reshape(4, 7) / 10
        return port, state, ref, last

    def test_the_48_values_term_by_term_for_transport(self):
        port, state, ref, last = self._case()
        command = torch.tensor([[0.45, 0.1, 0.2]]).repeat(4, 1)
        x = et.teacher_input("transport", state, command, ref, last, port.default_joint_pos)
        self.assertEqual(tuple(x.shape), (4, 48))
        self.assertEqual([d for _, d in et.TEACHER_TERMS], [9, 9, 7, 7, 3, 3, 3, 7])
        np.testing.assert_allclose(
            x[:, 0:9], state["joint_pos"] - port.default_joint_pos, atol=1e-6
        )
        np.testing.assert_allclose(x[:, 9:18], state["joint_vel"], atol=1e-6)
        np.testing.assert_allclose(x[:, 18:21], port.v["tcp_pos"], atol=1e-6)  # root frame
        np.testing.assert_allclose(x[:, 21:25], state["ee_quat"], atol=1e-6)
        np.testing.assert_allclose(x[:, 25:28], port.v["obj_pos"], atol=1e-6)
        np.testing.assert_allclose(x[:, 28:32], state["obj_quat"], atol=1e-6)
        np.testing.assert_allclose(x[:, 32:35], port.size, atol=1e-7)
        np.testing.assert_allclose(x[:, 35:38], command, atol=1e-7)
        np.testing.assert_allclose(x[:, 38:41], command - port.v["obj_pos"], atol=1e-6)
        np.testing.assert_allclose(x[:, 41:48], last, atol=1e-7)
        self.assertGreater(float((state["ee_pos"] - port.v["tcp_pos"]).abs().max()), 0.9)

    def test_the_48_values_for_tilt_and_the_env_s_own_poses_when_given(self):
        port, state, ref, last = self._case()
        command = torch.tensor([[1.0, 0.0, 0.7]]).repeat(4, 1)
        x = et.teacher_input("tilt", state, command, ref, last, port.default_joint_pos)
        np.testing.assert_allclose(x[:, 35:38], command, atol=1e-7)
        want = et.to_command(port.v["last_raw"])[:, 3:6]  # one step of rotation since the reset
        np.testing.assert_allclose(x[:, 38:41], want, atol=1e-6)
        own = dict(state, tcp_pose_b=torch.full((4, 7), 0.25), obj_pose_b=torch.full((4, 7), -0.5))
        y = et.teacher_input("tilt", own, command, ref, last, port.default_joint_pos)
        np.testing.assert_array_equal(y[:, 18:25], torch.full((4, 7), 0.25))
        np.testing.assert_array_equal(y[:, 25:32], torch.full((4, 7), -0.5))
        np.testing.assert_array_equal(y[:, 32:], x[:, 32:])
        with self.assertRaises(KeyError):
            et.teacher_input("pour", state, command, ref, last, port.default_joint_pos)


@needs_torch
class Parameters(unittest.TestCase):
    def test_transport_targets_follow_the_training_ranges_and_the_10_cm_rule(self):
        g = torch.Generator().manual_seed(0)
        start = torch.tensor([[0.5, 0.0, 0.2]]).repeat(4000, 1)
        t = et.sample_command("transport", start, g)
        for axis, (lo, hi) in enumerate(lab.TRANSPORT_RANGES):
            self.assertGreaterEqual(float(t[:, axis].min()), lo)
            self.assertLessEqual(float(t[:, axis].max()), hi)
            self.assertLess(float(t[:, axis].min()), lo + 0.1 * (hi - lo))
            self.assertGreater(float(t[:, axis].max()), hi - 0.1 * (hi - lo))
        self.assertGreaterEqual(
            float(torch.linalg.norm(t - start, dim=-1).min()), lab.TRANSPORT_MIN_DISTANCE
        )
        self.assertEqual(lab.TRANSPORT_MIN_DISTANCE, 0.10)
        again = et.sample_command("transport", start, torch.Generator().manual_seed(0))
        self.assertTrue(torch.equal(t, again))

    def test_tilt_is_a_unit_horizontal_axis_and_30_to_60_degrees(self):
        c = et.sample_command("tilt", torch.zeros(4000, 3), torch.Generator().manual_seed(1))
        np.testing.assert_allclose(torch.linalg.norm(c[:, :2], dim=-1), np.ones(4000), atol=1e-6)
        deg = torch.rad2deg(c[:, 2])
        self.assertGreaterEqual(float(deg.min()), 30.0 - 1e-4)
        self.assertLessEqual(float(deg.max()), 60.0 + 1e-4)
        self.assertLess(float(deg.min()), 31.0)
        self.assertGreater(float(deg.max()), 59.0)
        heading = torch.atan2(c[:, 1], c[:, 0])
        self.assertLess(float(heading.min()), -3.0)
        self.assertGreater(float(heading.max()), 3.0)

    def test_theta_uses_the_slots_of_primitives_pack_params(self):
        names = ("transport", "tilt")
        command = torch.tensor([[0.5, -0.1, 0.2], [0.6, 0.8, 0.9]])
        theta = et.pack_theta(names, command)
        self.assertEqual(tuple(theta.shape), (2, primitives.PARAM_DIM))
        want0 = primitives.pack_params(
            {"transport": {"target_x": 0.5, "target_y": -0.1, "target_z": 0.2}}
        )
        want1 = primitives.pack_params({"tilt": {"axis_x": 0.6, "axis_y": 0.8, "angle": 0.9}})
        np.testing.assert_allclose(theta[0], want0, atol=1e-7)
        np.testing.assert_allclose(theta[1], want1, atol=1e-7)
        np.testing.assert_allclose(et.unpack_theta(names, theta), command, atol=1e-7)
        with self.assertRaises(ValueError):
            et.unpack_theta(("tilt", "tilt"), theta)  # row 0 carries transport's slots


@needs_torch
class Adapter(unittest.TestCase):
    def test_call_order_and_shapes(self):
        adapter, port = _adapter()
        with self.assertRaises(RuntimeError):
            adapter.reset(8)
        with self.assertRaises(RuntimeError):
            adapter.step(torch.zeros(8, 7))
        with self.assertRaises(RuntimeError):
            adapter.teacher(torch.zeros(8, 56), torch.zeros(8), torch.zeros(8, 35))
        with self.assertRaises(ValueError):
            adapter.sample_task(4, torch.Generator())
        k, theta, obs = _start(adapter)
        self.assertEqual(tuple(obs.shape), (8, ob.OBS_DIM))
        self.assertEqual(tuple(theta.shape), (8, primitives.PARAM_DIM))
        self.assertEqual(k.dtype, torch.long)
        with self.assertRaises(RuntimeError):
            adapter.reset(8)  # one reset per sample_task
        with self.assertRaises(ValueError):
            adapter.step(torch.zeros(8, 6))
        with self.assertRaises(ValueError):
            adapter.step(torch.full((8, 7), float("inf")))

    def test_k_indexes_the_vocabulary_and_theta_holds_only_that_primitive(self):
        adapter, port = _adapter(n=64)
        k, theta, _ = _start(adapter, seed=3)
        ids = {primitives.VOCAB.index("transport"), primitives.VOCAB.index("tilt")}
        self.assertEqual(set(k.tolist()), ids)  # both primitives appear, nothing else
        for i in range(64):
            name = primitives.VOCAB[int(k[i])]
            off = primitives.PARAM_OFFSETS[name]
            self.assertTrue(bool((theta[i, off : off + 3] != 0).any()))
            rest = theta[i].clone()
            rest[off : off + 3] = 0
            self.assertEqual(float(rest.abs().sum()), 0.0)
        # a transport target is at least 10 cm from where THIS episode's object starts
        start_b = port.v["obj_pos"]
        rows = k == primitives.VOCAB.index("transport")
        off = primitives.PARAM_OFFSETS["transport"]
        dist = torch.linalg.norm(theta[rows, off : off + 3] - start_b[rows], dim=-1)
        self.assertGreaterEqual(float(dist.min()), 0.10 - 1e-6)

    def test_seeds_come_from_the_split_s_block_one_per_episode(self):
        for split, base in (("train", 0), ("val", 1_000_000)):
            port = FakePort(n=4)
            adapter = et.TeacherAdapter(port, dict(POLICIES), split=split, first_episode=7)
            for _ in range(3):
                _start(adapter)
            self.assertEqual(adapter.seeds, [base + 7, base + 8, base + 9])
            self.assertEqual(
                [e for e in port.log if e[0] == "reset"], [("reset", s) for s in adapter.seeds]
            )
            for seed in adapter.seeds:
                self.assertEqual(splits.split_of(seed), split)
        with self.assertRaises(ValueError):
            et.TeacherAdapter(FakePort(n=2), dict(POLICIES), split="train", first_episode=1_000_000)
        with self.assertRaises(KeyError):
            et.TeacherAdapter(FakePort(n=2), {"pour": transport_policy}, split="train")
        with self.assertRaises(ValueError):
            et.TeacherAdapter(FakePort(n=2), {}, split="train")
        with self.assertRaises(TypeError):
            et.TeacherAdapter(object(), dict(POLICIES), split="train")

    def test_the_observation_is_the_shared_one_in_the_root_frame(self):
        adapter, port = _adapter()
        _, _, obs = _start(adapter)
        f = ob.split(obs)
        np.testing.assert_allclose(f["tcp_pos"], port.v["tcp_pos"], atol=1e-6)  # not the world's
        np.testing.assert_allclose(f["obj_pos"], port.v["obj_pos"], atol=1e-6)
        np.testing.assert_allclose(f["obj_size"], port.size, atol=1e-7)
        np.testing.assert_array_equal(f["obj_disp"], torch.zeros(8, 3))
        np.testing.assert_array_equal(f["force_valid"], torch.zeros(8, 1))
        np.testing.assert_array_equal(
            f["last_command"], torch.tensor(ob.RESET_COMMAND).repeat(8, 1)
        )
        cmd = torch.tensor([[0.02, 0.0, -0.01, 0.0, 0.1, 0.0, 1.0]]).repeat(8, 1)
        f = ob.split(adapter.step(cmd))
        np.testing.assert_allclose(f["last_command"], cmd, atol=1e-7)
        # the fake moves the TCP by the command and carries the object (<= 4 mm off the TCP) with it
        np.testing.assert_allclose(f["tcp_pos"], port.v["tcp_pos"], atol=1e-6)
        np.testing.assert_allclose(f["obj_disp"], cmd[:, :3], atol=1e-3)
        np.testing.assert_allclose(f["obj_rotvec"], cmd[:, 3:6], atol=1e-6)
        far = torch.tensor([[0.5, 0, 0, 0, 0, 0, 3.0]]).repeat(8, 1)  # beyond the env's bound
        f = ob.split(adapter.step(far))
        np.testing.assert_allclose(f["last_command"][:, [0, 6]], [[0.15, 1.0]] * 8, atol=1e-7)

    def test_chunk_shape_units_gripper_and_one_teacher_per_row(self):
        adapter, port = _adapter(n=32)
        k, theta, obs = _start(adapter, seed=5)
        chunk = adapter.teacher(obs, k, theta)
        self.assertEqual(tuple(chunk.shape), (32, 16, 7))
        self.assertLessEqual(float(chunk[..., :3].abs().max()), 0.15 + 1e-7)  # metres, bounded
        self.assertLessEqual(float(chunk[..., 3:6].abs().max()), 0.6 + 1e-7)
        self.assertTrue(bool((chunk[..., 6] == 1.0).all()))  # raw 5.0 = the command "closed"
        transport = k == primitives.VOCAB.index("transport")
        self.assertTrue(bool(transport.any()) and bool((~transport).any()))
        self.assertEqual(float(chunk[transport][..., 3:6].abs().max()), 0.0)
        self.assertEqual(float(chunk[~transport][..., :3].abs().max()), 0.0)
        self.assertGreater(float(chunk[transport][:, 0, :3].abs().max()), 0.14)  # on the bound
        self.assertGreater(float(chunk[~transport][:, 0, 3:6].abs().max()), 0.05)
        # the first tilt step is 0.1 rad about the commanded axis (the fake policy's cap)
        off = primitives.PARAM_OFFSETS["tilt"]
        axis = theta[~transport][:, off : off + 2]
        np.testing.assert_allclose(chunk[~transport][:, 0, 3:5], 0.1 * axis, atol=1e-6)

    def test_reset_command_is_no_motion_with_the_gripper_closed(self):
        # pinned as values: a gripper of 0 here would mean "open" on the first observation
        self.assertEqual(ob.RESET_COMMAND, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0))
        adapter, _port = _adapter(n=4)
        _k, _theta, obs = _start(adapter)
        np.testing.assert_array_equal(
            ob.split(obs)["last_command"], np.tile([0, 0, 0, 0, 0, 0, 1.0], (4, 1))
        )

    def test_the_teacher_input_carries_the_last_raw_action_not_the_command(self):
        # after step(cmd) the teachers see the env's RAW action of that step (to_raw(cmd)) in
        # their last 7 values, as in training; right after a reset they see zeros
        seen = []

        def spy(name):
            def policy(inp):
                seen.append(inp.clone())
                return POLICIES[name](inp)

            return policy

        port = FakePort(n=6)
        adapter = et.TeacherAdapter(port, {n: spy(n) for n in POLICIES}, split="train")
        k, theta, obs = _start(adapter)
        adapter.teacher(obs, k, theta)
        n_first = len(set(adapter._k_names))  # one call per primitive present at each step
        for inp in seen[:n_first]:
            self.assertEqual(float(inp[:, 41:48].abs().max()), 0.0)
        cmd = torch.tensor([[0.02, -0.01, 0.03, 0.1, -0.05, 0.02, 1.0]]).repeat(6, 1)
        obs = adapter.step(cmd)
        seen.clear()
        adapter.teacher(obs, k, theta)
        want = et.to_raw(cmd)
        self.assertFalse(torch.allclose(want[:, :6], cmd[:, :6]))  # raw and command differ
        # the first policy call(s) of the chunk read the state after step(cmd)
        for inp in seen[:n_first]:
            torch.testing.assert_close(inp[:, 41:48], want[: inp.shape[0]])

    def test_chunk_steps_are_in_execution_order(self):
        adapter, port = _adapter(n=16)
        k, theta, obs = _start(adapter, seed=6)
        port.trace.clear()
        chunk = adapter.teacher(obs, k, theta)
        teacher_path = [x.clone() for x in port.trace]
        self.assertEqual(len(teacher_path), 16)
        port.trace.clear()
        for h in range(16):
            adapter.step(chunk[:, h])
            np.testing.assert_allclose(
                port.trace[h], teacher_path[h], atol=1e-6, err_msg=f"step {h}"
            )
        moved = torch.linalg.norm(teacher_path[-1] - teacher_path[0], dim=-1)
        self.assertGreater(float(moved.max()), 0.01)  # the path is not a constant
        # reversed, the same commands do not give the teacher's path
        self.assertGreater(float((chunk[:, 0] - chunk[:, 3]).abs().max()), 1e-3)

    def test_a_chunk_leaves_the_envs_and_the_adapter_untouched(self):
        adapter, port = _adapter(n=16)
        k, theta, obs = _start(adapter, seed=7)
        obs = adapter.step(torch.tensor([[0.01, 0.0, 0.0, 0.0, 0.0, 0.05, 1.0]]).repeat(16, 1))
        before = {name: x.clone() for name, x in port.v.items()}
        port.log.clear()
        chunk = adapter.teacher(obs, k, theta)
        # snapshot, restore it (the reference is read as a restore leaves it), 16 steps, restore
        self.assertEqual(
            port.log, [("snapshot",), ("restore",)] + [("apply",)] * 16 + [("restore",)]
        )
        for name, x in before.items():
            self.assertTrue(torch.equal(port.v[name], x), name)
        self.assertEqual(int(port.v["steps"].max()), 1)  # the teacher's 16 steps were undone
        again = adapter.teacher(obs, k, theta)
        self.assertTrue(torch.equal(chunk, again))  # and can be asked for again
        nxt = adapter.step(chunk[:, 0])
        np.testing.assert_allclose(ob.split(nxt)["last_command"], chunk[:, 0], atol=1e-6)
        self.assertEqual(adapter.stats["teacher_calls"], 2)
        self.assertEqual(adapter.stats["labelled_rows"], 32)
        self.assertEqual(adapter.stats["student_steps"], 32)
        self.assertEqual(max(adapter.stats["restore_static_max"].values()), 0.0)

    def test_a_restore_that_loses_the_object_raises(self):
        adapter, port = _adapter(n=8, leak=True)
        k, theta, obs = _start(adapter)
        with self.assertRaisesRegex(et.RestoreError, "obj_pos"):
            adapter.teacher(obs, k, theta)
        self.assertGreater(adapter.stats["restore_static_max"]["obj_pos"], 1e-3)
        self.assertEqual(adapter.stats["teacher_calls"], 0)

    def test_the_state_to_restore_is_read_as_a_restore_leaves_it(self):
        # After a physics step the TCP read carries 2 ulp of float32 world rounding (the
        # solver's link poses); after a restore it is forward kinematics. The adapter reads its
        # reference after restoring the snapshot it just took, so both sides of the static
        # check are restores: it holds with the tolerance unchanged. The old order (read, then
        # snapshot) fails on the same port.
        class UlpPort(FakePort):
            ULP = 1.5258789e-05  # float32 spacing at 128-256 m

            def __init__(self, **kw):
                self.fresh = True
                super().__init__(**kw)

            def apply(self, raw):
                self.fresh = False
                return super().apply(raw)

            def restore(self, snap):
                super().restore(snap)
                self.fresh = True

            def state(self):
                s = super().state()
                if not self.fresh:
                    s["ee_pos"] = s["ee_pos"] + torch.tensor([self.ULP, 0.0, 0.0])
                return s

        port = UlpPort(n=8)
        adapter = et.TeacherAdapter(port, dict(POLICIES), split="train")
        k, theta, obs = _start(adapter)
        obs = adapter.step(torch.zeros(8, 7))
        old_before = port.state()  # what the adapter used to compare against
        port.log.clear()
        adapter.teacher(obs, k, theta)
        self.assertEqual(port.log[:2], [("snapshot",), ("restore",)])
        self.assertEqual(port.log[-1], ("restore",))
        self.assertEqual(adapter.stats["restore_static_max"]["tcp_pos"], 0.0)
        self.assertEqual(
            et.static_problems(et.static_errors(port.state(), old_before)),
            ["tcp_pos 1.53e-05 > 1e-05"],
        )

    def test_teacher_labels_the_current_state_and_the_episode_s_task_only(self):
        adapter, port = _adapter()
        k, theta, obs = _start(adapter)
        with self.assertRaisesRegex(ValueError, "CURRENT"):
            adapter.teacher(obs + 1e-3, k, theta)
        other = k.clone()
        other[0] = primitives.VOCAB.index("lift")
        with self.assertRaisesRegex(ValueError, "sample_task"):
            adapter.teacher(obs, other, theta)
        with self.assertRaisesRegex(ValueError, "sample_task"):
            adapter.teacher(obs, k, theta * 1.01)
        new = adapter.step(torch.tensor([[0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]).repeat(8, 1))
        with self.assertRaisesRegex(ValueError, "CURRENT"):
            adapter.teacher(obs, k, theta)  # the observation before the step is stale
        adapter.teacher(new, k, theta)

    def test_a_sampling_policy_is_refused(self):
        g = torch.Generator().manual_seed(0)

        def noisy(inp):
            return transport_policy(inp) + 0.01 * torch.randn(inp.shape[0], 7, generator=g)

        port = FakePort(n=8)
        adapter = et.TeacherAdapter(port, {"transport": noisy}, split="train")
        k, theta, obs = _start(adapter)
        with self.assertRaisesRegex(ValueError, "MEAN"):
            adapter.teacher(obs, k, theta)
        bad = et.TeacherAdapter(
            FakePort(n=8), {"tilt": lambda x: torch.zeros(x.shape[0], 6)}, split="val"
        )
        k, theta, obs = _start(bad)
        with self.assertRaises(ValueError):
            bad.teacher(obs, k, theta)
        nan = et.TeacherAdapter(
            FakePort(n=8),
            {"tilt": lambda x: torch.full((x.shape[0], 7), float("nan"))},
            split="val",
        )
        k, theta, obs = _start(nan)
        with self.assertRaises(ValueError):
            nan.teacher(obs, k, theta)

    def test_an_env_that_ends_by_itself_and_the_time_out_are_refused(self):
        adapter, port = _adapter(n=4, end_at=3)
        k, theta, obs = _start(adapter)
        with self.assertRaisesRegex(RuntimeError, "by themselves"):
            adapter.teacher(obs, k, theta)
        adapter, port = _adapter(n=4, episode_steps=40)
        k, theta, obs = _start(adapter)
        hold = torch.tensor(ob.RESET_COMMAND).repeat(4, 1)
        for _ in range(23):  # 23 + 16 = 39 < 40: the last chunk still ends before the time-out
            obs = adapter.step(hold)
        self.assertEqual(int(port.v["steps"].max()), 23)
        adapter.teacher(obs, k, theta)
        with self.assertRaisesRegex(RuntimeError, "time-out"):
            adapter.step(hold)

    def test_rows_labelled_while_the_object_is_not_held_are_counted(self):
        adapter, port = _adapter(n=8)
        k, theta, obs = _start(adapter)
        adapter.teacher(obs, k, theta)
        self.assertEqual(adapter.stats["not_held_rows"], 0)
        opened = torch.zeros(8, 7)  # gripper 0 = open: the fake drops the object
        for _ in range(4):
            obs = adapter.step(opened)
        adapter.teacher(obs, k, theta)
        self.assertEqual(adapter.stats["not_held_rows"], 8)

    def test_clip_actions_is_applied_to_the_raw_action_like_the_rsl_rl_wrapper(self):
        port = FakePort(n=8)
        adapter = et.TeacherAdapter(
            port, {"transport": transport_policy}, split="train", clip_actions=1.0
        )
        k, theta, obs = _start(adapter)
        chunk = adapter.teacher(obs, k, theta)
        self.assertLessEqual(float(chunk[..., :3].abs().max()), 0.05 + 1e-7)  # |raw| <= 1 = 5 cm

    def test_dagger_runs_through_the_adapter(self):
        from synergy.executor import dagger, model

        adapter, port = _adapter(n=16)
        torch.manual_seed(0)
        net = model.ExecutorNet(model.ExecutorConfig(obs_dim=ob.OBS_DIM, hidden=32, depth=1))
        cfg = dagger.DaggerConfig(
            iterations=2, n_envs=16, chunks_per_episode=3, train_steps=20, batch_size=32, beta0=1.0
        )
        res = dagger.run_dagger(
            net, adapter.teacher, adapter.reset, adapter.step, adapter.sample_task, cfg
        )
        self.assertEqual(res.rows, [48, 96])
        self.assertGreater(res.executor_chunks[1], 0)  # the executor drove some envs itself
        obs, k, theta, action = res.dataset.tensors()
        self.assertEqual(tuple(obs.shape), (96, 56))
        self.assertEqual(tuple(action.shape), (96, 16, 7))
        self.assertEqual(set(k.tolist()), {4, 9})
        self.assertTrue(bool(((action[..., 6] >= 0) & (action[..., 6] <= 1)).all()))
        self.assertEqual(adapter.seeds, [0, 1])
        self.assertEqual(adapter.stats["teacher_calls"], 6)
        self.assertTrue(all(math.isfinite(x) for x in res.losses))


@needs_torch
class RestoreFidelity(unittest.TestCase):
    def _check(self, **kw):
        port = FakePort(n=256, **kw)
        port.reset(0)
        cols = et.restore_fidelity(port, et.check_actions(16, 256, seed=0))
        return et.fidelity_summary(cols, 16), port

    def test_check_actions_are_seeded_bounded_and_keep_the_gripper_closed(self):
        a = et.check_actions(16, 8, seed=3)
        self.assertEqual(tuple(a.shape), (16, 8, 7))
        self.assertTrue(torch.equal(a, et.check_actions(16, 8, seed=3)))
        self.assertFalse(torch.equal(a, et.check_actions(16, 8, seed=4)))
        self.assertTrue(bool((a[..., 6] == 1).all()))
        self.assertLessEqual(float(a[..., :6].abs().max()), 1.0)
        self.assertGreater(float(a[..., :6].abs().max()), 0.9)
        self.assertLessEqual(
            float(et.check_actions(4, 4, 0, amplitude=0.25)[..., :6].abs().max()), 0.25
        )

    def test_an_exact_port_passes(self):
        summary, port = self._check()
        self.assertEqual(et.evaluate_fidelity(summary), [])
        self.assertEqual(summary["num_envs"], 256)
        self.assertEqual(summary["replay_obj_pos"]["max"], 0.0)
        self.assertEqual(
            [e[0] for e in port.log[1:]],
            ["snapshot"] + ["apply"] * 16 + ["restore"] + ["apply"] * 16 + ["restore"],
        )
        self.assertEqual(int(port.v["steps"].max()), 0)  # left where it started

    def test_a_restore_that_skips_the_object_fails_the_static_check(self):
        summary, _ = self._check(leak=True)
        problems = et.evaluate_fidelity(summary)
        self.assertTrue(any(p.startswith("static obj_pos") for p in problems), problems)
        self.assertGreater(summary["static_obj_pos"]["max"], 1e-2)

    def test_a_hidden_state_passes_the_static_check_and_fails_the_replay(self):
        summary, _ = self._check(hidden=True)
        problems = et.evaluate_fidelity(summary)
        self.assertTrue(problems)
        self.assertFalse(any(p.startswith("static") for p in problems), problems)
        self.assertTrue(any(p.startswith("replay tcp_pos") for p in problems), problems)
        self.assertEqual(summary["static_tcp_pos"]["max"], 0.0)

    def test_an_episode_that_ends_during_the_check_fails_it(self):
        summary, _ = self._check(end_at=5)
        self.assertEqual(summary["ended"], 1)
        self.assertTrue(any("ended" in p for p in et.evaluate_fidelity(summary)))

    def test_static_errors_are_per_metric_in_their_units(self):
        port = FakePort(n=4)
        a = port.state()
        b = {k: (v.clone() if v is not None else None) for k, v in a.items()}
        b["obj_pos"][0, 0] += 0.003
        b["ee_quat"][1] = ob.quat_mul(
            _quat_from_rotvec(torch.tensor([[0.0, 0.02, 0.0]])), a["ee_quat"][1:2]
        )[0]
        b["joint_pos"][2, 3] += 0.004
        b["joint_pos"][3, 8] += 0.0005
        b["joint_vel"][0, 1] -= 0.2
        e = et.static_errors(a, b)
        self.assertEqual(set(e), set(et.RESTORE_STATIC_TOL))
        np.testing.assert_allclose(e["obj_pos"], [0.003, 0, 0, 0], atol=1e-6)
        np.testing.assert_allclose(e["tcp_rot"], [0, 0.02, 0, 0], atol=1e-5)
        np.testing.assert_allclose(e["arm_joint_pos"], [0, 0, 0.004, 0], atol=1e-6)
        np.testing.assert_allclose(e["finger_joint_pos"], [0, 0, 0, 0.0005], atol=1e-6)
        np.testing.assert_allclose(e["joint_vel"], [0.2, 0, 0, 0], atol=1e-6)
        self.assertEqual(float(e["tcp_pos"].max()), 0.0)
        self.assertEqual(len(et.static_problems(e)), 5)


class _View:
    """The teacher-input comparison's env side, over a FakePort."""

    def __init__(self, port, primitive, offset=0.0):
        self.port, self.primitive, self.offset = port, primitive, offset
        self._command = torch.tensor([[0.5, 0.1, 0.2]]).repeat(port.num_envs, 1)
        self._ref = None

    def command(self):
        return self._command

    def ref_quat(self):
        if self._ref is None or int(self.port.v["steps"].max()) == 0:
            self._ref = self.port.v["obj_quat"].clone()
        return self._ref

    def last_raw(self):
        return self.port.v["last_raw"]

    def own_observation(self):
        x = et.teacher_input(
            self.primitive,
            self.port.state(),
            self.command(),
            self.ref_quat(),
            self.last_raw(),
            self.port.default_joint_pos,
        )
        return x + self.offset


@needs_torch
class RunCheck(unittest.TestCase):
    def _run(self, port, view, **over):
        import contextlib
        import io

        import executor_check_lib as cl

        with tempfile.TemporaryDirectory() as tmp:
            args = types.SimpleNamespace(
                task=lab.TASKS[view.primitive],
                seed=1_000_000,
                warm_steps=4,
                amplitude=1.0,
                commit="abc",
                out=str(Path(tmp) / "sub" / "out.json"),
            )
            for name, value in over.items():
                setattr(args, name, value)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cl.run_check(port, view, args, "val")
            saved = json.loads(Path(args.out).read_text())
        return rc, buf.getvalue(), saved

    def test_pass_writes_the_summary_with_the_tolerances_it_used(self):
        port = FakePort(n=256)
        rc, out, saved = self._run(port, _View(port, "transport"))
        self.assertEqual(rc, 0, out)
        self.assertIn("EXECUTOR_RESTORE_OK: transport, 256 envs", out)
        self.assertNotIn("EXECUTOR_RESTORE_FAIL", out)
        self.assertEqual(saved["tolerances"], json.loads(json.dumps(et.tolerances())))
        self.assertEqual(set(saved["phases"]), {"reset", "warm"})
        self.assertEqual(
            (saved["split"], saved["seed"], saved["num_envs"]), ("val", 1_000_000, 256)
        )
        self.assertEqual(saved["problems"], [])
        self.assertEqual(set(saved["teacher_input_err"]), {name for name, _ in et.TEACHER_TERMS})
        self.assertEqual(saved["teacher_input_err_max"], 0.0)
        self.assertEqual(port.log[0], ("reset", 1_000_000))
        self.assertEqual(sum(1 for e in port.log if e[0] == "apply"), 4 + 4 * 16)
        self.assertEqual(int(port.v["steps"].max()), 4)  # the warm steps, nothing else left behind

    def test_fail_names_the_phase_and_the_cause(self):
        port = FakePort(n=256, hidden=True)
        rc, out, saved = self._run(port, _View(port, "tilt"))
        self.assertEqual(rc, 1)
        self.assertNotIn("EXECUTOR_RESTORE_OK", out)
        self.assertIn("EXECUTOR_RESTORE_FAIL: reset: replay", out)
        self.assertTrue(any(p.startswith("warm: replay") for p in saved["problems"]))
        port = FakePort(n=256)
        rc, out, saved = self._run(port, _View(port, "transport", offset=2e-4))
        self.assertEqual(rc, 1)
        self.assertIn("teacher input", out)
        self.assertAlmostEqual(saved["teacher_input_err_max"], 2e-4, delta=2e-5)
        port = FakePort(n=64)
        rc, out, _ = self._run(port, _View(port, "transport"))
        self.assertEqual(rc, 1)
        self.assertIn("needs at least 256", out)
        port = FakePort(n=256, end_at=20)  # ends in the warm phase's replay
        rc, out, _ = self._run(port, _View(port, "transport"))
        self.assertEqual(rc, 1)
        self.assertIn("ended", out)


# --------------------------------------------------------------------------- #
# IsaacHeldObjectPort on a fake env (the calls it makes, not Isaac Lab itself)
# --------------------------------------------------------------------------- #
class _Robot:
    ARM, FINGERS = [2, 3, 4, 5, 6, 7, 8], [0, 1]  # NOT arm-first: the port must reorder

    def __init__(self, n):
        g = torch.Generator().manual_seed(5)
        self.data = types.SimpleNamespace(
            joint_pos=torch.rand(n, 9, generator=g),
            joint_vel=torch.rand(n, 9, generator=g),
            joint_pos_target=torch.rand(n, 9, generator=g),
            default_joint_pos=torch.rand(n, 9, generator=g),
            root_pos_w=torch.rand(n, 3, generator=g),
            root_quat_w=torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(n, 1),
        )
        self.calls = []

    def find_joints(self, pattern):
        return (self.ARM if pattern == lab.ARM_JOINTS else self.FINGERS), []

    def write_joint_position_to_sim_index(self, position, env_ids):
        self.calls.append("pos")
        self.data.joint_pos = position.clone()

    def write_joint_velocity_to_sim_index(self, velocity, env_ids):
        self.calls.append("vel")
        self.data.joint_vel = velocity.clone()

    def set_joint_position_target_index(self, target, env_ids):
        self.calls.append("target")
        self.data.joint_pos_target = target.clone()


class _Object:
    def __init__(self, n):
        g = torch.Generator().manual_seed(6)
        q = torch.rand(n, 4, generator=g)
        self.data = types.SimpleNamespace(
            root_pos_w=torch.rand(n, 3, generator=g),
            root_quat_w=q / torch.linalg.norm(q, dim=-1, keepdim=True),
            root_lin_vel_w=torch.rand(n, 3, generator=g),
            root_ang_vel_w=torch.rand(n, 3, generator=g),
        )

    def write_root_pose_to_sim_index(self, root_pose, env_ids):
        self.data.root_pos_w, self.data.root_quat_w = (
            root_pose[:, :3].clone(),
            root_pose[:, 3:].clone(),
        )

    def write_root_velocity_to_sim_index(self, root_velocity, env_ids):
        self.data.root_lin_vel_w = root_velocity[:, :3].clone()
        self.data.root_ang_vel_w = root_velocity[:, 3:].clone()


class _Term:
    def __init__(self, n, dim):
        self._raw_actions = torch.zeros(n, dim)

    @property
    def raw_actions(self):
        return self._raw_actions


class _HoldTerm(_Term):
    """The arm term's held commanded target (primitive_mdp.TcpDeltaPoseAction, D34)."""

    def __init__(self, n, dim):
        super().__init__(n, dim)
        self.hold = {
            "pos": torch.zeros(n, 3),
            "quat": torch.zeros(n, 4),
            "anchor": torch.ones(n, dtype=torch.bool),
        }

    def hold_state(self):
        return {k: v.clone() for k, v in self.hold.items()}

    def set_hold_state(self, state):
        for k, v in state.items():
            self.hold[k][:] = v


class _ActionManager:
    def __init__(self, n, terms):
        self._action, self._prev_action = torch.zeros(n, 7), torch.zeros(n, 7)
        self._terms, self.active_terms = terms, list(terms)

    action = property(lambda self: self._action)
    prev_action = property(lambda self: self._prev_action)

    def get_term(self, name):
        return self._terms[name]


class _FakeEnv:
    def __init__(self, n=4):
        self.num_envs, self.device, self.max_episode_length = n, torch.device("cpu"), 250
        self.robot, self.object = _Robot(n), _Object(n)
        self.refresh = []
        outer = self

        class Scene(dict):
            def write_data_to_sim(self):
                outer.refresh.append("write")

            def update(self, dt):
                outer.refresh.append(("update", dt))

        self.scene = Scene(robot=self.robot, object=self.object)
        self.sim = types.SimpleNamespace(forward=lambda: outer.refresh.append("forward"))
        terms = {"arm_action": _HoldTerm(n, 6), "gripper_action": _Term(n, 1)}
        self.action_manager = _ActionManager(n, terms)
        self.episode_length_buf = torch.zeros(n, dtype=torch.long)
        self.seeds = []

    def reset(self, seed=None):
        self.seeds.append(seed)

    def step(self, raw):
        n = self.num_envs
        for data in (self.robot.data, self.object.data):
            for name, value in vars(data).items():
                if (
                    name != "default_joint_pos"
                    and not name.startswith("root_quat")
                    and name != "root_pos_w"
                ):
                    setattr(data, name, value + 0.1)
        self.object.data.root_pos_w = self.object.data.root_pos_w + 0.1
        am = self.action_manager
        am._prev_action[:] = am._action
        am._action[:] = raw
        am.get_term("arm_action")._raw_actions[:] = raw[:, :6]
        am.get_term("gripper_action")._raw_actions[:] = raw[:, 6:]
        hold = am.get_term("arm_action").hold
        hold["pos"] += raw[:, :3]
        hold["quat"] += raw[:, 3:7]
        hold["anchor"][:] = False
        self.episode_length_buf += 1
        done = torch.zeros(n, dtype=torch.bool)
        return None, None, done, done.clone(), {}


def _fake_mdp():
    def sim_state(env):
        return {
            "ee_pos": env.robot.data.root_pos_w + 0.3,
            "ee_quat": torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(env.num_envs, 1),
            "gripper_width": env.robot.data.joint_pos[:, _Robot.FINGERS].sum(-1),
            "gripper_closed": torch.ones(env.num_envs, dtype=torch.bool),
            "obj_pos": env.object.data.root_pos_w[:, :3],
            "obj_quat": env.object.data.root_quat_w,
        }

    return types.SimpleNamespace(
        sim_state=sim_state,
        object_size=lambda env: torch.full((env.num_envs, 3), 0.046),
        tcp_pose_b=lambda env: torch.full((env.num_envs, 7), 0.5),
        object_pose_b=lambda env: torch.full((env.num_envs, 7), 0.25),
    )


@needs_torch
class IsaacPort(unittest.TestCase):
    def test_state_keys_joint_order_and_step(self):
        env = _FakeEnv()
        port = et.IsaacHeldObjectPort(env, _fake_mdp())
        self.assertTrue(all(hasattr(port, a) for a in et.PORT_ATTRS))
        self.assertEqual((port.num_envs, port.episode_steps), (4, 250))
        state = port.state()
        self.assertEqual(set(state), set(et.PORT_STATE_KEYS) | set(et.PORT_TEACHER_KEYS))
        order = _Robot.ARM + _Robot.FINGERS
        self.assertTrue(torch.equal(state["joint_pos"], env.robot.data.joint_pos[:, order]))
        self.assertTrue(
            torch.equal(port.default_joint_pos, env.robot.data.default_joint_pos[:, order])
        )
        self.assertTrue(torch.equal(state["gripper_width"], state["joint_pos"][:, 7:].sum(-1)))
        self.assertIsNone(state["contact_force"])
        port.reset(1_000_004)
        self.assertEqual(env.seeds, [1_000_004])
        done = port.apply(torch.ones(4, 7))
        self.assertEqual((done.dtype, tuple(done.shape)), (torch.bool, (4,)))
        # the adapter's own conversions accept the state as it comes
        obs = ob.build(et.priv_state(state, state["obj_pos"], state["obj_quat"], torch.zeros(4, 7)))
        self.assertEqual(tuple(obs.shape), (4, 56))
        et.primitive_eval.held(et.held_state(state))

    def test_snapshot_then_restore_writes_everything_back_and_refreshes(self):
        env = _FakeEnv()
        port = et.IsaacHeldObjectPort(env, _fake_mdp())
        port.apply(torch.full((4, 7), 0.3))
        before = port.state()
        am = env.action_manager
        kept = {
            "target": env.robot.data.joint_pos_target.clone(),
            "action": am._action.clone(),
            "prev": am._prev_action.clone(),
            "arm": am.get_term("arm_action")._raw_actions.clone(),
            "grip": am.get_term("gripper_action")._raw_actions.clone(),
            "hold": am.get_term("arm_action").hold_state(),
            "steps": env.episode_length_buf.clone(),
        }
        snap = port.snapshot()
        for _ in range(3):
            port.apply(torch.full((4, 7), -0.8))
        self.assertGreater(float(et.static_errors(port.state(), before)["obj_pos"].max()), 0.1)
        env.refresh.clear()
        port.restore(snap)
        self.assertEqual(et.static_problems(et.static_errors(port.state(), before)), [])
        self.assertTrue(torch.equal(env.robot.data.joint_pos_target, kept["target"]))
        self.assertTrue(torch.equal(am._action, kept["action"]))
        self.assertTrue(torch.equal(am._prev_action, kept["prev"]))
        self.assertTrue(torch.equal(am.get_term("arm_action")._raw_actions, kept["arm"]))
        self.assertTrue(torch.equal(am.get_term("gripper_action")._raw_actions, kept["grip"]))
        hold = am.get_term("arm_action").hold
        for key in ("pos", "quat", "anchor"):
            self.assertTrue(torch.equal(hold[key], kept["hold"][key]), key)
        self.assertFalse(bool(hold["anchor"].any()))  # a restore does not re-anchor
        self.assertTrue(torch.equal(env.episode_length_buf, kept["steps"]))
        self.assertEqual(env.refresh, ["write", "forward", ("update", 0.0)])
        # the snapshot is a copy: stepping after it did not change what it holds
        port.apply(torch.zeros(4, 7))
        port.restore(snap)
        self.assertEqual(et.static_problems(et.static_errors(port.state(), before)), [])

    def test_the_adapter_s_env_config_only_loses_the_release_termination(self):
        cfg = types.SimpleNamespace(
            terminations=types.SimpleNamespace(time_out="t", object_released="r"),
            events="e",
            actions="a",
            observations="o",
        )
        out = et.dagger_env_cfg(cfg)
        self.assertIs(out, cfg)
        self.assertIsNone(cfg.terminations.object_released)
        self.assertEqual(
            (cfg.terminations.time_out, cfg.events, cfg.actions, cfg.observations),
            ("t", "e", "a", "o"),
        )


if __name__ == "__main__":
    if REQUIRE_TORCH and not HAVE_TORCH:
        print("executor teacher offline: FAIL — --require-torch but torch is not importable")
        sys.exit(1)
    result = unittest.main(verbosity=0, exit=False).result
    failed = len(result.failures) + len(result.errors)
    for case, _ in result.failures + result.errors:
        print(f"  FAIL {case.id()}")
    skipped = len(result.skipped)
    print(
        f"executor teacher offline: {failed} failed, {result.testsRun - failed - skipped} passed, "
        f"{skipped} skipped" + ("" if HAVE_TORCH else " (the torch half needs the image)")
    )
    sys.exit(1 if failed else 0)
