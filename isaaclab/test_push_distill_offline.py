"""Offline (no GPU, no Kit) checks of the push teacher's distillation (DECISIONS.md D56).

    python3 isaaclab/test_push_distill_offline.py                         # host: no torch
    isaaclab.sh -p /opt/brainstack-tree/isaaclab/test_push_distill_offline.py --require-isaaclab

Host half: the committed schedule, checkpoint rule, gate and port check, the split guards, the
wrapper's argv. In-image half (torch on CPU): the batched scripted push against the generator's
per-episode one, its reset, the policy adapter on a fake env, label clamping, the DAgger
rollout (who acts, what is labelled), the fit and the loop's order.
"""

from __future__ import annotations

import math
import subprocess
import sys
import types
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import primitive_lab as lab  # noqa: E402
import push_distill_lib as lib  # noqa: E402
from synergy import generator, primitives, splits  # noqa: E402

REQUIRE_ISAACLAB = "--require-isaaclab" in sys.argv
if REQUIRE_ISAACLAB:
    sys.argv.remove("--require-isaaclab")
try:
    import torch
except ImportError:
    torch = None

NEED_TORCH = unittest.skipUnless(torch is not None, "needs torch (in-image)")
WRAPPER = REPO / "scripts" / "push_distill.sh"
NEED_WRAPPER = unittest.skipUnless(WRAPPER.is_file(), "scripts/ is not mounted")


class RulesTest(unittest.TestCase):
    def test_schedule_is_the_committed_one(self):
        self.assertEqual(
            lib.SCHEDULE,
            {"iterations": 10, "num_envs": 4096, "env_seed": 0, "beta0": 1.0, "beta_decay": 0.5,
             "fit_steps": 4000, "batch": 4096, "lr": 1e-3},
        )  # fmt: skip
        self.assertEqual([lib.beta(i) for i in range(4)], [1.0, 0.5, 0.25, 0.125])
        self.assertEqual(
            (lib.SELECT_SEED, lib.GATE_SEED, lib.EPISODES), (1_500_000, 1_000_000, 4096)
        )
        self.assertEqual((lib.GATE, lib.GPU_HOURS), (0.85, 3.0))
        self.assertEqual((lib.LABEL, lib.EXPERT_LABEL), ("distilled-scripted", "scripted"))
        self.assertEqual(lib.TASK, "Isaac-Synergy-Push-Franka-v0")

    def test_seeds_sit_in_their_splits(self):
        self.assertEqual(splits.split_of(lib.SELECT_SEED), "val")
        self.assertEqual(splits.split_of(lib.GATE_SEED), "val")
        self.assertEqual(splits.split_of(lib.PORT_SEED), "train")
        self.assertEqual(splits.split_of(lib.ENV_SEED), "train")
        self.assertEqual(lib.check_split(9, "train"), "train")
        for seed, want in (
            (1_000_000, "train"),
            (9, "val"),
            (2_000_000, "val"),
            (3_000_000, "train"),
        ):
            with self.assertRaises(ValueError):
                lib.check_split(seed, want)
        with self.assertRaises(ValueError):
            lib.check_split(2_000_000, splits.split_of(2_000_000))  # calib is never a target

    def test_the_lower_bound_decides_the_gate(self):
        self.assertFalse(lib.gate(3482, 4096)["passed"])  # rate 0.8501, bound below
        first = next(k for k in range(3482, 4097) if lib.gate(k, 4096)["passed"])
        self.assertGreaterEqual(lib.gate(first, 4096)["wilson95"][0], 0.85)
        self.assertLess(lib.gate(first - 1, 4096)["wilson95"][0], 0.85)
        self.assertEqual(lib.gate(first, 4096)["limit"], 0.85)

    def test_choice_most_successes_then_the_later_iteration(self):
        self.assertEqual(lib.choose({0: 10, 1: 30, 2: 20}), 1)
        self.assertEqual(lib.choose({0: 30, 1: 30, 2: 20}), 1)
        self.assertEqual(lib.choose({3: 5}), 3)
        with self.assertRaises(ValueError):
            lib.choose({})

    def test_port_check_window(self):
        self.assertTrue(lib.port_ok(3356, 4096))
        self.assertTrue(lib.port_ok(3356 - 82, 4096) and lib.port_ok(3356 + 82, 4096))
        self.assertFalse(lib.port_ok(3356 - 83, 4096) or lib.port_ok(3356 + 83, 4096))
        self.assertFalse(lib.port_ok(3356, 1024))

    def test_raw_bound_is_the_envs(self):
        self.assertEqual(lib.raw_bound(), (3.0, 3.0, 3.0, 3.0, 3.0, 3.0))
        self.assertEqual(lab.ACTION_DIM, 7)


@NEED_WRAPPER
class WrapperTest(unittest.TestCase):
    def run_wrapper(self, *argv):
        return subprocess.run(
            ["bash", str(WRAPPER), *argv, "--dry-run"], capture_output=True, text=True, timeout=60
        )

    def test_train_argv(self):
        r = self.run_wrapper("train", "--label", "run1")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("push_distill.py --headless --mode train", r.stdout)
        self.assertIn("--dir /checkpoints/isaaclab/push_distill/run1", r.stdout)
        self.assertNotIn("--seed", r.stdout)

    def test_select_and_expert_argv(self):
        r = self.run_wrapper("select", "--label", "run1")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--mode select", r.stdout)
        r = self.run_wrapper(
            "expert", "--out", "/checkpoints/x/e.json", "--seed", "900000", "--reseed"
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--out /checkpoints/x/e.json --reseed --seed 900000", r.stdout)
        r = self.run_wrapper("expert", "--out", "/checkpoints/x/e.json")
        self.assertIn("--seed 1000000", r.stdout)

    def test_refusals(self):
        for argv in (
            ("expert", "--out", "/checkpoints/e.json", "--seed", "2000000"),  # calib
            ("expert", "--out", "/checkpoints/e.json", "--seed", "3000000"),  # a test split
            ("select", "--label", "a", "--seed", "2000000"),
            ("expert", "--out", "/tmp/e.json"),
            ("train",),
            ("train", "--label", "a/b"),
            ("train", "--label", "a", "--seed", "5"),
            ("train", "--label", "a", "--iterations", "x"),
            ("gate",),
        ):
            r = self.run_wrapper(*argv)
            self.assertEqual(r.returncode, 2, f"{argv}: {r.stdout} {r.stderr}")


def sim_state(ee_pos, ee_quat, obj_pos, width=0.05):
    return primitives.SimState(
        t=0.0, ee_pos=np.asarray(ee_pos, float), ee_quat=np.asarray(ee_quat, float),
        gripper_width=0.0, gripper_closed=True, obj_pos=np.asarray(obj_pos, float),
        obj_quat=np.array([0.0, 0, 0, 1]), obj_lin_vel=np.zeros(3), contact_force=np.zeros(3),
        object_width=width,
    )  # fmt: skip


def t64(x):
    return torch.tensor(np.asarray(x), dtype=torch.float64)


@NEED_TORCH
class ScriptTest(unittest.TestCase):
    """The batched law against `generator.PrimitiveExpert._push`, phase by phase."""

    CASES = (  # (direction rad, distance, hand yaw)
        (0.0, 0.08, 0.3),
        (2.0, 0.05, -1.2),
        (-2.6, 0.12, 2.9),
    )

    def hand(self, yaw):
        tilt = primitives.quat_from_rotvec(np.array([0.0, 0.6, 0.0]))  # the start pose's tilt
        down = np.array([1.0, 0, 0, 0])
        about_z = primitives.quat_from_rotvec(np.array([0.0, 0, yaw]))
        return primitives.quat_mul(about_z, primitives.quat_mul(tilt, down))

    def test_hand_quat_is_the_generators(self):
        import push_script as ps

        rng = np.random.default_rng(0)
        for _ in range(50):
            q = rng.normal(size=4)
            q /= np.linalg.norm(q)
            d = rng.uniform(-math.pi, math.pi)
            got = ps.push_hand_quat(t64(q)[None], t64([d]))[0].numpy()
            want = generator.push_hand_quat(q, d)
            self.assertAlmostEqual(abs(float(got @ want)), 1.0, places=9)
            self.assertAlmostEqual(float(ps.yaw_of(t64(q)[None])[0]), generator.yaw_of(q), places=9)

    def test_rotvec_is_the_shortest(self):
        import push_script as ps

        rng = np.random.default_rng(1)
        q = rng.normal(size=(40, 4))
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        got = ps.rotvec_from_quat(t64(q)).numpy()
        for i in range(40):
            np.testing.assert_allclose(got[i], primitives.rotvec_from_quat(q[i]), atol=1e-9)
        prod = ps.quat_mul(t64(q[:20]), t64(q[20:])).numpy()
        for i in range(20):
            np.testing.assert_allclose(prod[i], primitives.quat_mul(q[i], q[20 + i]), atol=1e-12)

    def follow(self, steps=400):
        """Both experts on the same kinematic toy (the hand goes where it is told; the object
        moves with the hand once the hand is behind it). The toy's motion is driven by the
        GENERATOR's command; the batched law must give the same command wherever both are in
        the same phase."""
        import push_script as ps

        n = len(self.CASES)
        law = ps.PushScript(n, dtype=torch.float64)
        experts, ee, eq, obj, ref, cmd = [], [], [], [], [], []
        for d, dist, yaw in self.CASES:
            p = {"dir_x": math.cos(d), "dir_y": math.sin(d), "distance": dist}
            e = generator.PrimitiveExpert("push", p, generator.GraspHelper())
            start = np.array([0.5, 0.1, 0.03])
            s = sim_state([0.4, -0.1, 0.3], self.hand(yaw), start)
            e.start(s)
            experts.append(e)
            ee.append(s.ee_pos.copy()), eq.append(s.ee_quat.copy())
            obj.append(start.copy()), ref.append(start.copy())
            cmd.append([p["dir_x"], p["dir_y"], dist])
        seen, compared = set(), 0
        for _ in range(steps):
            got = law.delta(t64(ee), t64(eq), t64(obj), t64(ref), t64([0.05] * n), t64(cmd)).numpy()
            batched_phase = law.phase.numpy().copy()
            for i, e in enumerate(experts):
                before = e.phase
                dpos, drot, grip = e.act(sim_state(ee[i], eq[i], obj[i]))
                self.assertEqual(grip, 1.0)
                same = before == e.phase == int(batched_phase[i])
                if same:  # away from a phase change the two laws are one law
                    want = np.concatenate([generator._clip(dpos, 0.05), generator._clip(drot, 0.3)])
                    np.testing.assert_allclose(got[i], want, atol=1e-9, err_msg=f"phase {before}")
                    seen.add(before)
                    compared += 1
                step = generator._clip(dpos, 0.01)
                u = np.array([cmd[i][0], cmd[i][1], 0.0])
                if e.phase == 2 and before == 2:
                    obj[i] = obj[i] + u * max(0.0, float(step @ u)) + np.array([0.0005, 0, 0])
                ee[i] = ee[i] + step
                turn = primitives.quat_from_rotvec(generator._clip(drot, 0.05))
                eq[i] = primitives.quat_mul(turn, eq[i])
        return seen, compared, law

    def test_same_commands_as_the_generator_in_every_phase(self):
        seen, compared, law = self.follow()
        self.assertEqual(seen, {0, 1, 2, 3})
        self.assertGreater(compared, 900)
        self.assertEqual(law.phase.tolist(), [3, 3, 3])

    def test_constants(self):
        import push_script as ps

        self.assertEqual((ps.MAX_DPOS, ps.MAX_DROT, ps.ALIGNED), (0.05, 0.30, 0.10))
        self.assertEqual((ps.PRE_BACK, ps.PRE_UP, ps.BEHIND), (0.04, 0.08, 0.012))
        self.assertEqual((ps.PRE_REACHED, ps.LOW_REACHED), (0.015, 0.010))
        self.assertEqual(
            (ps.LEAD_MAX, ps.LEAD_PAST, ps.STEER, ps.RETREAT), (0.03, 0.005, 0.5, 0.03)
        )

    def test_reset_restarts_one_env_only(self):
        import push_script as ps

        law = ps.PushScript(2, dtype=torch.float64)
        down = t64([[1.0, 0, 0, 0]] * 2)
        obj = t64([[0.5, 0.0, 0.03]] * 2)
        cmd = t64([[1.0, 0.0, 0.08]] * 2)
        pre = t64([[0.5 - 0.025 - 0.04, 0.0, 0.11]] * 2)
        law.delta(pre, down, obj, obj, t64([0.05, 0.05]), cmd)
        self.assertEqual(law.phase.tolist(), [1, 1])
        law.reset(torch.tensor([True, False]))
        obj2 = obj.clone()
        obj2[:, 2] = 0.05
        far = pre + 0.2
        out = law.delta(far, down, obj2, obj2, t64([0.05, 0.05]), cmd)
        self.assertEqual(law.phase.tolist(), [0, 1])
        self.assertAlmostEqual(float(law.push_z[0]), 0.05)
        self.assertAlmostEqual(float(law.push_z[1]), 0.03)
        self.assertAlmostEqual(float(torch.linalg.norm(out[0, :3])), 0.05, places=9)  # capped
        law.reset()
        self.assertTrue(bool(law.fresh.all()))
        law.reset(torch.tensor([1]))  # indices too

    def test_non_finite_state_raises(self):
        import push_script as ps

        law = ps.PushScript(1, dtype=torch.float64)
        bad = t64([[float("nan"), 0, 0]])
        with self.assertRaises(ValueError):
            law.delta(bad, t64([[1.0, 0, 0, 0]]), bad, bad, t64([0.05]), t64([[1.0, 0, 0.08]]))


class _FakeEnv:
    """What `ScriptedPushPolicy` reads of the env."""

    def __init__(self, n):
        self.num_envs, self.device = n, "cpu"
        self.term = types.SimpleNamespace(
            ref_obj_pos_w=torch.tensor([[0.5, 0.0, 0.03]] * n),
            command=torch.tensor([[1.0, 0.0, 0.08]] * n),
        )
        self.arm = types.SimpleNamespace(
            _target_pos=torch.zeros(n, 3), _target_quat=torch.zeros(n, 4),
            _anchor=torch.zeros(n, dtype=torch.bool),
            _compute_frame_pose=lambda: (torch.ones(n, 3), torch.ones(n, 4)),
        )  # fmt: skip
        self.command_manager = types.SimpleNamespace(get_term=self._command)
        self.action_manager = types.SimpleNamespace(get_term=self._action)
        self.asked = []

    def _command(self, name):
        self.asked.append(name)
        return self.term

    def _action(self, name):
        self.asked.append(name)
        return self.arm


@NEED_TORCH
class PolicyTest(unittest.TestCase):
    def make(self, n=3):
        env = _FakeEnv(n)
        state = {
            "ee_pos": torch.tensor([[0.3, 0.2, 0.4]] * n),
            "ee_quat": torch.tensor([[1.0, 0, 0, 0]] * n),
            "obj_pos": env.term.ref_obj_pos_w.clone(),
            "object_width": torch.full((n,), 0.05),
        }
        calls = []

        def lead(delta, tp, tq, mp, mq, anchor):
            calls.append((tp, tq, mp, mq, anchor))
            return delta + 1.0

        return env, state, calls, lib.ScriptedPushPolicy(env, lambda e: state, lead)

    def test_action_is_the_lead_compensated_delta_over_the_scale(self):
        import push_script as ps

        env, state, calls, policy = self.make()
        got = policy(None)
        want = ps.PushScript(3).delta(
            state["ee_pos"], state["ee_quat"], state["obj_pos"], env.term.ref_obj_pos_w,
            state["object_width"], env.term.command,
        )  # fmt: skip
        scale = torch.tensor(lab.ARM_ACTION_SCALE)
        torch.testing.assert_close(got[:, :6], (want + 1.0) / scale)
        self.assertTrue(bool((got[:, 6] == 1.0).all()))  # gripper closed
        self.assertEqual(env.asked, ["primitive", "arm_action"])
        tp, tq, mp, mq, anchor = calls[0]
        self.assertIs(tp, env.arm._target_pos)
        self.assertIs(tq, env.arm._target_quat)
        self.assertIs(anchor, env.arm._anchor)
        self.assertTrue(bool((mp == 1).all()) and bool((mq == 1).all()))

    def test_reset_takes_done_flags_of_any_dtype(self):
        env, state, calls, policy = self.make()
        policy(None)
        self.assertFalse(bool(policy.script.fresh.any()))
        policy.reset(torch.tensor([0, 1, 0]))  # rsl_rl's dones are integers: a mask, not indices
        self.assertEqual(policy.script.fresh.tolist(), [False, True, False])
        policy.reset()
        self.assertTrue(bool(policy.script.fresh.all()))


@NEED_TORCH
class DaggerTest(unittest.TestCase):
    def test_label_clamp(self):
        raw = torch.tensor([[5.0, -5.0, 1.0, 3.5, -0.2, 0.0, 1.7], [0.0, 0, 0, 0, 0, 0, -0.5]])
        got = lib.clamp_label(raw)
        self.assertEqual(got[0].tolist(), [3.0, -3.0, 1.0, 3.0, -0.20000000298023224, 0.0, 1.0])
        self.assertEqual(got[1, 6].item(), 0.0)

    def rollout(self, iteration, n=4000, steps=3):
        """Expert says +5 on every channel (label 3, gripper 1), student says -1."""
        log = {"reset": 0, "expert_reset": [], "actions": []}
        expert = lambda obs: torch.full((n, 7), 5.0)  # noqa: E731
        expert.reset = lambda dones=None: log["expert_reset"].append(dones)

        def reset():
            log["reset"] += 1

        def step(action):
            log["actions"].append(action.clone())
            return torch.zeros(n, dtype=torch.bool)

        agg = lib.Aggregate(n * steps, 2)
        obs = torch.arange(n * 2, dtype=torch.float32).reshape(n, 2)
        rec = lib.collect(
            iteration, reset, lambda: obs + len(log["actions"]), step, expert,
            lambda o: torch.full((n, 7), -1.0), agg, steps, torch.Generator().manual_seed(0),
        )  # fmt: skip
        return rec, agg, log, obs

    def test_iteration_0_runs_the_expert_only(self):
        rec, agg, log, obs = self.rollout(0)
        self.assertEqual((rec["beta"], rec["rows"], rec["expert_steps"]), (1.0, 12000, 12000))
        self.assertEqual(log["reset"], 1)
        self.assertIsNone(log["expert_reset"][0])  # every env restarted before the episode
        self.assertEqual(len(log["expert_reset"]), 4)  # then the done flags after each step
        for a in log["actions"]:
            self.assertTrue(bool((a[:, :6] == 3.0).all()) and bool((a[:, 6] == 1.0).all()))

    def test_later_iterations_mix_and_always_label_with_the_expert(self):
        rec, agg, log, obs = self.rollout(2)
        self.assertEqual(rec["beta"], 0.25)
        share = rec["expert_steps"] / rec["rows"]
        self.assertAlmostEqual(share, 0.25, delta=0.02)
        a = torch.cat(log["actions"])
        by_student = (a == -1.0).all(dim=1)
        by_expert = (a[:, :6] == 3.0).all(dim=1) & (a[:, 6] == 1.0)
        self.assertTrue(bool((by_student | by_expert).all()))  # one policy per env and step
        self.assertEqual(int(by_expert.sum()), rec["expert_steps"])
        self.assertEqual(agg.n, 12000)
        self.assertTrue(bool((agg.act[:, :6] == 3.0).all()) and bool((agg.act[:, 6] == 1.0).all()))
        torch.testing.assert_close(agg.obs[:4000], obs)  # the state BEFORE the step
        torch.testing.assert_close(agg.obs[8000:], obs + 2)

    def test_aggregate_refuses_to_overflow(self):
        agg = lib.Aggregate(3, 2)
        agg.add(torch.zeros(2, 2), torch.zeros(2, 7))
        with self.assertRaises(ValueError):
            agg.add(torch.zeros(2, 2), torch.zeros(2, 7))

    def test_fit_learns_the_labels_and_changes_only_what_it_is_given(self):
        torch.manual_seed(0)
        agg = lib.Aggregate(2000, 3)
        x = torch.randn(2000, 3)
        w = torch.randn(3, 7)
        agg.add(x, x @ w)
        net = torch.nn.Linear(3, 7)
        frozen = torch.nn.Parameter(torch.ones(1))
        gen = torch.Generator().manual_seed(1)
        first = lib.fit(net, net.parameters(), agg, steps=1, batch=256, lr=1e-2, generator=gen)
        last = lib.fit(net, net.parameters(), agg, steps=1500, batch=256, lr=1e-2, generator=gen)
        self.assertLess(last, 1e-3)
        self.assertGreater(first, 100 * last)
        self.assertEqual(frozen.item(), 1.0)
        torch.testing.assert_close(net.weight.detach().T, w, atol=0.05, rtol=0)

    def test_loop_order_and_records(self):
        order = []

        def collect_one(i):
            order.append(("collect", i))
            return {"iteration": i, "rows": 5}

        def fit_one(i):
            order.append(("fit", i))
            return 0.5 / (i + 1)

        def save(i):
            order.append(("save", i))
            return {"checkpoint": f"model_{i}.pt"}

        lines = []
        out = lib.run_dagger(collect_one, fit_one, save, iterations=2, log=lines.append)
        self.assertEqual(
            order,
            [("collect", 0), ("fit", 0), ("save", 0), ("collect", 1), ("fit", 1), ("save", 1)],
        )
        self.assertEqual(
            out[1], {"iteration": 1, "rows": 5, "loss": 0.25, "checkpoint": "model_1.pt"}
        )
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].startswith("PUSH_DISTILL_ITERATION: "))


def main() -> int:
    if REQUIRE_ISAACLAB and torch is None:
        print("push distill offline: torch is missing")
        return 1
    res = unittest.TextTestRunner(verbosity=1).run(
        unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    )
    bad, skipped = len(res.failures) + len(res.errors), len(res.skipped)
    print(
        f"push distill offline: {bad} failed, {res.testsRun - bad - skipped} passed, {skipped} skipped"
    )
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
