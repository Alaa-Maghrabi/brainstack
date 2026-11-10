#!/usr/bin/env python3
"""Offline test of M5 criterion 3 — reasoner/recover_libero.py + scripts/reasoner_loop.sh --recover.
No GPU, no server, no model.

    python3 reasoner/test_recover_offline.py       # host: stdlib + numpy
    make reasoner.test                             # same, after the parser and loop suites
    python /opt/brainstack-reasoner/test_recover_offline.py   # inside brainstack-groot: + the
                                                   # real LiberoEnv against a stub policy server

What is pinned:
  * the failure injector on a fake simulator with a free-joint object: which
    object is the target, the move and step triggers, the teleport (object pose
    and velocity only, the observation re-rendered, once per episode), the
    forced-open gripper window, the per-episode log (step, pose before/after),
    an episode whose trigger never fires (not injected, not a recovery), and
    the settle period (the drop after a reset is not the policy moving the
    object: the reference is the rest pose);
  * the re-plannable feed: the initial plan is the subgoal arm's schedule, a
    re-plan is a fresh schedule over the steps left, an invalid one is the flat
    instruction, the switch trace and the budget ends the judge is asked at;
  * the judge + re-plan flow through loop_libero.run_episode on fakes: when the
    judge is asked, that only a valid not-achieved verdict AFTER the injection
    re-plans, the --max-replans rule, the agreement with info['success'], and
    the three failure arms giving three different outcomes on one scripted
    scene (flat recovers, the blind schedule does not, the re-plan does);
  * summarize(): per-arm success and recovery rates, the comparisons paired
    against flat_failure, verdict counts, re-plans, judge agreement with and
    without failure, start-frame counts; the flat tracking table;
  * the CLI dry run and argument checks; the host wrapper with --recover (fake
    docker / track.sh): recover_libero.py in the containers, the judge device
    env, the output root, tracked run `reasoner-libero-recover`;
  * in-image only (skipped elsewhere): the injector on a real libero_spatial
    env (the bowl really goes back, the frame really changes; the real drop
    after a reset does not fire the trigger), and the four arms stepped
    through the real ZMQ protocol to the stub policy.

Prints "  ok <test>" per case (skips as "  skip <test>") and
"recover: N failed, M passed"; exit 1 on any failure.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import loop_libero as ll  # noqa: E402
import recover_libero as rl  # noqa: E402
import subgoal_plan as sp  # noqa: E402
import test_loop_offline as tl  # noqa: E402

try:
    import numpy as np
except ImportError:  # pragma: no cover - host without numpy
    np = None

INSTRUCTION = tl.INSTRUCTION
ACTION_KEYS, STATE_KEYS, VIDEO_KEYS, HORIZON = tl.ACTION_KEYS, tl.STATE_KEYS, tl.VIDEO_KEYS, tl.HORIZON
PLAN = ["reach the black bowl", "lift the black bowl", "place the bowl on the plate"]
REPLAN = ["lift the black bowl again", "set the bowl down on the plate"]
LIFT = 0.02       # m the fake object rises per productive step
Z0 = 0.9


def productive(text: str) -> bool:
    """The fake policy makes progress on the flat instruction and on a 'lift' subgoal only."""
    return text == INSTRUCTION or "lift" in text


# --------------------------------------------------------------------------- #
class _Obj:
    def __init__(self, joints):
        self.joints = joints


class _Model:
    nq, nv = 9, 8

    def __init__(self):
        self.body_pos = np.zeros((3, 3))
        self.body_quat = np.zeros((3, 4))

    @staticmethod
    def get_joint_qpos_addr(name):
        return {"bowl_1_joint0": (2, 9), "arm_joint0": 0}[name]

    @staticmethod
    def get_joint_qvel_addr(name):
        return {"bowl_1_joint0": (2, 8), "arm_joint0": 0}[name]


class _Sim:
    def __init__(self):
        self.model = _Model()


class FakeScene:
    """LiberoEnv-shaped, with a simulator a failure can be induced in.

    Flattened state = (time, qpos 9, qvel 8): two arm joints, then the bowl's
    free joint (xyz + quaternion). An env step with action.x > 0.5 ("the policy
    is doing the right thing") raises the bowl by LIFT; success once the bowl is
    `success_height` above where the episode started. A gripper commanded fully
    open drops the bowl back to the table. The first object of interest is a
    fixture (no joint), as a LIBERO drawer or stove would be.
    """

    def __init__(self, success_height=0.5, h=8, w=8, settle_drop=0.0):
        self.success_height = success_height
        self.settle_drop = settle_drop     # m the bowl falls in each of the first 3 steps after a reset
        self.steps_taken = 0
        self.h, self.w = h, w
        self.sim = _Sim()
        self.unwrapped = self
        self._env = self
        self.env = self
        self.obj_of_interest = ["wooden_cabinet_1", "bowl_1", "plate_1"]
        self.objects_dict = {"bowl_1": _Obj(["bowl_1_joint0"]), "plate_1": _Obj([])}
        self.state = np.zeros(18)
        self.set_states = 0
        self.actions = []

    # --- the OffScreenRenderEnv side
    def get_sim_state(self):
        return self.state.copy()

    def set_init_state(self, state):
        self.state = np.array(state, dtype=np.float64)
        self.set_states += 1
        return {"raw": True}

    def check_success(self):
        return bool(self.state[1 + 4] - Z0 >= self.success_height - 1e-9)

    def _process_observation(self, raw):
        assert raw == {"raw": True}
        return self._obs()

    # --- the gym side
    def _obs(self):
        h = hashlib.sha256(np.ascontiguousarray(self.state[1:10]).tobytes())  # the frame shows qpos, not time
        rng = np.random.default_rng(int.from_bytes(h.digest()[:8], "little"))
        frame = rng.integers(0, 255, (self.h, self.w, 3), dtype=np.uint8)
        return {"video.image": frame, "video.wrist_image": frame[::-1].copy(),
                "state.x": [0.1], "state.y": [0.2], "state.z": [0.3], "state.roll": [0.0], "state.pitch": [0.0],
                "state.yaw": [0.0], "state.gripper": np.array([0.02, -0.02]),
                ll.LANGUAGE_KEY: "the env's own task text"}

    def reset(self, seed=None, options=None):
        rng = np.random.default_rng(seed)
        self.state = np.zeros(18)
        self.state[1:3] = rng.random(2)                       # arm
        self.state[3:10] = [0.1, 0.2, Z0, 1.0, 0.0, 0.0, 0.0]  # bowl
        self.actions = []
        self.steps_taken = 0
        return self._obs(), {"success": False}

    def step(self, action):
        self.actions.append(action)
        self.state[0] += 0.05
        self.state[1] += 0.001                                # the arm always moves a little
        self.steps_taken += 1
        if self.steps_taken <= 3:
            self.state[5] -= self.settle_drop                 # the reset left it above its support
        if float(np.asarray(action["action.gripper"]).reshape(-1)[0]) >= 1.0:
            self.state[5] = Z0                                # dropped
            self.state[12 + 2] = 0.0
        elif float(np.asarray(action["action.x"]).reshape(-1)[0]) > 0.5:
            self.state[5] += LIFT
            self.state[12 + 2] = 1.0                          # bowl z velocity
        return self._obs(), 0.0, False, False, {"success": self.check_success()}

    def bowl_height(self):
        return float(self.state[5] - Z0)

    def close(self):
        pass


class ScriptedClient:
    """action.x = 1 while the instruction is productive, else 0; gripper closed (0). Records the texts."""

    def __init__(self):
        self.instructions = []

    def get_action(self, observation, options=None):
        text = observation["language"][ll.LANGUAGE_KEY][0][0]
        self.instructions.append(text)
        action = {k: np.zeros((1, HORIZON, 1), np.float32) for k in ACTION_KEYS}
        action["x"][:] = 1.0 if productive(text) else 0.0
        return action, {}

    def reset(self, options=None):
        return {}


class FakeJudge:
    """Scripted reasoner: `verdicts` are replies consumed in order (the last one repeats);
    `plans` likewise for re-plans. A reply is the raw text the model would have produced."""

    def __init__(self, verdicts=('{"achieved": false, "remaining": "put the bowl on the plate"}',),
                 plans=(json.dumps(REPLAN),), honest=False):
        self.verdicts, self.plans, self.honest = list(verdicts), list(plans), honest
        self.judge_calls, self.plan_calls = [], []

    def judge(self, frame, goal):
        assert frame.dtype == np.uint8 and frame.ndim == 3, frame.shape
        reply = self.verdicts[min(len(self.judge_calls), len(self.verdicts) - 1)]
        self.judge_calls.append((ll.frame_sha256(frame), goal))
        return {**sp.verdict_reply(reply, goal), "latency_ms": 10.0}

    def plan(self, frame, instruction):
        reply = self.plans[min(len(self.plan_calls), len(self.plans) - 1)]
        self.plan_calls.append((ll.frame_sha256(frame), instruction))
        return {**sp.judge_reply(reply, instruction), "latency_ms": 100.0}


def episode(arm, env=None, client=None, judge=None, subgoals=PLAN, max_steps=96, **kw):
    """One recovery-arm episode on the fakes, the way recover_libero.run_phase runs it."""
    env, client = env or FakeScene(), client or ScriptedClient()
    arm_kw = dict(steps_per_subgoal=16, judge_every=2, inject_move_threshold=0.07, inject_settle_steps=0)
    arm_kw.update(kw)
    feed, hooks = rl.build_arm(arm, instruction=INSTRUCTION, subgoals=subgoals, max_steps=max_steps,
                               n_action_steps=8, judge=judge, **arm_kw)
    rec = ll.run_episode(env, client, mode=rl.ARM_SPEC[arm]["feed"], instruction=INSTRUCTION, subgoals=subgoals,
                         seed=7, max_steps=max_steps, n_action_steps=8, action_keys=ACTION_KEYS,
                         state_keys=STATE_KEYS, video_keys=VIDEO_KEYS, action_horizon=HORIZON,
                         feed=feed, hooks=hooks)
    return rec, env, client


# --------------------------------------------------------------------------- #
@unittest.skipUnless(np is not None, "numpy not available on this host")
class InjectorTest(unittest.TestCase):
    def test_target_is_the_first_object_of_interest_with_a_free_joint(self):
        env = FakeScene()
        env.reset(seed=1)
        t = rl.target_object(env)
        self.assertEqual(t, {"name": "bowl_1", "joint": "bowl_1_joint0", "qpos": [2, 9], "qvel": [2, 8]})
        self.assertEqual(rl.target_object(env, "bowl_1")["name"], "bowl_1")
        with self.assertRaises(RuntimeError):
            rl.target_object(env, "plate_1")          # no joint: cannot be teleported
        env.objects_dict = {}
        with self.assertRaises(RuntimeError):
            rl.target_object(env)
        with self.assertRaises(RuntimeError):
            rl.target_object(tl.FakeEnv())            # a simulator without task objects

    def test_teleport_moves_only_the_object_and_rerenders(self):
        env = FakeScene()
        obs0, _ = env.reset(seed=1)
        t = rl.target_object(env)
        start = rl.object_pose(env, t)
        self.assertEqual(start.tolist(), [0.1, 0.2, Z0, 1.0, 0.0, 0.0, 0.0])
        for _ in range(5):
            env.step({"action.x": np.array([1.0]), "action.gripper": np.array([0.0])})
        before = env.get_sim_state()
        self.assertAlmostEqual(rl.object_pose(env, t)[2], Z0 + 5 * LIFT)
        self.assertEqual(before[12 + 2], 1.0)
        obs = rl.teleport_object(env, t, start)
        after = env.get_sim_state()
        self.assertTrue(np.array_equal(rl.object_pose(env, t), start))
        self.assertEqual(after[0], before[0])                        # time untouched
        self.assertTrue(np.array_equal(after[1:3], before[1:3]))     # arm qpos untouched
        self.assertTrue(np.array_equal(after[10:12], before[10:12]))  # arm qvel untouched
        self.assertTrue(np.all(after[12:18] == 0.0))                 # the object's velocity is zeroed
        self.assertEqual(ll.frame_sha256(obs["video.image"]), ll.frame_sha256(env._obs()["video.image"]))
        self.assertNotEqual(ll.frame_sha256(obs["video.image"]), ll.frame_sha256(obs0["video.image"]))  # arm moved

    def test_move_trigger_fires_once_when_the_object_has_moved_and_logs_the_poses(self):
        rec, env, _ = episode("flat_failure")
        inj = rec["injection"]
        self.assertTrue(rec["injected"])
        self.assertEqual((inj["kind"], inj["trigger"], inj["target"], inj["joint"]),
                         ("teleport", "move", "bowl_1", "bowl_1_joint0"))
        self.assertEqual(inj["step"], 4)                              # 4 x 0.02 m >= the 0.07 m threshold
        self.assertEqual(inj["initial_pose"], [0.1, 0.2, Z0, 1.0, 0.0, 0.0, 0.0])
        self.assertEqual(inj["pose_before"], [0.1, 0.2, round(Z0 + 4 * LIFT, 6), 1.0, 0.0, 0.0, 0.0])
        self.assertEqual(inj["pose_after"], inj["initial_pose"])
        self.assertEqual((inj["displacement_before_m"], inj["displacement_after_m"]), (0.08, 0.0))
        self.assertEqual(env.set_states, 1)                           # injected exactly once
        # the policy alone lifts it again: 25 productive steps after the failure
        self.assertTrue(rec["success"])
        self.assertTrue(rec["recovered"])
        self.assertEqual(rec["success_step"], 4 + 25)
        self.assertEqual((rec["arm"], rec["mode"], rec["feed"]), ("flat_failure", "flat_failure", "flat"))
        self.assertEqual(rec["judge"]["enabled"], False)
        self.assertEqual((rec["n_replans"], rec["replans"]), (0, []))

    def test_the_policy_sees_the_frame_after_the_teleport(self):
        class Rec:
            def __init__(self):
                self.frames = []

            def add(self, obs, caption):
                self.frames.append(ll.frame_sha256(obs["video.image"]))

        env, client = FakeScene(), ScriptedClient()
        feed, hooks = rl.build_arm("flat_failure", instruction=INSTRUCTION, subgoals=None, max_steps=16,
                                   n_action_steps=8, inject_move_threshold=0.07, inject_settle_steps=0)
        recorder = Rec()
        rec = ll.run_episode(env, client, mode="flat", instruction=INSTRUCTION, subgoals=None, seed=7, max_steps=16,
                             n_action_steps=8, action_keys=ACTION_KEYS, state_keys=STATE_KEYS, video_keys=VIDEO_KEYS,
                             action_horizon=HORIZON, feed=feed, hooks=hooks, recorder=recorder)
        self.assertEqual(rec["injection"]["step"], 4)
        # frame 4 (acted on at step index 4) is the re-rendered one: the bowl back at its start height
        probe = FakeScene()
        probe.reset(seed=7)
        probe.state[1] += 4 * 0.001
        self.assertEqual(recorder.frames[4], ll.frame_sha256(probe._obs()["video.image"]))
        self.assertEqual(len(recorder.frames), rec["steps"])

    def test_step_trigger_fires_at_the_step_whatever_the_object_did(self):
        rec, env, _ = episode("subgoal_failure", inject_trigger="step", inject_step=8)
        inj = rec["injection"]
        self.assertEqual((inj["trigger"], inj["step"], inj["at_step"]), ("step", 8, 8))
        self.assertEqual(inj["displacement_before_m"], 0.0)           # 'reach' moved nothing in 8 steps
        self.assertEqual(inj["pose_before"], inj["pose_after"])
        self.assertIsNone(inj["move_threshold_m"])

    def test_a_trigger_that_never_fires_is_not_an_injection_and_not_a_recovery(self):
        rec, env, _ = episode("subgoal_failure", subgoals=["reach the bowl", "wait"], max_steps=32)
        self.assertFalse(rec["injected"])
        self.assertFalse(rec["recovered"])
        inj = rec["injection"]
        self.assertFalse(inj["injected"])
        self.assertIn("never moved", inj["not_injected_because"])
        self.assertEqual(inj["max_displacement_before_m"], 0.0)
        self.assertNotIn("step", inj)
        self.assertEqual(env.set_states, 0)
        rec, _, _ = episode("flat_failure", inject_trigger="step", inject_step=500, max_steps=16)
        self.assertIn("before step 500", rec["injection"]["not_injected_because"])

    def test_success_before_the_trigger_leaves_the_episode_alone(self):
        env = FakeScene(success_height=0.04)                         # solved after 2 steps, before 0.07 m
        rec, env, _ = episode("flat_failure", env=env)
        self.assertTrue(rec["success"])
        self.assertEqual(rec["success_step"], 2)
        self.assertFalse(rec["injected"])
        self.assertFalse(rec["recovered"])                            # a success without a failure is no recovery

    def test_gripper_open_forces_the_action_for_k_steps_and_logs_where_the_object_ends(self):
        rec, env, _ = episode("flat_failure", inject_kind="gripper_open", inject_open_steps=6)
        inj = rec["injection"]
        self.assertEqual((inj["kind"], inj["step"], inj["open_until_step"], inj["open_steps"]),
                         ("gripper_open", 4, 10, 6))
        grip = [float(a["action.gripper"][0]) for a in env.actions]
        self.assertEqual(grip[:12], [0.0] * 4 + [rl.GRIPPER_OPEN] * 6 + [0.0] * 2)
        self.assertEqual(env.actions[4]["action.gripper"].dtype, np.float32)
        self.assertEqual(env.set_states, 0)                           # nothing is teleported
        self.assertAlmostEqual(inj["pose_before"][2], Z0 + 4 * LIFT)
        self.assertEqual(inj["pose_after"][2], Z0)                    # dropped; read when the window closed
        self.assertEqual(inj["displacement_after_m"], 0.0)
        self.assertTrue(rec["recovered"])
        self.assertEqual(rec["success_step"], 10 + 25)

    def test_gripper_open_window_cut_by_the_episode_end_still_logs_the_pose(self):
        rec, _, _ = episode("flat_failure", inject_kind="gripper_open", inject_open_steps=50, max_steps=16)
        self.assertEqual(rec["steps"], 16)
        self.assertEqual(rec["injection"]["pose_after"][2], Z0)
        self.assertFalse(rec["success"])

    def test_drop_after_the_reset_is_not_a_failure_and_the_reference_is_the_rest_pose(self):
        # the bowl falls 3 x 0.03 m after the reset — more than the 0.07 m threshold — before any policy touched it
        rec, _, _ = episode("flat_failure", env=FakeScene(settle_drop=0.03), subgoals=None, max_steps=8,
                            client=type("Idle", (ScriptedClient,), {"get_action": lambda self, o, options=None: (
                                {k: np.zeros((1, HORIZON, 1), np.float32) for k in ACTION_KEYS}, {})})())
        self.assertEqual(rec["injection"]["step"], 3)                 # settle_steps 0: the drop IS read as the failure
        self.assertEqual(rec["injection"]["pose_after"][2], Z0)       # ... and the bowl is put back in the air
        # with a settle period the same drop is only the scene coming to rest
        rec, env, _ = episode("flat_failure", env=FakeScene(settle_drop=0.03), inject_settle_steps=8, max_steps=64)
        inj = rec["injection"]
        self.assertEqual(inj["settle_steps"], 8)
        self.assertEqual(inj["reset_pose"][2], Z0)
        # the rest pose is read at step 8: the 0.09 m drop and 8 lift steps away from the reset pose
        self.assertAlmostEqual(inj["initial_pose"][2], Z0 - 0.09 + 8 * LIFT)
        self.assertEqual(inj["settled_m"], 0.07)
        # the trigger counts from the rest pose read at step 8, not from the reset pose
        self.assertEqual(inj["step"], 8 + 4)
        self.assertEqual(inj["displacement_before_m"], 0.08)
        self.assertEqual(inj["pose_after"], inj["initial_pose"])
        self.assertEqual(env.set_states, 1)
        # an episode that ends inside the settle period has no failure and says why
        rec, _, _ = episode("flat_failure", env=FakeScene(settle_drop=0.03), inject_settle_steps=20, max_steps=16)
        self.assertFalse(rec["injected"])
        self.assertIn("inside the 20 settle steps", rec["injection"]["not_injected_because"])
        self.assertIsNone(rec["injection"]["initial_pose"])

    def test_bad_injector_arguments(self):
        for kw in (dict(kind="explode"), dict(trigger="soon"), dict(trigger="step"), dict(trigger="step", at_step=0),
                   dict(move_threshold=0.0), dict(open_steps=0), dict(settle_steps=-1),
                   dict(trigger="step", at_step=8), dict(trigger="step", at_step=8, settle_steps=9)):
            with self.assertRaises(ValueError, msg=kw):
                rl.FailureInjector(**kw)
        with self.assertRaises(ValueError):
            rl.build_arm("flat", instruction=INSTRUCTION, subgoals=None, max_steps=16, n_action_steps=8)
        with self.assertRaises(ValueError):                           # a judge arm without a judge
            rl.build_arm("judge_replan", instruction=INSTRUCTION, subgoals=PLAN, max_steps=16, n_action_steps=8)


# --------------------------------------------------------------------------- #
class ReplanFeedTest(unittest.TestCase):
    def test_initial_plan_is_the_subgoal_arms_schedule(self):
        feed = rl.ReplanFeed("judge_replan", INSTRUCTION, PLAN, 96, 8)
        ref = sp.InstructionFeed("subgoal", INSTRUCTION, PLAN, 96, 8)
        for step in range(0, 96, 8):
            self.assertEqual(feed.at(step), ref.at(step))
        a, b = feed.record(), ref.record()
        for k in ("subgoals", "n_subgoals", "fallback_flat", "schedule", "subgoals_issued"):
            self.assertEqual(a[k], b[k], k)
        self.assertEqual([(s["step"], s["index"]) for s in a["switches"]],
                         [(s["step"], s["index"]) for s in b["switches"]])
        self.assertEqual(a["mode"], "judge_replan")
        self.assertEqual(len(a["plans"]), 1)

    def test_budget_ends_are_the_switch_steps_and_not_step_zero_or_the_open_ended_last(self):
        feed = rl.ReplanFeed("judge_replan", INSTRUCTION, PLAN, 96, 8)          # budget 32
        self.assertEqual([s for s in range(0, 96, 8) if feed.subgoal_budget_ended(s)], [32, 64])
        self.assertEqual([feed.on_last_subgoal(s) for s in (0, 63, 64, 95)], [False, False, True, True])

    def test_replan_is_a_fresh_schedule_over_the_steps_left(self):
        feed = rl.ReplanFeed("judge_replan", INSTRUCTION, PLAN, 96, 8)
        self.assertEqual(feed.at(0), (0, PLAN[0]))
        self.assertEqual(feed.at(32), (1, PLAN[1]))
        feed.replan(40, REPLAN)                                      # 56 steps left / 2 -> 24 each
        self.assertEqual(feed.at(40), (0, REPLAN[0]))
        self.assertEqual(feed.at(56), (0, REPLAN[0]))
        self.assertEqual(feed.at(64), (1, REPLAN[1]))
        self.assertEqual(feed.at(95), (1, REPLAN[1]))
        self.assertEqual([s for s in range(40, 96, 8) if feed.subgoal_budget_ended(s)], [64])
        rec = feed.record()
        self.assertEqual([(s["step"], s["plan"], s["index"]) for s in rec["switches"]],
                         [(0, 0, 0), (32, 0, 1), (40, 1, 0), (64, 1, 1)])
        self.assertEqual(rec["subgoals"], PLAN)                      # the record's `subgoals` stay the planned ones
        self.assertEqual(rec["plans"][1]["start_step"], 40)
        self.assertEqual(rec["plans"][1]["source"], "replan")
        self.assertEqual(rec["plans"][1]["schedule"]["budget_steps"], 24)
        self.assertEqual(rec["plans"][1]["schedule"]["max_steps"], 56)
        self.assertEqual(rec["subgoals_issued"], 4)
        self.assertEqual(feed.caption(1, REPLAN[1], 65), ["plan 1 subgoal 2/2  step 65/96", REPLAN[1]])

    def test_invalid_replan_is_the_flat_instruction_for_the_rest(self):
        feed = rl.ReplanFeed("judge_replan", INSTRUCTION, PLAN, 96, 8)
        feed.at(0)
        feed.replan(16, None)
        self.assertEqual(feed.at(16), (0, INSTRUCTION))
        self.assertEqual(feed.at(88), (0, INSTRUCTION))
        self.assertFalse(feed.subgoal_budget_ended(48))
        self.assertTrue(feed.on_last_subgoal(16))
        rec = feed.record()
        self.assertTrue(rec["plans"][1]["flat"])
        self.assertFalse(rec["fallback_flat"])                       # the INITIAL plan was valid
        self.assertEqual(rec["subgoals_issued"], 1)
        self.assertEqual(feed.caption(0, INSTRUCTION, 17), ["plan 1 flat  step 17/96", INSTRUCTION])

    def test_no_initial_plan_is_flagged_fallback_flat(self):
        feed = rl.ReplanFeed("judge_control", INSTRUCTION, None, 96, 8)
        self.assertTrue(feed.fallback_flat)
        self.assertEqual(feed.at(40), (0, INSTRUCTION))
        self.assertEqual((feed.record()["n_subgoals"], feed.record()["subgoals_issued"]), (0, 0))
        with self.assertRaises(ValueError):
            rl.ReplanFeed("judge_replan", INSTRUCTION, PLAN, 96, 0)


# --------------------------------------------------------------------------- #
@unittest.skipUnless(np is not None, "numpy not available on this host")
class JudgeReplanFlowTest(unittest.TestCase):
    """The scripted scene: budget 16 per subgoal — reach 0..15, lift 16..31, place 32..95. The lift
    moves the bowl 0.07 m by step 20, the failure puts it back; 12 lift steps remain of the 25 needed."""

    def test_flat_policy_alone_recovers(self):
        rec, _, client = episode("flat_failure")
        self.assertTrue(rec["recovered"])
        self.assertEqual(set(client.instructions), {INSTRUCTION})

    def test_blind_schedule_runs_on_past_the_failure_and_fails(self):
        rec, env, client = episode("subgoal_failure")
        self.assertEqual(rec["injection"]["step"], 20)
        self.assertFalse(rec["success"])
        self.assertFalse(rec["recovered"])
        self.assertEqual(rec["steps"], 96)
        self.assertEqual([s["step"] for s in rec["switches"]], [0, 16, 32])    # the fixed budget, untouched
        self.assertEqual(client.instructions[4:], [PLAN[2]] * 8)
        self.assertAlmostEqual(env.bowl_height(), 12 * LIFT)
        self.assertEqual((rec["judge"]["enabled"], rec["judge"]["n_calls"], rec["n_replans"]), (False, 0, 0))

    def test_judge_replans_after_the_failure_and_the_episode_recovers(self):
        judge = FakeJudge()
        rec, env, client = episode("judge_replan", judge=judge)
        self.assertEqual(rec["injection"]["step"], 20)
        self.assertTrue(rec["success"])
        self.assertTrue(rec["recovered"])
        # judge calls: chunk 2 (step 16, also a budget end, BEFORE the failure), chunk 4 (step 32), the end
        calls = rec["judge"]["calls"]
        self.assertEqual([(c["step"], c["reasons"], c["after_injection"]) for c in calls[:2]],
                         [(16, ["every_k_chunks", "subgoal_budget_end"], False),
                          (32, ["every_k_chunks", "subgoal_budget_end"], True)])
        self.assertEqual(calls[-1]["reasons"], ["episode_end"])
        self.assertEqual({g for _, g in judge.judge_calls}, {INSTRUCTION})          # the judge is asked the TASK goal
        # exactly one re-plan, at the first not-achieved verdict after the failure, from the frame at step 32
        self.assertEqual(rec["n_replans"], 1)
        rp = rec["replans"][0]
        self.assertEqual((rp["step"], rp["steps_after_injection"], rp["verdict_index"], rp["valid"]), (32, 12, 1, True))
        self.assertEqual(rp["subgoals"], REPLAN)
        self.assertEqual(rp["judge_remaining"], "put the bowl on the plate")
        self.assertEqual(len(judge.plan_calls), 1)
        self.assertEqual(judge.plan_calls[0], (judge.judge_calls[1][0], INSTRUCTION))  # same frame the judge saw
        # the policy was told the new plan from step 32 on: 'lift ... again' is productive
        self.assertEqual(client.instructions[:4], [PLAN[0], PLAN[0], PLAN[1], PLAN[1]])
        self.assertEqual(client.instructions[4], REPLAN[0])
        self.assertEqual([(s["step"], s["plan"], s["index"]) for s in rec["switches"]],
                         [(0, 0, 0), (16, 0, 1), (32, 1, 0)])
        self.assertEqual(rec["success_step"], 32 + 13)               # 12 lifts kept + 13 more = 25
        self.assertEqual(rec["plans"][1]["start_step"], 32)
        self.assertEqual(rec["subgoals"], PLAN)

    def test_not_achieved_before_the_failure_does_not_replan(self):
        judge = FakeJudge()
        rec, _, _ = episode("judge_replan", judge=judge, inject_trigger="step", inject_step=90)
        calls = rec["judge"]["calls"]
        self.assertTrue(all(not c["achieved"] for c in calls))
        self.assertTrue(all(not c["after_injection"] for c in calls if c["step"] < 90))
        self.assertEqual(rec["n_replans"], 0)                        # the last chunk starts at 88, before step 90
        self.assertEqual(judge.plan_calls, [])

    def test_control_arm_judges_but_never_injects_or_replans(self):
        judge = FakeJudge()
        rec, env, client = episode("judge_control", judge=judge)
        ref, _, ref_client = episode("subgoal_failure", inject_trigger="step", inject_step=500)  # same schedule, no failure
        self.assertIsNone(rec["injection"])
        self.assertFalse(rec["injected"])
        self.assertEqual(env.set_states, 0)
        self.assertEqual(rec["n_replans"], 0)
        self.assertEqual(client.instructions, ref_client.instructions)   # the judge changed nothing the policy was told
        self.assertEqual((rec["success"], rec["success_step"]), (ref["success"], ref["success_step"]))
        self.assertGreater(rec["judge"]["n_calls"], 0)
        self.assertFalse(rec["recovered"])

    def test_invalid_verdict_is_counted_and_never_acted_on(self):
        judge = FakeJudge(verdicts=["", "the bowl is not on the plate", '{"achieved": "maybe"}'])
        rec, _, _ = episode("judge_replan", judge=judge)
        j = rec["judge"]
        self.assertEqual(j["n_invalid"], j["n_calls"])
        self.assertEqual((j["n_achieved"], j["n_not_achieved"], j["n_agree"]), (0, 0, 0))
        self.assertTrue(all(c["achieved"] is None and c["agrees"] is None for c in j["calls"]))
        self.assertEqual(j["calls"][0]["checks"][0], {"name": "valid_json", "ok": False, "detail": "empty reply"})
        self.assertEqual(rec["n_replans"], 0)
        self.assertEqual(judge.plan_calls, [])
        self.assertFalse(rec["success"])                             # so the blind schedule's outcome stands

    def test_achieved_verdict_after_the_failure_does_not_replan_and_disagrees_with_the_env(self):
        judge = FakeJudge(verdicts=['{"achieved": true, "remaining": ""}'])
        rec, _, _ = episode("judge_replan", judge=judge)
        self.assertEqual(rec["n_replans"], 0)
        self.assertFalse(rec["success"])                             # the judge never ends or scores an episode
        j = rec["judge"]
        self.assertEqual((j["n_achieved"], j["n_agree"]), (j["n_calls"], 0))
        self.assertTrue(all(c["agrees"] is False and c["info_success"] is False for c in j["calls"]))

    def test_invalid_replan_falls_back_to_the_flat_instruction(self):
        judge = FakeJudge(plans=["I cannot see the bowl."])
        rec, _, client = episode("judge_replan", judge=judge)
        rp = rec["replans"][0]
        self.assertEqual((rp["valid"], rp["fallback_flat"], rp["subgoals"]), (False, True, []))
        self.assertEqual(rp["checks"][0]["name"], "valid_json")
        self.assertEqual(client.instructions[4], INSTRUCTION)
        self.assertTrue(rec["plans"][1]["flat"])
        self.assertTrue(rec["recovered"])                            # the flat instruction is productive here

    def test_max_replans_zero_and_two(self):
        rec, _, _ = episode("judge_replan", judge=FakeJudge(), max_replans=0)
        self.assertEqual(rec["n_replans"], 0)
        self.assertFalse(rec["success"])
        # two allowed: the second only once the first re-plan is on its last subgoal
        stuck = json.dumps(["reach the bowl once more", "hold still", "wait"])
        judge = FakeJudge(plans=[stuck, json.dumps(REPLAN)])
        rec, _, _ = episode("judge_replan", judge=judge, max_replans=2)
        self.assertEqual(rec["n_replans"], 2)
        first, second = rec["replans"]
        self.assertEqual(first["step"], 32)                          # budget 16 again: 32, 48, then the last from 64
        self.assertEqual(second["step"], 64)
        self.assertEqual([c["step"] for c in rec["judge"]["calls"] if c["step"] in (48, 64)], [48, 64])
        self.assertTrue(rec["recovered"])
        judge = FakeJudge(plans=[stuck, json.dumps(REPLAN)])
        rec, _, _ = episode("judge_replan", judge=judge, max_replans=1)
        self.assertEqual(rec["n_replans"], 1)
        self.assertFalse(rec["success"])

    def test_judge_every_zero_asks_only_at_budget_ends_and_the_end(self):
        rec, _, _ = episode("judge_control", judge=FakeJudge(), judge_every=0, max_steps=64)
        self.assertEqual([(c["step"], c["reasons"]) for c in rec["judge"]["calls"]],
                         [(16, ["subgoal_budget_end"]), (32, ["subgoal_budget_end"]), (64, ["episode_end"])])

    def test_final_verdict_is_compared_with_the_episodes_success(self):
        honest = ['{"achieved": false, "remaining": "lift"}'] * 2 + ['{"achieved": true, "remaining": ""}']
        rec, _, _ = episode("judge_replan", judge=FakeJudge(verdicts=honest))
        final = rec["judge"]["final"]
        self.assertTrue(rec["success"])
        self.assertEqual((final["reasons"], final["achieved"], final["info_success"], final["agrees"]),
                         (["episode_end"], True, True, True))
        self.assertEqual(final["step"], rec["steps"])
        self.assertEqual(rec["judge"]["n_agree"], rec["judge"]["n_calls"])
        self.assertEqual(final["latency_ms"], 10.0)

    def test_arms_share_the_restored_start_and_report_the_match(self):
        env = FakeScene()
        obs, _ = env.reset(seed=7)
        planned = ll.frame_sha256(obs["video.image"])
        shas = set()
        for arm in rl.ARMS:
            feed, hooks = rl.build_arm(arm, instruction=INSTRUCTION, subgoals=PLAN, max_steps=16, n_action_steps=8,
                                       judge=FakeJudge())
            rec = ll.run_episode(env, ScriptedClient(), mode=rl.ARM_SPEC[arm]["feed"], instruction=INSTRUCTION,
                                 subgoals=PLAN, seed=7, max_steps=16, n_action_steps=8, action_keys=ACTION_KEYS,
                                 state_keys=STATE_KEYS, video_keys=VIDEO_KEYS, action_horizon=HORIZON,
                                 planned_frame_sha256=planned, feed=feed, hooks=hooks)
            self.assertTrue(rec["start_frame_match"], arm)
            shas.add(rec["start_frame_sha256"])
        self.assertEqual(shas, {planned})

    def test_reasoner_judge_adapter_and_verdict_reply(self):
        class Planner:
            def __init__(self):
                self.seen = []

            def judge(self, image, goal, max_new_tokens):
                self.seen.append(("judge", type(image).__name__, image.size, goal, max_new_tokens))
                return sp.verdict_reply('{"achieved": false, "remaining": "grasp the bowl"}', goal)

            def plan(self, image, instruction):
                self.seen.append(("plan", type(image).__name__, image.size, instruction))
                return sp.judge_reply(json.dumps(REPLAN), instruction)

        try:
            import PIL  # noqa: F401
        except ImportError:
            self.skipTest("Pillow not available on this host")
        planner = Planner()
        judge = rl.ReasonerJudge(planner, 64)
        frame = np.zeros((8, 12, 3), np.uint8)
        v = judge.judge(frame, INSTRUCTION)
        self.assertEqual((v["valid"], v["achieved"], v["remaining"], v["goal"]),
                         (True, False, "grasp the bowl", INSTRUCTION))
        self.assertEqual([c["name"] for c in v["checks"]], ["valid_json", "achieved_is_boolean", "remaining_is_text"])
        self.assertEqual(judge.plan(frame, INSTRUCTION)["subgoals"], REPLAN)
        self.assertEqual(planner.seen, [("judge", "Image", (12, 8), INSTRUCTION, 64),
                                        ("plan", "Image", (12, 8), INSTRUCTION)])
        bad = sp.verdict_reply("no idea", INSTRUCTION)
        self.assertEqual((bad["valid"], bad["achieved"], bad["remaining"]), (False, None, ""))

    def test_planner_judge_uses_the_judge_prompt_and_budget(self):
        seen = {}

        class P(sp.Planner):
            def __init__(self):  # no model
                self.max_new_tokens = 512

            def _generate(self, messages, image, max_new_tokens):
                seen.update(messages=messages, max_new_tokens=max_new_tokens)
                return {"raw_reply": '{"achieved": true}', "latency_ms": 5.0, "new_tokens": 6, "prompt_tokens": 300,
                        "truncated": False}

        out = P().judge(object(), INSTRUCTION)
        self.assertEqual(seen["max_new_tokens"], sp.JUDGE_MAX_NEW_TOKENS)
        self.assertIn(f"Goal: {INSTRUCTION}", seen["messages"][1]["content"][1]["text"])
        self.assertEqual((out["valid"], out["achieved"], out["latency_ms"], out["raw_reply"]),
                         (True, True, 5.0, '{"achieved": true}'))
        plan = P().plan(object(), INSTRUCTION)                       # the plan path still goes through its own checks
        self.assertEqual(seen["max_new_tokens"], 512)
        self.assertFalse(plan["valid"])
        self.assertEqual(plan["latency_ms"], 5.0)


# --------------------------------------------------------------------------- #
def verdict(achieved, info_success, valid=True, reasons=("every_k_chunks",), lat=20.0):
    return {"step": 8, "reasons": list(reasons), "valid": valid, "achieved": achieved if valid else None,
            "remaining": "", "info_success": info_success,
            "agrees": (achieved == info_success) if valid else None, "after_injection": False, "latency_ms": lat}


def rec(task_id, seed, arm, success, *, injected=None, inj_step=40, verdicts=(), replans=(), match=True, sha="s",
        fallback=False, steps=100):
    spec = rl.ARM_SPEC[arm]
    injected = spec["inject"] if injected is None else injected
    injection = None
    if spec["inject"]:
        injection = {"injected": injected, **({"step": inj_step} if injected else {})}
    verdicts = list(verdicts)
    valid = [v for v in verdicts if v["valid"]]
    return {"arm": arm, "mode": arm, "task_id": task_id, "task_name": f"t{task_id}", "instruction": INSTRUCTION,
            "seed": seed, "success": success, "steps": steps, "injected": injected, "injection": injection,
            "recovered": success and injected, "fallback_flat": fallback,
            "judge": {"enabled": spec["judge"], "n_calls": len(verdicts), "n_invalid": len(verdicts) - len(valid),
                      "calls": verdicts, "final": verdicts[-1] if verdicts else None},
            "replans": list(replans), "n_replans": len(replans), "policy_latency_ms": 150.0,
            "start_frame_match": match, "start_frame_sha256": sha, "start_state_restored": True,
            "plan_key": ll.plan_key(task_id, seed)}


REPLAN_REC = {"step": 64, "steps_after_injection": 24, "valid": True, "fallback_flat": False, "latency_ms": 900.0}


def sample_episodes():
    """4 (task, seed) pairs x 4 arms."""
    eps = []
    # flat_failure: 4 episodes, 3 injected, 2 of those recover; the uninjected one fails
    eps += [rec(0, 7, "flat_failure", True), rec(0, 8, "flat_failure", True), rec(1, 1007, "flat_failure", False),
            rec(1, 1008, "flat_failure", False, injected=False)]
    # subgoal_failure: 4 injected, 1 recovers
    eps += [rec(0, 7, "subgoal_failure", True), rec(0, 8, "subgoal_failure", False),
            rec(1, 1007, "subgoal_failure", False), rec(1, 1008, "subgoal_failure", False, match=False, sha="x")]
    # judge_replan: 4 injected, 3 recover, 3 re-plans (one invalid -> flat), verdicts incl. one invalid
    end_ok = verdict(True, True, reasons=("episode_end",))
    end_miss = verdict(False, True, reasons=("episode_end",))
    end_fail = verdict(False, False, reasons=("episode_end",))
    mid = verdict(False, False)
    eps += [rec(0, 7, "judge_replan", True, verdicts=[mid, end_ok], replans=[REPLAN_REC]),
            rec(0, 8, "judge_replan", True, verdicts=[mid, end_miss], replans=[REPLAN_REC]),
            rec(1, 1007, "judge_replan", True, verdicts=[verdict(None, False, valid=False), end_ok],
                replans=[{**REPLAN_REC, "valid": False, "fallback_flat": True, "steps_after_injection": 12}]),
            rec(1, 1008, "judge_replan", False, verdicts=[verdict(True, False), end_fail])]
    # judge_control: no failure; 2 succeed
    eps += [rec(0, 7, "judge_control", True, verdicts=[mid, end_ok]),
            rec(0, 8, "judge_control", True, verdicts=[mid, end_ok]),
            rec(1, 1007, "judge_control", False, verdicts=[mid, end_fail]),
            rec(1, 1008, "judge_control", False, verdicts=[mid, verdict(True, False, reasons=("episode_end",))])]
    return eps


class SummaryTest(unittest.TestCase):
    def setUp(self):
        self.s = rl.summarize(sample_episodes(), {"plans": {"a": {"latency_ms": 1000.0}, "b": {"latency_ms": 1200.0}}})

    def test_per_arm_success_and_recovery_rates(self):
        s = self.s
        self.assertTrue(s["recovery"])
        self.assertEqual(s["arms"], list(rl.ARMS))
        self.assertEqual(s["episodes"], 16)
        flat = s["per_arm"]["flat_failure"]
        self.assertEqual((flat["episodes"], flat["n_success"], flat["success_rate"]), (4, 2, 0.5))
        # recovery = successes AFTER an injection / injected episodes: the uninjected failure is not in it
        self.assertEqual((flat["injected"], flat["not_injected"], flat["recovered"]), (3, 1, 2))
        self.assertAlmostEqual(flat["recovery_rate"], 2 / 3)
        self.assertEqual(flat["mean_injection_step"], 40.0)
        sub = s["per_arm"]["subgoal_failure"]
        self.assertEqual((sub["injected"], sub["recovered"], sub["recovery_rate"]), (4, 1, 0.25))
        jr = s["per_arm"]["judge_replan"]
        self.assertEqual((jr["n_success"], jr["recovery_rate"]), (3, 0.75))
        ctl = s["per_arm"]["judge_control"]
        self.assertEqual((ctl["success_rate"], ctl["injected"], ctl["not_injected"]), (0.5, 0, None))
        self.assertIsNone(ctl["recovery_rate"])                      # nothing was injected: no rate, not 0
        self.assertEqual(ctl["success_without_injection"], 2)
        self.assertNotIn("judge", flat)
        self.assertNotIn("judge", sub)

    def test_recovery_is_paired_against_flat_failure(self):
        p = self.s["paired"]
        self.assertEqual(sorted(p), ["judge_control_vs_flat_failure", "judge_replan_vs_flat_failure",
                                     "judge_replan_vs_subgoal_failure", "subgoal_failure_vs_flat_failure"])
        jr = p["judge_replan_vs_flat_failure"]
        # 4 pairs, 3 with BOTH arms injected (1008's flat arm was not): judge 3/3 vs flat 2/3
        self.assertEqual((jr["pairs"], jr["both_injected"], jr["recovered"], jr["recovered_other"]), (4, 3, 3, 2))
        self.assertEqual((jr["recovery_wins"], jr["recovery_losses"]), (1, 0))
        self.assertEqual((jr["recovery_rate"], round(jr["recovery_rate_other"], 4)), (1.0, 0.6667))
        self.assertEqual((jr["wins"], jr["losses"]), (1, 0))
        sub = p["subgoal_failure_vs_flat_failure"]
        self.assertEqual((sub["both_injected"], sub["recovered"], sub["recovery_wins"], sub["recovery_losses"]),
                         (3, 1, 0, 1))
        self.assertEqual(sub["same_start_frame"], 3)                 # 1008's subgoal arm started elsewhere
        ab = p["judge_replan_vs_subgoal_failure"]
        self.assertEqual((ab["both_injected"], ab["recovered"], ab["recovered_other"], ab["recovery_wins"]),
                         (4, 3, 1, 2))
        self.assertEqual(p["judge_control_vs_flat_failure"]["both_injected"], 0)
        self.assertIsNone(p["judge_control_vs_flat_failure"]["recovery_rate"])

    def test_verdicts_replans_and_agreement_with_info_success(self):
        s = self.s
        jr = s["per_arm"]["judge_replan"]
        self.assertEqual((jr["n_replans"], jr["episodes_replanned"], jr["replans_valid"], jr["replans_fallback_flat"]),
                         (3, 3, 2, 1))
        self.assertEqual(jr["mean_replan_delay_steps"], 20.0)
        j = jr["judge"]
        self.assertEqual((j["calls"], j["valid"], j["invalid"], j["achieved"], j["not_achieved"]), (8, 7, 1, 3, 4))
        self.assertEqual((j["agree"], round(j["agreement"], 4)), (5, round(5 / 7, 4)))
        self.assertEqual((j["final"]["calls"], j["final"]["agree"]), (4, 3))
        self.assertEqual((j["judge_achieved_info_fail"], j["judge_not_achieved_info_success"]), (1, 1))
        self.assertEqual(j["latency_ms"], 20.0)
        top = s["judge"]
        self.assertEqual((top["calls"], top["valid"], top["invalid"], top["agree"]), (16, 15, 1, 12))
        self.assertEqual(s["judge_agreement_with_info_success"], 12 / 15)
        self.assertEqual((top["final"]["calls"], top["final"]["agree"]), (8, 6))
        # with failure = judge_replan's episodes, without = judge_control's
        self.assertEqual((top["episodes_with_failure"]["valid"], top["episodes_with_failure"]["agree"]), (7, 5))
        self.assertEqual((top["episodes_without_failure"]["valid"], top["episodes_without_failure"]["agree"]), (8, 7))
        self.assertEqual((s["n_replans"], s["replan_latency_ms"], s["reasoner_latency_ms"]), (3, 900.0, 1100.0))
        self.assertEqual(s["per_arm"]["judge_control"]["n_replans"], 0)

    def test_start_frame_counts(self):
        s = self.s
        self.assertEqual(s["start_frame_mismatches"], 1)
        self.assertEqual(s["start_frame_mismatch_episodes"], ["task01_seed1008_subgoal_failure"])
        self.assertEqual((s["per_arm"]["subgoal_failure"]["start_frame_matches"],
                          s["per_arm"]["subgoal_failure"]["start_frame_mismatches"]), (3, 1))
        self.assertEqual(s["per_arm"]["judge_replan"]["start_frame_matches"], 4)
        self.assertEqual(s["start_state_restored"], 16)
        row = s["per_task"][1]
        self.assertEqual((row["task_id"], row["n_flat_failure"], row["success_judge_replan"],
                          row["injected_flat_failure"]), (1, 2, 1, 1))

    def test_tracking_table_is_flat_and_drops_what_was_not_measured(self):
        s = dict(self.s)
        s.update({"task_suite": "libero_spatial", "task_ids": [0, 1], "episodes_per_task": 2, "seed": 7,
                  "policy": "/p", "reasoner": {"model_dir": "/models/cosmos-reason2-2b"},
                  "judge_reasoner": {"device": "cpu"}, "judge_every": 4, "max_replans": 1, "n_action_steps": 8,
                  "mujoco_gl": "egl", "injection": {"kind": "teleport", "trigger": "move"}, "loop_seconds": 99.5,
                  "max_episode_steps": 300,
                  "vram": {"measured": True, "peak_allocated_gib": 5.951,
                           "policy": {"measured": True, "peak_allocated_gib": 5.951},
                           "reasoner": {"measured": True, "peak_allocated_gib": 4.02},
                           "judge": {"measured": False, "device": "cpu"}}})
        t = rl.tracking(s)
        m, p = t["metrics"], t["params"]
        self.assertTrue(all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in m.values()), m)
        self.assertEqual(m["success_rate_flat_failure"], 0.5)
        self.assertEqual(m["recovery_rate_flat_failure"], 0.6667)
        self.assertEqual(m["recovery_rate_judge_replan"], 0.75)
        self.assertNotIn("recovery_rate_judge_control", m)           # None: not logged as 0
        self.assertEqual(m["judge_agreement_with_info_success"], 0.8)
        self.assertEqual(m["judge_agreement_final"], 0.75)
        self.assertEqual((m["n_replans"], m["n_replans_judge_replan"], m["judge_calls"], m["judge_invalid"]),
                         (3, 3, 16, 1))
        self.assertEqual(m["paired_recovery_wins_judge_replan_vs_flat_failure"], 1)
        self.assertEqual((m["start_frame_mismatches"], m["start_frame_matches_subgoal_failure"]), (1, 3))
        self.assertEqual((m["vram_peak_gib"], m["vram_peak_gib_policy"], m["vram_peak_gib_reasoner"]),
                         (5.951, 5.951, 4.02))
        self.assertNotIn("vram_peak_gib_judge", m)
        self.assertEqual((p["injection"], p["judge_device"], p["arms"]),
                         ("teleport@move", "cpu", ",".join(rl.ARMS)))
        s["vram"] = {"measured": False}
        self.assertNotIn("vram_peak_gib", rl.tracking(s)["metrics"])

    def test_subset_of_arms_and_empty(self):
        s = rl.summarize([e for e in sample_episodes() if e["arm"] in ("flat_failure", "judge_replan")])
        self.assertEqual(s["arms"], ["flat_failure", "judge_replan"])
        self.assertEqual(sorted(s["paired"]), ["judge_replan_vs_flat_failure"])
        self.assertIsNone(s["judge"]["episodes_without_failure"]["agreement"])
        empty = rl.summarize([], arms=["flat_failure"])
        self.assertEqual((empty["episodes"], empty["per_arm"]["flat_failure"]["success_rate"]), (0, None))
        self.assertIsNone(empty["judge_agreement_with_info_success"])


# --------------------------------------------------------------------------- #
class CliTest(unittest.TestCase):
    def cli(self, *args):
        return subprocess.run([sys.executable, str(HERE / "recover_libero.py"), *args], capture_output=True,
                              text=True, timeout=60)

    def test_dry_run_needs_no_gpu_and_prints_the_arms_injection_judge_and_replan_rule(self):
        r = self.cli("--output", "/tmp/x", "--dry-run", "--episodes", "2", "--tasks", "0,3")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("DRY_RUN_OK", r.stdout)
        cfg = json.loads(r.stdout[:r.stdout.rindex("}") + 1])
        self.assertEqual(list(cfg["arms"]), list(rl.ARMS))
        self.assertEqual(cfg["arms"]["judge_control"], {"feed": "replan", "inject": False, "judge": True})
        self.assertEqual(cfg["episodes_total"], 2 * 2 * 4)
        self.assertNotIn("modes", cfg)
        self.assertEqual(cfg["injection"], {"kind": "teleport", "trigger": "move", "at_step": None,
                                            "move_threshold_m": 0.08, "open_steps": None, "settle_steps": 20})
        self.assertEqual((cfg["judge"]["every_chunks"], cfg["judge"]["device"], cfg["judge"]["max_new_tokens"]),
                         (4, "cpu", 96))
        self.assertEqual(cfg["replan"]["max_replans"], 1)
        self.assertEqual(cfg["baseline_arm"], "flat_failure")
        self.assertIn("start_state", cfg)

    def test_options_reach_the_config(self):
        r = self.cli("--output", "/tmp/x", "--dry-run", "--arms", "flat_failure,judge_replan", "--inject",
                     "gripper_open", "--inject-trigger", "step", "--inject-step", "40", "--inject-open-steps", "12",
                     "--judge-every", "2", "--max-replans", "2", "--judge-max-new-tokens", "64")
        self.assertEqual(r.returncode, 0, r.stderr)
        cfg = json.loads(r.stdout[:r.stdout.rindex("}") + 1])
        self.assertEqual(list(cfg["arms"]), ["flat_failure", "judge_replan"])
        self.assertEqual(cfg["injection"], {"kind": "gripper_open", "trigger": "step", "at_step": 40,
                                            "move_threshold_m": None, "open_steps": 12, "settle_steps": 20})
        self.assertEqual((cfg["judge"]["every_chunks"], cfg["judge"]["max_new_tokens"]), (2, 64))
        self.assertEqual(cfg["replan"]["max_replans"], 2)

    def test_judge_device_comes_from_the_environment(self):
        env = {**os.environ, "REASONER_JUDGE_DEVICE": "cuda"}
        r = subprocess.run([sys.executable, str(HERE / "recover_libero.py"), "--output", "/tmp/x", "--dry-run"],
                           capture_output=True, text=True, timeout=60, env=env)
        self.assertEqual(json.loads(r.stdout[:r.stdout.rindex("}") + 1])["judge"]["device"], "cuda")

    def test_bad_values(self):
        for args in (["--arms", "flat"], ["--arms", ""], ["--inject", "explode"], ["--inject-trigger", "step"],
                     ["--inject-trigger", "step", "--inject-step", "0"], ["--judge-every", "-1"],
                     ["--inject-trigger", "step", "--inject-step", "8"],          # inside the 20 settle steps
                     ["--inject-settle-steps", "-1"],
                     ["--inject-move-threshold", "0"], ["--max-replans", "-1"]):
            r = self.cli("--output", "/tmp/x", "--dry-run", *args)
            self.assertEqual(r.returncode, 2, (args, r.stdout, r.stderr))
            self.assertNotIn("DRY_RUN_OK", r.stdout)

    def test_refuses_plans_without_a_saved_start_state(self):
        class Args:
            arms, task_suite, max_episode_steps, no_video, video_dir = "flat_failure", "libero_spatial", None, True, None

        tmp = tempfile.mkdtemp(prefix="recover_")
        self.addCleanup(shutil.rmtree, tmp, True)
        groot = Path(tmp) / "groot"
        groot.mkdir()
        (groot / "policy_client.py").write_text("")
        old = ll.GROOT_DIR
        ll.GROOT_DIR = str(groot)
        self.addCleanup(setattr, ll, "GROOT_DIR", old)
        self.addCleanup(sys.modules.pop, "policy_client", None)
        err = io.StringIO()
        with self.assertRaises(SystemExit) as ctx, contextlib.redirect_stderr(err):
            rl.run_phase(Args(), None, [0], {"plans": {"task00_seed7": {"valid": True}}}, tmp)
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("REFUSED: 1/1 plans carry no saved start state", err.getvalue())


# --------------------------------------------------------------------------- #
FAKE_DOCKER = r"""#!/usr/bin/env bash
# What each docker invocation of the wrapper would do in --recover mode, without docker.
case " $* " in
    *" image inspect "*) exit 0 ;;
    *" container inspect "*) exit 1 ;;
    *" logs "*|*" rm -f "*) exit 0 ;;
    *"/opt/brainstack/serve_policy.py"*)
        printf '%s\n' "$@" > "$FAKE_SERVE_ARGV"; echo deadbeefcafe1234; exit 0 ;;
    *"recover_libero.py"*|*"loop_libero.py"*) ;;
    *) exit 0 ;;
esac
host_ckpt=""; out=""; phase=""; prev=""
for a in "$@"; do
    [[ "$prev" == -v && "$a" == *:/checkpoints ]] && host_ckpt="${a%:/checkpoints}"
    [[ "$prev" == --output ]] && out="$a"
    [[ "$prev" == --phase ]] && phase="$a"
    prev="$a"
done
host_out="$host_ckpt${out#/checkpoints}"
mkdir -p "$host_out"
case "$phase" in
    plan) printf '%s\n' "$@" > "$FAKE_PLAN_ARGV"; echo '{"plans": {}}' > "$host_out/plans.json"; echo PLAN_OK ;;
    run)
        printf '%s\n' "$@" > "$FAKE_RUN_ARGV"
        cp "$FAKE_SUMMARY" "$host_out/summary.json"
        [[ -n "${FAKE_STALE:-}" ]] && touch -d '2020-01-01' "$host_out/summary.json"
        echo RECOVER_OK ;;
esac
exit 0
"""


@unittest.skipUnless((HERE.parent / "scripts" / "reasoner_loop.sh").is_file(),
                     "needs the repo's scripts/ next to reasoner/ (host checkout)")
class WrapperTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="reasoner_recover_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        scripts = self.tmp / "scripts"
        scripts.mkdir()
        for s in ("reasoner_loop.sh", "groot_serve.sh"):
            shutil.copy(HERE.parent / "scripts" / s, scripts / s)
        tl._exe(scripts / "track.sh", tl.FAKE_TRACK)
        (self.tmp / "models").mkdir()
        (self.tmp / "models" / "manifest.yaml").write_text(tl.FAKE_MANIFEST)
        (self.tmp / "reasoner").mkdir()
        for f in ("loop_libero.py", "recover_libero.py", "subgoal_plan.py", "subgoals.py"):
            (self.tmp / "reasoner" / f).write_text("# copy\n")
        shim = self.tmp / "shim"
        shim.mkdir()
        tl._exe(shim / "docker", FAKE_DOCKER)
        tl._exe(shim / "timeout", tl.FAKE_TIMEOUT)
        self.ck = self.tmp / "checkpoints"
        for d in ("models/libero-assets", "models/cosmos-reason2-2b",
                  "groot/finetune/groot-n1.7-libero-20k/checkpoint-20000"):
            (self.ck / d).mkdir(parents=True)
        (self.ck / "models/cosmos-reason2-2b/config.json").write_text("{}")
        (self.ck / "groot/finetune/groot-n1.7-libero-20k/checkpoint-20000/config.json").write_text("{}")
        self.files = {k: self.tmp / f"{k}.txt" for k in ("plan", "run", "serve", "track")}
        self.summary = self.tmp / "fake_summary.json"
        self.write_summary()
        self.env = {**os.environ, "PATH": f"{shim}:{os.environ['PATH']}", "NAS_CHECKPOINTS": str(self.ck),
                    "FAKE_PLAN_ARGV": str(self.files["plan"]), "FAKE_RUN_ARGV": str(self.files["run"]),
                    "FAKE_SERVE_ARGV": str(self.files["serve"]), "FAKE_TRACK": str(self.files["track"]),
                    "FAKE_SUMMARY": str(self.summary)}
        for k in ("FAKE_STALE", "REASONER_JUDGE_DEVICE", "REASONER_LOOP_RUN_NAME", "REASONER_LOOP_OUTPUT",
                  "REASONER_LOOP_TIMEOUT"):
            self.env.pop(k, None)

    def write_summary(self, vram_measured=True, drop_arm=None):
        """A summary.json as recover_libero.run_phase writes it: summarize() + tracking()."""
        s = rl.summarize(sample_episodes())
        s.update({"task_suite": "libero_spatial", "task_ids": [0, 1], "episodes_per_task": 2, "seed": 7,
                  "policy": tl.POLICY, "reasoner": {"model_dir": "/models/cosmos-reason2-2b"},
                  "judge_reasoner": {"device": "cpu"}, "judge_every": 4, "max_replans": 1, "n_action_steps": 8,
                  "mujoco_gl": "egl", "injection": {"kind": "teleport", "trigger": "move"}, "loop_seconds": 99.5,
                  "max_episode_steps": 300,
                  "vram": {"measured": vram_measured, "peak_allocated_gib": 5.951 if vram_measured else None,
                           "policy": {"measured": vram_measured, "peak_allocated_gib": 5.951},
                           "reasoner": {"measured": True, "peak_allocated_gib": 4.02},
                           "judge": {"measured": False, "device": "cpu"}}})
        s["tracking"] = rl.tracking(s)
        if drop_arm:
            del s["tracking"]["metrics"][f"success_rate_{drop_arm}"]
        self.summary.write_text(json.dumps(s))

    def run_script(self, *args, **env):
        return subprocess.run(["bash", str(self.tmp / "scripts" / "reasoner_loop.sh"), *args], cwd=self.tmp,
                              env={**self.env, **env}, capture_output=True, text=True, timeout=120)

    def argv(self, which):
        p = self.files[which]
        return p.read_text().splitlines() if p.exists() else None

    flag = staticmethod(tl.WrapperTest.flag)

    def test_recover_runs_plan_serve_run_with_the_recovery_script_and_logs_the_run(self):
        r = self.run_script("--recover")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        plan, serve, run_ = self.argv("plan"), self.argv("serve"), self.argv("run")
        out = "/checkpoints/reasoner/recover/groot-n1.7-libero-20k/checkpoint-20000"
        for argv in (plan, run_):
            self.assertIn("/opt/brainstack-reasoner/recover_libero.py", argv)
            self.assertNotIn("/opt/brainstack-reasoner/loop_libero.py", argv)
            self.assertEqual(self.flag(argv, "--output"), out)
            self.assertIn(f"{self.tmp}/reasoner:/opt/brainstack-reasoner:ro", argv)
            self.assertIn("--gpus", argv)
        self.assertEqual(self.flag(plan, "--phase"), "plan")
        self.assertIn("--require-device", plan)
        self.assertNotIn("REASONER_JUDGE_DEVICE=cpu", plan)          # the plan phase stays on the GPU
        # run: the judge's device goes in as an env var (the docker shim refuses a --device token)
        self.assertEqual(self.flag(run_, "--phase"), "run")
        self.assertIn("REASONER_JUDGE_DEVICE=cpu", run_)
        self.assertNotIn("--device", run_)
        self.assertNotIn("--judge-device", run_)
        self.assertIn("--network", run_)
        self.assertEqual(self.flag(serve, "--name"), "brainstack-groot-serve-loop")
        t = self.argv("track")
        self.assertEqual(self.flag(t, "--run-name"), "reasoner-libero-recover")
        self.assertEqual(self.flag(t, "--phase"), "5")
        for m in ("--metric=success_rate_flat_failure=0.5", "--metric=recovery_rate_flat_failure=0.6667",
                  "--metric=recovery_rate_subgoal_failure=0.25", "--metric=recovery_rate_judge_replan=0.75",
                  "--metric=success_rate_judge_control=0.5", "--metric=judge_agreement_with_info_success=0.8",
                  "--metric=judge_agreement_final=0.75", "--metric=n_replans=3", "--metric=judge_calls=16",
                  "--metric=judge_invalid=1", "--metric=start_frame_mismatches=1",
                  "--metric=paired_recovery_wins_judge_replan_vs_flat_failure=1", "--metric=vram_peak_gib=5.951",
                  "--metric=injected_flat_failure=3", f"--param=policy={tl.POLICY}",
                  "--param=injection=teleport@move", "--param=judge_device=cpu", "--param=env=libero/libero_spatial"):
            self.assertIn(m, t, t)
        self.assertFalse([a for a in t if a.startswith("--metric=recovery_rate_judge_control")])
        self.assertIn("REASONER_RECOVER_OK", r.stdout)
        self.assertIn("flat_failure=0.5000 subgoal_failure=0.2500 judge_replan=0.7500 judge_control=0.5000", r.stdout)
        self.assertIn("start_frame_mismatches=1", r.stderr)          # warned, as the loop does
        self.assertTrue(list((self.tmp / "logs").glob("reasoner_recover_*.log")))

    def test_recovery_options_pass_through_and_judge_device_override(self):
        r = self.run_script("--recover", "--arms", "flat_failure,judge_replan", "--inject", "gripper_open",
                            "--inject-trigger", "step", "--inject-step", "40", "--inject-open-steps", "12",
                            "--inject-move-threshold", "0.1", "--inject-settle-steps", "10",
                            "--judge-every", "2", "--judge-max-new-tokens", "64",
                            "--max-replans", "2", "--episodes", "2", "--tasks", "0,3", "--output",
                            "/checkpoints/reasoner/recover/mine", "--run-name", "recover-quick",
                            REASONER_JUDGE_DEVICE="cuda")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        run_ = self.argv("run")
        for name, value in (("--arms", "flat_failure,judge_replan"), ("--inject", "gripper_open"),
                            ("--inject-trigger", "step"), ("--inject-step", "40"), ("--inject-open-steps", "12"),
                            ("--inject-move-threshold", "0.1"), ("--inject-settle-steps", "10"),
                            ("--judge-every", "2"),
                            ("--judge-max-new-tokens", "64"), ("--max-replans", "2"), ("--episodes", "2"),
                            ("--tasks", "0,3"), ("--output", "/checkpoints/reasoner/recover/mine")):
            self.assertEqual(self.flag(run_, name), value, name)
        self.assertIn("REASONER_JUDGE_DEVICE=cuda", run_)
        self.assertEqual(self.flag(self.argv("track"), "--run-name"), "recover-quick")
        self.assertEqual(self.run_script("--recover", REASONER_JUDGE_DEVICE="tpu").returncode, 2)

    def test_recovery_options_without_recover_are_refused_and_the_loop_is_unchanged(self):
        r = self.run_script("--judge-every", "2")
        self.assertEqual(r.returncode, 2)
        self.assertIn("--recover", r.stderr)
        self.assertIsNone(self.argv("plan"))
        r = self.run_script("--dry-run")                             # the plain loop still names its own script
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("/opt/brainstack-reasoner/loop_libero.py", r.stdout)
        self.assertIn("/checkpoints/reasoner/loop/groot-n1.7-libero-20k/checkpoint-20000", r.stdout)
        self.assertNotIn("REASONER_JUDGE_DEVICE", r.stdout)

    def test_dry_run_runs_nothing_and_shows_the_commands(self):
        r = self.run_script("--recover", "--dry-run")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("DRY_RUN_OK", r.stdout)
        self.assertIn("all preconditions met", r.stdout)
        self.assertIn("reasoner/recover_libero.py", r.stdout)
        self.assertIn("REASONER_JUDGE_DEVICE=cpu", r.stdout)
        self.assertIn("make reasoner.recover", r.stdout)
        self.assertIn("run:      reasoner-libero-recover (phase 5)", r.stdout)
        self.assertIsNone(self.argv("plan"))
        self.assertIsNone(self.argv("track"))

    def test_missing_recovery_script_is_a_precondition(self):
        (self.tmp / "reasoner" / "recover_libero.py").unlink()
        r = self.run_script("--recover")
        self.assertEqual(r.returncode, 2)
        self.assertIn("recover_libero.py", r.stderr)
        self.assertIsNone(self.argv("plan"))

    def test_stale_unmeasured_or_incomplete_summary_is_not_logged(self):
        r = self.run_script("--recover", FAKE_STALE="1")
        self.assertEqual(r.returncode, 1)
        self.assertIsNone(self.argv("track"))
        self.write_summary(vram_measured=False)
        r = self.run_script("--recover", "--overwrite")
        self.assertEqual(r.returncode, 1)
        self.assertIn("vram was not measured", r.stderr)
        self.write_summary(drop_arm="judge_replan")
        r = self.run_script("--recover", "--overwrite")
        self.assertEqual(r.returncode, 1)
        self.assertIn("success_rate_judge_replan", r.stderr)
        self.assertIsNone(self.argv("track"))


# --------------------------------------------------------------------------- #
@unittest.skipUnless(tl._in_groot_image(), "needs brainstack-groot with /models/libero-assets mounted")
class LiberoRecoveryIntegrationTest(unittest.TestCase):
    """The injector on a real libero_spatial env (osmesa), and the arms through the real ZMQ protocol."""

    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("MUJOCO_GL", "osmesa")
        os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
        sys.path.insert(0, ll.GROOT_DIR)
        import test_policy_client_offline as proto

        class RecordingStub(proto.StubPolicy):
            def __init__(self):
                super().__init__()
                self.texts = []

            def get_action(self, observation, options=None):
                self.texts.append(observation["language"][ll.LANGUAGE_KEY][0][0])
                return super().get_action(observation, options)

        cls.stub = RecordingStub()
        cls.server = proto.StubServer(cls.stub)
        cls.suite = ll.load_suite("libero_spatial")
        cls.task = cls.suite.get_task(0)
        cls.env = ll.make_env(cls.task)

    @classmethod
    def tearDownClass(cls):
        cls.env.close()
        cls.server.stop()

    def test_teleport_puts_the_real_target_object_back_and_the_frame_follows(self):
        env = self.env
        obs0, _ = env.reset(seed=ll.episode_seed(7, 0, 0))
        target = rl.target_object(env)
        self.assertEqual(target["name"], "akita_black_bowl_1")       # the bowl, not the plate it goes on
        self.assertEqual(target["qpos"][1] - target["qpos"][0], 7)
        injector = rl.FailureInjector("teleport", "move", move_threshold=0.08, settle_steps=0)
        injector.start(env)
        start = rl.object_pose(env, target)
        self.assertIsNone(injector.after_step(env, 1))               # nothing moved: no failure yet
        # stand in for the policy: carry the bowl 15 cm up
        lifted = start.copy()
        lifted[2] += 0.15
        obs_up = rl.teleport_object(env, target, lifted)
        self.assertTrue(np.allclose(rl.object_pose(env, target), lifted, atol=1e-9))
        self.assertNotEqual(ll.frame_sha256(obs_up["video.image"]), ll.frame_sha256(obs0["video.image"]))
        obs = injector.after_step(env, 2)
        self.assertIsNotNone(obs)
        res = injector.result()
        self.assertTrue(res["injected"])
        self.assertEqual((res["step"], res["target"]), (2, "akita_black_bowl_1"))
        self.assertAlmostEqual(res["displacement_before_m"], 0.15, places=3)
        self.assertEqual(res["displacement_after_m"], 0.0)
        self.assertTrue(np.allclose(rl.object_pose(env, target), start, atol=1e-9))
        self.assertTrue(np.allclose(res["pose_after"], start, atol=1e-5))
        # nothing else was stepped, so the scene is the start scene again — pixel for pixel
        self.assertEqual(ll.frame_sha256(obs["video.image"]), ll.frame_sha256(obs0["video.image"]))
        self.assertEqual(obs["video.image"].shape, (256, 256, 3))
        self.assertIsNone(injector.after_step(env, 3))               # once per episode

    def test_real_drop_after_the_reset_does_not_fire_the_move_trigger(self):
        """A LIBERO reset leaves the bowl above the table; it falls ~7 cm in the first steps."""
        env = self.env
        env.reset(seed=ll.episode_seed(7, 0, 0))
        idle = {f"action.{k}": np.zeros(1, np.float32) for k in ("x", "y", "z", "roll", "pitch", "yaw")}
        idle["action.gripper"] = np.ones(1, np.float32)
        injector = rl.FailureInjector("teleport", "move", move_threshold=0.08, settle_steps=10)
        injector.start(env)
        reset_pose = rl.object_pose(env, injector.target)
        for step in range(1, 31):
            env.step(idle)
            self.assertIsNone(injector.after_step(env, step), step)
        res = injector.result()
        self.assertFalse(res["injected"])
        self.assertGreater(res["settled_m"], 0.05)                    # the drop, measured from the reset pose
        self.assertLess(res["max_displacement_before_m"], 0.005)      # ... and nothing since it came to rest
        self.assertLess(res["initial_pose"][2], reset_pose[2] - 0.05)
        self.assertIn("never moved", res["not_injected_because"])

    def test_recovery_arms_on_a_real_env_through_the_stub_server(self):
        env, seed = self.env, ll.episode_seed(7, 0, 0)
        obs, _ = env.reset(seed=seed)
        planned = ll.frame_sha256(obs["video.image"])
        state = ll.capture_start_state(env)
        judge = FakeJudge()
        recs = {}
        with self.server.client(timeout_ms=20000) as client:
            info = client.info()
            for arm in rl.ARMS:
                self.stub.texts.clear()
                feed, hooks = rl.build_arm(arm, instruction=self.task.language, subgoals=PLAN[:2], max_steps=32,
                                           n_action_steps=8, judge=judge, judge_every=1, inject_trigger="step",
                                           inject_step=8, inject_settle_steps=8)
                rec = ll.run_episode(env, client, mode=rl.ARM_SPEC[arm]["feed"], instruction=self.task.language,
                                     subgoals=PLAN[:2], seed=seed, max_steps=32, n_action_steps=8,
                                     action_keys=info["modality"]["action"], state_keys=info["modality"]["state"],
                                     video_keys=info["modality"]["video"], action_horizon=int(info["action_horizon"]),
                                     start_state=state, planned_frame_sha256=planned, feed=feed, hooks=hooks)
                recs[arm] = (rec, list(self.stub.texts))
        for arm, (rec, texts) in recs.items():
            self.assertTrue(rec["start_frame_match"], arm)           # every arm from the same restored start
            self.assertEqual(rec["start_frame_sha256"], planned, arm)
            self.assertEqual((rec["steps"], rec["success"], len(texts)), (32, False, 4), arm)
        for arm in ("flat_failure", "subgoal_failure", "judge_replan"):
            inj = recs[arm][0]["injection"]
            self.assertTrue(inj["injected"], arm)
            self.assertEqual((inj["step"], inj["target"], inj["joint"]), (8, "akita_black_bowl_1",
                                                                          "akita_black_bowl_1_joint0"))
            self.assertEqual(len(inj["pose_before"]), 7)
            self.assertTrue(np.allclose(inj["pose_after"], inj["initial_pose"], atol=1e-5), arm)
            self.assertLess(inj["displacement_before_m"], 0.005)      # the stub's constant action does not grasp
            self.assertGreater(inj["settled_m"], 0.05)                # the reset drop is in the log, not in the trigger
            self.assertEqual(inj["settle_steps"], 8)
        self.assertEqual(recs["flat_failure"][1], [self.task.language] * 4)
        self.assertEqual(recs["subgoal_failure"][1], [PLAN[0], PLAN[0], PLAN[1], PLAN[1]])
        # judge_replan: asked at every chunk; the first verdict after the failure (step 8) re-plans from that frame
        rec, texts = recs["judge_replan"]
        self.assertEqual((rec["n_replans"], rec["replans"][0]["step"], rec["replans"][0]["subgoals"]), (1, 8, REPLAN))
        self.assertEqual(texts, [PLAN[0], REPLAN[0], REPLAN[1], REPLAN[1]])     # 24 steps left / 2 -> 8 each
        self.assertEqual([c["step"] for c in rec["judge"]["calls"]], [8, 16, 24, 32])
        self.assertEqual(rec["judge"]["final"]["agrees"], True)       # not achieved, and LIBERO says no success
        # judge_control: same judge, no failure, the plan stands
        rec, texts = recs["judge_control"]
        self.assertIsNone(rec["injection"])
        self.assertEqual(rec["n_replans"], 0)
        self.assertEqual(texts, [PLAN[0], PLAN[0], PLAN[1], PLAN[1]])
        self.assertEqual(rec["judge"]["n_calls"], 4)


    def test_run_phase_end_to_end_writes_episodes_videos_and_the_summary(self):
        """recover_libero.run_phase itself — the code the GPU job runs — against the stub server,
        from a plans.json with a saved start state, with a scripted judge instead of the model."""
        tmp = Path(tempfile.mkdtemp(prefix="recover_run_"))
        self.addCleanup(shutil.rmtree, tmp, True)
        (tmp / "frames").mkdir()
        seed = ll.episode_seed(7, 0, 0)
        key = ll.plan_key(0, seed)
        obs, _ = self.env.reset(seed=seed)
        state_path = tmp / "frames" / f"{key}.state.npz"
        plan = {**sp.judge_reply(json.dumps(PLAN), self.task.language), "key": key, "task_id": 0, "seed": seed,
                "latency_ms": 1100.0, "start_frame_sha256": ll.frame_sha256(obs["video.image"]),
                "start_state": str(state_path),
                "start_state_sha256": ll.save_start_state(str(state_path), ll.capture_start_state(self.env))}
        self.assertTrue(plan["valid"])
        plans_doc = {"plans": {key: plan}, "n_plans": 1, "n_valid": 1,
                     "reasoner": {"model_dir": "/models/cosmos-reason2-2b",
                                  "vram": {"measured": True, "peak_allocated_gib": 4.02}}}
        args = rl.parse_args(["--output", str(tmp), "--phase", "run", "--tasks", "0", "--episodes", "1",
                              "--max-episode-steps", "32", "--inject-trigger", "step", "--inject-step", "8",
                              "--inject-settle-steps", "8", "--judge-every", "1", "--host", "127.0.0.1",
                              "--port", str(self.server.port), "--ready-timeout", "20"])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            summary = rl.run_phase(args, self.suite, [0], plans_doc, str(tmp), judge=FakeJudge())
        self.assertIn("RECOVER_OK", out.getvalue())
        on_disk = json.loads((tmp / "summary.json").read_text())
        self.assertEqual(on_disk["tracking"], summary["tracking"])
        self.assertEqual((on_disk["arms"], on_disk["episodes"], on_disk["start_frame_mismatches"]),
                         (list(rl.ARMS), 4, 0))
        for arm in rl.ARMS:
            ep = json.loads((tmp / "episodes" / f"{key}_{arm}.json").read_text())
            self.assertEqual((ep["arm"], ep["steps"], ep["task_id"], ep["plan_valid"]), (arm, 32, 0, True))
            self.assertTrue(ep["start_frame_match"], arm)
            self.assertEqual(ep["video"], f"videos/{ll.video_name(0, seed, arm)}")
            self.assertEqual(ep["video_frames"], 32)
            self.assertGreater((tmp / ep["video"]).stat().st_size, 1000)
            self.assertEqual(on_disk["per_arm"][arm]["episodes"], 1)
            self.assertEqual(on_disk["per_arm"][arm]["injected"], 0 if arm == "judge_control" else 1)
        self.assertEqual((on_disk["per_arm"]["judge_replan"]["n_replans"], on_disk["n_replans"]), (1, 1))
        self.assertEqual(on_disk["judge"]["calls"], 8)                # 4 per judged episode: steps 8, 16, 24, 32
        self.assertEqual(on_disk["judge_agreement_with_info_success"], 1.0)   # "not achieved", and nothing succeeded
        self.assertEqual(on_disk["injection"], {"kind": "teleport", "trigger": "step", "at_step": 8,
                                                "move_threshold_m": None, "open_steps": None, "settle_steps": 8})
        vram = on_disk["vram"]
        self.assertEqual((vram["measured"], vram["peak_allocated_gib"], vram["judge_co_resident_with_policy"]),
                         (True, 4.02, False))                         # max(plan-phase reasoner, stub policy 1.5)
        m = on_disk["tracking"]["metrics"]
        self.assertEqual((m["success_rate_flat_failure"], m["recovery_rate_judge_replan"], m["n_replans"],
                          m["vram_peak_gib"], m["judge_calls"]), (0.0, 0.0, 1, 4.02, 8))
        self.assertNotIn("recovery_rate_judge_control", m)
        self.assertEqual(on_disk["tracking"]["params"]["injection"], "teleport@step")


# --------------------------------------------------------------------------- #
def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(resultclass=tl._Result, verbosity=0, stream=open(os.devnull, "w"))
    res = runner.run(suite)
    for test, tb in res.failures + res.errors:
        print(f"  FAIL {test.id().rsplit('.', 1)[-1]}\n{tb}")
    failed = len(res.failures) + len(res.errors)
    passed = res.testsRun - failed - len(res.skipped)
    print(f"recover: {failed} failed, {passed} passed" + (f", {len(res.skipped)} skipped" if res.skipped else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
