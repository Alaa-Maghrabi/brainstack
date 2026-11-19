#!/usr/bin/env python3
"""Offline test of the M5 loop — reasoner/loop_libero.py + scripts/reasoner_loop.sh. No GPU, no server.

    python3 reasoner/test_loop_offline.py          # host: stdlib (+ numpy if present)
    make reasoner.test                             # same, after the parser suite
    python /opt/brainstack-reasoner/test_loop_offline.py   # inside brainstack-groot: + the
                                                   # real LiberoEnv against a stub policy server

What is pinned:
  * the switching rule (fixed budget, chunk-aligned, last subgoal open-ended,
    --steps-per-subgoal override, degenerate counts), the seed rule, plan lookup
    and the fallback for an invalid plan;
  * run_episode against a fake env + fake client: WHICH instruction every
    get_action carried and at which step it changed, success/termination
    accounting, the observation/action shapes the server contract needs, the
    start-frame hash that proves flat and subgoal share a reset;
  * the start-state restore: on an env whose seeded reset is NOT reproducible
    (the task-4 behaviour) both modes start on the planned frame once the saved
    state is restored, a seed-only reset is reported as a mismatch, a restore
    that still renders another frame is reported (not hidden), the sidecar
    .npz round-trips and a tampered or missing one raises;
  * summarize(): both rates, the paired comparison, subgoal statistics, the
    start-frame mismatch count and the matched-pairs rates;
  * the CLI dry run; the host wrapper (fake docker / track.sh): container argv
    for plan/serve/run, tracked run `reasoner-libero-loop` (phase 5) with both
    rates, the fresh-artifact guard, BLOCKED on missing reasoner weights, the
    port check, --dry-run running nothing;
  * in-image only (skipped elsewhere): a real libero_spatial env on osmesa
    stepped by run_episode through the real ZMQ protocol to a stub policy, and
    the real task-4 env restored to its planned frame for both modes.

Prints "  ok <test>" per case (skips as "  skip <test>") and
"loop: N failed, M passed"; exit 1 on any failure.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import loop_libero as ll  # noqa: E402

try:
    import numpy as np
except ImportError:  # pragma: no cover - host without numpy
    np = None

INSTRUCTION = "pick up the black bowl between the plate and the ramekin and place it on the plate"
SUBGOALS = ["locate the black bowl", "move above the black bowl", "close the gripper", "lift the bowl",
            "move above the plate", "lower and release"]
ACTION_KEYS = ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]
STATE_KEYS = ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]
VIDEO_KEYS = ["image", "wrist_image"]
HORIZON = 16


# --------------------------------------------------------------------------- #
class ScheduleTest(unittest.TestCase):
    def test_budget_is_chunk_aligned_floor(self):
        # 300 / 8 = 37.5 -> 4 chunks of 8 = 32
        self.assertEqual(ll.subgoal_budget(8, 300, 8), 32)
        # 300 / 5 = 60 -> 7 chunks = 56
        self.assertEqual(ll.subgoal_budget(5, 300, 8), 56)
        # 300 / 2 = 150 -> 18 chunks = 144
        self.assertEqual(ll.subgoal_budget(2, 300, 8), 144)
        # exact fit
        self.assertEqual(ll.subgoal_budget(3, 48, 8), 16)

    def test_budget_never_below_one_chunk(self):
        # 300 / 50 = 6 < 8 -> one chunk
        self.assertEqual(ll.subgoal_budget(50, 300, 8), 8)

    def test_override(self):
        self.assertEqual(ll.subgoal_budget(8, 300, 8, steps_per_subgoal=40), 40)
        with self.assertRaises(ValueError):
            ll.subgoal_budget(8, 300, 8, steps_per_subgoal=0)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            ll.subgoal_budget(0, 300, 8)
        with self.assertRaises(ValueError):
            ll.subgoal_budget(2, 0, 8)
        with self.assertRaises(ValueError):
            ll.SubgoalSchedule([], 300, 8)

    def test_index_switches_on_chunk_boundaries_and_last_is_open_ended(self):
        s = ll.SubgoalSchedule(SUBGOALS[:3], 300, 8)  # budget 96
        self.assertEqual(s.budget, 96)
        self.assertEqual(s.switch_steps, [0, 96, 192])
        self.assertEqual([s.index_at(t) for t in (0, 95, 96, 191, 192, 287, 288, 299)], [0, 0, 1, 1, 2, 2, 2, 2])
        self.assertEqual(s.instruction_at(100), SUBGOALS[1])
        self.assertEqual(s.reachable(), 3)
        with self.assertRaises(ValueError):
            s.index_at(-1)

    def test_more_subgoals_than_budget_allows_are_unreachable_and_reported(self):
        s = ll.SubgoalSchedule([f"s{i}" for i in range(8)], 16, 8)  # 16/8=2 -> 0 chunks -> min one chunk
        self.assertEqual(s.budget, 8)
        self.assertEqual(s.reachable(), 2)
        d = s.describe()
        self.assertEqual(d["reachable_subgoals"], 2)
        self.assertEqual(d["n_subgoals"], 8)
        self.assertIn("last subgoal keeps the remainder", d["rule"])

    def test_single_subgoal_degenerates_to_flat(self):
        s = ll.SubgoalSchedule(["do it"], 300, 8)
        self.assertEqual([s.index_at(t) for t in (0, 150, 299)], [0, 0, 0])


class PlanHelpersTest(unittest.TestCase):
    def test_seed_rule_and_key(self):
        self.assertEqual(ll.episode_seed(7, 0, 0), 7)
        self.assertEqual(ll.episode_seed(7, 3, 4), 3011)
        self.assertEqual(ll.plan_key(3, 3011), "task03_seed3011")
        seeds = {ll.episode_seed(7, t, e) for t in range(10) for e in range(5)}
        self.assertEqual(len(seeds), 50)

    def test_plan_subgoals_fallback(self):
        self.assertIsNone(ll.plan_subgoals(None))
        self.assertIsNone(ll.plan_subgoals({"valid": False, "subgoals": ["a", "b"]}))
        self.assertIsNone(ll.plan_subgoals({"valid": True, "subgoals": []}))
        self.assertEqual(ll.plan_subgoals({"valid": True, "subgoals": SUBGOALS}), SUBGOALS)

    def test_default_step_budgets_match_the_eval(self):
        self.assertEqual(ll.DEFAULT_MAX_STEPS["libero_spatial"], 300)
        self.assertEqual(ll.DEFAULT_MAX_STEPS["libero_10"], 520)


class SharedPlanModuleTest(unittest.TestCase):
    """The switching rule and the planner live in subgoal_plan.py, which the Isaac
    loop (isaac/brain_loop.py) imports too: loop_libero only re-exports them."""

    def test_loop_libero_re_exports_the_shared_objects(self):
        import subgoal_plan as sp

        self.assertIs(ll.sp, sp)
        for name in ("SubgoalSchedule", "subgoal_budget", "plan_subgoals", "Planner", "receipt_revision"):
            self.assertIs(getattr(ll, name), getattr(sp, name), name)
        self.assertIs(ll._caption, sp.caption_lines)
        self.assertEqual((ll.MODES, ll.LANGUAGE_KEY, ll.MODEL_REVISION, ll.CAPTION_H),
                         (sp.ARMS, sp.LANGUAGE_KEY, sp.MODEL_REVISION, sp.CAPTION_H))
        source = (HERE / "loop_libero.py").read_text()
        for gone in ("class SubgoalSchedule", "def subgoal_budget", "def plan_subgoals", "class Planner"):
            self.assertNotIn(gone, source)

    def test_instruction_feed_is_the_flat_arm(self):
        import subgoal_plan as sp

        feed = sp.InstructionFeed("flat", INSTRUCTION, SUBGOALS, 48, 8)   # subgoals ignored in the flat arm
        self.assertEqual([feed.at(s) for s in (0, 8, 40)], [(0, INSTRUCTION)] * 3)
        rec = feed.record()
        self.assertEqual(rec["switches"], [{"step": 0, "index": 0, "instruction": INSTRUCTION}])
        self.assertEqual((rec["mode"], rec["subgoals"], rec["n_subgoals"], rec["subgoals_issued"]), ("flat", [], 0, 0))
        self.assertIsNone(rec["schedule"])
        self.assertFalse(rec["fallback_flat"])
        self.assertEqual(feed.caption(0, INSTRUCTION, 5), ["flat  step 5/48", INSTRUCTION])

    def test_instruction_feed_is_the_subgoal_arm_and_its_fallback(self):
        import subgoal_plan as sp

        feed = sp.InstructionFeed("subgoal", INSTRUCTION, SUBGOALS, 48, 8)
        seen = [feed.at(s) for s in range(0, 48, 8)]
        self.assertEqual([i for i, _ in seen], [0, 1, 2, 3, 4, 5])
        self.assertEqual([t for _, t in seen], SUBGOALS)
        rec = feed.record()
        self.assertEqual([s["step"] for s in rec["switches"]], [0, 8, 16, 24, 32, 40])
        self.assertEqual((rec["subgoals_issued"], rec["n_subgoals"], rec["fallback_flat"]), (6, 6, False))
        self.assertEqual(rec["schedule"]["rule"], sp.SWITCH_RULE)
        self.assertEqual(feed.caption(2, SUBGOALS[2], 17), ["subgoal 3/6  step 17/48", SUBGOALS[2]])
        # reading the same step twice records one switch
        again = sp.InstructionFeed("subgoal", INSTRUCTION, SUBGOALS, 48, 8)
        again.at(0), again.at(0), again.at(7)
        self.assertEqual(len(again.switches), 1)
        for none in (None, []):
            fb = sp.InstructionFeed("subgoal", INSTRUCTION, none, 48, 8)
            self.assertTrue(fb.fallback_flat)
            self.assertEqual(fb.at(30), (0, INSTRUCTION))
            self.assertEqual(fb.record()["subgoals_issued"], 0)
        with self.assertRaises(ValueError):
            sp.InstructionFeed("both", INSTRUCTION, SUBGOALS, 48, 8)
        with self.assertRaises(ValueError):
            sp.InstructionFeed("flat", INSTRUCTION, None, 48, 0)

    def test_plan_entries_judges_replies_and_skips_blank_frames(self):
        import subgoal_plan as sp

        if np is None:
            self.skipTest("numpy not available")
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("PIL not available")
        tmp = Path(tempfile.mkdtemp(prefix="plan_entries_"))
        self.addCleanup(shutil.rmtree, tmp, True)
        Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(tmp / "a.png")

        class Canned:
            def __init__(self):
                self.seen = []

            def plan(self, image, instruction):
                self.seen.append((image.size, instruction))
                reply = json.dumps(SUBGOALS) if "bowl" in instruction else "no json here"
                return {**sp.judge_reply(reply, instruction), "latency_ms": 12.0}

        planner = Canned()
        entries = [{"key": "a", "instruction": INSTRUCTION, "start_frame": str(tmp / "a.png")},
                   {"key": "b", "instruction": "open the drawer", "start_frame": str(tmp / "a.png")},
                   {"key": "c", "instruction": INSTRUCTION, "start_frame": None, "blank": True}]
        plans = sp.plan_entries(planner, entries, log=lambda *_: None)
        self.assertEqual(planner.seen, [((8, 8), INSTRUCTION), ((8, 8), "open the drawer")])
        self.assertTrue(plans["a"]["valid"])
        self.assertEqual(ll.plan_subgoals(plans["a"]), SUBGOALS)
        self.assertFalse(plans["b"]["valid"])
        self.assertIsNone(ll.plan_subgoals(plans["b"]))
        self.assertFalse(plans["c"]["valid"])
        self.assertEqual(plans["c"]["checks"][0]["name"], "start_frame")
        doc = sp.plans_document(plans, {"model": "canned"}, task_suite="x")
        self.assertEqual((doc["n_plans"], doc["n_valid"], doc["reasoner_latency_ms"], doc["task_suite"]),
                         (3, 1, 12.0, "x"))


# --------------------------------------------------------------------------- #
class _Model:
    def __init__(self):
        self.body_pos = np.zeros((3, 3))
        self.body_quat = np.zeros((3, 4))


class _Sim:
    def __init__(self):
        self.model = _Model()


class FakeEnv:
    """LiberoEnv-shaped: flat obs, info['success'] once `success_at` steps were taken.

    Like the real one it has a simulator behind `.unwrapped._env` (here: itself):
    a flat sim state (object poses) plus model body poses (fixtures), both drawn
    by the seeded reset, and the frame is a function of exactly those. `drift`
    makes the seeded reset non-reproducible the way libero_spatial task 4 is —
    every reset lands the fixture and an object somewhere else. `salt` changes
    what is rendered for the same state (a different renderer / asset build).
    """

    def __init__(self, success_at=None, h=8, w=8, drift=False):
        self.success_at = success_at
        self.h, self.w = h, w
        self.steps = 0
        self.actions = []
        self.seed = None
        self.drift = drift
        self.resets = 0
        self.restores = 0
        self.salt = 0
        self.sim = _Sim()
        self.qpos = np.zeros(6)
        self.unwrapped = self
        self._env = self

    # --- the OffScreenRenderEnv side
    def get_sim_state(self):
        return self.qpos.copy()

    def set_init_state(self, state):
        self.qpos = np.array(state, dtype=np.float64)
        self.steps = 0
        self.restores += 1
        return {"raw": True}

    def check_success(self):
        return self.success_at is not None and self.steps >= self.success_at

    def _process_observation(self, raw):
        assert raw == {"raw": True}
        return self._obs()

    # --- the gym side
    def _obs(self):
        h = hashlib.sha256()
        for a in (self.qpos, self.sim.model.body_pos, self.sim.model.body_quat):
            h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
        h.update(bytes([self.salt]))
        rng = np.random.default_rng(int.from_bytes(h.digest()[:8], "little"))
        frame = rng.integers(0, 255, (self.h, self.w, 3), dtype=np.uint8)
        return {"video.image": frame, "video.wrist_image": frame[::-1].copy(),
                "state.x": [0.1], "state.y": [0.2], "state.z": [0.3], "state.roll": [0.0], "state.pitch": [0.0],
                "state.yaw": [0.0], "state.gripper": np.array([0.02, -0.02]),
                ll.LANGUAGE_KEY: "the env's own task text"}

    def reset(self, seed=None, options=None):
        self.seed = seed
        self.steps = 0
        self.resets += 1
        rng = np.random.default_rng(seed)
        self.qpos = rng.random(6)
        self.sim.model.body_pos[:] = rng.random((3, 3))
        self.sim.model.body_quat[:] = rng.random((3, 4))
        if self.drift:
            self.qpos[2] += 0.01 * self.resets
            self.sim.model.body_pos[1] += 0.01 * self.resets
        return self._obs(), {"success": False}

    def step(self, action):
        self.actions.append(action)
        self.steps += 1
        return self._obs(), 0.0, False, False, {"success": self.check_success()}

    def close(self):
        pass


class FakeClient:
    """Records the instruction of every get_action; answers a constant (1, HORIZON, 1) chunk per key."""

    def __init__(self, horizon=HORIZON):
        self.horizon = horizon
        self.instructions = []
        self.resets = 0

    def get_action(self, observation, options=None):
        for k in VIDEO_KEYS:
            v = observation["video"][k]
            assert v.dtype == np.uint8 and v.ndim == 5 and v.shape[:2] == (1, 1), v.shape
        for k in STATE_KEYS:
            v = observation["state"][k]
            assert v.dtype == np.float32 and v.ndim == 3 and v.shape[:2] == (1, 1), (k, v.shape)
        assert observation["state"]["gripper"].shape == (1, 1, 2)
        self.instructions.append(observation["language"][ll.LANGUAGE_KEY][0][0])
        action = {k: np.full((1, self.horizon, 1), 0.25, np.float32) for k in ACTION_KEYS}
        action["gripper"][0, :, 0] = 1.0
        return action, {"server_latency_ms": 1.0}

    def reset(self, options=None):
        self.resets += 1
        return {}


def run(env, client, **kw):
    base = dict(subgoals=None, instruction=INSTRUCTION, seed=7, max_steps=48, n_action_steps=8, action_keys=ACTION_KEYS,
                state_keys=STATE_KEYS, video_keys=VIDEO_KEYS, action_horizon=HORIZON)
    base.update(kw)
    return ll.run_episode(env, client, **base)


@unittest.skipUnless(np is not None, "numpy not available on this host")
class EpisodeTest(unittest.TestCase):
    def test_flat_sends_the_instruction_every_chunk(self):
        env, client = FakeEnv(success_at=20), FakeClient()
        rec = run(env, client, mode="flat", subgoals=None)
        self.assertTrue(rec["success"])
        self.assertEqual(rec["steps"], 20)
        self.assertEqual(rec["success_step"], 20)
        self.assertEqual(rec["chunk_requests"], 3)  # 8 + 8 + 4
        self.assertEqual(client.instructions, [INSTRUCTION] * 3)
        self.assertEqual(rec["switches"], [{"step": 0, "index": 0, "instruction": INSTRUCTION}])
        self.assertEqual(rec["subgoals_issued"], 0)
        self.assertEqual(rec["subgoals"], [])
        self.assertIsNone(rec["schedule"])
        self.assertFalse(rec["fallback_flat"])
        self.assertEqual(client.resets, 1)
        self.assertEqual(env.seed, 7)

    def test_subgoal_switches_at_the_budget_and_last_is_open_ended(self):
        env, client = FakeEnv(success_at=None), FakeClient()
        rec = run(env, client, mode="subgoal", subgoals=SUBGOALS[:3])  # 48/3 = 16 -> switches 0, 16, 32
        self.assertFalse(rec["success"])
        self.assertEqual(rec["steps"], 48)
        self.assertEqual(rec["chunk_requests"], 6)
        self.assertEqual(client.instructions, [SUBGOALS[0]] * 2 + [SUBGOALS[1]] * 2 + [SUBGOALS[2]] * 2)
        self.assertEqual([s["step"] for s in rec["switches"]], [0, 16, 32])
        self.assertEqual([s["instruction"] for s in rec["switches"]], SUBGOALS[:3])
        self.assertEqual(rec["subgoals_issued"], 3)
        self.assertEqual(rec["n_subgoals"], 3)
        self.assertEqual(rec["schedule"]["budget_steps"], 16)
        self.assertFalse(rec["terminated_early"])
        self.assertIsNone(rec["success_step"])

    def test_subgoal_success_mid_plan_issues_only_the_reached_ones(self):
        env, client = FakeEnv(success_at=19), FakeClient()
        rec = run(env, client, mode="subgoal", subgoals=SUBGOALS[:3])
        self.assertTrue(rec["success"])
        self.assertEqual(rec["steps"], 19)
        self.assertEqual(rec["subgoals_issued"], 2)
        self.assertEqual(client.instructions, [SUBGOALS[0], SUBGOALS[0], SUBGOALS[1]])

    def test_override_budget(self):
        env, client = FakeEnv(), FakeClient()
        rec = run(env, client, mode="subgoal", subgoals=SUBGOALS[:3], steps_per_subgoal=8)
        self.assertEqual([s["step"] for s in rec["switches"]], [0, 8, 16])
        self.assertEqual(client.instructions[:4], [SUBGOALS[0], SUBGOALS[1], SUBGOALS[2], SUBGOALS[2]])

    def test_last_subgoal_keeps_the_remainder_when_budget_does_not_divide(self):
        env, client = FakeEnv(), FakeClient()
        rec = run(env, client, mode="subgoal", subgoals=SUBGOALS[:3], max_steps=40)  # 40/3=13 -> 8/subgoal
        self.assertEqual(rec["schedule"]["budget_steps"], 8)
        self.assertEqual(client.instructions, [SUBGOALS[0], SUBGOALS[1], SUBGOALS[2], SUBGOALS[2], SUBGOALS[2]])

    def test_invalid_plan_falls_back_to_flat_and_is_flagged(self):
        env, client = FakeEnv(success_at=8), FakeClient()
        rec = run(env, client, mode="subgoal", subgoals=None)
        self.assertTrue(rec["fallback_flat"])
        self.assertEqual(client.instructions, [INSTRUCTION])
        self.assertEqual(rec["n_subgoals"], 0)
        self.assertEqual(rec["subgoals_issued"], 0)

    def test_same_seed_same_start_frame_different_seed_differs(self):
        a = run(FakeEnv(success_at=1), FakeClient(), mode="flat", subgoals=None, seed=11)
        b = run(FakeEnv(success_at=1), FakeClient(), mode="subgoal", subgoals=SUBGOALS, seed=11)
        c = run(FakeEnv(success_at=1), FakeClient(), mode="flat", subgoals=None, seed=12)
        self.assertEqual(a["start_frame_sha256"], b["start_frame_sha256"])
        self.assertNotEqual(a["start_frame_sha256"], c["start_frame_sha256"])
        self.assertEqual(len(a["start_frame_sha256"]), 64)

    def test_env_receives_the_chunk_rows_as_libero_action_keys(self):
        env, client = FakeEnv(success_at=3), FakeClient()
        run(env, client, mode="flat", subgoals=None)
        self.assertEqual(len(env.actions), 3)
        act = env.actions[0]
        self.assertEqual(sorted(act), sorted(f"action.{k}" for k in ACTION_KEYS))
        self.assertEqual(act["action.x"].shape, (1,))
        self.assertAlmostEqual(float(act["action.x"][0]), 0.25)
        self.assertAlmostEqual(float(act["action.gripper"][0]), 1.0)

    def test_horizon_mismatch_is_an_error(self):
        with self.assertRaises(RuntimeError):
            run(FakeEnv(), FakeClient(horizon=40), mode="flat", subgoals=None)

    def test_bad_mode_and_steps(self):
        with self.assertRaises(ValueError):
            run(FakeEnv(), FakeClient(), mode="hybrid", subgoals=None)
        with self.assertRaises(ValueError):
            run(FakeEnv(), FakeClient(), mode="flat", subgoals=None, n_action_steps=0)

    def test_build_observation_and_env_action_shapes(self):
        obs = FakeEnv().reset(seed=1)[0]
        o = ll.build_observation(obs, "go", video_keys=VIDEO_KEYS, state_keys=STATE_KEYS)
        self.assertEqual(o["video"]["image"].shape, (1, 1, 8, 8, 3))
        self.assertEqual(o["video"]["image"].dtype, np.uint8)
        self.assertEqual(o["state"]["x"].shape, (1, 1, 1))
        self.assertEqual(o["state"]["gripper"].shape, (1, 1, 2))
        self.assertEqual(o["state"]["gripper"].dtype, np.float32)
        self.assertEqual(o["language"], {ll.LANGUAGE_KEY: [["go"]]})
        with self.assertRaises(ValueError):
            ll.build_observation(obs, "  ", video_keys=VIDEO_KEYS, state_keys=STATE_KEYS)
        action = {k: np.zeros((1, 16, 1), np.float32) for k in ACTION_KEYS}
        action["x"][0, 5, 0] = 0.7
        self.assertAlmostEqual(float(ll.env_action(action, 5, ACTION_KEYS)["action.x"][0]), 0.7)
        with self.assertRaises(IndexError):
            ll.env_action(action, 16, ACTION_KEYS)
        with self.assertRaises(ValueError):
            ll.env_action({k: np.zeros((16, 1), np.float32) for k in ACTION_KEYS}, 0, ACTION_KEYS)


@unittest.skipUnless(np is not None, "numpy not available on this host")
class StartStateTest(unittest.TestCase):
    """The restore rule: reset(seed) -> saved body poses + sim state -> re-render -> compare with the planned sha."""

    def plan(self, env, seed=4007):
        """What the plan phase keeps for one (task, seed): the frame's sha256 and the simulator state."""
        obs, _ = env.reset(seed=seed)
        return ll.frame_sha256(obs["video.image"]), ll.capture_start_state(env)

    def test_restore_gives_both_modes_the_planned_frame_on_a_non_reproducible_reset(self):
        env = FakeEnv(drift=True)
        planned, state = self.plan(env)
        again, _ = env.reset(seed=4007)  # the task-4 behaviour: same seed, another scene
        self.assertNotEqual(ll.frame_sha256(again["video.image"]), planned)
        kw = dict(seed=4007, start_state=state, planned_frame_sha256=planned)
        flat = run(env, FakeClient(), mode="flat", subgoals=None, **kw)
        sub = run(env, FakeClient(), mode="subgoal", subgoals=SUBGOALS[:3], **kw)
        for r in (flat, sub):
            self.assertTrue(r["start_state_restored"])
            self.assertEqual(r["start_frame_sha256"], planned)
            self.assertEqual(r["planned_frame_sha256"], planned)
            self.assertTrue(r["start_frame_match"])
            self.assertEqual(r["steps"], 48)
        self.assertEqual(env.restores, 2)
        s = ll.summarize([dict(flat, task_id=4), dict(sub, task_id=4)])
        self.assertEqual(s["start_frame_mismatches"], 0)
        self.assertEqual(s["start_state_restored"], 2)
        self.assertEqual(s["paired"]["same_start_frame"], 1)

    def test_restore_needs_the_body_poses_not_only_the_sim_state(self):
        env = FakeEnv(drift=True)
        planned, state = self.plan(env)
        env.reset(seed=4007)
        env.set_init_state(state["sim_state"])  # qpos only: the fixture is still where this reset put it
        self.assertNotEqual(ll.frame_sha256(env._obs()["video.image"]), planned)
        obs, info = ll.restore_start_state(env, state)
        self.assertEqual(ll.frame_sha256(obs["video.image"]), planned)
        self.assertEqual(info, {"success": False})
        self.assertEqual(sorted(state), sorted(ll.START_STATE_FIELDS))

    def test_seed_only_reset_that_drifts_is_reported_as_a_mismatch(self):
        env = FakeEnv(drift=True)
        planned, _state = self.plan(env)
        flat = run(env, FakeClient(), mode="flat", subgoals=None, seed=4007, planned_frame_sha256=planned)
        sub = run(env, FakeClient(), mode="subgoal", subgoals=SUBGOALS[:3], seed=4007, planned_frame_sha256=planned)
        for r in (flat, sub):
            self.assertFalse(r["start_state_restored"])
            self.assertFalse(r["start_frame_match"])
            self.assertNotEqual(r["start_frame_sha256"], planned)
            self.assertEqual(r["steps"], 48)  # still run and recorded, not dropped
        self.assertNotEqual(flat["start_frame_sha256"], sub["start_frame_sha256"])

    def test_restored_state_that_renders_another_frame_is_a_mismatch_not_a_silent_score(self):
        env = FakeEnv(success_at=8)
        planned, state = self.plan(env)
        env.salt = 1  # same state, different pixels (another renderer or asset build)
        r = run(env, FakeClient(), mode="flat", subgoals=None, seed=4007, start_state=state,
                planned_frame_sha256=planned)
        self.assertTrue(r["start_state_restored"])
        self.assertFalse(r["start_frame_match"])
        self.assertEqual(r["planned_frame_sha256"], planned)
        self.assertNotEqual(r["start_frame_sha256"], planned)
        self.assertTrue(r["success"])
        s = ll.summarize([dict(r, task_id=4, plan_key="task04_seed4007")])
        self.assertEqual(s["start_frame_mismatches"], 1)
        self.assertEqual(s["start_frame_mismatch_episodes"], ["task04_seed4007_flat"])

    def test_no_planned_frame_is_never_a_match(self):
        r = run(FakeEnv(success_at=1), FakeClient(), mode="flat", subgoals=None)
        self.assertFalse(r["start_frame_match"])
        self.assertIsNone(r["planned_frame_sha256"])
        self.assertFalse(r["start_state_restored"])

    def test_success_and_step_count_come_from_the_restored_state(self):
        env = FakeEnv(success_at=0)  # the restored scene already satisfies the goal
        planned, state = self.plan(env)
        client = FakeClient()
        r = run(env, client, mode="flat", subgoals=None, seed=4007, start_state=state, planned_frame_sha256=planned)
        self.assertTrue(r["success"])
        self.assertEqual((r["steps"], r["success_step"]), (0, 0))
        self.assertEqual(client.instructions, [])

    def test_state_of_another_env_is_refused(self):
        env = FakeEnv()
        _planned, state = self.plan(env)
        with self.assertRaises(RuntimeError):
            ll.restore_start_state(env, dict(state, sim_state=np.zeros(9)))
        with self.assertRaises(RuntimeError):
            ll.restore_start_state(env, dict(state, body_pos=np.zeros((5, 3))))
        with self.assertRaises(RuntimeError):
            ll.capture_start_state(object())  # no simulator behind it

    def test_sidecar_round_trip_moved_run_dir_and_tamper(self):
        tmp = Path(tempfile.mkdtemp(prefix="reasoner_state_"))
        self.addCleanup(shutil.rmtree, tmp, True)
        (tmp / "frames").mkdir()
        env = FakeEnv(drift=True)
        planned, state = self.plan(env)
        path = tmp / "frames" / "task04_seed4007.state.npz"
        sha = ll.save_start_state(str(path), state)
        self.assertEqual(len(sha), 64)
        plan = {"start_state": str(path), "start_state_sha256": sha, "start_frame_sha256": planned}
        back = ll.load_start_state(plan)
        for k in ll.START_STATE_FIELDS:
            self.assertTrue(np.array_equal(back[k], state[k]), k)
        self.assertEqual(back["sim_state"].dtype, np.float64)
        env.reset(seed=4007)
        obs, _ = ll.restore_start_state(env, back)
        self.assertEqual(ll.frame_sha256(obs["video.image"]), planned)
        # the path the plan container wrote is gone on this host: found next to plans.json
        moved = dict(plan, start_state="/checkpoints/elsewhere/frames/task04_seed4007.state.npz")
        self.assertTrue(np.array_equal(ll.load_start_state(moved, str(tmp))["sim_state"], state["sim_state"]))
        with self.assertRaises(FileNotFoundError):
            ll.load_start_state(moved)
        # a plan without a saved state has nothing to load; a tampered one must not be used
        self.assertIsNone(ll.load_start_state({"start_frame_sha256": planned}))
        self.assertIsNone(ll.load_start_state(None))
        ll.save_start_state(str(path), dict(state, body_pos=state["body_pos"] + 1e-9))
        with self.assertRaises(ValueError):
            ll.load_start_state(plan)


# --------------------------------------------------------------------------- #
def rec(task_id, seed, mode, success, *, n_subgoals=4, issued=3, fallback=False, sha="s", steps=100, lat=150.0,
        match=True, restored=True):
    return {"task_id": task_id, "task_name": f"t{task_id}", "instruction": "i", "seed": seed, "mode": mode,
            "success": success, "n_subgoals": n_subgoals if mode == "subgoal" and not fallback else 0,
            "subgoals_issued": issued if mode == "subgoal" and not fallback else 0, "fallback_flat": fallback,
            "start_frame_sha256": sha, "steps": steps, "policy_latency_ms": lat,
            "plan_key": ll.plan_key(task_id, seed), "start_frame_match": match, "start_state_restored": restored}


class SummaryTest(unittest.TestCase):
    def test_rates_pairs_and_subgoal_stats(self):
        eps = [rec(0, 7, "flat", True), rec(0, 7, "subgoal", True, n_subgoals=6, issued=6),
               rec(0, 8, "flat", False, sha="a"), rec(0, 8, "subgoal", True, sha="a", n_subgoals=2, issued=2),
               rec(1, 1007, "flat", True), rec(1, 1007, "subgoal", False),
               rec(1, 1008, "flat", False), rec(1, 1008, "subgoal", False, fallback=True)]
        plans = {"plans": {"a": {"latency_ms": 1000.0}, "b": {"latency_ms": 1400.0}}}
        s = ll.summarize(eps, plans)
        self.assertEqual(s["episodes"], 8)
        self.assertEqual((s["episodes_flat"], s["episodes_subgoal"]), (4, 4))
        self.assertAlmostEqual(s["libero_success_rate_flat"], 0.5)
        self.assertAlmostEqual(s["libero_success_rate_subgoal"], 0.5)
        self.assertEqual((s["n_success_flat"], s["n_success_subgoal"]), (2, 2))
        self.assertEqual(s["paired"], {"complete_pairs": 4, "subgoal_wins": 1, "flat_wins": 1, "same_start_frame": 4})
        self.assertEqual(s["plan_failures"], 1)
        self.assertAlmostEqual(s["mean_subgoal_count"], 4.0)  # (6 + 2 + 4) / 3, the fallback excluded
        self.assertAlmostEqual(s["mean_subgoals_issued"], (6 + 2 + 3) / 3, places=2)
        self.assertAlmostEqual(s["reasoner_latency_ms"], 1200.0)
        self.assertAlmostEqual(s["policy_latency_ms"], 150.0)
        self.assertEqual(s["start_frame_matches_plan"], 4)
        self.assertEqual(s["start_frame_mismatches"], 0)
        self.assertEqual(s["start_frame_mismatch_episodes"], [])
        self.assertEqual(s["start_state_restored"], 8)
        self.assertEqual(s["matched_start"]["pairs"], 4)
        self.assertAlmostEqual(s["matched_start"]["libero_success_rate_flat"], 0.5)
        self.assertEqual([r["task_id"] for r in s["per_task"]], [0, 1])
        self.assertEqual(s["per_task"][0]["success_subgoal"], 2)
        self.assertEqual(s["per_task"][1]["success_flat"], 1)

    def test_start_frame_mismatches_are_counted_named_and_excluded_from_the_matched_rates(self):
        eps = [rec(0, 7, "flat", True), rec(0, 7, "subgoal", True),
               # task 4: one arm off the planned frame, then both, then a record with no verdict at all
               rec(4, 4007, "flat", True, match=False, sha="x"), rec(4, 4007, "subgoal", False),
               rec(4, 4008, "flat", True, match=False, restored=False), rec(4, 4008, "subgoal", True, match=False),
               rec(4, 4009, "flat", False), rec(4, 4009, "subgoal", False)]
        del eps[7]["start_frame_match"]
        s = ll.summarize(eps)
        self.assertEqual(s["start_frame_mismatches"], 4)
        self.assertEqual((s["start_frame_mismatches_flat"], s["start_frame_mismatches_subgoal"]), (2, 2))
        self.assertEqual(s["start_frame_mismatch_episodes"],
                         ["task04_seed4007_flat", "task04_seed4008_flat", "task04_seed4008_subgoal",
                          "task04_seed4009_subgoal"])
        self.assertEqual(s["start_state_restored"], 7)
        # the headline rates still count every episode ...
        self.assertAlmostEqual(s["libero_success_rate_flat"], 0.75)
        self.assertAlmostEqual(s["libero_success_rate_subgoal"], 0.5)
        # ... and the matched block only the one pair that started where it was planned
        self.assertEqual(s["matched_start"]["pairs"], 1)
        self.assertEqual((s["matched_start"]["n_success_flat"], s["matched_start"]["n_success_subgoal"]), (1, 1))
        self.assertEqual(s["matched_start"]["libero_success_rate_subgoal"], 1.0)
        self.assertEqual(s["paired"]["same_start_frame"], 3)

    def test_empty_and_single_mode(self):
        s = ll.summarize([], None)
        self.assertIsNone(s["libero_success_rate_flat"])
        self.assertEqual(s["paired"]["complete_pairs"], 0)
        self.assertEqual(s["start_frame_mismatches"], 0)
        self.assertIsNone(s["matched_start"]["libero_success_rate_flat"])
        s = ll.summarize([rec(0, 7, "flat", True)], None)
        self.assertEqual(s["libero_success_rate_flat"], 1.0)
        self.assertIsNone(s["libero_success_rate_subgoal"])
        self.assertIsNone(s["mean_subgoal_count"])


# --------------------------------------------------------------------------- #
class _Rec:
    """Recorder stand-in: what run_episode hands the video writer, no encoder needed."""

    def __init__(self):
        self.calls = []

    def add(self, obs, caption):
        self.calls.append((obs["video.image"].copy(), list(caption)))


def _has_video_deps() -> bool:
    try:
        import av  # noqa: F401
        import PIL  # noqa: F401
    except ImportError:
        return False
    return np is not None


@unittest.skipUnless(np is not None, "numpy not available on this host")
class VideoTest(unittest.TestCase):
    def test_file_naming(self):
        self.assertEqual(ll.video_name(3, 3007, "subgoal"), "task03_seed3007_subgoal.mp4")
        self.assertEqual(ll.video_name(0, 7, "flat"), "task00_seed7_flat.mp4")
        self.assertEqual(ll.video_name(12, 12001, "flat"), "task12_seed12001_flat.mp4")
        self.assertEqual(ll.video_path("/v", 4, 4002, "flat"), "/v/task04_seed4002_flat.mp4")

    def test_one_frame_per_step_equals_episode_length(self):
        rec = _Rec()
        r = run(FakeEnv(success_at=19), FakeClient(), mode="flat", recorder=rec)
        self.assertEqual(r["steps"], 19)
        self.assertEqual(len(rec.calls), r["steps"])
        # an episode that runs out of budget too
        rec = _Rec()
        r = run(FakeEnv(), FakeClient(), mode="flat", max_steps=24, recorder=rec)
        self.assertEqual((r["steps"], len(rec.calls)), (24, 24))

    def test_frame_is_what_the_policy_saw(self):
        env, rec = FakeEnv(success_at=3), _Rec()
        first = env.reset(seed=7)[0]["video.image"]
        run(env, FakeClient(), mode="flat", recorder=rec)
        self.assertTrue((rec.calls[0][0] == first).all())

    def test_subgoal_caption_carries_active_subgoal_and_step(self):
        rec = _Rec()
        r = run(FakeEnv(), FakeClient(), mode="subgoal", subgoals=SUBGOALS, recorder=rec)
        self.assertEqual(len(rec.calls), r["steps"])
        shown = [c[1][1] for c in rec.calls]
        self.assertEqual(shown[0], SUBGOALS[0])
        self.assertEqual(shown[-1], SUBGOALS[-1])
        self.assertTrue(rec.calls[0][1][0].startswith("subgoal 1/6  step 1/48"))
        self.assertTrue(rec.calls[-1][1][0].startswith("subgoal 6/6  step 48/48"))
        # the caption changes exactly where the schedule switches
        changes = [i for i in range(1, len(shown)) if shown[i] != shown[i - 1]]
        self.assertEqual(changes, [sw["step"] for sw in r["switches"][1:]])

    def test_flat_caption_names_the_instruction(self):
        rec = _Rec()
        run(FakeEnv(success_at=2), FakeClient(), mode="flat", recorder=rec)
        self.assertEqual(rec.calls[0][1], ["flat  step 1/48", INSTRUCTION])

    def test_success_at_step_zero_records_nothing(self):
        env = FakeEnv()
        env.reset = lambda seed=None, options=None: (FakeEnv._obs(env), {"success": True})
        rec = _Rec()
        r = run(env, FakeClient(), mode="flat", recorder=rec)
        self.assertEqual((r["steps"], len(rec.calls)), (0, 0))

    def test_no_recorder_is_the_old_behaviour(self):
        a = run(FakeEnv(success_at=9), FakeClient(), mode="flat")
        b = run(FakeEnv(success_at=9), FakeClient(), mode="flat", recorder=_Rec())
        for k in ("steps", "success", "success_step", "switches", "start_frame_sha256"):
            self.assertEqual(a[k], b[k])

    @unittest.skipUnless(_has_video_deps(), "PyAV/PIL not available here (in brainstack-groot they are)")
    def test_real_mp4_has_one_frame_per_step(self):
        import av

        tmp = Path(tempfile.mkdtemp(prefix="loop_video_"))
        self.addCleanup(shutil.rmtree, tmp, True)
        path = ll.video_path(str(tmp / "videos"), 3, 7, "subgoal")
        rec = ll.EpisodeVideo(path)
        r = run(FakeEnv(h=64, w=64), FakeClient(), mode="subgoal", subgoals=SUBGOALS, recorder=rec)
        rec.close()
        self.assertEqual(rec.n_frames, r["steps"])
        with av.open(path) as c:
            st = c.streams.video[0]
            n = sum(1 for _ in c.decode(st))
            self.assertEqual(n, r["steps"])
            self.assertEqual((st.width % 2, st.height % 2), (0, 0))
            self.assertEqual(st.width, 128)  # agentview | wrist

    def test_arg_defaults_and_flags(self):
        a = ll.parse_args(["--output", "/o"])
        self.assertIsNone(a.video_dir)
        self.assertFalse(a.no_video)
        self.assertEqual(ll.resolve_video_dir(a, "/o"), "/o/videos")
        a = ll.parse_args(["--output", "/o", "--video-dir", "/v"])
        self.assertEqual(ll.resolve_video_dir(a, "/o"), "/v")
        a = ll.parse_args(["--output", "/o", "--no-video", "--video-dir", "/v"])
        self.assertIsNone(ll.resolve_video_dir(a, "/o"))


# --------------------------------------------------------------------------- #
class CliTest(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, str(HERE / "loop_libero.py"), *args],
                              capture_output=True, text=True, timeout=120)

    def test_dry_run_needs_no_gpu_and_prints_the_switching_rule(self):
        r = self.run_cli("--output", "/tmp/x", "--dry-run", "--tasks", "0,3", "--episodes", "2")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("DRY_RUN_OK", r.stdout)
        cfg = json.loads(r.stdout.split("DRY_RUN_OK")[0])
        self.assertEqual(cfg["tasks"], [0, 3])
        self.assertEqual(cfg["episodes_total"], 8)
        self.assertEqual(cfg["max_episode_steps"], 300)
        self.assertEqual(cfg["switching"]["example_8_subgoals"]["budget_steps"], 32)
        self.assertEqual(cfg["policy_server"], "tcp://127.0.0.1:8604")
        self.assertIn("restores it for both modes", cfg["start_state"])

    def test_dry_run_video_dir_default_override_and_off(self):
        def cfg(*extra):
            r = self.run_cli("--output", "/tmp/x", "--dry-run", *extra)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            return json.loads(r.stdout.split("DRY_RUN_OK")[0])["video_dir"]

        self.assertEqual(cfg(), "/tmp/x/videos")
        self.assertEqual(cfg("--video-dir", "/tmp/elsewhere"), "/tmp/elsewhere")
        self.assertIsNone(cfg("--no-video"))

    def test_help_and_bad_values(self):
        self.assertEqual(self.run_cli("--help").returncode, 0)
        r = self.run_cli("--output", "/tmp/x", "--episodes", "0")
        self.assertEqual(r.returncode, 2)


# --------------------------------------------------------------------------- #
FAKE_DOCKER = r"""#!/usr/bin/env bash
# What each docker invocation of the loop wrapper would do, without docker.
case " $* " in
    *" image inspect "*) exit 0 ;;
    *" container inspect "*) exit 1 ;;            # no stale server container
    *" logs "*|*" rm -f "*) exit 0 ;;
    *"/opt/brainstack/serve_policy.py"*)
        printf '%s\n' "$@" > "$FAKE_SERVE_ARGV"
        [[ "${FAKE_SERVE_RC:-0}" == 0 ]] || exit "$FAKE_SERVE_RC"
        echo deadbeefcafe1234; exit 0 ;;
    *"loop_libero.py"*) ;;
    *) exit 0 ;;                                   # the `--gpus all IMAGE true` probe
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
    plan)
        printf '%s\n' "$@" > "$FAKE_PLAN_ARGV"
        [[ "${FAKE_PLAN_RC:-0}" == 0 ]] || exit "$FAKE_PLAN_RC"
        echo '{"plans": {}, "n_plans": 2, "n_valid": 2, "reasoner": {"vram": {"measured": true, "peak_allocated_gib": 4.06}}}' > "$host_out/plans.json"
        echo PLAN_OK ;;
    run)
        printf '%s\n' "$@" > "$FAKE_RUN_ARGV"
        [[ "${FAKE_RUN_RC:-0}" == 0 ]] || exit "$FAKE_RUN_RC"
        cat > "$host_out/summary.json" <<EOF
{"episodes": 100, "episodes_flat": 50, "episodes_subgoal": 50,
 "libero_success_rate_flat": 0.92, "libero_success_rate_subgoal": 0.84, "n_success_flat": 46, "n_success_subgoal": 42,
 "mean_subgoal_count": 6.2, "mean_subgoals_issued": 4.1, "plan_failures": 0,
 "reasoner_latency_ms": 1390.5, "policy_latency_ms": 151.2,
 "paired": {"complete_pairs": 50, "subgoal_wins": 2, "flat_wins": 6, "same_start_frame": 50},
 "start_frame_mismatches": ${FAKE_MISMATCHES:-0}, "start_state_restored": 100,
 "task_suite": "libero_spatial", "task_ids": [0,1,2,3,4,5,6,7,8,9], "episodes_per_task": 5, "seed": 7,
 "max_episode_steps": 300, "n_action_steps": 8, "steps_per_subgoal_override": null, "mujoco_gl": "egl",
 "policy": "/checkpoints/groot/finetune/groot-n1.7-libero-20k/checkpoint-20000",
 "reasoner": {"model_dir": "/models/cosmos-reason2-2b"}, "harness": "h", "loop_seconds": 1234.5,
 "vram": {"measured": ${FAKE_VRAM:-true}, "peak_allocated_gib": 5.951,
          "reasoner": {"measured": true, "peak_allocated_gib": 4.06}, "policy": {"measured": true, "peak_allocated_gib": 5.951}}}
EOF
        [[ -n "${FAKE_STALE:-}" ]] && touch -d '2020-01-01' "$host_out/summary.json"
        echo LOOP_OK ;;
esac
exit 0
"""
FAKE_TIMEOUT = '#!/usr/bin/env bash\nshift\nexec "$@"\n'
FAKE_TRACK = '#!/usr/bin/env bash\nprintf \'%s\\n\' "$@" > "$FAKE_TRACK"\n'
FAKE_MANIFEST = """models:
  - name: cosmos-reason2-2b
    repo: nvidia/Cosmos-Reason2-2B
    gated: true
    request_url: https://huggingface.co/nvidia/Cosmos-Reason2-2B?fake=manifest
"""
POLICY = "/checkpoints/groot/finetune/groot-n1.7-libero-20k/checkpoint-20000"


def _exe(path, text):
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


@unittest.skipUnless((HERE.parent / "scripts" / "reasoner_loop.sh").is_file(),
                     "needs the repo's scripts/ next to reasoner/ (host checkout)")
class WrapperTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="reasoner_loop_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        scripts = self.tmp / "scripts"
        scripts.mkdir()
        for s in ("reasoner_loop.sh", "groot_serve.sh"):
            shutil.copy(HERE.parent / "scripts" / s, scripts / s)
        _exe(scripts / "track.sh", FAKE_TRACK)
        (self.tmp / "models").mkdir()
        (self.tmp / "models" / "manifest.yaml").write_text(FAKE_MANIFEST)
        (self.tmp / "reasoner").mkdir()
        for f in ("loop_libero.py", "subgoal_plan.py", "subgoals.py"):
            (self.tmp / "reasoner" / f).write_text("# copy\n")
        shim = self.tmp / "shim"
        shim.mkdir()
        _exe(shim / "docker", FAKE_DOCKER)
        _exe(shim / "timeout", FAKE_TIMEOUT)
        self.ck = self.tmp / "checkpoints"
        for d in ("models/libero-assets", "models/cosmos-reason2-2b", "groot/finetune/groot-n1.7-libero-20k/checkpoint-20000"):
            (self.ck / d).mkdir(parents=True)
        (self.ck / "models/cosmos-reason2-2b/config.json").write_text("{}")
        (self.ck / "groot/finetune/groot-n1.7-libero-20k/checkpoint-20000/config.json").write_text("{}")
        self.files = {k: self.tmp / f"{k}.txt" for k in ("plan", "run", "serve", "track")}
        self.env = {**os.environ, "PATH": f"{shim}:{os.environ['PATH']}", "NAS_CHECKPOINTS": str(self.ck),
                    "FAKE_PLAN_ARGV": str(self.files["plan"]), "FAKE_RUN_ARGV": str(self.files["run"]),
                    "FAKE_SERVE_ARGV": str(self.files["serve"]), "FAKE_TRACK": str(self.files["track"])}
        for k in ("FAKE_PLAN_RC", "FAKE_RUN_RC", "FAKE_SERVE_RC", "FAKE_STALE", "FAKE_VRAM", "FAKE_MISMATCHES",
                  "BRAINSTACK_EDGE_BUDGET"):
            self.env.pop(k, None)

    def run_script(self, *args, **env):
        return subprocess.run(["bash", str(self.tmp / "scripts" / "reasoner_loop.sh"), *args], cwd=self.tmp,
                              env={**self.env, **env}, capture_output=True, text=True, timeout=120)

    def argv(self, which):
        p = self.files[which]
        return p.read_text().splitlines() if p.exists() else None

    @staticmethod
    def flag(argv, name):
        return argv[argv.index(name) + 1]

    def test_default_runs_plan_serve_run_and_logs_both_rates(self):
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        plan, serve, run_ = self.argv("plan"), self.argv("serve"), self.argv("run")
        self.assertIsNotNone(plan)
        self.assertIsNotNone(serve)
        self.assertIsNotNone(run_)
        out = "/checkpoints/reasoner/loop/groot-n1.7-libero-20k/checkpoint-20000"
        # plan: GPU, reasoner tree mounted, phase plan, device required
        self.assertIn("--gpus", plan)
        self.assertIn(f"{self.tmp}/reasoner:/opt/brainstack-reasoner:ro", plan)
        self.assertIn("/opt/brainstack-reasoner/loop_libero.py", plan)
        self.assertEqual(self.flag(plan, "--phase"), "plan")
        self.assertEqual(self.flag(plan, "--output"), out)
        self.assertEqual(self.flag(plan, "--episodes"), "5")
        self.assertEqual(self.flag(plan, "--task-suite"), "libero_spatial")
        self.assertEqual(self.flag(plan, "--reasoner-model"), "/models/cosmos-reason2-2b")
        self.assertIn("--require-device", plan)
        self.assertIn("MUJOCO_GL=egl", plan)
        self.assertIn("HF_HUB_OFFLINE=1", plan)
        self.assertNotIn("--network", plan)
        self.assertIn(f"{self.ck}/models:/models:ro", plan)
        # serve: the loop's own container name, the default policy, loopback publish
        self.assertEqual(self.flag(serve, "--name"), "brainstack-groot-serve-loop")
        self.assertEqual(self.flag(serve, "--policy"), POLICY)
        self.assertEqual(self.flag(serve, "-p"), "127.0.0.1:8604:8604")
        self.assertIn("-d", serve)
        # run: host network to reach the published port, GPU for EGL, phase run
        self.assertIn("host", run_)
        self.assertIn("--network", run_)
        self.assertIn("--gpus", run_)
        self.assertEqual(self.flag(run_, "--phase"), "run")
        self.assertEqual(self.flag(run_, "--port"), "8604")
        self.assertEqual(self.flag(run_, "--host"), "127.0.0.1")
        self.assertEqual(self.flag(run_, "--output"), out)
        self.assertNotIn("--require-device", run_)
        # tracked
        t = self.argv("track")
        self.assertEqual(self.flag(t, "--run-name"), "reasoner-libero-loop")
        self.assertEqual(self.flag(t, "--phase"), "5")
        for m in ("--metric=libero_success_rate_flat=0.9200", "--metric=libero_success_rate_subgoal=0.8400",
                  "--metric=vram_peak_gib=5.951", "--metric=mean_subgoal_count=6.2", "--metric=reasoner_latency_ms=1390.5",
                  "--metric=policy_latency_ms=151.2", "--metric=plan_failures=0", "--metric=paired_subgoal_wins=2",
                  "--metric=vram_peak_gib_reasoner=4.06", "--metric=vram_peak_gib_policy=5.951",
                  "--metric=start_frame_mismatches=0", "--metric=start_state_restored=100",
                  f"--param=policy={POLICY}", "--param=env=libero/libero_spatial", "--param=switching=fixed-budget",
                  "--param=finetuned=true"):
            self.assertIn(m, t, t)
        self.assertIn("REASONER_LOOP_OK", r.stdout)
        self.assertIn("flat 0.9200 vs subgoal 0.8400", r.stdout)
        self.assertNotIn("start_frame_mismatches", r.stderr)
        self.assertTrue((self.tmp / "logs").is_dir())

    def stage_edge_recorder(self):
        (self.tmp / "groot").mkdir(exist_ok=True)
        shutil.copy(HERE.parent / "groot" / "edge_recorder.py", self.tmp / "groot" / "edge_recorder.py")

    def test_edge_budget_caps_the_reasoner_and_the_server_and_reaches_the_run(self):
        r = self.run_script("--edge-budget")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        out = "/checkpoints/reasoner/loop/groot-n1.7-libero-20k/checkpoint-20000"
        plan, serve, run_ = self.argv("plan"), self.argv("serve"), self.argv("run")
        self.assertIn("--edge-budget", plan)
        self.assertIn("--edge-budget", run_)
        self.assertIn("--edge-budget", serve)
        self.assertEqual(self.flag(serve, "--edge-record"), f"{out}/edge_budget_policy.json")
        self.assertEqual(self.flag(serve, "-p"), "127.0.0.1:8604:8604")       # still loopback only
        r = self.run_script("--overwrite", BRAINSTACK_EDGE_BUDGET="1")           # the env switch
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("--edge-budget", self.argv("serve"))

    def test_without_edge_budget_nothing_is_capped(self):
        env = {k: v for k, v in self.env.items() if k != "BRAINSTACK_EDGE_BUDGET"}
        self.env = env
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        for which in ("plan", "serve", "run"):
            self.assertNotIn("--edge-budget", self.argv(which))

    def test_a_reasoner_that_does_not_fit_is_logged_as_fits_0_and_exits_3(self):
        self.stage_edge_recorder()
        out = self.ck / "reasoner/loop/groot-n1.7-libero-20k/checkpoint-20000"
        out.mkdir(parents=True)
        record = out / "edge_budget_reasoner.json"
        record.write_text(json.dumps({"fits_jetson_budget": False, "edge": {"tracking": {
            "metrics": {"fits_jetson_budget": 0.0},
            "tags": {"device": "rtx5090", "latency_kind": "measured", "edge_budget": "true"}}}}))
        future = time.time() + 600                    # "written during this run"
        os.utime(record, (future, future))
        r = self.run_script("--edge-budget", FAKE_PLAN_RC="3")
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertIn("REASONER_LOOP_DOES_NOT_FIT", r.stdout)
        self.assertIsNone(self.argv("serve"))         # nothing after the plan phase ran
        self.assertIsNone(self.argv("run"))
        t = self.argv("track")
        self.assertIn("--metric=fits_jetson_budget=0.0", t)
        self.assertIn("--tag=device=rtx5090", t)
        self.assertIn("--param=does_not_fit_phase=plan", t)
        self.assertEqual(self.flag(t, "--status"), "fail")

    def test_exit_3_without_a_fresh_record_or_without_the_flag_is_a_failure(self):
        self.stage_edge_recorder()
        r = self.run_script("--edge-budget", FAKE_PLAN_RC="3")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIsNone(self.argv("track"))
        r = self.run_script(FAKE_PLAN_RC="3")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)

    def test_start_frame_mismatches_are_logged_and_warned_about(self):
        r = self.run_script(FAKE_MISMATCHES="3")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("--metric=start_frame_mismatches=3", self.argv("track"))
        self.assertIn("WARNING: start_frame_mismatches=3", r.stderr)

    def test_passthrough_and_osmesa_and_override(self):
        # A port the kernel just handed out, not a literal: the wrapper's preflight refuses a
        # busy host port, and 8605 (used here before) is JupyterLab's (`make notebooks`).
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = str(probe.getsockname()[1])
        r = self.run_script("--episodes", "2", "--tasks", "0,3", "--steps-per-subgoal", "40", "--seed", "11",
                            "--mujoco-gl", "osmesa", "--port", port, "--max-new-tokens", "256",
                            "--policy", "/checkpoints/groot/finetune/groot-n1.7-libero-20k/checkpoint-20000",
                            "--output", "/checkpoints/reasoner/loop/custom")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        plan, run_, serve = self.argv("plan"), self.argv("run"), self.argv("serve")
        for argv in (plan, run_):
            self.assertEqual(self.flag(argv, "--episodes"), "2")
            self.assertEqual(self.flag(argv, "--tasks"), "0,3")
            self.assertEqual(self.flag(argv, "--steps-per-subgoal"), "40")
            self.assertEqual(self.flag(argv, "--seed"), "11")
            self.assertEqual(self.flag(argv, "--max-new-tokens"), "256")
            self.assertEqual(self.flag(argv, "--output"), "/checkpoints/reasoner/loop/custom")
            self.assertIn("MUJOCO_GL=osmesa", argv)
            self.assertIn("PYOPENGL_PLATFORM=osmesa", argv)
        self.assertEqual(self.flag(run_, "--port"), port)
        self.assertEqual(self.flag(serve, "-p"), f"127.0.0.1:{port}:8604")

    def test_video_flags_reach_plan_and_run_containers(self):
        out = "/checkpoints/reasoner/loop/groot-n1.7-libero-20k/checkpoint-20000"
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        for which in ("plan", "run"):  # default: the loop decides <output>/videos
            argv = self.argv(which)
            self.assertNotIn("--video-dir", argv)
            self.assertNotIn("--no-video", argv)
        self.assertIn(f"videos:   {out}/videos", self.run_script("--dry-run").stdout)

    def test_video_dir_and_no_video_plumbed(self):
        r = self.run_script("--video-dir", "/checkpoints/reasoner/loop/vids", "--overwrite")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.flag(self.argv("run"), "--video-dir"), "/checkpoints/reasoner/loop/vids")
        self.assertEqual(self.flag(self.argv("plan"), "--video-dir"), "/checkpoints/reasoner/loop/vids")
        r = self.run_script("--no-video", "--overwrite")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("--no-video", self.argv("run"))
        self.assertNotIn("--video-dir", self.argv("run"))
        self.assertIn("videos:   off", self.run_script("--dry-run", "--no-video").stdout)

    def test_dry_run_runs_nothing_and_exits_0_even_when_blocked(self):
        shutil.rmtree(self.ck / "models/cosmos-reason2-2b")
        r = self.run_script("--dry-run")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIsNone(self.argv("plan"))
        self.assertIsNone(self.argv("serve"))
        self.assertIsNone(self.argv("run"))
        self.assertIsNone(self.argv("track"))
        self.assertIn("DRY_RUN_OK", r.stdout)
        self.assertIn("MISSING  reasoner weights", r.stdout)
        self.assertIn("preconditions not met", r.stdout)
        self.assertIn("1. plan:", r.stdout)
        self.assertIn("2. serve:", r.stdout)
        self.assertIn("3. run:", r.stdout)
        self.assertIn("/opt/brainstack-reasoner/loop_libero.py", r.stdout)
        self.assertIn("robolab-job start reasoner-loop --gpu", r.stdout)

    def test_dry_run_all_met(self):
        r = self.run_script("--dry-run")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("all preconditions met", r.stdout)

    def test_missing_reasoner_weights_is_blocked_with_request_url(self):
        shutil.rmtree(self.ck / "models/cosmos-reason2-2b")
        r = self.run_script()
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("BLOCKED", r.stderr)
        self.assertIn("request_url: https://huggingface.co/nvidia/Cosmos-Reason2-2B?fake=manifest", r.stderr)
        self.assertIsNone(self.argv("plan"))

    def test_missing_policy_or_assets_is_a_precondition(self):
        shutil.rmtree(self.ck / "models/libero-assets")
        r = self.run_script()
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("LIBERO assets", r.stdout)
        r = self.run_script("--policy", "/checkpoints/groot/finetune/nope/checkpoint-1")
        self.assertEqual(r.returncode, 2)

    def test_existing_summary_refused_unless_overwrite(self):
        out = self.ck / "reasoner/loop/groot-n1.7-libero-20k/checkpoint-20000"
        out.mkdir(parents=True)
        (out / "summary.json").write_text("{}")
        r = self.run_script()
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIsNone(self.argv("plan"))
        r = self.run_script("--overwrite")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("--overwrite", self.argv("plan"))
        self.assertIn("--overwrite", self.argv("run"))

    def test_port_in_use_is_a_precondition(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        self.addCleanup(s.close)
        port = s.getsockname()[1]
        r = self.run_script("--port", str(port))
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn(f"127.0.0.1:{port} free", r.stdout)
        self.assertIsNone(self.argv("plan"))
        # --phase plan does not need the port
        r = self.run_script("--port", str(port), "--phase", "plan")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_phase_plan_only_and_phase_run_only(self):
        r = self.run_script("--phase", "plan")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIsNotNone(self.argv("plan"))
        self.assertIsNone(self.argv("serve"))
        self.assertIsNone(self.argv("run"))
        self.assertIsNone(self.argv("track"))
        self.assertIn("PLAN_DONE", r.stdout)
        for f in self.files.values():
            f.unlink(missing_ok=True)
        r = self.run_script("--phase", "run")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIsNone(self.argv("plan"))
        self.assertIsNotNone(self.argv("serve"))
        self.assertIsNotNone(self.argv("run"))
        self.assertIsNotNone(self.argv("track"))

    def test_plan_failure_stops_before_the_server(self):
        r = self.run_script(FAKE_PLAN_RC="1")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIsNone(self.argv("serve"))
        self.assertIn("plan phase FAILED", r.stderr)
        r = self.run_script(FAKE_PLAN_RC="2")
        self.assertEqual(r.returncode, 2)

    def test_server_failure_and_run_failure_are_not_logged(self):
        r = self.run_script(FAKE_SERVE_RC="1")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIsNone(self.argv("run"))
        self.assertIsNone(self.argv("track"))
        r = self.run_script(FAKE_RUN_RC="1")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIsNone(self.argv("track"))

    def test_stale_or_unmeasured_summary_is_refused(self):
        r = self.run_script(FAKE_STALE="1")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("does not describe this run", r.stderr)
        self.assertIsNone(self.argv("track"))
        shutil.rmtree(self.ck / "reasoner")  # the stale summary the fake run left behind
        r = self.run_script(FAKE_VRAM="false")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIsNone(self.argv("track"))

    def test_bad_arguments(self):
        self.assertEqual(self.run_script("--mujoco-gl", "glfw").returncode, 2)
        self.assertEqual(self.run_script("--phase", "x").returncode, 2)
        self.assertEqual(self.run_script("--suite", "nope").returncode, 2)
        self.assertEqual(self.run_script("--episodes", "0").returncode, 2)
        self.assertEqual(self.run_script("--port", "99999").returncode, 2)
        self.assertEqual(self.run_script("--bogus").returncode, 2)
        self.assertEqual(self.run_script("--help").returncode, 0)


# --------------------------------------------------------------------------- #
def _in_groot_image() -> bool:
    try:
        import gr00t  # noqa: F401
        import zmq  # noqa: F401
        import libero  # noqa: F401
    except ImportError:
        return False
    return os.path.isdir(os.environ.get("LIBERO_ASSETS", "/models/libero-assets")) and \
        os.path.isfile(os.path.join(ll.GROOT_DIR, "test_policy_client_offline.py"))


@unittest.skipUnless(_in_groot_image(), "needs brainstack-groot with /models/libero-assets mounted")
class LiberoStubServerIntegrationTest(unittest.TestCase):
    """The real LiberoEnv (osmesa) stepped by run_episode through the real ZMQ protocol to a stub policy."""

    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("MUJOCO_GL", "osmesa")
        os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
        sys.path.insert(0, ll.GROOT_DIR)
        import policy_client as pc
        import test_policy_client_offline as proto

        class RecordingStub(proto.StubPolicy):
            def __init__(self):
                super().__init__()
                self.texts = []

            def get_action(self, observation, options=None):
                self.texts.append(observation["language"][ll.LANGUAGE_KEY][0][0])
                return super().get_action(observation, options)

        cls.pc = pc
        cls.stub = RecordingStub()
        cls.server = proto.StubServer(cls.stub)
        cls.suite = ll.load_suite("libero_spatial")
        cls.task = cls.suite.get_task(0)
        cls.env = ll.make_env(cls.task)

    @classmethod
    def tearDownClass(cls):
        cls.env.close()
        cls.server.stop()

    def test_flat_and_subgoal_episodes_share_the_seeded_start_and_switch_once(self):
        with self.server.client(timeout_ms=20000) as client:
            info = client.info()
            kw = dict(instruction=self.task.language, seed=ll.episode_seed(7, 0, 0), max_steps=16, n_action_steps=8,
                      action_keys=info["modality"]["action"], state_keys=info["modality"]["state"],
                      video_keys=info["modality"]["video"], action_horizon=int(info["action_horizon"]))
            self.stub.texts.clear()
            flat = ll.run_episode(self.env, client, mode="flat", subgoals=None, **kw)
            self.assertEqual(self.stub.texts, [self.task.language] * 2)
            self.stub.texts.clear()
            sub = ll.run_episode(self.env, client, mode="subgoal", subgoals=SUBGOALS[:2], **kw)
            self.assertEqual(self.stub.texts, [SUBGOALS[0], SUBGOALS[1]])
        for r in (flat, sub):
            self.assertFalse(r["success"])  # a constant stub action does not solve LIBERO
            self.assertEqual(r["steps"], 16)
            self.assertEqual(r["chunk_requests"], 2)
            self.assertFalse(r["terminated_early"])
        self.assertEqual(flat["start_frame_sha256"], sub["start_frame_sha256"])
        self.assertEqual([s["step"] for s in sub["switches"]], [0, 8])
        self.assertEqual(sub["schedule"]["budget_steps"], 8)
        self.assertEqual(self.stub.resets, 2)

    def test_saved_start_state_restores_the_planned_frame_for_both_modes_on_task_4(self):
        """libero_spatial task 4 (top drawer) is the scene whose seeded reset does not come back.

        Plan-phase side: reset(seed), keep the frame sha and the state, through the
        sidecar file. Run-phase side: another seed's reset in between, then both
        modes restored — each must start on the planned frame.
        """
        task = self.suite.get_task(4)
        env = ll.make_env(task)
        tmp = Path(tempfile.mkdtemp(prefix="reasoner_state_"))
        self.addCleanup(shutil.rmtree, tmp, True)
        self.addCleanup(env.close)
        seed = ll.episode_seed(7, 4, 0)
        obs, _ = env.reset(seed=seed)
        planned = ll.frame_sha256(obs["video.image"])
        state = ll.capture_start_state(env)
        self.assertEqual(state["body_pos"].shape[1], 3)
        self.assertEqual(state["body_quat"].shape, (state["body_pos"].shape[0], 4))
        path = tmp / "task04.state.npz"
        plan = {"start_state": str(path), "start_state_sha256": ll.save_start_state(str(path), state)}
        state = ll.load_start_state(plan)
        env.reset(seed=seed + 1)  # leave the planned scene
        with self.server.client(timeout_ms=20000) as client:
            info = client.info()
            kw = dict(instruction=task.language, seed=seed, max_steps=8, n_action_steps=8,
                      action_keys=info["modality"]["action"], state_keys=info["modality"]["state"],
                      video_keys=info["modality"]["video"], action_horizon=int(info["action_horizon"]),
                      start_state=state, planned_frame_sha256=planned)
            flat = ll.run_episode(env, client, mode="flat", subgoals=None, **kw)
            sub = ll.run_episode(env, client, mode="subgoal", subgoals=SUBGOALS[:2], **kw)
        for r in (flat, sub):
            self.assertTrue(r["start_state_restored"])
            self.assertEqual(r["start_frame_sha256"], planned)
            self.assertTrue(r["start_frame_match"])
            self.assertEqual(r["steps"], 8)
        # and the sim itself is back where it was planned, fixtures included
        obs, _ = ll.restore_start_state(env, state)
        now = ll.capture_start_state(env)
        for k in ll.START_STATE_FIELDS:
            self.assertTrue(np.array_equal(now[k], state[k]), k)
        self.assertEqual(ll.frame_sha256(obs["video.image"]), planned)

    def test_start_frame_hash_is_reproducible_and_seed_sensitive(self):
        a, _ = self.env.reset(seed=1007)
        b, _ = self.env.reset(seed=1007)
        c, _ = self.env.reset(seed=1008)
        self.assertEqual(ll.frame_sha256(a["video.image"]), ll.frame_sha256(b["video.image"]))
        self.assertNotEqual(ll.frame_sha256(a["video.image"]), ll.frame_sha256(c["video.image"]))
        self.assertEqual(a["video.image"].shape, (256, 256, 3))


# --------------------------------------------------------------------------- #
class _Result(unittest.TextTestResult):
    def addSuccess(self, test):
        super().addSuccess(test)
        print(f"  ok {test.id().rsplit('.', 1)[-1]}")

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        print(f"  skip {test.id().rsplit('.', 1)[-1]} ({reason})")


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(resultclass=_Result, verbosity=0, stream=open(os.devnull, "w"))
    res = runner.run(suite)
    for test, tb in res.failures + res.errors:
        print(f"  FAIL {test.id().rsplit('.', 1)[-1]}\n{tb}")
    failed = len(res.failures) + len(res.errors)
    passed = res.testsRun - failed - len(res.skipped)
    print(f"loop: {failed} failed, {passed} passed" + (f", {len(res.skipped)} skipped" if res.skipped else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
