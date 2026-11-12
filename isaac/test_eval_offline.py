#!/usr/bin/env python3
"""Offline tests for the Z1 closed-loop eval — fakes, no Isaac, no GPU, no torch.

`z1_eval.py` boots Kit; what an eval MEANS is `eval_loop.py`, and that is what
runs here: the loop against a toy sim, success scoring at the tolerance, the
blank-frame -> harness-failure rule, the summary and tracking schema, the wire
protocol to the policy server over a real loopback socket, and the server's
handler over a stub policy.

Needs numpy only (PIL for one resize, OpenCV or imageio-ffmpeg for the one real
mp4 — skipped when neither is there).

    python isaac/test_eval_offline.py
"""

from __future__ import annotations

import ast
import io
import json
import math
import os
import sys
import tempfile
import threading
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import domain_randomization as dr  # noqa: E402
import eval_loop as loop  # noqa: E402
import policy_wire  # noqa: E402
import push_task as pt  # noqa: E402
import smolvla_server  # noqa: E402
import z1_urdf  # noqa: E402

FRAMES = 120
RES = (64, 48)   # (width, height), non-square so a swap fails loudly


def _cfg(tmp=None, **over) -> loop.EvalConfig:
    cfg = loop.EvalConfig(episodes=3, frames=FRAMES, camera_res=RES, image_res=(32, 24), **over)
    cfg.output = str(tmp) if tmp is not None else loop.default_output(cfg)
    return cfg


def _limits(gripper: bool = False):
    lim, names = z1_urdf.joint_limits(gripper=gripper), z1_urdf.joint_names(gripper)
    return [lim[n][0] for n in names], [lim[n][1] for n in names]


class ToyEnv:
    """A perfectly tracking arm and a quasi-static cube (a disk the tool's disk
    shoves out of its way) behind the env interface `eval_loop` drives.

    `blanks` scripts the camera: `{(episode_number, frame): n}` makes the next
    `n` readbacks of that instant black (frame -1 = the reset frame)."""

    def __init__(self, gripper: bool = False, blanks: dict | None = None, flat: int = 0) -> None:
        self.gripper = gripper
        self.kin = pt.Z1Kinematics(gripper=gripper)
        self.n = 7 if gripper else 6
        self.home = np.zeros(self.n, dtype=np.float32)
        self.blanks, self.flat = dict(blanks or {}), flat
        self.episode, self.t = -1, loop.RESET_FRAME
        self.resets, self.steps, self.rerenders, self.commands = 0, 0, 0, []

    def _frame(self):
        left = self.blanks.get((self.episode, self.t), 0)
        if left:
            self.blanks[(self.episode, self.t)] = left - 1
            return np.full((RES[1], RES[0], 4), self.flat, dtype=np.uint8)   # RGBA, one flat colour
        frame = np.zeros((RES[1], RES[0], 4), dtype=np.uint8)
        frame[..., 3] = 255
        frame[::2, ::2, :3] = 200
        u = int(np.clip(self.cube[0] * 100, 0, RES[0] - 1))
        frame[:, u, 0] = 255          # the scene shows in the picture
        return frame

    def _measure(self):
        pose = lambda xy: np.array([xy[0], xy[1], self.half, 1, 0, 0, 0], dtype=np.float32)  # noqa: E731
        return {"joint_positions": self.q.copy(), "joint_velocities": np.zeros(self.n, np.float32),
                "cube_0": pose(self.cube), "cube_1": pose(self.cube1)}

    def reset(self, randomization, warmup_budget):
        self.episode, self.t, self.resets = self.episode + 1, loop.RESET_FRAME, self.resets + 1
        c0, c1 = randomization["cubes"][:2]
        self.cube = np.array(c0["position_xy_m"], dtype=float)
        self.cube1 = np.array(c1["position_xy_m"], dtype=float)
        self.half, self.size = c0["size_m"] / 2.0, c0["size_m"]
        self.q = self.home.copy()
        return self._frame(), self._measure()

    def step(self, positions, velocities):
        self.t, self.steps = self.t + 1, self.steps + 1
        self.q = np.asarray(positions, dtype=np.float32).copy()
        self.commands.append(self.q.copy())
        tip, _ = self.kin.tool(self.q[:6].astype(float))
        tilt, _ = pt.tool_pose_for(float(np.linalg.norm(tip[:2])), self.kin.tool_radius)
        reach = self.half + self.kin.tool_radius * math.cos(tilt)
        if tip[2] < self.size:
            gap = self.cube - tip[:2]
            if np.linalg.norm(gap) < reach:
                self.cube = tip[:2] + gap / np.linalg.norm(gap) * reach
        return self._frame(), self._measure()

    def rerender(self):
        self.rerenders += 1
        return self._frame()


class ScriptedEnv(ToyEnv):
    """A cube that ignores the arm and follows `distances` from the goal, one
    per frame — to pin the scoring, not the physics."""

    def __init__(self, distances, **kw) -> None:
        super().__init__(**kw)
        self.distances = list(distances)

    def reset(self, randomization, warmup_budget):
        out = super().reset(randomization, warmup_budget)
        self.goal = np.array(randomization["goal"]["position_m"][:2])
        return out

    def step(self, positions, velocities):
        frame, _ = super().step(positions, velocities)
        self.cube = self.goal + np.array([-self.distances[min(self.t, len(self.distances) - 1)], 0.0])
        return frame, self._measure()


class HoldPolicy:
    """Commands a fixed pose; records what it was shown."""

    kind = "checkpoint"

    def __init__(self, n: int = 6, value: float = 0.1, bad_at: int | None = None,
                 bad=None, fail_at: int | None = None) -> None:
        self.n, self.value, self.bad_at, self.bad, self.fail_at = n, value, bad_at, bad, fail_at
        self.resets, self.seen = 0, []

    def info(self):
        return {}

    def reset(self, home, randomization):
        self.resets += 1

    def act(self, i, obs):
        self.seen.append((i, {k: v.copy() for k, v in obs.items()}))
        if self.fail_at == i:
            raise loop.PolicyUnavailable("server went away")
        if self.bad_at == i:
            return self.bad, None
        return np.full(self.n, self.value, dtype=np.float32), None

    def episode_info(self):
        return {}

    def close(self):
        pass


class FakeVideo:
    made: list = []

    def __init__(self, path, fps) -> None:
        self.path, self.fps, self.codec, self.frames, self.shapes = Path(path), fps, "fake", 0, set()
        FakeVideo.made.append(self)

    def add(self, frame):
        self.frames += 1
        self.shapes.add(np.asarray(frame).shape)

    def close(self):
        return self.frames


def _sample(episode: int = 0, split: str = "id") -> dict:
    return dr.sample_eval(split, dr.eval_run_seed(0), episode, task="push")


# ------------------------------------------------------------------- config
def test_config_defaults_and_knobs():
    cfg = loop.resolve_config({})
    assert (cfg.policy, cfg.label, cfg.policy_kind) == ("expert", "expert", "expert")
    assert (cfg.episodes, cfg.split, cfg.frames, cfg.fps) == (10, "id", 180, 30)
    assert cfg.frames == pt.DEFAULT_FRAMES["push"], "the eval horizon is the harvest's"
    assert cfg.video is True and cfg.overwrite is False and cfg.gripper_flag is False
    assert cfg.image_res == (256, 256) and cfg.camera_res == (512, 512)
    assert cfg.output == "/checkpoints/isaac/eval/expert_id_seed0"
    assert loop.run_name(cfg) == "isaac-eval-expert-id"

    ckpt = "/checkpoints/phase0-lerobot/z1-push-proof/checkpoints/last/pretrained_model"
    cfg = loop.resolve_config({
        "Z1_EVAL_POLICY": ckpt, "Z1_EVAL_EPISODES": "4", "Z1_EVAL_SPLIT": "SHIFT",
        "Z1_EVAL_SEED": "3", "Z1_EVAL_FRAMES": "90", "Z1_EVAL_VIDEO": "0",
        "Z1_EVAL_OVERWRITE": "1", "Z1_GRIPPER": "1", "Z1_EVAL_INJECT_BLANK": "1:20, 2:-1",
        "Z1_EVAL_IMAGE_RES": "128x96"})
    assert cfg.policy_kind == "checkpoint" and cfg.label == "z1-push-proof-last"
    assert (cfg.episodes, cfg.split, cfg.frames) == (4, "shift", 90)
    assert cfg.video is False and cfg.overwrite is True and cfg.gripper_flag is True
    assert cfg.inject_blank == {1: 20, 2: -1} and cfg.image_res == (128, 96)
    assert cfg.output == "/checkpoints/isaac/eval/z1-push-proof-last_shift_seed3"
    assert loop.run_name(cfg) == "isaac-eval-z1-push-proof-last-shift"
    assert loop.resolve_config({"Z1_EVAL_OUTPUT": "/checkpoints/x"}).output == "/checkpoints/x"
    assert loop.resolve_config({"Z1_EVAL_POLICY_LABEL": "my run"}).label == "my-run"
    assert loop.policy_label("/models/smolvla-450m") == "smolvla-450m"

    for bad in ({"Z1_EVAL_SPLIT": "ood"}, {"Z1_EVAL_EPISODES": "0"}, {"Z1_EVAL_EPISODES": "ten"},
                {"Z1_EVAL_SEED": "x"}, {"Z1_EVAL_INJECT_BLANK": "3"}, {"Z1_EVAL_FRAMES": "-1"}):
        try:
            loop.resolve_config(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad} must be rejected")


def test_eval_seed_comes_from_the_eval_namespace():
    """The eval never draws a harvest scene: its run seed is `dr.resolve_eval_seed`
    (fixed index 0 by default) and every episode is `dr.sample_eval`."""
    cfg = loop.resolve_config({})
    assert cfg.run_seed == dr.eval_run_seed(0) and cfg.seed_index == 0 and cfg.seed_source == "default"
    assert dr.is_eval_seed(cfg.run_seed)
    cfg = loop.resolve_config({"Z1_EVAL_SEED": "5", "Z1_HARVEST_SEED": "1"})
    assert cfg.run_seed == dr.EVAL_SEED_BASE + 5 and cfg.seed_source == "env"
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _cfg(tmp, split="shift")
        cfg.episodes = 2
        lines = []
        summary = loop.run_eval(ToyEnv(), HoldPolicy(), cfg, False, log=lines.append,
                                video_factory=FakeVideo)
        for episode in range(2):
            record = json.loads((Path(tmp) / "episodes" / f"episode_{episode:03d}.json").read_text())
            assert record["randomization"] == json.loads(json.dumps(
                dr.sample_eval("shift", cfg.run_seed, episode, task="push")))
            assert record["randomization"]["episode_seed"] >= dr.EVAL_SEED_BASE
        assert sum(l.startswith("DR ep") and l.endswith("split=shift") for l in lines) == 2
        assert summary["seed"] == {"run_seed": cfg.run_seed, "index": 0, "source": "default"}


def test_gripper_follows_the_checkpoint_state_dim():
    plain, flagged = loop.EvalConfig(), loop.EvalConfig(gripper_flag=True)
    assert loop.resolve_gripper(plain, {}) is False                      # expert, default
    assert loop.resolve_gripper(flagged, None) is True                   # expert, --gripper
    assert loop.resolve_gripper(plain, {"state_dim": 12, "action_dim": 6}) is False
    assert loop.resolve_gripper(plain, {"state_dim": 7, "action_dim": 7}) is True
    assert loop.resolve_gripper(flagged, {"state_dim": 7}) is True
    for cfg, info in ((flagged, {"state_dim": 12}), (plain, {"state_dim": 8}),
                      (plain, {"state_dim": 12, "action_dim": 7}),
                      (plain, {"state_dim": 7, "action_dim": 6})):
        try:
            loop.resolve_gripper(cfg, info)
        except ValueError:
            continue
        raise AssertionError(f"{info} with gripper_flag={cfg.gripper_flag} must be rejected")


# ------------------------------------------------------------- observations
def test_observation_uses_the_harvest_keys_and_shapes():
    """The policy sees what its training data held: `harvest_features("push")`
    names and shapes, plus the camera image under the harvest's key."""
    for gripper in (False, True):
        env = ToyEnv(gripper=gripper)
        r = _sample()
        frame, measurement = env.reset(r, 0)
        obs = loop.build_observation(frame, measurement, r["goal"]["position_m"], gripper, (32, 24))
        features = pt.harvest_features("push", z1_urdf.joint_names(gripper), gripper=gripper)
        expected = {k for k in features if k.startswith("observation.")} | {loop.IMAGE_KEY}
        assert set(obs) == expected, (gripper, sorted(obs))
        for key in expected - {loop.IMAGE_KEY}:
            assert obs[key].shape == tuple(features[key]["shape"]), key
            assert obs[key].dtype == np.float32, key
        assert obs[loop.IMAGE_KEY].shape == (24, 32, 3) and obs[loop.IMAGE_KEY].dtype == np.uint8
        assert np.allclose(obs[loop.ENV_STATE_KEY][14:], r["goal"]["position_m"])
        assert np.allclose(obs[loop.ENV_STATE_KEY][:2], r["cubes"][0]["position_xy_m"])
    assert loop.IMAGE_KEY == "observation.images.harvest_camera"
    assert '"observation.images.harvest_camera"' in (HERE / "z1_harvest.py").read_text()


# ------------------------------------------------------------------ the loop
def test_loop_is_closed_and_runs_the_fixed_horizon():
    """policy -> command -> step -> observation -> policy: frame i's observation
    is the measurement after frame i-1's command, the policy is reset once and
    asked exactly `frames` times, and commands are clipped to the joint limits."""
    env, policy = ToyEnv(), HoldPolicy(value=9.0)        # 9 rad is past every limit
    cfg = _cfg()
    lower, upper = _limits()
    video = FakeVideo("/nowhere/episode_000.mp4", 30)
    record = loop.run_episode(env, policy, _sample(), cfg, 0, False, (lower, upper), video)
    assert policy.resets == 1 and env.resets == 1
    assert [i for i, _ in policy.seen] == list(range(FRAMES)) and env.steps == FRAMES
    assert np.allclose(policy.seen[0][1][loop.STATE_KEY][:6], env.home)   # the reset state
    for i in (1, 2, FRAMES - 1):
        assert np.allclose(policy.seen[i][1][loop.STATE_KEY][:6], env.commands[i - 1])
    assert np.allclose(env.commands[0], upper) and record["actions_clipped"] == FRAMES
    assert record["frames_run"] == FRAMES and record["outcome"] == loop.POLICY_FAILURE
    assert record["failure_reason"] == loop.GOAL_NOT_REACHED
    # The reset frame + one per step, the camera readback at camera resolution
    # (Mp4Writer drops the alpha channel).
    assert video.frames == FRAMES + 1 and {s[:2] for s in video.shapes} == {(RES[1], RES[0])}
    assert record["video_frames"] == FRAMES + 1 and record["video"].endswith("episode_000.mp4")
    assert record["policy_ms_mean"] is not None and record["rerenders"] == 0


def test_expert_scores_on_the_toy_scene_on_both_splits():
    """The harness check: the scripted expert, driven through the eval loop
    exactly as the harvest drives it, pushes the cube onto the goal."""
    for split in dr.EVAL_SPLITS:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _cfg(tmp, split=split)
            env = ToyEnv()
            summary = loop.run_eval(env, loop.ExpertPolicy(False, cfg.frames, cfg.fps), cfg, False,
                                    log=lambda *_: None, video_factory=FakeVideo)
            assert summary["outcomes"] == [loop.SUCCESS] * 3, (split, summary["final_goal_distances_m"])
            assert summary[loop.METRIC] == 1.0 and summary["counts"]["scored"] == 3
            assert max(summary["final_goal_distances_m"]) <= pt.SUCCESS_TOL_M
            record = json.loads((Path(tmp) / "episodes" / "episode_001.json").read_text())
            assert record["success"] is True and record["policy_info"]["final_phase"] == "hold"
            assert record["initial_goal_distance_m"] >= 0.10 and record["ever_within_tolerance"]
            assert env.resets == 3 and env.steps == 3 * FRAMES


def test_expert_with_the_gripper_commands_seven_joints():
    env = ToyEnv(gripper=True)
    cfg = _cfg()
    policy = loop.ExpertPolicy(True, cfg.frames, cfg.fps)
    record = loop.run_episode(env, policy, _sample(), cfg, 0, True, _limits(True))
    assert record["outcome"] == loop.SUCCESS, record["detail"]
    commands = np.array(env.commands)
    assert commands.shape == (FRAMES, 7)
    assert commands[:, 6].min() < -0.5 and commands[-1, 6] == 0.0   # the jaw gesture


# ------------------------------------------------- the drive: velocity feedforward
class RateEnv(ToyEnv):
    """The toy scene, remembering the velocity target each step was handed."""

    def __init__(self, **kw) -> None:
        super().__init__(**kw)
        self.velocities = []

    def step(self, positions, velocities):
        self.velocities.append(None if velocities is None else np.asarray(velocities).copy())
        return super().step(positions, velocities)


class RampPolicy(HoldPolicy):
    """A checkpoint-shaped policy: joint2 ramps `step` rad per frame, no velocity returned."""

    def __init__(self, step: float = 0.02, jump_at: int | None = None) -> None:
        super().__init__()
        self.step, self.jump_at = step, jump_at

    def act(self, i, obs):
        action = np.zeros(self.n, dtype=np.float32)
        action[1] = 0.5 + self.step * i + (9.0 if self.jump_at is not None and i >= self.jump_at else 0.0)
        return action, None


def test_feedforward_knob_defaults_to_the_difference():
    assert loop.resolve_config({}).feedforward == "difference" == loop.EvalConfig().feedforward
    assert loop.resolve_config({"Z1_EVAL_FEEDFORWARD": "NONE"}).feedforward == "none"
    try:
        loop.resolve_config({"Z1_EVAL_FEEDFORWARD": "velocity"})
    except ValueError as exc:
        assert "Z1_EVAL_FEEDFORWARD" in str(exc)
    else:
        raise AssertionError("an unknown feedforward mode must be rejected")


def test_checkpoint_commands_carry_the_difference_to_the_previous_command():
    """A served checkpoint returns positions only (`RemotePolicy.act` -> velocity
    None). The harvest it was trained on drove position + the reference's rate, so
    the loop sends the command's own rate: (command[t] - command[t-1]) * fps."""
    cfg = _cfg()
    env = RateEnv()
    record = loop.run_episode(env, RampPolicy(), _sample(), cfg, 0, False, _limits())
    rates = np.stack(env.velocities)
    assert rates.shape == (FRAMES, 6) and rates.dtype == np.float32
    assert np.allclose(rates[0], 0.0), "nothing to difference on the first frame"
    assert np.allclose(rates[1:, 1], 0.02 * cfg.fps, atol=1e-4) and np.allclose(np.delete(rates, 1, axis=1), 0.0)
    assert record["feedforward"] == "difference" and abs(record["feedforward_peak_rad_s"] - 0.6) < 1e-3
    # the rate is of what was COMMANDED (clipped), and never above the joint velocity limit
    env = RateEnv()
    loop.run_episode(env, RampPolicy(jump_at=5), _sample(), cfg, 0, False, _limits())
    rates, commands = np.stack(env.velocities), np.stack(env.commands)
    assert np.allclose(rates[1:, 1], np.clip((commands[1:, 1] - commands[:-1, 1]) * cfg.fps,
                                             -loop.FEEDFORWARD_MAX_RAD_S, loop.FEEDFORWARD_MAX_RAD_S), atol=1e-4)
    assert rates.max() == np.float32(loop.FEEDFORWARD_MAX_RAD_S) and np.allclose(rates[7:], 0.0)
    # Z1_EVAL_FEEDFORWARD=none: the position-only drive, as before
    off = _cfg(feedforward="none")
    env = RateEnv()
    record = loop.run_episode(env, RampPolicy(), _sample(), off, 0, False, _limits())
    assert env.velocities == [None] * FRAMES
    assert record["feedforward"] == "none" and record["feedforward_peak_rad_s"] is None


def test_expert_keeps_its_own_velocity_whatever_the_knob_says():
    """`make isaac.eval --policy expert` is driven exactly as before: the expert's
    own feedforward reaches the drives untouched, in both modes."""
    runs = {}
    for mode in ("difference", "none"):
        cfg = _cfg(feedforward=mode)
        env, policy = RateEnv(), loop.ExpertPolicy(False, cfg.frames, cfg.fps)
        sent = []
        act = policy.act

        def spy(i, obs, act=act, sent=sent):
            action, velocity = act(i, obs)
            sent.append(velocity.copy())
            return action, velocity

        policy.act = spy
        record = loop.run_episode(env, policy, _sample(), cfg, 0, False, _limits())
        assert record["feedforward"] == "policy" and record["outcome"] == loop.SUCCESS, mode
        assert np.array_equal(np.stack(env.velocities), np.stack(sent)), mode
        runs[mode] = (np.stack(env.commands), np.stack(env.velocities), record["final_goal_distance_m"])
    for a, b in zip(runs["difference"], runs["none"]):
        assert np.array_equal(a, b), "the expert's run does not depend on the knob"
    summary = loop.summarize(_cfg(), [record], gripper=False)
    assert summary["feedforward"]["mode"] == "difference" and summary["feedforward"]["used"] == ["policy"]


# ------------------------------------------------------------------ scoring
def test_success_is_the_last_frame_within_push_tasks_tolerance():
    tol = pt.SUCCESS_TOL_M
    assert tol == 0.03
    cfg = _cfg()

    def run(distances):
        return loop.run_episode(ScriptedEnv(distances), HoldPolicy(), _sample(), cfg, 0, False, _limits())

    inside = run([0.2] * (FRAMES - 1) + [tol - 0.001])
    assert inside["outcome"] == loop.SUCCESS and inside["success"] is True
    assert inside["failure_reason"] is None and abs(inside["final_goal_distance_m"] - (tol - 0.001)) < 1e-6
    outside = run([0.2] * (FRAMES - 1) + [tol + 0.001])
    assert outside["outcome"] == loop.POLICY_FAILURE and outside["success"] is False
    assert outside["failure_reason"] == loop.GOAL_NOT_REACHED
    # On the goal mid-episode, pushed off it by the end: the LAST frame decides,
    # as `next.success` on the final frame does in the harvest.
    overshoot = run([0.2] * 50 + [0.0] * 20 + [0.08] * (FRAMES - 70))
    assert overshoot["outcome"] == loop.POLICY_FAILURE and overshoot["ever_within_tolerance"] is True
    assert abs(overshoot["min_goal_distance_m"]) < 1e-6
    # Same verdict as the harvest's own label on the same trajectory.
    env = ScriptedEnv([0.2] * (FRAMES - 1) + [tol - 0.001])
    r = _sample()
    loop.run_episode(env, HoldPolicy(), r, cfg, 0, False, _limits())
    last = np.concatenate([env._measure()["cube_0"], env._measure()["cube_1"], r["goal"]["position_m"]])
    assert bool(pt.episode_labels(last[None], r["goal"]["position_m"])["next.success"][-1]) is True


def test_invalid_actions_are_classified():
    cfg = _cfg()
    nan = loop.run_episode(ToyEnv(), HoldPolicy(bad_at=5, bad=np.full(6, np.nan)), _sample(), cfg,
                           0, False, _limits())
    assert (nan["outcome"], nan["failure_reason"], nan["frames_run"]) == (
        loop.POLICY_FAILURE, loop.INVALID_ACTION, 5)
    shape = loop.run_episode(ToyEnv(), HoldPolicy(bad_at=2, bad=np.zeros(7)), _sample(), cfg,
                             0, False, _limits())
    assert (shape["outcome"], shape["failure_reason"]) == (loop.HARNESS_FAILURE, loop.ACTION_SHAPE)
    gone = loop.run_episode(ToyEnv(), HoldPolicy(fail_at=3), _sample(), cfg, 0, False, _limits())
    assert (gone["outcome"], gone["failure_reason"], gone["frames_run"]) == (
        loop.HARNESS_FAILURE, loop.POLICY_UNAVAILABLE, 3)
    assert "server went away" in gone["detail"]


# -------------------------------------------------------------- blank frames
def test_blank_frame_aborts_the_episode_as_a_harness_failure():
    cfg = _cfg()
    for flat in (0, 127):     # black, or any single flat colour: neither is the scene
        env, policy = ToyEnv(blanks={(0, 10): 99}, flat=flat), HoldPolicy()
        video = FakeVideo("/nowhere/e.mp4", 30)
        record = loop.run_episode(env, policy, _sample(), cfg, 0, False, _limits(), video)
        assert record["outcome"] == loop.HARNESS_FAILURE and record["success"] is False
        assert record["failure_reason"] == loop.BLANK_FRAME and record["blank_frame_at"] == 10
        assert record["blank_injected"] is False and record["rerenders"] == cfg.render_retries
        assert env.rerenders == cfg.render_retries
        # Aborted at once: 11 steps ran, the policy was never shown the blank frame.
        assert env.steps == 11 and len(policy.seen) == 11 and record["frames_run"] == 11
        assert video.frames == 11, "the reset frame + 10 good frames, never the blank one"
        assert "frame 10" in record["detail"]
        assert "HARNESS FAILURE" in loop.episode_line(record)


def test_blank_frame_after_the_reset_is_a_harness_failure_before_any_action():
    env, policy = ToyEnv(blanks={(0, loop.RESET_FRAME): 99}), HoldPolicy()
    record = loop.run_episode(env, policy, _sample(), _cfg(), 0, False, _limits())
    assert record["outcome"] == loop.HARNESS_FAILURE and record["blank_frame_at"] == loop.RESET_FRAME
    assert env.steps == 0 and policy.resets == 0 and not policy.seen
    assert record["final_goal_distance_m"] is None and record["video"] is None


def test_a_blank_readback_that_rerenders_is_not_a_failure():
    """One empty readback of an instant is re-rendered (no physics step) before
    the episode is given up: only a frame that stays blank is a failure."""
    cfg = _cfg()
    env = ToyEnv(blanks={(0, 4): cfg.render_retries})      # recovers on the last retry
    record = loop.run_episode(env, HoldPolicy(), _sample(), cfg, 0, False, _limits())
    assert record["outcome"] != loop.HARNESS_FAILURE and record["blank_frame_at"] is None
    assert record["rerenders"] == cfg.render_retries and env.steps == FRAMES
    strict = _cfg(render_retries=0)
    record = loop.run_episode(ToyEnv(blanks={(0, 4): 1}), HoldPolicy(), _sample(), strict, 0,
                              False, _limits())
    assert record["outcome"] == loop.HARNESS_FAILURE and record["blank_frame_at"] == 4


def test_injected_blank_frame_exercises_the_same_path():
    cfg = _cfg(inject_blank={1: 7})
    env = ToyEnv()
    clean = loop.run_episode(env, HoldPolicy(), _sample(0), cfg, 0, False, _limits())
    assert clean["outcome"] != loop.HARNESS_FAILURE
    hit = loop.run_episode(env, HoldPolicy(), _sample(1), cfg, 1, False, _limits())
    assert hit["outcome"] == loop.HARNESS_FAILURE and hit["failure_reason"] == loop.BLANK_FRAME
    assert hit["blank_frame_at"] == 7 and hit["blank_injected"] is True and hit["rerenders"] == 0
    assert "injected" in hit["detail"]


# ------------------------------------------------------------------ summary
def _record(episode, outcome, final=None, reason=None, frame=None):
    return {"episode_index": episode, "outcome": outcome, "success": outcome == loop.SUCCESS,
            "failure_reason": reason, "detail": "d", "blank_frame_at": frame,
            "final_goal_distance_m": final, "video": f"/v/episode_{episode:03d}.mp4"}


def test_summary_counts_harness_failures_apart_from_policy_failures():
    cfg = _cfg(split="shift")
    records = [_record(0, loop.SUCCESS, 0.01), _record(1, loop.POLICY_FAILURE, 0.09, loop.GOAL_NOT_REACHED),
               _record(2, loop.HARNESS_FAILURE, 0.20, loop.BLANK_FRAME, 12), _record(3, loop.SUCCESS, 0.02)]
    s = loop.summarize(cfg, records, gripper=False, wall_s=1.0)
    assert s["counts"] == {"success": 2, "policy_failure": 1, "harness_failure": 1, "scored": 3}
    # 2 of the 3 episodes the harness ran to a verdict — not 2 of 4.
    assert abs(s[loop.METRIC] - 2 / 3) < 1e-12
    assert s["harness_failures"] == [{"episode_index": 2, "reason": loop.BLANK_FRAME, "frame": 12,
                                      "detail": "d"}]
    assert abs(s["mean_final_goal_distance_m"] - 0.04) < 1e-12, "harness episodes are not averaged in"
    assert s["outcomes"] == [r["outcome"] for r in records] and len(s["videos"]) == 4
    assert s["schema_version"] == loop.SCHEMA_VERSION == 1
    for key in ("task", "policy", "split", "seed", "episodes", "episodes_requested", "frames", "fps",
                "gripper", "success_tol_m", "counts", loop.METRIC, "mean_final_goal_distance_m",
                "harness_failures", "outcomes", "final_goal_distances_m", "videos", "output",
                "wall_s", "tracking"):
        assert key in s, key
    assert s["policy"] == {"kind": "expert", "label": "expert", "path": "expert"}
    assert s["split"] == "shift" and s["success_tol_m"] == pt.SUCCESS_TOL_M
    json.dumps(s)   # everything in it is JSON


def test_tracking_payload_schema_and_tags():
    """What reaches MLflow: `sim_push_success_rate`, tagged with split and policy."""
    cfg = _cfg(policy="/checkpoints/phase0-lerobot/z1-push/checkpoints/020000/pretrained_model",
               label="z1-push-020000", split="shift")
    records = [_record(0, loop.SUCCESS, 0.01), _record(1, loop.HARNESS_FAILURE, None, loop.BLANK_FRAME, 3)]
    t = loop.summarize(cfg, records, gripper=False)["tracking"]
    assert set(t) == {"run_name", "metrics", "tags", "params"}
    assert t["run_name"] == "isaac-eval-z1-push-020000-shift"
    assert t["tags"] == {"split": "shift", "policy": "z1-push-020000", "policy_kind": "checkpoint",
                         "task": "push", "sim": "isaac-z1"}
    assert t["metrics"] == {"sim_push_success_rate": 1.0, "sim_push_episodes": 2,
                            "sim_push_scored_episodes": 1, "sim_push_successes": 1,
                            "sim_push_policy_failures": 0, "sim_push_harness_failures": 1,
                            "sim_push_mean_final_distance_m": 0.01}
    assert set(t["params"]) == {"policy_path", "episodes", "frames", "fps", "eval_seed_index",
                                "run_seed", "gripper", "success_tol_m", "output", "closed_loop",
                                "feedforward"}
    assert t["params"]["feedforward"] == "difference"
    assert t["params"]["policy_path"] == cfg.policy and t["params"]["gripper"] == "false"
    assert all(isinstance(v, (int, float)) for v in t["metrics"].values())


def test_no_scored_episode_means_no_rate_not_zero():
    cfg = _cfg()
    s = loop.summarize(cfg, [_record(i, loop.HARNESS_FAILURE, None, loop.BLANK_FRAME, -1)
                             for i in range(3)], gripper=False)
    assert s[loop.METRIC] is None and s["counts"]["scored"] == 0
    assert loop.METRIC not in s["tracking"]["metrics"]
    assert s["tracking"]["metrics"]["sim_push_harness_failures"] == 3
    lines = []
    assert loop.report(s, lines.append) is False
    assert not any(l.startswith("EVAL_TRACKING") for l in lines)
    assert sum("harness failure ep" in l for l in lines) == 3

    scored = loop.summarize(cfg, [_record(0, loop.POLICY_FAILURE, 0.3, loop.GOAL_NOT_REACHED)], False)
    assert scored[loop.METRIC] == 0.0, "a scored miss IS a 0.0"
    lines = []
    assert loop.report(scored, lines.append) is True
    tracking = [l for l in lines if l.startswith("EVAL_TRACKING: ")]
    assert len(tracking) == 1
    assert json.loads(tracking[0][len("EVAL_TRACKING: "):]) == json.loads(json.dumps(scored["tracking"]))


def test_run_writes_episode_json_videos_and_summary():
    FakeVideo.made = []
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _cfg(tmp, inject_blank={1: 5})
        lines = []
        summary = loop.run_eval(ToyEnv(), loop.ExpertPolicy(False, cfg.frames, cfg.fps), cfg, False,
                                log=lines.append, video_factory=FakeVideo, extra={"isaac_sim": "x"})
        out = Path(tmp)
        assert sorted(p.name for p in (out / "episodes").iterdir()) == [
            f"episode_{i:03d}.json" for i in range(3)]
        assert json.loads((out / "summary.json").read_text()) == json.loads(json.dumps(summary))
        assert summary["outcomes"] == [loop.SUCCESS, loop.HARNESS_FAILURE, loop.SUCCESS]
        assert summary[loop.METRIC] == 1.0 and summary["counts"]["harness_failure"] == 1
        assert summary["isaac_sim"] == "x" and summary["output"] == tmp
        # One video per episode, in the run directory, named by episode.
        assert [v.path for v in FakeVideo.made] == [out / "videos" / f"episode_{i:03d}.mp4"
                                                    for i in range(3)]
        assert summary["videos"] == [str(v.path) for v in FakeVideo.made]
        assert FakeVideo.made[1].frames == 6, "the harness-failed episode keeps what it rendered"
        assert sum(l.startswith("  video: ") for l in lines) == 3
        # --no-video: no writer is ever built.
        FakeVideo.made = []
        cfg2 = _cfg(tmp, video=False, overwrite=True)
        s2 = loop.run_eval(ToyEnv(), HoldPolicy(), cfg2, False, log=lambda *_: None,
                           video_factory=FakeVideo)
        assert not FakeVideo.made and s2["videos"] == [None] * 3


def test_output_dir_refuses_an_earlier_result_and_clears_stale_files():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        loop.prepare_output(_cfg(tmp))
        (out / "summary.json").write_text("{}")
        (out / "episodes" / "episode_009.json").write_text("{}")
        (out / "videos" / "episode_009.mp4").write_bytes(b"old")
        (out / "videos" / "notes.txt").write_text("mine")
        try:
            loop.prepare_output(_cfg(tmp))
        except FileExistsError as exc:
            assert "--overwrite" in str(exc)
        else:
            raise AssertionError("an existing summary.json must not be replaced silently")
        assert (out / "episodes" / "episode_009.json").exists(), "a refused run deletes nothing"
        loop.prepare_output(_cfg(tmp, overwrite=True))
        assert not (out / "summary.json").exists()
        assert not (out / "episodes" / "episode_009.json").exists()
        assert not (out / "videos" / "episode_009.mp4").exists()
        assert (out / "videos" / "notes.txt").exists(), "only the eval's own files are removed"


def test_mp4_writer_encodes_a_playable_file():
    from importlib.util import find_spec

    if find_spec("imageio_ffmpeg"):
        expected = "h264"
    elif find_spec("cv2"):
        expected = "mp4v"
    else:
        print("        (skipped: neither imageio-ffmpeg nor OpenCV here — the Isaac image has both)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "videos" / "episode_000.mp4"
        writer = loop.Mp4Writer(path, 30)
        env = ToyEnv()
        env.reset(_sample(), 0)
        for i in range(12):
            frame = env._frame()
            frame[:, :, 1] = i * 20
            writer.add(frame)                      # RGBA in, as the annotator gives it
        assert writer.close() == 12 and writer.codec == expected
        assert path.stat().st_size > 500
        if not find_spec("cv2"):
            return
        import cv2

        capture = cv2.VideoCapture(str(path))
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 12
        assert (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))) == RES
        ok, decoded = capture.read()
        assert ok and decoded.shape == (RES[1], RES[0], 3) and decoded.max() > 100


def test_dry_run_prints_the_plan_and_writes_nothing():
    saved = dict(os.environ)
    with tempfile.TemporaryDirectory() as tmp:
        try:
            os.environ.update(Z1_EVAL_EPISODES="2", Z1_EVAL_SPLIT="shift", Z1_EVAL_OUTPUT=f"{tmp}/run")
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                assert loop.main(["--dry-run"]) == 0
        finally:
            os.environ.clear()
            os.environ.update(saved)
        text = buffer.getvalue()
        assert text.count("DR ep") == 2 and text.count("split=shift") >= 3
        assert "EVAL_DRY_RUN_OK" in text and "isaac-eval-expert-shift" in text
        assert not (Path(tmp) / "run").exists()
    with redirect_stdout(io.StringIO()):
        assert loop.main([]) == 2


# ------------------------------------------------------------ policy server
def _serve(handler):
    """A real `policy_wire` server on an ephemeral loopback port, in a thread."""
    bound = threading.Event()
    port = []

    def ready(server):
        port.append(server.server_address[1])
        bound.set()

    thread = threading.Thread(target=policy_wire.serve, args=(handler, "127.0.0.1", 0, ready),
                              daemon=True)
    thread.start()
    assert bound.wait(10)
    return port[0], thread


def _stub_loader(n: int = 6, state: int = 12, calls=None):
    shapes = {"observation.state": (state,), "observation.environment_state": (17,),
              loop.IMAGE_KEY: (3, 24, 32)}
    calls = calls if calls is not None else {"reset": 0, "tasks": []}

    def act(observation, task):
        inputs = smolvla_server.select_inputs(observation, shapes)
        calls["tasks"].append(task)
        # A "policy" that returns the measured joints: checks the arrays arrive intact.
        return inputs["observation.state"][:n] + 0.01

    def reset():
        calls["reset"] += 1

    return lambda: smolvla_server.LoadedPolicy(
        smolvla_server.describe_features("stub", "/ckpt", shapes, (n,), "cpu"), act, reset)


def test_wire_frames_round_trip_and_refuse_pickle():
    arrays = {"a": np.arange(12, dtype=np.float32).reshape(3, 4),
              "img": np.random.default_rng(0).integers(0, 255, (5, 7, 3), dtype=np.uint8),
              "flag": np.array([True, False])}
    blob = policy_wire.pack("act", {"task": "push", "n": 3}, arrays)
    op, data, out = policy_wire.unpack(io.BytesIO(blob).read)
    assert op == "act" and data == {"task": "push", "n": 3} and set(out) == set(arrays)
    for key, value in arrays.items():
        assert out[key].dtype == value.dtype and np.array_equal(out[key], value)
    try:
        policy_wire.pack("act", arrays={"bad": np.array([{"a": 1}], dtype=object)})
    except TypeError:
        pass
    else:
        raise AssertionError("object arrays would need pickle and must be refused")
    for junk in (b"\x00\x00\x00\x00", b"\xff\xff\xff\xffxx", b"\x00\x00\x00\x02{]", blob[:20]):
        try:
            policy_wire.unpack(io.BytesIO(junk).read)
        except policy_wire.PolicyClientError:
            continue
        raise AssertionError(f"malformed frame {junk[:8]!r} must raise PolicyClientError")


def test_checkpoint_policy_runs_through_the_server_end_to_end():
    """The checkpoint path with a stub in place of SmolVLA: eval loop ->
    RemotePolicy -> socket -> PolicyHandler -> policy, one action per frame."""
    calls = {"reset": 0, "tasks": []}
    with redirect_stdout(io.StringIO()):
        handler = smolvla_server.PolicyHandler(_stub_loader(calls=calls), background=False)
    port, thread = _serve(handler)
    client = policy_wire.PolicyClient("127.0.0.1", port, timeout_s=10)
    assert client.wait_ready(10) < 10
    policy = loop.RemotePolicy(client)
    info = policy.info()
    assert info["state_dim"] == 12 and info["action_dim"] == 6 and info["policy_type"] == "stub"
    assert info["image_keys"] == [loop.IMAGE_KEY]
    assert loop.resolve_gripper(loop.EvalConfig(), info) is False

    cfg = _cfg()
    cfg.frames = 20
    env = ToyEnv()
    record = loop.run_episode(env, policy, _sample(), cfg, 0, False, _limits())
    assert record["frames_run"] == 20 and record["outcome"] == loop.POLICY_FAILURE
    assert calls["reset"] == 1 and calls["tasks"] == [pt.TASK_PUSH] * 20 and handler.actions == 20
    # action = measured joints + 0.01, every frame: the arm creeps by 0.01 rad per frame.
    assert np.allclose(np.array(env.commands)[:, 0], 0.01 * np.arange(1, 21), atol=1e-5)

    # A refused observation is the harness's problem, not the policy's.
    try:
        client.call("act", {"task": "t"}, {"observation.state": np.zeros(7, np.float32)})
    except policy_wire.PolicyServerError as exc:
        assert "expects" in str(exc)
    else:
        raise AssertionError("a wrong observation must be refused by the server")
    client.call("close")
    thread.join(10)
    assert not thread.is_alive()
    # Server gone: the next episode is a harness failure, not a policy failure.
    record = loop.run_episode(ToyEnv(), policy, _sample(), cfg, 0, False, _limits())
    assert (record["outcome"], record["failure_reason"]) == (loop.HARNESS_FAILURE, loop.POLICY_UNAVAILABLE)
    policy.close()


def test_server_reports_loading_and_load_failures():
    release = threading.Event()

    def slow():
        release.wait(10)
        return _stub_loader()()

    handler = smolvla_server.PolicyHandler(slow)
    handler._quiet = True
    assert handler("ping", {}, {})[0] == {"ready": False}
    for op in ("info", "reset"):
        try:
            handler(op, {}, {})
        except RuntimeError as exc:
            assert "still loading" in str(exc)
        else:
            raise AssertionError(f"{op} must not answer before the policy is loaded")
    release.set()
    for _ in range(200):
        if handler("ping", {}, {})[0]["ready"]:
            break
        threading.Event().wait(0.02)
    assert handler("ping", {}, {})[0] == {"ready": True}

    def broken():
        raise FileNotFoundError("/checkpoints/nope/config.json")

    with redirect_stdout(io.StringIO()):
        failed = smolvla_server.PolicyHandler(broken, background=False)
    port, thread = _serve(failed)
    client = policy_wire.PolicyClient("127.0.0.1", port, timeout_s=10)
    try:
        client.wait_ready(30)          # must end at once with the load error, not time out
    except policy_wire.PolicyServerError as exc:
        assert "failed to load" in str(exc) and "config.json" in str(exc)
    else:
        raise AssertionError("a failed load must reach the client as an error")
    client.call("close")
    client.close()
    thread.join(10)
    try:
        handler("fly", {}, {})
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown op must be refused")


def test_server_checks_the_observation_against_the_checkpoint():
    shapes = {"observation.state": (12,), loop.IMAGE_KEY: (3, 24, 32)}
    good = {"observation.state": np.zeros(12, np.float32), "observation.environment_state": np.zeros(17),
            loop.IMAGE_KEY: np.zeros((24, 32, 3), np.uint8)}
    assert set(smolvla_server.select_inputs(good, shapes)) == set(shapes)   # extras are dropped
    for bad in ({**good, "observation.state": np.zeros(7, np.float32)},
                {k: v for k, v in good.items() if k != loop.IMAGE_KEY},
                {**good, loop.IMAGE_KEY: np.zeros((3, 24, 32), np.uint8)},
                {**good, loop.IMAGE_KEY: np.zeros((24, 32, 3), np.float32)}):
        try:
            smolvla_server.select_inputs(bad, shapes)
        except (KeyError, ValueError):
            continue
        raise AssertionError("a mismatched observation must be refused")
    info = smolvla_server.describe_features("smolvla", "/c", {"observation.state": (7,)}, (7,), "cuda")
    assert info["state_dim"] == 7 and info["action_dim"] == 7 and info["image_keys"] == []


# ------------------------------------------------------------------- source
def _top_level_imports(name: str) -> set:
    tree = ast.parse((HERE / name).read_text())
    mods = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add((node.module or "").split(".")[0])
    return mods


def test_eval_modules_stay_isaac_free_and_weights_load_lazily():
    """The loop, the wire, the shared scene and the server import without Kit,
    torch or lerobot: the checkpoint is only loaded inside `load_lerobot_policy`."""
    banned = {"isaacsim", "omni", "carb", "pxr", "torch", "lerobot", "z1_harvest", "z1_eval"}
    for name in ("eval_loop.py", "policy_wire.py", "smolvla_server.py", "z1_scene.py",
                 "test_eval_offline.py"):
        assert not _top_level_imports(name) & banned, (name, _top_level_imports(name) & banned)
    leaked = sorted(m for m in sys.modules if m.split(".")[0] in banned)
    assert not leaked, f"importing the eval pulled in {leaked}"
    source = (HERE / "smolvla_server.py").read_text()
    for call in ("PreTrainedConfig.from_pretrained(checkpoint)", "get_policy_class(config.type)",
                 "make_pre_post_processors(", "policy.select_action(preprocessor(batch))"):
        assert call in source, f"the server must load through the lerobot policy API: {call}"


def test_eval_shares_the_harvests_scene_and_keeps_one_stage():
    """The scene is `z1_scene`, imported by both — not a copy in either — and
    the eval, like the harvest, builds the stage once and randomizes in place."""
    defs = {}
    for name in ("z1_scene.py", "z1_harvest.py", "z1_eval.py"):
        tree = ast.parse((HERE / name).read_text())
        defs[name] = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    shared = {"build_scene", "apply_randomization", "home_arm", "probe_camera", "capture_frame"}
    assert shared <= defs["z1_scene.py"]
    assert not shared & defs["z1_harvest.py"] and not shared & defs["z1_eval.py"]
    assert "from z1_scene import" in (HERE / "z1_harvest.py").read_text()

    tree = ast.parse((HERE / "z1_eval.py").read_text())

    def called(node):
        return {(c.func.attr if isinstance(c.func, ast.Attribute) else getattr(c.func, "id", ""))
                for c in ast.walk(node) if isinstance(c, ast.Call)}

    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    # The env both closed loops drive (the eval and the brain runner) is z1_scene.SceneEnv.
    scene_tree = ast.parse((HERE / "z1_scene.py").read_text())
    env = next(n for n in scene_tree.body if isinstance(n, ast.ClassDef) and n.name == "SceneEnv")
    assert "SceneEnv" in called(main) and "class Z1PushEnv" not in (HERE / "z1_eval.py").read_text()
    assert {"create_new_stage", "World", "build_scene", "add_camera", "probe_camera",
            "run_eval", "sample_eval", "resolve_gripper"} <= called(main)
    assert not [n for n in ast.walk(main) if isinstance(n, (ast.For, ast.While))], \
        "the episode loop lives in eval_loop.run_eval, not in z1_eval.main"
    rebuild = {"clear_instance", "create_new_stage", "World", "add_camera", "build_scene"}
    assert not rebuild & called(env), f"SceneEnv rebuilds per episode: {rebuild & called(env)}"
    reset = next(n for n in env.body if isinstance(n, ast.FunctionDef) and n.name == "reset")
    assert {"apply_randomization", "reset", "home_arm"} <= called(reset)
    source = (HERE / "z1_eval.py").read_text()
    assert "loop.resolve_config()" in source and "EVAL_OK" in source and "EVAL_FAIL" in source
    assert source.index("loop.resolve_config()") < source.index("SimulationApp({"), \
        "a bad Z1_EVAL_* value must fail before Kit boots"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  FAIL  {fn.__name__}: {type(exc).__name__}: {exc}")
        else:
            print(f"  ok    {fn.__name__}")
    print(f"\neval offline: {failed} failed, {len(tests) - failed} passed")
    sys.exit(1 if failed else 0)
