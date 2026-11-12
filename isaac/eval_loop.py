#!/usr/bin/env python3
"""Closed-loop eval of a policy on the Z1 push task — the Isaac-free half.

`z1_eval.py` boots Kit and owns the scene; everything that decides what an
eval MEANS lives here, where the offline suite can run it on fakes:

* the configuration (`Z1_EVAL_*`, see `resolve_config`),
* the episode loop: policy -> commanded joints -> sim step -> camera frame +
  state -> policy, with the observation keys the harvest writes,
* scoring: `next.success` at the LAST frame, `push_task.SUCCESS_TOL_M`,
* the three outcomes — a blank camera frame aborts the episode as a HARNESS
  failure, which is counted apart from a policy failure and left out of the rate,
* one mp4 per episode, the per-episode JSON, `summary.json` and the tracking
  payload (`sim_push_success_rate`, tagged with split and policy).

The sim is anything with this shape (`z1_scene.SceneEnv`, or a fake):

    env.home                                   float32 rest joints
    env.reset(randomization, warmup_budget)    -> (frame, measurement)
    env.step(positions, velocities | None)     -> (frame, measurement)
    env.rerender()                             -> frame   (render, no physics)

`frame` is the camera readback (possibly blank), `measurement` is
`{"joint_positions", "joint_velocities", "cube_0", "cube_1"}` (poses are 7).

    python isaac/eval_loop.py --dry-run     # the plan for the current Z1_EVAL_* env, no sim
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import domain_randomization as dr  # noqa: E402
from frames import _blank, parse_res, resize_rgb, to_rgb_uint8  # noqa: E402
import policy_wire  # noqa: E402
import push_task as pt  # noqa: E402
import z1_urdf  # noqa: E402

SCHEMA_VERSION = 1
TASK = "push"
EXPERT = "expert"
IMAGE_KEY = "observation.images.harvest_camera"
STATE_KEY = "observation.state"
VELOCITY_KEY = "observation.velocity"
ENV_STATE_KEY = "observation.environment_state"
METRIC = "sim_push_success_rate"

SUCCESS = "success"
POLICY_FAILURE = "policy_failure"
HARNESS_FAILURE = "harness_failure"
OUTCOMES = (SUCCESS, POLICY_FAILURE, HARNESS_FAILURE)
# failure_reason values. The first two are the policy's; the rest are the harness's.
GOAL_NOT_REACHED = "goal_not_reached"
INVALID_ACTION = "invalid_action"
BLANK_FRAME = "blank_frame"
POLICY_UNAVAILABLE = "policy_unavailable"
ACTION_SHAPE = "action_shape"

DEFAULT_OUTPUT_ROOT = "/checkpoints/isaac/eval"
RESET_FRAME = -1   # `blank_frame_at` when the frame after the reset was the blank one


# -- velocity feedforward -------------------------------------------------------
# The harvest drives every frame with the expert's position command PLUS the
# reference's rate as the drive's velocity target, and records the position only
# (z1_harvest.record_episode). A policy trained on those actions returns
# positions; stepped with no velocity target the default drives (stiffness 400,
# damping 40) lag a moving command by ~damping/stiffness x rate — 0.5-0.64 rad
# on joint2 in the measured replay (t_917e27b0, MLflow f836da5b). So the runner
# rebuilds the rate from the commands themselves: `difference` (default) or
# `none` (the old position-only drive, kept for comparison).
FEEDFORWARD_DIFFERENCE, FEEDFORWARD_NONE, FEEDFORWARD_POLICY = "difference", "none", "policy"
FEEDFORWARD_MODES = (FEEDFORWARD_DIFFERENCE, FEEDFORWARD_NONE)
# The Z1 URDF's joint velocity limit: one bad command (a jump between two
# chunks) cannot ask the drives for more than the joints may do.
FEEDFORWARD_MAX_RAD_S = 3.1415


def resolve_feedforward(name: str, text: str | None) -> str:
    """`Z1_*_FEEDFORWARD` -> a mode; ValueError on anything else."""
    mode = (text or "").strip().lower() or FEEDFORWARD_DIFFERENCE
    if mode not in FEEDFORWARD_MODES:
        raise ValueError(f"{name}={mode!r}: expected one of {FEEDFORWARD_MODES}")
    return mode


def difference_rates(rows, fps: int, previous=None, limit: float = FEEDFORWARD_MAX_RAD_S) -> np.ndarray:
    """Joint rates (rad/s) for a run of consecutive position commands
    `rows` (k, n), one per frame at `fps`: the backward difference
    `(rows[t] - rows[t-1]) * fps`, which is what the experts send as
    `velocity` (`(q_ref - ref_prev) / dt`).

    Row 0 has no earlier row in the chunk: it takes the chunk's own first
    difference (so a jump between two predicted chunks is not turned into a
    velocity spike), or, for a single row, the difference to `previous` (the
    last command applied), or zero at the start of an episode. Clipped to
    +-`limit`."""
    rows = np.asarray(rows, dtype=np.float64)
    rates = np.zeros_like(rows)
    if len(rows) > 1:
        rates[1:] = (rows[1:] - rows[:-1]) * float(fps)
        rates[0] = rates[1]
    elif len(rows) == 1 and previous is not None:
        rates[0] = (rows[0] - np.asarray(previous, dtype=np.float64)) * float(fps)
    rates[~np.isfinite(rates)] = 0.0   # a non-finite command ends the episode; it never sets a rate
    return np.clip(rates, -limit, limit).astype(np.float32)


def feedforward_source(mode: str, given: bool) -> str:
    """Where an episode's velocity targets came from: the policy's own
    (`policy`, the scripted experts), the commands' difference, or none."""
    return FEEDFORWARD_POLICY if given else mode


class PolicyUnavailable(RuntimeError):
    """The policy could not be asked (server down, timeout, refused observation).
    The harness's fault, not the policy's: the episode is a harness failure."""


# ------------------------------------------------------------------- config
@dataclass
class EvalConfig:
    policy: str = EXPERT            # "expert" or a LeRobot checkpoint path
    label: str = EXPERT             # short name: run name, tag and output dir
    episodes: int = 10
    split: str = "id"
    run_seed: int = dr.EVAL_SEED_BASE
    seed_source: str = "default"
    frames: int = pt.DEFAULT_FRAMES["push"]
    fps: int = 30
    output: str = ""
    overwrite: bool = False
    video: bool = True
    gripper_flag: bool = False      # Z1_GRIPPER; a checkpoint's state dim can also turn it on
    policy_host: str = policy_wire.DEFAULT_HOST
    policy_port: int = policy_wire.DEFAULT_PORT
    policy_timeout_s: float = policy_wire.DEFAULT_TIMEOUT_S
    policy_wait_s: float = 600.0
    warmup_budget: int = 188
    render_retries: int = 2
    inject_blank: dict = field(default_factory=dict)   # {episode: frame} — fault injection
    camera_res: tuple = (512, 512)
    image_res: tuple = (256, 256)
    feedforward: str = FEEDFORWARD_DIFFERENCE   # velocity target for a policy that returns none

    @property
    def policy_kind(self) -> str:
        return EXPERT if self.policy == EXPERT else "checkpoint"

    @property
    def seed_index(self) -> int:
        return self.run_seed - dr.EVAL_SEED_BASE


def policy_label(policy: str) -> str:
    """A short, path-free name for a policy: `expert`, or for a LeRobot
    checkpoint `<run>/checkpoints/<step>/pretrained_model` -> `<run>-<step>`,
    else the last path component."""
    if policy == EXPERT:
        return EXPERT
    parts = [p for p in policy.replace("\\", "/").split("/") if p]
    if parts and parts[-1] == "pretrained_model":
        parts = parts[:-1]
    if len(parts) >= 3 and parts[-2] == "checkpoints":
        name = f"{parts[-3]}-{parts[-1]}"
    else:
        name = parts[-1] if parts else "policy"
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-") or "policy"


def _truthy(text: str | None, default: bool) -> bool:
    text = (text or "").strip().lower()
    if not text:
        return default
    return text not in ("0", "false", "no", "off")


def parse_inject_blank(text: str | None) -> dict:
    """`"1:20,3:0"` -> `{1: 20, 3: 0}` (episode: frame). `frame` -1 is the
    frame right after the reset."""
    out = {}
    for item in (text or "").replace(" ", "").split(","):
        if not item:
            continue
        try:
            episode, frame = (int(x) for x in item.split(":"))
        except ValueError as exc:
            raise ValueError(f"Z1_EVAL_INJECT_BLANK item {item!r} is not EPISODE:FRAME") from exc
        out[episode] = frame
    return out


def resolve_config(environ=None) -> EvalConfig:
    """`Z1_EVAL_*` -> a validated `EvalConfig`. Raises ValueError on a bad value
    rather than evaluating something other than what was asked for."""
    environ = os.environ if environ is None else environ

    def get(name: str, default: str = "") -> str:
        return (environ.get(name) or "").strip() or default

    def integer(name: str, default: int, minimum: int) -> int:
        raw = get(name, str(default))
        try:
            value = int(raw)
        except ValueError as exc:
            raise ValueError(f"{name}={raw!r} is not an integer") from exc
        if value < minimum:
            raise ValueError(f"{name}={value} must be >= {minimum}")
        return value

    policy = get("Z1_EVAL_POLICY", EXPERT)
    split = get("Z1_EVAL_SPLIT", "id").lower()
    if split not in dr.EVAL_SPLITS:
        raise ValueError(f"Z1_EVAL_SPLIT={split!r}: expected one of {dr.EVAL_SPLITS}")
    run_seed, seed_source = dr.resolve_eval_seed(environ)
    cfg = EvalConfig(
        policy=policy,
        label=re.sub(r"[^A-Za-z0-9._-]+", "-", get("Z1_EVAL_POLICY_LABEL")) or policy_label(policy),
        episodes=integer("Z1_EVAL_EPISODES", 10, 1),
        split=split,
        run_seed=run_seed,
        seed_source=seed_source,
        frames=integer("Z1_EVAL_FRAMES", pt.DEFAULT_FRAMES["push"], 1),
        fps=integer("Z1_EVAL_FPS", 30, 1),
        overwrite=_truthy(environ.get("Z1_EVAL_OVERWRITE"), False),
        video=_truthy(environ.get("Z1_EVAL_VIDEO"), True),
        gripper_flag=pt.resolve_gripper(environ),
        policy_host=get("Z1_EVAL_POLICY_HOST", policy_wire.DEFAULT_HOST),
        policy_port=integer("Z1_EVAL_POLICY_PORT", policy_wire.DEFAULT_PORT, 1),
        policy_timeout_s=float(get("Z1_EVAL_POLICY_TIMEOUT", str(policy_wire.DEFAULT_TIMEOUT_S))),
        policy_wait_s=float(get("Z1_EVAL_POLICY_WAIT", "600")),
        warmup_budget=integer("Z1_EVAL_WARMUP_BUDGET", 188, 0),
        render_retries=integer("Z1_EVAL_RENDER_RETRIES", 2, 0),
        inject_blank=parse_inject_blank(environ.get("Z1_EVAL_INJECT_BLANK")),
        camera_res=parse_res(get("Z1_EVAL_CAMERA_RES", "512x512")),
        image_res=parse_res(get("Z1_EVAL_IMAGE_RES", "256x256")),
        feedforward=resolve_feedforward("Z1_EVAL_FEEDFORWARD", environ.get("Z1_EVAL_FEEDFORWARD")),
    )
    cfg.output = get("Z1_EVAL_OUTPUT") or default_output(cfg)
    return cfg


def default_output(cfg: EvalConfig) -> str:
    return f"{DEFAULT_OUTPUT_ROOT}/{cfg.label}_{cfg.split}_seed{cfg.seed_index}"


def run_name(cfg: EvalConfig) -> str:
    return f"isaac-eval-{cfg.label}-{cfg.split}"


def resolve_gripper(cfg: EvalConfig, info: dict | None) -> bool:
    """6-DoF unless the checkpoint's state dim says otherwise.

    The harvest writes `observation.state` (12,) = positions + velocities for
    the bare arm and (7,) = positions for the arm with the gripper, so the dim
    a checkpoint was trained on names its scene. `Z1_GRIPPER=1` asks for the
    gripper explicitly; asking for it with a 12-dim checkpoint is an error, not
    something to guess around.
    """
    state_dim = (info or {}).get("state_dim")
    if state_dim is None:
        return cfg.gripper_flag
    state_dim = int(state_dim)
    if state_dim not in (7, 12):
        raise ValueError(
            f"the checkpoint's observation.state is ({state_dim},); the Z1 push scene offers "
            "(12,) (6-DoF arm: positions + velocities) or (7,) (arm + gripper: positions)")
    gripper = state_dim == 7
    if cfg.gripper_flag and not gripper:
        raise ValueError("Z1_GRIPPER=1 but the checkpoint's observation.state is (12,), "
                         "the 6-DoF layout — drop --gripper or use a 7-dim checkpoint")
    action_dim = (info or {}).get("action_dim")
    if action_dim is not None and int(action_dim) != (7 if gripper else 6):
        raise ValueError(f"the checkpoint's action is ({action_dim},) but its state dim "
                         f"({state_dim}) means a {7 if gripper else 6}-joint arm")
    return gripper


# ------------------------------------------------------------- observations
def build_observation(frame, measurement: dict, goal, gripper: bool,
                      image_res: tuple) -> dict:
    """The policy's observation for one instant, in the harvest's keys and
    shapes (`push_task.harvest_features("push", gripper=...)` + the image)."""
    q = np.asarray(measurement["joint_positions"], dtype=np.float32)
    qd = np.asarray(measurement["joint_velocities"], dtype=np.float32)
    obs = {STATE_KEY: q, VELOCITY_KEY: qd} if gripper else {STATE_KEY: np.concatenate([q, qd])}
    obs[ENV_STATE_KEY] = environment_state(measurement, goal)
    obs[IMAGE_KEY] = resize_rgb(to_rgb_uint8(frame), image_res[0], image_res[1])
    return obs


def environment_state(measurement: dict, goal) -> np.ndarray:
    """cube_0 (7) + cube_1 (7) + goal (3), the harvest's push layout."""
    return np.concatenate([np.asarray(measurement["cube_0"], dtype=np.float32),
                           np.asarray(measurement["cube_1"], dtype=np.float32),
                           np.asarray(goal, dtype=np.float32)])


# ------------------------------------------------------------------ policies
class ExpertPolicy:
    """The scripted `PushExpert`, driven exactly as the harvest drives it. The
    harness check: if this does not score on `id`, the eval is broken, not the
    policy under test."""

    kind = EXPERT

    def __init__(self, gripper: bool, frames: int, fps: int) -> None:
        self.gripper, self.frames, self.fps = gripper, frames, fps
        self.kinematics = pt.Z1Kinematics(gripper=gripper)
        self.expert = None

    def info(self) -> dict:
        return {"policy_type": "push_expert"}

    def reset(self, home, randomization: dict) -> None:
        cube = randomization["cubes"][0]
        self.expert = pt.PushExpert(self.kinematics, np.asarray(home, dtype=np.float32),
                                    dr.spawn_pose(cube)[0][:2], cube["size_m"],
                                    randomization["goal"]["position_m"], self.frames, self.fps)

    def act(self, i: int, obs: dict):
        # Frame 0 has no "previous frame" measurement, as in the harvest.
        measured = obs[STATE_KEY][:6] if i > 0 else None
        arm = self.expert.step(i, obs[ENV_STATE_KEY][:2], measured)
        velocity = self.expert.velocity
        if self.gripper:
            jaw, jaw_rate = pt.gripper_gesture(i, self.fps)
            arm, velocity = np.append(arm, jaw), np.append(velocity, jaw_rate)
        return arm.astype(np.float32), velocity.astype(np.float32)

    def episode_info(self) -> dict:
        return {"reapproaches": self.expert.reapproaches, "final_phase": self.expert.phase,
                "hover_ik_error_mm": round(self.expert.hover_err * 1000.0, 2)}

    def close(self) -> None:
        pass


class RemotePolicy:
    """A checkpoint served by `smolvla_server.py`: one `act` round trip per
    frame. The reply is commanded joint positions, the harvest's `action`."""

    kind = "checkpoint"

    def __init__(self, client, task_text: str = pt.TASK_PUSH) -> None:
        self.client, self.task_text = client, task_text

    def _call(self, op: str, data=None, arrays=None):
        try:
            return self.client.call(op, data, arrays)
        except (policy_wire.PolicyClientError, policy_wire.PolicyServerError) as exc:
            raise PolicyUnavailable(f"{type(exc).__name__}: {exc}") from exc

    def info(self) -> dict:
        return self._call("info")[0]

    def reset(self, home, randomization: dict) -> None:
        self._call("reset")

    def act(self, i: int, obs: dict):
        _, arrays = self._call("act", {"task": self.task_text, "frame": int(i)}, obs)
        if "action" not in arrays:
            raise PolicyUnavailable("the policy server's act reply carries no 'action' array")
        return arrays["action"], None

    def episode_info(self) -> dict:
        return {}

    def close(self) -> None:
        self.client.close()


# --------------------------------------------------------------------- video
class Mp4Writer:
    """One episode's mp4, frames appended as they are rendered.

    H.264 / yuv420p through `imageio-ffmpeg` (plays in a browser) when the
    package is there; otherwise OpenCV's `mp4v` (plays in VLC/ffplay/mpv).
    `codec` says which one wrote the file.
    """

    def __init__(self, path, fps: int) -> None:
        self.path, self.fps = Path(path), int(fps)
        self.frames, self.codec = 0, None
        self._sink = None

    def _open(self, width: int, height: int) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            import imageio_ffmpeg
        except ImportError:
            import cv2

            writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"),
                                     self.fps, (width, height))
            if not writer.isOpened():
                raise RuntimeError(f"OpenCV could not open {self.path} for mp4v")
            self.codec = "mp4v"
            self._sink = (lambda f: writer.write(np.ascontiguousarray(f[..., ::-1])), writer.release)
            return
        gen = imageio_ffmpeg.write_frames(str(self.path), (width, height), fps=self.fps,
                                          codec="libx264", pix_fmt_in="rgb24",
                                          pix_fmt_out="yuv420p", macro_block_size=2,
                                          ffmpeg_log_level="error")
        gen.send(None)
        self.codec = "h264"
        self._sink = (lambda f: gen.send(np.ascontiguousarray(f).tobytes()), gen.close)

    def add(self, frame) -> None:
        frame = to_rgb_uint8(frame)
        if self._sink is None:
            self._open(frame.shape[1], frame.shape[0])
        self._sink[0](frame)
        self.frames += 1

    def close(self) -> int:
        if self._sink is not None:
            self._sink[1]()
            self._sink = None
        return self.frames


# -------------------------------------------------------------- the episode
def _read_frame(env, frame, cfg: EvalConfig, episode: int, index: int):
    """`(frame, rerenders, injected)`: fault injection first, then up to
    `render_retries` re-renders of the SAME sim instant for a blank readback."""
    if cfg.inject_blank.get(episode) == index:
        return np.zeros((cfg.camera_res[1], cfg.camera_res[0], 3), dtype=np.uint8), 0, True
    rerenders = 0
    while _blank(frame) and rerenders < cfg.render_retries:
        frame = env.rerender()
        rerenders += 1
    return frame, rerenders, False


def run_episode(env, policy, randomization: dict, cfg: EvalConfig, episode: int,
                gripper: bool, limits, video=None) -> dict:
    """One closed-loop rollout; returns the episode record (JSON-ready).

    Fixed horizon, like the harvest: the episode runs `cfg.frames` frames and
    succeeds when cube_0 is within `SUCCESS_TOL_M` of the goal at the LAST one
    (`next.success` on the final frame). A blank camera frame ends it at once
    as a harness failure — the policy never sees a frame that is not the scene.

    The drives get a velocity target with every position command, as in the
    harvest: the policy's own when it returns one (the expert), else the
    difference to the previous command (`cfg.feedforward`, `difference_rates`).
    """
    goal = randomization["goal"]["position_m"]
    n = 7 if gripper else 6
    lower, upper = (np.asarray(x, dtype=np.float32) for x in limits)
    record = {
        "episode_index": episode, "split": cfg.split, "outcome": None, "success": False,
        "failure_reason": None, "detail": None, "frames": cfg.frames, "frames_run": 0,
        "blank_frame_at": None, "blank_injected": False, "rerenders": 0, "actions_clipped": 0,
        "initial_goal_distance_m": None, "final_goal_distance_m": None,
        "min_goal_distance_m": None, "ever_within_tolerance": False,
        "video": None, "video_frames": 0, "video_codec": None,
        "policy_ms_mean": None, "policy_ms_max": None, "policy_info": {},
        "feedforward": None, "feedforward_peak_rad_s": None,
        "randomization": randomization,
    }
    env_states, latencies = [], []
    previous, peak_rate = None, 0.0   # last command applied; largest velocity target sent
    t0 = time.perf_counter()

    def finish(outcome: str, reason: str | None = None, detail: str | None = None) -> dict:
        record.update(outcome=outcome, success=outcome == SUCCESS, failure_reason=reason,
                      detail=detail, frames_run=len(env_states),
                      wall_s=round(time.perf_counter() - t0, 3))
        if env_states:
            dist = pt.goal_distance(np.stack(env_states), goal)
            record.update(final_goal_distance_m=float(dist[-1]), min_goal_distance_m=float(dist.min()),
                          ever_within_tolerance=bool((dist <= pt.SUCCESS_TOL_M).any()))
        if latencies:
            record.update(policy_ms_mean=round(float(np.mean(latencies)), 3),
                          policy_ms_max=round(float(np.max(latencies)), 3))
        if video is not None:
            record["video_frames"] = video.close()
            if record["video_frames"]:
                record.update(video=str(video.path), video_codec=video.codec)
        try:
            record["policy_info"] = policy.episode_info()
        except Exception:  # noqa: BLE001 — diagnostics only
            pass
        return record

    def blank(index: int, injected: bool) -> dict:
        record.update(blank_frame_at=index, blank_injected=injected)
        where = "after the reset" if index == RESET_FRAME else f"at frame {index}"
        how = "injected by Z1_EVAL_INJECT_BLANK" if injected else (
            f"still blank after {cfg.render_retries} re-render(s)")
        return finish(HARNESS_FAILURE, BLANK_FRAME, f"blank camera frame {where} ({how})")

    frame, measurement = env.reset(randomization, cfg.warmup_budget)
    frame, rerenders, injected = _read_frame(env, frame, cfg, episode, RESET_FRAME)
    record["rerenders"] += rerenders
    if _blank(frame):
        return blank(RESET_FRAME, injected)
    if video is not None:
        video.add(frame)
    record["initial_goal_distance_m"] = float(
        pt.goal_distance(environment_state(measurement, goal)[None], goal)[0])
    try:
        policy.reset(env.home, randomization)
    except PolicyUnavailable as exc:
        return finish(HARNESS_FAILURE, POLICY_UNAVAILABLE, str(exc))

    for i in range(cfg.frames):
        obs = build_observation(frame, measurement, goal, gripper, cfg.image_res)
        t_policy = time.perf_counter()
        try:
            action, velocity = policy.act(i, obs)
        except PolicyUnavailable as exc:
            return finish(HARNESS_FAILURE, POLICY_UNAVAILABLE, f"frame {i}: {exc}")
        latencies.append((time.perf_counter() - t_policy) * 1000.0)

        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.shape != (n,):
            return finish(HARNESS_FAILURE, ACTION_SHAPE,
                          f"frame {i}: the policy returned {action.shape[0]} values for {n} joints")
        if not np.isfinite(action).all():
            return finish(POLICY_FAILURE, INVALID_ACTION, f"frame {i}: non-finite action")
        clipped = np.clip(action, lower, upper)
        record["actions_clipped"] += int(not np.array_equal(clipped, action))
        record["feedforward"] = feedforward_source(cfg.feedforward, velocity is not None)
        if velocity is None and cfg.feedforward == FEEDFORWARD_DIFFERENCE:
            velocity = difference_rates(clipped[None], cfg.fps, previous)[0]
        previous = clipped
        if velocity is not None:
            peak_rate = max(peak_rate, float(np.abs(velocity).max()))
            record["feedforward_peak_rad_s"] = round(peak_rate, 4)

        frame, measurement = env.step(clipped, velocity)
        env_states.append(environment_state(measurement, goal))
        frame, rerenders, injected = _read_frame(env, frame, cfg, episode, i)
        record["rerenders"] += rerenders
        if _blank(frame):
            return blank(i, injected)
        if video is not None:
            video.add(frame)

    final = float(pt.goal_distance(env_states[-1][None], goal)[0])
    if final <= pt.SUCCESS_TOL_M:
        return finish(SUCCESS)
    return finish(POLICY_FAILURE, GOAL_NOT_REACHED,
                  f"cube_0 ended {final:.3f} m from the goal (tolerance {pt.SUCCESS_TOL_M:.2f} m)")


# ----------------------------------------------------------- summary + tags
def summarize(cfg: EvalConfig, records: list, gripper: bool, wall_s: float = 0.0,
              extra: dict | None = None) -> dict:
    """`summary.json`. The rate is successes over SCORED episodes — the ones the
    harness ran to a verdict; harness failures are reported beside it, not in
    it. With nothing scored there is no rate (None), never a 0.0."""
    counts = {o: sum(r["outcome"] == o for r in records) for o in OUTCOMES}
    scored = counts[SUCCESS] + counts[POLICY_FAILURE]
    finals = [r["final_goal_distance_m"] for r in records
              if r["outcome"] != HARNESS_FAILURE and r["final_goal_distance_m"] is not None]
    summary = {
        "schema_version": SCHEMA_VERSION,
        "task": TASK,
        "policy": {"kind": cfg.policy_kind, "label": cfg.label, "path": cfg.policy},
        "split": cfg.split,
        "seed": {"run_seed": cfg.run_seed, "index": cfg.seed_index, "source": cfg.seed_source},
        "episodes": len(records),
        "episodes_requested": cfg.episodes,
        "frames": cfg.frames,
        "fps": cfg.fps,
        "gripper": bool(gripper),
        "success_tol_m": pt.SUCCESS_TOL_M,
        "feedforward": feedforward_block(cfg, records),
        "counts": {**counts, "scored": scored},
        METRIC: (counts[SUCCESS] / scored) if scored else None,
        "mean_final_goal_distance_m": float(np.mean(finals)) if finals else None,
        "harness_failures": [{"episode_index": r["episode_index"], "reason": r["failure_reason"],
                              "frame": r["blank_frame_at"], "detail": r["detail"]}
                             for r in records if r["outcome"] == HARNESS_FAILURE],
        "outcomes": [r["outcome"] for r in records],
        "final_goal_distances_m": [r["final_goal_distance_m"] for r in records],
        "videos": [r["video"] for r in records],
        "output": cfg.output,
        "wall_s": round(float(wall_s), 2),
        **(extra or {}),
    }
    summary["tracking"] = tracking_payload(cfg, summary)
    return summary


def feedforward_block(cfg, records: list) -> dict:
    """How the drives' velocity targets were made in this run: the configured
    mode and what the episodes actually used (`policy` when the policy sent its
    own, as the scripted experts do)."""
    used = sorted({r["feedforward"] for r in records if r.get("feedforward")})
    peaks = [r["feedforward_peak_rad_s"] for r in records if r.get("feedforward_peak_rad_s") is not None]
    return {"mode": cfg.feedforward, "used": used, "max_rad_s": FEEDFORWARD_MAX_RAD_S,
            "peak_rad_s": max(peaks) if peaks else None,
            "rule": "velocity target = the policy's own, else (command[t] - command[t-1]) * fps "
                    "clipped to max_rad_s (difference), else none (position-only)"}


def tracking_payload(cfg: EvalConfig, summary: dict) -> dict:
    """What `scripts/isaac_eval.sh` hands to `track.sh log`: the run name, the
    metrics, and the tags a run is found by (`split`, `policy`)."""
    counts = summary["counts"]
    metrics = {
        "sim_push_episodes": summary["episodes"],
        "sim_push_scored_episodes": counts["scored"],
        "sim_push_successes": counts[SUCCESS],
        "sim_push_policy_failures": counts[POLICY_FAILURE],
        "sim_push_harness_failures": counts[HARNESS_FAILURE],
    }
    if summary[METRIC] is not None:
        metrics[METRIC] = round(summary[METRIC], 4)
    if summary["mean_final_goal_distance_m"] is not None:
        metrics["sim_push_mean_final_distance_m"] = round(summary["mean_final_goal_distance_m"], 4)
    return {
        "run_name": run_name(cfg),
        "metrics": metrics,
        "tags": {"split": cfg.split, "policy": cfg.label, "policy_kind": cfg.policy_kind,
                 "task": TASK, "sim": "isaac-z1"},
        "params": {"policy_path": cfg.policy, "episodes": summary["episodes"],
                   "frames": cfg.frames, "fps": cfg.fps, "eval_seed_index": cfg.seed_index,
                   "run_seed": cfg.run_seed, "gripper": str(bool(summary["gripper"])).lower(),
                   "success_tol_m": pt.SUCCESS_TOL_M, "output": cfg.output,
                   "closed_loop": "true", "feedforward": cfg.feedforward},
    }


def episode_line(record: dict) -> str:
    ep = record["episode_index"]
    dist = record["final_goal_distance_m"]
    dist_txt = f"{dist:.3f} m from the goal" if dist is not None else "no frame scored"
    if record["outcome"] == SUCCESS:
        return f"  eval ep{ep}: SUCCESS — cube_0 {dist_txt} after {record['frames_run']} frames"
    if record["outcome"] == POLICY_FAILURE:
        return f"  eval ep{ep}: policy failure ({record['failure_reason']}) — {record['detail']}"
    return (f"  eval ep{ep}: HARNESS FAILURE ({record['failure_reason']}) — {record['detail']}; "
            "not counted for or against the policy")


def prepare_output(cfg: EvalConfig) -> Path:
    """The run directory, empty of any earlier run's episodes and videos.
    An existing `summary.json` is another run's result: refuse it unless
    `Z1_EVAL_OVERWRITE=1` (`--overwrite`)."""
    out = Path(cfg.output)
    if (out / "summary.json").exists() and not cfg.overwrite:
        raise FileExistsError(
            f"{out}/summary.json exists — an earlier eval's result. Pass --overwrite "
            "(Z1_EVAL_OVERWRITE=1) to replace it, or --output for another directory")
    for sub, pattern in (("episodes", "episode_*.json"), ("videos", "episode_*.mp4")):
        (out / sub).mkdir(parents=True, exist_ok=True)
        for stale in (out / sub).glob(pattern):
            stale.unlink()
    (out / "summary.json").unlink(missing_ok=True)
    return out


def run_eval(env, policy, cfg: EvalConfig, gripper: bool, log=print,
             video_factory=Mp4Writer, extra: dict | None = None) -> dict:
    """Every episode of one eval run; writes the per-episode JSON, the mp4s and
    `summary.json` under `cfg.output` and returns the summary."""
    out = prepare_output(cfg)
    limit_map = z1_urdf.joint_limits(gripper=gripper)
    names = z1_urdf.joint_names(gripper)
    limits = ([limit_map[n][0] for n in names], [limit_map[n][1] for n in names])
    records, t0 = [], time.perf_counter()
    for episode in range(cfg.episodes):
        randomization = dr.sample_eval(cfg.split, cfg.run_seed, episode, n_cubes=2, task=TASK)
        log(dr.summarize(randomization))
        video = (video_factory(out / "videos" / f"episode_{episode:03d}.mp4", cfg.fps)
                 if cfg.video else None)
        record = run_episode(env, policy, randomization, cfg, episode, gripper, limits, video)
        records.append(record)
        (out / "episodes" / f"episode_{episode:03d}.json").write_text(json.dumps(record, indent=2))
        log(episode_line(record))
        if record["video"]:
            log(f"  video: {record['video']} ({record['video_frames']} frames, "
                f"{record['video_codec']})")
    summary = summarize(cfg, records, gripper, time.perf_counter() - t0, extra)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def report(summary: dict, log=print) -> bool:
    """Print the run's result; True when a success rate exists (>= 1 scored episode)."""
    counts = summary["counts"]
    log(f"eval: policy={summary['policy']['label']} split={summary['split']} "
        f"episodes={summary['episodes']} -> {counts[SUCCESS]} success, "
        f"{counts[POLICY_FAILURE]} policy failure, {counts[HARNESS_FAILURE]} harness failure")
    for failure in summary["harness_failures"]:
        log(f"  harness failure ep{failure['episode_index']}: {failure['reason']} — {failure['detail']}")
    log(f"  summary: {summary['output']}/summary.json")
    log(f"  episodes: {summary['output']}/episodes/episode_NNN.json")
    videos = [v for v in summary["videos"] if v]
    log(f"  videos: {len(videos)}/{summary['episodes']} in {summary['output']}/videos"
        if videos else "  videos: none")
    if summary[METRIC] is None:
        log(f"{METRIC}: none — no episode was scored (every one was a harness failure)")
        return False
    log(f"{METRIC}: {summary[METRIC]:.4f} ({counts[SUCCESS]}/{counts['scored']} scored episodes, "
        f"cube_0 within {summary['success_tol_m']:.2f} m of the goal at the last frame)")
    # One machine-readable line: the wrapper logs the run to tracking from it.
    log("EVAL_TRACKING: " + json.dumps(summary["tracking"], sort_keys=True))
    return True


# ------------------------------------------------------------------ dry run
def describe(cfg: EvalConfig, log=print) -> None:
    """The plan for `cfg`: what would run, on which scenes, and where it would
    be written. Touches neither the sim nor the disk."""
    log(f"config: policy={cfg.policy} (label {cfg.label}, {cfg.policy_kind}) split={cfg.split} "
        f"episodes={cfg.episodes} frames={cfg.frames} fps={cfg.fps}")
    log(f"eval seed: index {cfg.seed_index} -> run seed {cfg.run_seed} ({cfg.seed_source}; "
        f"Z1_EVAL_SEED, namespace >= {dr.EVAL_SEED_BASE}, never a harvest seed)")
    if cfg.policy_kind == EXPERT:
        log("policy: the scripted PushExpert, in-process (the harness check)")
        log("drive: position + the expert's own velocity feedforward (Z1_EVAL_FEEDFORWARD does not apply)")
    else:
        log(f"policy: LeRobot checkpoint served at {cfg.policy_host}:{cfg.policy_port} "
            "(smolvla_server.py in the lerobot image)")
        log("drive: position + velocity feedforward from consecutive commands (Z1_EVAL_FEEDFORWARD=difference)"
            if cfg.feedforward == FEEDFORWARD_DIFFERENCE else
            "drive: position-only, no velocity feedforward (Z1_EVAL_FEEDFORWARD=none)")
    log(f"gripper: {'on (Z1_GRIPPER)' if cfg.gripper_flag else 'off unless the checkpoint state dim is 7'}")
    log(f"camera: {cfg.camera_res[0]}x{cfg.camera_res[1]} render, policy image "
        f"{cfg.image_res[0]}x{cfg.image_res[1]}, mp4 per episode: {'yes' if cfg.video else 'no'}")
    if cfg.inject_blank:
        log(f"fault injection: blank frame at (episode: frame) {cfg.inject_blank}")
    for episode in range(cfg.episodes):
        log(dr.summarize(dr.sample_eval(cfg.split, cfg.run_seed, episode, n_cubes=2, task=TASK)))
    log(f"output: {cfg.output}/{{summary.json, episodes/episode_NNN.json, videos/episode_NNN.mp4}}")
    payload = tracking_payload(cfg, {
        "episodes": cfg.episodes, METRIC: None, "mean_final_goal_distance_m": None,
        "gripper": cfg.gripper_flag, "counts": {**{o: 0 for o in OUTCOMES}, "scored": 0}})
    log(f"tracking: run {payload['run_name']}, metric {METRIC}, tags {json.dumps(payload['tags'])}")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv != ["--dry-run"]:
        print("usage: eval_loop.py --dry-run   (the eval itself is z1_eval.py; "
              "configuration is Z1_EVAL_* in the environment)")
        return 2
    try:
        cfg = resolve_config()
    except ValueError as exc:
        print(f"EVAL_FAIL: {exc}", file=sys.stderr)
        return 2
    describe(cfg)
    print("EVAL_DRY_RUN_OK: nothing was simulated or written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
