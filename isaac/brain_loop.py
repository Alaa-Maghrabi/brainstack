#!/usr/bin/env python3
"""Closed loop of the brain on the Z1 pick-and-place task — the Isaac-free half.

Two arms on the SAME scenes (same eval seed, same randomization per episode):

  flat      the episode's instruction ("pick up the red cube and place it on
            the green pad") goes straight to GR00T for the whole episode;
  subgoal   Cosmos-Reason2-2B plans subgoals from the episode's first frame and
            they are issued one at a time on the shared switching rule.

`z1_brain.py` boots Kit and owns the scene; everything that decides what a run
MEANS is here, where the offline suite runs it on fakes:

* the configuration (`Z1_BRAIN_*`, see `resolve_config`);
* the frames phase (`capture_frames`): one seeded reset per episode, the start
  frame saved as a PNG for the reasoner, `frames.json`;
* the episode loop (`run_episode`): camera frame + measured joints + the
  current instruction -> the policy client -> a chunk of joint commands
  (gripper included), `n_action_steps` of it applied, one sim frame each,
  every command with a velocity target for the drives as in the harvest (the
  client's own, else the difference of consecutive commands — `Z1_BRAIN_FEEDFORWARD`);
* scoring: the scene's own detector, `pick_place_task.placed` at the LAST
  frame (cube_0 on the pad and resting) — the harvest's `next.success`;
* outcomes: a blank camera frame, an unreachable policy or a wrongly shaped
  reply is a HARNESS failure, counted apart from a policy failure and left out
  of every rate;
* one mp4 per episode and arm from the fixed viewer camera with the instruction
  the policy was given drawn under the picture, the per-episode JSON (arm,
  instruction, seed, success, steps, latency, subgoal trace), `summary.json`
  (success flat vs subgoal per instruction, latency, VRAM as measured) and the
  tracking payload.

The planning and switching rule is NOT here: it is reasoner/subgoal_plan.py,
the module the LIBERO loop (reasoner/loop_libero.py) runs on too. The planner
itself runs in the groot image (reasoner/plan_frames.py), between the two
Isaac phases, so the reasoner is loaded, measured and freed before the policy
server is up: frames -> plan -> serve -> run.

The sim is anything shaped like `z1_scene.SceneEnv` (or `pick_place_fake.FakeSceneEnv`):

    env.home                                   float32 rest joints (7)
    env.reset(randomization, warmup_budget)    -> (frame, measurement)
    env.step(positions, velocities | None)     -> (frame, measurement)
    env.rerender()                             -> frame   (render, no physics)
    env.measure()                              -> measurement

The policy is anything shaped like `groot/policy_client.PolicyClient`:
`info()`, `reset()`, `get_action(observation) -> (action, meta)`. Optional
hooks: `begin_episode(randomization)`, `episode_info()`, `randomization(episode)`
(the client brings its own scenes) and `observe(step, measurement)` (the scene
after each applied action). `replay_policy.ReplayClient` uses all four: it
feeds a harvest's recorded actions back through this loop
(`Z1_BRAIN_POLICY=replay:<dataset root>`).

    python isaac/brain_loop.py --dry-run     # the whole pipeline on FAKES: a kinematic
                                             # scene, a canned planner, the scripted
                                             # expert as the policy. No Isaac, no model.
"""

from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import domain_randomization as dr  # noqa: E402
import eval_loop as el  # noqa: E402
from frames import _blank, parse_res, resize_rgb, to_rgb_uint8  # noqa: E402
import pick_place_task as ppt  # noqa: E402
import push_task as pt  # noqa: E402
import replay_policy as rp  # noqa: E402
import z1_urdf  # noqa: E402


def _sibling(env_name: str, sibling: str, mounted: str) -> str:
    """Where another stack's tree is: an explicit env var, the checkout's
    sibling directory, or the path the wrapper bind-mounts it at."""
    explicit = (os.environ.get(env_name) or "").strip()
    if explicit:
        return explicit
    beside = os.path.join(os.path.dirname(HERE), sibling)
    return beside if os.path.isdir(beside) else mounted


# reasoner/: the shared planning + switching module. groot/: policy_client.py.
REASONER_DIR = _sibling("BRAINSTACK_REASONER_DIR", "reasoner", "/opt/brainstack-reasoner")
GROOT_DIR = _sibling("BRAINSTACK_GROOT_DIR", "groot", "/opt/brainstack-groot")
sys.path.insert(0, REASONER_DIR)
try:
    import subgoal_plan as sp  # noqa: E402
except ImportError as exc:  # pragma: no cover - a mis-mounted container
    raise ImportError(
        f"cannot import reasoner/subgoal_plan.py from {REASONER_DIR} ({exc}) — the brain runner shares "
        "its planning/switching code with the LIBERO loop; mount the checkout's reasoner/ at "
        "/opt/brainstack-reasoner or set BRAINSTACK_REASONER_DIR") from exc

SCHEMA_VERSION = 1
TASK = ppt.TASK_KIND
ARMS = sp.ARMS
EXPERT = el.EXPERT
REPLAY = rp.KIND                   # Z1_BRAIN_POLICY=replay:<dataset root>, see replay_policy.py
N_JOINTS = 7                       # six arm joints + jointGripper: a pick-and-place scene always has the jaw
METRIC = "sim_pick_place_success_rate"
PHASES = ("frames", "run")
DEFAULT_OUTPUT_ROOT = "/checkpoints/isaac/brain"
DEFAULT_PORT = 8604                # groot/serve_policy.py
EXPERT_CAMERA = "harvest_camera"
EXPERT_JOINTS = "joints"

SUCCESS, POLICY_FAILURE, HARNESS_FAILURE = el.SUCCESS, el.POLICY_FAILURE, el.HARNESS_FAILURE
OUTCOMES = el.OUTCOMES
# failure_reason values. The first two are the policy's; the rest are the harness's.
NOT_PLACED = "not_placed"
INVALID_ACTION = el.INVALID_ACTION
BLANK_FRAME = el.BLANK_FRAME
POLICY_UNAVAILABLE = el.POLICY_UNAVAILABLE
ACTION_SHAPE = el.ACTION_SHAPE
RESET_FRAME = el.RESET_FRAME
EXIT_PRECONDITION = 2


class ModalityError(ValueError):
    """The served policy's keys/dims do not describe a 7-joint Z1 with one camera."""


# ------------------------------------------------------------------- config
@dataclass
class BrainConfig:
    phase: str = "run"
    policy: str = EXPERT            # "expert" (in-process stub), "replay:<dataset root>" (a harvest's
                                    # recorded actions) or the served checkpoint's path
    label: str = EXPERT
    arms: tuple = ARMS
    episodes: int = 5
    per_instruction: int | None = None   # when set, `episodes` was derived from it (episodes_for)
    split: str = "id"
    run_seed: int = dr.EVAL_SEED_BASE
    seed_source: str = "default"
    frames: int = pt.DEFAULT_FRAMES[TASK]
    fps: int = 30
    n_action_steps: int = 8         # actions executed per chunk
    steps_per_subgoal: int | None = None
    output: str = ""
    plans: str = ""                 # plans.json (default <output>/plans.json)
    overwrite: bool = False
    video: bool = True
    policy_host: str = "127.0.0.1"
    policy_port: int = DEFAULT_PORT
    policy_timeout_s: float = 60.0
    policy_wait_s: float = 900.0
    warmup_budget: int = 188
    render_retries: int = 2
    inject_blank: dict = field(default_factory=dict)   # {episode: frame} — fault injection, every arm
    camera_res: tuple = (512, 512)
    image_res: tuple = (256, 256)
    state_layout: tuple = ()        # ((key, dim), ...) — only when the server's keys are ambiguous
    start_frame_tol: float = 10.0   # mean |pixel| a start frame may differ from the planned one
    start_state_tol_m: float = 0.005
    feedforward: str = el.FEEDFORWARD_DIFFERENCE   # velocity target for a chunk that carries none

    @property
    def policy_kind(self) -> str:
        if self.policy == EXPERT:
            return EXPERT
        return REPLAY if rp.is_replay(self.policy) else "checkpoint"

    @property
    def replay_root(self) -> str:
        return rp.replay_root(self.policy)

    @property
    def seed_index(self) -> int:
        return self.run_seed - dr.EVAL_SEED_BASE

    @property
    def plans_path(self) -> str:
        return self.plans or os.path.join(self.output, "plans.json")

    @property
    def frames_path(self) -> str:
        return os.path.join(self.output, "frames.json")


def parse_layout(text: str | None) -> tuple:
    """`"arm:6,gripper:1"` -> `(("arm", 6), ("gripper", 1))`."""
    out = []
    for item in (text or "").replace(" ", "").split(","):
        if not item:
            continue
        key, _, dim = item.rpartition(":")
        if not key or not dim.isdigit() or int(dim) < 1:
            raise ValueError(f"Z1_BRAIN_STATE_LAYOUT item {item!r} is not KEY:DIM")
        out.append((key, int(dim)))
    if out and sum(d for _, d in out) != N_JOINTS:
        raise ValueError(f"Z1_BRAIN_STATE_LAYOUT dims sum to {sum(d for _, d in out)}, the arm has {N_JOINTS} joints")
    return tuple(out)


def episodes_for(split: str, run_seed: int, per_instruction: int, limit: int = 400) -> int:
    """The smallest N for which the first N seeded episodes hold at least
    `per_instruction` episodes of EVERY instruction. The variant is part of each
    episode's seeded draw, so a fixed count cannot promise that; this one is a
    pure function of (split, run seed), so every phase's container agrees on it."""
    counts = {text: 0 for text in ppt.INSTRUCTIONS}
    for episode in range(limit):
        counts[dr.sample_eval(split, run_seed, episode, n_cubes=2, task=TASK)["instruction"]] += 1
        if min(counts.values()) >= per_instruction:
            return episode + 1
    raise ValueError(f"Z1_BRAIN_PER_INSTRUCTION={per_instruction}: {limit} seeded episodes do not hold that "
                     f"many of every instruction ({counts})")


def resolve_config(environ=None) -> BrainConfig:
    """`Z1_BRAIN_*` -> a validated `BrainConfig`. Raises ValueError on a bad
    value rather than running something other than what was asked for."""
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

    def number(name: str, default: float) -> float:
        raw = get(name, str(default))
        try:
            return float(raw)
        except ValueError as exc:
            raise ValueError(f"{name}={raw!r} is not a number") from exc

    phase = get("Z1_BRAIN_PHASE", "run").lower()
    if phase not in PHASES:
        raise ValueError(f"Z1_BRAIN_PHASE={phase!r}: expected one of {PHASES}")
    split = get("Z1_BRAIN_SPLIT", "id").lower()
    if split not in dr.EVAL_SPLITS:
        raise ValueError(f"Z1_BRAIN_SPLIT={split!r}: expected one of {dr.EVAL_SPLITS}")
    arms = tuple(a for a in get("Z1_BRAIN_ARMS", ",".join(ARMS)).replace(" ", "").lower().split(",") if a)
    bad = [a for a in arms if a not in ARMS]
    if bad or not arms or len(set(arms)) != len(arms):
        raise ValueError(f"Z1_BRAIN_ARMS={','.join(arms)!r}: a comma-separated subset of {ARMS}, each once")
    try:
        # The eval's seed namespace and index rule: never a harvest seed.
        run_seed, seed_source = dr.resolve_eval_seed({dr.EVAL_SEED_ENV: get("Z1_BRAIN_SEED")})
    except ValueError as exc:
        raise ValueError(str(exc).replace(dr.EVAL_SEED_ENV, "Z1_BRAIN_SEED")) from exc
    policy = get("Z1_BRAIN_POLICY", EXPERT)
    replay = rp.is_replay(policy)
    if replay:
        # A replay ignores the instruction, so there is one arm and nothing to
        # plan; its episodes are the dataset's, not the eval's seeded draws.
        rp.replay_root(policy)
        if phase != "run":
            raise ValueError(f"Z1_BRAIN_PHASE={phase!r}: a replay has nothing to plan, only the run phase")
        if get("Z1_BRAIN_ARMS") and arms != ("flat",):
            raise ValueError(f"Z1_BRAIN_ARMS={','.join(arms)!r}: a replay runs the flat arm only (recorded "
                             "actions do not depend on the instruction)")
        arms = ("flat",)
        if get("Z1_BRAIN_PER_INSTRUCTION"):
            raise ValueError("Z1_BRAIN_PER_INSTRUCTION does not apply to a replay: its episodes are the "
                             "dataset's first expert-successful ones (Z1_BRAIN_EPISODES)")
    steps_per_subgoal = get("Z1_BRAIN_STEPS_PER_SUBGOAL")
    per_instruction = integer("Z1_BRAIN_PER_INSTRUCTION", 1, 1) if get("Z1_BRAIN_PER_INSTRUCTION") else None
    if per_instruction is not None and get("Z1_BRAIN_EPISODES"):
        raise ValueError("Z1_BRAIN_PER_INSTRUCTION and Z1_BRAIN_EPISODES are both set: give the exact episode "
                         "count or the per-instruction minimum, not both")
    cfg = BrainConfig(
        phase=phase,
        policy=policy,
        label=re.sub(r"[^A-Za-z0-9._-]+", "-", get("Z1_BRAIN_POLICY_LABEL")) or policy_label(policy),
        arms=arms,
        episodes=(episodes_for(split, run_seed, per_instruction) if per_instruction is not None
                  else integer("Z1_BRAIN_EPISODES", 10 if replay else 5, 1)),
        per_instruction=per_instruction,
        split=split,
        run_seed=run_seed,
        seed_source=seed_source,
        frames=integer("Z1_BRAIN_FRAMES", pt.DEFAULT_FRAMES[TASK], 1),
        fps=integer("Z1_BRAIN_FPS", 30, 1),
        n_action_steps=integer("Z1_BRAIN_N_ACTION_STEPS", 8, 1),
        steps_per_subgoal=integer("Z1_BRAIN_STEPS_PER_SUBGOAL", 1, 1) if steps_per_subgoal else None,
        overwrite=el._truthy(environ.get("Z1_BRAIN_OVERWRITE"), False),
        video=el._truthy(environ.get("Z1_BRAIN_VIDEO"), True),
        policy_host=get("Z1_BRAIN_POLICY_HOST", "127.0.0.1"),
        policy_port=integer("Z1_BRAIN_POLICY_PORT", DEFAULT_PORT, 1),
        policy_timeout_s=number("Z1_BRAIN_POLICY_TIMEOUT", 60.0),
        policy_wait_s=number("Z1_BRAIN_POLICY_WAIT", 900.0),
        warmup_budget=integer("Z1_BRAIN_WARMUP_BUDGET", 188, 0),
        render_retries=integer("Z1_BRAIN_RENDER_RETRIES", 2, 0),
        inject_blank=parse_inject_blank(environ.get("Z1_BRAIN_INJECT_BLANK")),
        camera_res=parse_res(get("Z1_BRAIN_CAMERA_RES", "512x512")),
        image_res=parse_res(get("Z1_BRAIN_IMAGE_RES", "256x256")),
        state_layout=parse_layout(environ.get("Z1_BRAIN_STATE_LAYOUT")),
        start_frame_tol=number("Z1_BRAIN_START_FRAME_TOL", 10.0),
        feedforward=el.resolve_feedforward("Z1_BRAIN_FEEDFORWARD", environ.get("Z1_BRAIN_FEEDFORWARD")),
    )
    cfg.output = get("Z1_BRAIN_OUTPUT") or default_output(cfg)
    cfg.plans = get("Z1_BRAIN_PLANS")
    return cfg


def parse_inject_blank(text: str | None) -> dict:
    try:
        return el.parse_inject_blank(text)
    except ValueError as exc:
        raise ValueError(str(exc).replace("Z1_EVAL_INJECT_BLANK", "Z1_BRAIN_INJECT_BLANK")) from exc


def policy_label(policy: str) -> str:
    """`expert`, `replay:<root>` -> `replay-<dataset name>`, or for a GR00T checkpoint
    `<run>/checkpoint-N` -> `<run>-checkpoint-N` (else whatever `eval_loop.policy_label`
    makes of the path)."""
    if rp.is_replay(policy):
        name = policy[len(rp.PREFIX):].rstrip("/").rsplit("/", 1)[-1]
        return re.sub(r"[^A-Za-z0-9._-]+", "-", f"replay-{name}").strip("-")
    parts = [p for p in policy.replace("\\", "/").split("/") if p]
    if len(parts) >= 2 and re.fullmatch(r"checkpoint-\d+", parts[-1]):
        return re.sub(r"[^A-Za-z0-9._-]+", "-", f"{parts[-2]}-{parts[-1]}").strip("-")
    return el.policy_label(policy)


def default_output(cfg: BrainConfig) -> str:
    return f"{DEFAULT_OUTPUT_ROOT}/{cfg.label}_{cfg.split}_seed{cfg.seed_index}"


def run_name(cfg: BrainConfig) -> str:
    return f"isaac-brain-{cfg.label}-{cfg.split}"


def episode_key(episode: int) -> str:
    return f"episode_{int(episode):03d}"


def sample(cfg: BrainConfig, episode: int) -> dict:
    """Episode `episode`'s scene and instruction: the eval's seeded draw for the pick-and-place task."""
    return dr.sample_eval(cfg.split, cfg.run_seed, episode, n_cubes=2, task=TASK)


def load_replay(cfg: BrainConfig):
    """The dataset of a replay run (`rp.ReplayDataset`), or None for any other
    policy. ValueError (`rp.ReplayError`) when it cannot be replayed as asked."""
    if cfg.policy_kind != REPLAY:
        return None
    return rp.ReplayDataset.load(cfg.replay_root, cfg.episodes, cfg.frames, cfg.fps)


def replay_client(cfg: BrainConfig, dataset) -> "rp.ReplayClient":
    return rp.ReplayClient(dataset, cfg.n_action_steps, sp.LANGUAGE_KEY)


def joint_limits() -> tuple:
    limit_map, names = z1_urdf.joint_limits(gripper=True), z1_urdf.joint_names(True)
    return [limit_map[n][0] for n in names], [limit_map[n][1] for n in names]


# ----------------------------------------------------- the policy's modality
@dataclass
class Modality:
    """How this scene maps onto the served policy's keys (from its `info`)."""

    video_keys: list
    state_layout: list              # [(key, dim), ...] summing to N_JOINTS
    action_keys: list
    language_key: str
    action_horizon: int

    def describe(self) -> dict:
        return {"video_keys": self.video_keys, "state_layout": [list(x) for x in self.state_layout],
                "action_keys": self.action_keys, "language_key": self.language_key,
                "action_horizon": self.action_horizon}


def resolve_modality(info: dict, cfg: BrainConfig) -> Modality:
    """The server's `info` -> a `Modality`, or ModalityError saying what does not fit.

    The scene has ONE camera and 7 measured joint positions. Every video key
    the checkpoint lists gets that camera's frame. The state vector is split
    over the checkpoint's state keys: one key takes all 7; two take 6 + 1 (arm,
    gripper); seven take one each; anything else needs `Z1_BRAIN_STATE_LAYOUT`
    ("key:dim,..."), which also overrides those defaults.
    """
    modality = (info or {}).get("modality") or {}
    video, state, action = (list(modality.get(k) or []) for k in ("video", "state", "action"))
    if not video or not state or not action:
        raise ModalityError(f"the policy server's info lists no video/state/action keys: {modality}")
    if cfg.state_layout:
        layout = list(cfg.state_layout)
        if [k for k, _ in layout] != state:
            raise ModalityError(f"Z1_BRAIN_STATE_LAYOUT keys {[k for k, _ in layout]} are not the "
                                f"checkpoint's state keys {state} (same names, same order)")
    elif len(state) == 1:
        layout = [(state[0], N_JOINTS)]
    elif len(state) == 2:
        layout = [(state[0], N_JOINTS - 1), (state[1], 1)]
    elif len(state) == N_JOINTS:
        layout = [(k, 1) for k in state]
    else:
        raise ModalityError(f"cannot split {N_JOINTS} joint positions over the state keys {state}; "
                            "set Z1_BRAIN_STATE_LAYOUT=key:dim,...")
    horizon = info.get("action_horizon")
    if horizon is None or int(horizon) < 1:
        raise ModalityError(f"the policy server reports no action_horizon ({horizon!r})")
    if cfg.n_action_steps > int(horizon):
        raise ModalityError(f"Z1_BRAIN_N_ACTION_STEPS={cfg.n_action_steps} > the server's action_horizon {horizon}")
    language = modality.get("language") or [sp.LANGUAGE_KEY]
    return Modality(video, layout, action, language[0], int(horizon))


def build_observation(frame, measurement: dict, instruction: str, modality: Modality,
                      image_res: tuple) -> dict:
    """One instant as the server's batched observation: the camera frame (at the
    policy's image size) under every video key, the 7 measured joint positions
    split over the state keys, and the instruction the arm issues right now."""
    image = resize_rgb(to_rgb_uint8(frame), image_res[0], image_res[1])
    q = np.asarray(measurement["joint_positions"], dtype=np.float32).reshape(-1)[:N_JOINTS]
    state, at = {}, 0
    for key, dim in modality.state_layout:
        state[key] = q[at:at + dim]
        at += dim
    return sp.batched_observation({k: image for k in modality.video_keys}, state, instruction,
                                  language_key=modality.language_key)


def joint_chunk(action: dict, keys: list) -> np.ndarray:
    """The server's `{key: (1, horizon, D_k)}` reply -> `(horizon, 7)` joint position
    commands, the keys joined in the server's order (what
    `policy_client.stack_action` returns, minus the batch axis). ValueError when
    the reply is not that."""
    if not isinstance(action, dict):
        raise ValueError(f"the action reply is a {type(action).__name__}, not a dict of arrays")
    missing = [k for k in keys if k not in action]
    if missing:
        raise ValueError(f"the action reply lacks keys {missing}; it has {sorted(action)}")
    parts = []
    for k in keys:
        a = np.asarray(action[k], dtype=np.float32)
        if a.ndim != 3 or a.shape[0] != 1:
            raise ValueError(f"action {k!r}: expected (1, horizon, D), got {a.shape}")
        parts.append(a[0])
    if len({p.shape[0] for p in parts}) != 1:
        raise ValueError(f"action keys disagree on the horizon: {[p.shape[0] for p in parts]}")
    chunk = np.concatenate(parts, axis=-1)
    if chunk.shape[1] != N_JOINTS:
        raise ValueError(f"the action is {chunk.shape[1]} values per step for {N_JOINTS} joints")
    return chunk


# ------------------------------------------------------------ the expert stub
class ExpertClient:
    """The scripted `PickPlaceExpert` behind the policy-client interface — the
    harness check (`Z1_BRAIN_POLICY=expert`), no server, no model.

    It is NOT a policy under test: it reads cube_0's pose from the scene
    (privileged) and ignores the instruction text, so its two arms differ only
    in what the video caption and the trace say. What it proves is the loop:
    observation in, chunk out, joints commanded, the detector scoring.

    A chunk is `n_action_steps` expert frames. The first is computed from the
    cube and joints as measured now; the rest of the chunk cannot see the
    future, so they get the cube's position only and no joint feedback (the
    expert then skips its settle waits and its lift check for those frames).
    """

    def __init__(self, env, cfg: BrainConfig) -> None:
        self.env, self.frames, self.fps, self.n = env, cfg.frames, cfg.fps, cfg.n_action_steps
        self.kinematics = pt.Z1Kinematics(gripper=True)
        self.expert, self.i, self.requests = None, 0, 0

    def info(self) -> dict:
        return {"policy": EXPERT, "embodiment_tag": "z1_sim_expert_stub",
                "modality": {"video": [EXPERT_CAMERA], "state": [EXPERT_JOINTS], "action": [EXPERT_JOINTS],
                             "language": [sp.LANGUAGE_KEY]},
                "action_horizon": self.n, "requests_served": self.requests,
                "vram": {"measured": False, "device": "none (scripted expert, no model)"}}

    def begin_episode(self, randomization: dict) -> None:
        cube = randomization["cubes"][0]
        self.expert = ppt.PickPlaceExpert(
            self.kinematics, np.asarray(self.env.home, dtype=np.float32), cube["position_xy_m"],
            cube["yaw_rad"], cube["size_m"], randomization["goal"]["position_m"], self.frames, self.fps)
        self.i = 0

    def reset(self) -> dict:
        return {}

    def get_action(self, observation: dict):
        measurement = self.env.measure()
        cube = np.asarray(measurement["cube_0"], dtype=np.float64)
        q = np.asarray(observation["state"][EXPERT_JOINTS], dtype=np.float64).reshape(-1)
        rows, rates = [], []
        for t in range(self.n):
            first = t == 0
            # Frame 0 has no "previous frame" measurement, as in the harvest.
            rows.append(self.expert.step(self.i, cube if first else cube[:2],
                                         q if (first and self.i > 0) else None))
            rates.append(self.expert.velocity.copy())
            self.i += 1
        self.requests += 1
        return ({EXPERT_JOINTS: np.stack(rows)[None].astype(np.float32)},
                {"velocity": np.stack(rates).astype(np.float32), "phase": self.expert.phase})

    def episode_info(self) -> dict:
        if self.expert is None:
            return {}
        return {"regrasps": self.expert.regrasps, "final_phase": self.expert.phase,
                "worst_ik_error_mm": round(max(self.expert.hover_err, self.expert.ik_err) * 1000.0, 2)}

    def close(self) -> None:
        pass


# ------------------------------------------------------------- frames phase
def frame_sha256(frame) -> str:
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(to_rgb_uint8(frame)).tobytes()).hexdigest()


def start_state(measurement: dict) -> dict:
    return {k: [float(v) for v in np.asarray(measurement[k]).reshape(-1)]
            for k in ("cube_0", "cube_1", "joint_positions")}


def prepare_frames_output(cfg: BrainConfig) -> Path:
    """The run directory for a frames phase. An existing `frames.json` is an
    earlier run's start frames (and maybe its plans): refuse without overwrite."""
    out = Path(cfg.output)
    if (out / "frames.json").exists() and not cfg.overwrite:
        raise FileExistsError(
            f"{out}/frames.json exists — an earlier run's start frames. Pass --overwrite "
            "(Z1_BRAIN_OVERWRITE=1) to replace them, or --output for another directory")
    (out / "frames").mkdir(parents=True, exist_ok=True)
    for stale in (out / "frames").glob("episode_*.png"):
        stale.unlink()
    for name in ("frames.json", "plans.json", "summary.json"):  # all three describe the OLD frames
        (out / name).unlink(missing_ok=True)
    return out


def capture_frames(env, cfg: BrainConfig, log=print, extra: dict | None = None) -> dict:
    """The frames phase: reset every episode's scene once, save its first
    camera frame for the reasoner and what the scene looked like in numbers.
    Writes `<output>/frames/episode_NNN.png` and `<output>/frames.json`.

    A reset that renders no image leaves a `blank` entry: it is not planned,
    and the run phase will report its own blank-frame harness failure there.
    """
    from PIL import Image

    out = prepare_frames_output(cfg)
    entries, t0 = [], time.perf_counter()
    for episode in range(cfg.episodes):
        randomization = sample(cfg, episode)
        log(dr.summarize(randomization))
        frame, measurement = env.reset(randomization, cfg.warmup_budget)
        frame, rerenders, injected = el._read_frame(env, frame, cfg, episode, RESET_FRAME)
        entry = {"key": episode_key(episode), "episode": episode,
                 "seed": int(randomization["episode_seed"]), "run_seed": cfg.run_seed, "split": cfg.split,
                 "instruction": randomization["instruction"], "variant": randomization["variant"],
                 "blank": bool(_blank(frame)), "blank_injected": bool(injected), "rerenders": rerenders,
                 "start_frame": None, "start_frame_sha256": None, "start_state": start_state(measurement)}
        if not entry["blank"]:
            rgb = to_rgb_uint8(frame)
            path = out / "frames" / f"{entry['key']}.png"
            Image.fromarray(rgb).save(path)
            entry.update(start_frame=str(path), start_frame_sha256=frame_sha256(rgb),
                         frame_size=[int(rgb.shape[0]), int(rgb.shape[1])],
                         frame_std=round(float(rgb.std()), 2))
        entries.append(entry)
        log(f"  frame {entry['key']}: " + ("BLANK — no start frame, the reasoner will not plan it"
                                            if entry["blank"] else
                                            f"{entry['start_frame']} for {entry['instruction']!r}"))
    doc = {"schema_version": SCHEMA_VERSION, "task": TASK, "split": cfg.split,
           "scenes": plan_scenes(cfg),
           "seed": {"run_seed": cfg.run_seed, "index": cfg.seed_index, "source": cfg.seed_source},
           "episodes": cfg.episodes, "camera_res": list(cfg.camera_res),
           "seed_rule": "domain_randomization.sample_eval(split, run_seed, episode, task='pick_place')",
           "entries": entries, "n_frames": sum(1 for e in entries if not e["blank"]),
           "n_blank": sum(1 for e in entries if e["blank"]),
           "frames_seconds": round(time.perf_counter() - t0, 1), "output": cfg.output,
           "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **(extra or {})}
    (out / "frames.json").write_text(json.dumps(doc, indent=2) + "\n")
    return doc


# ------------------------------------------------------ the planned start
def load_planned_frame(plan: dict | None, plans_dir: str | None):
    """The PNG the reasoner planned from, as `(H, W, 3)` uint8, or None when the
    plan has none (blank reset) or it cannot be read."""
    if not plan or not plan.get("start_frame"):
        return None
    from PIL import Image

    candidates = [plan["start_frame"]]
    if plans_dir:
        candidates.append(os.path.join(plans_dir, "frames", os.path.basename(plan["start_frame"])))
    path = next((c for c in candidates if os.path.isfile(c)), None)
    if path is None:
        return None
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def frame_delta(frame, planned) -> float | None:
    """Mean absolute pixel difference (0..255), or None when the two cannot be compared."""
    if planned is None:
        return None
    a, b = to_rgb_uint8(frame), np.asarray(planned, dtype=np.uint8)
    if a.shape != b.shape:
        return None
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


def state_delta(measurement: dict, planned_state: dict | None) -> float | None:
    """How far (m) the cubes are from where they were when the frame was planned."""
    if not planned_state:
        return None
    return float(max(np.linalg.norm(np.asarray(measurement[k], dtype=np.float64)[:3]
                                    - np.asarray(planned_state[k], dtype=np.float64)[:3])
                     for k in ("cube_0", "cube_1")))


# -------------------------------------------------------------- the episode
def run_episode(env, client, modality: Modality, randomization: dict, cfg: BrainConfig, episode: int,
                arm: str, subgoals: list | None, limits, plan: dict | None = None, planned_frame=None,
                video=None) -> dict:
    """One closed-loop rollout of one arm; returns the episode record (JSON-ready).

    Fixed horizon, like the harvest: `cfg.frames` sim frames, success when
    cube_0 is on the pad and resting at the LAST one. The instruction is read
    from the arm's `InstructionFeed` once per policy request, so a subgoal
    switch lands on a chunk boundary; `n_action_steps` of each chunk are
    applied, one sim frame each. A blank camera frame ends the episode at once
    as a harness failure — the policy never sees a frame that is not the scene.

    Every command goes to the drives with a velocity target, as the harvest's
    did: the client's own (`meta["velocity"]`, the expert stub), else the
    difference of consecutive chunk rows (`el.difference_rates`), else none
    (`cfg.feedforward == "none"`, position-only).

    `plan` (the reasoner's entry for this episode) and `planned_frame` (the PNG
    it planned from) are what the start is checked against: the record carries
    the pixel and cube-pose distance to the planned start and
    `start_frame_match` (None when there was nothing to compare with).
    """
    instruction = randomization["instruction"]
    goal = randomization["goal"]["position_m"]
    feed = sp.InstructionFeed(arm, instruction, subgoals, cfg.frames, cfg.n_action_steps,
                              cfg.steps_per_subgoal)
    lower, upper = (np.asarray(x, dtype=np.float32) for x in limits)
    record = {
        "episode_index": episode, "arm": arm, "key": episode_key(episode),
        "seed": int(randomization["episode_seed"]), "run_seed": cfg.run_seed, "split": cfg.split,
        "variant": randomization["variant"],
        "outcome": None, "success": False, "failure_reason": None, "detail": None,
        "frames": cfg.frames, "steps": 0, "n_action_steps": cfg.n_action_steps, "chunk_requests": 0,
        "policy_latency_ms": None, "policy_ms_mean": None, "policy_ms_max": None,
        "plan_valid": bool(plan and plan.get("valid")), "plan_checks": (plan or {}).get("checks"),
        "reasoner_latency_ms": (plan or {}).get("latency_ms"),
        "blank_frame_at": None, "blank_injected": False, "rerenders": 0, "actions_clipped": 0,
        "initial_pad_distance_m": None, "final_pad_distance_m": None, "final_height_m": None,
        "peak_lift_m": None, "ever_placed": False, "first_placed_step": None,
        "start_frame_sha256": None, "planned_frame_sha256": (plan or {}).get("start_frame_sha256"),
        "start_frame_delta": None, "start_state_delta_m": None, "start_frame_match": None,
        "video": None, "video_frames": 0, "video_codec": None, "policy_info": {},
        "feedforward": None, "feedforward_peak_rad_s": None,
        "randomization": randomization,
    }
    env_states, latencies = [], []
    previous, peak_rate = None, 0.0   # last command applied; largest velocity target sent
    t0 = time.perf_counter()

    def finish(outcome: str, reason: str | None = None, detail: str | None = None) -> dict:
        record.update(feed.record())
        record.update(outcome=outcome, success=outcome == SUCCESS, failure_reason=reason, detail=detail,
                      steps=len(env_states), chunk_requests=len(latencies),
                      wall_s=round(time.perf_counter() - t0, 3))
        if env_states:
            states = np.stack(env_states)
            planar, height = ppt.goal_distance(states, goal)
            on_pad = ppt.placed(states, goal)
            record.update(final_pad_distance_m=float(planar[-1]), final_height_m=float(height[-1]),
                          peak_lift_m=float(height.max()), ever_placed=bool(on_pad.any()),
                          first_placed_step=int(np.argmax(on_pad)) + 1 if on_pad.any() else None)
        if latencies:
            record.update(policy_latency_ms=round(statistics.median(latencies), 2),
                          policy_ms_mean=round(float(np.mean(latencies)), 3),
                          policy_ms_max=round(float(np.max(latencies)), 3))
        if video is not None:
            record["video_frames"] = video.close()
            if record["video_frames"]:
                record.update(video=str(video.path), video_codec=video.codec)
        try:
            record["policy_info"] = client.episode_info() if hasattr(client, "episode_info") else {}
        except Exception:  # noqa: BLE001 — diagnostics only
            pass
        return record

    def blank(index: int, injected: bool) -> dict:
        record.update(blank_frame_at=index, blank_injected=injected)
        where = "after the reset" if index == RESET_FRAME else f"at frame {index}"
        how = "injected by Z1_BRAIN_INJECT_BLANK" if injected else (
            f"still blank after {cfg.render_retries} re-render(s)")
        return finish(HARNESS_FAILURE, BLANK_FRAME, f"blank camera frame {where} ({how})")

    def shoot(frame, idx: int, text: str, step: int) -> None:
        if video is not None:
            video.add(sp.with_caption(to_rgb_uint8(frame), feed.caption(idx, text, step)))

    frame, measurement = env.reset(randomization, cfg.warmup_budget)
    frame, rerenders, injected = el._read_frame(env, frame, cfg, episode, RESET_FRAME)
    record["rerenders"] += rerenders
    if _blank(frame):
        return blank(RESET_FRAME, injected)
    planar0, _ = ppt.goal_distance(el.environment_state(measurement, goal)[None], goal)
    delta = frame_delta(frame, planned_frame)
    moved = state_delta(measurement, (plan or {}).get("start_state"))
    record.update(initial_pad_distance_m=float(planar0[0]), start_frame_sha256=frame_sha256(frame),
                  start_frame_delta=None if delta is None else round(delta, 3),
                  start_state_delta_m=None if moved is None else round(moved, 5))
    if plan is not None and plan.get("start_frame"):
        # Proven by pixels and by cube poses, not by the seed: a start that is
        # not the planned one is reported, never scored silently.
        record["start_frame_match"] = bool(delta is not None and delta <= cfg.start_frame_tol
                                           and moved is not None and moved <= cfg.start_state_tol_m)
    try:
        if hasattr(client, "begin_episode"):
            client.begin_episode(randomization)
        client.reset()
    except Exception as exc:  # noqa: BLE001 — the harness's fault, whatever the client raised
        return finish(HARNESS_FAILURE, POLICY_UNAVAILABLE, f"reset: {type(exc).__name__}: {exc}")

    # A client may watch the scene after each applied action (the replay's
    # tracking error); it changes nothing about what is commanded.
    observe = getattr(client, "observe", None)
    step = 0
    idx, text = feed.at(0)
    shoot(frame, idx, text, 0)
    while step < cfg.frames:
        idx, text = feed.at(step)
        observation = build_observation(frame, measurement, text, modality, cfg.image_res)
        t_policy = time.perf_counter()
        try:
            action, meta = client.get_action(observation)
        except Exception as exc:  # noqa: BLE001 — server down, timeout, refused observation
            return finish(HARNESS_FAILURE, POLICY_UNAVAILABLE, f"frame {step}: {type(exc).__name__}: {exc}")
        latencies.append((time.perf_counter() - t_policy) * 1000.0)
        try:
            chunk = joint_chunk(action, modality.action_keys)
            if chunk.shape[0] < cfg.n_action_steps:
                raise ValueError(f"the chunk has {chunk.shape[0]} steps, {cfg.n_action_steps} are executed")
        except ValueError as exc:
            return finish(HARNESS_FAILURE, ACTION_SHAPE, f"frame {step}: {exc}")
        rates = meta.get("velocity") if isinstance(meta, dict) else None
        record["feedforward"] = el.feedforward_source(cfg.feedforward, rates is not None)
        if rates is None and cfg.feedforward == el.FEEDFORWARD_DIFFERENCE:
            rates = el.difference_rates(np.clip(chunk, lower, upper), cfg.fps, previous)

        for t in range(cfg.n_action_steps):
            if step >= cfg.frames:
                break
            command = chunk[t]
            if not np.isfinite(command).all():
                return finish(POLICY_FAILURE, INVALID_ACTION, f"frame {step}: non-finite action")
            clipped = np.clip(command, lower, upper)
            record["actions_clipped"] += int(not np.array_equal(clipped, command))
            rate = None if rates is None else rates[t]
            if rate is not None:
                peak_rate = max(peak_rate, float(np.abs(rate).max()))
                record["feedforward_peak_rad_s"] = round(peak_rate, 4)
            frame, measurement = env.step(clipped, rate)
            previous = clipped
            env_states.append(el.environment_state(measurement, goal))
            if observe is not None:
                observe(step, measurement)
            frame, rerenders, injected = el._read_frame(env, frame, cfg, episode, step)
            record["rerenders"] += rerenders
            step += 1
            if _blank(frame):
                return blank(step - 1, injected)
            shoot(frame, idx, text, step)

    if bool(ppt.placed(env_states[-1][None], goal)[0]):
        return finish(SUCCESS)
    planar, height = ppt.goal_distance(env_states[-1][None], goal)
    return finish(POLICY_FAILURE, NOT_PLACED,
                  f"cube_0 ended {planar[0]:.3f} m from the pad centre, {height[0] * 100:+.1f} cm off its "
                  f"rest height (tolerance {ppt.PLACE_TOL_M:.2f} m, rest {ppt.REST_TOL_M:.2f} m)")


# ----------------------------------------------------------- summary + tags
def _mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return round(statistics.fmean(values), 3) if values else None


def arm_stats(rows: list) -> dict:
    """Counts and the rate of one arm over `rows`. The rate is successes over
    SCORED episodes; harness failures are beside it, not in it; nothing scored
    means no rate (None), never a 0.0."""
    counts = {o: sum(r["outcome"] == o for r in rows) for o in OUTCOMES}
    scored = counts[SUCCESS] + counts[POLICY_FAILURE]
    return {"episodes": len(rows), "scored": scored, "successes": counts[SUCCESS],
            "policy_failures": counts[POLICY_FAILURE], "harness_failures": counts[HARNESS_FAILURE],
            "success_rate": (counts[SUCCESS] / scored) if scored else None,
            "mean_steps": _mean([r["steps"] for r in rows if r["outcome"] != HARNESS_FAILURE]),
            "policy_latency_ms": _mean([r["policy_latency_ms"] for r in rows])}


def summarize(cfg: BrainConfig, records: list, plans_doc: dict | None = None, wall_s: float = 0.0,
              vram: dict | None = None, extra: dict | None = None) -> dict:
    """`summary.json`: flat vs subgoal overall and per instruction, the paired
    comparison over episodes BOTH arms were scored on, subgoal statistics,
    latency, VRAM as measured, and every harness failure by name."""
    by_arm = {arm: [r for r in records if r["arm"] == arm] for arm in ARMS}
    instructions: dict = {}
    for r in records:
        instructions.setdefault(r["instruction"], {"instruction": r["instruction"], "variant": r["variant"]})
    per_instruction = []
    for text, row in instructions.items():
        for arm in cfg.arms:
            row[arm] = arm_stats([r for r in by_arm[arm] if r["instruction"] == text])
        per_instruction.append(row)

    pairs: dict = {}
    for r in records:
        pairs.setdefault(r["episode_index"], {})[r["arm"]] = r
    complete = [p for p in pairs.values()
                if all(a in p and p[a]["outcome"] != HARNESS_FAILURE for a in ARMS)]
    planned = [r for r in by_arm["subgoal"] if not r.get("fallback_flat")]
    mismatched = [r for r in records if r.get("start_frame_match") is False]
    plan_rows = list((plans_doc or {}).get("plans", {}).values())
    summary = {
        "schema_version": SCHEMA_VERSION,
        "task": TASK,
        "policy": {"kind": cfg.policy_kind, "label": cfg.label, "path": cfg.policy},
        "arms_run": list(cfg.arms),
        "split": cfg.split,
        "seed": {"run_seed": cfg.run_seed, "index": cfg.seed_index, "source": cfg.seed_source},
        "episodes_requested": cfg.episodes,
        "per_instruction_min": cfg.per_instruction,
        "episodes": len(records),
        "frames": cfg.frames, "fps": cfg.fps, "n_action_steps": cfg.n_action_steps,
        "feedforward": el.feedforward_block(cfg, records),
        "steps_per_subgoal_override": cfg.steps_per_subgoal,
        "switching_rule": sp.SWITCH_RULE,
        "success_rule": f"cube_0 within {ppt.PLACE_TOL_M:.2f} m (xy) of the pad centre and within "
                        f"{ppt.REST_TOL_M:.2f} m of its rest height at the last frame",
        "arms": {arm: arm_stats(by_arm[arm]) for arm in cfg.arms},
        **{f"{METRIC}_{arm}": arm_stats(by_arm[arm])["success_rate"] for arm in cfg.arms},
        "per_instruction": per_instruction,
        "paired": {"note": "episodes both arms ran to a verdict (no harness failure in either)",
                   "complete_pairs": len(complete),
                   "subgoal_wins": sum(1 for p in complete if p["subgoal"]["success"] and not p["flat"]["success"]),
                   "flat_wins": sum(1 for p in complete if p["flat"]["success"] and not p["subgoal"]["success"]),
                   "both_succeed": sum(1 for p in complete if p["flat"]["success"] and p["subgoal"]["success"]),
                   "both_fail": sum(1 for p in complete
                                    if not p["flat"]["success"] and not p["subgoal"]["success"])},
        "subgoals": {"mean_subgoal_count": _mean([r["n_subgoals"] for r in planned]),
                     "mean_subgoals_issued": _mean([r["subgoals_issued"] for r in planned]),
                     "plan_failures": sum(1 for r in by_arm["subgoal"] if r.get("fallback_flat")),
                     "plans_valid": (plans_doc or {}).get("n_valid"),
                     "plans_total": (plans_doc or {}).get("n_plans")},
        "latency": {"policy_latency_ms": _mean([r["policy_latency_ms"] for r in records]),
                    **{f"policy_latency_ms_{arm}": _mean([r["policy_latency_ms"] for r in by_arm[arm]])
                       for arm in cfg.arms},
                    "reasoner_latency_ms": _mean([p.get("latency_ms") for p in plan_rows]),
                    "note": "policy: mean over episodes of the per-episode median get_action round trip; "
                            "reasoner: mean over planned episodes"},
        "vram": vram or {"measured": False},
        "start_frames": {"checked": sum(1 for r in records if r.get("start_frame_match") is not None),
                         "matched": sum(1 for r in records if r.get("start_frame_match")),
                         "mismatches": len(mismatched),
                         "mismatch_episodes": [f"{r['key']}_{r['arm']}" for r in mismatched],
                         "frame_tol": cfg.start_frame_tol, "state_tol_m": cfg.start_state_tol_m,
                         "max_frame_delta": max((r["start_frame_delta"] for r in records
                                                 if r.get("start_frame_delta") is not None), default=None)},
        "harness_failures": [{"episode_index": r["episode_index"], "arm": r["arm"],
                              "reason": r["failure_reason"], "frame": r["blank_frame_at"],
                              "detail": r["detail"]}
                             for r in records if r["outcome"] == HARNESS_FAILURE],
        "outcomes": {arm: [r["outcome"] for r in by_arm[arm]] for arm in cfg.arms},
        "videos": [r["video"] for r in records],
        "reasoner": (plans_doc or {}).get("reasoner"),
        "plans_json": cfg.plans_path if plans_doc is not None else None,
        "output": cfg.output,
        "wall_s": round(float(wall_s), 2),
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        **(extra or {}),
    }
    summary["tracking"] = tracking_payload(cfg, summary)
    return summary


def tracking_payload(cfg: BrainConfig, summary: dict) -> dict:
    """What `scripts/isaac_brain.sh` hands to `track.sh log`."""
    metrics = {"sim_pick_place_episodes": summary["episodes"]}
    for arm in cfg.arms:
        stats = summary["arms"][arm]
        if stats["success_rate"] is not None:
            metrics[f"{METRIC}_{arm}"] = round(stats["success_rate"], 4)
        metrics[f"sim_pick_place_scored_{arm}"] = stats["scored"]
        metrics[f"sim_pick_place_successes_{arm}"] = stats["successes"]
        metrics[f"sim_pick_place_harness_failures_{arm}"] = stats["harness_failures"]
        if stats["policy_latency_ms"] is not None:
            metrics[f"policy_latency_ms_{arm}"] = stats["policy_latency_ms"]
    if "subgoal" in cfg.arms:
        sub = summary["subgoals"]
        metrics["plan_failures"] = sub["plan_failures"]
        if sub["mean_subgoal_count"] is not None:
            metrics["mean_subgoal_count"] = sub["mean_subgoal_count"]
        if summary["latency"]["reasoner_latency_ms"] is not None:
            metrics["reasoner_latency_ms"] = summary["latency"]["reasoner_latency_ms"]
    if all(a in cfg.arms for a in ARMS):
        metrics["paired_subgoal_wins"] = summary["paired"]["subgoal_wins"]
        metrics["paired_flat_wins"] = summary["paired"]["flat_wins"]
    metrics["start_frame_mismatches"] = summary["start_frames"]["mismatches"]
    if cfg.policy_kind == REPLAY:
        metrics.update(rp.tracking_metrics(summary.get("replay")))
    vram = summary["vram"]
    for name, value in (("vram_peak_gib", vram.get("peak_allocated_gib")),
                        ("vram_peak_gib_reasoner", (vram.get("reasoner") or {}).get("peak_allocated_gib")),
                        ("vram_peak_gib_policy", (vram.get("policy") or {}).get("peak_allocated_gib")),
                        ("vram_device_peak_used_gib", (vram.get("device") or {}).get("peak_used_gib"))):
        if value is not None:
            metrics[name] = value
    return {
        "run_name": run_name(cfg),
        "metrics": metrics,
        "tags": {"split": cfg.split, "policy": cfg.label, "policy_kind": cfg.policy_kind,
                 "task": TASK, "sim": "isaac-z1", "arms": "+".join(cfg.arms)},
        "params": {"policy_path": cfg.policy, "episodes": cfg.episodes,
                   "per_instruction_min": "none" if cfg.per_instruction is None else cfg.per_instruction,
                   "frames": cfg.frames,
                   "fps": cfg.fps, "n_action_steps": cfg.n_action_steps,
                   "switching": "fixed-budget" + ("" if cfg.steps_per_subgoal is None
                                                  else f"={cfg.steps_per_subgoal}"),
                   "eval_seed_index": cfg.seed_index, "run_seed": cfg.run_seed,
                   "reasoner": (summary.get("reasoner") or {}).get("model_dir"),
                   "output": cfg.output, "closed_loop": "true", "feedforward": cfg.feedforward,
                   **({"replay_dataset": cfg.replay_root,
                       "drive": ("position-only" if cfg.feedforward == el.FEEDFORWARD_NONE
                                 else "position+velocity-difference")}
                      if cfg.policy_kind == REPLAY else {})},
    }


def vram_block(plans_doc: dict | None, policy_info: dict | None, device: dict | None) -> dict:
    """The summary's VRAM block, from MEASUREMENTS only: the reasoner's torch
    peak (plan phase, in plans.json), the policy server's torch peak (its
    `info`), and the whole device's used memory sampled by `nvidia-smi` during
    the run phase (sim + server together). A part that was not measured says
    `measured: false`; nothing is estimated or filled in."""
    reasoner = ((plans_doc or {}).get("reasoner") or {}).get("vram") or {"measured": False}
    policy = (policy_info or {}).get("vram") or {"measured": False}
    device = device or {"measured": False}
    peaks = [v["peak_allocated_gib"] for v in (reasoner, policy)
             if v.get("measured") and v.get("peak_allocated_gib") is not None]
    return {"measured": bool(peaks) or bool(device.get("measured")),
            "peak_allocated_gib": max(peaks) if peaks else None,
            "reasoner": reasoner, "policy": policy, "device": device,
            "note": "reasoner (plan phase) and policy server (run phase) ran sequentially: "
                    "peak_allocated_gib = max of their torch peaks. device = nvidia-smi memory.used "
                    "sampled during the run phase, everything on the GPU included (Isaac, the server, "
                    "other tenants)"}


class DeviceVram:
    """Samples the GPU's used memory with `nvidia-smi` (no torch in the Isaac
    image). `sample()` is called before the first episode and after each one."""

    def __init__(self, probe=None) -> None:
        self.probe = probe or nvidia_smi_used_gib
        self.samples: list = []
        self.total = None

    def sample(self) -> None:
        try:
            reading = self.probe()
        except Exception:  # noqa: BLE001 — a measurement, never fatal
            reading = None
        if reading is not None:
            used, total = reading
            self.samples.append(round(float(used), 3))
            self.total = round(float(total), 3) if total is not None else self.total

    def describe(self) -> dict:
        if not self.samples:
            return {"measured": False, "source": "nvidia-smi", "samples": 0}
        return {"measured": True, "source": "nvidia-smi memory.used", "samples": len(self.samples),
                "baseline_used_gib": self.samples[0], "peak_used_gib": max(self.samples),
                "device_total_gib": self.total}


def nvidia_smi_used_gib():
    """`(used GiB, total GiB)` of GPU 0, or None when nvidia-smi is not there."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    used, total = (float(x) for x in out.stdout.strip().splitlines()[0].split(","))
    return used / 1024.0, total / 1024.0


# ----------------------------------------------------------------- the run
def episode_line(record: dict) -> str:
    tag = f"  brain ep{record['episode_index']} {record['arm']:7s}"
    extra = ""
    if record["arm"] == "subgoal":
        extra = (" [NO VALID PLAN -> flat]" if record.get("fallback_flat")
                 else f" [{record['subgoals_issued']}/{record['n_subgoals']} subgoals]")
    if record.get("start_frame_match") is False:
        extra += " [START FRAME != PLANNED]"
    if record["outcome"] == SUCCESS:
        return (f"{tag}: SUCCESS — cube_0 {record['final_pad_distance_m']:.3f} m from the pad centre "
                f"after {record['steps']} frames{extra}")
    if record["outcome"] == POLICY_FAILURE:
        return f"{tag}: policy failure ({record['failure_reason']}) — {record['detail']}{extra}"
    return (f"{tag}: HARNESS FAILURE ({record['failure_reason']}) — {record['detail']}; "
            f"not counted for or against the policy{extra}")


def prepare_run_output(cfg: BrainConfig) -> Path:
    """The run directory, empty of any earlier run's episodes and videos. An
    existing `summary.json` is another run's result: refuse without overwrite."""
    out = Path(cfg.output)
    if (out / "summary.json").exists() and not cfg.overwrite:
        raise FileExistsError(
            f"{out}/summary.json exists — an earlier run's result. Pass --overwrite "
            "(Z1_BRAIN_OVERWRITE=1) to replace it, or --output for another directory")
    for sub, pattern in (("episodes", "episode_*.json"), ("videos", "episode_*.mp4")):
        (out / sub).mkdir(parents=True, exist_ok=True)
        for stale in (out / sub).glob(pattern):
            stale.unlink()
    (out / "summary.json").unlink(missing_ok=True)
    return out


def load_plans(cfg: BrainConfig) -> dict | None:
    """`plans.json` for a run phase. The subgoal arm cannot run without it
    (FileNotFoundError); a flat-only run does not need it (None). A plans file
    made for other scenes (split, seed, too few episodes) is a ValueError."""
    path = cfg.plans_path
    if not os.path.isfile(path):
        if "subgoal" in cfg.arms:
            raise FileNotFoundError(
                f"no plans at {path} — the subgoal arm needs the plan phase first "
                "(make isaac.brain runs frames -> plan -> serve -> run), or run Z1_BRAIN_ARMS=flat")
        return None
    with open(path) as fh:
        doc = json.load(fh)
    scenes = doc.get("scenes") or {}
    wanted = {"split": cfg.split, "run_seed": cfg.run_seed}
    stale = {k: (scenes.get(k), v) for k, v in wanted.items() if k in scenes and scenes[k] != v}
    if stale:
        raise ValueError(f"{path} was planned for other scenes {stale} (planned, this run) — "
                         "re-run the frames and plan phases")
    missing = [episode_key(e) for e in range(cfg.episodes) if episode_key(e) not in doc.get("plans", {})]
    if missing and "subgoal" in cfg.arms:
        raise ValueError(f"{path} has no plan for {missing[:4]}{' ...' if len(missing) > 4 else ''} — "
                         "it was made for fewer episodes; re-run the frames and plan phases")
    return doc


def run_brain(env, client, cfg: BrainConfig, plans_doc: dict | None, log=print,
              video_factory=el.Mp4Writer, vram_probe=None, extra: dict | None = None) -> dict:
    """Every episode of every arm of one run; writes the per-episode JSON, the
    mp4s and `summary.json` under `cfg.output` and returns the summary.

    Per episode the arms run back to back from the same randomization, so the
    pair is as close as two resets of one scene get."""
    out = prepare_run_output(cfg)
    info = client.info()
    modality = resolve_modality(info, cfg)
    log(f"policy: {info.get('policy')} ({info.get('embodiment_tag')}), action_horizon "
        f"{modality.action_horizon}, execute {cfg.n_action_steps}; modality {json.dumps(modality.describe())}")
    if len(modality.video_keys) > 1:
        log(f"  note: the checkpoint lists {len(modality.video_keys)} cameras; the scene has one, "
            "so every video key gets the same frame")
    limits = joint_limits()
    plans = (plans_doc or {}).get("plans", {})
    plans_dir = os.path.dirname(cfg.plans_path) or "."
    device = DeviceVram(vram_probe)
    device.sample()
    records, t0 = [], time.perf_counter()
    # A client that brings its own scenes (the replay: the dataset's episodes)
    # says so; every other policy is scored on the eval's seeded draws.
    scenes = getattr(client, "randomization", None) or (lambda episode: sample(cfg, episode))
    for episode in range(cfg.episodes):
        randomization = scenes(episode)
        log(dr.summarize(randomization))
        log(f"  instruction: {randomization['instruction']!r}")
        plan = plans.get(episode_key(episode))
        subgoals = sp.plan_subgoals(plan)
        planned_frame = load_planned_frame(plan, plans_dir)
        for arm in cfg.arms:
            video = (video_factory(out / "videos" / f"{episode_key(episode)}_{arm}.mp4", cfg.fps)
                     if cfg.video else None)
            record = run_episode(env, client, modality, randomization, cfg, episode, arm,
                                 subgoals if arm == "subgoal" else None, limits, plan=plan,
                                 planned_frame=planned_frame, video=video)
            record["policy"] = info.get("policy")
            record["written_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            records.append(record)
            (out / "episodes" / f"{episode_key(episode)}_{arm}.json").write_text(
                json.dumps(record, indent=2) + "\n")
            log(episode_line(record))
            if "tracking_error_max_rad" in record["policy_info"]:
                track = record["policy_info"]
                log(f"    replay of dataset episode {track['dataset_episode_index']}: tracking error vs the "
                    f"recorded state max {np.round(track['tracking_error_max_rad'], 4).tolist()} / mean "
                    f"{np.round(track['tracking_error_mean_rad'], 4).tolist()} rad per joint, cube_0 "
                    f"{track.get('cube_error_final_m')} m from where the harvest left it")
            if record["video"]:
                log(f"    video: {record['video']} ({record['video_frames']} frames, {record['video_codec']})")
            device.sample()
    try:
        info_after = client.info()
    except Exception:  # noqa: BLE001 — the run's records stand without it
        info_after = info
    summary = summarize(cfg, records, plans_doc, time.perf_counter() - t0,
                        vram_block(plans_doc, info_after, device.describe()),
                        {"modality": modality.describe(),
                         "policy_server": {k: info_after.get(k) for k in
                                           ("policy", "embodiment_tag", "action_horizon", "requests_served",
                                            "mean_latency_ms", "parameters_b", "gr00t_commit")},
                         **({"replay": client.summary(records)} if hasattr(client, "summary") else {}),
                         **(extra or {})})
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def report(summary: dict, log=print) -> bool:
    """Print the run's result; True when every arm that ran has a rate (>= 1 scored episode each)."""
    log(f"brain: policy={summary['policy']['label']} split={summary['split']} "
        f"episodes={summary['episodes_requested']} x arms {summary['arms_run']}")
    ok = True
    for arm in summary["arms_run"]:
        s = summary["arms"][arm]
        rate = "none (nothing scored)" if s["success_rate"] is None else f"{s['success_rate']:.4f}"
        ok = ok and s["success_rate"] is not None
        log(f"  {arm:7s} {s['successes']}/{s['scored']} scored = {rate}  ({s['policy_failures']} policy "
            f"failure, {s['harness_failures']} harness failure, policy {s['policy_latency_ms']} ms)")
    for row in summary["per_instruction"]:
        parts = [f"{arm} {row[arm]['successes']}/{row[arm]['scored']}" for arm in summary["arms_run"]]
        log(f"  {row['instruction']!r}: " + ", ".join(parts))
    if all(a in summary["arms_run"] for a in ARMS):
        p = summary["paired"]
        log(f"  paired over {p['complete_pairs']} episodes: subgoal wins {p['subgoal_wins']}, "
            f"flat wins {p['flat_wins']}; plan failures {summary['subgoals']['plan_failures']}, "
            f"mean {summary['subgoals']['mean_subgoal_count']} subgoals")
    for failure in summary["harness_failures"]:
        log(f"  harness failure ep{failure['episode_index']} {failure['arm']}: "
            f"{failure['reason']} — {failure['detail']}")
    replay = summary.get("replay")
    if replay:
        log(f"  replay: {replay['dataset']} episodes {replay['episodes']} (expert success "
            f"{replay['expert_success_rate']}), actions stepped with feedforward "
            f"'{(summary.get('feedforward') or {}).get('mode')}'")
        if replay["tracking_error_max_rad"] is None:
            log("  replay tracking error: none (no frame was compared)")
        else:
            log(f"  replay tracking error vs recorded observation.state over {replay['episodes_tracked']} "
                f"episodes, rad per joint {replay['joints']}:")
            log(f"    max  {np.round(replay['tracking_error_max_rad'], 4).tolist()} "
                f"(worst {replay['tracking_error_max_rad_all']:.4f})")
            log(f"    mean {np.round(replay['tracking_error_mean_rad'], 4).tolist()} "
                f"(all joints {replay['tracking_error_mean_rad_all']:.4f})")
    sf = summary["start_frames"]
    if sf["mismatches"]:
        log(f"  WARNING: {sf['mismatches']}/{sf['checked']} episodes did NOT start on the planned frame "
            f"({', '.join(sf['mismatch_episodes'][:6])}); the rates include them")
    elif sf["checked"]:
        log(f"  start frames: all {sf['checked']} checked episodes started on the planned frame "
            f"(max pixel delta {sf['max_frame_delta']})")
    vram = summary["vram"]
    log(f"  latency: reasoner {summary['latency']['reasoner_latency_ms']} ms, policy "
        f"{summary['latency']['policy_latency_ms']} ms; VRAM measured={vram['measured']}: models peak "
        f"{vram.get('peak_allocated_gib')} GiB, device peak used "
        f"{(vram.get('device') or {}).get('peak_used_gib')} GiB")
    videos = [v for v in summary["videos"] if v]
    log(f"  videos: {len(videos)}/{summary['episodes']} in {summary['output']}/videos"
        if videos else "  videos: none")
    log(f"  summary: {summary['output']}/summary.json")
    if ok:
        # One machine-readable line: the wrapper logs the run to tracking from it.
        log("BRAIN_TRACKING: " + json.dumps(summary["tracking"], sort_keys=True))
    return ok


# ------------------------------------------------------------------ dry run
FAKE_SUBGOALS = ("move the gripper above the {cube} cube", "lower the open gripper around the {cube} cube",
                 "close the gripper on the {cube} cube", "lift the {cube} cube off the table",
                 "carry the {cube} cube over the green pad",
                 "lower the {cube} cube onto the green pad and open the gripper")


class FakePlanner:
    """A canned reply per instruction, judged by the REAL prompt contract
    (`subgoal_plan.judge_reply`). The dry run's planner: no model, no GPU."""

    name = "fake-planner"

    def __init__(self, replies: dict | None = None) -> None:
        self.replies = dict(replies or {})
        self.calls: list = []

    def plan(self, image, instruction: str) -> dict:
        t0 = time.perf_counter()
        self.calls.append((getattr(image, "size", None), instruction))
        cube = next((c for c in ppt.COLOURS if f"{c} cube" in instruction), "target")
        reply = self.replies.get(instruction, json.dumps([s.format(cube=cube) for s in FAKE_SUBGOALS]))
        return {**sp.judge_reply(reply, instruction),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3), "new_tokens": 0,
                "prompt_tokens": 0, "truncated": False}

    def describe(self) -> dict:
        return {"model": self.name, "model_dir": None, "device": "none", "fake": True}

    def close(self) -> dict:
        return {"measured": False, "device": "none (fake planner, no model)"}


def plan_scenes(cfg: BrainConfig) -> dict:
    """Which scenes a frames.json holds. reasoner/plan_frames.py copies the block
    into plans.json and `load_plans` refuses a plans file made for other scenes."""
    return {"task": TASK, "split": cfg.split, "run_seed": cfg.run_seed, "episodes": cfg.episodes}


def describe(cfg: BrainConfig, log=print, replay=None) -> None:
    """The plan for `cfg`: what would run, on which scenes, where it would be written.
    `replay` is the loaded dataset of a replay run (its scenes are listed instead of the eval's)."""
    log(f"config: policy={cfg.policy} (label {cfg.label}, {cfg.policy_kind}) arms={','.join(cfg.arms)} "
        f"split={cfg.split} episodes={cfg.episodes}"
        + (f" (the first that hold >= {cfg.per_instruction} of every instruction)" if cfg.per_instruction else "")
        + f" frames={cfg.frames} fps={cfg.fps} "
        f"execute {cfg.n_action_steps} actions per chunk")
    if cfg.policy_kind == REPLAY:
        log(f"scenes: the dataset's own episodes ({cfg.replay_root}), each reset to the randomization "
            "the harvest stored for it — Z1_BRAIN_SEED and Z1_BRAIN_SPLIT do not pick them")
    else:
        log(f"eval seed: index {cfg.seed_index} -> run seed {cfg.run_seed} ({cfg.seed_source}; "
            f"Z1_BRAIN_SEED, the eval namespace >= {dr.EVAL_SEED_BASE}, never a harvest seed)")
    if cfg.policy_kind == REPLAY:
        log("policy: the dataset's recorded `action` rows, the first expert-successful episodes, in chunks "
            f"of {cfg.n_action_steps} through the path a served checkpoint takes; tracking error = "
            "|measured joints - recorded observation.state|")
    elif cfg.policy_kind == EXPERT:
        log("policy: the scripted PickPlaceExpert as an in-process stub (harness check; it reads the "
            "cube pose and ignores the instruction)")
    else:
        log(f"policy: GR00T served at {cfg.policy_host}:{cfg.policy_port} (groot/serve_policy.py), "
            "through groot/policy_client.py")
    if cfg.policy_kind == EXPERT:
        log("drive: position + the expert's own velocity feedforward (Z1_BRAIN_FEEDFORWARD does not apply)")
    elif cfg.feedforward == el.FEEDFORWARD_DIFFERENCE:
        log("drive: position + velocity feedforward = the difference of consecutive chunk rows x fps, capped "
            f"at {el.FEEDFORWARD_MAX_RAD_S} rad/s (Z1_BRAIN_FEEDFORWARD=difference; the harvest sent the "
            "expert's reference rate)")
    else:
        log("drive: position-only, no velocity feedforward (Z1_BRAIN_FEEDFORWARD=none; lags a moving "
            "command, see isaac/README.md)")
    example = sp.SubgoalSchedule([f"subgoal {i}" for i in range(6)], cfg.frames, cfg.n_action_steps,
                                 cfg.steps_per_subgoal).describe()
    log(f"switching: {sp.SWITCH_RULE}; e.g. 6 subgoals -> {example['budget_steps']} frames each, "
        f"switches at {example['switch_steps']}")
    log(f"camera: {cfg.camera_res[0]}x{cfg.camera_res[1]} viewer (mp4 + reasoner frame), policy image "
        f"{cfg.image_res[0]}x{cfg.image_res[1]}, mp4 per episode and arm: {'yes' if cfg.video else 'no'}")
    if cfg.inject_blank:
        log(f"fault injection: blank frame at (episode: frame) {cfg.inject_blank}, every arm")
    if cfg.policy_kind == REPLAY and replay is None:
        log(f"episodes: the first {cfg.episodes} expert-successful ones of the dataset (read when the run starts)")
    else:
        for episode in range(cfg.episodes):
            randomization = replay.randomization(episode) if replay is not None else sample(cfg, episode)
            log(dr.summarize(randomization))
            log(f"  instruction: {randomization['instruction']!r}")
    log(f"output: {cfg.output}/{{frames.json, frames/episode_NNN.png, plans.json, "
        "episodes/episode_NNN_<arm>.json, videos/episode_NNN_<arm>.mp4, summary.json}")
    log(f"tracking: run {run_name(cfg)}, metrics " + (
        f"{METRIC}_flat, replay_tracking_error_max_rad / _mean_rad (+ per joint)" if cfg.policy_kind == REPLAY
        else f"{METRIC}_flat / {METRIC}_subgoal"))


def dry_run(cfg: BrainConfig, out_dir: str | None = None, log=print) -> dict:
    """The whole pipeline — frames, plan, run, summary — on FAKES, in one
    process: `pick_place_fake.FakeSceneEnv` for Isaac, `FakePlanner` for
    Cosmos-Reason2-2B, the scripted expert stub for GR00T. Writes to a
    temporary directory (never to the configured output) and returns the
    summary, which is marked `dry_run`."""
    import copy

    from pick_place_fake import FakeSceneEnv

    cfg = copy.copy(cfg)
    cfg.output = out_dir or tempfile.mkdtemp(prefix="z1_brain_dry_run_")
    cfg.plans, cfg.overwrite = "", True
    cfg.camera_res, cfg.image_res = (128, 96), (64, 48)
    env = FakeSceneEnv(cfg.camera_res)
    log(f"dry run: fakes only, writing under {cfg.output}")
    if cfg.policy_kind == REPLAY:
        # The real dataset is not read: a fake harvest (the expert in the fake
        # scene) is recorded in memory and its actions replayed in the same scene.
        cfg.label = "dry-run-fakes"
        dataset = rp.fake_harvest(cfg.episodes, cfg.frames, cfg.fps)
        log(f"dry run: fake harvest of {dataset.total_episodes} episodes, {len(dataset.episodes)} placed "
            f"and replayed (NOT {cfg.replay_root})")
        return run_brain(env, replay_client(cfg, dataset), cfg, None, log=log, vram_probe=lambda: None,
                         extra={"dry_run": True,
                                "fakes": {"scene": "pick_place_fake.FakeSceneEnv (kinematic, no physics)",
                                          "dataset": "replay_policy.fake_harvest (the expert recorded in the "
                                                     "fake scene, in memory)",
                                          "policy": "replay_policy.ReplayClient (recorded actions)"}})
    cfg.policy, cfg.label = EXPERT, "dry-run-fakes"
    frames_doc = capture_frames(env, cfg, log=log, extra={"dry_run": True})
    planner = FakePlanner()
    plans = sp.plan_entries(planner, frames_doc["entries"], log=log)
    reasoner = planner.describe()
    reasoner["vram"] = planner.close()
    plans_doc = sp.plans_document(plans, reasoner, scenes=frames_doc["scenes"], dry_run=True)
    sp.write_plans(cfg.plans_path, plans_doc, log=log)
    client = ExpertClient(env, cfg)
    summary = run_brain(env, client, cfg, load_plans(cfg), log=log, vram_probe=lambda: None,
                        extra={"dry_run": True,
                               "fakes": {"scene": "pick_place_fake.FakeSceneEnv (kinematic, no physics)",
                                         "planner": "brain_loop.FakePlanner (canned subgoals)",
                                         "policy": "brain_loop.ExpertClient (scripted expert stub)"}})
    return summary


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv != ["--dry-run"]:
        print("usage: brain_loop.py --dry-run   (the run itself is z1_brain.py in the Isaac image; "
              "configuration is Z1_BRAIN_* in the environment)")
        return 2
    try:
        cfg = resolve_config()
    except ValueError as exc:
        print(f"BRAIN_FAIL: {exc}", file=sys.stderr)
        return 2
    describe(cfg)
    print()
    summary = dry_run(cfg, os.environ.get("Z1_BRAIN_DRY_RUN_OUTPUT") or None)
    print()
    if not report(summary):
        print("BRAIN_FAIL: the dry run scored nothing in at least one arm", file=sys.stderr)
        return 1
    print("BRAIN_DRY_RUN_OK: fakes only — nothing was simulated in Isaac, no model was loaded; "
          "the numbers above say the loop is wired, not that anything works")
    return 0


if __name__ == "__main__":
    sys.exit(main())
