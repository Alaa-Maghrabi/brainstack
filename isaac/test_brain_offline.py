#!/usr/bin/env python3
"""Offline tests for the brain's closed loop on the Z1 pick-and-place task —
fakes only: no Isaac, no Kit, no GPU, no reasoner, no GR00T.

`z1_brain.py` boots Kit; what a run MEANS is `brain_loop.py`, and that is what
runs here against `pick_place_fake.FakeSceneEnv` (a kinematic scene), a
scripted policy client shaped like groot/policy_client.PolicyClient, and
`brain_loop.FakePlanner`:

* the configuration and how the scene maps onto a served checkpoint's keys;
* the two arms: which instruction every policy request carried, where the
  subgoal arm switched, and that the switching rule is the LIBERO loop's own
  module (reasoner/subgoal_plan.py), not a copy;
* action chunks applied as joint commands, gripper included;
* success from the scene's detector; policy failures; harness failures (blank
  frame, unreachable policy, wrong action shape) kept out of the rates;
* the frames phase, the plan phase (reasoner/plan_frames.py with a fake
  planner), the start-frame check;
* the per-episode JSON, the mp4 with the instruction overlay, summary.json
  (flat vs subgoal per instruction, latency, VRAM from measurements only);
* the replay policy (`replay:<dataset root>`, replay_policy.py): a harvest's
  recorded actions stepped in chunks, its scenes, the per-joint tracking error
  against the recorded states, the dataset loader;
* the drive: every command carries a velocity target (the client's own, else
  the difference of consecutive chunk rows), `Z1_BRAIN_FEEDFORWARD=none` is the
  old position-only path, and why it matters on a PD drive;
* the `--dry-run` CLI; the Kit-side file, Dockerfile and Makefile as text.

THIS IS NOT A PHYSICS OR A MODEL RESULT: the fake scene has no contact forces
and the "policy" that succeeds in it is the scripted expert reading the cube's
pose. It proves the wiring.

    python isaac/test_brain_offline.py      # host (numpy + PIL) or inside brainstack-isaac
"""

from __future__ import annotations

import ast
import io
import json
import math
import os
import subprocess
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import brain_loop as loop  # noqa: E402
import domain_randomization as dr  # noqa: E402
import eval_loop as el  # noqa: E402
import pick_place_task as ppt  # noqa: E402
import push_task as pt  # noqa: E402
import replay_policy as rp  # noqa: E402
import z1_urdf  # noqa: E402
from pick_place_fake import FakeSceneEnv  # noqa: E402

sp = loop.sp
REPO = Path(os.environ.get("BRAINSTACK_REPO") or HERE.parent)
RES = (96, 64)          # (width, height), non-square so a swap fails loudly
SHORT = 48              # frames for the cases that only look at the plumbing
SUBGOALS = ["move above the cube", "close the gripper on the cube", "carry the cube to the pad"]


class Skip(Exception):
    """A case that cannot run here (a dependency only one side has)."""


def _raises(exc, fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except exc:
        return True
    return False


def _cfg(tmp=None, **over) -> loop.BrainConfig:
    base = dict(episodes=2, frames=SHORT, camera_res=RES, image_res=(48, 32), policy="/ckpt/z1-run/checkpoint-5",
                label="z1-run-checkpoint-5")
    base.update(over)
    cfg = loop.BrainConfig(**base)
    cfg.output = str(tmp) if tmp is not None else loop.default_output(cfg)
    return cfg


class ScriptedClient:
    """A stand-in for the served GR00T: the modality of a Z1 fine-tune with
    separate arm and gripper keys, a 16-step chunk, every request recorded."""

    def __init__(self, horizon: int = 16, state_keys=("arm", "gripper"), action_keys=("arm", "gripper"),
                 fail_at: int | None = None, bad_shape_at: int | None = None, nan_at: int | None = None,
                 reset_fails: bool = False, vram: dict | None = None) -> None:
        self.horizon, self.state_keys, self.action_keys = horizon, list(state_keys), list(action_keys)
        self.fail_at, self.bad_shape_at, self.nan_at, self.reset_fails = fail_at, bad_shape_at, nan_at, reset_fails
        self.vram = vram if vram is not None else {"measured": True, "peak_allocated_gib": 5.951}
        self.requests: list[dict] = []
        self.chunks: list[np.ndarray] = []
        self.resets = 0

    def info(self) -> dict:
        return {"policy": "/ckpt/z1-run/checkpoint-5", "embodiment_tag": "NEW_EMBODIMENT",
                "modality": {"video": ["front"], "state": self.state_keys, "action": self.action_keys,
                             "language": ["annotation.human.task"]},
                "action_horizon": self.horizon, "requests_served": len(self.requests), "vram": self.vram}

    def reset(self) -> dict:
        if self.reset_fails:
            raise RuntimeError("no reply from tcp://127.0.0.1:8604")
        self.resets += 1
        return {}

    def get_action(self, observation: dict):
        n = len(self.requests)
        self.requests.append({"instruction": observation["language"]["annotation.human.task"][0][0],
                              "state": {k: v.copy() for k, v in observation["state"].items()},
                              "video": {k: v.shape for k, v in observation["video"].items()}})
        if self.fail_at == n:
            raise RuntimeError("no reply from tcp://127.0.0.1:8604 within 60000 ms")
        chunk = np.zeros((self.horizon, 7), dtype=np.float32)
        chunk[:, 0] = 0.01 * (n + 1) + 0.001 * np.arange(self.horizon)   # joint1: tells requests and rows apart
        chunk[:, 6] = -0.2                                               # the jaw, part of the action
        if self.nan_at == n:
            chunk[3, 2] = np.nan
        self.chunks.append(chunk)
        if self.bad_shape_at == n:
            return {"arm": chunk[None, :, :5], "gripper": chunk[None, :, 6:]}, {}
        if self.action_keys == ["arm", "gripper"]:
            return {"arm": chunk[None, :, :6], "gripper": chunk[None, :, 6:]}, {"server_latency_ms": 1.0}
        return {self.action_keys[0]: chunk[None]}, {}


class Recorder:
    """A video sink that keeps the frames instead of encoding them."""

    codec = "recorded"

    def __init__(self, path="episode.mp4", fps=30) -> None:
        self.path, self.fps, self.frames = Path(path), fps, []

    def add(self, frame) -> None:
        self.frames.append(np.asarray(frame).copy())

    def close(self) -> int:
        return len(self.frames)


def _episode(cfg, env=None, client=None, arm="flat", episode=0, subgoals=None, **kw):
    env = env or FakeSceneEnv(cfg.camera_res)
    client = client or ScriptedClient()
    modality = loop.resolve_modality(client.info(), cfg)
    record = loop.run_episode(env, client, modality, loop.sample(cfg, episode), cfg, episode, arm,
                              subgoals, loop.joint_limits(), **kw)
    return record, env, client


def _plans(cfg, replies=None) -> dict:
    """frames phase -> plan_frames.main with the fake planner -> the plans doc, on `cfg.output`."""
    sys.path.insert(0, loop.REASONER_DIR)
    import plan_frames

    loop.capture_frames(FakeSceneEnv(cfg.camera_res), cfg, log=lambda *_: None)
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        rc = plan_frames.main(["--frames", cfg.frames_path, "--overwrite"], planner=loop.FakePlanner(replies))
    assert rc == 0, rc
    return loop.load_plans(cfg)


# ------------------------------------------------------------------- config
def test_config_defaults_are_the_pick_place_harvests():
    cfg = loop.resolve_config({})
    assert (cfg.phase, cfg.policy, cfg.arms, cfg.episodes, cfg.split) == ("run", "expert", ("flat", "subgoal"), 5, "id")
    assert cfg.frames == 300 and cfg.fps == 30 and cfg.n_action_steps == 8 and cfg.steps_per_subgoal is None
    assert cfg.run_seed == dr.EVAL_SEED_BASE and cfg.seed_index == 0 and cfg.seed_source == "default"
    assert cfg.output == "/checkpoints/isaac/brain/expert_id_seed0"
    assert cfg.plans_path == cfg.output + "/plans.json" and cfg.frames_path == cfg.output + "/frames.json"
    assert cfg.policy_port == 8604 and cfg.video and not cfg.overwrite
    assert loop.TASK == "pick_place" and loop.N_JOINTS == 7


def test_config_reads_every_knob_and_rejects_bad_values():
    cfg = loop.resolve_config({
        "Z1_BRAIN_PHASE": "frames", "Z1_BRAIN_POLICY": "/checkpoints/groot/finetune/z1-pick/checkpoint-20000",
        "Z1_BRAIN_ARMS": "subgoal", "Z1_BRAIN_EPISODES": "7", "Z1_BRAIN_SPLIT": "shift", "Z1_BRAIN_SEED": "3",
        "Z1_BRAIN_FRAMES": "120", "Z1_BRAIN_N_ACTION_STEPS": "4", "Z1_BRAIN_STEPS_PER_SUBGOAL": "24",
        "Z1_BRAIN_OVERWRITE": "1", "Z1_BRAIN_VIDEO": "0", "Z1_BRAIN_POLICY_PORT": "8700",
        "Z1_BRAIN_INJECT_BLANK": "1:20", "Z1_BRAIN_CAMERA_RES": "640x480", "Z1_BRAIN_STATE_LAYOUT": "arm:6,jaw:1",
        "Z1_BRAIN_PLANS": "/p/plans.json", "Z1_BRAIN_START_FRAME_TOL": "4.5"})
    assert cfg.phase == "frames" and cfg.arms == ("subgoal",) and cfg.episodes == 7 and cfg.split == "shift"
    assert cfg.label == "z1-pick-checkpoint-20000" and cfg.policy_kind == "checkpoint"
    assert cfg.output == "/checkpoints/isaac/brain/z1-pick-checkpoint-20000_shift_seed3"
    assert cfg.run_seed == dr.eval_run_seed(3) and cfg.seed_source == "env"
    assert (cfg.frames, cfg.n_action_steps, cfg.steps_per_subgoal) == (120, 4, 24)
    assert cfg.overwrite and not cfg.video and cfg.policy_port == 8700 and cfg.inject_blank == {1: 20}
    assert cfg.camera_res == (640, 480) and cfg.state_layout == (("arm", 6), ("jaw", 1))
    assert cfg.plans_path == "/p/plans.json" and cfg.start_frame_tol == 4.5
    for bad in ({"Z1_BRAIN_PHASE": "plan"}, {"Z1_BRAIN_SPLIT": "ood"}, {"Z1_BRAIN_ARMS": "flat,both"},
                {"Z1_BRAIN_ARMS": "flat,flat"}, {"Z1_BRAIN_EPISODES": "0"}, {"Z1_BRAIN_SEED": "x"},
                {"Z1_BRAIN_N_ACTION_STEPS": "0"}, {"Z1_BRAIN_STATE_LAYOUT": "arm:5,jaw:1"},
                {"Z1_BRAIN_STATE_LAYOUT": "arm"}, {"Z1_BRAIN_INJECT_BLANK": "3"},
                {"Z1_BRAIN_POLICY_TIMEOUT": "soon"}):
        assert _raises(ValueError, loop.resolve_config, bad), bad
    # the error names THIS runner's variable, not the eval's it borrows the rule from
    try:
        loop.resolve_config({"Z1_BRAIN_SEED": "x"})
    except ValueError as exc:
        assert "Z1_BRAIN_SEED" in str(exc) and "Z1_EVAL_SEED" not in str(exc)


def test_per_instruction_minimum_picks_the_episode_count_from_the_seeded_draws():
    for split, index, n in (("id", 0, 5), ("shift", 0, 5), ("id", 3, 2), ("id", 0, 1)):
        env = {"Z1_BRAIN_SPLIT": split, "Z1_BRAIN_SEED": str(index), "Z1_BRAIN_PER_INSTRUCTION": str(n)}
        cfg = loop.resolve_config(env)
        assert cfg.per_instruction == n and cfg.episodes >= n * len(ppt.INSTRUCTIONS)

        def counts(episodes):
            seen = [loop.sample(cfg, e)["instruction"] for e in range(episodes)]
            return [seen.count(text) for text in ppt.INSTRUCTIONS]
        # enough of every instruction, and not one episode more than that takes
        assert min(counts(cfg.episodes)) >= n, (split, index, counts(cfg.episodes))
        assert min(counts(cfg.episodes - 1)) < n
        # every phase's container resolves the same count from the same environment
        assert loop.resolve_config(dict(env, Z1_BRAIN_PHASE="frames")).episodes == cfg.episodes
        assert loop.plan_scenes(cfg)["episodes"] == cfg.episodes
    # the exact count stays what it was, and the two cannot be mixed
    assert loop.resolve_config({"Z1_BRAIN_EPISODES": "7"}).per_instruction is None
    assert _raises(ValueError, loop.resolve_config, {"Z1_BRAIN_EPISODES": "7", "Z1_BRAIN_PER_INSTRUCTION": "5"})
    assert _raises(ValueError, loop.resolve_config, {"Z1_BRAIN_PER_INSTRUCTION": "0"})
    pair = [_record(0, "flat", loop.SUCCESS), _record(0, "subgoal", loop.SUCCESS)]
    summary = loop.summarize(cfg, pair)
    assert summary["per_instruction_min"] == 1 and summary["tracking"]["params"]["per_instruction_min"] == 1
    assert loop.summarize(_cfg(), pair)["tracking"]["params"]["per_instruction_min"] == "none"


def test_scenes_are_the_evals_seeded_pick_place_draws():
    cfg = _cfg(split="shift", run_seed=dr.eval_run_seed(2))
    a, b = loop.sample(cfg, 1), loop.sample(cfg, 1)
    assert a == b and a["task"] == "pick_place" and a["split"] == "shift"
    assert a == dr.sample_eval("shift", dr.eval_run_seed(2), 1, n_cubes=2, task="pick_place")
    assert a["instruction"] in ppt.INSTRUCTIONS and loop.sample(cfg, 0) != a
    assert _raises(ValueError, dr.eval_episode_seed, 7, 0), "a harvest seed must not be accepted"


def test_policy_label_names_a_groot_checkpoint_by_run_and_step():
    assert loop.policy_label("expert") == "expert"
    assert loop.policy_label("/checkpoints/groot/finetune/z1-pick/checkpoint-20000") == "z1-pick-checkpoint-20000"
    assert loop.policy_label("/checkpoints/groot/finetune/z1-pick/checkpoint-20000/") == "z1-pick-checkpoint-20000"
    assert loop.policy_label("/models/some policy") == "some-policy"
    assert loop.run_name(_cfg(label="x", split="shift")) == "isaac-brain-x-shift"


# ----------------------------------------------------------------- modality
def _info(state, action=("a",), video=("cam",), horizon=16, language=("lang",)) -> dict:
    return {"modality": {"video": list(video), "state": list(state), "action": list(action),
                         "language": list(language)}, "action_horizon": horizon}


def test_state_is_split_over_the_checkpoints_keys():
    cfg = _cfg()
    assert loop.resolve_modality(_info(["q"]), cfg).state_layout == [("q", 7)]
    assert loop.resolve_modality(_info(["arm", "gripper"]), cfg).state_layout == [("arm", 6), ("gripper", 1)]
    seven = [f"j{i}" for i in range(7)]
    assert loop.resolve_modality(_info(seven), cfg).state_layout == [(k, 1) for k in seven]
    m = loop.resolve_modality(_info(["arm", "gripper"], language=[]), cfg)
    assert m.language_key == sp.LANGUAGE_KEY and m.action_horizon == 16 and m.video_keys == ["cam"]
    custom = _cfg(state_layout=(("a", 3), ("b", 3), ("c", 1)))
    assert loop.resolve_modality(_info(["a", "b", "c"]), custom).state_layout == [("a", 3), ("b", 3), ("c", 1)]


def test_a_modality_that_does_not_fit_is_refused_not_guessed():
    cfg = _cfg()
    for info in (_info(["a", "b", "c"]),                       # 3 keys: no default split
                 _info(["q"], horizon=4),                      # fewer steps than are executed
                 _info(["q"], horizon=None),
                 {"modality": {"video": [], "state": ["q"], "action": ["a"]}, "action_horizon": 16},
                 {}):
        assert _raises(loop.ModalityError, loop.resolve_modality, info, cfg), info
    wrong = _cfg(state_layout=(("arm", 6), ("jaw", 1)))
    assert _raises(loop.ModalityError, loop.resolve_modality, _info(["arm", "gripper"]), wrong)


def test_observation_is_the_servers_batched_shape():
    cfg = _cfg()
    modality = loop.resolve_modality(ScriptedClient().info(), cfg)
    frame = np.random.default_rng(0).integers(0, 255, (RES[1], RES[0], 4), dtype=np.uint8)   # RGBA readback
    q = np.arange(7, dtype=np.float64) / 10.0
    obs = loop.build_observation(frame, {"joint_positions": q}, "pick it up", modality, cfg.image_res)
    assert obs["video"]["front"].shape == (1, 1, 32, 48, 3) and obs["video"]["front"].dtype == np.uint8
    assert obs["state"]["arm"].shape == (1, 1, 6) and obs["state"]["gripper"].shape == (1, 1, 1)
    assert obs["state"]["arm"].dtype == np.float32
    assert np.allclose(np.concatenate([obs["state"]["arm"], obs["state"]["gripper"]], axis=-1)[0, 0], q)
    assert obs["language"] == {"annotation.human.task": [["pick it up"]]}
    assert _raises(ValueError, loop.build_observation, frame, {"joint_positions": q}, "  ", modality, cfg.image_res)


def test_observation_and_chunk_agree_with_the_real_policy_client():
    """In the Isaac image (pyzmq/msgpack installed for it): the observation is
    what groot/policy_client.make_observation builds and survives its framing,
    and joint_chunk is its stack_action minus the batch axis."""
    sys.path.insert(0, loop.GROOT_DIR)
    try:
        import policy_client as pc
    except ImportError as exc:
        raise Skip(f"policy_client needs msgpack here ({exc})") from exc
    cfg = _cfg()
    modality = loop.resolve_modality(ScriptedClient().info(), cfg)
    frame = np.random.default_rng(1).integers(0, 255, (32, 48, 3), dtype=np.uint8)
    q = np.linspace(-0.5, 0.5, 7).astype(np.float32)
    ours = loop.build_observation(frame, {"joint_positions": q}, "pick up the red cube", modality, cfg.image_res)
    theirs = pc.make_observation({"front": frame}, {"arm": q[:6], "gripper": q[6:]}, "pick up the red cube",
                                 language_key="annotation.human.task")
    for group in ("video", "state"):
        assert ours[group].keys() == theirs[group].keys()
        for k in ours[group]:
            assert ours[group][k].dtype == theirs[group][k].dtype and np.array_equal(ours[group][k], theirs[group][k])
    assert ours["language"] == theirs["language"]
    back = pc.from_bytes(pc.encode_request("get_action", {"observation": ours, "options": None}))
    assert np.array_equal(back["data"]["observation"]["video"]["front"], ours["video"]["front"])
    action = {"arm": np.random.default_rng(2).normal(size=(1, 16, 6)).astype(np.float32),
              "gripper": np.zeros((1, 16, 1), dtype=np.float32)}
    assert np.array_equal(loop.joint_chunk(action, ["arm", "gripper"]), pc.stack_action(action, ["arm", "gripper"])[0])


def test_chunk_is_seven_joint_commands_per_step_or_an_error():
    arm, jaw = np.ones((1, 16, 6), dtype=np.float64), np.full((1, 16, 1), -0.3)
    chunk = loop.joint_chunk({"arm": arm, "gripper": jaw}, ["arm", "gripper"])
    assert chunk.shape == (16, 7) and chunk.dtype == np.float32 and np.allclose(chunk[:, 6], -0.3)
    assert loop.joint_chunk({"q": np.zeros((1, 8, 7))}, ["q"]).shape == (8, 7)
    for action, keys in (({"arm": arm}, ["arm", "gripper"]),                       # a key missing
                         ({"arm": arm[:, :, :5], "gripper": jaw}, ["arm", "gripper"]),   # 6 values
                         ({"arm": arm[0], "gripper": jaw[0]}, ["arm", "gripper"]),   # no batch axis
                         ({"arm": arm, "gripper": jaw[:, :8]}, ["arm", "gripper"]),  # horizons differ
                         ([arm, jaw], ["arm", "gripper"])):
        assert _raises(ValueError, loop.joint_chunk, action, keys)


# ------------------------------------------------- the shared switching code
def test_planning_and_switching_is_the_libero_loops_module_not_a_copy():
    """One module for both loops: brain_loop and loop_libero import the same
    objects, and neither file defines the rule itself."""
    sys.path.insert(0, loop.REASONER_DIR)
    import loop_libero as ll
    import plan_frames

    assert Path(sp.__file__).resolve() == (Path(loop.REASONER_DIR) / "subgoal_plan.py").resolve()
    assert ll.sp is sp and plan_frames.sp is sp
    assert ll.SubgoalSchedule is sp.SubgoalSchedule and ll.subgoal_budget is sp.subgoal_budget
    assert ll.plan_subgoals is sp.plan_subgoals and ll.Planner is sp.Planner and ll._caption is sp.caption_lines
    assert ll.MODES == loop.ARMS == sp.ARMS
    shared = {"subgoal_budget", "SubgoalSchedule", "plan_subgoals", "InstructionFeed", "Planner", "plan_entries",
              "caption_lines", "caption_strip", "with_caption", "batched_observation", "judge_reply"}
    for path in (HERE / "brain_loop.py", HERE / "z1_brain.py", Path(loop.REASONER_DIR) / "loop_libero.py",
                 Path(loop.REASONER_DIR) / "plan_frames.py"):
        tree = ast.parse(path.read_text())
        defined = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        assert not shared & defined, f"{path.name} re-defines {shared & defined}"
    calls = {c.func.attr for c in ast.walk(ast.parse((HERE / "brain_loop.py").read_text()))
             if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)}
    assert {"InstructionFeed", "plan_subgoals", "with_caption", "batched_observation", "plan_entries"} <= calls
    ll_calls = {c.func.attr for c in ast.walk(ast.parse((Path(loop.REASONER_DIR) / "loop_libero.py").read_text()))
                if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)}
    assert {"InstructionFeed", "with_caption", "batched_observation", "plan_entries", "load_planner"} <= ll_calls


def test_both_loops_switch_at_the_same_steps_for_the_same_plan():
    """The LIBERO run_episode and the Isaac run_episode, given the same horizon,
    chunking and subgoals, record the same switch trace."""
    sys.path.insert(0, loop.REASONER_DIR)
    import loop_libero as ll

    class LiberoLike:
        def reset(self, seed=None):
            return self._obs(), {"success": False}

        def step(self, action):
            return self._obs(), 0.0, False, False, {"success": False}

        @staticmethod
        def _obs():
            return {"video.image": np.zeros((8, 8, 3), np.uint8), "state.x": np.zeros(1, np.float32)}

    class LiberoClient:
        def reset(self):
            return {}

        def get_action(self, observation):
            return {"x": np.zeros((1, 16, 1), np.float32)}, {}

    libero = ll.run_episode(LiberoLike(), LiberoClient(), mode="subgoal", instruction="do it", subgoals=SUBGOALS,
                            seed=1, max_steps=SHORT, n_action_steps=8, action_keys=["x"], state_keys=["x"],
                            video_keys=["image"])
    isaac, _, _ = _episode(_cfg(), arm="subgoal", subgoals=SUBGOALS)
    assert isaac["switches"] == libero["switches"] and isaac["schedule"] == libero["schedule"]
    assert [s["step"] for s in isaac["switches"]] == [0, 16, 32]
    for key in ("mode", "subgoals", "n_subgoals", "fallback_flat", "subgoals_issued"):
        assert isaac[key] == libero[key], key


# ------------------------------------------------------------ the two arms
def test_flat_arm_sends_the_instruction_on_every_request():
    cfg = _cfg()
    record, env, client = _episode(cfg, arm="flat")
    instruction = loop.sample(cfg, 0)["instruction"]
    assert record["arm"] == record["mode"] == "flat" and record["instruction"] == instruction
    assert len(client.requests) == math.ceil(SHORT / 8) == record["chunk_requests"]
    assert {r["instruction"] for r in client.requests} == {instruction}
    assert record["switches"] == [{"step": 0, "index": 0, "instruction": instruction}]
    assert record["subgoals"] == [] and record["schedule"] is None and not record["fallback_flat"]
    assert record["steps"] == SHORT == env.steps and client.resets == 1
    assert record["seed"] == loop.sample(cfg, 0)["episode_seed"] and record["policy_latency_ms"] is not None


def test_subgoal_arm_switches_on_the_schedule_at_chunk_boundaries():
    cfg = _cfg()
    record, _, client = _episode(cfg, arm="subgoal", subgoals=SUBGOALS)
    sent = [r["instruction"] for r in client.requests]
    assert sent == [SUBGOALS[0]] * 2 + [SUBGOALS[1]] * 2 + [SUBGOALS[2]] * 2      # 48 frames / 3 = 16 = 2 chunks each
    assert [(s["step"], s["index"], s["instruction"]) for s in record["switches"]] == [
        (0, 0, SUBGOALS[0]), (16, 1, SUBGOALS[1]), (32, 2, SUBGOALS[2])]
    assert all(s["step"] % cfg.n_action_steps == 0 for s in record["switches"])
    assert record["subgoals"] == SUBGOALS and record["subgoals_issued"] == 3 and record["n_subgoals"] == 3
    assert record["schedule"]["budget_steps"] == 16 and record["schedule"]["rule"] == sp.SWITCH_RULE
    assert loop.sample(cfg, 0)["instruction"] not in sent
    # the override moves the switches
    forced, _, _ = _episode(_cfg(steps_per_subgoal=8), arm="subgoal", subgoals=SUBGOALS)
    assert [s["step"] for s in forced["switches"]] == [0, 8, 16]


def test_subgoal_arm_without_a_valid_plan_falls_back_to_flat_and_says_so():
    cfg = _cfg()
    record, _, client = _episode(cfg, arm="subgoal", subgoals=None)
    assert record["fallback_flat"] and record["subgoals"] == [] and record["subgoals_issued"] == 0
    assert {r["instruction"] for r in client.requests} == {loop.sample(cfg, 0)["instruction"]}
    assert _raises(ValueError, _episode, cfg, None, None, "both")


def test_chunk_rows_become_joint_commands_gripper_included():
    cfg = _cfg(n_action_steps=4)
    record, env, client = _episode(cfg, arm="flat")
    assert len(client.requests) == SHORT // 4 and len(env.commands) == SHORT
    for r, chunk in enumerate(client.chunks):
        for t in range(4):                      # the first n_action_steps rows, in order; the rest dropped
            assert np.allclose(env.commands[r * 4 + t], chunk[t], atol=1e-6)
    assert np.allclose([c[6] for c in env.commands], -0.2), "the jaw command is part of the action"
    assert env.sim.q[6] < -0.15, "and the jaw moved"
    # the state the policy sees is what the arm measured, split over its keys
    last = client.requests[-1]["state"]
    assert last["arm"].shape == (1, 1, 6) and last["gripper"].shape == (1, 1, 1) and last["gripper"][0, 0, 0] < -0.1
    assert client.requests[0]["video"] == {"front": (1, 1, 32, 48, 3)}
    assert record["actions_clipped"] == 0


def test_commands_outside_the_joint_limits_are_clipped_and_counted():
    cfg = _cfg()

    class Wild(ScriptedClient):
        def get_action(self, observation):
            action, meta = super().get_action(observation)
            action["arm"] = action["arm"] + 50.0
            return action, meta

    record, env, _ = _episode(cfg, client=Wild())
    lower, upper = (np.asarray(x) for x in loop.joint_limits())
    assert record["actions_clipped"] == SHORT
    assert all((c <= upper + 1e-6).all() and (c >= lower - 1e-6).all() for c in env.commands)


# ------------------------------------------------------------------ scoring
def test_expert_stub_places_the_cube_and_the_detector_scores_it():
    cfg = _cfg(frames=300, policy="expert", label="expert")
    env = FakeSceneEnv(cfg.camera_res)
    client = loop.ExpertClient(env, cfg)
    assert client.info()["action_horizon"] == cfg.n_action_steps and not client.info()["vram"]["measured"]
    modality = loop.resolve_modality(client.info(), cfg)
    assert modality.state_layout == [("joints", 7)]
    randomization = loop.sample(cfg, 0)
    record = loop.run_episode(env, client, modality, randomization, cfg, 0, "flat", None, loop.joint_limits())
    assert record["outcome"] == loop.SUCCESS and record["success"], record["detail"]
    assert record["final_pad_distance_m"] <= ppt.PLACE_TOL_M and abs(record["final_height_m"]) <= ppt.REST_TOL_M
    assert record["peak_lift_m"] > ppt.LIFTED_MIN_M, "it was picked up, not pushed"
    assert record["ever_placed"] and 1 <= record["first_placed_step"] <= 300
    assert record["steps"] == 300 and record["chunk_requests"] == math.ceil(300 / 8)
    assert record["policy_info"]["final_phase"] == "hold" and record["failure_reason"] is None
    # the scene's own detector, at the last frame
    goal = randomization["goal"]["position_m"]
    state = el.environment_state(env.measure(), goal)
    assert bool(ppt.placed(state[None], goal)[0])


def test_a_policy_that_does_not_place_the_cube_is_a_policy_failure():
    record, _, _ = _episode(_cfg())             # the scripted client never goes near the cube
    assert record["outcome"] == loop.POLICY_FAILURE and not record["success"]
    assert record["failure_reason"] == loop.NOT_PLACED and "pad centre" in record["detail"]
    assert record["final_pad_distance_m"] > ppt.PLACE_TOL_M and not record["ever_placed"]
    assert record["first_placed_step"] is None and record["steps"] == SHORT


def test_a_cube_held_over_the_pad_is_not_placed():
    goal = [0.3, 0.0, 0.02]
    over = np.array([[0.3, 0.0, 0.10, 1, 0, 0, 0] + [0] * 10], dtype=np.float32)
    down = np.array([[0.3, 0.0, 0.02, 1, 0, 0, 0] + [0] * 10], dtype=np.float32)
    assert not ppt.placed(over, goal)[0] and ppt.placed(down, goal)[0]


def test_non_finite_action_is_the_policys_failure():
    record, env, _ = _episode(_cfg(), client=ScriptedClient(nan_at=1))
    assert record["outcome"] == loop.POLICY_FAILURE and record["failure_reason"] == loop.INVALID_ACTION
    assert record["steps"] == 8 + 3 == env.steps, "the rows before the bad one were applied, nothing after"


# --------------------------------------------------------- harness failures
def test_blank_frame_after_the_reset_is_a_harness_failure_before_any_request():
    cfg = _cfg(render_retries=1)
    env = FakeSceneEnv(cfg.camera_res, blanks={(0, -1): 5})
    record, _, client = _episode(cfg, env=env)
    assert record["outcome"] == loop.HARNESS_FAILURE and record["failure_reason"] == loop.BLANK_FRAME
    assert record["blank_frame_at"] == loop.RESET_FRAME and not record["blank_injected"]
    assert client.requests == [] and record["steps"] == 0 and env.rerenders == 1
    assert record["mode"] == "flat" and record["switches"] == []


def test_blank_frame_mid_episode_stops_it_and_a_recovered_one_does_not():
    cfg = _cfg(render_retries=2)
    record, env, client = _episode(cfg, env=FakeSceneEnv(cfg.camera_res, blanks={(0, 11): 9}))
    assert record["outcome"] == loop.HARNESS_FAILURE and record["blank_frame_at"] == 11
    assert record["steps"] == 12 and len(client.requests) == 2, "the policy never saw the blank frame"
    assert "re-render" in record["detail"]
    recovered, env, _ = _episode(cfg, env=FakeSceneEnv(cfg.camera_res, blanks={(0, 11): 2}))
    assert recovered["outcome"] == loop.POLICY_FAILURE and recovered["rerenders"] == 2 and recovered["steps"] == SHORT
    injected, _, _ = _episode(_cfg(inject_blank={0: 20}))
    assert injected["outcome"] == loop.HARNESS_FAILURE and injected["blank_injected"]
    assert injected["blank_frame_at"] == 20 and "Z1_BRAIN_INJECT_BLANK" in injected["detail"]


def test_unreachable_policy_and_wrong_action_shape_are_harness_failures():
    down, _, _ = _episode(_cfg(), client=ScriptedClient(fail_at=2))
    assert down["outcome"] == loop.HARNESS_FAILURE and down["failure_reason"] == loop.POLICY_UNAVAILABLE
    assert down["steps"] == 16 and "no reply" in down["detail"]
    no_reset, _, _ = _episode(_cfg(), client=ScriptedClient(reset_fails=True))
    assert no_reset["failure_reason"] == loop.POLICY_UNAVAILABLE and no_reset["steps"] == 0
    shape, _, _ = _episode(_cfg(), client=ScriptedClient(bad_shape_at=1))
    assert shape["outcome"] == loop.HARNESS_FAILURE and shape["failure_reason"] == loop.ACTION_SHAPE
    assert shape["steps"] == 8 and "6 values per step for 7 joints" in shape["detail"]


# ------------------------------------------------------- frames + plan phase
def test_frames_phase_saves_one_start_frame_per_episode():
    from PIL import Image

    with tempfile.TemporaryDirectory() as tmp:
        cfg = _cfg(tmp, episodes=3, inject_blank={1: -1})
        doc = loop.capture_frames(FakeSceneEnv(cfg.camera_res), cfg, log=lambda *_: None)
        assert json.loads(Path(cfg.frames_path).read_text()) == doc
        assert [e["key"] for e in doc["entries"]] == ["episode_000", "episode_001", "episode_002"]
        assert (doc["n_frames"], doc["n_blank"]) == (2, 1)
        assert doc["scenes"] == {"task": "pick_place", "split": "id", "run_seed": cfg.run_seed, "episodes": 3}
        for e in doc["entries"]:
            randomization = loop.sample(cfg, e["episode"])
            assert e["instruction"] == randomization["instruction"] and e["seed"] == randomization["episode_seed"]
            assert np.allclose(e["start_state"]["cube_0"][:2], randomization["cubes"][0]["position_xy_m"])
        blank = doc["entries"][1]
        assert blank["blank"] and blank["start_frame"] is None and blank["blank_injected"]
        good = doc["entries"][0]
        image = np.asarray(Image.open(good["start_frame"]))
        assert image.shape == (RES[1], RES[0], 3) and good["start_frame_sha256"] == loop.frame_sha256(image)
        assert sorted(p.name for p in (Path(tmp) / "frames").iterdir()) == ["episode_000.png", "episode_002.png"]
        # a second frames phase is another run's frames: refused, then replaced along with what described them
        assert _raises(FileExistsError, loop.capture_frames, FakeSceneEnv(cfg.camera_res), cfg, lambda *_: None)
        (Path(tmp) / "plans.json").write_text("{}")
        (Path(tmp) / "summary.json").write_text("{}")
        cfg.overwrite, cfg.inject_blank = True, {}
        again = loop.capture_frames(FakeSceneEnv(cfg.camera_res), cfg, log=lambda *_: None)
        assert again["n_blank"] == 0 and not (Path(tmp) / "plans.json").exists()
        assert not (Path(tmp) / "summary.json").exists()


def test_plan_phase_plans_every_frame_through_the_shared_contract():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _cfg(tmp, episodes=3, inject_blank={2: -1})
        red = "pick up the red cube and place it on the green pad"
        doc = _plans(cfg, replies={red: "I would just do it."})      # not JSON: an invalid plan
        assert doc["n_plans"] == 3 and doc["scenes"]["run_seed"] == cfg.run_seed
        assert doc["reasoner"]["model"] == "fake-planner" and doc["reasoner"]["vram"] == {
            "measured": False, "device": "none (fake planner, no model)"}
        instructions = [loop.sample(cfg, e)["instruction"] for e in range(3)]
        for e, text in enumerate(instructions[:2]):
            plan = doc["plans"][loop.episode_key(e)]
            assert plan["instruction"] == text and plan["start_frame"].endswith(f"episode_{e:03d}.png")
            if text == red:
                assert not plan["valid"] and sp.plan_subgoals(plan) is None
                assert [c["name"] for c in plan["checks"] if not c["ok"]][0] == "valid_json"
            else:
                assert plan["valid"] and 2 <= plan["n_subgoals"] <= 8
                assert "blue cube" in plan["subgoals"][0] and sp.plan_subgoals(plan) == plan["subgoals"]
        blank = doc["plans"]["episode_002"]
        assert not blank["valid"] and blank["checks"][0]["name"] == "start_frame" and blank["latency_ms"] is None
        assert doc["n_valid"] == sum(1 for p in doc["plans"].values() if p["valid"])
        # an existing plans.json is not replaced without --overwrite
        sys.path.insert(0, loop.REASONER_DIR)
        import plan_frames

        with redirect_stdout(io.StringIO()) as said, redirect_stderr(io.StringIO()):
            assert plan_frames.main(["--frames", cfg.frames_path], planner=loop.FakePlanner()) == 2
            assert plan_frames.main(["--frames", str(Path(tmp) / "nope.json")], planner=loop.FakePlanner()) == 2
            assert plan_frames.main(["--frames", cfg.frames_path, "--dry-run"]) == 0
        listed = json.loads(said.getvalue().split("DRY_RUN_OK")[0])
        assert [e["key"] for e in listed["to_plan"]] == ["episode_000", "episode_001"]
        assert listed["skipped_blank"] == ["episode_002"]


def test_plan_frames_finds_the_frames_when_the_run_dir_is_mounted_elsewhere():
    sys.path.insert(0, loop.REASONER_DIR)
    import plan_frames

    with tempfile.TemporaryDirectory() as tmp:
        cfg = _cfg(Path(tmp) / "a", episodes=1)
        loop.capture_frames(FakeSceneEnv(cfg.camera_res), cfg, log=lambda *_: None)
        moved = Path(tmp) / "b"
        (Path(tmp) / "a").rename(moved)
        _, entries = plan_frames.load_entries(str(moved / "frames.json"))
        assert entries[0]["start_frame"] == str(moved / "frames" / "episode_000.png")
        (moved / "frames" / "episode_000.png").unlink()
        assert _raises(FileNotFoundError, plan_frames.load_entries, str(moved / "frames.json"))


def test_run_needs_plans_for_the_subgoal_arm_and_refuses_another_runs():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _cfg(tmp)
        assert _raises(FileNotFoundError, loop.load_plans, cfg)
        assert loop.load_plans(_cfg(tmp, arms=("flat",))) is None
        _plans(cfg)
        assert loop.load_plans(cfg)["n_plans"] == 2
        assert _raises(ValueError, loop.load_plans, _cfg(tmp, split="shift"))
        assert _raises(ValueError, loop.load_plans, _cfg(tmp, run_seed=dr.eval_run_seed(5)))
        assert _raises(ValueError, loop.load_plans, _cfg(tmp, episodes=3))


# ------------------------------------------------------- the planned start
def test_both_arms_start_on_the_planned_frame_and_a_different_start_is_reported():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _cfg(tmp)
        plans = _plans(cfg)
        plan = plans["plans"]["episode_000"]
        planned = loop.load_planned_frame(plan, tmp)
        assert planned.shape == (RES[1], RES[0], 3)
        starts = []
        for arm in loop.ARMS:
            record, _, _ = _episode(cfg, arm=arm, subgoals=sp.plan_subgoals(plan), plan=plan, planned_frame=planned)
            assert record["start_frame_match"] is True and record["start_frame_delta"] == 0.0
            assert record["start_state_delta_m"] == 0.0 and record["plan_valid"]
            assert record["start_frame_sha256"] == record["planned_frame_sha256"] == plan["start_frame_sha256"]
            starts.append(record["start_frame_sha256"])
        assert starts[0] == starts[1], "flat and subgoal start from the same frame"
        # another episode's scene is not the planned start: by pixels and by cube pose
        other, _, _ = _episode(cfg, episode=1, plan=plan, planned_frame=planned)
        assert other["start_frame_match"] is False and other["start_frame_delta"] > 0
        assert other["start_state_delta_m"] > cfg.start_state_tol_m
        # nothing to compare with: not a match, not a mismatch
        bare, _, _ = _episode(cfg)
        assert bare["start_frame_match"] is None and bare["start_frame_delta"] is None
        assert loop.frame_delta(np.zeros((4, 4, 3), np.uint8), np.zeros((5, 4, 3), np.uint8)) is None
        assert loop.frame_delta(np.full((4, 4, 3), 10, np.uint8), np.full((4, 4, 3), 4, np.uint8)) == 6.0


# -------------------------------------------------------------------- video
def test_video_has_the_reset_frame_plus_one_per_step_with_the_instruction_under_it():
    cfg = _cfg()
    rec = Recorder()
    record, _, _ = _episode(cfg, arm="subgoal", subgoals=SUBGOALS, video=rec)
    assert record["video_frames"] == SHORT + 1 == len(rec.frames) and record["video"] == "episode.mp4"
    assert all(f.shape == (RES[1] + sp.CAPTION_H, RES[0], 3) for f in rec.frames)
    camera = [f[:RES[1]] for f in rec.frames]
    strips = [f[RES[1]:] for f in rec.frames]
    assert all((s == 16).mean() > 0.5 and s.max() > 200 for s in strips), "dark strip, white text"
    assert all(c.min() != c.max() for c in camera), "the camera view is above it, untouched"
    # the strip is the shared overlay of the instruction active at that step
    schedule = sp.SubgoalSchedule(SUBGOALS, SHORT, cfg.n_action_steps)
    for step in (1, 16, 17, 33, SHORT):
        idx = schedule.index_at(step - 1)
        want = sp.caption_strip(RES[0], sp.caption_lines("subgoal", schedule, idx, SUBGOALS[idx], step, SHORT))
        assert np.array_equal(strips[step], want), step
    assert not np.array_equal(strips[16], strips[17]), "the caption changes where the subgoal does"
    flat = Recorder()
    record, _, _ = _episode(cfg, arm="flat", video=flat)
    instruction = record["instruction"]
    assert np.array_equal(flat.frames[5][RES[1]:],
                          sp.caption_strip(RES[0], [f"flat  step 5/{SHORT}", instruction]))
    # a harness failure still closes its video with the frames it had
    cut = Recorder()
    record, _, _ = _episode(_cfg(inject_blank={0: 9}), video=cut)
    assert record["video_frames"] == 10 == len(cut.frames)


def test_overlay_is_drawn_under_the_picture_and_padded_to_even_sides():
    image = np.full((33, 61, 3), 120, dtype=np.uint8)
    out = sp.with_caption(image, ["subgoal 2/5  step 40/300", "close the gripper on the red cube"])
    assert out.shape == (33 + sp.CAPTION_H + 1, 62, 3) and out.shape[0] % 2 == 0 and out.shape[1] % 2 == 0
    assert np.array_equal(out[:33, :61], image)
    a = sp.caption_strip(200, ["flat  step 1/300", "pick up the red cube"])
    b = sp.caption_strip(200, ["flat  step 1/300", "pick up the blue cube"])
    assert a.shape == (sp.CAPTION_H, 200, 3) and not np.array_equal(a, b) and np.array_equal(a[:14], b[:14])


def test_real_mp4_per_episode_and_arm_decodes_to_the_same_frames():
    try:
        import cv2
    except ImportError as exc:
        raise Skip("OpenCV is not here to decode the mp4") from exc
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _cfg(tmp, episodes=1, frames=16)
        plans = _plans(cfg)
        summary = loop.run_brain(FakeSceneEnv(cfg.camera_res), ScriptedClient(), cfg, plans, log=lambda *_: None,
                                 vram_probe=lambda: None)
        names = sorted(p.name for p in (Path(tmp) / "videos").iterdir())
        assert names == ["episode_000_flat.mp4", "episode_000_subgoal.mp4"]
        assert summary["videos"] == [str(Path(tmp) / "videos" / n) for n in names]
        for name in names:
            cap = cv2.VideoCapture(str(Path(tmp) / "videos" / name))
            frames = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
            assert len(frames) == 17, (name, len(frames))
            assert frames[0].shape == (RES[1] + sp.CAPTION_H, RES[0], 3)
            assert frames[8][RES[1]:].max() > 200 and np.median(frames[8][RES[1]:]) < 40, "the caption strip"


# ------------------------------------------------------------------ summary
def _record(episode, arm, outcome, instruction="pick up the red cube and place it on the green pad",
            latency=150.0, n_subgoals=4, issued=4, fallback=False, match=True, steps=300):
    return {"episode_index": episode, "arm": arm, "key": loop.episode_key(episode), "outcome": outcome,
            "success": outcome == loop.SUCCESS, "instruction": instruction,
            "variant": "red_cube" if "red" in instruction else "blue_cube", "steps": steps,
            "policy_latency_ms": latency if outcome != "none" else None, "fallback_flat": fallback,
            "n_subgoals": 0 if (arm == "flat" or fallback) else n_subgoals,
            "subgoals_issued": 0 if (arm == "flat" or fallback) else issued,
            "start_frame_match": match, "start_frame_delta": 0.4 if match else 80.0,
            "failure_reason": None if outcome == loop.SUCCESS else "x", "blank_frame_at": None,
            "detail": None, "video": f"/v/{loop.episode_key(episode)}_{arm}.mp4"}


def test_summary_aggregates_flat_vs_subgoal_per_instruction():
    red = "pick up the red cube and place it on the green pad"
    blue = "pick up the blue cube and place it on the green pad"
    S, P, H = loop.SUCCESS, loop.POLICY_FAILURE, loop.HARNESS_FAILURE
    records = [
        _record(0, "flat", S, red, latency=100.0), _record(0, "subgoal", P, red, latency=200.0),
        _record(1, "flat", P, red, latency=110.0), _record(1, "subgoal", S, red, latency=210.0, n_subgoals=6, issued=5),
        _record(2, "flat", S, blue), _record(2, "subgoal", S, blue, match=False),
        _record(3, "flat", S, blue), _record(3, "subgoal", H, blue, latency=None),
        _record(4, "flat", H, blue, latency=None), _record(4, "subgoal", P, blue, fallback=True),
    ]
    plans = {"plans": {"a": {"latency_ms": 1000.0}, "b": {"latency_ms": 1400.0}, "c": {"latency_ms": None}},
             "n_valid": 4, "n_plans": 5, "reasoner": {"model_dir": "/models/cosmos-reason2-2b"}}
    cfg = _cfg(episodes=5, frames=300)
    s = loop.summarize(cfg, records, plans, wall_s=12.3456)
    assert s["arms"]["flat"] == {"episodes": 5, "scored": 4, "successes": 3, "policy_failures": 1,
                                 "harness_failures": 1, "success_rate": 0.75, "mean_steps": 300.0,
                                 "policy_latency_ms": 127.5}
    assert s["arms"]["subgoal"]["success_rate"] == 0.5 and s["arms"]["subgoal"]["harness_failures"] == 1
    assert s["sim_pick_place_success_rate_flat"] == 0.75 and s["sim_pick_place_success_rate_subgoal"] == 0.5
    by_text = {row["instruction"]: row for row in s["per_instruction"]}
    assert set(by_text) == {red, blue} and by_text[red]["variant"] == "red_cube"
    assert (by_text[red]["flat"]["successes"], by_text[red]["flat"]["scored"]) == (1, 2)
    assert (by_text[red]["subgoal"]["successes"], by_text[red]["subgoal"]["scored"]) == (1, 2)
    assert (by_text[blue]["flat"]["successes"], by_text[blue]["flat"]["scored"]) == (2, 2)
    assert by_text[blue]["flat"]["success_rate"] == 1.0 and by_text[blue]["flat"]["harness_failures"] == 1
    assert (by_text[blue]["subgoal"]["successes"], by_text[blue]["subgoal"]["scored"]) == (1, 2)
    # pairs: only episodes BOTH arms were scored on (0, 1, 2)
    assert s["paired"]["complete_pairs"] == 3 and s["paired"]["subgoal_wins"] == 1 and s["paired"]["flat_wins"] == 1
    assert s["paired"]["both_succeed"] == 1 and s["paired"]["both_fail"] == 0
    assert s["subgoals"] == {"mean_subgoal_count": 4.5, "mean_subgoals_issued": 4.25, "plan_failures": 1,
                             "plans_valid": 4, "plans_total": 5}
    assert s["latency"]["policy_latency_ms_flat"] == 127.5 and s["latency"]["reasoner_latency_ms"] == 1200.0
    assert s["latency"]["policy_latency_ms_subgoal"] == 177.5
    assert [(f["episode_index"], f["arm"]) for f in s["harness_failures"]] == [(3, "subgoal"), (4, "flat")]
    assert s["start_frames"]["mismatches"] == 1 and s["start_frames"]["mismatch_episodes"] == ["episode_002_subgoal"]
    assert s["start_frames"]["max_frame_delta"] == 80.0
    assert s["outcomes"]["flat"] == [S, P, S, S, H] and len(s["videos"]) == 10 and s["wall_s"] == 12.35
    assert s["vram"] == {"measured": False} and s["policy"]["label"] == cfg.label
    json.dumps(s)


def test_an_arm_with_nothing_scored_has_no_rate_and_no_metric():
    H = loop.HARNESS_FAILURE
    cfg = _cfg(episodes=1)
    s = loop.summarize(cfg, [_record(0, "flat", loop.SUCCESS), _record(0, "subgoal", H, latency=None)])
    assert s["arms"]["subgoal"]["success_rate"] is None and s["sim_pick_place_success_rate_subgoal"] is None
    assert s["arms"]["subgoal"]["mean_steps"] is None and s["paired"]["complete_pairs"] == 0
    metrics = s["tracking"]["metrics"]
    assert metrics["sim_pick_place_success_rate_flat"] == 1.0
    assert "sim_pick_place_success_rate_subgoal" not in metrics, "never a 0.0 for an arm that was not scored"
    lines: list[str] = []
    assert loop.report(s, log=lines.append) is False and not any(x.startswith("BRAIN_TRACKING") for x in lines)
    assert any("HARNESS" in x.upper() or "harness failure" in x for x in lines)
    flat_only = loop.summarize(_cfg(arms=("flat",), episodes=1), [_record(0, "flat", loop.SUCCESS)])
    assert list(flat_only["arms"]) == ["flat"] and "sim_pick_place_success_rate_subgoal" not in flat_only
    assert "paired_subgoal_wins" not in flat_only["tracking"]["metrics"]
    assert loop.report(flat_only, log=lines.append) is True


def test_tracking_payload_names_the_run_the_arms_and_only_measured_vram():
    cfg = _cfg(episodes=1, split="shift")
    records = [_record(0, "flat", loop.SUCCESS), _record(0, "subgoal", loop.POLICY_FAILURE)]
    vram = loop.vram_block({"reasoner": {"vram": {"measured": True, "peak_allocated_gib": 4.06}}},
                           {"vram": {"measured": True, "peak_allocated_gib": 5.951}},
                           {"measured": True, "peak_used_gib": 21.3, "samples": 3})
    s = loop.summarize(cfg, records, {"plans": {}, "reasoner": {"model_dir": "/models/cosmos-reason2-2b"}}, vram=vram)
    t = s["tracking"]
    assert t["run_name"] == "isaac-brain-z1-run-checkpoint-5-shift"
    assert t["tags"] == {"split": "shift", "policy": "z1-run-checkpoint-5", "policy_kind": "checkpoint",
                         "task": "pick_place", "sim": "isaac-z1", "arms": "flat+subgoal"}
    m = t["metrics"]
    assert m["sim_pick_place_success_rate_flat"] == 1.0 and m["sim_pick_place_success_rate_subgoal"] == 0.0
    assert (m["vram_peak_gib"], m["vram_peak_gib_reasoner"], m["vram_peak_gib_policy"]) == (5.951, 4.06, 5.951)
    assert m["vram_device_peak_used_gib"] == 21.3 and m["paired_flat_wins"] == 1
    assert t["params"]["reasoner"] == "/models/cosmos-reason2-2b" and t["params"]["switching"] == "fixed-budget"
    lines: list[str] = []
    assert loop.report(s, log=lines.append) is True
    assert json.loads(lines[-1][len("BRAIN_TRACKING: "):]) == json.loads(json.dumps(t))


def test_vram_is_reported_from_measurements_never_filled_in():
    nothing = loop.vram_block(None, None, None)
    assert nothing["measured"] is False and nothing["peak_allocated_gib"] is None
    assert nothing["reasoner"] == nothing["policy"] == nothing["device"] == {"measured": False}
    only_policy = loop.vram_block({"reasoner": {"vram": {"measured": False, "device": "cpu"}}},
                                  {"vram": {"measured": True, "peak_allocated_gib": 6.09}}, None)
    assert only_policy["measured"] and only_policy["peak_allocated_gib"] == 6.09
    only_device = loop.vram_block(None, {}, {"measured": True, "peak_used_gib": 12.0})
    assert only_device["measured"] and only_device["peak_allocated_gib"] is None
    readings = iter([(10.0, 31.8), None, (17.25, 31.8), (12.0, 31.8)])
    device = loop.DeviceVram(lambda: next(readings))
    for _ in range(4):
        device.sample()
    assert device.describe() == {"measured": True, "source": "nvidia-smi memory.used", "samples": 3,
                                 "baseline_used_gib": 10.0, "peak_used_gib": 17.25, "device_total_gib": 31.8}

    def broken():
        raise OSError("no nvidia-smi")

    silent = loop.DeviceVram(broken)
    silent.sample()
    assert silent.describe() == {"measured": False, "source": "nvidia-smi", "samples": 0}


# ------------------------------------------------------------------ the run
def test_run_writes_one_json_per_episode_and_arm_and_the_summary():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _cfg(tmp, episodes=2, video=False, inject_blank={1: 5})
        plans = _plans(_cfg(tmp, episodes=2))
        client = ScriptedClient()
        readings = iter([(8.0, 31.8)] + [(14.5, 31.8)] * 4)
        lines: list[str] = []
        summary = loop.run_brain(FakeSceneEnv(cfg.camera_res), client, cfg, plans, log=lines.append,
                                 vram_probe=lambda: next(readings), extra={"isaac_sim": "fake"})
        out = Path(tmp)
        assert json.loads((out / "summary.json").read_text()) == json.loads(json.dumps(summary))
        names = sorted(p.name for p in (out / "episodes").iterdir())
        assert names == ["episode_000_flat.json", "episode_000_subgoal.json",
                         "episode_001_flat.json", "episode_001_subgoal.json"]
        for name in names:
            record = json.loads((out / "episodes" / name).read_text())
            for key in ("arm", "instruction", "seed", "success", "steps", "policy_latency_ms", "switches",
                        "subgoals", "outcome", "start_frame_match", "randomization", "plan_valid"):
                assert key in record, (name, key)
            assert record["arm"] in name and record["video"] is None
        sub = json.loads((out / "episodes" / "episode_000_subgoal.json").read_text())
        assert sub["subgoals"] == plans["plans"]["episode_000"]["subgoals"] and len(sub["switches"]) == 6
        assert sub["reasoner_latency_ms"] == plans["plans"]["episode_000"]["latency_ms"]
        # episode 1 was blanked in both arms: harness failures, in neither rate
        assert summary["arms"]["flat"]["harness_failures"] == summary["arms"]["subgoal"]["harness_failures"] == 1
        assert summary["arms"]["flat"]["scored"] == 1 and summary["episodes"] == 4
        assert summary["vram"]["policy"]["peak_allocated_gib"] == 5.951
        assert summary["vram"]["device"]["baseline_used_gib"] == 8.0 and summary["vram"]["device"]["peak_used_gib"] == 14.5
        assert summary["vram"]["device"]["samples"] == 5, "before the run and after every episode"
        assert summary["modality"]["state_layout"] == [["arm", 6], ["gripper", 1]]
        assert summary["isaac_sim"] == "fake" and summary["policy_server"]["requests_served"] == len(client.requests)
        assert summary["start_frames"]["checked"] == 4 and summary["start_frames"]["mismatches"] == 0
        assert summary["plans_json"] == cfg.plans_path and summary["reasoner"]["model"] == "fake-planner"
        assert any("HARNESS FAILURE" in x for x in lines) and client.resets == 4, "one per episode and arm"
        # an existing summary is another run's result
        assert _raises(FileExistsError, loop.run_brain, FakeSceneEnv(cfg.camera_res), ScriptedClient(), cfg, plans,
                       lambda *_: None)
        (out / "episodes" / "episode_009_flat.json").write_text("{}")
        cfg.overwrite, cfg.arms = True, ("flat",)
        again = loop.run_brain(FakeSceneEnv(cfg.camera_res), ScriptedClient(), cfg, None, log=lambda *_: None,
                               vram_probe=lambda: None)
        assert sorted(p.name for p in (out / "episodes").iterdir()) == ["episode_000_flat.json",
                                                                        "episode_001_flat.json"]
        assert again["arms_run"] == ["flat"] and again["vram"]["device"] == {
            "measured": False, "source": "nvidia-smi", "samples": 0}


def test_arms_run_back_to_back_from_the_same_scene():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _cfg(tmp, episodes=2, video=False)
        env = FakeSceneEnv(cfg.camera_res)
        seen = []
        reset = env.reset
        env.reset = lambda randomization, budget: (seen.append(randomization["episode_seed"]), reset(randomization, budget))[1]
        loop.run_brain(env, ScriptedClient(), cfg, _plans(cfg), log=lambda *_: None, vram_probe=lambda: None)
        assert seen == [loop.sample(cfg, 0)["episode_seed"]] * 2 + [loop.sample(cfg, 1)["episode_seed"]] * 2


# ------------------------------------------------------------------ dry run
def test_dry_run_runs_the_whole_pipeline_on_fakes_and_never_writes_the_real_output():
    with tempfile.TemporaryDirectory() as tmp:
        real = Path(tmp) / "real-output"
        cfg = loop.resolve_config({"Z1_BRAIN_EPISODES": "1", "Z1_BRAIN_OUTPUT": str(real),
                                   "Z1_BRAIN_POLICY": "/checkpoints/groot/finetune/z1/checkpoint-9"})
        lines: list[str] = []
        summary = loop.dry_run(cfg, str(Path(tmp) / "fake"), log=lines.append)
        assert not real.exists(), "a dry run must not touch the configured run directory"
        assert cfg.output == str(real) and cfg.policy.endswith("checkpoint-9"), "nor the caller's config"
        assert summary["dry_run"] and set(summary["fakes"]) == {"scene", "planner", "policy"}
        assert summary["policy"]["label"] == "dry-run-fakes" and summary["vram"]["measured"] is False
        assert summary["arms"]["flat"]["scored"] == summary["arms"]["subgoal"]["scored"] == 1
        assert summary["arms"]["flat"]["success_rate"] == 1.0, "the expert stub places the cube in the fake scene"
        out = Path(tmp) / "fake"
        for name in ("frames.json", "plans.json", "summary.json", "frames/episode_000.png",
                     "episodes/episode_000_flat.json", "episodes/episode_000_subgoal.json"):
            assert (out / name).exists(), name
        assert json.loads((out / "plans.json").read_text())["dry_run"] is True
        sub = json.loads((out / "episodes" / "episode_000_subgoal.json").read_text())
        assert sub["subgoals_issued"] == 6 and sub["start_frame_match"] is True


def test_dry_run_cli_says_what_it_was():
    with tempfile.TemporaryDirectory() as tmp:
        env = {**os.environ, "Z1_BRAIN_EPISODES": "1", "Z1_BRAIN_DRY_RUN_OUTPUT": str(Path(tmp) / "d"),
               "Z1_BRAIN_OUTPUT": str(Path(tmp) / "real")}
        run = subprocess.run([sys.executable, str(HERE / "brain_loop.py"), "--dry-run"], env=env,
                             capture_output=True, text=True, timeout=300)
        assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
        assert "BRAIN_DRY_RUN_OK: fakes only" in run.stdout and "BRAIN_TRACKING: " in run.stdout
        assert "switching: fixed step budget per subgoal" in run.stdout
        assert (Path(tmp) / "d" / "summary.json").exists() and not (Path(tmp) / "real").exists()
        bad = subprocess.run([sys.executable, str(HERE / "brain_loop.py"), "--dry-run"],
                             env={**env, "Z1_BRAIN_ARMS": "sideways"}, capture_output=True, text=True, timeout=60)
        assert bad.returncode == 2 and "BRAIN_FAIL" in bad.stderr
        usage = subprocess.run([sys.executable, str(HERE / "brain_loop.py")], env=env, capture_output=True,
                               text=True, timeout=60)
        assert usage.returncode == 2


# ------------------------------------------------------------------- replay
REPLAY_ROOT = "/data/lerobot/brainstack/z1_sim_pickplace_v0"
_HARVEST: dict = {}


def _harvest(n: int = 3) -> rp.ReplayDataset:
    """`n` expert episodes recorded in the fake scene (cached: 300 frames each)."""
    if n not in _HARVEST:
        _HARVEST[n] = rp.fake_harvest(n, 300, 30)
    return _HARVEST[n]


def _replay_cfg(tmp=None, **over) -> loop.BrainConfig:
    return _cfg(tmp, **{"policy": f"replay:{REPLAY_ROOT}", "label": "replay-z1_sim_pickplace_v0", "arms": ("flat",),
                        "frames": 300, "video": False, **over})


class SpyEnv(FakeSceneEnv):
    """The fake scene, remembering what each reset and step was handed."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.velocities, self.reset_with = [], []

    def reset(self, randomization, warmup_budget):
        self.reset_with.append(randomization)
        return super().reset(randomization, warmup_budget)

    def step(self, positions, velocities):
        self.velocities.append(velocities)
        return super().step(positions, velocities)


def _replay_episode(cfg, dataset, env, episode=0):
    client = loop.replay_client(cfg, dataset)
    modality = loop.resolve_modality(client.info(), cfg)
    record = loop.run_episode(env, client, modality, client.randomization(episode), cfg, episode, "flat", None,
                              loop.joint_limits())
    return record, client


def test_replay_policy_is_configured_by_its_prefix_and_runs_the_flat_arm_only():
    cfg = loop.resolve_config({"Z1_BRAIN_POLICY": f"replay:{REPLAY_ROOT}/"})
    assert cfg.policy_kind == loop.REPLAY == "replay" and cfg.replay_root == REPLAY_ROOT
    assert cfg.arms == ("flat",) and cfg.episodes == 10 and cfg.per_instruction is None
    assert cfg.label == "replay-z1_sim_pickplace_v0"
    assert cfg.output == "/checkpoints/isaac/brain/replay-z1_sim_pickplace_v0_id_seed0"
    assert loop.run_name(cfg) == "isaac-brain-replay-z1_sim_pickplace_v0-id"
    assert loop.resolve_config({"Z1_BRAIN_POLICY": f"replay:{REPLAY_ROOT}", "Z1_BRAIN_ARMS": "flat",
                                "Z1_BRAIN_EPISODES": "3"}).episodes == 3
    for bad in ({"Z1_BRAIN_ARMS": "flat,subgoal"}, {"Z1_BRAIN_ARMS": "subgoal"}, {"Z1_BRAIN_PER_INSTRUCTION": "5"},
                {"Z1_BRAIN_PHASE": "frames"}):
        assert _raises(ValueError, loop.resolve_config, {"Z1_BRAIN_POLICY": f"replay:{REPLAY_ROOT}", **bad}), bad
    for policy in ("replay:", "replay:relative/root"):
        assert _raises(ValueError, loop.resolve_config, {"Z1_BRAIN_POLICY": policy}), policy
    # the other kinds are what they were, and bring no dataset
    assert loop.resolve_config({}).policy_kind == loop.EXPERT and _cfg().policy_kind == "checkpoint"
    assert loop.load_replay(_cfg()) is None and loop.load_replay(loop.resolve_config({})) is None
    assert loop.resolve_config({}).arms == loop.ARMS and loop.resolve_config({}).episodes == 5


def test_replay_feeds_the_recorded_actions_position_only_in_chunks():
    dataset, cfg = _harvest(), _replay_cfg(feedforward="none")
    env = SpyEnv(cfg.camera_res)
    record, client = _replay_episode(cfg, dataset, env)
    episode = dataset.episodes[0]
    info = client.info()
    assert info["action_horizon"] == cfg.n_action_steps == 8 and info["policy"].startswith("replay:")
    assert info["modality"]["state"] == info["modality"]["action"] == ["joints"] and not info["vram"]["measured"]
    # the scene is the dataset episode's own stored randomization
    assert env.reset_with == [episode.randomization]
    # every recorded row became one joint command, in order, gripper included ...
    lower, upper = (np.asarray(x, dtype=np.float32) for x in loop.joint_limits())
    assert len(env.commands) == 300
    assert np.allclose(np.stack(env.commands), np.clip(episode.action, lower, upper), atol=1e-7)
    assert np.ptp(episode.action[:, 6]) > 0.1, "the jaw command is part of what is replayed"
    # ... and with Z1_BRAIN_FEEDFORWARD=none NONE carried a velocity (the drive before t_f1165fcc)
    assert env.velocities == [None] * 300
    assert record["feedforward"] == "none" and record["feedforward_peak_rad_s"] is None
    assert record["steps"] == 300 and record["chunk_requests"] == math.ceil(300 / 8) == client.requests
    # the same commands in the same (kinematic) scene: the expert's result and states come back
    assert record["outcome"] == loop.SUCCESS and episode.expert_success
    track = record["policy_info"]
    assert track["dataset_episode_index"] == episode.dataset_index and track["frames_compared"] == 300
    assert track["joints"] == z1_urdf.joint_names(True) and len(track["tracking_error_max_rad"]) == 7
    assert track["tracking_error_max_rad_all"] < 1e-6 and track["cube_error_max_m"] < 1e-6
    # the whole per-frame trace is in the record, frames x joints
    trace = np.asarray(track["tracking_error_by_frame_rad"])
    assert trace.shape == (300, 7) and float(trace.max()) == round(track["tracking_error_max_rad_all"], 4)


# ------------------------------------------------ the drive: velocity feedforward
class RateSpy(SpyEnv):
    """Also remembers the velocity the HARVEST sent (fake_harvest steps this env too)."""


def _harvest_with_rates(episodes=1):
    env = RateSpy(RES)
    dataset = rp.fake_harvest(episodes, 300, 30, env=env)
    first = dataset.episodes[0].dataset_index
    return dataset, np.stack(env.velocities[first * 300:(first + 1) * 300]).astype(np.float64)


def test_difference_rates_is_the_backward_difference_capped_and_chunk_aware():
    rows = np.array([[0.0, 1.0], [0.1, 1.0], [0.3, 0.9]])
    rates = el.difference_rates(rows, 10)
    assert rates.dtype == np.float32 and rates.shape == rows.shape
    assert np.allclose(rates[1:], [[1.0, 0.0], [2.0, -1.0]], atol=1e-6)
    assert np.allclose(rates[0], rates[1]), "row 0 takes the chunk's own first difference, not a jump from the last chunk"
    assert np.allclose(el.difference_rates(rows, 10, previous=[9.0, 9.0])[0], rates[1])
    # one row: the difference to the last command applied, or nothing to difference
    assert np.allclose(el.difference_rates(rows[:1], 10, previous=[-0.1, 1.0]), [[1.0, 0.0]], atol=1e-6)
    assert np.array_equal(el.difference_rates(rows[:1], 10), np.zeros((1, 2), np.float32))
    # capped at the URDF's joint velocity limit, and a non-finite row never sets a rate
    wild = el.difference_rates(np.array([[0.0], [5.0], [np.nan], [0.0]]), 30)
    assert wild.max() == np.float32(el.FEEDFORWARD_MAX_RAD_S) and np.isfinite(wild).all()
    assert wild[2, 0] == 0.0 and wild[3, 0] == 0.0
    limits = [float(j.find("limit").get("velocity")) for j in
              __import__("xml.etree.ElementTree", fromlist=["x"]).parse(HERE / "assets" / "z1" / "z1.urdf").iter("joint")
              if j.find("limit") is not None and j.find("limit").get("velocity")]
    assert limits and min(limits) == el.FEEDFORWARD_MAX_RAD_S, "the cap is the URDF's velocity limit"
    assert el.resolve_feedforward("X", None) == el.resolve_feedforward("X", " Difference ") == "difference"
    assert el.resolve_feedforward("X", "none") == "none" and _raises(ValueError, el.resolve_feedforward, "X", "pid")


def test_feedforward_is_configured_and_defaults_to_the_difference():
    assert loop.resolve_config({}).feedforward == "difference" == loop.BrainConfig().feedforward
    assert loop.resolve_config({"Z1_BRAIN_FEEDFORWARD": "none"}).feedforward == "none"
    assert _raises(ValueError, loop.resolve_config, {"Z1_BRAIN_FEEDFORWARD": "velocity"})
    for cfg, word in ((_replay_cfg(), "difference of consecutive chunk rows"),
                      (_replay_cfg(feedforward="none"), "position-only"),
                      (loop.resolve_config({}), "expert's own velocity feedforward")):
        said: list[str] = []
        loop.describe(cfg, log=said.append, replay=_harvest() if cfg.policy_kind == "replay" else None)
        assert any(x.startswith("drive:") and word in x for x in said), (word, said)


def test_replay_sends_the_harvests_velocity_feedforward_rebuilt_from_the_chunks():
    """The fix for REPLAY-FAILS (t_917e27b0): the harvest sent position + the
    reference's rate and recorded the position; the runner now rebuilds the rate
    from consecutive rows, so the drives are handed what the harvest handed them."""
    dataset, sent = _harvest_with_rates()
    cfg = _replay_cfg()
    env = SpyEnv(cfg.camera_res)
    record, _ = _replay_episode(cfg, dataset, env)
    episode = dataset.episodes[0]
    assert record["feedforward"] == "difference" and record["outcome"] == loop.SUCCESS
    assert all(v is not None and np.asarray(v).shape == (7,) for v in env.velocities) and len(env.velocities) == 300
    rebuilt = np.stack(env.velocities).astype(np.float64)
    # exactly the backward difference of the commands inside a chunk ...
    lower, upper = (np.asarray(x, dtype=np.float32) for x in loop.joint_limits())
    commands = np.clip(episode.action, lower, upper).astype(np.float64)
    inside = np.arange(300) % cfg.n_action_steps != 0
    assert np.allclose(rebuilt[inside], ((commands[1:] - commands[:-1]) * cfg.fps)[inside[1:]], atol=1e-4)
    # ... the chunk's first row repeats its second (no cross-chunk difference)
    assert np.allclose(rebuilt[~inside], rebuilt[np.flatnonzero(~inside) + 1], atol=1e-6)
    # ... and that IS the harvest's feedforward wherever the expert moved fast (its joint
    # integral is frozen there, so command rate == reference rate); the jaw has no integral.
    # (The integral reads the PREVIOUS frame's rate, so "fast" is this frame and the one before.)
    speedy = np.abs(sent[:, :6]).max(axis=1) > ppt.JOINT_I_MAX_RATE_RAD_S
    fast = speedy & np.roll(speedy, 1) & inside
    assert fast.sum() > 20, fast.sum()
    assert np.abs(rebuilt[fast] - sent[fast]).max() < 1e-4, np.abs(rebuilt[fast] - sent[fast]).max()
    assert np.abs(rebuilt[inside, 6] - sent[inside, 6]).max() < 1e-3
    # everywhere else the two differ only by the integral's own (slow) rate
    assert np.abs(rebuilt[inside] - sent[inside]).max() <= pt.JOINT_I_GAIN * pt.JOINT_I_MAX_RAD * cfg.fps
    assert np.abs(sent).max() > 0.5, "the harvest's feedforward is not a rounding term"
    assert record["feedforward_peak_rad_s"] == round(float(np.abs(rebuilt).max()), 4) <= el.FEEDFORWARD_MAX_RAD_S


def test_expert_clients_own_velocity_is_passed_through_untouched():
    cfg = _cfg(policy="expert", label="expert", arms=("flat",), frames=300, video=False)
    env = SpyEnv(cfg.camera_res)
    client = loop.ExpertClient(env, cfg)
    randomization = loop.sample(cfg, 0)
    seen: list = []
    real = client.get_action

    def get_action(observation):
        action, meta = real(observation)
        seen.extend(meta["velocity"][:cfg.n_action_steps])
        return action, meta

    client.get_action = get_action
    for mode in ("difference", "none"):
        cfg.feedforward = mode
        seen.clear(), env.velocities.clear()
        record = loop.run_episode(env, client, loop.resolve_modality(client.info(), cfg), randomization, cfg, 0,
                                  "flat", None, loop.joint_limits())
        assert record["feedforward"] == "policy", mode
        assert np.array_equal(np.stack(env.velocities), np.stack(seen[:300])), mode


class RowsClient(ScriptedClient):
    """A served policy whose chunks are consecutive slices of one table of joint commands."""

    def __init__(self, rows, width: int) -> None:
        super().__init__(horizon=width, state_keys=("joints",), action_keys=("joints",))
        self.rows, self.width = np.asarray(rows, dtype=np.float32), width

    def get_action(self, observation: dict):
        n = len(self.requests)
        self.requests.append({})
        return {"joints": self.rows[n * self.width:(n + 1) * self.width][None]}, {}


def test_a_served_chunk_gets_rates_from_its_own_rows_and_a_single_row_from_the_last_command():
    cfg = _cfg(arms=("flat",), frames=16, n_action_steps=8, video=False)
    ramp = np.zeros((16, 7), dtype=np.float32)
    ramp[:, 1] = 0.5 + 0.02 * np.arange(16)             # joint2 moving 0.6 rad/s, inside its limits
    record, env, _ = _episode(cfg, SpyEnv(cfg.camera_res), RowsClient(ramp, 8))
    assert record["feedforward"] == "difference" and record["steps"] == 16 and record["actions_clipped"] == 0
    rates = np.stack(env.velocities)
    assert np.allclose(rates[:, 1], 0.6, atol=1e-4) and np.allclose(np.delete(rates, 1, axis=1), 0.0)
    assert abs(record["feedforward_peak_rad_s"] - 0.6) < 1e-3
    # a jump between two chunks is a position step, never a velocity spike
    jumpy = ramp.copy()
    jumpy[8:, 1] += 0.3
    _, env, _ = _episode(cfg, SpyEnv(cfg.camera_res), RowsClient(jumpy, 8))
    assert np.allclose(np.stack(env.velocities)[:, 1], 0.6, atol=1e-4)
    # one action per request: the difference to the last command applied, zero on the first
    one = _cfg(arms=("flat",), frames=6, n_action_steps=1, video=False)
    _, env, _ = _episode(one, SpyEnv(one.camera_res), RowsClient(ramp, 1))
    rates = np.stack(env.velocities)
    assert np.allclose(rates[0], 0.0) and np.allclose(rates[1:, 1], 0.6, atol=1e-4)
    # the same chunks with Z1_BRAIN_FEEDFORWARD=none: the old position-only drive
    off = _cfg(arms=("flat",), frames=16, n_action_steps=8, video=False, feedforward="none")
    alone, env, _ = _episode(off, SpyEnv(off.camera_res), RowsClient(ramp, 8))
    assert env.velocities == [None] * 16 and alone["feedforward"] == "none"
    # summary and tracking say which drive scored the run
    block = el.feedforward_block(cfg, [record])
    assert block["mode"] == "difference" and block["used"] == ["difference"] and abs(block["peak_rad_s"] - 0.6) < 1e-3
    assert el.feedforward_block(off, [alone]) == {**block, "mode": "none", "used": ["none"], "peak_rad_s": None}


def _pd_lag(rate_rad_s: float, feedforward: bool, stiffness=400.0, damping=40.0, inertia=1.0,
            fps=30, substeps=4, frames=40) -> float:
    """Worst |command - joint| of ONE joint on a PD drive (the importer's default
    gains) following a ramp, torque = k (q* - q) + d (v* - v); semi-implicit Euler."""
    dt, q, v, worst = 1.0 / (fps * substeps), 0.0, 0.0, 0.0
    commands = rate_rad_s / fps * np.arange(1, frames + 1)
    rates = el.difference_rates(commands[:, None], fps)[:, 0] if feedforward else np.zeros(frames)
    for i, (target, rate) in enumerate(zip(commands, rates)):
        for _ in range(substeps):
            v += dt * (stiffness * (target - q) + damping * (float(rate) - v)) / inertia
            q += dt * v
        if i >= frames // 2:        # past the start-up transient: the lag the drive settles to
            worst = max(worst, abs(target - q))
    return worst


def test_position_only_lags_a_moving_command_on_a_pd_drive_and_the_feedforward_removes_it():
    """Why the fix: with no velocity target the drive's damping fights the motion
    and the joint trails the command by ~damping/stiffness x rate (0.2 rad at the
    2 rad/s of the expert's initial swing; 0.5-0.64 rad measured in Isaac with
    the arm's real inertia). What is left with the feedforward is the half frame a
    held command leads a moving joint by (rate / fps / 2 = 0.033 rad) — the
    0.035-0.041 rad lead the harvest itself recorded on joint2. A toy joint, not
    the Z1 — the mechanism only."""
    alone, fed = _pd_lag(2.0, False), _pd_lag(2.0, True)
    assert 0.15 < alone < 0.25, alone
    assert fed < 0.05 and fed < 0.3 * alone, (fed, alone)


def test_replay_reports_the_tracking_error_per_joint_against_the_recorded_states():
    dataset, cfg = _harvest(), _replay_cfg()
    sag = (0.05, -0.02, 0.0, 0.0, 0.0, 0.0)
    env = SpyEnv(cfg.camera_res, sag=sag)                  # a scene whose joints sit off their targets
    record, client = _replay_episode(cfg, dataset, env)
    track = record["policy_info"]
    measured = np.stack([np.abs(q - dataset.episodes[0].state[t])
                         for t, q in enumerate(env_states(env, dataset.episodes[0]))])
    assert len(client.joint_errors) == 300
    assert np.allclose(track["tracking_error_max_rad"], measured.max(axis=0), atol=1e-6)
    assert np.allclose(track["tracking_error_mean_rad"], measured.mean(axis=0), atol=1e-6)
    assert 0.04 < track["tracking_error_max_rad"][0] < 0.08 and 0.015 < track["tracking_error_max_rad"][1] < 0.04
    assert track["tracking_error_max_rad"][2] < 1e-6, "joint3 has no sag: its error is its own, not a blend"
    assert track["tracking_error_max_rad_all"] == max(track["tracking_error_max_rad"])
    assert 0 <= track["worst_frame"] < 300
    assert track["command_error_mean_rad"][0] > track["expert_command_error_mean_rad"][0]
    assert record["outcome"] in (loop.SUCCESS, loop.POLICY_FAILURE), "a replay that misses is scored, not hidden"
    # an episode cut short by a blank frame compares only the frames it ran
    cut, _ = _replay_episode(_replay_cfg(inject_blank={0: 20}), dataset, SpyEnv(cfg.camera_res))
    assert cut["outcome"] == loop.HARNESS_FAILURE and cut["policy_info"]["frames_compared"] == 21


def env_states(env, episode):
    """What the fake scene's joints were after each replayed command, recomputed
    independently of the client: the same first-order lag + sag as FakeSim."""
    q, out = np.zeros(7), []
    lower, upper = (np.asarray(x, dtype=np.float32) for x in loop.joint_limits())
    for row in np.clip(episode.action, lower, upper):
        target = row.astype(np.float64).copy()
        target[:6] += np.asarray(env.fake["sag"])
        q = q + env.fake["lag"] * (target - q)
        out.append(q.astype(np.float32))
    return out


def test_replay_run_tracks_success_and_tracking_error():
    with tempfile.TemporaryDirectory() as tmp:
        dataset, cfg = _harvest(), _replay_cfg(tmp, episodes=2)
        env = SpyEnv(cfg.camera_res, sag=(0.03, 0.0, 0.0, 0.0, 0.0, 0.0))
        lines: list[str] = []
        summary = loop.run_brain(env, loop.replay_client(cfg, dataset), cfg, None, log=lines.append,
                                 vram_probe=lambda: None)
        out = Path(tmp)
        assert sorted(p.name for p in (out / "episodes").iterdir()) == ["episode_000_flat.json",
                                                                        "episode_001_flat.json"]
        # the scenes are the dataset's first two episodes, not the eval's seeded draws
        assert [r["episode_seed"] for r in env.reset_with] == [e.randomization["episode_seed"]
                                                               for e in dataset.episodes[:2]]
        assert env.reset_with[0]["episode_seed"] != loop.sample(cfg, 0)["episode_seed"]
        record = json.loads((out / "episodes" / "episode_001_flat.json").read_text())
        assert record["policy_info"]["dataset_episode_index"] == dataset.episodes[1].dataset_index
        assert record["policy"].startswith("replay:") and "z1_fidelity_gaps" not in record["randomization"]
        replay = summary["replay"]
        assert replay["episodes_tracked"] == 2 and replay["expert_success_rate"] == 1.0
        assert replay["joints"] == z1_urdf.joint_names(True)
        per_episode = [json.loads((out / "episodes" / f"episode_00{i}_flat.json").read_text())["policy_info"]
                       for i in (0, 1)]
        assert np.allclose(replay["tracking_error_max_rad"],
                           np.max([e["tracking_error_max_rad"] for e in per_episode], axis=0))
        assert np.allclose(replay["tracking_error_mean_rad"],
                           np.mean([e["tracking_error_mean_rad"] for e in per_episode], axis=0))
        assert 0.02 < replay["tracking_error_max_rad_all"] < 0.06
        assert summary["policy"]["kind"] == "replay" and summary["arms_run"] == ["flat"]
        payload = summary["tracking"]
        metrics = payload["metrics"]
        assert metrics["replay_tracking_error_max_rad"] == round(replay["tracking_error_max_rad_all"], 6)
        assert metrics["replay_tracking_error_mean_rad"] == round(replay["tracking_error_mean_rad_all"], 6)
        for joint in z1_urdf.joint_names(True):
            assert f"replay_tracking_error_max_rad_{joint}" in metrics, joint
            assert f"replay_tracking_error_mean_rad_{joint}" in metrics, joint
        assert metrics["replay_tracking_error_max_rad_joint1"] > metrics["replay_tracking_error_max_rad_joint3"]
        assert f"{loop.METRIC}_flat" in metrics and f"{loop.METRIC}_subgoal" not in metrics
        assert metrics["replay_episodes_tracked"] == 2 and metrics["replay_expert_success_rate"] == 1.0
        assert payload["tags"]["policy_kind"] == "replay" and payload["tags"]["arms"] == "flat"
        assert payload["params"]["replay_dataset"] == REPLAY_ROOT
        assert payload["params"]["drive"] == "position+velocity-difference" and payload["params"]["feedforward"] == "difference"
        assert loop.tracking_payload(_replay_cfg(tmp, feedforward="none"), summary)["params"]["drive"] == "position-only"
        assert summary["feedforward"]["used"] == ["difference"]
        assert all(isinstance(v, (int, float)) for v in metrics.values())
        said: list[str] = []
        assert loop.report(summary, log=said.append)
        assert any("replay tracking error vs recorded observation.state" in x for x in said)
        assert any(x.startswith("BRAIN_TRACKING: ") for x in said)
    # a checkpoint's or the expert's run carries none of it
    plain = loop.summarize(_cfg(arms=("flat",)), [_record(0, "flat", loop.SUCCESS)])
    assert "replay" not in plain and not [k for k in plain["tracking"]["metrics"] if k.startswith("replay_")]
    assert "replay_dataset" not in plain["tracking"]["params"]


def _write_harvest(root: Path, dataset: rp.ReplayDataset, failed=(), fps: int = 30) -> None:
    """`dataset`'s episodes as a LeRobot v3.0 pick-and-place harvest on disk, written
    by the harvest's own writer, with the sidecar the harvest leaves beside it."""
    try:
        import pyarrow  # noqa: F401
        import pandas  # noqa: F401
    except ImportError as exc:
        raise Skip(f"needs pyarrow + pandas, as the harvest's writer does ({exc})") from exc
    from lerobot_writer import LeRobotV3Writer

    features = pt.harvest_features(ppt.TASK_KIND, z1_urdf.joint_names(True), gripper=True)
    writer = LeRobotV3Writer(root=root, fps=fps, robot_type="unitree_z1_sim", features=features,
                             task=pt.TASK_TEXT[ppt.TASK_KIND])
    rows = []
    for episode in dataset.episodes:
        goal = episode.randomization["goal"]["position_m"]
        writer.add_episode({"action": episode.action, "observation.state": episode.state,
                            "observation.velocity": np.zeros_like(episode.state),
                            "observation.environment_state": episode.env_state,
                            **ppt.episode_labels(episode.env_state, goal)},
                           task=episode.randomization["instruction"])
        row = {**episode.randomization, "z1_fidelity_gaps": {"cached": True}}
        if episode.dataset_index in failed:
            row["success"] = False
        rows.append(row)
    writer.finalize()
    (root / rp.SIDECAR).write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_replay_dataset_is_read_from_a_harvest_on_disk_expert_successes_only():
    source = _harvest(3)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "z1_sim_pickplace_v0"
        _write_harvest(root, source, failed={source.episodes[1].dataset_index})
        cfg = _replay_cfg(policy=f"replay:{root}", episodes=2)
        dataset = loop.load_replay(cfg)
        first, third = source.episodes[0], source.episodes[2]
        assert [e.dataset_index for e in dataset.episodes] == [first.dataset_index, third.dataset_index], \
            "the episode the expert missed is skipped"
        assert dataset.total_episodes == 3 and dataset.expert_successes == 2 and not dataset.fake
        for got, want in zip(dataset.episodes, (first, third)):
            assert got.action.shape == (300, 7) and got.action.dtype == np.float32
            assert np.array_equal(got.action, want.action) and np.array_equal(got.state, want.state)
            assert np.array_equal(got.env_state, want.env_state)
            assert got.randomization["episode_seed"] == want.randomization["episode_seed"]
            assert got.randomization["goal"] == want.randomization["goal"] and got.expert_success
            assert "z1_fidelity_gaps" not in got.randomization
        assert dataset.describe()["episodes"] == [first.dataset_index, third.dataset_index]
        assert dataset.describe()["harvest_run_seeds"] == [rp.FAKE_SEED]
        # and it replays: the loaded rows drive the scene to the recorded states
        record, _ = _replay_episode(cfg, dataset, SpyEnv(cfg.camera_res), episode=1)
        assert record["outcome"] == loop.SUCCESS and record["policy_info"]["tracking_error_max_rad_all"] < 1e-6
        assert record["policy_info"]["dataset_episode_index"] == third.dataset_index
        # what cannot be replayed as asked is refused before anything runs
        for over, needle in (({"episodes": 3}, "3 were asked for"), ({"fps": 15}, "30 fps"),
                             ({"frames": 301}, "300 frames")):
            try:
                loop.load_replay(_replay_cfg(policy=f"replay:{root}", **{"episodes": 2, **over}))
            except rp.ReplayError as exc:
                assert needle in str(exc), (needle, str(exc))
            else:
                raise AssertionError(f"{over} was accepted")
        assert issubclass(rp.ReplayError, ValueError), "z1_brain turns it into BRAIN_FAIL, exit 2"
        assert _raises(rp.ReplayError, loop.load_replay, _replay_cfg(policy=f"replay:{tmp}/nowhere"))
        info = json.loads((root / "meta" / "info.json").read_text())
        info["features"]["action"]["shape"] = [6]
        (root / "meta" / "info.json").write_text(json.dumps(info))
        assert _raises(rp.ReplayError, loop.load_replay, cfg), "a 6-joint harvest is not this scene"


def test_replay_chunks_are_padded_at_the_tail_and_never_read_past_the_episode():
    dataset = _harvest()
    client = rp.ReplayClient(dataset, 8, sp.LANGUAGE_KEY)
    client.begin_episode(dataset.randomization(0))
    chunks = [client.get_action({})[0]["joints"] for _ in range(38)]
    assert all(c.shape == (1, 8, 7) and c.dtype == np.float32 for c in chunks)
    assert np.array_equal(chunks[0][0], dataset.episodes[0].action[:8])
    assert np.array_equal(chunks[37][0, :4], dataset.episodes[0].action[296:])
    assert np.array_equal(chunks[37][0, 4:], np.repeat(dataset.episodes[0].action[-1:], 4, axis=0))
    assert _raises(RuntimeError, client.get_action, {}), "past the episode is an error, not a held pose"
    client.begin_episode(dataset.randomization(1))
    assert np.array_equal(client.get_action({})[0]["joints"][0], dataset.episodes[1].action[:8])
    # a run longer than the episode is a harness failure (the policy has no action), never a score
    record, _ = _replay_episode(_replay_cfg(frames=310), dataset, SpyEnv(RES))
    assert record["outcome"] == loop.HARNESS_FAILURE and record["failure_reason"] == loop.POLICY_UNAVAILABLE


def test_replay_dry_run_replays_a_fake_harvest_and_never_reads_the_dataset():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = loop.resolve_config({"Z1_BRAIN_EPISODES": "1", "Z1_BRAIN_OUTPUT": str(Path(tmp) / "real"),
                                   "Z1_BRAIN_POLICY": f"replay:{tmp}/no-such-dataset", "Z1_BRAIN_VIDEO": "0"})
        lines: list[str] = []
        summary = loop.dry_run(cfg, str(Path(tmp) / "fake"), log=lines.append)
        assert not (Path(tmp) / "real").exists() and cfg.label == "replay-no-such-dataset"
        assert summary["dry_run"] and set(summary["fakes"]) == {"scene", "dataset", "policy"}
        assert summary["replay"]["fake"] is True and summary["policy"]["kind"] == "replay"
        assert summary["arms"]["flat"]["success_rate"] == 1.0 and summary["arms_run"] == ["flat"]
        assert summary["replay"]["tracking_error_max_rad_all"] < 1e-6
        assert (Path(tmp) / "fake" / "summary.json").exists()
        assert not (Path(tmp) / "fake" / "frames.json").exists(), "nothing is planned for a replay"
        described: list[str] = []
        loop.describe(cfg, log=described.append)
        assert any("velocity feedforward" in x for x in described) and not any("eval seed" in x for x in described)


# --------------------------------------------------- the Kit side, as text
def test_kit_side_uses_the_shared_scene_and_leaves_the_loop_to_brain_loop():
    source = (HERE / "z1_brain.py").read_text()
    tree = ast.parse(source)

    def called(node):
        return {(c.func.attr if isinstance(c.func, ast.Attribute) else getattr(c.func, "id", ""))
                for c in ast.walk(node) if isinstance(c, ast.Call)}

    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    assert {"create_new_stage", "World", "build_scene", "add_camera", "probe_camera", "SceneEnv",
            "set_gripper_drive", "capture_frames", "run_brain", "report", "sample"} <= called(main)
    assert not [n for n in ast.walk(main) if isinstance(n, (ast.For, ast.While))], \
        "the episode loop lives in brain_loop, not in z1_brain.main"
    assert not [n for n in tree.body if isinstance(n, ast.ClassDef)], "the env is z1_scene.SceneEnv, not a copy"
    # a bad Z1_BRAIN_* value, a missing plans.json or an existing result fails before Kit boots
    boot = source.index("SimulationApp({")
    for early in ("loop.resolve_config()", "loop.load_plans(CFG)", "summary.json", "CFG.frames_path",
                  "loop.load_replay(CFG)"):
        assert source.index(early) < boot, early
    # the replay is a client like the others: no second loop, no drive of its own on the Kit side
    assert "loop.replay_client(cfg, REPLAY)" in source and "ArticulationAction" not in source
    replay_tree = ast.parse((HERE / "replay_policy.py").read_text())
    replay_top = {a.name.split(".")[0] for n in replay_tree.body if isinstance(n, ast.Import) for a in n.names} | \
                 {n.module.split(".")[0] for n in replay_tree.body if isinstance(n, ast.ImportFrom) and n.module}
    assert not replay_top & {"isaacsim", "omni", "pxr", "torch", "pyarrow", "pandas", "brain_loop"}
    for marker in ("BRAIN_OK", "BRAIN_FRAMES_OK", "BRAIN_FAIL"):
        assert marker in source
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | \
               {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not imported & {"unitree_sdk2py", "unitree_arm_interface", "rclpy", "cyclonedds", "serial", "torch"}
    assert "policy_client" in imported and "PolicyClient" in called(tree)
    # brain_loop itself stays importable without Isaac, torch or the wire deps
    loop_tree = ast.parse((HERE / "brain_loop.py").read_text())
    top = {a.name.split(".")[0] for n in loop_tree.body if isinstance(n, ast.Import) for a in n.names} | \
          {n.module.split(".")[0] for n in loop_tree.body if isinstance(n, ast.ImportFrom) and n.module}
    assert not top & {"isaacsim", "omni", "pxr", "torch", "zmq", "msgpack", "policy_client", "transformers"}


def test_image_make_and_wrapper_carry_the_runner():
    dockerfile = (REPO / "isaac" / "Dockerfile").read_text()
    for name in ("brain_loop.py", "z1_brain.py", "pick_place_fake.py", "test_brain_offline.py", "replay_policy.py"):
        assert name in dockerfile, name
    for package in ("pyzmq==", "msgpack==", "msgpack-numpy=="):
        assert package in dockerfile, package
    makefile = (REPO / "Makefile").read_text()
    assert "isaac.brain:" in makefile and "scripts/isaac_brain.sh" in makefile
    assert "test_brain_offline.py" in makefile and "test_isaac_brain_wrapper.py" in makefile
    wrapper = (REPO / "scripts" / "isaac_brain.sh").read_text()
    for needle in ("/opt/brainstack-reasoner:ro", "/opt/brainstack-groot:ro", "plan_frames.py", "groot_serve.sh",
                   "Z1_BRAIN_PHASE=frames", "Z1_BRAIN_PHASE=run", "BRAIN_TRACKING", "replay:",
                   "--feedforward", "Z1_BRAIN_FEEDFORWARD=",
                   "replay_tracking_error_max_rad"):
        assert needle in wrapper, needle
    assert "replay:" in makefile
    assert wrapper.index("== frames") < wrapper.index("== plan") < wrapper.index("== serve") < wrapper.index("== run"), \
        "plan before serve before run"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = skipped = 0
    for fn in tests:
        try:
            fn()
        except Skip as exc:
            skipped += 1
            print(f"  skip  {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  FAIL  {fn.__name__}: {type(exc).__name__}: {exc}")
        else:
            print(f"  ok    {fn.__name__}")
    print(f"\nbrain offline: {failed} failed, {len(tests) - failed - skipped} passed"
          + (f", {skipped} skipped" if skipped else ""))
    sys.exit(1 if failed else 0)
