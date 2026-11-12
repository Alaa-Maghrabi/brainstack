#!/usr/bin/env python3
"""M5 loop: reasoner subgoals issued one at a time to the SERVED GR00T on LIBERO,
against the flat-instruction control on the same tasks and seeds.

Where it sits in the brain:

  System 2  Cosmos-Reason2-2B   start frame + task instruction -> 2..8 subgoals (plan phase)
  System 1  GR00T N1.7 server   {frames, state, CURRENT subgoal} -> 16-step action chunk (run phase)
  env       LIBERO (upstream gr00t.eval.sim.LIBERO.libero_env), execute 8 of every 16

Two phases, so the reasoner is loaded, used and FREED before the policy server
is driven (the two fit on the 5090 together — ~4 + ~6 GiB — but the GPU is shared
and sequencing costs nothing):

  plan  for every (task, episode seed): build the LIBERO env, reset with the
        seed, save the start frame AND the simulator start state, ask the
        reasoner for subgoals through the reasoner/subgoals.py prompt contract,
        judge the reply with its checks, write <output>/plans.json
        (+ frames/*.png, frames/*.state.npz). Reasoner VRAM peak measured.
  run   connect to the policy server (groot/policy_client.py, no torch), then for
        every (task, seed) run BOTH modes from the same RESTORED start state:
          flat     the task instruction for the whole episode (the control)
          subgoal  the planned subgoals, one at a time, switched on a FIXED
                   step budget (below; no learned success detector)
        One JSON per episode under <output>/episodes/, then <output>/summary.json.

Switching rule (SubgoalSchedule): budget = the largest multiple of n_action_steps
that is <= max_episode_steps / n_subgoals, never below one chunk; subgoal i is
the instruction for steps [i*budget, (i+1)*budget) and the LAST subgoal keeps the
remainder of the episode. `--steps-per-subgoal` overrides the budget. A switch
therefore always lands on a chunk boundary (the instruction is read once per
get_action). An episode ends at success or at max_episode_steps, as the eval.

Seeds and the start state: episode e of task t resets with seed + 1000*t + e, but
the seed alone is NOT a reproducible start. LIBERO's reset re-samples object and
fixture placements, and for libero_spatial task 4 (top drawer) two resets with
the same seed give different scenes (measured: 5 of 10 episodes of the first GPU
run started off the planned frame). So the plan phase saves, per (task, seed),
the flattened MuJoCo state (time, qpos, qvel) AND model.body_pos/body_quat —
LIBERO places fixtures (cabinet, stove) by writing the model's body poses, which
the MuJoCo state does not contain; restoring qpos alone does not reproduce the
frame. Restore rule (run_episode, BOTH modes): env.reset(seed) -> write the saved
body poses -> set_init_state(saved state) -> re-render the observation -> hash
the frame and compare it with the planned frame's sha256. Every episode JSON
carries start_state_restored, start_frame_sha256, planned_frame_sha256 and
start_frame_match; summary.json counts the episodes that did not start on the
planned frame (start_frame_mismatches, with their keys) and repeats both rates
over the pairs that did (matched_start). A mismatch is never scored silently. A
plans.json whose plans carry no saved state (written before this rule) is refused.

Induced failure, success judge and re-plan (M5 criterion 3) are NOT in this
file: reasoner/recover_libero.py (`make reasoner.recover`) runs its arms through
this file's run_episode — `feed=` replaces the instruction feed with one whose
plan can be replaced mid-episode, `hooks=` is called at the start, before each
policy request, on each action, after each env step and at the end (the failure
injector, the judge, the re-plan) — and through run_cli/build_parser, plan_phase
and the start-state restore unchanged. With neither argument run_episode is the
loop described above, step for step.

Which image: this runs in brainstack-groot (it has LIBERO, the ZMQ client deps
and transformers 4.57.3, which imports the Qwen3-VL classes the planner needs),
with the reasoner/ tree mounted at /opt/brainstack-reasoner. See reasoner/README.md.

Usage (scripts/reasoner_loop.sh drives it; direct, inside brainstack-groot):
    python loop_libero.py --output /checkpoints/reasoner/loop/<run> --phase plan [--require-device cuda]
    python loop_libero.py --output /checkpoints/reasoner/loop/<run> --phase run --host 127.0.0.1 --port 8604
    python loop_libero.py --output X --dry-run            # resolved config, no torch/gym/zmq (host ok)
Exit 0 ok · 1 failed · 2 preconditions (missing plans/weights/assets, server never up).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import subgoal_plan as sp  # noqa: E402
# The switching rule, the plan lookup and the planner are shared with the Isaac
# loop (isaac/brain_loop.py): they live in subgoal_plan.py, re-exported here.
from subgoal_plan import (CAPTION_H, DEFAULT_REASONER_MODEL, LANGUAGE_KEY, MODEL_REVISION,  # noqa: E402,F401
                          Planner, SubgoalSchedule, plan_subgoals, receipt_revision, subgoal_budget)

# groot/ pieces (policy_client, groot_common) live here inside brainstack-groot.
GROOT_DIR = os.environ.get("BRAINSTACK_GROOT_DIR", "/opt/brainstack")

MODES = sp.ARMS
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90")
# Same per-suite budgets as groot/eval_libero.py (OpenVLA's LIBERO eval numbers).
DEFAULT_MAX_STEPS = {"libero_spatial": 300, "libero_object": 300, "libero_goal": 300,
                     "libero_10": 520, "libero_90": 400}
EXIT_PRECONDITION = 2


# --------------------------------------------------------------------------- #
# pure logic — unit-tested on the host by reasoner/test_loop_offline.py
# --------------------------------------------------------------------------- #
def episode_seed(base_seed: int, task_id: int, episode: int) -> int:
    return int(base_seed) + 1000 * int(task_id) + int(episode)


def plan_key(task_id: int, seed: int) -> str:
    return f"task{int(task_id):02d}_seed{int(seed)}"


def frame_sha256(frame) -> str:
    import numpy as np

    a = np.ascontiguousarray(np.asarray(frame, dtype=np.uint8))
    return hashlib.sha256(a.tobytes()).hexdigest()


START_STATE_FIELDS = ("sim_state", "body_pos", "body_quat")


def _sim_env(env):
    """(LiberoEnv, its OffScreenRenderEnv) behind whatever gym wrappers gym.make added."""
    lib = getattr(env, "unwrapped", env)
    inner = getattr(lib, "_env", None)
    if inner is None or not hasattr(inner, "set_init_state") or not hasattr(lib, "_process_observation"):
        raise RuntimeError(f"{type(lib).__name__} exposes no simulator to save/restore a start state "
                           "(needs ._env.set_init_state and ._process_observation, as upstream LiberoEnv)")
    return lib, inner


def capture_start_state(env) -> dict:
    """What a restore needs to rebuild the scene the env is in right now.

    sim_state = flattened MuJoCo state (time, qpos, qvel); body_pos/body_quat =
    the model's body poses, because LIBERO positions fixtures by editing the
    model, not qpos — without them a restored task-4 scene has its cabinet
    somewhere else.
    """
    import numpy as np

    _lib, inner = _sim_env(env)
    model = inner.sim.model
    return {"sim_state": np.array(inner.get_sim_state(), dtype=np.float64),
            "body_pos": np.array(model.body_pos, dtype=np.float64),
            "body_quat": np.array(model.body_quat, dtype=np.float64)}


def restore_start_state(env, state: dict):
    """Put the (already reset) env into a captured start state; returns the re-rendered (obs, info)."""
    import numpy as np

    lib, inner = _sim_env(env)
    model = inner.sim.model
    sim_state = np.asarray(state["sim_state"], dtype=np.float64)
    current = np.asarray(inner.get_sim_state())
    if sim_state.shape != current.shape:
        raise RuntimeError(f"saved sim_state has shape {sim_state.shape}, this env's is {current.shape} — "
                           "the plan was made for another task or LIBERO build")
    for name in ("body_pos", "body_quat"):
        saved, target = np.asarray(state[name], dtype=np.float64), getattr(model, name)
        if saved.shape != np.asarray(target).shape:
            raise RuntimeError(f"saved {name} has shape {saved.shape}, this env's is {np.asarray(target).shape} — "
                               "the plan was made for another task or LIBERO build")
        target[:] = saved
    raw = inner.set_init_state(sim_state)  # set_state + forward + observables, LIBERO's own benchmark path
    return lib._process_observation(raw), {"success": bool(inner.check_success())}


def start_state_sha256(state: dict) -> str:
    import numpy as np

    h = hashlib.sha256()
    for name in START_STATE_FIELDS:
        a = np.ascontiguousarray(np.asarray(state[name], dtype=np.float64))
        h.update(f"{name}{a.shape}".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def save_start_state(path: str, state: dict) -> str:
    """Write the sidecar .npz next to the start-frame PNG; returns the state's sha256."""
    import numpy as np

    with open(path, "wb") as fh:
        np.savez(fh, **{k: np.asarray(state[k], dtype=np.float64) for k in START_STATE_FIELDS})
    return start_state_sha256(state)


def load_start_state(plan: dict | None, plans_dir: str | None = None) -> dict | None:
    """The saved start state of a plan entry, or None when the plan records none.

    Looks at the recorded path, then at <plans_dir>/frames/<name> (a run dir that
    was moved or is mounted elsewhere). A recorded state that is missing, or
    whose sha256 is not the recorded one, raises: a start that cannot be
    restored must not be replaced by a seed-only reset behind the caller's back.
    """
    import numpy as np

    if not plan or not plan.get("start_state"):
        return None
    recorded = plan["start_state"]
    candidates = [recorded]
    if plans_dir:
        candidates.append(os.path.join(plans_dir, "frames", os.path.basename(recorded)))
    path = next((c for c in candidates if os.path.isfile(c)), None)
    if path is None:
        raise FileNotFoundError(f"saved start state not found (tried {candidates})")
    with np.load(path) as z:
        missing = [k for k in START_STATE_FIELDS if k not in z.files]
        if missing:
            raise ValueError(f"{path}: missing arrays {missing}")
        state = {k: np.array(z[k], dtype=np.float64) for k in START_STATE_FIELDS}
    want = plan.get("start_state_sha256")
    got = start_state_sha256(state)
    if want and want != got:
        raise ValueError(f"{path}: sha256 {got[:12]} is not the planned {want[:12]}")
    return state


def build_observation(flat_obs: dict, instruction: str, *, video_keys: list[str], state_keys: list[str],
                      language_key: str = LANGUAGE_KEY) -> dict:
    """LiberoEnv's flat obs ('video.image', 'state.x', ...) -> the server's batched (B=1, T=1) observation.

    Shapes and checks are subgoal_plan.batched_observation's (shared with the Isaac loop).
    """
    return sp.batched_observation({k: flat_obs[f"video.{k}"] for k in video_keys},
                                  {k: flat_obs[f"state.{k}"] for k in state_keys},
                                  instruction, language_key=language_key)


def env_action(action: dict, step_in_chunk: int, action_keys: list[str]) -> dict:
    """Row `step_in_chunk` of the server's {key: (1, horizon, D)} reply as LiberoEnv's {'action.key': (D,)}."""
    import numpy as np

    out = {}
    for k in action_keys:
        a = np.asarray(action[k], dtype=np.float32)
        if a.ndim != 3 or a.shape[0] != 1:
            raise ValueError(f"action {k!r}: expected (1, horizon, D), got {a.shape}")
        if step_in_chunk >= a.shape[1]:
            raise IndexError(f"action {k!r}: step {step_in_chunk} beyond horizon {a.shape[1]}")
        out[f"action.{k}"] = a[0, step_in_chunk]
    return out


# --------------------------------------------------------------------------- #
# Episode video. Encoder = PyAV (already in brainstack-groot; the lerobot eval
# wrapper uses it too), caption = PIL (already used by the plan phase). No new
# dependency. One frame per env step: the observation the policy acted on.
VIDEO_FPS = 20


def video_name(task_id: int, seed: int, mode: str) -> str:
    return f"task{int(task_id):02d}_seed{int(seed)}_{mode}.mp4"


def video_path(video_dir: str, task_id: int, seed: int, mode: str) -> str:
    return os.path.join(video_dir, video_name(task_id, seed, mode))


def compose_frame(obs: dict, caption: list[str]):
    """agentview | wrist (when the obs has it) over a caption strip -> (H, W, 3) uint8, even sides."""
    import numpy as np

    views = [np.asarray(obs["video.image"], dtype=np.uint8)]
    if "video.wrist_image" in obs:
        views.append(np.asarray(obs["video.wrist_image"], dtype=np.uint8))
    h = views[0].shape[0]
    views = [v for v in views if v.shape[0] == h]
    return sp.with_caption(np.concatenate(views, axis=1), caption)


class EpisodeVideo:
    """Streams composed frames into one mp4 (opened on the first frame, so an episode that
    succeeds at step 0 leaves no file). `n_frames` is what the record reports."""

    def __init__(self, path: str, fps: int = VIDEO_FPS) -> None:
        self.path, self.fps, self.n_frames = path, fps, 0
        self._container = self._stream = None

    def add(self, obs: dict, caption: list[str]) -> None:
        import av

        frame = compose_frame(obs, caption)
        if self._container is None:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            self._container = av.open(self.path, "w")
            try:
                self._stream = self._container.add_stream("libx264", rate=self.fps)
            except Exception:  # noqa: BLE001 - a PyAV build without libx264
                self._stream = self._container.add_stream("mpeg4", rate=self.fps)
            self._stream.width, self._stream.height = frame.shape[1], frame.shape[0]
            self._stream.pix_fmt = "yuv420p"
        vf = av.VideoFrame.from_ndarray(frame, format="rgb24")
        for packet in self._stream.encode(vf):
            self._container.mux(packet)
        self.n_frames += 1

    def close(self) -> None:
        if self._container is not None:
            for packet in self._stream.encode():
                self._container.mux(packet)
            self._container.close()
            self._container = None


_caption = sp.caption_lines


def run_episode(env, client, *, mode: str, instruction: str, subgoals: list[str] | None, seed: int,
                max_steps: int, n_action_steps: int, action_keys: list[str], state_keys: list[str],
                video_keys: list[str], language_key: str = LANGUAGE_KEY, action_horizon: int | None = None,
                steps_per_subgoal: int | None = None, start_state: dict | None = None,
                planned_frame_sha256: str | None = None, recorder=None, feed=None, hooks=None) -> dict:
    """One closed-loop episode. `env` is a LiberoEnv-like gym env (flat obs, info['success']);
    `client` has get_action(observation) -> (action, info) and reset(). Duck-typed for the test.

    `start_state` (capture_start_state, saved by the plan phase) is restored after
    the seeded reset and the observation re-rendered, so the episode starts from
    the planned scene whatever the reset sampled. `planned_frame_sha256` is what
    the start frame must hash to; the record's `start_frame_match` says whether it
    did (False too when there was nothing to compare against). A mismatched
    episode is still run and recorded — the caller counts it, it is not dropped.

    `recorder` (EpisodeVideo-like: add(obs, caption_lines)) gets one frame per env
    step, taken just before the step — so its frame count equals `steps`. In the
    subgoal arm the caption carries the active subgoal and the step counter.

    `feed` replaces the arm's InstructionFeed (same at/caption/record interface) —
    the recovery loop passes one whose plan can be replaced mid-episode. `hooks`
    is how that loop gets into this one stepping loop instead of copying it
    (reasoner/recover_libero.py, all methods required):
      start(env, obs)               after the reset/restore
      before_chunk(env, step, obs)  before each policy request (the judge, the re-plan)
      action(step, env_action)      -> the action to execute (a forced-open gripper)
      after_step(env, step, obs)    after each non-final env step -> a re-rendered obs
                                    or None (the failure injector)
      finish(env, step, obs, success) -> dict merged into the record
    """
    if feed is None:
        feed = sp.InstructionFeed(mode, instruction, subgoals, max_steps, n_action_steps, steps_per_subgoal)

    t_start = time.perf_counter()
    obs, info = env.reset(seed=seed)
    if start_state is not None:
        obs, info = restore_start_state(env, start_state)
    try:
        client.reset()
    except Exception as exc:  # noqa: BLE001 — a reset failure is not an episode failure
        print(f"  warn: policy reset failed: {exc}", file=sys.stderr)
    start_sha = frame_sha256(obs["video.image"])
    if hooks is not None:
        hooks.start(env, obs)
    success = bool(info.get("success", False)) if isinstance(info, dict) else False
    success_step = 0 if success else None
    step = 0
    latencies: list[float] = []
    server_latencies: list[float] = []
    t_loop = time.perf_counter()
    terminated_early = False
    while step < max_steps and not success:
        if hooks is not None:
            hooks.before_chunk(env, step, obs)
        idx, text = feed.at(step)
        observation = build_observation(obs, text, video_keys=video_keys, state_keys=state_keys,
                                        language_key=language_key)
        t0 = time.perf_counter()
        action, _meta = client.get_action(observation)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        if isinstance(_meta, dict) and "server_latency_ms" in _meta:
            server_latencies.append(float(_meta["server_latency_ms"]))
        if action_horizon is not None:
            import numpy as np

            got = int(np.asarray(action[action_keys[0]]).shape[1])
            if got != action_horizon:
                raise RuntimeError(f"server chunk horizon {got} != expected {action_horizon}")
        for t in range(n_action_steps):
            if step >= max_steps:
                break
            if recorder is not None:
                recorder.add(obs, feed.caption(idx, text, step + 1))
            act = env_action(action, t, action_keys)
            if hooks is not None:
                act = hooks.action(step, act)
            obs, _reward, done, truncated, info = env.step(act)
            step += 1
            if info.get("success", False):
                success, success_step = True, step
                break
            if done or truncated:
                terminated_early = True
                break
            if hooks is not None:
                changed = hooks.after_step(env, step, obs)
                if changed is not None:
                    obs = changed
        if terminated_early:
            break
    loop_s = time.perf_counter() - t_loop
    extra = hooks.finish(env, step, obs, bool(success)) if hooks is not None else {}
    return {
        **feed.record(),
        **extra,
        "seed": int(seed),
        "success": bool(success),
        "success_step": success_step,
        "steps": int(step),
        "max_steps": int(max_steps),
        "n_action_steps": int(n_action_steps),
        "chunk_requests": len(latencies),
        "policy_latency_ms": round(statistics.median(latencies), 2) if latencies else None,
        # Every chunk, for the edge block's p50/p99 (client end-to-end / inside the server);
        # loop_s is the closed loop alone (first request to last step), the control_hz base.
        "policy_latencies_ms": [round(x, 2) for x in latencies],
        "server_latencies_ms": [round(x, 2) for x in server_latencies],
        "loop_s": round(loop_s, 3),
        "terminated_early": terminated_early,
        "start_state_restored": start_state is not None,
        "start_frame_sha256": start_sha,
        "planned_frame_sha256": planned_frame_sha256,
        "start_frame_match": planned_frame_sha256 is not None and planned_frame_sha256 == start_sha,
        "wall_s": round(time.perf_counter() - t_start, 2),
    }


def summarize(episodes: list[dict], plans: dict | None = None) -> dict:
    """Rates per mode, the paired comparison, subgoal statistics, reasoner latency — from the episode records."""
    by_mode = {m: [e for e in episodes if e["mode"] == m] for m in MODES}

    def rate(rows):
        return (sum(1 for e in rows if e["success"]) / len(rows)) if rows else None

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return round(statistics.fmean(xs), 3) if xs else None

    pairs = {}
    for e in episodes:
        pairs.setdefault((e.get("task_id"), e["seed"]), {})[e["mode"]] = e
    complete = [p for p in pairs.values() if all(m in p for m in MODES)]
    wins = sum(1 for p in complete if p["subgoal"]["success"] and not p["flat"]["success"])
    losses = sum(1 for p in complete if p["flat"]["success"] and not p["subgoal"]["success"])
    same_start = sum(1 for p in complete
                     if p["flat"]["start_frame_sha256"] == p["subgoal"]["start_frame_sha256"])
    # An episode whose start frame is not known to equal the planned one (restore
    # failed to reproduce it, no saved state, no plan) is a mismatch: counted and
    # named here, and left out of the `matched_start` rates below.
    mismatched = [e for e in episodes if not e.get("start_frame_match")]
    matched_pairs = [p for p in complete if all(p[m].get("start_frame_match") for m in MODES)]
    sub = by_mode["subgoal"]
    planned = [e for e in sub if not e.get("fallback_flat")]
    per_task: dict[int, dict] = {}
    for e in episodes:
        row = per_task.setdefault(e.get("task_id"), {"task_id": e.get("task_id"), "task_name": e.get("task_name"),
                                                     "instruction": e.get("instruction")})
        row.setdefault(f"n_{e['mode']}", 0)
        row.setdefault(f"success_{e['mode']}", 0)
        row[f"n_{e['mode']}"] += 1
        row[f"success_{e['mode']}"] += int(e["success"])
    plan_rows = list((plans or {}).get("plans", {}).values())
    out = {
        "episodes": len(episodes),
        "episodes_flat": len(by_mode["flat"]),
        "episodes_subgoal": len(sub),
        "libero_success_rate_flat": rate(by_mode["flat"]),
        "libero_success_rate_subgoal": rate(sub),
        "n_success_flat": sum(1 for e in by_mode["flat"] if e["success"]),
        "n_success_subgoal": sum(1 for e in sub if e["success"]),
        "mean_subgoal_count": mean([e["n_subgoals"] for e in planned]),
        "mean_subgoals_issued": mean([e["subgoals_issued"] for e in planned]),
        "plan_failures": sum(1 for e in sub if e.get("fallback_flat")),
        "mean_steps_flat": mean([e["steps"] for e in by_mode["flat"]]),
        "mean_steps_subgoal": mean([e["steps"] for e in sub]),
        "policy_latency_ms": mean([e["policy_latency_ms"] for e in episodes]),
        "reasoner_latency_ms": mean([p.get("latency_ms") for p in plan_rows]),
        "paired": {"complete_pairs": len(complete), "subgoal_wins": wins, "flat_wins": losses,
                   "same_start_frame": same_start},
        "start_frame_matches_plan": sum(1 for e in sub if e.get("start_frame_match")),
        "start_state_restored": sum(1 for e in episodes if e.get("start_state_restored")),
        "start_frame_mismatches": len(mismatched),
        "start_frame_mismatches_flat": sum(1 for e in mismatched if e["mode"] == "flat"),
        "start_frame_mismatches_subgoal": sum(1 for e in mismatched if e["mode"] == "subgoal"),
        "start_frame_mismatch_episodes": [
            f"{e.get('plan_key') or plan_key(e.get('task_id') or 0, e['seed'])}_{e['mode']}" for e in mismatched],
        "matched_start": {
            "note": "pairs whose flat AND subgoal episodes both started on the planned frame",
            "pairs": len(matched_pairs),
            "n_success_flat": sum(1 for p in matched_pairs if p["flat"]["success"]),
            "n_success_subgoal": sum(1 for p in matched_pairs if p["subgoal"]["success"]),
            "libero_success_rate_flat": rate([p["flat"] for p in matched_pairs]),
            "libero_success_rate_subgoal": rate([p["subgoal"] for p in matched_pairs]),
        },
        "per_task": [per_task[k] for k in sorted(per_task, key=lambda x: (x is None, x))],
    }
    return out


# --------------------------------------------------------------------------- #
# LIBERO env + the two phases (in-image)
# --------------------------------------------------------------------------- #
def edge_summary(records: list[dict], info: dict, info_after: dict, plans_doc: dict | None,
                 warmup: int = 1) -> dict:
    """The run's `edge` block (groot/edge_recorder.py): p50/p99 per action chunk — client
    end-to-end and inside the server — control_hz over the closed loops, the POLICY server's
    peak VRAM and power, tagged with the server's device and latency_kind=measured.

    Under --edge-budget `fits_jetson_budget` is true only if BOTH capped processes fit: the
    policy server and, when the plans were made under the cap, the reasoner. Each was capped
    on its own (12.5/32 per process) — this says nothing about the two resident together.
    """
    er = sp.edge_module("edge_recorder")
    client_rec, server_rec = er.LatencyRecorder(warmup), er.LatencyRecorder(warmup)
    for r in records:
        client_rec.extend(r.get("policy_latencies_ms") or [])
        server_rec.extend(r.get("server_latencies_ms") or [])
        client_rec.span(int(r.get("steps") or 0), float(r.get("loop_s") or 0.0))
    vram = info_after.get("vram") or info.get("vram") or {}
    budget = dict(info_after.get("edge_budget") or info.get("edge_budget") or {"enabled": False,
                                                                              "fits_jetson_budget": None})
    reasoner_budget = ((plans_doc or {}).get("reasoner") or {}).get("edge_budget") or {}
    if budget.get("enabled"):
        budget["reasoner"] = reasoner_budget or {"enabled": False, "fits_jetson_budget": None}
        if reasoner_budget.get("enabled") and reasoner_budget.get("fits_jetson_budget") is False:
            budget["fits_jetson_budget"] = False
    return er.edge_block(
        device=info_after.get("device_label") or info.get("device_label") or "unknown",
        client=client_rec.summary(), server=server_rec.summary(),
        vram_peak_gib=vram.get("peak_allocated_gib") if vram.get("measured") else None,
        power=info_after.get("power"), budget=budget,
        note="control_hz = env steps / closed-loop seconds (policy round trips + sim stepping + rendering "
             "+ video), all arms pooled; vram_peak_gib and power are the policy server's; the cap is per "
             "process")


def load_suite(task_suite: str):
    import gymnasium as gym

    gym.logger.min_level = 40  # register_libero_envs re-registers; silence the overwrite warnings
    from libero.libero import benchmark
    from gr00t.eval.sim.LIBERO.libero_env import register_libero_envs

    register_libero_envs()
    return benchmark.get_benchmark_dict()[task_suite]()


def make_env(task):
    import gymnasium as gym

    return gym.make(f"libero_sim/{task.name}")


def plan_phase(args, suite, task_ids: list[int], out_dir: str) -> dict:
    import numpy as np
    from PIL import Image

    frames_dir = os.path.join(out_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    # 1. start frames + simulator start states, one seeded reset per episode, env built once per task
    entries = []
    t0 = time.perf_counter()
    for task_id in task_ids:
        task = suite.get_task(task_id)
        env = make_env(task)
        try:
            for ep in range(args.episodes):
                seed = episode_seed(args.seed, task_id, ep)
                obs, _ = env.reset(seed=seed)
                frame = np.asarray(obs["video.image"], dtype=np.uint8)
                key = plan_key(task_id, seed)
                path = os.path.join(frames_dir, f"{key}.png")
                Image.fromarray(frame).save(path)
                # The seed alone does not bring this scene back (task 4): save what does.
                state = capture_start_state(env)
                state_path = os.path.join(frames_dir, f"{key}.state.npz")
                state_sha = save_start_state(state_path, state)
                entries.append({"key": key, "task_id": task_id, "task_name": task.name, "instruction": task.language,
                                "episode": ep, "seed": seed, "start_frame": path,
                                "start_frame_sha256": frame_sha256(frame), "frame_size": list(frame.shape[:2]),
                                "frame_std": round(float(frame.std()), 2),
                                "start_state": state_path, "start_state_sha256": state_sha,
                                "start_state_size": int(state["sim_state"].size),
                                "start_state_bodies": int(state["body_pos"].shape[0])})
        finally:
            env.close()
        print(f"  frames: task {task_id:2d} x{args.episodes}  {task.language}", flush=True)
    frames_s = round(time.perf_counter() - t0, 1)

    # 2. the reasoner, loaded once, then freed (subgoal_plan: the Isaac loop plans the same way)
    edge_record = os.path.join(out_dir, "edge_budget_reasoner.json")
    planner = sp.load_planner(args.reasoner_model, args.device, args.max_new_tokens, args.require_device,
                              EXIT_PRECONDITION, edge_budget=args.edge_budget, edge_record=edge_record)
    try:
        plans = sp.plan_entries(planner, entries, log=lambda line: print(line, flush=True))
    except Exception as exc:  # noqa: BLE001
        record = sp.planner_oom(planner, exc)
        if record is None:
            raise
        raise SystemExit(sp.edge_does_not_fit(record, edge_record))
    reasoner = planner.describe()
    reasoner.update({"vram": planner.close(), "image": "brainstack-groot (see README)"})
    doc = sp.plans_document(
        plans, reasoner,
        task_suite=args.task_suite, task_ids=task_ids, episodes_per_task=args.episodes, seed=args.seed,
        seed_rule="seed + 1000*task_id + episode",
        start_state_rule="frames/<key>.state.npz = MuJoCo sim state + model body_pos/body_quat after the seeded "
                         "reset; the run phase restores it for both modes and checks the frame sha256",
        frames_seconds=frames_s)
    sp.write_plans(os.path.join(out_dir, "plans.json"), doc)
    print("PLAN_OK")
    return doc


def run_phase(args, suite, task_ids: list[int], plans_doc: dict, out_dir: str,
              plans_dir: str | None = None) -> dict:
    sys.path.insert(0, GROOT_DIR)
    try:
        import policy_client as pc
    except ImportError as exc:
        print(f"BLOCKED: cannot import groot/policy_client.py from {GROOT_DIR} ({exc}) — run inside brainstack-groot",
              file=sys.stderr)
        raise SystemExit(EXIT_PRECONDITION)

    modes = [m for m in args.modes.split(",") if m]
    bad = [m for m in modes if m not in MODES]
    if bad:
        print(f"--modes: unknown {bad}; choose from {MODES}", file=sys.stderr)
        raise SystemExit(EXIT_PRECONDITION)
    max_steps = args.max_episode_steps or DEFAULT_MAX_STEPS[args.task_suite]
    episodes_dir = os.path.join(out_dir, "episodes")
    os.makedirs(episodes_dir, exist_ok=True)
    plans = plans_doc.get("plans", {})
    plans_dir = plans_dir or out_dir
    stateless = sorted(k for k, p in plans.items() if not p.get("start_state"))
    if stateless:
        print(f"REFUSED: {len(stateless)}/{len(plans)} plans carry no saved start state (e.g. {stateless[0]}) — "
              "this plans.json predates the restore rule and a seed-only reset is not reproducible; "
              "re-run --phase plan (with --overwrite)", file=sys.stderr)
        raise SystemExit(EXIT_PRECONDITION)
    video_dir = resolve_video_dir(args, out_dir)
    if video_dir:
        os.makedirs(video_dir, exist_ok=True)
    t_start = time.time()

    with pc.PolicyClient(args.host, args.port, args.timeout_ms) as client:
        print(f"waiting for tcp://{args.host}:{args.port} (up to {args.ready_timeout:.0f}s) ...", flush=True)
        try:
            waited = client.wait_ready(args.ready_timeout)
        except pc.PolicyClientError as exc:
            print(f"LOOP_FAILED: {exc}", file=sys.stderr)
            raise SystemExit(EXIT_PRECONDITION)
        info = client.info()
        if args.edge_budget and not (info.get("edge_budget") or {}).get("enabled"):
            print("REFUSED: --edge-budget, but the policy server was not started with --edge-budget "
                  "(the memory cap lives in the process that holds the model)", file=sys.stderr)
            raise SystemExit(EXIT_PRECONDITION)
        modality = info["modality"]
        action_keys, state_keys, video_keys = modality["action"], modality["state"], modality["video"]
        language_key = modality["language"][0] if modality.get("language") else LANGUAGE_KEY
        horizon = int(info["action_horizon"])
        if args.n_action_steps > horizon:
            print(f"--n-action-steps {args.n_action_steps} > server action_horizon {horizon}", file=sys.stderr)
            raise SystemExit(EXIT_PRECONDITION)
        print(f"server: {info.get('policy')} ({info.get('embodiment_tag')}), action_horizon {horizon}, "
              f"execute {args.n_action_steps}, answered after {waited:.1f}s")
        print(f"env: {args.task_suite}, {len(task_ids)} tasks x {args.episodes} episodes x {modes}, "
              f"max {max_steps} steps, MUJOCO_GL={os.environ.get('MUJOCO_GL', 'egl')}, seed {args.seed}")

        records = []
        for task_id in task_ids:
            task = suite.get_task(task_id)
            env = make_env(task)
            t_task = time.perf_counter()
            try:
                for ep in range(args.episodes):
                    seed = episode_seed(args.seed, task_id, ep)
                    plan = plans.get(plan_key(task_id, seed))
                    subs = plan_subgoals(plan)
                    try:
                        start_state = load_start_state(plan, plans_dir)
                    except (OSError, ValueError) as exc:
                        print(f"LOOP_FAILED: task {task_id} seed {seed}: start state: {exc}", file=sys.stderr)
                        raise SystemExit(1)
                    planned_sha = (plan or {}).get("start_frame_sha256")
                    for mode in modes:
                        recorder = EpisodeVideo(video_path(video_dir, task_id, seed, mode)) if video_dir else None
                        try:
                            rec = run_episode(env, client, mode=mode, instruction=task.language,
                                              subgoals=subs if mode == "subgoal" else None, seed=seed,
                                              max_steps=max_steps, n_action_steps=args.n_action_steps,
                                              action_keys=action_keys, state_keys=state_keys, video_keys=video_keys,
                                              language_key=language_key, action_horizon=horizon,
                                              steps_per_subgoal=args.steps_per_subgoal,
                                              start_state=start_state, planned_frame_sha256=planned_sha,
                                              recorder=recorder)
                        except (pc.PolicyClientError, pc.PolicyServerError) as exc:
                            budget = (client.info().get("edge_budget") or {}) if isinstance(
                                exc, pc.PolicyServerError) else {}
                            if budget.get("enabled") and budget.get("fits_jetson_budget") is False:
                                budget["device_label"] = info.get("device_label")
                                raise SystemExit(sp.edge_does_not_fit(
                                    budget, os.path.join(out_dir, "edge_budget_policy.json"), "policy server"))
                            print(f"LOOP_FAILED: task {task_id} seed {seed} {mode}: {exc}", file=sys.stderr)
                            raise SystemExit(1)
                        finally:
                            if recorder is not None:
                                recorder.close()
                        rec["video"] = (os.path.relpath(recorder.path, out_dir)
                                        if recorder is not None and recorder.n_frames else None)
                        rec["video_frames"] = recorder.n_frames if recorder is not None else None
                        rec.update({"task_id": task_id, "task_name": task.name, "task_suite": args.task_suite,
                                    "episode": ep, "plan_key": plan_key(task_id, seed),
                                    "plan_valid": bool(plan and plan.get("valid")),
                                    "plan_checks": (plan or {}).get("checks"),
                                    "reasoner_latency_ms": (plan or {}).get("latency_ms"),
                                    "policy": info.get("policy"), "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
                        with open(os.path.join(episodes_dir, f"{rec['plan_key']}_{mode}.json"), "w") as fh:
                            json.dump(rec, fh, indent=2)
                            fh.write("\n")
                        records.append(rec)
                        tag = "ok " if rec["success"] else "-- "
                        extra = f", {rec['subgoals_issued']}/{rec['n_subgoals']} subgoals" if mode == "subgoal" else ""
                        if rec.get("fallback_flat"):
                            extra = ", NO VALID PLAN -> flat"
                        print(f"  {tag} task {task_id:2d} seed {seed} {mode:7s} {rec['steps']:3d} steps{extra}"
                              + ("" if rec["start_frame_match"] else "  [START FRAME != PLANNED]"),
                              flush=True)
            finally:
                env.close()
            done = [r for r in records if r["task_id"] == task_id]
            print(f"  task {task_id:2d}: flat {sum(r['success'] for r in done if r['mode'] == 'flat')}/"
                  f"{sum(1 for r in done if r['mode'] == 'flat')}  subgoal "
                  f"{sum(r['success'] for r in done if r['mode'] == 'subgoal')}/"
                  f"{sum(1 for r in done if r['mode'] == 'subgoal')}  {time.perf_counter() - t_task:.0f}s  {task.language}",
                  flush=True)
        info_after = client.info()

    summary = summarize(records, plans_doc)
    summary["edge"] = edge_summary(records, info, info_after, plans_doc, warmup=args.edge_warmup)
    summary["fits_jetson_budget"] = summary["edge"]["fits_jetson_budget"]
    policy_vram = info_after.get("vram") or info.get("vram") or {"measured": False}
    reasoner_vram = (plans_doc.get("reasoner") or {}).get("vram") or {"measured": False}
    peaks = [v["peak_allocated_gib"] for v in (policy_vram, reasoner_vram) if v.get("measured")]
    summary.update({
        "task_suite": args.task_suite, "task_ids": task_ids, "episodes_per_task": args.episodes, "modes": modes,
        "seed": args.seed, "max_episode_steps": max_steps, "n_action_steps": args.n_action_steps,
        "steps_per_subgoal_override": args.steps_per_subgoal, "action_horizon": horizon,
        "policy": info.get("policy"), "embodiment_tag": info.get("embodiment_tag"), "host": args.host, "port": args.port,
        "server_requests_served": info_after.get("requests_served"), "ready_wait_s": round(waited, 1),
        "mujoco_gl": os.environ.get("MUJOCO_GL", "egl"), "video_dir": video_dir,
        "reasoner": plans_doc.get("reasoner"), "plans_json": os.path.join(out_dir, "plans.json"),
        "plans_valid": plans_doc.get("n_valid"), "plans_total": plans_doc.get("n_plans"),
        "vram": {"measured": bool(peaks), "peak_allocated_gib": max(peaks) if peaks else None,
                 "reasoner": reasoner_vram, "policy": policy_vram,
                 "note": "reasoner (plan phase) and policy server (run phase) ran sequentially; peak = max of the two"},
        "harness": "gr00t.eval.sim.LIBERO.libero_env (upstream) stepped by reasoner/loop_libero.py; "
                   "policy via groot/policy_client.py -> serve_policy.py",
        "loop_seconds": round(time.time() - t_start, 1),
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    })
    path = os.path.join(out_dir, "summary.json")
    with open(path, "w") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")
    fr, sr = summary["libero_success_rate_flat"], summary["libero_success_rate_subgoal"]
    print(f"\nflat    {summary['n_success_flat']}/{summary['episodes_flat']} = "
          f"{'n/a' if fr is None else f'{fr:.4f}'}")
    print(f"subgoal {summary['n_success_subgoal']}/{summary['episodes_subgoal']} = "
          f"{'n/a' if sr is None else f'{sr:.4f}'}  (mean {summary['mean_subgoal_count']} subgoals planned, "
          f"{summary['plan_failures']} plan failures, paired: subgoal wins {summary['paired']['subgoal_wins']}, "
          f"flat wins {summary['paired']['flat_wins']})")
    print(f"reasoner latency {summary['reasoner_latency_ms']} ms, policy {summary['policy_latency_ms']} ms, "
          f"peak VRAM {summary['vram']['peak_allocated_gib']} GiB, {summary['loop_seconds']} s")
    n_bad = summary["start_frame_mismatches"]
    if n_bad:
        ms = summary["matched_start"]
        print(f"WARNING: {n_bad}/{summary['episodes']} episodes did NOT start on the planned frame "
              f"({', '.join(summary['start_frame_mismatch_episodes'][:6])}{' ...' if n_bad > 6 else ''}); "
              f"the rates above include them. Matched pairs only: flat {ms['n_success_flat']}/{ms['pairs']}, "
              f"subgoal {ms['n_success_subgoal']}/{ms['pairs']}", file=sys.stderr)
    else:
        print(f"start frames: all {summary['episodes']} episodes started on the planned frame "
              f"({summary['start_state_restored']} from a restored state)")
    print(f"summary.json: {path}")
    print("LOOP_OK")
    return summary


# --------------------------------------------------------------------------- #
def build_parser(description: str | None = None) -> argparse.ArgumentParser:
    """The loop's options; reasoner/recover_libero.py adds its own to the same parser."""
    ap = argparse.ArgumentParser(description=description or __doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", required=True, help="run dir (NFS): plans.json, frames/, episodes/, summary.json")
    ap.add_argument("--phase", choices=["plan", "run", "all"], default="all")
    ap.add_argument("--task-suite", default="libero_spatial", choices=SUITES)
    ap.add_argument("--tasks", default="", help="comma-separated task ids (default: the whole suite)")
    ap.add_argument("--episodes", type=int, default=5, help="PER TASK; each is run in every mode")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-episode-steps", type=int, default=None, help="default: per-suite table")
    ap.add_argument("--n-action-steps", type=int, default=8, help="actions executed per 16-step chunk")
    ap.add_argument("--steps-per-subgoal", type=int, default=None, help="override the fixed budget rule")
    ap.add_argument("--modes", default=",".join(MODES), help="comma-separated subset of flat,subgoal")
    ap.add_argument("--plans", default=None, help="plans.json to run from (default <output>/plans.json)")
    ap.add_argument("--video-dir", default=None,
                    help="per-episode mp4s (taskNN_seedS_{flat,subgoal}.mp4); default <output>/videos")
    ap.add_argument("--no-video", action="store_true", help="do not record videos")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing plans.json / summary.json")
    # reasoner (plan phase)
    ap.add_argument("--reasoner-model", default=DEFAULT_REASONER_MODEL)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--device", default=os.environ.get("REASONER_DEVICE", "auto"), choices=["auto", "cuda", "cpu"],
                    help="reasoner device (env REASONER_DEVICE; the lab's docker shim refuses a literal --device flag)")
    ap.add_argument("--require-device", choices=["cuda"], default=None)
    # policy server (run phase)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8604)
    ap.add_argument("--timeout-ms", type=int, default=60000)
    ap.add_argument("--ready-timeout", type=float, default=900.0)
    ap.add_argument("--edge-budget", action="store_true",
                    default=os.environ.get("BRAINSTACK_EDGE_BUDGET", "").strip().lower() in ("1", "true", "yes", "on"),
                    help="Jetson budget (env BRAINSTACK_EDGE_BUDGET=1): the reasoner is loaded under "
                         "set_per_process_memory_fraction(12.5/32) and the policy server must have been started "
                         "with --edge-budget; an OOM is recorded as fits_jetson_budget=false (exit 3), never retried")
    ap.add_argument("--edge-warmup", type=int, default=1,
                    help="action chunks dropped from the latency percentiles (warm-up)")
    ap.add_argument("--dry-run", action="store_true", help="print the resolved configuration and exit (no GPU)")
    return ap


def parse_args(argv=None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def resolve_video_dir(args, out_dir: str) -> str | None:
    return None if args.no_video else (args.video_dir or os.path.join(out_dir, "videos"))


def resolved_config(args) -> dict:
    max_steps = args.max_episode_steps or DEFAULT_MAX_STEPS[args.task_suite]
    tasks = [int(t) for t in args.tasks.split(",") if t.strip()] if args.tasks else "all tasks of the suite"
    n_tasks = len(tasks) if isinstance(tasks, list) else {"libero_90": 90}.get(args.task_suite, 10)
    example = SubgoalSchedule([f"subgoal {i}" for i in range(8)], max_steps, args.n_action_steps,
                              args.steps_per_subgoal).describe()
    return {
        "output": args.output, "phase": args.phase, "task_suite": args.task_suite, "tasks": tasks,
        "episodes_per_task": args.episodes, "modes": args.modes.split(","),
        "episodes_total": n_tasks * args.episodes * len(args.modes.split(",")),
        "seed": args.seed, "seed_rule": "seed + 1000*task_id + episode",
        "start_state": "plan saves frames/<key>.state.npz (MuJoCo state + body poses); run restores it for both "
                       "modes after the seeded reset and checks the start frame sha256",
        "max_episode_steps": max_steps, "n_action_steps": args.n_action_steps,
        "switching": {"rule": "fixed budget: largest multiple of n_action_steps <= max_steps/n_subgoals (min one "
                              "chunk); last subgoal keeps the remainder", "example_8_subgoals": example},
        "reasoner": {"model": args.reasoner_model, "max_new_tokens": args.max_new_tokens, "device": args.device},
        "video_dir": resolve_video_dir(args, args.output),
        "policy_server": f"tcp://{args.host}:{args.port}", "plans": args.plans or os.path.join(args.output, "plans.json"),
        "edge_budget": {"enabled": bool(args.edge_budget), "fraction": "12.5/32",
                        "applies_to": "reasoner (plan phase) + policy server (must be started with --edge-budget)",
                        "latency_warmup_chunks": args.edge_warmup},
    }


def main(argv=None) -> int:
    return run_cli(parse_args(argv), run_phase, resolved_config)


def run_cli(args, run_phase_fn, config_fn) -> int:
    """Preconditions, the plan phase, then `run_phase_fn` — the CLI body this loop and the
    recovery loop (reasoner/recover_libero.py, its own run phase and dry-run config) share."""
    if args.episodes < 1 or args.n_action_steps < 1:
        print("--episodes and --n-action-steps must be >= 1", file=sys.stderr)
        return EXIT_PRECONDITION
    if args.dry_run:
        print(json.dumps(config_fn(args), indent=2))
        print("DRY_RUN_OK")
        return 0

    out_dir = args.output
    plans_path = args.plans or os.path.join(out_dir, "plans.json")
    summary_path = os.path.join(out_dir, "summary.json")
    if args.phase in ("plan", "all") and os.path.isfile(plans_path) and not args.overwrite and args.plans is None:
        print(f"REFUSED: {plans_path} exists — pass --overwrite, --phase run to use it, or another --output",
              file=sys.stderr)
        return EXIT_PRECONDITION
    if args.phase in ("run", "all") and os.path.isfile(summary_path) and not args.overwrite:
        print(f"REFUSED: {summary_path} exists — pass --overwrite or another --output", file=sys.stderr)
        return EXIT_PRECONDITION
    if args.phase == "run" and not os.path.isfile(plans_path):
        print(f"no plans at {plans_path} — run --phase plan first", file=sys.stderr)
        return EXIT_PRECONDITION
    os.makedirs(out_dir, exist_ok=True)

    try:
        suite = load_suite(args.task_suite)
    except Exception as exc:  # noqa: BLE001
        print(f"BLOCKED: LIBERO suite {args.task_suite} unavailable ({type(exc).__name__}: {exc}) — "
              "run inside brainstack-groot with /models/libero-assets mounted", file=sys.stderr)
        return EXIT_PRECONDITION
    task_ids = list(range(suite.get_num_tasks()))
    if args.tasks:
        task_ids = [int(t) for t in args.tasks.split(",") if t.strip()]
        bad = [t for t in task_ids if not (0 <= t < suite.get_num_tasks())]
        if bad:
            print(f"--tasks {bad} outside {args.task_suite} (0..{suite.get_num_tasks() - 1})", file=sys.stderr)
            return EXIT_PRECONDITION

    try:
        if args.phase in ("plan", "all"):
            plans_doc = plan_phase(args, suite, task_ids, out_dir)
        else:
            with open(plans_path) as fh:
                plans_doc = json.load(fh)
        if args.phase in ("run", "all"):
            run_phase_fn(args, suite, task_ids, plans_doc, out_dir, plans_dir=os.path.dirname(plans_path) or ".")
    except SystemExit as exc:
        return int(exc.code or 0)
    except Exception as exc:  # noqa: BLE001
        print(f"LOOP_FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        sys.exit(1)
