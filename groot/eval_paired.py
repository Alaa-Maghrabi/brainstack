#!/usr/bin/env python3
"""Paired closed-loop LIBERO eval of a served policy, one record per episode (E0 / E1 rows).

`eval_libero.py` scores a checkpoint through upstream's vectorised rollout and
keeps one number per task. A gate row needs more than that: a fixed start state
per episode that the NEXT arm (a quantised or distilled policy, E1) can be put
back into, and a per-episode record a failure can be classified from. This
script drives a policy SERVER (`serve_policy.py`, port 8604 — the cap, the VRAM
and the power sample live in that process) and steps LIBERO here, one env, one
episode at a time, through the same stepping loop the v1 paired runs used
(`reasoner/loop_libero.run_episode`, arm `flat`: the task instruction for the
whole episode, predict a chunk, execute `--n-action-steps`, stop at success or
`--max-episode-steps`).

Start states (the pairing reference). Episode e of task t has seed
`seed + 1000*t + e`, but a seeded LIBERO reset is not reproducible on a reused
env, so the seed is only a label. What defines the start is the simulator state:
  * no `--start-states`: reset(seed) -> LIBERO's own benchmark init state number
    e (`--init-states benchmark`, the default: the 50 fixed object placements
    per task that lerobot's eval and the published LIBERO numbers use, so
    episode e here and episode e of an ACT / OpenVLA-style eval share their
    object layout; `--init-states reset` keeps whatever the reset sampled) ->
    capture the MuJoCo state + model body poses ->
    `<output>/start_states/<key>.state.npz`, listed with its sha256, its
    `init_state_id` and the start frame's sha256 in `<output>/seeds.json`.
    The benchmark state fixes the objects only: fixtures (cabinet, stove) are
    placed by the reset through the model's body poses and move by ~1-2 cm
    between resets, which is why the capture, not the id, is the reference;
  * `--start-states DIR` (a dir holding a previous run's seeds.json): every
    episode is restored from that list instead, and an episode the list does
    not have is refused — this is how an E1 row pairs with the teacher.
Either way the episode itself starts from a RESTORED state (reset -> restore ->
re-render -> hash), and `start_frame_match` in the record says whether the frame
it started on is the listed one. Mismatches are counted in summary.json.

Per-episode record (`<output>/episodes/<key>.json`): success, steps, every chunk
latency (client end-to-end and server side), and `trace` — one sample per env
step of the end-effector position, the gripper opening and command, every
movable object's position and which object the gripper holds (robosuite's
two-finger contact check). `failure_modes.py` classifies failures from it.

Videos: the first `--videos-per-task` episodes of each task, plus every failed
episode (`--no-failure-videos` to skip), agentview | wrist with a caption.
Frames are buffered and encoded after the episode, outside the timed loop.

summary.json: success overall and per task, the `edge` block
(`action_latency_ms_p50/_p99` client end-to-end, `server_action_latency_ms_*`,
`control_hz`, `vram_peak_gib`, `power_w`, `fits_jetson_budget`, device and
latency_kind tags — groot/edge_recorder.py), the failure-mode breakdown, the
pairing counts, and the run tags (`gate`, `row`, `device`, `latency_kind`).

Usage (scripts/groot_eval_paired.sh drives it; inside brainstack-groot with the
reasoner tree at /opt/brainstack-reasoner):
    python eval_paired.py --output /checkpoints/edge/e0/groot-teacher-5090 --episodes 50 --edge-budget
                          [--host 127.0.0.1] [--port 8604] [--start-states DIR] [--resume]
Exit 0 ok · 1 failed · 2 preconditions · 3 does not fit the Jetson budget (recorded).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import edge_budget as eb  # noqa: E402
import edge_recorder as er  # noqa: E402
import failure_modes as fm  # noqa: E402

REASONER_DIR = os.environ.get("BRAINSTACK_REASONER_DIR", "/opt/brainstack-reasoner")
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90")
DEFAULT_MAX_STEPS = {"libero_spatial": 300, "libero_object": 300, "libero_goal": 300,
                     "libero_10": 520, "libero_90": 400}
EXIT_PRECONDITION = 2
SEEDS_FILE = "seeds.json"
STATES_DIR = "start_states"
ROUND = 4


# --------------------------------------------------------------------------- #
# pure logic — unit-tested on the host by groot/test_eval_paired_offline.py
# --------------------------------------------------------------------------- #
def episode_seed(base_seed: int, task_id: int, episode: int) -> int:
    return int(base_seed) + 1000 * int(task_id) + int(episode)


def episode_key(task_id: int, seed: int) -> str:
    return f"task{int(task_id):02d}_seed{int(seed)}"


def _r(values) -> list:
    return [round(float(v), ROUND) for v in values]


class Telemetry:
    """run_episode hooks: one trace sample at the start and after every env step.

    `probe(env)` returns `{"eef": (3,), "gripper_open": float, "obj_pos": {name: (3,)},
    "grasped": name | None}` for the simulator's current state; `scene(env)` returns the
    static part (`objects`, `target`, `destination`, `goal`). Both are injected so the
    class runs on a fake env in the offline test. `frames` (a FrameBuffer) gets the
    final observation, which run_episode's own recorder never sees.
    """

    def __init__(self, probe, scene, frames=None) -> None:
        self.probe, self.scene_fn, self.frames = probe, scene, frames
        self.trace: dict = {}
        self._commands: dict[int, float] = {}

    def _sample(self, env, step: int) -> None:
        s = self.probe(env)
        t = self.trace
        t["step"].append(int(step))
        t["eef"].append(_r(s["eef"]))
        t["gripper_open"].append(round(float(s["gripper_open"]), ROUND))
        t["grasped"].append(s.get("grasped"))
        for name, pos in s["obj_pos"].items():
            t["obj_pos"].setdefault(name, []).append(_r(pos))

    def start(self, env, obs) -> None:
        self.trace = {**self.scene_fn(env), "step": [], "eef": [], "gripper_open": [], "grasped": [],
                      "gripper_cmd": [], "obj_pos": {}}
        self._commands = {}
        self._sample(env, 0)

    def before_chunk(self, env, step, obs) -> None:
        return None

    def action(self, step, act):
        # The policy's gripper command for the step about to run: 1 = open, 0 = close.
        g = act.get("action.gripper")
        if g is not None:
            self._commands[int(step)] = float(g[0] if hasattr(g, "__len__") else g)
        return act

    def after_step(self, env, step, obs):
        self._sample(env, step)
        return None

    def finish(self, env, step, obs, success) -> dict:
        if not self.trace["step"] or self.trace["step"][-1] != int(step):
            self._sample(env, step)  # the final step: run_episode breaks before after_step
        # gripper_cmd[i] = the command executed to get from sample i to sample i+1.
        self.trace["gripper_cmd"] = [round(self._commands.get(i, float("nan")), 2)
                                     for i in range(int(step))]
        if self.frames is not None:
            self.frames.final(obs)
        return {"trace": self.trace}


class FrameBuffer:
    """Keeps an episode's frames in memory so the mp4 is encoded AFTER the timed loop."""

    def __init__(self) -> None:
        self.items: list[tuple[dict, list[str]]] = []

    def add(self, obs: dict, caption: list[str]) -> None:
        self.items.append(({k: obs[k] for k in ("video.image", "video.wrist_image") if k in obs}, list(caption)))

    def final(self, obs: dict) -> None:
        caption = list(self.items[-1][1]) if self.items else []
        self.add(obs, caption)

    def write(self, video) -> int:
        """Replay into an EpisodeVideo-like (add/close); returns the frame count."""
        try:
            for obs, caption in self.items:
                video.add(obs, caption)
        finally:
            video.close()
        return len(self.items)


def keep_video(episode: int, success: bool, videos_per_task: int, failure_videos: bool) -> bool:
    return episode < videos_per_task or (failure_videos and not success)


def seeds_document(entries: dict, *, task_suite: str, seed: int, episodes_per_task: int,
                   reference: str | None, init_states: str | None = None) -> dict:
    rows = sorted(entries.values(), key=lambda e: (e["task_id"], e["episode"]))
    return {
        "task_suite": task_suite, "base_seed": int(seed), "episodes_per_task": int(episodes_per_task),
        "seed_rule": "seed + 1000*task_id + episode (a label: the seeded reset alone is not reproducible)",
        "start_state_rule": f"{STATES_DIR}/<key>.state.npz = MuJoCo sim state + model body_pos/body_quat after "
                            "the seeded reset (and, when init_state_id is set, LIBERO's benchmark init state "
                            "of that number: fixed objects, fixtures as the reset placed them); an episode "
                            "resets, restores it, re-renders and must hash to start_frame_sha256",
        "init_states": init_states,
        "reference": reference,
        "n_entries": len(rows),
        "entries": rows,
    }


def per_task_rows(records: list[dict]) -> list[dict]:
    rows = []
    for task_id in sorted({r["task_id"] for r in records}):
        rs = [r for r in records if r["task_id"] == task_id]
        n, ok = len(rs), sum(1 for r in rs if r["success"])
        rows.append({"task_id": task_id, "task_name": rs[0].get("task_name"),
                     "task_description": rs[0].get("instruction"),
                     "n_episodes": n, "n_success": ok, "success_rate": round(ok / n, 4) if n else None,
                     "avg_steps": round(sum(r["steps"] for r in rs) / n, 1) if n else None,
                     "failed_episodes": [r["key"] for r in rs if not r["success"]]})
    return rows


def build_summary(records: list[dict], *, info: dict, info_after: dict, warmup: int, tags: dict,
                  expected_episodes: int, config: dict) -> dict:
    """summary.json from the episode records and the server's `info` before/after the run."""
    client_rec, server_rec = er.LatencyRecorder(warmup), er.LatencyRecorder(warmup)
    for r in records:
        client_rec.extend(r.get("policy_latencies_ms") or [])
        server_rec.extend(r.get("server_latencies_ms") or [])
        client_rec.span(int(r.get("steps") or 0), float(r.get("loop_s") or 0.0))
    vram = info_after.get("vram") or info.get("vram") or {}
    budget = dict(info_after.get("edge_budget") or info.get("edge_budget")
                  or {"enabled": False, "fits_jetson_budget": None})
    power = info_after.get("power")
    edge = er.edge_block(
        device=info_after.get("device_label") or info.get("device_label") or "unknown",
        client=client_rec.summary(), server=server_rec.summary(),
        vram_peak_gib=vram.get("peak_allocated_gib") if vram.get("measured") else None,
        power=power, budget=budget,
        note="control_hz = env steps / closed-loop seconds (policy round trips + sim stepping + rendering; "
             "video encoding is outside the loop); vram_peak_gib and power_w are the policy server's "
             "(power: the whole card, sampled from the server's start to the end of the run)")
    em = edge["tracking"]["metrics"]
    n, ok = len(records), sum(1 for r in records if r["success"])
    mismatches = [r["key"] for r in records if not r.get("start_frame_match")]
    failures = fm.breakdown(records)
    run_tags = {**edge["tracking"]["tags"], **{k: v for k, v in tags.items() if v}}
    return {
        "tags": run_tags,
        "episodes": n, "episodes_expected": int(expected_episodes), "complete": n == int(expected_episodes),
        "n_success": ok, "libero_success_rate": round(ok / n, 4) if n else None,
        "per_task": per_task_rows(records),
        "fits_jetson_budget": edge["fits_jetson_budget"],
        "action_latency_ms": {"p50": em.get("action_latency_ms_p50"), "p99": em.get("action_latency_ms_p99"),
                              "what": "client end-to-end, per action chunk"},
        "server_action_latency_ms": {"p50": em.get("server_action_latency_ms_p50"),
                                     "p99": em.get("server_action_latency_ms_p99"),
                                     "what": "inside the server, per action chunk"},
        "control_hz": em.get("control_hz"),
        "vram_peak_gib": em.get("vram_peak_gib"),
        "power_w": em.get("power_w"), "power_w_max": em.get("power_w_max"),
        "power_samples": (power or {}).get("samples"),
        "device": edge["device"], "latency_kind": edge["latency_kind"], "is_edge_latency": edge["is_edge_latency"],
        "edge": edge,
        "failure_modes": failures,
        "pairing": {"seeds_json": SEEDS_FILE, "start_states_dir": STATES_DIR,
                    "reference": config.get("start_states_reference"),
                    "start_state_restored": sum(1 for r in records if r.get("start_state_restored")),
                    "start_frame_mismatches": len(mismatches), "start_frame_mismatch_episodes": mismatches},
        "videos": sorted(r["video"] for r in records if r.get("video")),
        "server": {"policy": info.get("policy"), "embodiment_tag": info.get("embodiment_tag"),
                   "action_horizon": info.get("action_horizon"), "load_seconds": info.get("load_seconds"),
                   "requests_served": info_after.get("requests_served"), "vram": vram or {"measured": False}},
        **config,
    }


def track_args(summary: dict) -> list[str]:
    """`--metric=` / `--param=` / `--tag=` lines for scripts/track.sh log (the wrapper's only parser)."""
    out = [f"--metric=libero_success_rate={summary['libero_success_rate']}",
           f"--metric=episodes={summary['episodes']}",
           f"--metric=tasks={len(summary['per_task'])}",
           f"--metric=start_frame_mismatches={summary['pairing']['start_frame_mismatches']}"]
    for name, value in sorted(summary["edge"]["tracking"]["metrics"].items()):
        out.append(f"--metric={name}={value}")
    for row in summary["per_task"]:
        out.append(f"--metric=success_task{row['task_id']:02d}={row['success_rate']}")
    for mode, count in sorted(summary["failure_modes"]["counts"].items()):
        out.append(f"--metric=failure_{mode}={count}")
    for key in ("policy", "task_suite", "episodes_per_task", "seed", "n_action_steps", "max_episode_steps",
                "num_inference_timesteps", "precision", "mujoco_gl"):
        if summary.get(key) is not None:
            out.append(f"--param={key}={summary[key]}")
    for key, value in sorted(summary["tags"].items()):
        out.append(f"--tag={key}={value}")
    return out


# --------------------------------------------------------------------------- #
# LIBERO + the policy server (in-image)
# --------------------------------------------------------------------------- #
def make_probe(ll):
    """(probe, scene) reading the robosuite task env behind upstream's LiberoEnv."""
    import numpy as np

    def task_env(env):
        _lib, inner = ll._sim_env(env)
        return inner.env

    def scene(env) -> dict:
        e = task_env(env)
        interest = list(getattr(e, "obj_of_interest", []) or [])
        goal = [list(map(str, g)) for g in (e.parsed_problem.get("goal_state") or [])]
        objects = list(e.objects_dict)
        # A LIBERO pick-and-place goal is [predicate, object, destination]; fall back to
        # the task's objects of interest for a goal of another shape.
        first = goal[0] if goal else []
        target = first[1] if len(first) >= 2 and first[1] in objects else next(
            (n for n in interest if n in objects), None)
        destination = first[2] if len(first) >= 3 else next((n for n in interest if n != target), None)
        return {"objects": objects, "target": target, "destination": destination, "goal": goal}

    def probe(env) -> dict:
        e = task_env(env)
        data = e.sim.data
        robot = e.robots[0]
        qpos = np.asarray([data.qpos[i] for i in robot._ref_gripper_joint_pos_indexes], dtype=np.float64)
        grasped = None
        for name, obj in e.objects_dict.items():
            if e._check_grasp(robot.gripper, obj):
                grasped = name
                break
        return {"eef": np.asarray(data.site_xpos[robot.eef_site_id], dtype=np.float64),
                "gripper_open": float(qpos[0] - qpos[1]) if qpos.size >= 2 else float(abs(qpos).sum()),
                "obj_pos": {n: np.asarray(data.body_xpos[e.obj_body_id[n]], dtype=np.float64)
                            for n in e.objects_dict},
                "grasped": grasped}

    return probe, scene


def read_policy_config(policy: str | None) -> dict:
    """Denoising steps as the checkpoint's own config.json states them (None when unreadable here)."""
    if not policy:
        return {}
    try:
        with open(os.path.join(policy, "config.json")) as fh:
            cfg = json.load(fh)
    except (OSError, ValueError):
        return {}

    def find(node, key):
        if isinstance(node, dict):
            if key in node:
                return node[key]
            for v in node.values():
                got = find(v, key)
                if got is not None:
                    return got
        return None

    return {"num_inference_timesteps": find(cfg, "num_inference_timesteps")}


def write_json(path: str, doc) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(doc, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, path)


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", required=True, help="run dir (NFS): seeds.json, start_states/, episodes/, "
                                                    "videos/, summary.json")
    ap.add_argument("--host", default="127.0.0.1", help="the policy server (LAN or tailnet address, never Funnel)")
    ap.add_argument("--port", type=int, default=8604)
    ap.add_argument("--task-suite", default="libero_spatial", choices=SUITES)
    ap.add_argument("--tasks", default="", help="comma-separated task ids (default: the whole suite)")
    ap.add_argument("--episodes", type=int, default=50, help="PER TASK")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--n-action-steps", type=int, default=8)
    ap.add_argument("--max-episode-steps", type=int, default=None, help="default: per-suite table")
    ap.add_argument("--start-states", default=None,
                    help="a dir holding a previous run's seeds.json + start_states/: restore those instead of "
                         "capturing (the pairing reference of an E1 row)")
    ap.add_argument("--init-states", choices=["benchmark", "reset"], default="benchmark",
                    help="when capturing: episode e starts from LIBERO's benchmark init state e (default), or "
                         "from whatever the seeded reset sampled")
    ap.add_argument("--videos-per-task", type=int, default=2)
    ap.add_argument("--no-failure-videos", action="store_true", help="do not keep an mp4 of every failed episode")
    ap.add_argument("--resume", action="store_true", help="keep the episode records already in --output")
    ap.add_argument("--overwrite", action="store_true", help="allow an --output that already has a summary.json")
    ap.add_argument("--gate", default=None, help="run tag gate=… (e.g. E0)")
    ap.add_argument("--row", default=None, help="run tag row=… (e.g. teacher-s1)")
    ap.add_argument("--precision", default="bf16",
                    help="label of the served policy's inference precision (recorded; fp8/fp4 are refused)")
    ap.add_argument("--timeout-ms", type=int, default=60000)
    ap.add_argument("--ready-timeout", type=float, default=900.0)
    eb.add_argument(ap)
    ap.add_argument("--edge-warmup", type=int, default=1,
                    help="action chunks dropped from the latency percentiles (warm-up)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        eb.check_precision(args.precision)
    except eb.EdgeBudgetError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return EXIT_PRECONDITION
    out_dir = args.output
    if os.path.isfile(os.path.join(out_dir, "summary.json")) and not (args.overwrite or args.resume):
        print(f"REFUSED: {out_dir} already has a summary.json — pass --overwrite, --resume or another --output",
              file=sys.stderr)
        return EXIT_PRECONDITION
    sys.path.insert(0, REASONER_DIR)
    try:
        import loop_libero as ll
        import policy_client as pc
    except ImportError as exc:
        print(f"BLOCKED: {exc} — run inside brainstack-groot with the reasoner tree at {REASONER_DIR}",
              file=sys.stderr)
        return EXIT_PRECONDITION

    reference_dir = args.start_states
    reference: dict = {}
    if reference_dir:
        try:
            with open(os.path.join(reference_dir, SEEDS_FILE)) as fh:
                reference = {e["key"]: e for e in json.load(fh)["entries"]}
        except (OSError, ValueError, KeyError) as exc:
            print(f"REFUSED: --start-states {reference_dir}: no usable {SEEDS_FILE} ({exc})", file=sys.stderr)
            return EXIT_PRECONDITION

    episodes_dir = os.path.join(out_dir, "episodes")
    states_dir = os.path.join(out_dir, STATES_DIR)
    video_dir = os.path.join(out_dir, "videos")
    for d in (episodes_dir, states_dir, video_dir):
        os.makedirs(d, exist_ok=True)
    seeds_path = os.path.join(out_dir, SEEDS_FILE)
    own: dict = {}
    if args.resume and os.path.isfile(seeds_path):
        with open(seeds_path) as fh:
            own = {e["key"]: e for e in json.load(fh)["entries"]}

    suite = ll.load_suite(args.task_suite)
    task_ids = [int(t) for t in args.tasks.split(",") if t.strip()] or list(range(suite.get_num_tasks()))
    max_steps = args.max_episode_steps or DEFAULT_MAX_STEPS[args.task_suite]
    expected = len(task_ids) * args.episodes
    probe, scene = make_probe(ll)
    t_start = time.time()

    def save_seeds() -> None:
        write_json(seeds_path, seeds_document(own, task_suite=args.task_suite, seed=args.seed,
                                              episodes_per_task=args.episodes, reference=reference_dir,
                                              init_states=None if reference_dir else args.init_states))

    with pc.PolicyClient(args.host, args.port, args.timeout_ms) as client:
        print(f"waiting for tcp://{args.host}:{args.port} (up to {args.ready_timeout:.0f}s) ...", flush=True)
        try:
            waited = client.wait_ready(args.ready_timeout)
        except pc.PolicyClientError as exc:
            print(f"EVAL_FAILED: {exc}", file=sys.stderr)
            return EXIT_PRECONDITION
        info = client.info()
        if args.edge_budget and not (info.get("edge_budget") or {}).get("enabled"):
            print("REFUSED: --edge-budget, but the policy server was not started with --edge-budget "
                  "(the memory cap lives in the process that holds the model)", file=sys.stderr)
            return EXIT_PRECONDITION
        modality = info["modality"]
        action_keys, state_keys, video_keys = modality["action"], modality["state"], modality["video"]
        language_key = modality["language"][0] if modality.get("language") else ll.LANGUAGE_KEY
        horizon = int(info["action_horizon"])
        if args.n_action_steps > horizon:
            print(f"--n-action-steps {args.n_action_steps} > server action_horizon {horizon}", file=sys.stderr)
            return EXIT_PRECONDITION
        print(f"server: {info.get('policy')} ({info.get('embodiment_tag')}) on {info.get('device_label')}, "
              f"action_horizon {horizon}, execute {args.n_action_steps}, answered after {waited:.1f}s")
        print(f"env: {args.task_suite}, {len(task_ids)} tasks x {args.episodes} episodes, max {max_steps} steps, "
              f"MUJOCO_GL={os.environ.get('MUJOCO_GL', 'egl')}, seed {args.seed}, start states: "
              f"{'restored from ' + reference_dir if reference_dir else 'captured here'}", flush=True)

        records: list[dict] = []
        resumed = 0
        for task_id in task_ids:
            task = suite.get_task(task_id)
            env = None
            bench_states = None
            t_task = time.perf_counter()
            try:
                for ep in range(args.episodes):
                    seed = episode_seed(args.seed, task_id, ep)
                    key = episode_key(task_id, seed)
                    rec_path = os.path.join(episodes_dir, f"{key}.json")
                    if args.resume and os.path.isfile(rec_path) and key in own:
                        with open(rec_path) as fh:
                            records.append(json.load(fh))
                        resumed += 1
                        continue
                    if env is None:
                        env = ll.make_env(task)
                    entry = reference.get(key) or own.get(key)
                    if reference_dir and entry is None:
                        print(f"REFUSED: {key} is not in {reference_dir}/{SEEDS_FILE} — an unpaired episode is "
                              "not run", file=sys.stderr)
                        return EXIT_PRECONDITION
                    if entry is None:
                        obs, _ = env.reset(seed=seed)
                        init_id = None
                        if args.init_states == "benchmark":
                            if bench_states is None:
                                bench_states = suite.get_task_init_states(task_id)
                            init_id = ep % len(bench_states)
                            lib, inner = ll._sim_env(env)
                            obs = lib._process_observation(inner.set_init_state(bench_states[init_id]))
                        state = ll.capture_start_state(env)
                        state_sha = ll.save_start_state(os.path.join(states_dir, f"{key}.state.npz"), state)
                        entry = {"key": key, "task_id": task_id, "task_name": task.name, "episode": ep,
                                 "seed": seed, "init_state_id": init_id,
                                 "start_state": f"{STATES_DIR}/{key}.state.npz",
                                 "start_state_sha256": state_sha,
                                 "start_frame_sha256": ll.frame_sha256(obs["video.image"])}
                    else:
                        base = reference_dir if key in reference else out_dir
                        try:
                            state = ll.load_start_state({**entry, "start_state": os.path.join(
                                base, entry["start_state"])})
                        except (OSError, ValueError) as exc:
                            print(f"EVAL_FAILED: {key}: start state: {exc}", file=sys.stderr)
                            return 1
                        if key in reference:  # keep the run dir self-contained: its own copy of the state
                            ll.save_start_state(os.path.join(states_dir, f"{key}.state.npz"), state)
                            entry = {**entry, "start_state": f"{STATES_DIR}/{key}.state.npz"}
                    own[key] = entry
                    frames = FrameBuffer()
                    hooks = Telemetry(probe, scene, frames)
                    try:
                        rec = ll.run_episode(env, client, mode="flat", instruction=task.language, subgoals=None,
                                             seed=seed, max_steps=max_steps, n_action_steps=args.n_action_steps,
                                             action_keys=action_keys, state_keys=state_keys, video_keys=video_keys,
                                             language_key=language_key, action_horizon=horizon,
                                             start_state=state, planned_frame_sha256=entry["start_frame_sha256"],
                                             recorder=frames, hooks=hooks)
                    except (pc.PolicyClientError, pc.PolicyServerError) as exc:
                        budget = {}
                        if isinstance(exc, pc.PolicyServerError):
                            try:
                                budget = client.info().get("edge_budget") or {}
                            except Exception:  # noqa: BLE001
                                budget = {}
                        if budget.get("enabled") and budget.get("fits_jetson_budget") is False:
                            write_json(os.path.join(out_dir, "summary.json"), {
                                "fits_jetson_budget": False, "episodes": len(records),
                                "edge": er.edge_block(device=info.get("device_label") or "unknown", budget=budget),
                                "tags": {"gate": args.gate, "row": args.row}})
                            print(f"does not fit: the server OOMed under its cap at {key}; "
                                  "fits_jetson_budget=false recorded, the cap is not raised", file=sys.stderr)
                            print("EVAL_DOES_NOT_FIT")
                            return eb.EXIT_DOES_NOT_FIT
                        print(f"EVAL_FAILED: {key}: {exc}", file=sys.stderr)
                        return 1
                    rec.update({"key": key, "task_id": task_id, "task_name": task.name,
                                "task_suite": args.task_suite, "episode": ep, "policy": info.get("policy"),
                                "start_state_sha256": entry["start_state_sha256"],
                                "init_state_id": entry.get("init_state_id"), "video": None,
                                "video_frames": None})
                    rec["failure_mode"] = None if rec["success"] else fm.classify(rec)["mode"]
                    if keep_video(ep, rec["success"], args.videos_per_task, not args.no_failure_videos):
                        name = f"{key}_{'success' if rec['success'] else 'fail'}.mp4"
                        rec["video_frames"] = frames.write(ll.EpisodeVideo(os.path.join(video_dir, name)))
                        rec["video"] = f"videos/{name}"
                    rec["written_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
                    write_json(rec_path, rec)
                    save_seeds()
                    records.append(rec)
                    print(f"  {'ok ' if rec['success'] else '-- '} {key} {rec['steps']:3d} steps"
                          + ("" if rec["success"] else f"  [{rec['failure_mode']}]")
                          + ("" if rec["start_frame_match"] else "  [START FRAME != LISTED]"), flush=True)
            finally:
                if env is not None:
                    env.close()
            done = [r for r in records if r["task_id"] == task_id]
            print(f"  task {task_id:2d}: {sum(r['success'] for r in done)}/{len(done)}  "
                  f"{time.perf_counter() - t_task:.0f}s  {task.language}", flush=True)
        info_after = client.info()

    save_seeds()
    config = {
        "task_suite": args.task_suite, "task_ids": task_ids, "episodes_per_task": args.episodes,
        "seed": args.seed, "max_episode_steps": max_steps, "n_action_steps": args.n_action_steps,
        "batch_size": 1, "n_envs": 1, "precision": args.precision,
        **read_policy_config(info.get("policy")),
        "policy": info.get("policy"), "host": args.host, "port": args.port,
        "mujoco_gl": os.environ.get("MUJOCO_GL", "egl"), "start_states_reference": reference_dir,
        "init_states": None if reference_dir else args.init_states,
        "resumed_episodes": resumed, "ready_wait_s": round(waited, 1),
        "harness": "gr00t.eval.sim.LIBERO.libero_env (upstream) stepped by reasoner/loop_libero.run_episode "
                   "(flat arm) from groot/eval_paired.py; policy via groot/policy_client.py -> serve_policy.py",
        "eval_seconds": round(time.time() - t_start, 1),
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    summary = build_summary(records, info=info, info_after=info_after, warmup=args.edge_warmup,
                            tags={"gate": args.gate, "row": args.row}, expected_episodes=expected, config=config)
    if resumed:
        summary["resume_note"] = (f"{resumed} episode records were kept from an earlier segment: the server-side "
                                  "power and VRAM figures cover this segment only")
    path = os.path.join(out_dir, "summary.json")
    write_json(path, summary)
    em = summary["edge"]["tracking"]["metrics"]
    print(f"\nclosed-loop result: {summary['n_success']}/{summary['episodes']} = {summary['libero_success_rate']} "
          f"over {len(summary['per_task'])} tasks ({args.task_suite}), {config['eval_seconds']:.0f}s")
    print(f"edge: device={summary['device']} latency_kind={summary['latency_kind']} "
          f"(is_edge_latency={str(summary['is_edge_latency']).lower()}) — action_latency_ms p50 "
          f"{em.get('action_latency_ms_p50')} / p99 {em.get('action_latency_ms_p99')}, server p50 "
          f"{em.get('server_action_latency_ms_p50')} / p99 {em.get('server_action_latency_ms_p99')}, control_hz "
          f"{em.get('control_hz')}, vram_peak_gib {em.get('vram_peak_gib')}, power_w {em.get('power_w')} "
          f"({summary['power_samples']} samples), fits_jetson_budget {summary['fits_jetson_budget']}")
    print(f"failure modes: {json.dumps(summary['failure_modes']['counts'])}")
    n_bad = summary["pairing"]["start_frame_mismatches"]
    print(f"start frames: {summary['episodes'] - n_bad}/{summary['episodes']} episodes started on the listed frame")
    print(f"summary.json: {path}")
    if not summary["complete"]:
        print(f"EVAL_FAILED: {summary['episodes']} of {expected} episodes recorded", file=sys.stderr)
        return 1
    print("EVAL_OK")
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "track-args":
        with open(sys.argv[2]) as _fh:
            print("\n".join(track_args(json.load(_fh))))
        sys.exit(0)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        sys.exit(1)
