#!/usr/bin/env python3
"""The replay policy of the brain runner: a harvested pick-and-place episode's
OWN recorded actions, fed back through the path a served checkpoint uses.

`Z1_BRAIN_POLICY=replay:<dataset root>` (`make isaac.brain ARGS="--policy
replay:/data/lerobot/brainstack/z1_sim_pickplace_v0"`). Per episode the runner
resets the scene to the randomization the harvest stored for it
(`meta/brainstack_domain_randomization.jsonl`, the dict the harvest applied) and
asks this client for chunks exactly as it asks GR00T: the reply is the next
`n_action_steps` recorded `action` rows and NO velocity, so every row goes
through `brain_loop.run_episode` as a served checkpoint's does — with the
runner's own velocity feedforward (the difference of consecutive rows,
`Z1_BRAIN_FEEDFORWARD=difference`, the default) or position-only (`none`).

Why it exists: the harvest drove the joints with the expert's position command
PLUS a velocity feedforward and recorded only the position
(`z1_harvest.record_episode`); a served policy returns positions. If the
recorded commands do not reproduce the recorded states (and the expert's
success) through this path, the harness is where a learned policy loses, not
the policy. Position-only it did not: 9/12 placed, joint2 0.64 rad behind at
frame 26 (t_917e27b0) — which is why the runner now rebuilds the feedforward.
Two numbers answer it, both tracked:

* the success rate of the replay, over episodes the expert itself placed;
* per joint, |measured position after frame t - recorded `observation.state[t]`|
  (max and mean, rad). The harvest measured its state after applying
  `action[t]`, and so does the runner.

This is a measurement tool: it changes nothing about how the joints are driven.
The per-frame error of every episode is in its record
(`policy_info.tracking_error_by_frame_rad`, frames x joints).

Isaac-free. Reading a dataset from disk needs pyarrow (in the Isaac image);
`fake_harvest` builds one in memory from the kinematic fake scene for the dry
run and the offline tests.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import domain_randomization as dr
import eval_loop as el
import pick_place_task as ppt
import push_task as pt
import z1_urdf

KIND = "replay"
PREFIX = "replay:"
SIDECAR = "meta/brainstack_domain_randomization.jsonl"
COLUMNS = ("episode_index", "frame_index", "action", "observation.state",
           "observation.environment_state")
CAMERA_KEY, JOINTS_KEY = "harvest_camera", "joints"
N_JOINTS = 7
FAKE_SEED = 7          # the dry run's harvest seed (a harvest namespace seed, as the real one)
# Left out of the per-episode record: the same block on every sidecar row.
_DROP = ("z1_fidelity_gaps",)


class ReplayError(ValueError):
    """The dataset cannot be replayed as asked (missing, wrong shape, too few episodes)."""


def is_replay(policy: str) -> bool:
    return str(policy).startswith(PREFIX)


def replay_root(policy: str) -> str:
    """`replay:<root>` -> `<root>`; ReplayError when there is none or it is relative."""
    root = str(policy)[len(PREFIX):].strip() if is_replay(policy) else ""
    if not root.startswith("/"):
        raise ReplayError(f"policy {policy!r}: expected {PREFIX}<absolute dataset root>, e.g. "
                          f"{PREFIX}/data/lerobot/brainstack/z1_sim_pickplace_v0")
    return root.rstrip("/") or "/"


@dataclass
class ReplayEpisode:
    dataset_index: int
    randomization: dict            # what the harvest applied (+ its own outcome)
    action: np.ndarray             # (T, 7) commanded joint positions, as recorded
    state: np.ndarray              # (T, 7) joint positions measured after each command
    env_state: np.ndarray | None   # (T, 17) cube_0, cube_1, goal — or None

    @property
    def expert_success(self) -> bool:
        return self.randomization.get("success") is True


def eligible(rows: list) -> list:
    """Sidecar rows worth replaying: pick-and-place episodes the expert placed."""
    return [r for r in rows if r.get("task") == ppt.TASK_KIND and r.get("success") is True]


class ReplayDataset:
    """The episodes of one run, in the order they are replayed: the FIRST
    `episodes` of the dataset that the expert placed (runner episode k is
    `self.episodes[k]`; its dataset index is in its randomization)."""

    def __init__(self, root: str, fps: int, episodes: list, total_episodes: int,
                 expert_successes: int, fake: bool = False) -> None:
        self.root, self.fps, self.episodes = str(root), int(fps), list(episodes)
        self.total_episodes, self.expert_successes, self.fake = int(total_episodes), int(expert_successes), fake
        self.by_index = {e.dataset_index: e for e in self.episodes}

    def randomization(self, episode: int) -> dict:
        return self.episodes[episode].randomization

    def describe(self) -> dict:
        return {"dataset": self.root, "fps": self.fps, "fake": self.fake,
                "dataset_episodes": self.total_episodes,
                "dataset_expert_successes": self.expert_successes,
                "episodes": [e.dataset_index for e in self.episodes],
                "harvest_run_seeds": sorted({int(e.randomization["run_seed"]) for e in self.episodes
                                             if "run_seed" in e.randomization}),
                "selection": "the first N dataset episodes whose sidecar row says success"}

    @classmethod
    def load(cls, root: str, episodes: int, frames: int, fps: int) -> "ReplayDataset":
        """Read `episodes` expert-successful episodes of the LeRobot v3.0 harvest
        at `root`. ReplayError when the dataset is not a 7-joint pick-and-place
        harvest at `fps`, holds too few such episodes, or its episodes are
        shorter than `frames`. Only the numeric columns are read (never the
        inline PNGs)."""
        base = Path(root)
        try:
            info = json.loads((base / "meta" / "info.json").read_text())
            rows = [json.loads(line) for line in (base / SIDECAR).read_text().splitlines() if line.strip()]
        except OSError as exc:
            raise ReplayError(f"{root} is not a readable harvest ({type(exc).__name__}: {exc}); a replay "
                              f"needs meta/info.json and {SIDECAR}") from exc
        except json.JSONDecodeError as exc:
            raise ReplayError(f"{root}: unreadable metadata ({exc})") from exc
        for key in ("action", "observation.state"):
            shape = list((info.get("features", {}).get(key) or {}).get("shape") or [])
            if shape != [N_JOINTS]:
                raise ReplayError(f"{root}: `{key}` has shape {shape}, a replay needs the 7-joint "
                                  f"pick-and-place harvest ([{N_JOINTS}])")
        if int(info.get("fps", 0)) != int(fps):
            raise ReplayError(f"{root} was recorded at {info.get('fps')} fps, the runner steps at {fps} "
                              "(Z1_BRAIN_FPS): one recorded action would not be one sim frame")
        good = eligible(rows)
        if len(good) < episodes:
            raise ReplayError(f"{root} holds {len(good)} pick-and-place episodes the expert placed "
                              f"(of {len(rows)}); {episodes} were asked for")
        chosen = good[:episodes]
        wanted = [int(r["episode_index"]) for r in chosen]
        columns = _read_columns(base, wanted)
        out = []
        for row in chosen:
            index = int(row["episode_index"])
            mask = columns["episode_index"] == index
            order = np.argsort(columns["frame_index"][mask], kind="stable")
            action, state, env_state = (columns[k][mask][order] for k in COLUMNS[2:])
            if len(action) < frames:
                raise ReplayError(f"{root}: episode {index} has {len(action)} frames, the run wants "
                                  f"{frames} (Z1_BRAIN_FRAMES)")
            out.append(ReplayEpisode(index, {k: v for k, v in row.items() if k not in _DROP},
                                     action, state, env_state))
        return cls(root, int(info["fps"]), out, len(rows), len(good))


def _read_columns(base: Path, wanted: list) -> dict:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ReplayError(f"reading {base} needs pyarrow ({exc}); run inside brainstack-isaac") from exc

    files = sorted((base / "data").glob("chunk-*/file-*.parquet"))
    if not files:
        raise ReplayError(f"{base}/data holds no chunk-*/file-*.parquet")
    try:
        table = pa.concat_tables([pq.read_table(f, columns=list(COLUMNS),
                                                filters=[("episode_index", "in", wanted)]) for f in files])
    except (pa.ArrowException, KeyError, OSError) as exc:
        raise ReplayError(f"{base}: cannot read {list(COLUMNS)} ({type(exc).__name__}: {exc})") from exc
    out = {}
    for name in COLUMNS:
        column = table[name].combine_chunks()
        if pa.types.is_list(column.type) or pa.types.is_large_list(column.type):
            flat = column.flatten().to_numpy(zero_copy_only=False).astype(np.float32)
            out[name] = flat.reshape(len(column), -1) if len(column) else flat.reshape(0, 0)
        else:
            out[name] = column.to_numpy(zero_copy_only=False)
    return out


# ---------------------------------------------------------------- the client
class ReplayClient:
    """The dataset behind the policy-client interface (`info`, `reset`,
    `get_action`), plus the two hooks the runner offers any client:
    `randomization(episode)` (the scene to reset to) and
    `observe(step, measurement)` (the scene after each applied action).

    A chunk is the next `n_action_steps` recorded rows; its meta carries no
    velocity, so the runner drives it exactly as it drives a served checkpoint's.
    """

    def __init__(self, dataset: ReplayDataset, n_action_steps: int, language_key: str) -> None:
        self.dataset, self.n, self.language_key = dataset, int(n_action_steps), language_key
        self.joints = z1_urdf.joint_names(True)
        self.episode: ReplayEpisode | None = None
        self.i, self.requests = 0, 0
        self.joint_errors: list = []
        self.command_errors: list = []
        self.cube_errors: list = []

    def info(self) -> dict:
        return {"policy": PREFIX + self.dataset.root, "embodiment_tag": "z1_sim_replay",
                "modality": {"video": [CAMERA_KEY], "state": [JOINTS_KEY], "action": [JOINTS_KEY],
                             "language": [self.language_key]},
                "action_horizon": self.n, "requests_served": self.requests,
                "vram": {"measured": False, "device": "none (recorded actions, no model)"}}

    def randomization(self, episode: int) -> dict:
        return self.dataset.randomization(episode)

    def begin_episode(self, randomization: dict) -> None:
        self.episode = self.dataset.by_index[int(randomization["episode_index"])]
        self.i = 0
        self.joint_errors, self.command_errors, self.cube_errors = [], [], []

    def reset(self) -> dict:
        return {}

    def get_action(self, observation: dict):
        rows = self.episode.action[self.i:self.i + self.n]
        if not len(rows):
            raise RuntimeError(f"episode {self.episode.dataset_index} has no recorded action at frame {self.i}")
        if len(rows) < self.n:  # the episode's tail: the runner stops at its last frame before the padding
            rows = np.concatenate([rows, np.repeat(rows[-1:], self.n - len(rows), axis=0)])
        self.i += self.n
        self.requests += 1
        return {JOINTS_KEY: rows[None].astype(np.float32)}, {}

    def observe(self, step: int, measurement: dict) -> None:
        """The scene after recorded action `step` was applied, against what the
        harvest measured after applying the same action."""
        episode = self.episode
        if episode is None or step >= len(episode.state):
            return
        q = np.asarray(measurement["joint_positions"], dtype=np.float64).reshape(-1)[:N_JOINTS]
        self.joint_errors.append(np.abs(q - episode.state[step]))
        self.command_errors.append(np.abs(episode.action[step] - q))
        if episode.env_state is not None and episode.env_state.shape[1] >= 3:
            cube = np.asarray(measurement["cube_0"], dtype=np.float64)[:3]
            self.cube_errors.append(float(np.linalg.norm(cube - episode.env_state[step, :3])))

    def episode_info(self) -> dict:
        episode = self.episode
        if episode is None:
            return {}
        out = {"dataset_episode_index": episode.dataset_index, "expert_success": episode.expert_success,
               "expert_final_goal_distance_m": episode.randomization.get("final_goal_distance_m"),
               "joints": list(self.joints), "frames_compared": len(self.joint_errors)}
        if not self.joint_errors:
            return out
        errors, commands = np.stack(self.joint_errors), np.stack(self.command_errors)
        n = len(errors)
        recorded = np.abs(episode.action[:n] - episode.state[:n])
        out.update(
            tracking_error_max_rad=[float(v) for v in errors.max(axis=0)],
            tracking_error_mean_rad=[float(v) for v in errors.mean(axis=0)],
            tracking_error_max_rad_all=float(errors.max()),
            tracking_error_mean_rad_all=float(errors.mean()),
            worst_frame=int(np.argmax(errors.max(axis=1))),
            # The whole trace, frames x joints: where along the episode the
            # replay left the recording, not only by how much.
            tracking_error_by_frame_rad=np.round(errors, 4).tolist(),
            # |command - measured|: how far the drives sat off their targets in
            # the replay, beside the same figure from the recorded episode.
            command_error_mean_rad=[float(v) for v in commands.mean(axis=0)],
            expert_command_error_mean_rad=[float(v) for v in recorded.mean(axis=0)])
        if self.cube_errors:
            out.update(cube_error_max_m=float(max(self.cube_errors)),
                       cube_error_final_m=float(self.cube_errors[-1]))
        return out

    def summary(self, records: list) -> dict:
        """The run's replay block: the dataset, and the tracking error over
        every episode that compared at least one frame (frame-weighted mean,
        max of maxima), per joint and overall."""
        blocks = [r.get("policy_info") or {} for r in records]
        blocks = [b for b in blocks if b.get("frames_compared") and "tracking_error_max_rad" in b]
        out = {**self.dataset.describe(), "episodes_tracked": len(blocks), "joints": list(self.joints),
               "tracking_error_rule": "|joint position measured after action[t] - recorded "
                                      "observation.state[t]|, rad; max = worst frame of any episode, "
                                      "mean = over all compared frames",
               "expert_success_rate": (sum(e.expert_success for e in self.dataset.episodes)
                                       / len(self.dataset.episodes)) if self.dataset.episodes else None,
               "tracking_error_max_rad": None, "tracking_error_mean_rad": None,
               "tracking_error_max_rad_all": None, "tracking_error_mean_rad_all": None,
               "cube_error_final_m_mean": None, "cube_error_max_m": None}
        if not blocks:
            return out
        weights = np.array([b["frames_compared"] for b in blocks], dtype=np.float64)
        maxima = np.array([b["tracking_error_max_rad"] for b in blocks]).max(axis=0)
        means = np.average(np.array([b["tracking_error_mean_rad"] for b in blocks]), axis=0, weights=weights)
        out.update(tracking_error_max_rad=[float(v) for v in maxima],
                   tracking_error_mean_rad=[float(v) for v in means],
                   tracking_error_max_rad_all=float(maxima.max()),
                   tracking_error_mean_rad_all=float(means.mean()))
        cubes = [b for b in blocks if "cube_error_final_m" in b]
        if cubes:
            out.update(cube_error_final_m_mean=float(np.mean([b["cube_error_final_m"] for b in cubes])),
                       cube_error_max_m=float(max(b["cube_error_max_m"] for b in cubes)))
        return out

    def close(self) -> None:
        pass


def tracking_metrics(block: dict | None) -> dict:
    """The replay block's numbers as flat tracking metrics (only measured ones)."""
    block = block or {}
    metrics = {"replay_episodes_tracked": block.get("episodes_tracked", 0)}
    for name, key in (("replay_tracking_error_max_rad", "tracking_error_max_rad_all"),
                      ("replay_tracking_error_mean_rad", "tracking_error_mean_rad_all"),
                      ("replay_expert_success_rate", "expert_success_rate"),
                      ("replay_cube_error_final_m_mean", "cube_error_final_m_mean"),
                      ("replay_cube_error_max_m", "cube_error_max_m")):
        if block.get(key) is not None:
            metrics[name] = round(float(block[key]), 6)
    for stat in ("max", "mean"):
        values = block.get(f"tracking_error_{stat}_rad")
        for joint, value in zip(block.get("joints") or [], values or []):
            metrics[f"replay_tracking_error_{stat}_rad_{joint}"] = round(float(value), 6)
    return metrics


# ------------------------------------------------------------ the fake harvest
def fake_harvest(episodes: int, frames: int, fps: int, run_seed: int = FAKE_SEED, env=None,
                 root: str = "fake-harvest (pick_place_fake.FakeSceneEnv)") -> ReplayDataset:
    """A dataset harvested from the KINEMATIC fake scene, in memory: the
    scripted expert driven frame by frame as `z1_harvest.record_episode` drives
    it (cube pose and joints as measured at the end of the previous frame), the
    commanded positions recorded as `action`, the measured ones as the state.
    Harvest episodes 0, 1, ... are run until `episodes` of them were placed.
    No Isaac, no file: the dry run's and the offline tests' dataset."""
    from pick_place_fake import FakeSceneEnv

    env = env or FakeSceneEnv()
    kinematics = pt.Z1Kinematics(gripper=True)
    out, index = [], 0
    while len([e for e in out if e.expert_success]) < episodes:
        if index >= episodes + 20:
            raise ReplayError(f"the fake expert placed fewer than {episodes} of {index} episodes")
        randomization = dr.sample(run_seed, index, n_cubes=2, task=ppt.TASK_KIND)
        cube, goal = randomization["cubes"][0], randomization["goal"]["position_m"]
        _, measurement = env.reset(randomization, 0)
        expert = ppt.PickPlaceExpert(kinematics, np.asarray(env.home, dtype=np.float32),
                                     cube["position_xy_m"], cube["yaw_rad"], cube["size_m"], goal, frames, fps)
        action = np.empty((frames, N_JOINTS), dtype=np.float32)
        state = np.empty((frames, N_JOINTS), dtype=np.float32)
        env_state = np.empty((frames, 17), dtype=np.float32)
        pose, q = np.asarray(measurement["cube_0"], dtype=np.float64), None
        for i in range(frames):
            action[i] = expert.step(i, pose, q)
            _, measurement = env.step(action[i], expert.velocity)
            pose = np.asarray(measurement["cube_0"], dtype=np.float64)
            q = np.asarray(measurement["joint_positions"], dtype=np.float64)
            state[i], env_state[i] = q, el.environment_state(measurement, goal)
        planar, _ = ppt.goal_distance(env_state[-1:], goal)
        randomization.update(success=bool(ppt.placed(env_state[-1:], goal)[0]),
                             final_goal_distance_m=float(planar[0]), final_phase=expert.phase)
        out.append(ReplayEpisode(index, randomization, action, state, env_state))
        index += 1
    good = [e for e in out if e.expert_success]
    return ReplayDataset(root, fps, good[:episodes], len(out), len(good), fake=True)
