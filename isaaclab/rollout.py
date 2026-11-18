"""Looking at a rollout: a per-step state trace and a video, for the Isaac Lab GPU checks.

Used by ``lift_eval.py`` (make isaaclab.eval ... --video) and ``z1_reach_check.py``
(make isaaclab.z1.reach ... --video), and read back by notebooks 03-05. Pure python at
import time (numpy / imageio are imported where they are used), so the notebooks and the
offline tests import it without Kit.

Trace (JSON, one file per run): the first few envs, one value per control step.

    {"trace_version": 1, "kind": "lift" | "z1_reach", "step_dt": 0.02, "envs": [0, 1, 2, 3],
     "steps": N, "series": {"object_z": [[env0, env1, ...] per step], ...}, "meta": {...}}

Video: frames of the Kit perspective camera (``env.render()`` with render_mode="rgb_array"),
aimed at env 0, written as H.264 mp4 through imageio-ffmpeg. A video is an EXTRA: a failed
render never changes a verdict, the error is recorded in the run's summary instead.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

TRACE_VERSION = 1
MAX_TRACE_ENVS = 4
KINDS = {
    # kind -> the series every trace of that kind carries (metres / radians)
    "lift": ("object_z", "goal_z", "object_ee_dist", "early_done"),
    "z1_reach": ("pos_err_m", "rot_err_rad", "jaw_rad", "gripper_cmd"),
}
VIDEO_SIZE = (640, 480)      # width, height
# Camera of the video, relative to env 0's origin (metres): eye, look-at.
CAMERAS = {
    "lift": ((1.55, 1.2, 0.85), (0.45, 0.0, 0.2)),
    "z1_reach": ((1.15, 0.95, 0.75), (0.25, 0.0, 0.2)),
}


class TraceError(ValueError):
    pass


class Trace:
    """Collects one row per control step for the first ``MAX_TRACE_ENVS`` envs."""

    def __init__(self, kind: str, step_dt: float, num_envs: int, meta: dict | None = None):
        if kind not in KINDS:
            raise TraceError(f"unknown trace kind {kind!r} (have {sorted(KINDS)})")
        if num_envs <= 0 or not step_dt > 0:
            raise TraceError("num_envs and step_dt must be positive")
        self.kind = kind
        self.step_dt = float(step_dt)
        self.envs = list(range(min(int(num_envs), MAX_TRACE_ENVS)))
        self.meta = dict(meta or {})
        self.series: dict[str, list[list[float]]] = {name: [] for name in KINDS[kind]}

    def add(self, **values) -> None:
        """One step. Each value is indexable by env (a list, numpy array or torch tensor
        over ALL envs) or a scalar that holds for every env."""
        if set(values) != set(self.series):
            raise TraceError(f"a {self.kind} step needs exactly {sorted(self.series)}, got {sorted(values)}")
        for name, v in values.items():
            row = [float(v[i]) if hasattr(v, "__getitem__") else float(v) for i in self.envs]
            self.series[name].append(row)

    def to_dict(self) -> dict:
        steps = len(next(iter(self.series.values())))
        return {"trace_version": TRACE_VERSION, "kind": self.kind, "step_dt": self.step_dt,
                "envs": self.envs, "steps": steps, "series": self.series, "meta": self.meta}

    def write(self, path: str | os.PathLike) -> Path:
        d = self.to_dict()
        problems = validate_trace(d)
        if problems:
            raise TraceError("; ".join(problems))
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(d, sort_keys=True) + "\n")
        return p


def validate_trace(d: dict) -> list[str]:
    """Problems of a trace dict ([] = well-formed)."""
    problems = []
    if not isinstance(d, dict):
        return ["the trace is not a JSON object"]
    if d.get("trace_version") != TRACE_VERSION:
        problems.append(f"trace_version is {d.get('trace_version')!r}, expected {TRACE_VERSION}")
    kind = d.get("kind")
    if kind not in KINDS:
        return problems + [f"unknown kind {kind!r}"]
    envs, steps, series = d.get("envs"), d.get("steps"), d.get("series")
    if not isinstance(envs, list) or not envs or len(envs) > MAX_TRACE_ENVS:
        problems.append(f"envs must list 1..{MAX_TRACE_ENVS} env indices")
        return problems
    if not isinstance(steps, int) or steps <= 0:
        problems.append("steps must be a positive integer (an empty trace shows nothing)")
        return problems
    if not isinstance(d.get("step_dt"), (int, float)) or not d["step_dt"] > 0:
        problems.append("step_dt must be > 0")
    if not isinstance(series, dict) or set(series) != set(KINDS[kind]):
        problems.append(f"series must be exactly {sorted(KINDS[kind])}")
        return problems
    for name, rows in series.items():
        if len(rows) != steps:
            problems.append(f"series {name!r} has {len(rows)} rows, expected {steps}")
            continue
        for t, row in enumerate(rows):
            if len(row) != len(envs):
                problems.append(f"series {name!r} step {t} has {len(row)} values, expected {len(envs)}")
                break
            if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in row):
                problems.append(f"series {name!r} step {t} holds a non-finite value")
                break
    return problems


def load_trace(path: str | os.PathLike) -> dict:
    d = json.loads(Path(path).read_text())
    problems = validate_trace(d)
    if problems:
        raise TraceError(f"{path}: " + "; ".join(problems))
    return d


def column(trace: dict, name: str, env_pos: int = 0) -> list[float]:
    """One env's time series (``env_pos`` indexes ``trace["envs"]``)."""
    return [row[env_pos] for row in trace["series"][name]]


def times(trace: dict) -> list[float]:
    """Time of each row in seconds: row k is the state AFTER control step k + 1."""
    return [(k + 1) * trace["step_dt"] for k in range(trace["steps"])]


def lift_final_episodes(trace: dict) -> list[dict]:
    """The traced envs' final state as ``lift_eval.score()`` episode dicts.

    The trace's last row is the step the evaluation scores (the last step before the
    time-out), so ``lift_eval.score(lift_final_episodes(trace))`` must agree with the
    summary's ``per_episode`` verdicts for these envs. ``goal_dist`` is not traced (it
    only feeds the stock-goal count, never the verdict) and is reported as NaN.
    """
    if trace.get("kind") != "lift":
        raise TraceError(f"not a lift trace: {trace.get('kind')!r}")
    tol = float(trace.get("meta", {}).get("height_tol", 0.01))
    episodes = []
    for pos, env in enumerate(trace["envs"]):
        z, goal = column(trace, "object_z", pos), column(trace, "goal_z", pos)
        early = column(trace, "early_done", pos)
        done_at = next((k for k, e in enumerate(early) if e), len(early))
        episodes.append({
            "env": env, "object_z": z[-1], "goal_z": goal[0],
            "object_ee_dist": column(trace, "object_ee_dist", pos)[-1], "goal_dist": float("nan"),
            "early_done": bool(early[-1]),
            "ever_at_height": any(abs(a - goal[0]) <= tol for a in z[:done_at]),
        })
    return episodes


def reach_final_errors(trace: dict, at_step: int) -> list[tuple[float, float]]:
    """(position error m, rotation error rad) of each traced env after control step ``at_step``
    (1-based: the reach is scored after ``reach_steps`` steps)."""
    if trace.get("kind") != "z1_reach":
        raise TraceError(f"not a z1_reach trace: {trace.get('kind')!r}")
    if not 1 <= at_step <= trace["steps"]:
        raise TraceError(f"step {at_step} outside 1..{trace['steps']}")
    return [(trace["series"]["pos_err_m"][at_step - 1][p], trace["series"]["rot_err_rad"][at_step - 1][p])
            for p in range(len(trace["envs"]))]


# --------------------------------------------------------------------------- #
# Video
# --------------------------------------------------------------------------- #

def camera_pose(kind: str, env_origin) -> tuple[list[float], list[float]]:
    """World-frame (eye, look-at) of the video camera for env 0 at ``env_origin``."""
    eye, lookat = CAMERAS[kind]
    o = [float(env_origin[i]) for i in range(3)]
    return [o[i] + eye[i] for i in range(3)], [o[i] + lookat[i] for i in range(3)]


def aim_camera(uenv, kind: str) -> tuple[list[float], list[float]]:
    """Point the Kit perspective camera (the one ``env.render()`` records) at env 0.

    Needs a running Kit and an env made with render_mode="rgb_array". The first render
    creates the capture and sets the view from the env's viewer config, so it comes first;
    its frame is a warm-up frame and is dropped.
    """
    from isaacsim.core.rendering_manager import ViewportManager

    origins = uenv.scene.env_origins
    origins = origins.torch if hasattr(origins, "torch") else origins
    eye, lookat = camera_pose(kind, origins[0].tolist())
    for _ in range(3):
        uenv.render()
    ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=eye, target=lookat)
    for _ in range(3):
        uenv.render()
    return eye, lookat


class FrameSink:
    """Keeps every ``every``-th RGB frame; drops the blank frames a renderer returns
    while it warms up. ``write()`` makes the mp4, ``filmstrip()`` a still overview."""

    def __init__(self, fps: float, every: int = 1):
        if every < 1 or not fps > 0:
            raise ValueError("every must be >= 1 and fps > 0")
        self.every = int(every)
        self.fps = float(fps) / self.every
        self.frames: list = []
        self.offered = 0
        self.blank = 0

    def offer(self, frame) -> bool:
        """True when the frame was kept."""
        import numpy as np

        self.offered += 1
        if (self.offered - 1) % self.every:
            return False
        if frame is None:
            self.blank += 1
            return False
        a = np.asarray(frame)
        if a.ndim != 3 or a.shape[2] < 3 or a.size == 0 or not a.any():
            self.blank += 1
            return False
        self.frames.append(np.ascontiguousarray(a[:, :, :3], dtype=np.uint8))
        return True

    def filmstrip(self, n: int = 6):
        """``n`` evenly spaced kept frames side by side at half size, (H/2, n*W/2, 3) uint8
        (a still overview small enough to keep next to a notebook)."""
        import numpy as np

        if not self.frames:
            raise ValueError("no frame was kept")
        n = max(1, min(int(n), len(self.frames)))
        idx = [round(i * (len(self.frames) - 1) / max(1, n - 1)) for i in range(n)]
        return np.concatenate([self.frames[i][::2, ::2] for i in idx], axis=1)

    def write(self, path: str | os.PathLike) -> dict:
        """Write the mp4 (and ``<path>.filmstrip.jpg``); returns what was written."""
        import imageio.v2 as imageio

        if not self.frames:
            raise ValueError(f"no frame was kept ({self.offered} offered, {self.blank} blank): nothing to write")
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        # macro_block_size=1: keep the frame size as rendered (640x480 is already a multiple of 16).
        with imageio.get_writer(p, fps=self.fps, codec="libx264", quality=7, macro_block_size=1,
                                pixelformat="yuv420p") as w:
            for f in self.frames:
                w.append_data(f)
        strip = p.with_name(p.name + ".filmstrip.jpg")
        imageio.imwrite(strip, self.filmstrip(), quality=85)
        h, w_ = self.frames[0].shape[:2]
        return {"path": str(p), "filmstrip": str(strip), "frames": len(self.frames), "fps": self.fps,
                "width": int(w_), "height": int(h), "blank_frames_dropped": self.blank,
                "bytes": p.stat().st_size, "sha256": sha256_file(p),
                "pixel_std": float(_pixel_std(self.frames))}


def _pixel_std(frames) -> float:
    """Std of the pixel values over time, averaged over pixels: ~0 means a frozen or
    uniform video (the camera saw nothing move), which a caller should not call a rollout."""
    import numpy as np

    stack = np.stack(frames[:: max(1, len(frames) // 16)]).astype(np.float32)
    return float(stack.std(axis=0).mean())


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sidecar_paths(out: str | os.PathLike) -> tuple[str, str]:
    """(video mp4, trace json) written next to a summary JSON ``out``."""
    base = str(out)
    base = base[:-5] if base.endswith(".json") else base
    return base + ".mp4", base + ".trace.json"
