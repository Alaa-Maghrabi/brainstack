#!/usr/bin/env python3
"""Offline tests for the Z1 harvest — everything that does not need a GPU.

The Isaac half of `z1_harvest.py` costs a container, a 5090 and minutes of Kit
boot. The two parts most likely to be silently wrong — the **LeRobot v3.0 layout**
and the **domain randomization actually varying** — need none of that, so they
are pinned here instead, against constants read out of the `lerobot==0.4.4`
wheel (see `lerobot_writer.py`).

Needs numpy, pandas and pyarrow only — no Isaac, Kit or GPU. The suite must
never import `z1_harvest` (it builds a `SimulationApp` at import);
`test_suite_stays_isaac_free` enforces that. The Isaac image installs all three.

    python isaac/test_harvest_offline.py      # or: pytest isaac/
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import domain_randomization as dr  # noqa: E402
import push_task as pt  # noqa: E402
import z1_urdf  # noqa: E402
from frames import FrameStream, _blank, parse_res, resize_rgb, to_rgb_uint8  # noqa: E402
from sim_arrays import as_float32, physics_backend  # noqa: E402
from lerobot_writer import (  # noqa: E402
    CODEBASE_VERSION,
    IMAGE_NAMES,
    LeRobotV3Writer,
    aggregate_stats,
    feature_stats,
    image_feature,
    image_stats,
)

FPS = 30
FRAMES = 24
EPISODES = 5
TASK = "sweep the workspace with the Z1 arm"
FEATURES = {
    "action": {"dtype": "float32", "shape": (6,), "names": z1_urdf.JOINT_NAMES},
    "observation.state": {"dtype": "float32", "shape": (12,), "names": None},
    "observation.environment_state": {"dtype": "float32", "shape": (7,), "names": None},
}


def _episode(seed: int, frames: int = FRAMES) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "action": rng.normal(size=(frames, 6)).astype(np.float32),
        "observation.state": rng.normal(size=(frames, 12)).astype(np.float32),
        "observation.environment_state": rng.normal(size=(frames, 7)).astype(np.float32),
    }


def _write_dataset(root: Path, episodes: int = EPISODES) -> tuple[dict, list]:
    writer = LeRobotV3Writer(root=root, fps=FPS, robot_type="unitree_z1_sim",
                             features=FEATURES, task=TASK)
    data = [_episode(i) for i in range(episodes)]
    for ep in data:
        writer.add_episode(ep)
    return writer.finalize(), data


# Non-square on purpose, so a height/width swap anywhere fails loudly.
IMG_KEY = "observation.images.harvest_camera"
IMG_H, IMG_W = 20, 32
IMAGE_FEATURES = {**FEATURES, IMG_KEY: image_feature(height=IMG_H, width=IMG_W)}


def _image_episode(seed: int, frames: int = FRAMES, h: int = IMG_H, w: int = IMG_W):
    """State as `_episode`, plus a per-frame image whose channels have
    different, known levels — non-uniform pixels, like a real render."""
    rng = np.random.default_rng(1000 + seed)
    img = rng.integers(0, 256, size=(frames, h, w, 3), dtype=np.uint8)
    img[..., 0] //= 2           # R in [0, 127]: channel stats must differ
    return {**_episode(seed, frames), IMG_KEY: img}


def _write_image_dataset(root: Path, episodes: int = EPISODES) -> tuple[dict, list]:
    writer = LeRobotV3Writer(root=root, fps=FPS, robot_type="unitree_z1_sim",
                             features=IMAGE_FEATURES, task=TASK)
    data = [_image_episode(i) for i in range(episodes)]
    for ep in data:
        writer.add_episode(ep)
    return writer.finalize(), data


# --------------------------------------------------------------- randomization
def test_randomization_varies_across_episodes():
    """Within ONE run: every episode gets its own draw.

    Named for what it covers. It used to be called `..._across_runs` while
    varying only `episode_index` inside a fixed `run_seed=0`, which is how a
    run-seed default of 0 survived review — the suite was green and the thing
    its name claimed was never tested (`t_6be1ad38`).
    """
    samples = [dr.sample(run_seed=0, episode_index=i) for i in range(5)]
    assert len({s["light_intensity_lux"] for s in samples}) == len(samples)
    assert len({s["table_friction"] for s in samples}) == len(samples)
    assert len({tuple(c["position_xy_m"]) for s in samples for c in s["cubes"]}) == 10
    assert len({c["mass_kg"] for s in samples for c in s["cubes"]}) == 10

    # ... and within the declared bounds, so "varies" never means "escaped".
    for s in samples:
        assert dr.LIGHT_INTENSITY_LUX[0] <= s["light_intensity_lux"] <= dr.LIGHT_INTENSITY_LUX[1]
        assert dr.TABLE_FRICTION[0] <= s["table_friction"] <= dr.TABLE_FRICTION[1]
        for c in s["cubes"]:
            assert dr.CUBE_X_M[0] <= c["position_xy_m"][0] <= dr.CUBE_X_M[1]
            assert dr.CUBE_Y_M[0] <= c["position_xy_m"][1] <= dr.CUBE_Y_M[1]
            assert dr.CUBE_MASS_KG[0] <= c["mass_kg"] <= dr.CUBE_MASS_KG[1]


def test_randomization_varies_across_runs():
    """Across RUNS: different run seeds give different scenes, episode for episode."""
    runs = [[dr.sample(run_seed=s, episode_index=i) for i in range(3)]
            for s in (11, 22, 33, 44)]

    for episode in range(3):
        across = [run[episode] for run in runs]
        assert len({s["light_intensity_lux"] for s in across}) == len(runs), episode
        assert len({s["table_friction"] for s in across}) == len(runs), episode
        assert len({tuple(c["position_xy_m"]) for s in across for c in s["cubes"]}) \
            == len(runs) * 2, episode
    # Different, not merely unequal in the last decimal: the lighting spread
    # across runs should be a visible fraction of the declared range.
    lights = [run[0]["light_intensity_lux"] for run in runs]
    spread = max(lights) - min(lights)
    assert spread > 0.1 * (dr.LIGHT_INTENSITY_LUX[1] - dr.LIGHT_INTENSITY_LUX[0]), lights


def test_default_run_seed_is_drawn_from_entropy():
    """The defect this replaced: an unset seed used to mean 0, so every run of
    the documented command produced byte-identical randomization."""
    seeds = {dr.resolve_run_seed(environ={})[0] for _ in range(8)}
    assert len(seeds) == 8, f"unset seed is not random: {seeds}"
    assert all(0 <= s < 2**32 for s in seeds)
    assert dr.resolve_run_seed(environ={})[1] == "entropy"

    # An explicit seed still wins — that is how a harvest is replayed.
    assert dr.resolve_run_seed(environ={dr.SEED_ENV: "1234"}) == (1234, "env")
    assert dr.resolve_run_seed(environ={dr.SEED_ENV: " 7 "}) == (7, "env")
    assert dr.resolve_run_seed(environ={dr.SEED_ENV: ""})[1] == "entropy"
    # A typo must not degrade quietly into an unreproducible "seeded" run.
    try:
        dr.resolve_run_seed(environ={dr.SEED_ENV: "banana"})
    except ValueError:
        pass
    else:
        raise AssertionError("a non-integer seed was accepted")


def test_two_default_runs_of_the_documented_command_differ():
    """The acceptance criterion, end to end and offline: run the harvest's own
    seed-selection plus sampling twice with nothing set, and compare the lines
    it would log."""
    def one_run(episodes=5):
        seed, source = dr.resolve_run_seed(environ={})
        assert source == "entropy"
        return [dr.summarize(dr.sample(seed, i)) for i in range(episodes)]

    first, second = one_run(), one_run()
    assert first != second
    assert not set(first) & set(second), "two default runs shared an episode draw"


def test_blank_frames_are_not_mistaken_for_renders():
    """The defect this replaced: the first real harvest saved four pure-black
    PNGs and counted them as captured sim frames, because an all-zero
    512x512x4 buffer is neither None nor size 0."""
    assert _blank(None)
    assert _blank(np.zeros((0, 0, 4), dtype=np.uint8))
    assert _blank(np.zeros((512, 512, 4), dtype=np.uint8))        # black
    assert _blank(np.full((512, 512, 4), 255, dtype=np.uint8))    # white
    assert _blank(np.zeros((8, 8, 3), dtype=np.float32))          # float annotator

    # One differing pixel is a render — the test is "carries no scene", not
    # "looks good".
    rendered = np.zeros((512, 512, 4), dtype=np.uint8)
    rendered[0, 0, 0] = 1
    assert not _blank(rendered)

    rng = np.random.default_rng(0)
    assert not _blank(rng.integers(0, 256, (64, 64, 4), dtype=np.uint8))


def test_gpu_physics_readbacks_become_float32_numpy():
    """GPU PhysX (torch backend) hands back CUDA tensors from every getter, and
    `np.asarray(cuda_tensor)` raises — the writer must still get float32 numpy."""

    class FakeCudaTensor:                       # torch.Tensor's readback surface
        def __init__(self, data):
            self._data = np.asarray(data, dtype=np.float64)
            self.moved = False

        def detach(self):
            return self

        def cpu(self):
            self.moved = True
            return self

        def numpy(self):
            assert self.moved, "read a CUDA tensor without .cpu() first"
            return self._data

        def __array__(self, *a, **k):            # what np.asarray would hit
            raise TypeError("can't convert cuda:0 device type tensor to numpy")

    class FakeWarpArray:
        def numpy(self):
            return np.arange(3, dtype=np.float64)

    for value in (FakeCudaTensor([0.1, 0.2, 0.3]), FakeWarpArray(),
                  np.array([0.1, 0.2, 0.3]), [0.1, 0.2, 0.3]):
        out = as_float32(value)
        assert isinstance(out, np.ndarray) and out.dtype == np.float32 and out.shape == (3,)

    assert physics_backend("") == ("torch", "cuda:0")           # default = GPU dynamics
    assert physics_backend("cuda") == ("torch", "cuda:0")
    assert physics_backend("CUDA:1") == ("torch", "cuda:1")
    assert physics_backend("cpu") == ("numpy", "cpu")
    try:
        physics_backend("gpu")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown physics device must be rejected, not run on CPU")


def test_suite_stays_isaac_free():
    """The suite's dependency set is numpy, pandas, pyarrow. Importing
    `z1_harvest` builds a SimulationApp, so it must never be imported here."""
    import ast

    banned = ("isaacsim", "omni", "carb", "pxr", "z1_harvest")
    for name in ("test_harvest_offline.py", "frames.py", "sim_arrays.py",
                 "domain_randomization.py", "z1_urdf.py", "lerobot_writer.py",
                 "push_task.py", "z1_scene.py"):
        tree = ast.parse((Path(__file__).parent / name).read_text())
        for node in ast.walk(tree):
            mods = ([a.name for a in node.names] if isinstance(node, ast.Import)
                    else [node.module or ""] if isinstance(node, ast.ImportFrom)
                    else [])
            for mod in mods:
                if mod.split(".")[0] in banned:
                    # lazy imports inside functions of non-suite modules are fine
                    # only if they are not at module level
                    top_level = node in tree.body
                    assert not top_level, f"{name} imports {mod} at module level"
                    assert name != "test_harvest_offline.py", f"{name} imports {mod}"
    leaked = sorted(m for m in sys.modules
                    if m.split(".")[0] in ("isaacsim", "omni", "carb", "pxr", "z1_harvest"))
    assert not leaked, f"suite dependencies pulled in Isaac modules: {leaked}"


def test_spawn_pose_rests_cube_on_table_at_its_yaw():
    """The one pose helper used both to author the cubes and to move them in
    place each episode: z = half the edge, unit scalar-first yaw quaternion."""
    for episode in range(4):
        for cube in dr.sample(11, episode)["cubes"]:
            position, orientation = dr.spawn_pose(cube)
            assert np.allclose(position[:2], cube["position_xy_m"])
            assert np.isclose(position[2], cube["size_m"] / 2.0)
            assert np.isclose(np.linalg.norm(orientation), 1.0)
            assert orientation[1] == orientation[2] == 0.0
            yaw = 2.0 * math.atan2(orientation[3], orientation[0])
            assert np.isclose(math.remainder(yaw - cube["yaw_rad"], 2 * math.pi), 0.0)


def test_harvest_keeps_one_stage_across_episodes():
    """Regression guard (M3, t_e7a6f132): rebuilding the stage per episode
    (`World.clear_instance()` + `create_new_stage()`) left the RTX render
    product black after episode 0, so only one episode ever got a frame. The
    World, stage and camera must be built once, outside the episode loop, and
    randomization applied in place. Read as source — importing z1_harvest
    would boot Kit."""
    import ast

    tree = ast.parse((Path(__file__).parent / "z1_harvest.py").read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    loops = [n for n in ast.walk(main) if isinstance(n, ast.For)]
    assert loops, "main() has no episode loop"

    def called(node):
        return {(c.func.attr if isinstance(c.func, ast.Attribute) else getattr(c.func, "id", ""))
                for c in ast.walk(node) if isinstance(c, ast.Call)}

    in_loop = set().union(*(called(loop) for loop in loops))
    for rebuild in ("clear_instance", "create_new_stage", "World", "add_camera", "build_scene"):
        assert rebuild not in in_loop, f"{rebuild}() runs inside the episode loop"
    assert {"create_new_stage", "World", "add_camera", "build_scene"} <= called(main)
    assert {"apply_randomization", "home_arm", "capture_frame"} <= in_loop


def test_randomization_is_reproducible():
    """Varying is only useful if a run can be replayed exactly."""
    assert dr.sample(7, 3) == dr.sample(7, 3)
    assert dr.sample(7, 3) != dr.sample(8, 3)
    assert dr.summarize(dr.sample(7, 3)).startswith("DR ep003 ")


# ----------------------------------------------------------------- eval splits
EVAL_AXES = ("light_intensity_lux", "table_friction", "cube_x_m", "cube_y_m")


def _strictly_inside(value: float, bounds) -> bool:
    return bounds[0] < value < bounds[1]


def _raises_value_error(call) -> bool:
    try:
        call()
    except ValueError:
        return True
    return False


def test_shift_ranges_lie_outside_the_training_ranges():
    """(a) Every shift band is disjoint from the open training interval of its
    axis: it ends at or below the training low, or starts at or above the
    training high. Touching the bound is allowed, overlapping is not."""
    assert dr.EVAL_SPLITS == ("id", "shift")
    assert set(dr.TRAIN_RANGES) == set(dr.SHIFT_RANGES) == set(EVAL_AXES)
    # TRAIN_RANGES is the harvest's own constants, not a second copy of them.
    assert dr.TRAIN_RANGES == {
        "light_intensity_lux": (dr.LIGHT_INTENSITY_LUX,),
        "table_friction": (dr.TABLE_FRICTION,),
        "cube_x_m": (dr.CUBE_X_M,),
        "cube_y_m": (dr.CUBE_Y_M,),
    }
    assert dr.SPLIT_RANGES["id"] is dr.TRAIN_RANGES
    assert dr.SPLIT_RANGES["shift"] is dr.SHIFT_RANGES
    for axis in EVAL_AXES:
        (t_lo, t_hi), = dr.TRAIN_RANGES[axis]
        bands = dr.SHIFT_RANGES[axis]
        assert bands, axis
        for lo, hi in bands:
            assert lo < hi, (axis, lo, hi)                      # a real interval
            assert hi <= t_lo or lo >= t_hi, (axis, (lo, hi), (t_lo, t_hi))
        # ... and the bands of one axis do not overlap each other.
        ordered = sorted(bands)
        assert all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:])), axis
    # Physical sanity, so "outside" never means "meaningless".
    assert all(lo > 0 for lo, _ in dr.SHIFT_RANGES["light_intensity_lux"])
    assert all(lo > 0 for lo, _ in dr.SHIFT_RANGES["table_friction"])


def test_shift_samples_fall_in_the_shift_bands_and_outside_training():
    """(a), on the draws themselves: what `sample_eval("shift")` returns is in
    a declared band and never strictly inside the training range."""
    seen = dict((axis, set()) for axis in EVAL_AXES)

    def band_of(axis, value):
        hits = [i for i, (lo, hi) in enumerate(dr.SHIFT_RANGES[axis]) if lo <= value <= hi]
        assert hits, (axis, value)
        seen[axis].add(hits[0])

    for index in range(4):
        run = dr.eval_run_seed(index)
        for episode in range(50):
            s = dr.sample_eval("shift", run, episode)
            assert s["split"] == "shift" and s["task"] == "push"
            band_of("light_intensity_lux", s["light_intensity_lux"])
            band_of("table_friction", s["table_friction"])
            assert not _strictly_inside(s["light_intensity_lux"], dr.LIGHT_INTENSITY_LUX)
            assert not _strictly_inside(s["table_friction"], dr.TABLE_FRICTION)
            for cube in s["cubes"]:
                x, y = cube["position_xy_m"]
                band_of("cube_x_m", x)
                assert not _strictly_inside(x, dr.CUBE_X_M)
                if "moved_for_push_m" in cube:
                    continue  # cube_1 stepped sideways out of the push corridor
                band_of("cube_y_m", y)
                assert not _strictly_inside(y, dr.CUBE_Y_M)
            # The pushed cube is never the one that is moved.
            assert "moved_for_push_m" not in s["cubes"][0]
    # Every band of every axis is actually drawn from (no dead band).
    for axis in EVAL_AXES:
        assert seen[axis] == set(range(len(dr.SHIFT_RANGES[axis]))), (axis, seen[axis])


def test_id_samples_lie_within_the_training_ranges():
    """(b) Split `id` draws every axis inside the harvest's ranges."""
    lights = []
    for index in range(4):
        run = dr.eval_run_seed(index)
        for episode in range(50):
            s = dr.sample_eval("id", run, episode)
            assert s["split"] == "id"
            lights.append(s["light_intensity_lux"])
            assert dr.LIGHT_INTENSITY_LUX[0] <= s["light_intensity_lux"] <= dr.LIGHT_INTENSITY_LUX[1]
            assert dr.TABLE_FRICTION[0] <= s["table_friction"] <= dr.TABLE_FRICTION[1]
            for cube in s["cubes"]:
                x, y = cube["position_xy_m"]
                assert dr.CUBE_X_M[0] <= x <= dr.CUBE_X_M[1]
                if "moved_for_push_m" not in cube:
                    assert dr.CUBE_Y_M[0] <= y <= dr.CUBE_Y_M[1]
                assert dr.CUBE_SIZE_M[0] <= cube["size_m"] <= dr.CUBE_SIZE_M[1]
                assert dr.CUBE_MASS_KG[0] <= cube["mass_kg"] <= dr.CUBE_MASS_KG[1]
            assert pt.GOAL_DX_M[0] <= s["goal"]["dx_m"] <= pt.GOAL_DX_M[1]
    # It covers the range rather than sitting in a corner of it.
    width = dr.LIGHT_INTENSITY_LUX[1] - dr.LIGHT_INTENSITY_LUX[0]
    assert max(lights) - min(lights) > 0.8 * width


def test_eval_seeds_are_disjoint_from_harvest_seeds():
    """(c) By range: harvest run and episode seeds are below 2**32, eval run
    and episode seeds are at or above it."""
    base = dr.EVAL_SEED_BASE
    assert base == 2 ** 32 and dr.EVAL_SEED_SPAN == 2 ** 32

    # Harvest run seeds: entropy draws are 32-bit ...
    for _ in range(200):
        seed, source = dr.resolve_run_seed(environ={})
        assert source == "entropy" and 0 <= seed < base and not dr.is_eval_seed(seed)
    # ... an explicit one at or above the eval base is refused ...
    for bad in (base, base + 1, dr.eval_run_seed(7), base + dr.EVAL_SEED_SPAN, 2 ** 40):
        try:
            dr.resolve_run_seed(environ={dr.SEED_ENV: str(bad)})
        except ValueError as exc:
            assert "eval seed namespace" in str(exc), exc
        else:
            raise AssertionError(f"harvest accepted the eval-namespace seed {bad}")
    # ... the largest harvest seed is still accepted, and a negative one can
    # never have produced an episode.
    assert dr.resolve_run_seed(environ={dr.SEED_ENV: str(base - 1)}) == (base - 1, "env")
    assert _raises_value_error(lambda: dr.sample(-1, 0))

    # Eval run seeds: always inside the namespace, whatever index is typed.
    assert dr.resolve_eval_seed(environ={}) == (base, "default")
    assert dr.resolve_eval_seed(environ={dr.EVAL_SEED_ENV: " 3 "}) == (base + 3, "env")
    assert dr.resolve_eval_seed(environ={dr.SEED_ENV: "5"}) == (base, "default")
    for index in (0, 1, 1234, 2 ** 32 - 1):
        assert dr.is_eval_seed(dr.eval_run_seed(index))
    assert _raises_value_error(lambda: dr.eval_run_seed(-1))
    assert _raises_value_error(lambda: dr.eval_run_seed(2 ** 32))
    assert _raises_value_error(lambda: dr.resolve_eval_seed(environ={dr.EVAL_SEED_ENV: "banana"}))

    # The seeds every documented harvest used, and a spread of others.
    harvest_runs = [0, 1, 7, 1234, 4219282005, base - 1]
    eval_runs = [dr.eval_run_seed(i) for i in (0, 1, 7, 1234, 4219282005, 2 ** 32 - 1)]
    assert not set(harvest_runs) & set(eval_runs)

    # Episode seeds: a harvest's is one uint32, an eval's is base + one uint32.
    harvest_eps = set(dr.episode_seed(r, e) for r in harvest_runs for e in range(200))
    eval_eps = set(dr.eval_episode_seed(r, e) for r in eval_runs for e in range(200))
    assert max(harvest_eps) < base <= min(eval_eps) and max(eval_eps) < 2 * base
    assert not harvest_eps & eval_eps
    for run in harvest_runs:
        assert dr.sample(run, 0)["episode_seed"] < base
    for run in eval_runs:
        for split in dr.EVAL_SPLITS:
            s = dr.sample_eval(split, run, 0)
            assert s["episode_seed"] >= base and s["run_seed"] == run

    # An eval cannot be run on a harvest seed (or an unknown split) by mistake.
    assert _raises_value_error(lambda: dr.sample_eval("id", 1, 0))
    assert _raises_value_error(lambda: dr.sample_eval("shift", base - 1, 0))
    assert _raises_value_error(lambda: dr.eval_episode_seed(4219282005, 0))
    assert _raises_value_error(lambda: dr.sample_eval("ood", base, 0))
    # Same typed number, different scene: index 1 is not harvest seed 1.
    assert dr.sample_eval("id", dr.eval_run_seed(1), 0)["cubes"] != dr.sample(1, 0, task="push")["cubes"]


def test_eval_splits_are_reproducible_and_paired():
    run = dr.eval_run_seed()
    for split in dr.EVAL_SPLITS:
        assert dr.sample_eval(split, run, 3) == dr.sample_eval(split, run, 3)
        assert dr.sample_eval(split, run, 3) != dr.sample_eval(split, run, 4)
        assert dr.sample_eval(split, run, 3) != dr.sample_eval(split, dr.eval_run_seed(1), 3)
        assert dr.summarize(dr.sample_eval(split, run, 3)).endswith(f" split={split}")
    # One draw per axis in both splits: the unshifted axes are the same episode.
    for episode in range(10):
        a, b = dr.sample_eval("id", run, episode), dr.sample_eval("shift", run, episode)
        assert a["episode_seed"] == b["episode_seed"]
        assert a["light_intensity_lux"] != b["light_intensity_lux"]
        assert a["table_friction"] != b["table_friction"]
        for ca, cb in zip(a["cubes"], b["cubes"]):
            for same in ("size_m", "mass_kg", "rgb", "yaw_rad"):
                assert ca[same] == cb[same], same
            assert ca["position_xy_m"] != cb["position_xy_m"]


def test_harvest_draws_are_unchanged_by_the_eval_splits():
    """The harvest must not move: these values were read from `sample` before
    the split code existed. A harvest dict also never grows a `split` key."""
    r = dr.sample(1, 0, task="push")
    assert "split" not in r and "split=" not in dr.summarize(r)
    assert r["episode_seed"] == 1835504127
    assert math.isclose(r["light_intensity_lux"], 2426.6217819680965, rel_tol=1e-12)
    assert math.isclose(r["table_friction"], 0.35792202728283096, rel_tol=1e-12)
    assert np.allclose(r["cubes"][0]["position_xy_m"],
                       [0.43484475924382815, -0.1438806246988507], rtol=1e-12, atol=0)
    assert math.isclose(r["cubes"][0]["mass_kg"], 0.06987766423283148, rel_tol=1e-12)
    sweep = dr.sample(1, 0)
    assert sweep["cubes"][0] == r["cubes"][0] and "goal" not in sweep


def test_shift_split_stays_a_solvable_push():
    """The shift moves the conditions, not the task: every shifted goal keeps
    the full push distance inside the reach cap, and the expert's own logic
    still solves the kinematic toy there."""
    for index in range(3):
        for episode in range(40):
            s = dr.sample_eval("shift", dr.eval_run_seed(index), episode)
            gx, gy, _ = s["goal"]["position_m"]
            assert pt.GOAL_DX_M[0] <= s["goal"]["dx_m"] <= pt.GOAL_DX_M[1]
            assert math.hypot(gx, gy) <= pt.GOAL_MAX_RADIUS_M + 1e-9, s["goal"]
    # The corners of the placement bands leave the goal sampler its whole range.
    for x in (dr.SHIFT_RANGES["cube_x_m"][0][0], dr.SHIFT_RANGES["cube_x_m"][-1][1]):
        for y in (dr.SHIFT_RANGES["cube_y_m"][0][0], dr.SHIFT_RANGES["cube_y_m"][-1][1]):
            assert math.hypot(x + pt.GOAL_DX_M[1], y) <= pt.GOAL_MAX_RADIUS_M, (x, y)
    kin = pt.Z1Kinematics()
    for episode in range(8):
        s = dr.sample_eval("shift", dr.eval_run_seed(), episode)
        expert, cube, r, commands, lowest = _toy_push(0, episode, sample=s)
        dist = np.linalg.norm(cube - np.array(r["goal"]["position_m"][:2]))
        assert dist <= pt.SUCCESS_TOL_M, (episode, dist)
        assert expert.hover_err < 2e-3 and expert.phase == "hold", episode
        assert (commands >= kin.lower - 1e-6).all() and (commands <= kin.upper + 1e-6).all()
        assert np.abs(np.diff(commands, axis=0)).max() < 0.12, episode
        assert lowest > -0.005, (episode, lowest)


# ------------------------------------------------------------------- z1 import
def _check_cylinder(link, radius, length, xyz, rpy):
    """The added collision on `link` must be the derived cylinder, not any shape."""
    name = link.get("name")
    cyl = link.find("collision/geometry/cylinder")
    origin = link.find("collision/origin")
    assert cyl is not None, f"{name}: no added collision cylinder"
    assert np.isclose(float(cyl.get("radius")), radius), (name, cyl.get("radius"))
    assert np.isclose(float(cyl.get("length")), length), (name, cyl.get("length"))
    assert np.allclose([float(v) for v in origin.get("xyz").split()], xyz), (name, origin.get("xyz"))
    assert np.allclose([float(v) for v in origin.get("rpy").split()], rpy), (name, origin.get("rpy"))


def test_urdf_prepare_is_self_contained():
    import xml.etree.ElementTree as ET

    with tempfile.TemporaryDirectory() as tmp:
        path, gaps = z1_urdf.prepare_urdf(tmp)
        root = ET.parse(path).getroot()

        unresolved = [m.get("filename") for m in root.iter("mesh")
                      if m.get("filename", "").startswith("package://")]
        assert not unresolved, f"URDF still needs a ROS workspace: {unresolved}"

        revolute = [j.get("name") for j in root.findall("joint") if j.get("type") == "revolute"]
        assert revolute == z1_urdf.JOINT_NAMES, revolute
        # The physics must survive the rewrite — collisions are what make this
        # a usable arm rather than a kinematic drawing. link01 and link05 ship
        # without any, so the rewrite patches each with a derived cylinder and
        # reports it.
        collisions = sum(len(link.findall("collision")) for link in root.findall("link"))
        assert collisions == 10, collisions
        assert gaps["links_visuals_substituted"] == ["link00", "link01", "link02",
                                                     "link03", "link04", "link05",
                                                     "link06"]
        assert gaps["links_left_invisible"] == []
        assert gaps["links_collision_added"] == ["link01", "link05"]
        assert gaps["links_without_collision"] == []

        # The patched cylinders must be the derived ones: length and centre from
        # the joint origins each link spans, radius from the neighbouring links,
        # rpy rotating the cylinder's +Z axis onto the link axis.
        links = {link.get("name"): link for link in root.findall("link")}
        _check_cylinder(links["link01"], radius=0.0325, length=0.045,
                        xyz=(0.0, 0.0, 0.0225), rpy=(0.0, 0.0, 0.0))
        _check_cylinder(links["link05"], radius=0.0325, length=0.0492,
                        xyz=(0.0246, 0.0, 0.0), rpy=(0.0, math.pi / 2, 0.0))


def test_joint_limits_match_unitrees_urdf():
    limits = z1_urdf.joint_limits()
    assert set(limits) == set(z1_urdf.JOINT_NAMES)
    assert np.isclose(limits["joint2"][0], 0.0)
    assert np.isclose(limits["joint2"][1], 2.9670597283903604)
    for lo, hi in limits.values():
        assert lo < hi


# ------------------------------------------------------------ the Z1 gripper
# sha256 of what prepare_urdf() wrote BEFORE the gripper option existed (10430
# bytes, same on host python 3.12.3 and the image's 3.12.13). gripper=False
# must keep writing exactly this, or every cached 6-DoF USD key changes.
ARM_ONLY_PREPARED_SHA256 = "310dd035c846c052886db7bb39158dbfb4658ef98d7395499efc5b0781056ebb"
VENDORED_SHA256 = {
    "z1.urdf": "8c065e6c8ba910c4fa01d3f5261541f54b864af97bdd98388d8a9f5ddd8e6833",
    "z1_gripper.urdf.fragment": "3766b9424894cc773849bfac4849afcf08f56fd97c59a1a6ca813c05f705e148",
    "z1_gripper_collision.json": "601c08901e7b3a376a9fa84ea8521292490127ad0680d82e701c85e3d62241d0",
}


def _sha256(path):
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_vendored_z1_assets_match_provenance():
    """z1.urdf is never edited in place, and the gripper files are the ones
    PROVENANCE.md records — both the constant here and the document must move
    together with the bytes."""
    assets = z1_urdf.VENDORED_URDF.parent
    provenance = (assets / "PROVENANCE.md").read_text()
    for name, digest in VENDORED_SHA256.items():
        assert _sha256(assets / name) == digest, name
        assert digest in provenance, f"PROVENANCE.md does not record {name}'s sha256"
    assert "f10d1c6add85785542fed20fc5e3b4e66a13f64b" in provenance


def test_no_gripper_output_is_byte_identical_to_before():
    with tempfile.TemporaryDirectory() as tmp:
        default, gaps = z1_urdf.prepare_urdf(Path(tmp) / "a")
        explicit, gaps_explicit = z1_urdf.prepare_urdf(Path(tmp) / "b", gripper=False)
        assert _sha256(default) == ARM_ONLY_PREPARED_SHA256
        assert default.read_bytes() == explicit.read_bytes()
        assert gaps == gaps_explicit
        assert sorted(gaps) == ["links_collision_added", "links_left_invisible",
                                "links_visuals_substituted", "links_without_collision",
                                "mesh_root", "source"], sorted(gaps)
    assert z1_urdf.joint_names() == z1_urdf.JOINT_NAMES


def test_gripper_urdf_has_seven_joints_and_complete_gripper_links():
    import xml.etree.ElementTree as ET

    with tempfile.TemporaryDirectory() as tmp:
        path, gaps = z1_urdf.prepare_urdf(tmp, gripper=True)
        root = ET.parse(path).getroot()

    moving = [j.get("name") for j in root.findall("joint") if j.get("type") != "fixed"]
    assert moving == z1_urdf.joint_names(gripper=True), moving
    assert len(moving) == 7 and moving[-1] == z1_urdf.GRIPPER_JOINT_NAME == "jointGripper"

    joints = {j.get("name"): j for j in root.findall("joint")}
    grip = joints["jointGripper"]
    assert grip.get("type") == "revolute"
    assert grip.find("parent").get("link") == "gripperStator"
    assert grip.find("child").get("link") == "gripperMover"
    limit = grip.find("limit")
    values = {k: float(limit.get(k)) for k in ("lower", "upper", "effort", "velocity")}
    assert all(math.isfinite(v) for v in values.values()), values
    # Unitree's numbers: -90 deg (open) .. 0 (closed), 30 N.m, 3.1415 rad/s.
    assert np.isclose(values["lower"], -math.pi / 2) and values["upper"] == 0.0
    assert values["lower"] < values["upper"]
    assert values["effort"] == 30.0 and np.isclose(values["velocity"], 3.1415)
    # The gripper hangs off the LAST arm link, through a fixed mount.
    mount = joints["gripperStator"]
    assert mount.get("type") == "fixed"
    assert mount.find("parent").get("link") == "link06"
    assert mount.find("child").get("link") == "gripperStator"

    links = {link.get("name"): link for link in root.findall("link")}
    assert gaps["gripper"] is True
    assert gaps["gripper_links"] == z1_urdf.GRIPPER_LINK_NAMES == ["gripperStator", "gripperMover"]
    for name in z1_urdf.GRIPPER_LINK_NAMES:
        link = links[name]
        assert float(link.find("inertial/mass").get("value")) > 0, name
        collisions = link.findall("collision")
        assert len(collisions) >= 1, name
        for collision in collisions:
            # mesh-only upstream -> measured boxes, each with a real volume
            size = [float(v) for v in collision.find("geometry/box").get("size").split()]
            assert len(size) == 3 and all(0.001 < v < 0.2 for v in size), (name, size)
        assert link.findall("visual"), name
    assert np.isclose(float(links["gripperStator"].find("inertial/mass").get("value")), 0.52603655)
    assert np.isclose(float(links["gripperMover"].find("inertial/mass").get("value")), 0.27621302)

    # Nothing in the file may still need a ROS workspace or a mesh on disk.
    assert not [m.get("filename") for m in root.iter("mesh")]
    assert gaps["links_collision_substituted"] == ["gripperStator", "gripperMover"]
    assert gaps["links_visuals_substituted"][-2:] == ["gripperStator", "gripperMover"]
    assert gaps["links_collision_added"] == ["link01", "link05"]
    assert gaps["links_without_collision"] == [] and gaps["links_left_invisible"] == []
    # The arm half is untouched: same 10 arm collisions as without the gripper.
    arm = sum(len(links[n].findall("collision")) for n in links if n.startswith("link"))
    assert arm == 10, arm


def test_gripper_boxes_are_the_measured_ones_and_the_pads_meet_when_closed():
    import xml.etree.ElementTree as ET

    measured = json.loads(z1_urdf.GRIPPER_COLLISION.read_text())["links"]
    with tempfile.TemporaryDirectory() as tmp:
        path, _ = z1_urdf.prepare_urdf(tmp, gripper=True)
        root = ET.parse(path).getroot()
    links = {link.get("name"): link for link in root.findall("link")}
    boxes = {}
    for name in z1_urdf.GRIPPER_LINK_NAMES:
        boxes[name] = [([float(v) for v in c.find("origin").get("xyz").split()],
                        [float(v) for v in c.find("geometry/box").get("size").split()])
                       for c in links[name].findall("collision")]
        assert len(boxes[name]) == len(measured[name]["boxes"]) == 3, name
        for (xyz, size), box in zip(boxes[name], measured[name]["boxes"]):
            assert np.allclose(xyz, box["xyz"]) and np.allclose(size, box["size"]), name

    # At joint = 0 (closed) the mover's pad sits on the stator's pad: the last
    # box of each is the pad, the joint is 0.049 m along the stator's X, and
    # the two faces must coincide (0.2 mm = the boxes' rounding) over the same
    # X range — otherwise "closed" would leave a gap or start interpenetrated.
    joint_x = float(next(j for j in root.findall("joint") if j.get("name") == "jointGripper")
                    .find("origin").get("xyz").split()[0])
    (s_xyz, s_size), (m_xyz, m_size) = boxes["gripperStator"][-1], boxes["gripperMover"][-1]
    stator_top = s_xyz[2] + s_size[2] / 2
    mover_bottom = m_xyz[2] - m_size[2] / 2
    assert abs(stator_top - mover_bottom) <= 2e-4, (stator_top, mover_bottom)
    assert np.isclose(s_xyz[0], joint_x + m_xyz[0]) and np.isclose(s_size[0], m_size[0])


def test_gripper_keeps_real_collision_meshes_when_mesh_root_has_them():
    """With Unitree's z1_description on disk the collision meshes stay; the
    boxes are only the fallback for a mesh that cannot be loaded."""
    import xml.etree.ElementTree as ET

    with tempfile.TemporaryDirectory() as tmp:
        mesh_root = Path(tmp) / "z1_description"
        (mesh_root / "meshes" / "collision").mkdir(parents=True)
        for name in ("z1_GripperStator.STL", "z1_GripperMover.STL"):
            (mesh_root / "meshes" / "collision" / name).write_bytes(b"stl")
        path, gaps = z1_urdf.prepare_urdf(Path(tmp) / "out", mesh_root=mesh_root, gripper=True)
        root = ET.parse(path).getroot()
    assert gaps["links_collision_substituted"] == []
    kept = sorted(m.get("filename").rsplit("/", 1)[1]
                  for m in root.findall("link/collision/geometry/mesh"))
    assert kept == ["z1_GripperMover.STL", "z1_GripperStator.STL"], kept


def test_gripper_fragment_refuses_an_arm_it_does_not_fit():
    """Grafting twice (or onto a URDF whose last link is not the fragment's
    parent) must raise, not write a robot Unitree never shipped."""
    with tempfile.TemporaryDirectory() as tmp:
        with_gripper, _ = z1_urdf.prepare_urdf(Path(tmp) / "a", gripper=True)
        try:
            z1_urdf.prepare_urdf(Path(tmp) / "b", src=with_gripper, gripper=True)
        except ValueError as exc:
            assert "gripper" in str(exc)
        else:
            raise AssertionError("a second gripper was grafted onto the first")


# ------------------------------------------------------------ dataset schema
def test_dataset_layout_and_info():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        info, _ = _write_dataset(root)

        for rel in ("meta/info.json", "meta/stats.json", "meta/tasks.parquet",
                    "meta/episodes/chunk-000/file-000.parquet",
                    "data/chunk-000/file-000.parquet"):
            assert (root / rel).exists(), f"missing {rel}"

        assert info["codebase_version"] == CODEBASE_VERSION == "v3.0"
        assert info["total_episodes"] == EPISODES
        assert info["total_frames"] == EPISODES * FRAMES
        assert info["total_tasks"] == 1
        assert info["splits"] == {"train": f"0:{EPISODES}"}
        assert info["fps"] == FPS
        assert info["video_path"] is None          # state-only harvest
        assert info["data_path"] == "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"

        on_disk = json.loads((root / "meta/info.json").read_text())
        assert on_disk == info
        # LeRobot adds these five itself; a dataset without them is unreadable.
        for key in ("timestamp", "frame_index", "episode_index", "index", "task_index"):
            assert on_disk["features"][key]["shape"] == [1]
        assert on_disk["features"]["action"]["shape"] == [6]
        assert on_disk["features"]["action"]["names"] == z1_urdf.JOINT_NAMES


def test_data_parquet_types_and_indices():
    import pyarrow as pa
    import pyarrow.parquet as pq

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_dataset(root)
        table = pq.read_table(root / "data/chunk-000/file-000.parquet")

        assert table.num_rows == EPISODES * FRAMES
        # shape (1,) -> scalar, shape (n,) -> list. Getting this backwards is
        # the difference between a dataset LeRobot loads and one it rejects.
        # Checked through pyarrow's type predicates, not `str(type)` — the
        # printed name of a list's child changed between pyarrow releases
        # ("item" -> "element") and that is not what this test is about.
        types = {f.name: f.type for f in table.schema}
        assert pa.types.is_float32(types["timestamp"])
        assert pa.types.is_int64(types["frame_index"])
        for key in ("action", "observation.state", "observation.environment_state"):
            assert pa.types.is_list(types[key]), key
            assert pa.types.is_float32(types[key].value_type), key

        cols = table.to_pydict()
        assert cols["index"] == list(range(EPISODES * FRAMES))
        assert cols["episode_index"] == [e for e in range(EPISODES) for _ in range(FRAMES)]
        assert cols["frame_index"][:FRAMES] == list(range(FRAMES))
        assert cols["frame_index"][FRAMES] == 0            # resets per episode
        assert np.allclose(cols["timestamp"][:3], [0.0, 1 / FPS, 2 / FPS])
        assert set(cols["task_index"]) == {0}
        assert len(cols["action"][0]) == 6 and len(cols["observation.state"][0]) == 12


def test_episode_metadata_and_tasks():
    import pandas as pd
    import pyarrow.parquet as pq

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_dataset(root)
        eps = pq.read_table(root / "meta/episodes/chunk-000/file-000.parquet").to_pydict()

        for key in ("episode_index", "tasks", "length", "data/chunk_index",
                    "data/file_index", "dataset_from_index", "dataset_to_index",
                    "meta/episodes/chunk_index", "meta/episodes/file_index"):
            assert key in eps, f"episodes parquet is missing {key}"
        assert eps["episode_index"] == list(range(EPISODES))
        assert eps["length"] == [FRAMES] * EPISODES
        assert eps["tasks"] == [[TASK]] * EPISODES
        # from/to must tile the frame table exactly — LeRobot slices with them.
        assert eps["dataset_from_index"] == [i * FRAMES for i in range(EPISODES)]
        assert eps["dataset_to_index"] == [(i + 1) * FRAMES for i in range(EPISODES)]
        assert "stats/action/mean" in eps and "stats/action/q50" in eps
        assert len(eps["stats/action/mean"][0]) == 6

        tasks = pd.read_parquet(root / "meta/tasks.parquet")
        assert list(tasks.index) == [TASK]
        assert tasks.loc[TASK, "task_index"] == 0


def test_stats_aggregate_to_the_true_values():
    """The aggregation is the one piece of maths here that can be wrong quietly:
    per-episode stats are merged, never recomputed over the whole dataset."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_dataset(root)
        stats = json.loads((root / "meta/stats.json").read_text())

        every = np.concatenate([_episode(i)["action"] for i in range(EPISODES)])
        assert np.allclose(stats["action"]["mean"], every.mean(axis=0), atol=1e-6)
        assert np.allclose(stats["action"]["std"], every.std(axis=0), atol=1e-6)
        assert np.allclose(stats["action"]["min"], every.min(axis=0), atol=1e-6)
        assert np.allclose(stats["action"]["max"], every.max(axis=0), atol=1e-6)
        assert stats["action"]["count"] == [EPISODES * FRAMES]
        assert len(stats["observation.state"]["mean"]) == 12
        assert len(stats["timestamp"]["mean"]) == 1


def test_feature_stats_shapes_follow_lerobot():
    vector = feature_stats(np.arange(20, dtype=np.float32).reshape(10, 2))
    scalar = feature_stats(np.arange(10, dtype=np.float32))
    assert vector["mean"].shape == (2,) and scalar["mean"].shape == (1,)
    assert list(vector["count"]) == [10]

    merged = aggregate_stats([{"f": vector}, {"f": vector}])["f"]
    assert list(merged["count"]) == [20]
    # Merging a feature with itself must be a no-op on every stat but count.
    assert np.allclose(merged["mean"], vector["mean"])
    assert np.allclose(merged["std"], vector["std"])
    assert np.allclose(merged["q50"], vector["q50"])


def test_writer_rejects_malformed_episodes():
    with tempfile.TemporaryDirectory() as tmp:
        writer = LeRobotV3Writer(root=Path(tmp), fps=FPS, robot_type="x",
                                 features=FEATURES, task=TASK)
        for bad, why in (
            ({k: v for k, v in _episode(0).items() if k != "action"}, "missing feature"),
            ({**_episode(0), "action": np.zeros((2, 6), dtype=np.float32)}, "ragged lengths"),
            ({k: v[:0] for k, v in _episode(0).items()}, "zero frames"),
        ):
            try:
                writer.add_episode(bad)
            except ValueError:
                continue
            raise AssertionError(f"writer accepted an episode with {why}")


# ------------------------------------------------------------ camera images
def test_image_feature_info_and_column_type():
    """`observation.images.*` is `dtype: image`, shape [H, W, 3], names
    [height, width, channels]; its parquet column is the HF `datasets.Image`
    storage struct {bytes: binary, path: string} — no video, no ffmpeg."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        info, _ = _write_image_dataset(root)
        on_disk = json.loads((root / "meta/info.json").read_text())
        assert on_disk == info
        ft = on_disk["features"][IMG_KEY]
        assert ft == {"dtype": "image", "shape": [IMG_H, IMG_W, 3], "names": IMAGE_NAMES}
        assert IMAGE_NAMES == ["height", "width", "channels"]
        assert on_disk["video_path"] is None

        col = pq.read_table(root / "data/chunk-000/file-000.parquet").schema.field(IMG_KEY).type
        assert pa.types.is_struct(col), col
        fields = {col.field(i).name: col.field(i).type for i in range(col.num_fields)}
        assert set(fields) == {"bytes", "path"}, fields
        assert pa.types.is_binary(fields["bytes"]) and pa.types.is_string(fields["path"])


def test_image_bytes_decode_to_the_recorded_frames():
    """Every row's bytes are a PNG that decodes to exactly the (H, W, 3) uint8
    frame recorded at that index (lossless), with path None."""
    import io

    import pyarrow.parquet as pq
    from PIL import Image

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _, data = _write_image_dataset(root)
        rows = pq.read_table(root / "data/chunk-000/file-000.parquet").to_pydict()
        assert len(rows[IMG_KEY]) == EPISODES * FRAMES
        expected = np.concatenate([ep[IMG_KEY] for ep in data])
        for i in (0, 1, FRAMES - 1, FRAMES, EPISODES * FRAMES - 1):
            cell = rows[IMG_KEY][i]
            assert cell["path"] is None
            assert cell["bytes"][:8] == b"\x89PNG\r\n\x1a\n", "not PNG bytes"
            img = Image.open(io.BytesIO(cell["bytes"]))
            assert img.mode == "RGB"
            pixels = np.asarray(img)
            assert pixels.shape == (IMG_H, IMG_W, 3) and pixels.dtype == np.uint8
            assert np.array_equal(pixels, expected[i]), f"row {i} decodes to another frame"


def test_image_stats_are_per_channel_3x1x1():
    """LeRobot's `_validate_stat_value` rejects image stats not shaped (3, 1, 1)
    and normalises them to [0, 1]; the values must also be the true channel
    stats, aggregated across episodes, in stats.json AND the episodes parquet."""
    import pyarrow.parquet as pq

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _, data = _write_image_dataset(root)
        stats = json.loads((root / "meta/stats.json").read_text())[IMG_KEY]
        every = np.concatenate([ep[IMG_KEY] for ep in data]).astype(np.float64) / 255.0
        for key in ("min", "max", "mean", "std", "q01", "q10", "q50", "q90", "q99"):
            value = np.asarray(stats[key])
            assert value.shape == (3, 1, 1), (key, value.shape)
            assert (0.0 <= value).all() and (value <= 1.0).all(), key
        # FRAMES < 100, so LeRobot's sampler keeps every frame: exact match.
        assert np.allclose(np.asarray(stats["mean"]).reshape(3), every.mean(axis=(0, 1, 2)))
        assert np.allclose(np.asarray(stats["std"]).reshape(3), every.std(axis=(0, 1, 2)))
        assert np.allclose(np.asarray(stats["max"]).reshape(3), every.max(axis=(0, 1, 2)))
        assert stats["max"][0][0][0] <= 127 / 255 + 1e-9 < stats["max"][1][0][0]  # R halved
        assert stats["count"] == [EPISODES * FRAMES]
        # Vector stats are untouched by the change: still flat (n,).
        assert len(json.loads((root / "meta/stats.json").read_text())["action"]["mean"]) == 6

        eps = pq.read_table(root / "meta/episodes/chunk-000/file-000.parquet").to_pydict()
        ep_mean = np.asarray(eps[f"stats/{IMG_KEY}/mean"][0])
        assert ep_mean.shape == (3, 1, 1), ep_mean.shape
        assert np.allclose(ep_mean.reshape(3),
                           data[0][IMG_KEY].astype(np.float64).mean(axis=(0, 1, 2)) / 255.0)
        assert eps[f"stats/{IMG_KEY}/count"] == [[FRAMES]] * EPISODES
        assert len(eps["stats/action/mean"][0]) == 6


def test_image_stats_sample_and_downsample_like_lerobot():
    """Above 100 frames LeRobot samples (count < T); a >= 300 px frame is
    strided down — the count and shape must follow, not the raw size."""
    rng = np.random.default_rng(3)
    big = rng.integers(0, 256, size=(120, 512, 512, 3), dtype=np.uint8)
    s = image_stats(big)
    assert list(s["count"]) == [100]           # estimate_num_samples(120) = 100
    assert all(v.shape == (3, 1, 1) for k, v in s.items() if k != "count")
    merged = aggregate_stats([{IMG_KEY: s}, {IMG_KEY: s}])[IMG_KEY]
    assert merged["mean"].shape == (3, 1, 1) and list(merged["count"]) == [200]
    assert np.allclose(merged["mean"], s["mean"]) and np.allclose(merged["std"], s["std"])


def test_mixed_state_and_image_layout():
    """Adding the image key must not disturb the state columns: same types,
    same indices, same values as a state-only dataset of the same episodes."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        _write_dataset(Path(a))
        _write_image_dataset(Path(b))
        plain = pq.read_table(Path(a) / "data/chunk-000/file-000.parquet")
        mixed = pq.read_table(Path(b) / "data/chunk-000/file-000.parquet")
        assert set(mixed.column_names) == set(plain.column_names) | {IMG_KEY}
        for name in plain.column_names:
            assert mixed.schema.field(name).type == plain.schema.field(name).type, name
            assert mixed.column(name).to_pylist() == plain.column(name).to_pylist(), name
        assert pa.types.is_list(mixed.schema.field("action").type)
        assert pa.types.is_int64(mixed.schema.field("index").type)
        info = json.loads((Path(b) / "meta/info.json").read_text())
        assert info["total_frames"] == EPISODES * FRAMES
        assert info["features"]["action"]["shape"] == [6]


def test_writer_rejects_malformed_images():
    for bad_ft in ({"dtype": "image", "shape": (IMG_H, IMG_W), "names": IMAGE_NAMES},
                   {"dtype": "image", "shape": (IMG_H, IMG_W, 4), "names": IMAGE_NAMES},
                   {"dtype": "image", "shape": (IMG_H, IMG_W, 3), "names": None},
                   {"dtype": "video", "shape": (IMG_H, IMG_W, 3), "names": IMAGE_NAMES},
                   {"dtype": "float32", "shape": (2, 3), "names": None}):
        try:
            LeRobotV3Writer(root="/nonexistent", fps=FPS, robot_type="x",
                            features={**FEATURES, IMG_KEY: bad_ft}, task=TASK)
        except ValueError:
            continue
        raise AssertionError(f"writer accepted feature {bad_ft}")

    with tempfile.TemporaryDirectory() as tmp:
        writer = LeRobotV3Writer(root=Path(tmp), fps=FPS, robot_type="x",
                                 features=IMAGE_FEATURES, task=TASK)
        good = _image_episode(0)
        for bad, why in (
            ({**good, IMG_KEY: good[IMG_KEY].astype(np.float32)}, "float pixels"),
            ({**good, IMG_KEY: good[IMG_KEY][:, :, :IMG_H]}, "wrong width"),
            ({**good, IMG_KEY: good[IMG_KEY].transpose(0, 2, 1, 3)}, "H/W swapped"),
            ({k: v for k, v in good.items() if k != IMG_KEY}, "missing image"),
        ):
            try:
                writer.add_episode(bad)
            except ValueError:
                continue
            raise AssertionError(f"writer accepted an episode with {why}")


def test_frame_helpers():
    """Annotator output -> dataset frame: RGBA/float/tensor to uint8 RGB, area
    resize, WxH parsing."""
    assert parse_res("256x256") == (256, 256)
    assert parse_res("320x240") == (320, 240) and parse_res("128") == (128, 128)
    for bad in ("", "0x256", "256x", "axb", "1x2x3", "-4x4"):
        try:
            parse_res(bad)
        except ValueError:
            continue
        raise AssertionError(f"parse_res accepted {bad!r}")

    rgba = np.zeros((8, 6, 4), dtype=np.uint8)
    rgba[..., 3] = 255
    assert to_rgb_uint8(rgba).shape == (8, 6, 3)
    assert to_rgb_uint8(np.ones((8, 6, 3), dtype=np.float32)).max() == 255

    class FakeTensor:
        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return np.full((4, 4, 4), 7, dtype=np.uint8)

    assert to_rgb_uint8(FakeTensor()).shape == (4, 4, 3)

    frame = np.zeros((512, 512, 3), dtype=np.uint8)
    frame[:, 256:] = 200                     # left dark, right bright
    small = resize_rgb(frame, 256, 256)
    assert small.shape == (256, 256, 3) and small.dtype == np.uint8
    assert small[:, :127].max() == 0 and small[:, 129:].min() == 200
    assert resize_rgb(frame, 512, 512) is frame
    assert resize_rgb(frame, 320, 240).shape == (240, 320, 3)    # WxH order


def test_frame_stream_never_writes_a_blank_frame():
    """A blank readback mid-episode repeats the previous image (counted);
    leading blanks take the rest-pose frame; no good frame at all is an error."""
    def img(v):
        a = np.zeros((16, 16, 3), dtype=np.uint8)
        a[0, 0] = v
        a[1:, :] = v // 2
        return a

    black = np.zeros((16, 16, 4), dtype=np.uint8)
    s = FrameStream(4, 8, 8, fallback=img(200))
    for i, rgb in enumerate((black, img(100), None, img(50))):
        s.add(i, rgb)
    out = s.result()
    assert out.shape == (4, 8, 8, 3) and s.repeated == 2
    assert np.array_equal(out[0], resize_rgb(img(200), 8, 8))   # rest-pose fallback
    assert np.array_equal(out[2], out[1])                       # repeated previous
    assert not any(_blank(f) for f in out)

    s = FrameStream(3, 16, 16)
    for i, rgb in enumerate((None, img(10), img(20))):
        s.add(i, rgb)
    assert np.array_equal(s.result()[0], img(10))               # back-filled

    s = FrameStream(2, 16, 16)
    s.add(0, None)
    s.add(1, black)
    try:
        s.result()
    except RuntimeError:
        pass
    else:
        raise AssertionError("an episode with no usable frame produced pixels")


def test_harvest_decides_the_image_feature_once():
    """Features are fixed at writer construction, so the camera probe and the
    writer must run once, before the episode loop, probe first — never per
    episode (that would yield a dataset whose episodes disagree on keys)."""
    import ast

    source = (Path(__file__).parent / "z1_harvest.py").read_text()
    tree = ast.parse(source)
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    loop = next(n for n in ast.walk(main) if isinstance(n, ast.For))

    def calls(node, name):
        return [c for c in ast.walk(node) if isinstance(c, ast.Call)
                and (getattr(c.func, "id", None) == name or getattr(c.func, "attr", None) == name)]

    in_loop = {id(c) for c in ast.walk(loop)}
    probe, writer = calls(main, "probe_camera"), calls(main, "LeRobotV3Writer")
    assert len(probe) == 1 and len(writer) == 1, (len(probe), len(writer))
    assert id(probe[0]) not in in_loop and id(writer[0]) not in in_loop
    assert probe[0].lineno < writer[0].lineno < loop.lineno
    # Probe after the rest pose is read: it steps physics.
    home = next(n for n in ast.walk(main) if isinstance(n, ast.Assign)
                and any(getattr(t, "id", None) == "home" for t in n.targets))
    assert home.lineno < probe[0].lineno
    # The image key and the state-only message both exist, and the sidecar
    # stale-frame removal (wm.rollout.sim relies on it) survives.
    assert '"observation.images.harvest_camera"' in source
    assert "image feature: dropped" in source
    assert "frame_path.unlink()" in source and '"sim_frames"' in source
    # Recording renders: record_episode gets the camera.
    rec = calls(loop, "record_episode")
    assert rec and any(k.arg == "camera" for k in rec[0].keywords)


# ------------------------------------------------------------------ push task
def _push_episode(seed: int, frames: int = FRAMES) -> dict[str, np.ndarray]:
    """A push-schema episode whose cube_0 slides onto the goal at the end."""
    rng = np.random.default_rng(seed)
    goal = np.array([0.5, 0.1, 0.025])
    env = rng.normal(size=(frames, 17)).astype(np.float32) * 0.01
    env[:, :2] = np.linspace([0.35, 0.1], goal[:2], frames)
    env[:, 14:] = goal
    data = {"action": rng.normal(size=(frames, 6)).astype(np.float32),
            "observation.state": rng.normal(size=(frames, 12)).astype(np.float32),
            "observation.environment_state": env}
    data.update(pt.episode_labels(env, goal))
    return data


def _write_push_dataset(root: Path, episodes: int = EPISODES) -> tuple[dict, list]:
    writer = LeRobotV3Writer(root=root, fps=FPS, robot_type="unitree_z1_sim",
                             features=pt.harvest_features("push"), task=pt.TASK_PUSH)
    data = [_push_episode(100 + i) for i in range(episodes)]
    for ep in data:
        writer.add_episode(ep)
    return writer.finalize(), data


def test_sweep_schema_is_unchanged():
    """`--task sweep` must keep writing the schema every earlier harvest wrote
    (z1_sim_sweep_v0, regression 043): no labels, environment_state = cube_0's 7."""
    features = pt.harvest_features("sweep", z1_urdf.JOINT_NAMES)
    assert list(features) == ["action", "observation.state", "observation.environment_state"]
    assert features["observation.environment_state"] == {
        "dtype": "float32", "shape": (7,),
        "names": ["cube_0.x", "cube_0.y", "cube_0.z", "cube_0.qw", "cube_0.qx",
                  "cube_0.qy", "cube_0.qz"]}
    assert features["observation.state"]["names"][:2] == ["joint1.pos", "joint2.pos"]
    assert features["action"] == {"dtype": "float32", "shape": (6,), "names": z1_urdf.JOINT_NAMES}
    assert pt.TASK_TEXT["sweep"] == TASK


def test_push_schema_is_a_superset_with_17_named_env_columns():
    push, sweep = pt.harvest_features("push"), pt.harvest_features("sweep")
    assert set(sweep) < set(push)
    assert push["action"] == sweep["action"] and push["observation.state"] == sweep["observation.state"]
    env = push["observation.environment_state"]
    assert env["shape"] == (17,) and len(env["names"]) == 17 == len(set(env["names"]))
    assert env["names"][:7] == sweep["observation.environment_state"]["names"]
    assert env["names"][7:14] == [f"cube_1.{k}" for k in ("x", "y", "z", "qw", "qx", "qy", "qz")]
    assert env["names"][14:] == ["goal.x", "goal.y", "goal.z"]
    assert {k: push[k]["dtype"] for k in push if k.startswith("next.")} == {
        "next.reward": "float32", "next.success": "bool", "next.done": "bool"}
    assert all(push[k]["shape"] == (1,) for k in push if k.startswith("next."))


def test_bool_features_are_bool_parquet_columns():
    """next.success / next.done must land as Arrow bool (datasets.Value('bool')),
    not the int64 every non-float32 dtype used to fall back to."""
    import pyarrow.parquet as pq

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        info, data = _write_push_dataset(root)
        assert info["features"]["next.success"] == {"dtype": "bool", "shape": [1], "names": None}
        table = pq.read_table(root / "data/chunk-000/file-000.parquet")
        schema = {f.name: str(f.type) for f in table.schema}
        assert schema["next.success"] == "bool" and schema["next.done"] == "bool", schema
        assert schema["next.reward"] == "float"
        assert schema["observation.environment_state"].startswith("list<")
        success = table.column("next.success").to_pylist()
        done = table.column("next.done").to_pylist()
        assert success == np.concatenate([d["next.success"] for d in data]).tolist()
        assert sum(done) == EPISODES and all(done[(i + 1) * FRAMES - 1] for i in range(EPISODES))
        assert all(success[(i + 1) * FRAMES - 1] for i in range(EPISODES))
        stats = json.loads((root / "meta/stats.json").read_text())
        assert stats["next.success"]["max"] == [1.0] and stats["next.done"]["min"] == [0.0]
        assert len(table.column("observation.environment_state")[0].as_py()) == 17


def test_push_labels_reward_success_done():
    goal = [0.5, 0.0, 0.03]
    env = np.zeros((4, 17), dtype=np.float32)
    env[:, 0] = [0.30, 0.40, 0.48, 0.49]
    env[:, 2] = 0.9  # z is ignored: the distance is planar
    labels = pt.episode_labels(env, goal)
    assert labels["next.reward"].dtype == np.float32
    assert np.allclose(labels["next.reward"], [-0.20, -0.10, -0.02, -0.01], atol=1e-6)
    assert labels["next.success"].dtype == np.bool_
    assert labels["next.success"].tolist() == [False, False, True, True]
    assert labels["next.done"].tolist() == [False, False, False, True]
    line, ok, final = pt.summarize_episode(3, env, goal)
    assert ok and np.isclose(final, 0.01) and "SUCCESS" in line and "0.010 m" in line


def test_goal_axis_is_sampled_per_episode_inside_reach():
    """The 5th DR axis: +0.10..+0.20 m along +x from cube_0, same y, inside the
    reach, resting height, varying across episodes and replayable."""
    goals = []
    for seed in range(6):
        for episode in range(8):
            r = dr.sample(seed, episode, task="push")
            c0, goal = r["cubes"][0], r["goal"]
            gx, gy, gz = goal["position_m"]
            assert pt.GOAL_DX_M[0] <= goal["dx_m"] <= pt.GOAL_DX_M[1] + 1e-12, goal
            assert np.isclose(gx - c0["position_xy_m"][0], goal["dx_m"])
            assert gy == c0["position_xy_m"][1] and np.isclose(gz, c0["size_m"] / 2)
            assert math.hypot(gx, gy) <= pt.GOAL_MAX_RADIUS_M + 1e-9
            assert f"goal@({gx:.3f},{gy:.3f})" in dr.summarize(r)
            goals.append((gx, gy))
    assert len(set(goals)) == len(goals)
    assert dr.sample(3, 2, task="push") == dr.sample(3, 2, task="push")
    try:
        dr.sample(1, 0, task="pick")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown task must be rejected")


def test_sweep_draws_are_unchanged_by_the_goal_axis():
    """Sweep stays byte-for-byte: seed 1 episode 0 is the canonical
    z1_sim_sweep_v0 sidecar's first row, and the push task draws the same
    light / friction / cube_0 (the goal comes after, from the same stream)."""
    sweep = dr.sample(1, 0)
    assert "goal" not in sweep and "task" not in sweep
    assert sweep["episode_seed"] == 1835504127
    assert sweep["light_intensity_lux"] == 2426.6217819680965
    assert sweep["table_friction"] == 0.35792202728283096
    assert sweep["cubes"][0]["position_xy_m"] == [0.43484475924382815, -0.1438806246988507]
    assert sweep["cubes"][1]["position_xy_m"] == [0.28501662961048246, 9.863941056381664e-05]
    for seed, episode in [(1, 0), (5, 3), (42, 7)]:
        s, p = dr.sample(seed, episode), dr.sample(seed, episode, task="push")
        assert p["cubes"][0] == s["cubes"][0]
        for key in ("episode_seed", "light_intensity_lux", "table_friction"):
            assert p[key] == s[key]


def test_push_keeps_cube_1_out_of_the_corridor():
    moved = 0
    for seed in range(10):
        for episode in range(10):
            r = dr.sample(seed, episode, task="push")
            c0, c1 = r["cubes"]
            reach = (c0["size_m"] + c1["size_m"]) / 2 + pt.CORRIDOR_HALF_WIDTH_M
            x_lo = c0["position_xy_m"][0] - c0["size_m"] - pt.CORRIDOR_BEHIND_M
            x_hi = r["goal"]["position_m"][0] + c0["size_m"] + 0.03
            x1, y1 = c1["position_xy_m"]
            assert not (x_lo <= x1 <= x_hi and abs(y1 - c0["position_xy_m"][1]) < reach), r
            moved += "moved_for_push_m" in c1
    assert 0 < moved < 100


def test_task_knob_and_default_root():
    assert pt.resolve_task({}) == ("push", "/data/lerobot/brainstack/z1_sim_push_v0")
    assert pt.resolve_task({"Z1_HARVEST_TASK": "sweep"}) == (
        "sweep", "/data/lerobot/brainstack/z1_sim_sweep_v0")
    assert pt.resolve_task({"Z1_HARVEST_TASK": "sweep", "Z1_HARVEST_ROOT": ""})[1].endswith("sweep_v0")
    assert pt.resolve_task({"Z1_HARVEST_ROOT": "/data/x"}) == ("push", "/data/x")
    try:
        pt.resolve_task({"Z1_HARVEST_TASK": "pick"})
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown Z1_HARVEST_TASK must be rejected")
    source = (Path(__file__).parent / "z1_harvest.py").read_text()
    assert "pt.resolve_task(os.environ)" in source and "Z1_HARVEST_TASK" in source
    assert "task success: {successes}/{EPISODES}" in source


def test_z1_kinematics_match_the_urdf_chain():
    """FK at zero = the sum of the URDF joint origins (all rpy 0), the tool tip
    is link06's collision cylinder end, and the Jacobian matches finite
    differences."""
    kin = pt.Z1Kinematics()
    link06 = np.array([0.0, 0.0, 0.0585]) + [0, 0, 0.045] + [-0.35, 0, 0] + [0.218, 0, 0.057] \
        + [0.07, 0, 0] + [0.0492, 0, 0]
    assert np.allclose(kin.link06_position(np.zeros(6)), link06)
    tip, axis = kin.tool(np.zeros(6))
    assert np.allclose(tip, link06 + [0.051, 0, 0]) and np.allclose(axis, [1, 0, 0])
    assert kin.tool_radius == 0.0325
    assert np.allclose(kin.lower, [z1_urdf.joint_limits()[n][0] for n in z1_urdf.JOINT_NAMES])
    q = np.array([0.3, 1.5, -1.0, 0.2, -0.4, 0.7])
    J, tip, _ = kin.jacobian(q)
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = 1e-6
        assert np.allclose((kin.tool(q + dq)[0] - tip) / 1e-6, J[:3, i], atol=1e-4)


def _toy_push(seed: int, episode: int, frames: int = 120, slip: float = 0.0,
              gripper: bool = False, sample: dict | None = None):
    """The expert against a perfectly tracking arm and a quasi-static cube
    (a disk the tool's disk shoves out of its way). `slip` turns that fraction
    of each shove sideways — a yawed cube sliding along its face normal."""
    kin = pt.Z1Kinematics(gripper=gripper)
    r = dr.sample(seed, episode, task="push") if sample is None else sample
    c0 = r["cubes"][0]
    cube = np.array(c0["position_xy_m"], dtype=float)
    expert = pt.PushExpert(kin, np.zeros(6), cube, c0["size_m"], r["goal"]["position_m"], frames, 30)
    lowest, commands = np.inf, []
    for i in range(frames):
        q = expert.step(i, cube)
        commands.append(q)
        tip, axis = kin.tool(q)
        # Lowest point of the tool's end face: its rim, r * sin(tilt) below the tip.
        rim = tip[2] - kin.tool_envelope_radius * math.sqrt(max(1.0 - axis[2] ** 2, 0.0))
        lowest = min(lowest, rim, *[T[2, 3] for T in kin.frames(q)])
        reach = expert.contact(tip[:2])  # the expert's own contact model
        if tip[2] < c0["size_m"]:
            gap = cube - tip[:2]
            if np.linalg.norm(gap) < reach:
                new = tip[:2] + gap / np.linalg.norm(gap) * reach
                moved = new - cube
                cube = new + slip * np.array([-moved[1], moved[0]])
    return expert, cube, r, np.array(commands), lowest


def test_push_expert_reapproaches_a_sliding_cube():
    """GPU finding (t_0ff46c33): a yawed cube slides along its face normal and
    steering from behind cannot bring it back — 5/10 misses at 5-7 cm. The
    expert must detect the lateral drift, back off, lift, re-approach behind
    the cube on a fresh line, and still finish within tolerance in the push
    task's default frame budget."""
    frames = pt.DEFAULT_FRAMES["push"]
    assert frames >= 150
    hits, reapproached = 0, 0
    for seed, episode in [(1, e) for e in range(5)] + [(2, 1), (3, 4)]:
        expert, cube, r, commands, lowest = _toy_push(seed, episode, frames=frames, slip=0.3)
        dist = np.linalg.norm(cube - np.array(r["goal"]["position_m"][:2]))
        hits += dist <= pt.SUCCESS_TOL_M + 0.01
        reapproached += expert.reapproaches > 0
        assert expert.reapproaches <= pt.MAX_REAPPROACHES
        assert commands.shape == (frames, 6) and lowest > -0.005
        assert np.abs(np.diff(commands, axis=0)).max() < 0.15
    assert reapproached >= 5, reapproached
    assert hits >= 5, hits


def test_push_expert_solves_the_kinematic_toy():
    """The expert's logic, without physics: every sampled episode ends with
    cube_0 inside the tolerance, the commands respect the joint limits and
    stay continuous, and no link frame dips below the table."""
    kin = pt.Z1Kinematics()
    for seed, episode in [(1, e) for e in range(5)] + [(7, 0), (7, 3), (19, 2)]:
        expert, cube, r, commands, lowest = _toy_push(seed, episode)
        dist = np.linalg.norm(cube - np.array(r["goal"]["position_m"][:2]))
        assert dist <= pt.SUCCESS_TOL_M, (seed, episode, dist)
        assert np.linalg.norm(cube - r["cubes"][0]["position_xy_m"]) >= 0.05
        assert expert.hover_err < 2e-3 and expert.phase == "hold"
        assert expert.reapproaches == 0  # a cube that tracks its push line needs none
        assert commands.dtype == np.float32 and commands.shape == (120, 6)
        assert (commands >= kin.lower - 1e-6).all() and (commands <= kin.upper + 1e-6).all()
        assert np.abs(np.diff(commands, axis=0)).max() < 0.12  # rad per 1/30 s frame
        assert lowest > -0.005, (seed, episode, lowest)


# ------------------------------------------------------------------- gripper
GRIPPER_JOINTS = z1_urdf.JOINT_NAMES + ["jointGripper"]


def _gripper_episode(seed: int, frames: int = FRAMES) -> dict[str, np.ndarray]:
    """A 7-joint push episode whose jaw (index 6) opens and closes."""
    rng = np.random.default_rng(seed)
    data = _push_episode(seed, frames)
    jaw = np.array([pt.gripper_gesture(i, FPS)[0] for i in range(frames)], dtype=np.float32)
    data["action"] = np.column_stack([data["action"], jaw])
    data["observation.state"] = np.column_stack(
        [rng.normal(size=(frames, 6)).astype(np.float32), jaw * 0.9])
    data["observation.velocity"] = rng.normal(size=(frames, 7)).astype(np.float32)
    return data


def test_gripper_flag_is_off_by_default_and_gets_its_own_root():
    """Z1_GRIPPER unset/0 must leave the task, the root and therefore every
    in-flight 6-DoF dataset alone; on, the default root is a different dataset
    (a 7-joint schema must never be written over z1_sim_push_v0)."""
    for off in ({}, {"Z1_GRIPPER": ""}, {"Z1_GRIPPER": "0"}, {"Z1_GRIPPER": "false"},
                {"Z1_GRIPPER": "no"}, {"Z1_GRIPPER": "off"}):
        assert pt.resolve_gripper(off) is False, off
        assert pt.resolve_task(off) == ("push", "/data/lerobot/brainstack/z1_sim_push_v0")
    for on in ({"Z1_GRIPPER": "1"}, {"Z1_GRIPPER": "true"}, {"Z1_GRIPPER": "YES"}):
        assert pt.resolve_gripper(on) is True, on
    assert pt.resolve_task({"Z1_GRIPPER": "1"}) == (
        "push", "/data/lerobot/brainstack/z1_sim_push_gripper_v0")
    assert pt.resolve_task({"Z1_GRIPPER": "1", "Z1_HARVEST_TASK": "sweep"}) == (
        "sweep", "/data/lerobot/brainstack/z1_sim_sweep_gripper_v0")
    assert pt.resolve_task({"Z1_GRIPPER": "1", "Z1_HARVEST_ROOT": "/data/x"}) == ("push", "/data/x")
    assert not set(pt.GRIPPER_ROOTS.values()) & set(pt.DEFAULT_ROOTS.values())
    # The harvest must actually route the flag to the URDF, the schema and the expert.
    source = (Path(__file__).parent / "z1_harvest.py").read_text()
    for wired in ("GRIPPER = pt.resolve_gripper(os.environ)",
                  "JOINTS = z1_urdf.joint_names(GRIPPER)",
                  "gripper=GRIPPER)",                                  # ensure_z1_usd
                  "pt.harvest_features(TASK_KIND, JOINTS, gripper=GRIPPER)",
                  "pt.Z1Kinematics(gripper=GRIPPER)",
                  "z1_urdf.joint_limits(gripper=GRIPPER)",
                  "pt.gripper_gesture(i, FPS)",
                  "set_gripper_drive(z1)"):
        assert wired in source, wired


def test_schema_without_gripper_is_the_six_dof_one():
    """The no-flag features, spelled out: any drift here is a schema change for
    every dataset already harvested."""
    names = z1_urdf.JOINT_NAMES
    for task in ("push", "sweep"):
        features = pt.harvest_features(task, names)
        assert features == pt.harvest_features(task, names, gripper=False)
        assert features["action"] == {"dtype": "float32", "shape": (6,), "names": names}
        assert features["observation.state"] == {
            "dtype": "float32", "shape": (12,),
            "names": [f"{n}.pos" for n in names] + [f"{n}.vel" for n in names]}
        assert "observation.velocity" not in features
    assert list(pt.harvest_features("push")) == [
        "action", "observation.state", "observation.environment_state",
        "next.reward", "next.success", "next.done"]


def test_gripper_schema_is_seven_dim_with_named_joints():
    """With the gripper: action and observation.state are both (7,), joint for
    joint, `jointGripper` at index 6; velocities move to observation.velocity;
    everything else (environment_state, labels) is the 6-DoF push schema."""
    assert z1_urdf.joint_names(True) == GRIPPER_JOINTS
    for task in ("push", "sweep"):
        base = pt.harvest_features(task)
        features = pt.harvest_features(task, z1_urdf.joint_names(True), gripper=True)
        assert features == pt.harvest_features(task, gripper=True)  # names default to the arm's
        assert features["action"] == {"dtype": "float32", "shape": (7,), "names": GRIPPER_JOINTS}
        assert features["observation.state"] == {
            "dtype": "float32", "shape": (7,), "names": [f"{n}.pos" for n in GRIPPER_JOINTS]}
        assert features["observation.velocity"] == {
            "dtype": "float32", "shape": (7,), "names": [f"{n}.vel" for n in GRIPPER_JOINTS]}
        assert features["action"]["names"][6] == z1_urdf.GRIPPER_JOINT_NAME
        assert set(features) - set(base) == {"observation.velocity"}
        for key in set(base) - {"action", "observation.state"}:
            assert features[key] == base[key], key


def test_six_and_seven_dim_datasets_write_their_own_shapes():
    """The writer end to end, both schemas: info.json states the shape and the
    joint names, the parquet list columns have that length, the stats too, and
    the jaw column of the 7-dim dataset really varies."""
    import pyarrow.parquet as pq

    def write(root, features, episode):
        writer = LeRobotV3Writer(root=root, fps=FPS, robot_type="unitree_z1_sim",
                                 features=features, task=pt.TASK_PUSH)
        data = [episode(200 + i) for i in range(2)]
        for ep in data:
            writer.add_episode(ep)
        info = writer.finalize()
        assert info == json.loads((root / "meta" / "info.json").read_text())
        table = pq.read_table(root / "data" / "chunk-000" / "file-000.parquet")
        stats = json.loads((root / "meta" / "stats.json").read_text())
        return info["features"], table, stats, data

    with tempfile.TemporaryDirectory() as tmp:
        six, table, stats, _ = write(Path(tmp) / "six", pt.harvest_features("push"), _push_episode)
        assert six["action"] == {"dtype": "float32", "shape": [6], "names": z1_urdf.JOINT_NAMES}
        assert six["observation.state"]["shape"] == [12]
        assert "observation.velocity" not in six and "observation.velocity" not in table.column_names
        assert {len(row) for row in table.column("action").to_pylist()} == {6}
        assert {len(row) for row in table.column("observation.state").to_pylist()} == {12}
        assert len(stats["action"]["mean"]) == 6 and len(stats["observation.state"]["mean"]) == 12

        seven, table, stats, data = write(Path(tmp) / "seven",
                                          pt.harvest_features("push", gripper=True), _gripper_episode)
        assert seven["action"] == {"dtype": "float32", "shape": [7], "names": GRIPPER_JOINTS}
        assert seven["observation.state"] == {
            "dtype": "float32", "shape": [7], "names": [f"{n}.pos" for n in GRIPPER_JOINTS]}
        assert seven["observation.velocity"]["shape"] == [7]
        assert seven["observation.environment_state"]["shape"] == [17]
        for key in ("action", "observation.state", "observation.velocity"):
            assert {len(row) for row in table.column(key).to_pylist()} == {7}, key
            assert len(stats[key]["min"]) == 7 and stats[key]["count"] == [2 * FRAMES]
        state = np.array(table.column("observation.state").to_pylist(), dtype=np.float32)
        assert np.allclose(state, np.concatenate([ep["observation.state"] for ep in data]))
        assert state[:, 6].max() - state[:, 6].min() > 0.5
        assert stats["observation.state"]["max"][6] - stats["observation.state"]["min"][6] > 0.5

        # An episode without the velocity key is refused by the 7-dim schema.
        writer = LeRobotV3Writer(root=Path(tmp) / "bad", fps=FPS, robot_type="unitree_z1_sim",
                                 features=pt.harvest_features("push", gripper=True),
                                 task=pt.TASK_PUSH)
        try:
            writer.add_episode(_push_episode(1))
        except ValueError as exc:
            assert "observation.velocity" in str(exc)
        else:
            raise AssertionError("an episode without observation.velocity must be rejected")
        # ... and so is a 6-wide action or state: never padded, never truncated.
        for key in ("action", "observation.state"):
            try:
                writer.add_episode({**_gripper_episode(1), key: _gripper_episode(1)[key][:, :6]})
            except ValueError as exc:
                assert key in str(exc) and "(7,)" in str(exc), exc
            else:
                raise AssertionError(f"a (T, 6) {key} must be rejected by the (7,) schema")


def test_gripper_gesture_opens_and_closes_within_the_joint_limits():
    """The scripted jaw command: closed at the start, opens to GRIPPER_OPEN_RAD
    mid-approach, closed again before the tool descends and for the rest of the
    episode; inside the URDF limits and no faster than the joint allows."""
    fps = 30
    approach = int(round(pt.APPROACH_S * fps))
    lower, upper = z1_urdf.joint_limits(gripper=True)[z1_urdf.GRIPPER_JOINT_NAME]
    assert (lower, upper) == (-math.pi / 2, 0.0)
    assert list(z1_urdf.joint_limits()) == z1_urdf.JOINT_NAMES      # default: the arm only
    assert list(z1_urdf.joint_limits(gripper=True)) == GRIPPER_JOINTS
    pos = np.array([pt.gripper_gesture(i, fps)[0] for i in range(pt.DEFAULT_FRAMES["push"])])
    rate = np.array([pt.gripper_gesture(i, fps)[1] for i in range(pt.DEFAULT_FRAMES["push"])])
    assert lower < pt.GRIPPER_OPEN_RAD < -0.5
    assert (pos >= lower).all() and (pos <= upper).all()
    assert abs(pos[0]) < 0.02 and np.isclose(pos.min(), pt.GRIPPER_OPEN_RAD, atol=0.01)
    assert int(pos.argmin()) in (approach // 2 - 1, approach // 2)
    assert (pos[approach - 1:] == 0.0).all() and (rate[approach:] == 0.0).all()
    assert np.allclose(np.diff(pos) * fps, rate[1:])               # rate = the command's own slope
    assert np.abs(rate).max() < 3.1415                              # the URDF velocity limit
    assert pt.GRIPPER_STIFFNESS > 0 and pt.GRIPPER_DAMPING > 0
    assert (pt.GRIPPER_STIFFNESS, pt.GRIPPER_DAMPING) != (z1_urdf.USD_STIFFNESS, z1_urdf.USD_DAMPING)


def test_gripper_moves_the_tool_point_to_the_closed_jaw_tips():
    """Arm FK is untouched; the tool point is the far end of the jaws (mount
    0.051 + stator box end 0.149 = hinge 0.100 + mover box end 0.100 = 0.200 m
    along link06 x), with radii from the measured tip boxes."""
    arm, kin = pt.Z1Kinematics(), pt.Z1Kinematics(gripper=True)
    q = np.array([0.3, 1.5, -1.0, 0.2, -0.4, 0.7])
    assert np.allclose(kin.link06_position(q), arm.link06_position(q))
    assert arm.tool_envelope_radius == arm.tool_radius == 0.0325
    tip_x, contact, envelope = pt.gripper_tool_geometry()
    assert np.isclose(tip_x, 0.200) and np.isclose(contact, 0.02725)
    assert np.isclose(envelope, math.hypot(0.0366, 0.03395)) and contact < envelope
    tip, axis = kin.tool(np.zeros(6))
    assert np.allclose(tip, kin.link06_position(np.zeros(6)) + [0.200, 0, 0])
    assert np.allclose(axis, [1, 0, 0])
    J, tip, _ = kin.jacobian(q)
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = 1e-6
        assert np.allclose((kin.tool(q + dq)[0] - tip) / 1e-6, J[:3, i], atol=1e-4)


def test_push_expert_with_the_gripper_solves_the_kinematic_toy():
    """Same toy as the bare arm, with the tool point at the jaw tips: the cube
    still ends inside the tolerance and neither the jaw envelope nor any link
    frame goes under the table."""
    kin = pt.Z1Kinematics(gripper=True)
    for seed, episode in [(1, e) for e in range(5)] + [(7, 0), (7, 3), (19, 2)]:
        expert, cube, r, commands, lowest = _toy_push(seed, episode, gripper=True)
        dist = np.linalg.norm(cube - np.array(r["goal"]["position_m"][:2]))
        assert dist <= pt.SUCCESS_TOL_M, (seed, episode, dist)
        assert expert.hover_err < 2e-3 and expert.phase == "hold", (seed, episode, expert.hover_err)
        assert commands.shape == (120, 6)   # the expert stays the 6 arm joints
        assert (commands >= kin.lower - 1e-6).all() and (commands <= kin.upper + 1e-6).all()
        assert np.abs(np.diff(commands, axis=0)).max() < 0.12
        assert lowest > 0.0, (seed, episode, lowest)


def test_loads_with_real_lerobot_if_available():
    """The only end-to-end proof of compatibility. LeRobot 0.4.4 needs Python
    3.10/3.11 and this stack's image is 3.12, so it is skipped there rather
    than faked — run it on the phase0-lerobot image to close the loop."""
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:
        print("  skip  lerobot not importable here (expected on python 3.12)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_dataset(root)
        ds = LeRobotDataset(repo_id="brainstack/z1_sim_sweep_v0", root=root)
        assert ds.num_episodes == EPISODES
        assert ds.num_frames == EPISODES * FRAMES
        sample = ds[0]
        assert sample["action"].shape[-1] == 6
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _, data = _write_image_dataset(root)
        ds = LeRobotDataset(repo_id="brainstack/z1_sim_sweep_v0", root=root)
        assert ds.meta.camera_keys == [IMG_KEY], ds.meta.camera_keys
        assert ds.meta.stats[IMG_KEY]["mean"].shape == (3, 1, 1)
        for i in (0, FRAMES + 3):
            image = ds[i][IMG_KEY]
            assert tuple(image.shape) == (3, IMG_H, IMG_W), image.shape
            expected = data[i // FRAMES][IMG_KEY][i % FRAMES].transpose(2, 0, 1) / 255.0
            assert np.allclose(image.numpy(), expected, atol=1e-6)
        assert ds[0]["action"].shape[-1] == 6
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _, data = _write_push_dataset(root)
        ds = LeRobotDataset(repo_id="brainstack/z1_sim_push_v0", root=root)
        last = ds[FRAMES - 1]
        assert last["observation.environment_state"].shape[-1] == 17
        assert bool(last["next.success"]) and bool(last["next.done"])
        assert not bool(ds[0]["next.done"])
        assert np.isclose(float(last["next.reward"]), data[0]["next.reward"][-1])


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
    print(f"\nharvest offline: {failed} failed, {len(tests) - failed} passed")
    sys.exit(1 if failed else 0)
