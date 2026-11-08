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
                 "domain_randomization.py", "z1_urdf.py", "lerobot_writer.py"):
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
