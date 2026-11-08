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
from frames import _blank  # noqa: E402
from sim_arrays import as_float32, physics_backend  # noqa: E402
from lerobot_writer import (  # noqa: E402
    CODEBASE_VERSION,
    LeRobotV3Writer,
    aggregate_stats,
    feature_stats,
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
