#!/usr/bin/env python3
"""Offline tests for the Z1 pick-and-place task — no Isaac, Kit or GPU.

What `Z1_HARVEST_TASK=pick_place` decides is all in `pick_place_task.py`, so it
is pinned here: the task spec and schema, the instruction variants, the extra
randomization and its ranges, the gripper geometry read from the vendored
assets, the IK with wrist roll, the success detector, and the scripted expert —
driven against `FakeSim`, a kinematic stand-in for PhysX (see its docstring for
exactly what it does and does not model). The last tests read the harvest,
scene, wrapper, compose, Dockerfile and Makefile as text: the flag plumbing.

THIS IS NOT A PHYSICS RESULT. Whether the real jaws hold a real (simulated)
cube is the GPU run's question; the fake only proves the expert's waypoints,
jaw timing and closed-loop corrections are self-consistent.

    python isaac/test_pick_place_offline.py      # or: pytest isaac/
"""

from __future__ import annotations

import ast
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import domain_randomization as dr  # noqa: E402
import pick_place_task as ppt  # noqa: E402
import push_task as pt  # noqa: E402
import z1_urdf  # noqa: E402
from lerobot_writer import LeRobotV3Writer  # noqa: E402

HERE = Path(__file__).resolve().parent
# The plumbing test reads the wrapper, compose, Dockerfile and Makefile, which
# the image does not carry: `make isaac.test` mounts the checkout and says where.
REPO = Path(os.environ.get("BRAINSTACK_REPO") or HERE.parent)
FPS = 30
FRAMES = pt.DEFAULT_FRAMES["pick_place"]
SEED = 11
KIN = pt.Z1Kinematics(gripper=True)
GEOMETRY = ppt.GraspGeometry.load()
HOME = np.zeros(6)


def _raises(exc, fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except exc:
        return True
    return False


# ---------------------------------------------------------------- the fake sim
class FakeSim:
    """A kinematic stand-in for the PhysX scene, for the expert's logic only.

    Models: joints that lag their targets (first order, `lag` per frame) and
    sit a constant `sag` off them (what the importer's drives do, per
    isaac-sim.md); a cube resting on the table; the closing jaw pushing the
    cube onto the fixed pad; a grasp once both pads touch it (the cube then
    rides with link06); a release when the jaw reopens (the cube drops straight
    down). `slips` makes that many grasps fail: the cube is knocked sideways
    out of the jaws and turned, as a bad closure would.

    Records as `violations` anything a real scene would punish: the jaws
    arriving over the cube not open wide enough, off-centre, tilted or not
    square to its faces; the fixed pad inside the cube; the tips in the table.

    Does NOT model: contact forces, friction, whether the angled pads actually
    hold the cube, inertia, or collisions with cube_1. Those are the GPU run's.
    """

    def __init__(self, cube_xy, yaw: float, size: float, lag: float = 0.6,
                 sag=(0.03, -0.04, 0.02, 0.0, 0.0, 0.0), slips: int = 0) -> None:
        self.q = np.zeros(7)
        self.size = float(size)
        self.cube = np.array([cube_xy[0], cube_xy[1], self.size / 2.0], dtype=np.float64)
        self.yaw = float(yaw)
        self.lag, self.sag = float(lag), np.asarray(sag, dtype=np.float64)
        self.slips = int(slips)
        self.held: np.ndarray | None = None
        self.held_angle = 0.0
        self.engaged = False          # the jaws are down around the cube
        self.grasps = 0
        self.drop_heights: list[float] = []
        self.violations: list[str] = []

    def cube_pose(self) -> np.ndarray:
        return np.array([*self.cube, math.cos(self.yaw / 2), 0.0, 0.0, math.sin(self.yaw / 2)])

    def step(self, command) -> None:
        target = np.asarray(command, dtype=np.float64).copy()
        target[:6] += self.sag
        self.q += self.lag * (target - self.q)
        T = KIN.frames(self.q[:6])[-1]
        R, t = T[:3, :3], T[:3, 3]
        tip = R @ KIN.tool_tip_local + t
        angle = -self.q[6]
        if tip[2] < 0.004:
            self.violations.append(f"jaw tips {tip[2] * 1000:.1f} mm above the table")
        if self.held is not None:
            if angle > self.held_angle + 0.02:      # released: straight down
                self.drop_heights.append(float(self.cube[2] - self.size / 2.0))
                self.cube[2] = self.size / 2.0
                self.held = None
            else:
                self.cube = R @ self.held + t
            return

        local = R.T @ (self.cube - t)
        axis, opening = R @ KIN.tool_axis_local, R @ ppt.OPEN_AXIS_LOCAL
        around = (tip[2] < self.size - 0.002 and abs(local[2]) < 0.09
                  and abs(local[1]) < (GEOMETRY.width_y + self.size) / 2.0)
        if not around:
            self.engaged = False
            return
        back = self.size - tip[2]                   # cube's top edge, back from the tips
        face_gap = local[2] - self.size / 2.0 - GEOMETRY.stator_pad_z
        gap = GEOMETRY.gap(angle, back)
        if not self.engaged:                        # the moment the jaws come down around it
            self.engaged = True
            square = max(abs(float(np.dot(opening[:2], f[:2])))
                         for f in ppt.PickPlaceExpert._faces(self.yaw))
            if axis[2] > -0.995:
                self.violations.append("tool not vertical over the cube")
            if square < math.cos(math.radians(3.0)):
                self.violations.append("jaws not square to the cube's faces")
            if abs(local[1]) > 0.012:
                self.violations.append(f"cube {local[1] * 1000:.1f} mm off the jaws' centre line")
            if face_gap < 0.0 or gap < self.size + face_gap + 0.004:
                self.violations.append(
                    f"jaws came down on the cube (fixed pad gap {face_gap * 1000:.1f} mm, "
                    f"opening {gap * 1000:.1f} mm for a {self.size * 1000:.0f} mm cube)")
        if face_gap < -0.0015:
            self.violations.append(f"fixed pad {-face_gap * 1000:.1f} mm inside the cube")
        if gap < self.size + face_gap:              # the moving jaw pushes the cube over
            shift = min(self.size + face_gap - gap, max(face_gap, 0.0))
            self.cube[:2] -= opening[:2] * shift
            face_gap -= shift
        if gap <= self.size + 5e-4 and face_gap <= 5e-4:
            if self.slips > 0:                      # a failed closure: knocked out, turned
                self.slips -= 1
                side = R @ np.cross(ppt.OPEN_AXIS_LOCAL, KIN.tool_axis_local)
                self.cube[:2] += side[:2] * 0.07
                self.yaw += 0.4
                return
            self.grasps += 1
            self.held = R.T @ (self.cube - t)
            self.held_angle = angle


def _episode(seed: int = SEED, index: int = 0, split: str | None = None) -> dict:
    if split is None:
        return dr.sample(seed, index, task="pick_place")
    return dr.sample_eval(split, dr.eval_run_seed(seed), index, task="pick_place")


def _run(randomization: dict, frames: int = FRAMES, feedback: bool = True, **fake) -> dict:
    """Drive the expert against the fake exactly as `record_episode` does: the
    command for frame i is computed from the cube and joints measured at the
    end of frame i-1."""
    cube, goal = randomization["cubes"][0], randomization["goal"]["position_m"]
    expert = ppt.PickPlaceExpert(KIN, HOME, cube["position_xy_m"], cube["yaw_rad"],
                                 cube["size_m"], goal, frames, FPS, GEOMETRY)
    sim = FakeSim(cube["position_xy_m"], cube["yaw_rad"], cube["size_m"], **fake)
    other = np.concatenate(dr.spawn_pose(randomization["cubes"][1]))
    action = np.empty((frames, 7), dtype=np.float32)
    state = np.empty((frames, 7), dtype=np.float32)
    env = np.empty((frames, 17), dtype=np.float32)
    phases, velocity = [], np.empty((frames, 7), dtype=np.float32)
    seen, q_measured = sim.cube_pose(), None
    for i in range(frames):
        action[i] = expert.step(i, seen if feedback else seen[:2], q_measured if feedback else None)
        velocity[i] = expert.velocity
        phases.append(expert.phase)
        sim.step(action[i])
        state[i] = sim.q
        seen, q_measured = sim.cube_pose(), sim.q.copy()
        env[i] = np.concatenate([seen, other, goal])
    return {"expert": expert, "sim": sim, "action": action, "state": state, "env": env,
            "phases": phases, "velocity": velocity, "goal": goal}


# ------------------------------------------------------------------- task spec
def test_task_is_selectable_and_always_a_gripper_harvest():
    """`Z1_HARVEST_TASK=pick_place` picks the task, its own dataset root and its
    frame budget, and implies the gripper whatever Z1_GRIPPER says — the task
    cannot be done by the bare arm, so there is no 6-DoF variant to fall into."""
    for env in ({"Z1_HARVEST_TASK": "pick_place"},
                {"Z1_HARVEST_TASK": "pick_place", "Z1_GRIPPER": "0"},
                {"Z1_HARVEST_TASK": " Pick_Place ", "Z1_GRIPPER": "1"}):
        assert pt.resolve_gripper(env) is True, env
        assert pt.resolve_task(env) == (
            "pick_place", "/data/lerobot/brainstack/z1_sim_pick_place_gripper_v0"), env
    assert pt.resolve_task({"Z1_HARVEST_TASK": "pick_place", "Z1_HARVEST_ROOT": "/data/x"})[1] == "/data/x"
    assert "pick_place" not in pt.DEFAULT_ROOTS, "there is no 6-DoF pick_place dataset"
    assert ppt.DEFAULT_ROOT == pt.GRIPPER_ROOTS["pick_place"]
    assert ppt.DEFAULT_FRAMES == pt.DEFAULT_FRAMES["pick_place"] == 300
    assert ppt.TASK_TEXT == pt.TASK_TEXT["pick_place"]
    assert "pick_place" in dr.TASKS and ppt.TASK_KIND == "pick_place"
    assert "pick_place" in pt.LABELLED_TASKS and pt.GRIPPER_TASKS == ("pick_place",)


def test_selecting_another_task_is_unchanged():
    """The default and the two older tasks resolve exactly as before."""
    assert pt.resolve_task({}) == ("push", "/data/lerobot/brainstack/z1_sim_push_v0")
    assert pt.resolve_gripper({}) is False
    assert pt.resolve_gripper({"Z1_HARVEST_TASK": "push"}) is False
    assert pt.resolve_gripper({"Z1_HARVEST_TASK": "sweep"}) is False
    assert pt.DEFAULT_FRAMES["push"] == 180 and pt.DEFAULT_FRAMES["sweep"] == 120
    assert _raises(ValueError, pt.resolve_task, {"Z1_HARVEST_TASK": "pick"})
    assert _raises(ValueError, dr.sample, SEED, 0, task="pick")


def test_schema_is_the_seven_joint_one_with_push_labels():
    """action (7,), observation.state (7,) = positions, velocities apart, the
    17-wide environment_state (cube_0, cube_1, the pad in the goal slot) and
    the three labels — the gripper push schema, key for key."""
    joints = z1_urdf.joint_names(True)
    features = pt.harvest_features("pick_place", joints, gripper=True)
    assert features == pt.harvest_features("push", joints, gripper=True)
    assert features["action"]["shape"] == (7,) and features["action"]["names"] == joints
    assert features["action"]["names"][-1] == z1_urdf.GRIPPER_JOINT_NAME
    assert features["observation.state"]["shape"] == (7,)
    assert features["observation.velocity"]["shape"] == (7,)
    assert features["observation.environment_state"]["shape"] == (17,)
    assert features["next.success"] == {"dtype": "bool", "shape": (1,), "names": None}
    assert {"next.reward", "next.done"} <= set(features)


# ------------------------------------------------------------ instruction variants
def test_instruction_variants_name_the_cube_to_pick():
    """At least two distinct instructions, each naming its own cube colour and
    the pad, and no instruction naming the distractor's colour."""
    assert len(ppt.VARIANTS) >= 2
    assert len(set(ppt.INSTRUCTIONS)) == len(ppt.VARIANTS) == len({v["name"] for v in ppt.VARIANTS})
    for variant in ppt.VARIANTS:
        text = variant["instruction"]
        assert variant["target"] in text and variant["distractor"] not in text, text
        assert f"{ppt.PAD_COLOUR_NAME} pad" in text and text.startswith("pick up the ")
        assert variant["target"] != variant["distractor"]
        assert {variant["target"], variant["distractor"]} <= set(ppt.COLOURS)


def test_every_variant_is_drawn_and_paints_cube_0_its_colour():
    """Across a run both instructions appear, and the scene agrees with the
    words: cube_0 (the cube the labels and the expert follow) has the named
    colour, cube_1 the other — at every shade the DR draws."""
    seen = {}
    for index in range(40):
        r = _episode(index=index)
        variant = next(v for v in ppt.VARIANTS if v["name"] == r["variant"])
        assert r["instruction"] == variant["instruction"] and r["task"] == "pick_place"
        target, other = r["cubes"]
        assert target["colour"] == variant["target"] and other["colour"] == variant["distractor"]
        for cube in (target, other):
            base = np.array(ppt.COLOURS[cube["colour"]])
            rgb = np.array(cube["rgb"])
            shade = rgb.max() / base.max()
            assert ppt.SHADE[0] - 1e-9 <= shade <= ppt.SHADE[1] + 1e-9
            assert np.allclose(rgb, base * shade) and int(rgb.argmax()) == int(base.argmax())
        seen[r["variant"]] = seen.get(r["variant"], 0) + 1
    assert set(seen) == {v["name"] for v in ppt.VARIANTS}, seen
    assert min(seen.values()) >= 8, f"a variant is nearly never drawn: {seen}"


def test_instruction_is_stored_per_episode_as_the_lerobot_task():
    """Each episode's instruction is ITS task string: tasks.parquet lists every
    instruction used, each frame's task_index points at its episode's, and the
    episode row names it. A dataset without per-episode tasks is as before."""
    import pandas as pd

    features = pt.harvest_features("pick_place", z1_urdf.joint_names(True), gripper=True)
    rng = np.random.default_rng(0)

    def data(frames=6):
        out = {"action": rng.normal(size=(frames, 7)), "observation.state": rng.normal(size=(frames, 7)),
               "observation.velocity": rng.normal(size=(frames, 7)),
               "observation.environment_state": rng.normal(size=(frames, 17)),
               "next.reward": rng.normal(size=frames), "next.success": np.zeros(frames, dtype=bool),
               "next.done": np.zeros(frames, dtype=bool)}
        return {k: (v.astype(np.float32) if v.dtype != bool else v) for k, v in out.items()}

    order = [ppt.INSTRUCTIONS[1], ppt.INSTRUCTIONS[0], ppt.INSTRUCTIONS[1]]
    with tempfile.TemporaryDirectory() as tmp:
        writer = LeRobotV3Writer(root=tmp, fps=FPS, robot_type="unitree_z1_sim",
                                 features=features, task=ppt.TASK_TEXT)
        for text in order:
            writer.add_episode(data(), task=text)
        assert _raises(ValueError, writer.add_episode, data(), task="  ")
        info = writer.finalize()
        tasks = pd.read_parquet(Path(tmp) / "meta" / "tasks.parquet")
        frames = pd.read_parquet(Path(tmp) / "data" / "chunk-000" / "file-000.parquet")
        episodes = pd.read_parquet(Path(tmp) / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
        assert info["total_tasks"] == 2
        assert list(tasks.index) == [ppt.INSTRUCTIONS[1], ppt.INSTRUCTIONS[0]]
        assert list(tasks["task_index"]) == [0, 1]
        for episode, text in enumerate(order):
            rows = frames[frames["episode_index"] == episode]
            assert set(rows["task_index"]) == {int(tasks.loc[text, "task_index"])}
            assert list(episodes["tasks"][episode]) == [text]
    with tempfile.TemporaryDirectory() as tmp:  # no per-episode task: one task, index 0
        writer = LeRobotV3Writer(root=tmp, fps=FPS, robot_type="unitree_z1_sim",
                                 features=features, task=pt.TASK_PUSH)
        writer.add_episode(data())
        writer.add_episode(data(), task=None)
        info = writer.finalize()
        tasks = pd.read_parquet(Path(tmp) / "meta" / "tasks.parquet")
        frames = pd.read_parquet(Path(tmp) / "data" / "chunk-000" / "file-000.parquet")
        assert info["total_tasks"] == 1 and list(tasks.index) == [pt.TASK_PUSH]
        assert set(frames["task_index"]) == {0}


# ------------------------------------------------------------------- DR ranges
def test_pick_place_draws_leave_the_harvest_draws_alone():
    """The task's own draws come after the harvest's from the same generator:
    light, friction, yaw and mass are what a sweep or push harvest of that seed
    drew, and asking for another task still returns exactly its old dict."""
    for index in range(6):
        sweep = dr.sample(SEED, index, task="sweep")
        pick = _episode(index=index)
        assert set(sweep) < set(pick)
        for key in ("episode_index", "run_seed", "episode_seed", "light_intensity_lux",
                    "table_friction"):
            assert pick[key] == sweep[key], key
        for a, b in zip(sweep["cubes"], pick["cubes"]):
            assert a["yaw_rad"] == b["yaw_rad"] and a["mass_kg"] == b["mass_kg"]
            assert a["name"] == b["name"]
        assert "goal" not in sweep and "variant" not in sweep
        push = dr.sample(SEED, index, task="push")
        assert "dx_m" in push["goal"] and "variant" not in push and push["task"] == "push"
    assert _episode(index=3) == _episode(index=3), "a seed must replay"
    assert _episode(index=3) != _episode(index=4)


def test_pick_place_ranges_and_clearances():
    """Every drawn episode is one the vertical grasp can do: graspable cube
    size (both cubes, so size is not a cue), cube_0 and the pad inside the
    reach cap, the pad a real carry away from cube_0 and clear of cube_1, and
    cube_1 out of the jaws' way. Covers the harvest ranges and both eval splits."""
    lo, hi = ppt.CUBE_SIZE_M
    sizes, travels, pulled, moved = [], [], 0, 0
    for split in (None, "id", "shift"):
        for index in range(120):
            r = _episode(index=index, split=split)
            target, other = (np.array(c["position_xy_m"]) for c in r["cubes"])
            for cube in r["cubes"]:
                assert lo - 1e-12 <= cube["size_m"] <= hi + 1e-12
                sizes.append(cube["size_m"])
            goal = r["goal"]
            pad = np.array(goal["position_m"][:2])
            assert np.linalg.norm(target) <= ppt.REACH_MAX_M + 1e-9
            assert np.linalg.norm(pad) <= ppt.REACH_MAX_M + 1e-9
            assert ppt.PAD_X_M[0] <= pad[0] <= ppt.PAD_X_M[1]
            assert ppt.PAD_Y_M[0] <= pad[1] <= ppt.PAD_Y_M[1]
            assert goal["pad_size_m"] == ppt.PAD_SIZE_M
            assert np.isclose(goal["position_m"][2], r["cubes"][0]["size_m"] / 2.0)
            assert np.isclose(goal["travel_m"], np.linalg.norm(pad - target))
            assert goal["travel_m"] >= ppt.PAD_MIN_TRAVEL_M, (split, index)
            assert np.linalg.norm(pad - other) >= ppt.PAD_CLEAR_M, (split, index)
            assert np.linalg.norm(other - target) >= ppt.CUBE_CLEAR_M - 1e-9, (split, index)
            travels.append(goal["travel_m"])
            pulled += "moved_for_reach_m" in r["cubes"][0]
            moved += "moved_for_pick_m" in r["cubes"][1]
            assert dr.summarize(r).count("pad@(") == 1 and f"variant={r['variant']}" in dr.summarize(r)
    assert max(sizes) - min(sizes) > 0.8 * (hi - lo), "the size axis collapsed"
    assert max(travels) - min(travels) > 0.15, "the pad barely moves between episodes"
    assert pulled and moved, "neither correction was ever exercised by 360 draws"
    # The tolerance leaves the cube well inside the pad it is placed on.
    assert ppt.PLACE_TOL_M + hi / 2.0 <= ppt.PAD_SIZE_M / 2.0 + 1e-9


def test_pulled_in_and_moved_cubes_are_logged_in_the_draw():
    """A cube the task moved says so in the sidecar record, by how much."""
    for index in range(120):
        r = _episode(index=index)
        sweep = dr.sample(SEED, index, task="sweep")
        for cube, drawn in zip(r["cubes"], sweep["cubes"]):
            delta = np.array(cube["position_xy_m"]) - np.array(drawn["position_xy_m"])
            logged = cube.get("moved_for_reach_m") or cube.get("moved_for_pick_m")
            if logged is None:
                assert np.allclose(delta, 0.0)
            else:
                assert np.allclose(delta, logged) and np.linalg.norm(delta) > 0.0


# ------------------------------------------------------------- gripper geometry
def test_grasp_geometry_is_read_from_the_vendored_gripper():
    """The numbers the grasp is built on come from the fragment + measured
    boxes: hinge 0.100 m and tips 0.200 m along link06 x (the tips are the
    push's tool point), the two pads meeting ~9 mm below the tool axis."""
    g = GEOMETRY
    assert np.isclose(g.hinge_x, 0.100) and np.isclose(g.tip_x, 0.200)
    assert np.isclose(g.tip_x, pt.gripper_tool_geometry()[0])
    assert np.isclose(g.tip_x, KIN.tool_tip_local[0])
    assert abs(g.stator_pad_z - (-0.009)) < 5e-4 and abs(g.mover_pad_z - (-0.009)) < 5e-4
    assert abs(g.gap(0.0, 0.0)) < 5e-4, "closed jaws must meet"
    assert g.pad_x[1] == g.tip_x and g.pad_x[1] - g.pad_x[0] > 0.06
    assert (g.jaw_lower, g.jaw_upper) == z1_urdf.joint_limits(gripper=True)[z1_urdf.GRIPPER_JOINT_NAME]
    # The opening direction is perpendicular to the tool axis and the hinge.
    assert abs(float(np.dot(ppt.OPEN_AXIS_LOCAL, KIN.tool_axis_local))) < 1e-9


def test_contact_angle_closes_the_gap_and_stays_inside_the_joint():
    """`contact_angle` is where the pads are exactly one cube apart; wider
    cubes need a wider jaw; and across the task's sizes the open and closed
    commands are inside jointGripper's limits, open wider than contact by the
    margin and closed tighter by the squeeze."""
    previous = 0.0
    for size in np.linspace(*ppt.CUBE_SIZE_M, 6):
        back = size - ppt.tip_height(size)
        angle = GEOMETRY.contact_angle(size, back)
        assert np.isclose(GEOMETRY.gap(angle, back), size, atol=1e-9)
        assert previous < angle < math.radians(35.0), math.degrees(angle)
        previous = angle
        opened, closed = ppt.jaw_commands(GEOMETRY, size)
        assert GEOMETRY.jaw_lower < opened < closed <= GEOMETRY.jaw_upper
        assert np.isclose(-opened - angle, ppt.OPEN_MARGIN_RAD)
        assert np.isclose(angle + closed, ppt.SQUEEZE_RAD)
        assert GEOMETRY.gap(-opened, back) > size + 0.02, "open jaws must clear the cube"
        assert 0.0 < ppt.tip_height(size) < size / 2.0
    # The harvest's largest cube is why this task draws its own size range.
    assert GEOMETRY.contact_angle(0.07, 0.07 - ppt.tip_height(0.07)) > math.radians(45.0)


# ------------------------------------------------------------------ kinematics
def test_ik_pose_holds_position_axis_and_roll():
    """Unlike `Z1Kinematics.ik`, the roll about the tool axis is a target: the
    jaws open along the asked direction, for directions the wrist can reach."""
    seed = np.array([0.0, 1.2, -1.2, 0.0, 0.0, 0.0])
    solved = 0
    for x, y, z in ((0.30, 0.0, 0.02), (0.40, 0.12, 0.08), (0.25, -0.2, 0.05), (0.42, 0.0, 0.08)):
        for k in range(8):
            ang = k * math.pi / 4.0
            want = np.array([math.cos(ang), math.sin(ang), 0.0])
            q, err, rot = ppt.ik_pose(KIN, seed, [x, y, z], ppt.DOWN, want)
            assert np.all(q >= KIN.lower - 1e-12) and np.all(q <= KIN.upper + 1e-12)
            if err < 1e-3 and rot < 5e-3:
                solved += 1
                tip, axis, opening = ppt.tool_frame(KIN, q)
                assert np.allclose(tip, [x, y, z], atol=1e-3)
                assert axis[2] < -0.9999 and float(np.dot(opening, want)) > 0.9999
    assert solved >= 24, f"only {solved}/32 poses solved"


def test_rotation_vector_is_the_log_map():
    for axis, angle in (((0, 0, 1), 0.0), ((0, 0, 1), 0.3), ((0, 1, 0), 2.0), ((1, 0, 0), math.pi)):
        R = pt._axis_angle(np.array(axis, dtype=float), angle)
        assert np.allclose(np.abs(ppt._rotation_vector(R)), np.abs(np.array(axis) * angle), atol=1e-6)


def test_cube_yaw_reads_the_spawn_quaternion():
    for yaw in (-3.0, -0.7, 0.0, 0.4, 2.9):
        _, quat = dr.spawn_pose({"position_xy_m": [0.3, 0.0], "yaw_rad": yaw, "size_m": 0.04})
        assert np.isclose(ppt.cube_yaw(quat), yaw)


def test_every_drawn_episode_is_reachable():
    """The hover over the grasp AND over the pad solve to under a millimetre
    with the tool vertical, for every draw of the harvest and both eval splits
    — the reason for REACH_MAX_M. (Beyond it the vertical wrist runs out.)"""
    for split in (None, "id", "shift"):
        for index in range(40):
            r = _episode(index=index, split=split)
            cube = r["cubes"][0]
            expert = ppt.PickPlaceExpert(KIN, HOME, cube["position_xy_m"], cube["yaw_rad"],
                                         cube["size_m"], r["goal"]["position_m"], FRAMES, FPS, GEOMETRY)
            assert expert.hover_err < 1e-3, (split, index, expert.hover_err)
            assert any(np.allclose(expert.opening, f) for f in expert._faces(cube["yaw_rad"]))
    far = np.array([0.50, 0.0, ppt.CARRY_Z_M])
    assert ppt.ik_pose(KIN, [0.0, 1.2, -1.2, 0, 0, 0], far, ppt.DOWN, [0.0, 1.0, 0.0])[1] > 0.01, \
        "the reach cap is no longer needed — widen REACH_MAX_M"


# ------------------------------------------------------------ success detector
def _env(rows, goal) -> np.ndarray:
    env = np.zeros((len(rows), 17), dtype=np.float32)
    env[:, :3] = rows
    env[:, 3], env[:, 14:] = 1.0, goal
    return env


def test_success_needs_the_cube_on_the_pad_and_resting():
    """Placed = within PLACE_TOL_M of the pad centre AND at resting height.
    Over the pad but still in the jaws is not placed; on the table beside the
    pad is not placed; the tolerance edges are exact."""
    goal = [0.35, 0.10, 0.02]
    tol, rest = ppt.PLACE_TOL_M, ppt.REST_TOL_M
    rows = [
        (0.35, 0.10, 0.02, True),                    # dead centre, resting
        (0.35 + tol - 1e-4, 0.10, 0.02, True),       # just inside the tolerance
        (0.35 + tol + 1e-3, 0.10, 0.02, False),      # just outside it
        (0.35, 0.10, 0.02 + rest + 2e-3, False),     # over the pad, still held up
        (0.35, 0.10, 0.10, False),                   # carried over the pad
        (0.35, 0.10, 0.02 + rest - 1e-3, True),      # resting within the height band
        (0.20, -0.10, 0.02, False),                  # resting where it started
        (0.35, 0.10 - tol / 2, 0.02 - rest / 2, True),
    ]
    env = _env([r[:3] for r in rows], goal)
    assert ppt.placed(env, goal).tolist() == [r[3] for r in rows]
    labels = ppt.episode_labels(env, goal)
    assert labels["next.success"].dtype == np.bool_ and labels["next.done"].dtype == np.bool_
    assert labels["next.success"].tolist() == [r[3] for r in rows]
    assert labels["next.done"].tolist() == [False] * (len(rows) - 1) + [True]
    assert labels["next.reward"].dtype == np.float32
    assert abs(labels["next.reward"][0]) < 1e-6 and np.all(labels["next.reward"] <= 0.0)
    # The reward is 3-D: carried high over the pad is further than resting beside it by 3 cm.
    assert np.isclose(labels["next.reward"][4], -0.08, atol=1e-6)
    assert all(labels[k].shape == (len(rows),) for k in labels)


def test_summary_line_reports_the_last_frame():
    goal = [0.35, 0.10, 0.02]
    line, ok, final = ppt.summarize_episode(3, _env([(0.2, 0.0, 0.02), (0.3, 0.05, 0.09),
                                                    (0.351, 0.10, 0.02)], goal), goal)
    assert ok and "SUCCESS" in line and "pick_place ep3" in line and final < 0.002
    assert "peak lift 7.0 cm" in line
    line, ok, _ = ppt.summarize_episode(0, _env([(0.2, 0.0, 0.02), (0.35, 0.10, 0.09)], goal), goal)
    assert not ok and line.endswith("miss"), "a cube still in the air over the pad is a miss"


# ------------------------------------------------------------------ the expert
def test_expert_phases_run_in_order():
    """approach, hover, descend, close, lift, carry, lower, open, retreat, hold
    — each once, in that order, finished well inside the default frames."""
    run = _run(_episode())
    assert run["expert"].history == [
        "approach", "settle_hover", "descend", "settle_grasp", "close", "lift", "carry",
        "lower", "settle_place", "open", "retreat", "hold"], run["expert"].history
    assert run["phases"][0] == "approach" and run["phases"][-1] == "hold"
    assert run["phases"].index("hold") < FRAMES - 60, "no slack left for a regrasp"
    assert run["expert"].regrasps == 0 and run["sim"].grasps == 1


def test_expert_command_is_seven_joints_inside_the_limits_and_smooth():
    """The command is (7,) float32 = six arm joints + jointGripper, never
    outside a joint limit, with no jump between frames, and `velocity` is the
    reference's own rate (the drives' feedforward)."""
    limits = z1_urdf.joint_limits(gripper=True)
    lower = np.array([limits[n][0] for n in z1_urdf.joint_names(True)])
    upper = np.array([limits[n][1] for n in z1_urdf.joint_names(True)])
    for index in range(4):
        run = _run(_episode(index=index))
        action = run["action"]
        assert action.shape == (FRAMES, 7) and action.dtype == np.float32
        assert np.all(action >= lower - 1e-6) and np.all(action <= upper + 1e-6)
        assert np.abs(np.diff(action, axis=0)).max() < 0.2, np.abs(np.diff(action, axis=0)).max()
        assert np.abs(run["velocity"][:, :6]).max() < 4.0
        assert run["velocity"].shape == (FRAMES, 7) and np.allclose(run["velocity"][-1], 0.0)
        assert run["expert"].ik_err < 1e-3, run["expert"].ik_err


def test_jaw_is_open_to_grasp_closed_to_carry_and_open_to_release():
    """The 7th command dimension IS the grasp: open before the tool comes down,
    closed past first contact from the close until the cube is lowered, open
    again at the end."""
    run = _run(_episode())
    expert, phases, jaw = run["expert"], run["phases"], run["action"][:, 6]
    by_phase = {p: jaw[[i for i, q in enumerate(phases) if q == p]] for p in set(phases)}
    assert jaw[0] > expert.jaw_open and np.isclose(by_phase["approach"][-1], expert.jaw_open, atol=1e-6)
    for wide in ("settle_hover", "descend", "settle_grasp", "retreat", "hold"):
        assert np.allclose(by_phase[wide], expert.jaw_open, atol=1e-6), wide
    for shut in ("lift", "carry", "lower", "settle_place"):
        assert np.allclose(by_phase[shut], expert.jaw_closed, atol=1e-6), shut
    assert np.all(np.diff(by_phase["close"]) >= -1e-7) and np.isclose(by_phase["close"][-1], expert.jaw_closed)
    assert np.all(np.diff(by_phase["open"]) <= 1e-7) and np.isclose(by_phase["open"][-1], expert.jaw_open)
    assert expert.jaw_open < expert.jaw_closed < 0.0


def test_expert_places_the_cube_in_the_fake_scene():
    """Over the harvest draws and both eval splits, against joints that lag
    and sag: the jaws come down open and square around the cube, it is picked
    once, carried, let go within a centimetre of the table and ends placed —
    with no violation the fake can see."""
    misses, finals = [], []
    for split in (None, "id", "shift"):
        for index in range(12):
            r = _episode(index=index, split=split)
            run = _run(r)
            sim, goal = run["sim"], run["goal"]
            line, ok, final = ppt.summarize_episode(index, run["env"], goal)
            finals.append(final)
            if not ok or sim.violations or sim.grasps != 1 or run["expert"].regrasps:
                misses.append((split, index, line.strip(), sim.violations[:2], sim.grasps))
                continue
            labels = ppt.episode_labels(run["env"], goal)
            assert bool(labels["next.success"][-1]) and not bool(labels["next.success"][0])
            assert max(sim.drop_heights) <= 0.01, sim.drop_heights
            height = run["env"][:, 2] - goal[2]
            assert height.max() > ppt.LIFTED_MIN_M, "the cube was dragged, not lifted"
    assert not misses, misses
    assert max(finals) < ppt.PLACE_TOL_M / 2.0, f"placement error {max(finals) * 1000:.1f} mm"


def test_expert_corrects_for_joint_sag_before_coming_down():
    """The importer's drives sit a few centirad off their targets. The settle
    gate + joint integral must take that out BEFORE the descent: with the sag
    the measured tip is on target at the grasp; the same sag with the
    feedback withheld puts the jaws down wrong, which the fake reports."""
    r = _episode()
    sag = np.array([0.06, -0.06, 0.04, 0.0, 0.0, 0.0])
    run = _run(r, sag=sag)
    assert not run["sim"].violations and ppt.placed(run["env"], run["goal"])[-1]
    grasp = run["phases"].index("close")
    measured = KIN.tool(run["state"][grasp - 1, :6])[0]
    assert np.linalg.norm(measured[:2] - run["expert"].grasp_xy) < ppt.SETTLE_TOL_M
    assert abs(measured[2] - run["expert"].grasp_z) < ppt.SETTLE_TOL_M
    assert np.abs(run["expert"].offset).max() > 0.01, "the integral never engaged"
    blind = _run(r, feedback=False, sag=sag)
    assert blind["sim"].violations or not ppt.placed(blind["env"], blind["goal"])[-1]
    clean = _run(r, feedback=False, sag=np.zeros(6))   # open loop is fine without the sag
    assert not clean["sim"].violations and ppt.placed(clean["env"], clean["goal"])[-1]


def test_integral_is_frozen_while_the_reference_moves_fast():
    """The push expert's measured failure (integral wind-up during fast
    travel) is designed out: no integral update on a frame whose reference
    moved faster than JOINT_I_MAX_RATE_RAD_S."""
    r = _episode()
    cube = r["cubes"][0]
    expert = ppt.PickPlaceExpert(KIN, HOME, cube["position_xy_m"], cube["yaw_rad"], cube["size_m"],
                                 r["goal"]["position_m"], FRAMES, FPS, GEOMETRY)
    pose = np.array([*cube["position_xy_m"], cube["size_m"] / 2, 1.0, 0.0, 0.0, 0.0])
    frozen = moved = 0
    for i in range(60):
        before = expert.offset.copy()
        fast = float(np.abs(expert.velocity[:6]).max()) > ppt.JOINT_I_MAX_RATE_RAD_S
        expert.step(i, pose, expert.q_ref + 0.05)     # joints 0.05 rad off the reference
        if i == 0:
            continue
        if fast:
            frozen += 1
            assert np.array_equal(expert.offset, before), i
        else:
            moved += int(not np.array_equal(expert.offset, before))
    assert frozen > 5 and moved > 5, (frozen, moved)
    assert np.abs(expert.offset).max() <= pt.JOINT_I_MAX_RAD + 1e-12


def test_expert_regrasps_once_when_the_cube_does_not_come_up():
    """A closure that knocks the cube away is noticed at the lift check (the
    measured cube did not rise): the jaws reopen, the grasp is re-aimed at
    where the cube now is and how it is now turned, and the second try places
    it. Two failed closures exhaust MAX_REGRASPS and the episode is a miss —
    reported, not hidden."""
    r = _episode()
    run = _run(r, slips=1)
    expert, sim = run["expert"], run["sim"]
    assert expert.regrasps == 1 and sim.grasps == 1
    assert expert.history.count("reopen") == 1 and expert.history.count("descend") == 2
    assert expert.history.index("reopen") < expert.history.index("carry")
    assert not sim.violations, sim.violations
    assert ppt.placed(run["env"], run["goal"])[-1], ppt.summarize_episode(0, run["env"], run["goal"])[0]
    assert run["phases"][-1] == "hold", "one regrasp must fit in the default frames"
    twice = _run(r, slips=2)
    assert twice["expert"].regrasps == ppt.MAX_REGRASPS == 1
    assert not ppt.placed(twice["env"], twice["goal"])[-1]
    assert not ppt.summarize_episode(0, twice["env"], twice["goal"])[1]


def test_carry_aims_the_measured_cube_at_the_pad():
    """The carry target is corrected by where the cube actually sits in the
    jaws, so the CUBE (not the tool axis) ends on the pad centre."""
    run = _run(_episode(index=2))
    final = run["env"][-1, :2] - np.asarray(run["goal"][:2])
    assert np.linalg.norm(final) < 0.008, final
    tip = KIN.tool(run["state"][-1, :6])[0]
    assert abs(tip[2] - ppt.CARRY_Z_M) < 0.01, "the tool must end clear of the cube"
    assert abs(run["state"][-1, 6] - run["expert"].jaw_open) < 0.01


def test_expert_accepts_a_position_only_observation():
    """`step` with just `[x, y]` (no pose, no joints) is the open-loop expert:
    it still returns a full command, skips the lift check, and never raises."""
    r = _episode()
    cube = r["cubes"][0]
    expert = ppt.PickPlaceExpert(KIN, HOME, cube["position_xy_m"], cube["yaw_rad"], cube["size_m"],
                                 r["goal"]["position_m"], 120, FPS, GEOMETRY)
    for i in range(120):
        assert expert.step(i, cube["position_xy_m"]).shape == (7,)
    assert expert.regrasps == 0 and ppt.PickPlaceExpert.CUBE_OBS == 7


# -------------------------------------------------------------- flag plumbing
def _calls(node) -> set[str]:
    return {(c.func.attr if isinstance(c.func, ast.Attribute) else getattr(c.func, "id", ""))
            for c in ast.walk(node) if isinstance(c, ast.Call)}


def test_harvest_routes_the_task_to_the_expert_labels_and_instruction():
    """Read as source (importing z1_harvest boots Kit): the task picks the
    expert, the labels come from this module, the episode's instruction is
    passed to the writer, the expert gets the whole cube pose and its own jaw
    command is not overwritten by the push's gesture."""
    source = (HERE / "z1_harvest.py").read_text()
    for wired in ("import pick_place_task as ppt",
                  "TASK_KIND, ROOT = pt.resolve_task(os.environ)",
                  "LABELS = ppt if TASK_KIND == ppt.TASK_KIND else pt",
                  "LABELS.episode_labels(env_state, goal)",
                  "ppt.PickPlaceExpert(kinematics, as_float32(home), target[\"position_xy_m\"]",
                  "ppt.summarize_episode(episode",
                  "writer.add_episode(data, task=randomization.get(\"instruction\"))",
                  "getattr(expert, \"CUBE_OBS\", 2)",
                  "if GRIPPER and len(arm) < n:",
                  "dr.sample(SEED, episode, n_cubes=2, task=TASK_KIND)",
                  "pick_place"):
        assert wired in source, wired
    tree = ast.parse(source)
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    loop = next(n for n in ast.walk(main) if isinstance(n, ast.For))
    assert {"PickPlaceExpert", "PushExpert", "record_episode", "add_episode"} <= _calls(loop)
    assert not {"build_scene", "World", "create_new_stage"} & _calls(loop), "one stage per run"


def test_scene_shows_the_pad_and_grips_the_cubes_only_for_this_task():
    """The pad is the goal marker at the pad's size, and the cubes' friction
    is raised only when the draw is a pick_place one — the push and sweep
    scenes are authored exactly as before."""
    import z1_scene

    assert z1_scene.goal_marker_scale(_episode()) == (ppt.PAD_SIZE_M, ppt.PAD_SIZE_M,
                                                      z1_scene.GOAL_MARKER_M[2])
    assert z1_scene.goal_marker_scale(dr.sample(SEED, 0, task="push")) == z1_scene.GOAL_MARKER_M
    pad = z1_scene.goal_marker_position(_episode())
    assert np.allclose(pad[:2], _episode()["goal"]["position_m"][:2]) and pad[2] < 0.002
    source = (HERE / "z1_scene.py").read_text()
    assert 'if randomization.get("task") == ppt.TASK_KIND:' in source
    assert source.count("            grip_cube(cube)\n") == 1, "one guarded call site"
    assert "task" not in dr.sample(SEED, 0, task="sweep")
    assert dr.sample(SEED, 0, task="push")["task"] == "push"

    class Material:
        static = dynamic = None

        def set_static_friction(self, value):
            self.static = value

        def set_dynamic_friction(self, value):
            self.dynamic = value

    class Cube:
        material = Material()

        def get_applied_physics_material(self):
            return self.material

    cube = Cube()
    sys.modules.setdefault("isaacsim", type(sys)("isaacsim"))  # only for grip_cube's lazy import
    for name in ("isaacsim.core", "isaacsim.core.api", "isaacsim.core.api.materials"):
        module = sys.modules.setdefault(name, type(sys)(name))
    module.PhysicsMaterial = object
    try:
        z1_scene.grip_cube(cube)
    finally:
        for name in ("isaacsim.core.api.materials", "isaacsim.core.api", "isaacsim.core", "isaacsim"):
            sys.modules.pop(name, None)
    assert cube.material.static == cube.material.dynamic == ppt.CUBE_FRICTION


def test_wrapper_compose_image_and_make_carry_the_task():
    """`--task pick_place` reaches the container: the wrapper accepts it and
    forwards Z1_HARVEST_TASK, compose forwards the same variable, the image
    copies this module and this suite, and `make isaac.test` runs the suite
    (and the wrapper's own test, which drives the flag through a fake docker)."""
    assert (REPO / "Makefile").is_file(), (
        f"no checkout at {REPO}: run through `make isaac.test` (it mounts the repo and sets "
        "BRAINSTACK_REPO) or from the tree")
    wrapper = (REPO / "scripts" / "isaac_harvest.sh").read_text()
    assert "push|sweep|pick_place) ;;" in wrapper
    assert 'args+=(-e "Z1_HARVEST_TASK=$TASK")' in wrapper
    assert "pick_place) GRIPPER=1" in wrapper
    compose = (REPO / "isaac" / "docker-compose.yml").read_text()
    assert "Z1_HARVEST_TASK: ${Z1_HARVEST_TASK:-push}" in compose and "pick_place" in compose
    dockerfile = (REPO / "isaac" / "Dockerfile").read_text()
    assert "pick_place_task.py" in dockerfile and "test_pick_place_offline.py" in dockerfile
    makefile = (REPO / "Makefile").read_text()
    target = makefile.split("\nisaac.test:")[1].split("\n\n")[0]
    assert "/opt/brainstack/test_pick_place_offline.py" in target
    assert "scripts/test_isaac_harvest_wrapper.py" in target
    assert "--task pick_place" in makefile.split("\nisaac.harvest:")[1].split("\n")[0]


def test_suite_stays_isaac_free():
    """numpy, pandas, pyarrow only. The task module must not import Isaac at
    all (not even lazily), and nothing here may import `z1_harvest`."""
    banned = ("isaacsim", "omni", "carb", "pxr", "z1_harvest", "z1_eval")
    for name in ("pick_place_task.py", "test_pick_place_offline.py"):
        tree = ast.parse((HERE / name).read_text())
        for node in ast.walk(tree):
            mods = ([a.name for a in node.names] if isinstance(node, ast.Import)
                    else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            for mod in mods:
                assert mod.split(".")[0] not in banned, f"{name} imports {mod}"
    leaked = sorted(m for m in sys.modules if m.split(".")[0] in banned)
    assert not leaked, f"suite dependencies pulled in Isaac modules: {leaked}"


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
    print(f"\npick_place offline: {failed} failed, {len(tests) - failed} passed")
    sys.exit(1 if failed else 0)
