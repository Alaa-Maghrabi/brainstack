#!/usr/bin/env python3
"""The language-conditioned pick-and-place task for the Z1 harvest — Isaac-free.

`Z1_HARVEST_TASK=pick_place`: pick cube_0 up with Unitree's gripper and put it
down on a pad. Like `push_task.py`, everything that decides WHAT the task is
lives here, away from `z1_harvest.py` (which boots a `SimulationApp` at
import), and is tested offline by `test_pick_place_offline.py`:

* the instruction: the scene holds a red and a blue cube and one green pad.
  Each episode draws a VARIANT — which colour is to be picked — and cube_0 (the
  cube every label and the expert are keyed on) is painted that colour, cube_1
  the other. The instruction string ("pick up the red cube and place it on the
  green pad") is stored per episode as the LeRobot task;
* the randomization on top of the harvest's own (`randomize`, called by
  `domain_randomization` AFTER every sweep draw, so a sweep or push harvest is
  unchanged for a given seed): the variant, a graspable cube size, the pad
  position, and cube_1 moved clear of the grasp;
* the labels: `next.reward` = minus the cube_0-to-rest-pose-on-the-pad
  distance, `next.success` = cube_0 within `PLACE_TOL_M` (xy) of the pad centre
  AND resting on the table (`REST_TOL_M` in z), `next.done` = last frame;
* the scripted expert (`PickPlaceExpert`): top-down grasp with the jaws aligned
  to the cube's faces, lift, carry, lower, release, retreat.

The gripper (read from the vendored fragment + the boxes measured off Unitree's
STLs, `GraspGeometry`) is NOT a parallel gripper: a fixed lower jaw
(gripperStator, part of link06 after the import) and one jaw (gripperMover)
swinging about a hinge 0.1 m behind the tips. So the grasp is asymmetric — the
tool is placed with the FIXED pad a few mm off one cube face and the moving jaw
closes the cube onto it — and the closed pads meet the cube at an angle that
grows with the cube's width (`GraspGeometry.contact_angle`). That is why this
task spawns smaller cubes than the push task (`CUBE_SIZE_M`) and gives them a
grippy material (`CUBE_FRICTION`): chosen from the geometry, NOT yet measured
on GPU. See isaac/README.md for what is and is not verified.

A pick-and-place harvest always has the gripper (`push_task.resolve_gripper`),
so its schema is the 7-joint one: `action` (7,), `observation.state` (7,).
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np

import push_task as pt
import z1_urdf

TASK_KIND = "pick_place"

# -- the instruction variants ---------------------------------------------------
# Base colours, nameable at any shade the DR draws (`SHADE`).
COLOURS = {"red": (0.90, 0.08, 0.08), "blue": (0.08, 0.20, 0.90)}
PAD_COLOUR_NAME = "green"            # the goal marker's colour in z1_scene.py
SHADE = (0.75, 1.0)                  # brightness factor on a base colour
INSTRUCTION = "pick up the {cube} cube and place it on the {pad} pad"
# cube_0 is ALWAYS the cube to pick; the variant decides its colour.
VARIANTS = tuple(
    {"name": f"{target}_cube", "target": target, "distractor": distractor,
     "instruction": INSTRUCTION.format(cube=target, pad=PAD_COLOUR_NAME)}
    for target, distractor in (("red", "blue"), ("blue", "red")))
INSTRUCTIONS = tuple(v["instruction"] for v in VARIANTS)

# -- randomization ---------------------------------------------------------------
# Cube edge. The harvest's 4-7 cm cubes are too wide for the angular jaw (the
# pads would meet a 7 cm cube at ~55 deg and squeeze it out); 3-4 cm closes at
# 20-30 deg. The harvest's own size draw is mapped linearly into this range.
CUBE_SIZE_M = (0.030, 0.040)
# Friction of the cubes' own material in this task (PhysX averages it with the
# jaw's). CHOSEN, not identified: the real pads are rubber.
CUBE_FRICTION = 1.0
# The grasp is top-down with the tool vertical, and the wrist then sits 0.2 m
# above the jaw tips: measured with `Z1Kinematics` (scratch/t_afbb035e/reach2.py),
# a vertical tool at carry height (0.08 m) reaches a planar radius of 0.46 m and
# no further. So cube_0 is pulled in to this radius when the harvest drew it
# further out (`moved_for_reach_m`), and the pad is drawn inside it. Cubes beyond
# 0.42 m (the harvest goes to ~0.54 m) are therefore NOT covered by this task.
REACH_MAX_M = 0.42
PAD_SIZE_M = 0.10                    # side of the square pad (visual, on the table)
PAD_X_M = (0.22, REACH_MAX_M)
PAD_Y_M = (-0.20, 0.20)
PAD_MIN_TRAVEL_M = 0.12              # pad centre at least this far from cube_0
PAD_CLEAR_M = 0.12                   # ... and from cube_1 (pad half + jaw + cube)
CUBE_CLEAR_M = 0.12                  # cube_1 centre at least this far from cube_0
PAD_TRIES = 64

# -- success ---------------------------------------------------------------------
PLACE_TOL_M = 0.03                   # cube_0 centre within 3 cm (xy) of the pad centre
REST_TOL_M = 0.01                    # ... and its centre within 1 cm of resting height

# -- the expert: geometry and timing ---------------------------------------------
OPEN_AXIS_LOCAL = np.array([0.0, 0.0, 1.0])   # link06 axis the moving jaw opens toward
STATOR_GAP_M = 0.008                 # fixed pad to cube face when the tool arrives
TIP_HEIGHT_FRACTION = 0.4            # jaw tips this fraction of the cube up its side
TIP_MIN_Z_M = 0.010                  # ... but never lower than this above the table
OPEN_MARGIN_RAD = 0.45               # jaw opened this far beyond first contact
SQUEEZE_RAD = 0.05                   # jaw commanded this far past first contact
HOVER_Z_M = 0.08                     # tip height over the cube before descending
CARRY_Z_M = 0.08                     # tip height while carrying, and after release
PLACE_GAP_M = 0.004                  # the cube is let go this far above the table
RELEASE_BACKOFF_M = 0.005            # fixed pad moved off the cube face before lifting
CARRY_SPEED_M_S = 0.30
APPROACH_S = pt.APPROACH_S           # home -> hover, joint space
DESCEND_S = 0.7
CLOSE_S, GRASP_HOLD_S = 0.5, 0.3
LIFT_S = 0.6
CARRY_MIN_S = 0.5
LOWER_S = 0.7
OPEN_S, RELEASE_HOLD_S = 0.4, 0.3
BACKOFF_S, RETREAT_S = 0.15, 0.6
# A move waits for the MEASURED tip (the drives lag and sag) before the next one.
SETTLE_TOL_M = 0.004
SETTLE_MAX_FRAMES = 30
# After the lift the cube must have risen this far, or the grasp is retried.
LIFTED_MIN_M = 0.03
MAX_REGRASPS = 1
# Joint integral as in the push expert, but frozen while the reference moves
# faster than this: the push measured the integral winding up during fast
# travel (isaac-sim.md, seed 2 ep 8) and then overshooting ~1 cm.
JOINT_I_MAX_RATE_RAD_S = 0.5

# Frames: approach 1.3 + descend 0.7 + close 0.8 + lift 0.6 + carry <= 1.7 +
# lower 0.7 + release 0.7 + retreat 0.75 = ~7.3 s plus settles; 300 frames
# (10 s at 30 fps) leaves room for one regrasp.
DEFAULT_FRAMES = pt.DEFAULT_FRAMES[TASK_KIND]
DEFAULT_ROOT = pt.GRIPPER_ROOTS[TASK_KIND]
TASK_TEXT = pt.TASK_TEXT[TASK_KIND]


# -- gripper geometry ---------------------------------------------------------------
@dataclass(frozen=True)
class GraspGeometry:
    """The jaws, in link06's frame (x = tool axis, z = opening direction).

    `hinge_x`: jointGripper's axis. `tip_x`: far end of the jaws (the expert's
    tool point). `stator_pad_z`: the fixed jaw's inner face (a plane of
    constant z). `mover_pad_z`: the moving jaw's inner face in ITS frame, i.e.
    its signed offset from a line through the hinge. `pad_x`: where along the
    tool axis the flat pads run. `width_y`: jaw width."""

    hinge_x: float
    tip_x: float
    stator_pad_z: float
    mover_pad_z: float
    pad_x: tuple[float, float]
    width_y: float
    jaw_lower: float
    jaw_upper: float

    @classmethod
    def load(cls) -> "GraspGeometry":
        root = ET.fromstring(f"<fragment>{z1_urdf.GRIPPER_FRAGMENT.read_text()}</fragment>")
        joints = {e.get("name"): e for e in root if e.tag == "joint"}
        boxes = json.loads(z1_urdf.GRIPPER_COLLISION.read_text())["links"]

        def offset(joint: str) -> np.ndarray:
            return np.array([float(v) for v in joints[joint].find("origin").get("xyz").split()])

        stator = offset("gripperStator")
        hinge = stator + offset(z1_urdf.GRIPPER_JOINT_NAME)
        # The pads are each link's last box (its jaw tip); the stator's last
        # TWO boxes share the inner face, so the flat runs across both.
        s_tip, s_mid = boxes["gripperStator"]["boxes"][-1], boxes["gripperStator"]["boxes"][-2]
        m_tip = boxes["gripperMover"]["boxes"][-1]
        limit = joints[z1_urdf.GRIPPER_JOINT_NAME].find("limit")
        return cls(
            hinge_x=float(hinge[0]),
            tip_x=float(stator[0] + s_tip["xyz"][0] + s_tip["size"][0] / 2.0),
            stator_pad_z=float(stator[2] + s_tip["xyz"][2] + s_tip["size"][2] / 2.0),
            mover_pad_z=float(m_tip["xyz"][2] - m_tip["size"][2] / 2.0),
            pad_x=(float(stator[0] + s_mid["xyz"][0] - s_mid["size"][0] / 2.0),
                   float(stator[0] + s_tip["xyz"][0] + s_tip["size"][0] / 2.0)),
            width_y=float(min(s_tip["size"][1], m_tip["size"][1])),
            jaw_lower=float(limit.get("lower")), jaw_upper=float(limit.get("upper")))

    def contact_angle(self, width: float, edge_back_m: float) -> float:
        """Opening angle (rad, >= 0; jointGripper = minus this) at which the
        moving pad first touches a cube of `width` held against the fixed pad.

        The moving pad is a line through the hinge frame at offset
        `mover_pad_z`; it meets the cube at the cube's edge nearest the hinge,
        `edge_back_m` back from the jaw tips along the tool axis."""
        px = self.tip_x - self.hinge_x - float(edge_back_m)
        pz = self.stator_pad_z + float(width)
        r = math.hypot(px, pz)
        return math.acos(max(min(self.mover_pad_z / r, 1.0), -1.0)) - math.atan2(px, pz)

    def gap(self, angle: float, edge_back_m: float) -> float:
        """Distance between the pads at opening `angle`, measured at the point
        `edge_back_m` back from the tips — the inverse of `contact_angle`."""
        px = self.tip_x - self.hinge_x - float(edge_back_m)
        return (self.mover_pad_z + px * math.sin(angle)) / math.cos(angle) - self.stator_pad_z


def tip_height(cube_size: float) -> float:
    """Jaw-tip height above the table while grasping a cube resting on it."""
    return max(TIP_HEIGHT_FRACTION * float(cube_size), TIP_MIN_Z_M)


def jaw_commands(geometry: GraspGeometry, cube_size: float) -> tuple[float, float]:
    """`(open, closed)` jointGripper commands for a cube of `cube_size`: open
    = OPEN_MARGIN_RAD wider than first contact, closed = SQUEEZE_RAD past it
    (the position error is what presses the pad on the cube), both inside the
    joint's limits."""
    contact = geometry.contact_angle(cube_size, cube_size - tip_height(cube_size))
    opened = max(-(contact + OPEN_MARGIN_RAD), geometry.jaw_lower + 0.05)
    closed = min(-(contact - SQUEEZE_RAD), geometry.jaw_upper)
    return opened, closed


# -- randomization -------------------------------------------------------------------
def cube_yaw(quat_wxyz) -> float:
    """Yaw of a cube from its scalar-first quaternion (it rests flat)."""
    w, x, y, z = (float(v) for v in quat_wxyz)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def randomize(rng: np.random.Generator, cubes: list[dict]) -> dict:
    """Turn one harvest draw into a pick-and-place episode, in place, and
    return the task part: `{variant, instruction, goal}`.

    `cubes` are the harvest's own draws (position, yaw, size, mass, colour).
    Their sizes are mapped into `CUBE_SIZE_M`, their colours replaced by the
    variant's (cube_0 = the cube to pick), cube_0 is pulled inside the reach
    cap (`moved_for_reach_m`), and the pad is drawn inside it, a carry away
    from cube_0 and — when PAD_TRIES draws can find such a spot — clear of
    cube_1. cube_1 is then moved off cube_0 and off the pad if it is still in
    the way (`moved_for_pick_m`). Every generator draw happens here, after the
    harvest's, in a fixed order.
    """
    from domain_randomization import CUBE_SIZE_M as HARVEST_SIZE_M

    variant = VARIANTS[int(rng.integers(len(VARIANTS)))]
    shades = rng.uniform(*SHADE, size=len(cubes))
    lo, hi = HARVEST_SIZE_M
    for i, (cube, shade) in enumerate(zip(cubes, shades)):
        t = (cube["size_m"] - lo) / (hi - lo)
        cube["size_m"] = float(CUBE_SIZE_M[0] + t * (CUBE_SIZE_M[1] - CUBE_SIZE_M[0]))
        colour = variant["target"] if i == 0 else variant["distractor"]
        cube["colour"] = colour
        cube["rgb"] = [float(c * shade) for c in COLOURS[colour]]

    target = np.array(cubes[0]["position_xy_m"])
    radius = float(np.linalg.norm(target))
    if radius > REACH_MAX_M:
        pulled = target * (REACH_MAX_M / radius)
        cubes[0]["moved_for_reach_m"] = [float(v) for v in pulled - target]
        cubes[0]["position_xy_m"] = [float(v) for v in pulled]
        target = pulled
    def clear_of(pad) -> float:
        """How far `pad` is from being too close to cube_1 (>= 0: clear)."""
        return min((float(np.linalg.norm(pad - np.array(other["position_xy_m"])))
                    - max(PAD_CLEAR_M, CUBE_CLEAR_M) for other in cubes[1:]), default=0.0)

    # The pad: always a carry away from cube_0 and inside the reach; clear of
    # cube_1 where it stands if a try finds that, else as clear as any try got.
    best, best_clear = None, -math.inf
    for _ in range(PAD_TRIES):
        pad = np.array([rng.uniform(*PAD_X_M), rng.uniform(*PAD_Y_M)])
        if (float(np.linalg.norm(pad - target)) < PAD_MIN_TRAVEL_M
                or float(np.linalg.norm(pad)) > REACH_MAX_M):
            continue
        if clear_of(pad) > best_clear:
            best, best_clear = pad, clear_of(pad)
        if best_clear >= 0.0:
            break
    if best is None:  # 64 misses of a region that is most of the box: not reachable
        raise ValueError("no pad position satisfies the reach and travel limits")

    # cube_1 out of the way of the grasp and of the pad: slid straight away
    # from the point midway between them, in 5 mm steps, until it is clear of
    # both (moving it off one must not leave it on the other).
    middle = (target + best) / 2.0
    for other in cubes[1:]:
        start = np.array(other["position_xy_m"])
        delta = start - middle
        dist = float(np.linalg.norm(delta))
        direction = delta / dist if dist > 1e-6 else np.array([0.0, 1.0])
        here = start
        while (float(np.linalg.norm(here - target)) < CUBE_CLEAR_M
               or float(np.linalg.norm(here - best)) < PAD_CLEAR_M):
            dist += 0.005
            here = middle + direction * dist
        if here is not start:
            other["moved_for_pick_m"] = [float(v) for v in here - start]
            other["position_xy_m"] = [float(v) for v in here]
    goal = {"position_m": [float(best[0]), float(best[1]), cubes[0]["size_m"] / 2.0],
            "pad_size_m": PAD_SIZE_M,
            "travel_m": float(np.linalg.norm(best - target))}
    return {"variant": variant["name"], "instruction": variant["instruction"], "goal": goal}


# -- labels --------------------------------------------------------------------------
def goal_distance(env_state: np.ndarray, goal_xyz) -> tuple[np.ndarray, np.ndarray]:
    """`(planar distance, height above rest)` of cube_0 per frame against its
    rest pose on the pad. `env_state` is the push layout (cube_0 xyz first);
    `goal_xyz` is the pad centre at the height the cube's centre rests at."""
    env = np.asarray(env_state, dtype=np.float64)
    goal = np.asarray(goal_xyz, dtype=np.float64)
    return np.linalg.norm(env[:, :2] - goal[None, :2], axis=1), env[:, 2] - goal[2]


def placed(env_state: np.ndarray, goal_xyz) -> np.ndarray:
    """Per frame: cube_0 within PLACE_TOL_M of the pad centre AND resting on
    the table. A cube carried over the pad is not placed; neither is one that
    was dropped beside it."""
    planar, height = goal_distance(env_state, goal_xyz)
    return (planar <= PLACE_TOL_M) & (np.abs(height) <= REST_TOL_M)


def episode_labels(env_state: np.ndarray, goal_xyz) -> dict[str, np.ndarray]:
    """`next.reward` (float32, minus the 3-D distance to the rest pose on the
    pad), `next.success` (bool, `placed`) and `next.done` (last frame)."""
    planar, height = goal_distance(env_state, goal_xyz)
    done = np.zeros(len(planar), dtype=bool)
    done[-1] = True
    return {"next.reward": (-np.hypot(planar, height)).astype(np.float32),
            "next.success": placed(env_state, goal_xyz),
            "next.done": done}


def summarize_episode(episode: int, env_state: np.ndarray, goal_xyz) -> tuple[str, bool, float]:
    """The per-episode log line, its success flag and the final planar distance."""
    planar, height = goal_distance(env_state, goal_xyz)
    ok = bool(placed(env_state, goal_xyz)[-1])
    line = (f"  pick_place ep{episode}: cube_0-to-pad {planar[0]:.3f} -> {planar[-1]:.3f} m, "
            f"peak lift {float(height.max()) * 100:.1f} cm, final height {height[-1] * 100:+.1f} cm "
            f"(tol {PLACE_TOL_M:.2f} m, rest {REST_TOL_M:.2f} m) {'SUCCESS' if ok else 'miss'}")
    return line, ok, float(planar[-1])


# -- kinematics: IK with the wrist roll -----------------------------------------------
def _rotation_vector(R: np.ndarray) -> np.ndarray:
    """Axis * angle of a rotation matrix (the log map), stable near 0."""
    cos = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    angle = math.acos(cos)
    skew = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    norm = float(np.linalg.norm(skew))
    if norm < 1e-9:
        if angle < 1e-6:
            return np.zeros(3)
        # A half turn: the axis is the eigenvector of R for eigenvalue 1.
        axis = np.sqrt(np.maximum((np.diag(R) + 1.0) / 2.0, 0.0))
        return axis / max(float(np.linalg.norm(axis)), 1e-9) * angle
    return skew / norm * angle


def tool_frame(kin: pt.Z1Kinematics, q) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(tip, tool axis, opening direction)` in the world for arm joints `q`."""
    T = kin.frames(q)[-1]
    return (T[:3, :3] @ kin.tool_tip_local + T[:3, 3], T[:3, :3] @ kin.tool_axis_local,
            T[:3, :3] @ OPEN_AXIS_LOCAL)


def ik_pose(kin: pt.Z1Kinematics, q0, tip_des, axis_des, open_des, rot_weight: float = 0.3,
            iters: int = 80, damping: float = 0.03, tol: float = 5e-4) -> tuple[np.ndarray, float, float]:
    """Damped-least-squares IK on the FULL tool pose: tip at `tip_des`, tool
    axis along `axis_des`, jaws opening toward `open_des` (made orthogonal to
    the axis). `Z1Kinematics.ik` leaves the roll about the tool axis free, which
    a pusher does not care about and a gripper does. Returns
    `(q, tip error in m, orientation error in rad)`."""
    q = np.clip(np.asarray(q0, dtype=np.float64)[:6].copy(), kin.lower, kin.upper)
    axis_des = np.asarray(axis_des, dtype=np.float64)
    axis_des = axis_des / np.linalg.norm(axis_des)
    open_des = np.asarray(open_des, dtype=np.float64)
    open_des = open_des - axis_des * float(np.dot(open_des, axis_des))
    open_des = open_des / np.linalg.norm(open_des)
    local = np.column_stack([kin.tool_axis_local, np.cross(OPEN_AXIS_LOCAL, kin.tool_axis_local),
                             OPEN_AXIS_LOCAL])
    desired = np.column_stack([axis_des, np.cross(open_des, axis_des), open_des])
    W = np.diag([1.0, 1.0, 1.0, rot_weight, rot_weight, rot_weight])

    def error(q):
        J, tip, _ = kin.jacobian(q)
        R = kin.frames(q)[-1][:3, :3]
        return J, np.asarray(tip_des) - tip, _rotation_vector(desired @ (R @ local).T)

    for _ in range(iters):
        J, e_pos, e_rot = error(q)
        if np.linalg.norm(e_pos) < tol and np.linalg.norm(e_rot) < 1e-3:
            break
        Jw = W @ J
        dq = Jw.T @ np.linalg.solve(Jw @ Jw.T + damping ** 2 * np.eye(6),
                                    W @ np.concatenate([e_pos, e_rot]))
        step = np.abs(dq).max()
        if step > 0.25:
            dq *= 0.25 / step
        q = np.clip(q + dq, kin.lower, kin.upper)
    _, e_pos, e_rot = error(q)
    return q, float(np.linalg.norm(e_pos)), float(np.linalg.norm(e_rot))


# -- the scripted expert -----------------------------------------------------------------
DOWN = np.array([0.0, 0.0, -1.0])
# What follows each phase once its queued targets have been played.
FOLLOWS = {"approach": "settle_hover", "settle_hover": "descend", "descend": "settle_grasp",
           "settle_grasp": "close", "close": "lift", "lift": "check", "reopen": "settle_hover",
           "carry": "lower", "lower": "settle_place", "settle_place": "open",
           "open": "retreat", "retreat": "hold"}


class PickPlaceExpert:
    """Scripted top-down pick and place. Phases, by frame and by measured state:

    1. APPROACH — joint-space cosine ease (APPROACH_S) from home to an IK pose
       hovering over the grasp, tool straight down, jaws opening on the way.
    2. SETTLE — wait until the MEASURED tip is within SETTLE_TOL_M of the hover
       (the drives lag and sag), at most SETTLE_MAX_FRAMES. The grasp is then
       re-aimed at the cube as MEASURED (position and yaw).
    3. DESCEND — straight down, the fixed pad STATOR_GAP_M off one cube face,
       the open moving jaw on the other side; SETTLE again.
    4. CLOSE — the jaw closes SQUEEZE_RAD past first contact, pushing the cube
       onto the fixed pad, and holds.
    5. LIFT — straight up to CARRY_Z_M. CHECK: if the measured cube did not
       rise LIFTED_MIN_M the grasp missed: REOPEN and start again from the
       hover over wherever the cube now is (at most MAX_REGRASPS times).
    6. CARRY — at carry height to over the pad, aimed so the cube centre AS
       MEASURED in the jaws (not as planned) ends on the pad centre.
    7. LOWER to PLACE_GAP_M above the table, SETTLE, OPEN, back the fixed pad
       off the cube face, RETREAT straight up, HOLD.

    `step(i, cube_pose, q_measured)` returns the commanded positions of the six
    arm joints + jointGripper for frame i. `cube_pose` is cube_0 as measured at
    the end of the previous frame — `[x, y, z, qw, qx, qy, qz]` (or just
    `[x, y]`, without re-aiming or the lift check); `q_measured` the joints at
    that time. `velocity` is the reference's rate, the drives' feedforward; the
    arm command carries the push expert's joint integral, frozen while the
    reference moves fast (`JOINT_I_MAX_RATE_RAD_S`).
    """

    CUBE_OBS = 7   # how much of cube_0's pose `step` wants (the push expert takes 2)

    def __init__(self, kin: pt.Z1Kinematics, home, cube_xy, cube_yaw_rad: float,
                 cube_size: float, goal_xyz, frames: int, fps: int,
                 geometry: GraspGeometry | None = None) -> None:
        self.kin = kin
        self.geometry = geometry or GraspGeometry.load()
        self.home = np.asarray(home, dtype=np.float64)[:6].copy()
        self.size = float(cube_size)
        self.goal = np.asarray(goal_xyz, dtype=np.float64)[:2].copy()
        self.frames, self.fps, self.dt = int(frames), int(fps), 1.0 / float(fps)
        self.approach = max(int(round(APPROACH_S * fps)), 1)
        self.grasp_z = tip_height(self.size)
        self.jaw_open, self.jaw_closed = jaw_commands(self.geometry, self.size)
        # Tool axis to cube centre, along the opening direction, once the cube
        # is held against the fixed pad; STATOR_GAP_M further out on arrival.
        self.held_offset = self.size / 2.0 + self.geometry.stator_pad_z
        cube = np.asarray(cube_xy, dtype=np.float64)[:2]
        self.opening, self.q_hover, self.hover_err = self._choose_opening(cube, float(cube_yaw_rad))
        self.grasp_xy = self._grasp_xy(cube)
        self.q_ref = self.home.copy()      # the planned / IK joint path
        self.q_cmd = self.home.copy()
        self.jaw_ref = 0.0
        self.offset = np.zeros(6)          # integral correction added on top
        self.velocity = np.zeros(7, dtype=np.float32)
        self.tip_target = np.array([*self.grasp_xy, HOVER_Z_M])
        self.queue: list[tuple[np.ndarray, float]] = []
        self.wait = 0
        self.regrasps = 0
        self.ik_err = 0.0                  # worst tip error of any solved frame
        self.phase = "approach"
        self.history = ["approach"]

    # -- geometry -------------------------------------------------------------
    def _grasp_xy(self, cube_xy) -> np.ndarray:
        """Tool-axis xy that leaves the fixed pad STATOR_GAP_M off the cube."""
        return np.asarray(cube_xy, dtype=np.float64)[:2] - self.opening[:2] * (
            self.held_offset + STATOR_GAP_M)

    def _ik_seed(self, xy) -> np.ndarray:
        seed = np.array([math.atan2(xy[1], xy[0]), 1.2, -1.2, 0.0, 0.0, 0.0])
        return np.clip(seed, self.kin.lower, self.kin.upper)

    @staticmethod
    def _faces(yaw: float) -> list[np.ndarray]:
        """The four horizontal face normals of a cube at `yaw`."""
        return [np.array([math.cos(yaw + k * math.pi / 2.0), math.sin(yaw + k * math.pi / 2.0), 0.0])
                for k in range(4)]

    def _choose_opening(self, cube, yaw: float) -> tuple[np.ndarray, np.ndarray, float]:
        """Which of the cube's four faces the fixed pad goes against: the one
        whose hover AND place poses solve furthest from the joint limits."""
        span = (self.kin.upper - self.kin.lower) / 2.0
        mid = (self.kin.upper + self.kin.lower) / 2.0
        best = None
        for opening in self._faces(yaw):
            offset = opening[:2] * (self.held_offset + STATOR_GAP_M)
            hover = np.array([*(cube - offset), HOVER_Z_M])
            q, err, rot = ik_pose(self.kin, self._ik_seed(hover), hover, DOWN, opening)
            place = np.array([*(self.goal - offset), HOVER_Z_M])
            q_place, err_place, rot_place = ik_pose(self.kin, q, place, DOWN, opening)
            usage = max(float(np.abs((q - mid) / span).max()),
                        float(np.abs((q_place - mid) / span).max()))
            cost = usage + 1e3 * max(err, err_place) + 10.0 * max(rot, rot_place)
            if best is None or cost < best[0]:
                best = (cost, opening, q, max(err, err_place))
        return best[1], best[2], best[3]

    def _move(self, points, durations, jaw: float) -> list[tuple[np.ndarray, float]]:
        """Cosine-eased straight Cartesian segments from the current tip
        target through `points`, the jaw held at `jaw`."""
        out, here = [], np.asarray(self.tip_target, dtype=np.float64)
        for point, seconds in zip(points, durations):
            n = max(int(round(seconds * self.fps)), 1)
            for k in range(1, n + 1):
                ease = 0.5 - 0.5 * math.cos(math.pi * k / n)
                out.append((here * (1 - ease) + np.asarray(point) * ease, jaw))
            here = np.asarray(point, dtype=np.float64)
        return out

    def _jaw(self, target: float, seconds: float, hold_s: float) -> list[tuple[np.ndarray, float]]:
        """The tip held still while the jaw eases to `target`, then a hold."""
        n = max(int(round(seconds * self.fps)), 1)
        tip, start = np.asarray(self.tip_target, dtype=np.float64), self.jaw_ref
        eased = [(tip, start + (target - start) * (0.5 - 0.5 * math.cos(math.pi * k / n)))
                 for k in range(1, n + 1)]
        return eased + [(tip, target)] * max(int(round(hold_s * self.fps)), 0)

    def _aim(self, cube_pose) -> None:
        """Re-aim the grasp at the cube as measured: its position, and (given
        a quaternion) whichever of its faces is nearest the current opening."""
        if len(cube_pose) >= 7:
            faces = self._faces(cube_yaw(cube_pose[3:7]))
            self.opening = max(faces, key=lambda f: float(np.dot(f, self.opening)))
        self.grasp_xy = self._grasp_xy(cube_pose[:2])

    # -- the phase machine ------------------------------------------------------
    def _enter(self, phase: str, cube_pose, measured_tip) -> None:
        if phase == "check":  # a decision, not a motion: did the cube come up?
            lifted = len(cube_pose) < 3 or float(cube_pose[2]) - self.size / 2.0 >= LIFTED_MIN_M
            retry = not lifted and self.regrasps < MAX_REGRASPS
            self.regrasps += int(retry)
            phase = "reopen" if retry else "carry"
        self.phase = phase
        self.history.append(phase)
        tip = np.asarray(self.tip_target, dtype=np.float64)
        if phase.startswith("settle"):
            self.wait = 0
            self.queue = [(tip, self.jaw_ref)]
        elif phase == "descend":
            self._aim(cube_pose)
            over = np.array([*self.grasp_xy, tip[2]])
            down = np.array([*self.grasp_xy, self.grasp_z])
            self.queue = self._move([over, down], [0.15, DESCEND_S], self.jaw_open)
        elif phase == "close":
            self.queue = self._jaw(self.jaw_closed, CLOSE_S, GRASP_HOLD_S)
        elif phase == "lift":
            self.queue = self._move([np.array([tip[0], tip[1], CARRY_Z_M])], [LIFT_S], self.jaw_closed)
        elif phase == "reopen":
            self._aim(cube_pose)
            self.queue = self._jaw(self.jaw_open, OPEN_S, 0.0)
            over = np.array([*self.grasp_xy, HOVER_Z_M])
            seconds = max(CARRY_MIN_S, float(np.linalg.norm(over - tip)) / CARRY_SPEED_M_S)
            self.queue += self._move([over], [seconds], self.jaw_open)
        elif phase == "carry":
            # Where the cube sits in the jaws: measured when possible (it may
            # have slid on closing), else the planned offset from the tool axis.
            offset = self.opening[:2] * self.held_offset
            if measured_tip is not None and len(cube_pose) >= 2:
                seen = np.asarray(cube_pose[:2], dtype=np.float64) - measured_tip[:2]
                if float(np.linalg.norm(seen - offset)) <= self.size:
                    offset = seen
            over = np.array([*(self.goal - offset), CARRY_Z_M])
            seconds = max(CARRY_MIN_S, float(np.linalg.norm(over - tip)) / CARRY_SPEED_M_S)
            self.queue = self._move([over], [seconds], self.jaw_closed)
        elif phase == "lower":
            down = np.array([tip[0], tip[1], self.grasp_z + PLACE_GAP_M])
            self.queue = self._move([down], [LOWER_S], self.jaw_closed)
        elif phase == "open":
            self.queue = self._jaw(self.jaw_open, OPEN_S, RELEASE_HOLD_S)
        elif phase == "retreat":
            off = tip - np.array([*self.opening[:2], 0.0]) * RELEASE_BACKOFF_M
            up = np.array([off[0], off[1], CARRY_Z_M])
            self.queue = self._move([off, up], [BACKOFF_S, RETREAT_S], self.jaw_open)

    def _next(self, cube_pose, measured_tip) -> tuple[np.ndarray, float]:
        while not self.queue:
            if self.phase == "hold":
                return np.asarray(self.tip_target, dtype=np.float64), self.jaw_ref
            if self.phase.startswith("settle"):
                self.wait += 1
                settled = (measured_tip is None or float(
                    np.linalg.norm(measured_tip - self.tip_target)) <= SETTLE_TOL_M)
                if not (settled or self.wait >= SETTLE_MAX_FRAMES):
                    self.queue = [(np.asarray(self.tip_target), self.jaw_ref)]
                    break
            self._enter(FOLLOWS.get(self.phase, "hold"), cube_pose, measured_tip)
        return self.queue.pop(0)

    def step(self, i: int, cube_pose, q_measured=None) -> np.ndarray:
        cube_pose = np.asarray(cube_pose, dtype=np.float64)
        measured = (np.asarray(q_measured, dtype=np.float64)[:6]
                    if q_measured is not None else None)
        measured_tip = self.kin.tool(measured)[0] if measured is not None else None
        ref_prev, jaw_prev = self.q_ref.copy(), self.jaw_ref
        slow = float(np.abs(self.velocity[:6]).max()) <= JOINT_I_MAX_RATE_RAD_S
        if measured is not None and i > 0 and slow:
            self.offset = np.clip(self.offset + pt.JOINT_I_GAIN * (ref_prev - measured),
                                  -pt.JOINT_I_MAX_RAD, pt.JOINT_I_MAX_RAD)
        if i < self.approach:
            ease = 0.5 - 0.5 * math.cos(math.pi * (i + 1) / self.approach)
            q_ref = self.home * (1 - ease) + self.q_hover * ease
            jaw = self.jaw_open * ease
        else:
            tip, jaw = self._next(cube_pose, measured_tip)
            self.tip_target = tip
            q_ref, err, _ = ik_pose(self.kin, self.q_ref, tip, DOWN, self.opening)
            self.ik_err = max(self.ik_err, err)
        self.q_ref, self.jaw_ref = np.asarray(q_ref, dtype=np.float64), float(jaw)
        self.q_cmd = np.clip(self.q_ref + self.offset, self.kin.lower, self.kin.upper)
        self.velocity = np.append((self.q_ref - ref_prev) / self.dt,
                                  (self.jaw_ref - jaw_prev) / self.dt).astype(np.float32)
        return np.append(self.q_cmd, self.jaw_ref).astype(np.float32)
