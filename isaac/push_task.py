#!/usr/bin/env python3
"""The push-to-goal task for the Z1 harvest — Isaac-free on purpose.

`z1_harvest.py` builds a `SimulationApp` at import, so everything that decides
WHAT the task is lives here and is tested offline (`test_harvest_offline.py`):

* the goal: per episode, a point +0.10..+0.20 m along +x from cube_0's spawn,
  kept inside the arm's reach (`sample_goal`, drawn by `domain_randomization`);
* the labels: `next.reward` = minus the planar cube_0-to-goal distance,
  `next.success` = that distance within `SUCCESS_TOL_M`, `next.done` = last
  frame (`episode_labels`); an episode succeeds when its LAST frame succeeds;
* the scripted expert: Z1 forward kinematics read from the vendored URDF, a
  damped-least-squares IK on the tool point, and a closed-loop pusher that
  re-aims at the cube it measures every frame (`PushExpert`).

The Z1 has NO gripper, so the "tool" is link06 itself — the last URDF link, a
51 mm long, 32.5 mm radius cylinder along its own x axis. The pusher puts the
flat end of that cylinder just above the table and drives its side into the
back face of cube_0. Kinematics come from the URDF rather than PhysX's Jacobian
so the controller is testable without a GPU; the harvest prints the PhysX-vs-
URDF tool position once per run, so a mismatch would be visible, not silent.

The recorded `action` stays the COMMANDED joint positions (6,), exactly as in
the sweep, so a push dataset is a schema superset of a sweep dataset.

WITH THE GRIPPER (`Z1_GRIPPER=1`, off by default) the arm carries Unitree's
gripper beyond link06, so three things change and nothing else does:
`Z1Kinematics(gripper=True)` moves the tool point to the tip of the CLOSED jaws
(read from the vendored fragment + measured boxes, not hardcoded); the push is
done with the jaws closed, after `gripper_gesture` has opened and re-closed
them in the air during the approach (a commanded gesture, NOT a grasp — it is
what makes the 7th dimension carry motion); and `harvest_features(gripper=True)`
is the 7-joint schema: `action` (7,), `observation.state` (7,) = measured joint
positions, `observation.velocity` (7,) = measured joint velocities.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

import z1_urdf

HERE = Path(__file__).resolve().parent
VENDORED_URDF = HERE / "assets" / "z1" / "z1.urdf"
JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]

# -- the task -----------------------------------------------------------------
GOAL_DX_M = (0.10, 0.20)      # goal = cube_0 spawn + dx along +x
# Planar distance from the Z1 base the TOOL must reach to put cube_0 on the
# goal: the arm's nominal reach is ~0.7 m, but the tool trails the cube centre
# by half a cube + the link06 radius, and needs a usable wrist pose there.
GOAL_MAX_RADIUS_M = 0.62
SUCCESS_TOL_M = 0.03          # cube_0 centre within 3 cm (xy) of the goal
TASK_PUSH = "push cube_0 to the goal marker with the Z1 arm"

# -- pusher geometry/tuning ---------------------------------------------------
CLEARANCE_M = 0.03            # gap behind the cube before contact
APPROACH_Z_M = 0.14           # tool-tip height when hovering behind the cube
GROUND_GAP_M = 0.012          # lowest point of the tool above the table
PUSH_LEAD_M = 0.03            # how far "into" the cube the tool is aimed
PUSH_SPEED_M_S = 0.18         # cap on the tool target's speed while pushing
# Tool tilt from vertical by planar reach: vertical (the cylinder's SIDE meets
# the cube's back face) out to TILT_START_M, then up to TILT_MAX_DEG at
# TILT_FULL_M, where a vertical wrist runs out of reach. Measured on GPU
# (t_0ff46c33): a steep 35-60 deg end face acts as a wedge and rides up onto
# the cube's top edge, dragging and lifting it instead of pushing it.
TILT_START_M, TILT_FULL_M, TILT_MAX_DEG = 0.45, 0.60, 25.0
APPROACH_S = 1.3              # home -> hover, joint space
DESCEND_S = 0.4               # hover -> push height
# Re-approach (see PushExpert): when cube_0 is more than REAPPROACH_LATERAL_M
# off the push line, back off REAPPROACH_BACKOFF_M, lift to REAPPROACH_Z_M,
# travel to behind it on a new line and descend (REAPPROACH_S per leg).
REAPPROACH_LATERAL_M = 0.015
REAPPROACH_BACKOFF_M = 0.03
REAPPROACH_Z_M = 0.09
REAPPROACH_S = (0.25, 0.4, 0.3)
MAX_REAPPROACHES = 2
# The push starts only once the MEASURED tip is this close to the push-height
# target (the default drives lag ~0.2 s), or after SETTLE_MAX_FRAMES.
SETTLE_TOL_M = 0.012
SETTLE_MAX_FRAMES = 15
# Stop advancing once the cube centre is this close to the goal along the push,
# and slow down before it: speed cap = max(PUSH_MIN_SPEED_M_S, RAMP_GAIN * ahead).
STOP_AHEAD_M = 0.012
PUSH_MIN_SPEED_M_S = 0.04
RAMP_GAIN_PER_S = 2.5
# Lateral steering: a yawed cube pushed on a face slides along the face normal,
# and merely re-aiming at the goal corrects too weakly (measured: 3-7 cm side
# drift). The push direction also leans against the cube's lateral offset from
# the ORIGINAL start->goal line, by STEER_GAIN times that offset, but never more
# than STEER_MAX_DEG off that line: steering harder sends the tool sideways
# across the cube's back face (measured: a ~90 deg re-aim shoved it off course).
STEER_GAIN = 1.5
STEER_MAX_DEG = 20.0
# Steady-state joint error: with the importer's default drives (stiffness 400,
# damping 40) the measured joints sit a constant ~0.04-0.06 rad off their
# targets on joint1/joint2 even at rest (gravity sag, and a joint1 offset that
# put the tool ~2 cm to the side of where it was aimed). The command adds an
# integral term: offset += JOINT_I_GAIN * (reference - measured), clipped.
JOINT_I_GAIN = 0.3
JOINT_I_MAX_RAD = 0.2
# cube_1 is moved aside (domain_randomization) if it lies within this lateral
# distance (plus both half-edges) of cube_0's push line, or this far behind it.
CORRIDOR_HALF_WIDTH_M = 0.07
CORRIDOR_BEHIND_M = 0.10

# -- task selection (Z1_HARVEST_TASK) ------------------------------------------
TASK_ENV = "Z1_HARVEST_TASK"
DEFAULT_TASK = "push"
TASK_SWEEP = "sweep the workspace with the Z1 arm"
# `pick_place` is defined in pick_place_task.py (which imports this module, so
# only what task SELECTION needs is repeated here). Its text is the dataset-level
# description: every episode stores its own instruction as the LeRobot task.
TASK_PICK_PLACE = "pick up the named cube and place it on the green pad with the Z1 gripper"
TASK_TEXT = {"push": TASK_PUSH, "sweep": TASK_SWEEP, "pick_place": TASK_PICK_PLACE}
# Tasks with a goal: environment_state (17) and next.reward/success/done.
LABELLED_TASKS = ("push", "pick_place")
# Tasks that cannot be done without the gripper: Z1_GRIPPER is implied.
GRIPPER_TASKS = ("pick_place",)
# Push episodes are longer: a re-approach costs ~1 s on top of the ~2.7 s
# approach + push. Sweep keeps the 120 frames every earlier harvest used.
# Pick-and-place is ~7.5 s of scripted motion plus room for one regrasp.
DEFAULT_FRAMES = {"push": 180, "sweep": 120, "pick_place": 300}
DEFAULT_ROOTS = {"push": "/data/lerobot/brainstack/z1_sim_push_v0",
                 "sweep": "/data/lerobot/brainstack/z1_sim_sweep_v0"}
# A gripper harvest has a different schema (7 joints), so it never shares a
# default root with the 6-DoF dataset of the same task.
GRIPPER_ROOTS = {"push": "/data/lerobot/brainstack/z1_sim_push_gripper_v0",
                 "sweep": "/data/lerobot/brainstack/z1_sim_sweep_gripper_v0",
                 # pick_place has no 6-DoF dataset: it is always a gripper harvest.
                 "pick_place": "/data/lerobot/brainstack/z1_sim_pick_place_gripper_v0"}

# -- the gripper (Z1_GRIPPER) ---------------------------------------------------
GRIPPER_ENV = "Z1_GRIPPER"
# How far the scripted gesture opens the jaws: jointGripper runs 0 (closed) to
# -pi/2 (fully open); half-way is plenty to be unmistakable in the data and
# keeps the drive off its limit stop.
GRIPPER_OPEN_RAD = -0.8
# The gripper joint's OWN position drive, set by the harvest after every reset.
# CHOSEN, NOT IDENTIFIED: the arm's importer default (400 / 40) on a jaw whose
# inertia about its hinge is ~1e-3 kg m^2 is needlessly stiff; these keep it
# overdamped with half the arm's lag (damping/stiffness = 0.05 s). The real
# gripper's controller gains are unknown — see isaac/README.md.
GRIPPER_STIFFNESS = 80.0      # N m / rad
GRIPPER_DAMPING = 4.0         # N m s / rad


def resolve_gripper(environ) -> bool:
    """Z1_GRIPPER: unset, empty, 0, false, no, off -> the bare 6-DoF arm —
    unless Z1_HARVEST_TASK is a task that needs the gripper (GRIPPER_TASKS)."""
    if (environ.get(TASK_ENV) or "").strip().lower() in GRIPPER_TASKS:
        return True
    return (environ.get(GRIPPER_ENV) or "").strip().lower() not in ("", "0", "false", "no", "off")


def resolve_task(environ) -> tuple[str, str]:
    """`(task, dataset root)` from Z1_HARVEST_TASK / Z1_HARVEST_ROOT. The root
    follows the task (and Z1_GRIPPER) unless set explicitly (an empty value
    counts as unset, which is what compose passes when nothing is chosen)."""
    task = (environ.get(TASK_ENV) or DEFAULT_TASK).strip().lower()
    if task not in TASK_TEXT:
        raise ValueError(f"{TASK_ENV}={task!r}: expected one of {sorted(TASK_TEXT)}")
    roots = GRIPPER_ROOTS if resolve_gripper(environ) else DEFAULT_ROOTS
    root = (environ.get("Z1_HARVEST_ROOT") or "").strip() or roots[task]
    return task, root


def gripper_gesture(i: int, fps: int) -> tuple[float, float]:
    """`(commanded jointGripper position, its rate)` at frame `i`: the jaws
    open to GRIPPER_OPEN_RAD and close again over the approach (APPROACH_S),
    then stay closed — the push itself is done with a closed gripper. The whole
    gesture happens in the air, before the tool descends behind the cube, so it
    cannot disturb the task. The rate is the drive's velocity feedforward, the
    same convention as `PushExpert.velocity`."""
    n = max(int(round(APPROACH_S * fps)), 1)

    def position(k: int) -> float:
        return GRIPPER_OPEN_RAD * math.sin(math.pi * k / n) ** 2 if 0 < k < n else 0.0

    return position(i + 1), (position(i + 1) - position(i)) * fps


def sample_goal(rng: np.random.Generator, cube_xy, cube_size: float) -> dict:
    """One goal for cube_0: `{position_m: [x, y, z], dx_m}`.

    dx is uniform in GOAL_DX_M but capped so the goal stays within
    GOAL_MAX_RADIUS_M of the base; the cap never pushes dx below the 0.10 m
    floor for any cube the DR can spawn (x <= 0.50, |y| <= 0.20).
    `z` is where the cube centre rests (half its edge), so the goal is a pose
    the cube can actually occupy.
    """
    x, y = float(cube_xy[0]), float(cube_xy[1])
    lo, hi = GOAL_DX_M
    x_max = math.sqrt(max(GOAL_MAX_RADIUS_M ** 2 - y * y, 0.0)) - x
    hi = max(min(hi, x_max), lo)
    dx = float(rng.uniform(lo, hi))
    return {"position_m": [x + dx, y, float(cube_size) / 2.0], "dx_m": dx}


def goal_distance(env_state: np.ndarray, goal_xyz) -> np.ndarray:
    """Planar (xy) cube_0-to-goal distance per frame. `env_state` is the
    push layout: cube_0 xyz is columns 0..2."""
    env = np.asarray(env_state, dtype=np.float64)
    goal = np.asarray(goal_xyz, dtype=np.float64)
    return np.linalg.norm(env[:, :2] - goal[None, :2], axis=1)


def episode_labels(env_state: np.ndarray, goal_xyz,
                   tol: float = SUCCESS_TOL_M) -> dict[str, np.ndarray]:
    """`next.reward` (float32, -distance), `next.success` (bool, distance <=
    tol at that frame) and `next.done` (bool, last frame only), each `(T,)`."""
    dist = goal_distance(env_state, goal_xyz)
    done = np.zeros(len(dist), dtype=bool)
    done[-1] = True
    return {"next.reward": (-dist).astype(np.float32),
            "next.success": dist <= tol,
            "next.done": done}


ENV_STATE_NAMES_PUSH = (
    [f"cube_0.{k}" for k in ("x", "y", "z", "qw", "qx", "qy", "qz")]
    + [f"cube_1.{k}" for k in ("x", "y", "z", "qw", "qx", "qy", "qz")]
    + ["goal.x", "goal.y", "goal.z"]
)


def harvest_features(task: str, joint_names=JOINT_NAMES, gripper: bool = False) -> dict:
    """The LeRobot features a harvest of `task` writes (images added later,
    once the camera probe has run). Sweep is the schema every earlier harvest
    had; push is a strict superset: same action/state, environment_state
    widened from cube_0 (7) to cube_0 + cube_1 + goal (17), plus labels.

    `gripper=True` is the 7-joint arm (the six arm joints + `jointGripper`,
    index 6): `action` (7,) commanded positions, `observation.state` (7,)
    MEASURED POSITIONS ONLY, and the measured velocities in their own
    `observation.velocity` (7,) — so action and state line up joint for joint,
    which the 6-DoF layout (state = 6 positions then 6 velocities) does not.
    Without it the features are exactly what they were."""
    names = list(joint_names)
    if not gripper:
        state = {"dtype": "float32", "shape": (12,),
                 "names": [f"{n}.pos" for n in names] + [f"{n}.vel" for n in names]}
        features = {"action": {"dtype": "float32", "shape": (6,), "names": names},
                    "observation.state": state}
    else:
        if z1_urdf.GRIPPER_JOINT_NAME not in names:
            names.append(z1_urdf.GRIPPER_JOINT_NAME)
        vector = {"dtype": "float32", "shape": (len(names),)}
        features = {"action": {**vector, "names": names},
                    "observation.state": {**vector, "names": [f"{n}.pos" for n in names]},
                    "observation.velocity": {**vector, "names": [f"{n}.vel" for n in names]}}
    features["observation.environment_state"] = {"dtype": "float32", "shape": (7,),
                                                 "names": ENV_STATE_NAMES_PUSH[:7]}
    if task in LABELLED_TASKS:
        features["observation.environment_state"] = {
            "dtype": "float32", "shape": (len(ENV_STATE_NAMES_PUSH),),
            "names": list(ENV_STATE_NAMES_PUSH)}
        features["next.reward"] = {"dtype": "float32", "shape": (1,), "names": None}
        features["next.success"] = {"dtype": "bool", "shape": (1,), "names": None}
        features["next.done"] = {"dtype": "bool", "shape": (1,), "names": None}
    return features


def summarize_episode(episode: int, env_state: np.ndarray, goal_xyz,
                      tol: float = SUCCESS_TOL_M) -> tuple[str, bool, float]:
    """The per-episode log line, its success flag and the final distance."""
    dist = goal_distance(env_state, goal_xyz)
    moved = float(np.linalg.norm(env_state[-1, :2] - env_state[0, :2]))
    ok = bool(dist[-1] <= tol)
    line = (f"  push ep{episode}: cube_0-to-goal {dist[0]:.3f} -> {dist[-1]:.3f} m "
            f"(cube moved {moved:.3f} m, tol {tol:.2f}) {'SUCCESS' if ok else 'miss'}")
    return line, ok, float(dist[-1])


# -- Z1 kinematics from the URDF ------------------------------------------------
def _rpy_matrix(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = (math.cos(r), math.sin(r), math.cos(p),
                              math.sin(p), math.cos(y), math.sin(y))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    C = 1.0 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def gripper_tool_geometry() -> tuple[float, float, float]:
    """`(tip x, contact radius, envelope radius)` of the CLOSED gripper in
    link06's frame, from the vendored fragment (mount + hinge offsets) and the
    boxes measured off Unitree's STLs — the same shapes PhysX collides with.

    tip x: the far end of the jaws along link06's x (the tool axis). The jaw
    tips are the last box of each gripper link; around the tool axis they span
    a rectangle. Contact radius = half its SHORTER side (the least the tool can
    stick out toward the cube — the expert must not stop short of contact);
    envelope radius = its far corner (the most it can, at any wrist roll — used
    for ground clearance and the stand-off behind the cube)."""
    joints = {e.get("name"): e for e in ET.fromstring(
        f"<fragment>{z1_urdf.GRIPPER_FRAGMENT.read_text()}</fragment>") if e.tag == "joint"}
    boxes = json.loads(z1_urdf.GRIPPER_COLLISION.read_text())["links"]

    def offset(joint: str) -> np.ndarray:
        return np.array([float(v) for v in joints[joint].find("origin").get("xyz").split()])

    stator = offset("gripperStator")
    origins = {"gripperStator": stator,
               "gripperMover": stator + offset(z1_urdf.GRIPPER_JOINT_NAME)}
    tip_x, lo, hi = 0.0, np.full(2, np.inf), np.full(2, -np.inf)
    for link, origin in origins.items():
        for box in boxes[link]["boxes"]:
            centre, half = origin + np.array(box["xyz"]), np.array(box["size"]) / 2.0
            tip_x = max(tip_x, float(centre[0] + half[0]))
        # `box` is now the link's last one: its jaw tip.
        lo, hi = np.minimum(lo, (centre - half)[1:]), np.maximum(hi, (centre + half)[1:])
    contact = float(((hi - lo) / 2.0).min())
    envelope = float(np.linalg.norm(np.maximum(np.abs(lo), np.abs(hi))))
    return tip_x, contact, envelope


class Z1Kinematics:
    """Serial-chain FK + tool-point Jacobian for joint1..joint6, read from the
    URDF (origins, axes, limits, and link06's collision cylinder = the tool).

    `gripper=True`: the arm carries the gripper, so the tool point is the tip
    of the closed jaws further along link06's x (`gripper_tool_geometry`). The
    six arm joints and their FK are the same either way."""

    def __init__(self, urdf_path: str | Path = VENDORED_URDF, gripper: bool = False) -> None:
        root = ET.parse(urdf_path).getroot()
        joints = {j.get("name"): j for j in root.findall("joint")}
        self.origins, self.axes, lo, hi = [], [], [], []
        for name in JOINT_NAMES:
            j = joints[name]
            o = j.find("origin")
            xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
            rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            T = np.eye(4)
            T[:3, :3] = _rpy_matrix(*rpy)
            T[:3, 3] = xyz
            self.origins.append(T)
            axis = np.array([float(v) for v in j.find("axis").get("xyz").split()])
            self.axes.append(axis / np.linalg.norm(axis))
            lim = j.find("limit")
            lo.append(float(lim.get("lower")))
            hi.append(float(lim.get("upper")))
        self.lower, self.upper = np.array(lo), np.array(hi)
        # Fixed joints from the world down to joint1's parent (world -> link00).
        self.base = np.eye(4)
        parent = joints["joint1"].find("parent").get("link")
        by_child = {j.find("child").get("link"): j for j in joints.values()}
        while parent in by_child:
            j = by_child[parent]
            o = j.find("origin")
            T = np.eye(4)
            if o is not None:
                T[:3, :3] = _rpy_matrix(*[float(v) for v in o.get("rpy", "0 0 0").split()])
                T[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
            self.base = T @ self.base
            parent = j.find("parent").get("link")
        # The tool: link06's collision cylinder (along link06 x after rpy 0 pi/2 0).
        link06 = next(lk for lk in root.findall("link") if lk.get("name") == "link06")
        coll = link06.find("collision")
        cyl = coll.find("geometry/cylinder")
        cxyz = np.array([float(v) for v in coll.find("origin").get("xyz").split()])
        crpy = [float(v) for v in coll.find("origin").get("rpy").split()]
        cyl_axis = _rpy_matrix(*crpy)[:, 2]
        self.tool_radius = float(cyl.get("radius"))
        self.tool_axis_local = cyl_axis / np.linalg.norm(cyl_axis)
        # The tool point is the centre of the cylinder's far end face.
        self.tool_tip_local = cxyz + self.tool_axis_local * float(cyl.get("length")) / 2.0
        # How far the tool can reach sideways at any roll about its axis: the
        # cylinder's own radius, so the bare arm's numbers are what they were.
        self.tool_envelope_radius = self.tool_radius
        if gripper:
            tip_x, self.tool_radius, self.tool_envelope_radius = gripper_tool_geometry()
            self.tool_tip_local = self.tool_axis_local * tip_x

    def frames(self, q) -> list[np.ndarray]:
        """World transform of each joint's child link (link01..link06)."""
        T = self.base.copy()
        out = []
        for origin, axis, angle in zip(self.origins, self.axes, np.asarray(q, dtype=np.float64)):
            R = np.eye(4)
            R[:3, :3] = _axis_angle(axis, float(angle))
            T = T @ origin @ R
            out.append(T)
        return out

    def tool(self, q) -> tuple[np.ndarray, np.ndarray]:
        """`(tip xyz, tool axis)` in the world (= Z1 base) frame."""
        T = self.frames(q)[-1]
        return T[:3, :3] @ self.tool_tip_local + T[:3, 3], T[:3, :3] @ self.tool_axis_local

    def link06_position(self, q) -> np.ndarray:
        return self.frames(q)[-1][:3, 3]

    def jacobian(self, q) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """`(J (6x6), tip, axis)`: linear rows for the tip, angular rows."""
        frames = self.frames(q)
        T6 = frames[-1]
        tip = T6[:3, :3] @ self.tool_tip_local + T6[:3, 3]
        J = np.zeros((6, len(frames)))
        for i, T in enumerate(frames):
            z = T[:3, :3] @ self.axes[i]
            J[:3, i] = np.cross(z, tip - T[:3, 3])
            J[3:, i] = z
        return J, tip, T6[:3, :3] @ self.tool_axis_local

    def ik(self, q0, tip_des, axis_des, rot_weight: float = 0.3,
           iters: int = 60, damping: float = 0.03, tol: float = 5e-4) -> tuple[np.ndarray, float]:
        """Damped-least-squares IK: tip to `tip_des`, tool axis toward
        `axis_des` (a soft, weighted objective), joint limits by clipping.
        Returns `(q, tip position error in m)`."""
        q = np.clip(np.asarray(q0, dtype=np.float64).copy(), self.lower, self.upper)
        axis_des = np.asarray(axis_des, dtype=np.float64)
        axis_des = axis_des / np.linalg.norm(axis_des)
        W = np.diag([1.0, 1.0, 1.0, rot_weight, rot_weight, rot_weight])
        err = float("inf")
        for _ in range(iters):
            J, tip, axis = self.jacobian(q)
            e_pos = np.asarray(tip_des) - tip
            err = float(np.linalg.norm(e_pos))
            e = W @ np.concatenate([e_pos, np.cross(axis, axis_des)])
            if err < tol and np.linalg.norm(e[3:]) < 1e-3:
                break
            Jw = W @ J
            dq = Jw.T @ np.linalg.solve(Jw @ Jw.T + damping ** 2 * np.eye(6), e)
            step = np.abs(dq).max()
            if step > 0.25:
                dq *= 0.25 / step
            q = np.clip(q + dq, self.lower, self.upper)
        _, tip, _ = self.jacobian(q)
        return q, float(np.linalg.norm(np.asarray(tip_des) - tip))


# -- the scripted expert ------------------------------------------------------
def tool_pose_for(radius_xy: float, tool_radius: float) -> tuple[float, float]:
    """`(tilt from vertical in rad, tip height)` for a tool target at planar
    distance `radius_xy` from the base: vertical close in, tilting outward
    with reach (a vertical wrist runs out of reach first). The tip height keeps
    the lowest point of the tilted end face GROUND_GAP_M above the table."""
    t = float(np.clip((radius_xy - TILT_START_M) / (TILT_FULL_M - TILT_START_M), 0.0, 1.0))
    tilt = math.radians(TILT_MAX_DEG * t)
    return tilt, GROUND_GAP_M + tool_radius * math.sin(tilt)


class PushExpert:
    """Closed-loop scripted pusher. Phases, by frame and by measured state:

    1. APPROACH — joint-space cosine ease (APPROACH_S) from home to an IK pose
       hovering behind cube_0, on the far side from the goal, tool down.
    2. DESCEND — straight down (DESCEND_S) to push height, behind the cube.
    3. SETTLE — wait until the MEASURED tip is within SETTLE_TOL_M of the push
       pose (the drives lag), at most SETTLE_MAX_FRAMES.
    4. PUSH — every frame: aim the tool's side `PUSH_LEAD_M` into the MEASURED
       cube along the push line (leaning at most STEER_MAX_DEG against the
       cube's lateral drift), at most `PUSH_SPEED_M_S` and slowing near the
       goal, never past the point that leaves the cube on the goal.
    5. REAPPROACH — a point pusher cannot steer a yawed cube back (it slides
       along its face normal), so when the cube drifts more than
       REAPPROACH_LATERAL_M off the line: back off and lift, travel above it
       to behind the cube on a NEW cube->goal line, descend, settle, push again
       (at most MAX_REAPPROACHES times).
    6. HOLD — once the cube is within half the tolerance, or STOP_AHEAD_M of
       the goal along the line, freeze the tool where it MEASURES (the command
       runs ahead of the arm, so freezing the command would keep pushing).

    `step(i, cube_xy, q_measured)` returns the commanded joint positions for
    frame i; IK is warm-started from the previous reference so the joint path
    is continuous. `q_measured` (joints at the end of the previous frame)
    drives the settle gate, the hold pose and the joint integral term
    (`JOINT_I_*`); the expert still runs open-loop on the arm without it.
    `velocity` is the reference's rate, the drives' velocity feedforward.
    """

    def __init__(self, kin: Z1Kinematics, home, cube_xy, cube_size: float,
                 goal_xyz, frames: int, fps: int) -> None:
        self.kin = kin
        self.home = np.asarray(home, dtype=np.float64)[:6].copy()
        self.half = float(cube_size) / 2.0
        self.goal = np.asarray(goal_xyz, dtype=np.float64)[:2]
        self.frames, self.fps, self.dt = int(frames), int(fps), 1.0 / float(fps)
        self.approach = max(int(round(APPROACH_S * fps)), 1)
        # Hover/descend point: cube half-diagonal (any yaw) + tool radius + clearance.
        self.standoff = self.half * math.sqrt(2.0) + kin.tool_envelope_radius + CLEARANCE_M
        cube = np.asarray(cube_xy, dtype=np.float64)[:2]
        self._set_line(cube)
        self.hover = np.array([*self.down[:2], APPROACH_Z_M])
        self.q_hover, self.hover_err = self._solve(self.hover, self._ik_seed(self.down[:2]))
        self.q_cmd = self.home.copy()
        self.q_ref = self.home.copy()      # the planned / IK joint path
        self.offset = np.zeros(6)          # integral correction added on top
        # Joint-velocity feedforward for the drives: the reference's own rate.
        # Position-only targets (velocity target 0) lag by damping/stiffness =
        # 40/400 = 0.1 s at any speed — measured on GPU as 0.05-0.09 rad on
        # joint1, which put the tool on the wrong side of the cube while
        # steering. Not recorded: `action` stays positions.
        self.velocity = np.zeros(6, dtype=np.float32)
        self.tip_target = None
        self.queue: list[np.ndarray] = self._move([self.down], [DESCEND_S], start=self.hover)
        self.settle_frames = 0
        self.reapproaches = 0
        self.phase = "approach"

    # -- geometry -------------------------------------------------------------
    def _set_line(self, cube) -> None:
        """A push line from the cube to the goal, and its start (push) pose."""
        self.line = self._unit(self.goal - cube)
        self.normal = np.array([-self.line[1], self.line[0]])   # left-hand normal
        self.direction = self.line.copy()
        start_xy = cube - self.line * self.standoff
        _, z_push = tool_pose_for(float(np.linalg.norm(start_xy)), self.kin.tool_envelope_radius)
        self.down = np.array([*start_xy, z_push])

    def contact(self, xy) -> float:
        """Tip-to-cube-centre distance (along the push) at first contact: the
        cylinder's side, r*cos(tilt) out from the axis, meets the back face."""
        tilt, _ = tool_pose_for(float(np.linalg.norm(xy)), self.kin.tool_radius)
        return self.half + self.kin.tool_radius * math.cos(tilt)

    def ahead(self, cube) -> float:
        """How far cube_0 still is from the goal along the current push line."""
        return float(np.dot(self.goal - np.asarray(cube, dtype=np.float64)[:2], self.line))

    def lateral(self, cube) -> float:
        """cube_0's signed offset from the current push line."""
        return float(np.dot(np.asarray(cube, dtype=np.float64)[:2] - self.goal, self.normal))

    @staticmethod
    def _unit(v) -> np.ndarray:
        n = float(np.linalg.norm(v))
        return np.asarray(v, dtype=np.float64) / n if n > 1e-9 else np.array([1.0, 0.0])

    def _ik_seed(self, xy) -> np.ndarray:
        """An elbow-up seed facing the target, so DLS does not start folded."""
        seed = np.array([math.atan2(xy[1], xy[0]), 1.2, -1.2, 0.0, 0.0, 0.0])
        return np.clip(seed, self.kin.lower, self.kin.upper)

    def _axis(self, tip) -> np.ndarray:
        tilt, _ = tool_pose_for(float(np.linalg.norm(tip[:2])), self.kin.tool_radius)
        d = self._unit(tip[:2])  # tilt outward, along the arm's radial line
        return np.array([d[0] * math.sin(tilt), d[1] * math.sin(tilt), -math.cos(tilt)])

    def _solve(self, tip, seed) -> tuple[np.ndarray, float]:
        return self.kin.ik(seed, tip, self._axis(tip))

    def _move(self, points, durations, start) -> list[np.ndarray]:
        """Cosine-eased straight Cartesian segments start->points[0]->..., one
        tip target per frame."""
        out, here = [], np.asarray(start, dtype=np.float64)
        for point, seconds in zip(points, durations):
            n = max(int(round(seconds * self.fps)), 1)
            for k in range(1, n + 1):
                ease = 0.5 - 0.5 * math.cos(math.pi * k / n)
                out.append(here * (1 - ease) + np.asarray(point) * ease)
            here = np.asarray(point, dtype=np.float64)
        return out

    def _reapproach(self, cube, tip) -> None:
        """Back off + lift, travel above to behind the cube on a fresh line,
        descend: queued as tip targets, followed by SETTLE then PUSH."""
        self.reapproaches += 1
        back = tip[:2] - self.line * REAPPROACH_BACKOFF_M
        self._set_line(cube)
        lift = np.array([*back, REAPPROACH_Z_M])
        over = np.array([*self.down[:2], REAPPROACH_Z_M])
        self.queue = self._move([lift, over, self.down], REAPPROACH_S, start=tip)
        self.settle_frames = 0
        self.phase = "reapproach"

    # -- the controller -------------------------------------------------------
    def _push_tip(self, cube) -> np.ndarray:
        prev = self.tip_target
        ahead = self.ahead(cube)
        if ahead > 0.03:  # re-aim only while the cube is clearly short of the goal
            want = self.goal - cube - STEER_GAIN * self.lateral(cube) * self.normal
            angle = math.atan2(float(np.dot(want, self.normal)), float(np.dot(want, self.line)))
            angle = float(np.clip(angle, -math.radians(STEER_MAX_DEG), math.radians(STEER_MAX_DEG)))
            self.direction = math.cos(angle) * self.line + math.sin(angle) * self.normal
        lead = min(PUSH_LEAD_M, max(ahead, 0.0))
        aim = cube - self.direction * (self.contact(cube) - lead)
        # Never aim past the point that leaves the cube centre on the goal.
        final = self.goal - self.direction * self.contact(self.goal)
        if np.dot(aim - final, self.direction) > 0:
            aim = final
        step = aim - prev[:2]
        cap = float(np.clip(RAMP_GAIN_PER_S * ahead, PUSH_MIN_SPEED_M_S, PUSH_SPEED_M_S)) * self.dt
        n = float(np.linalg.norm(step))
        if n > cap:
            step *= cap / n
        xy = prev[:2] + step
        _, z = tool_pose_for(float(np.linalg.norm(xy)), self.kin.tool_envelope_radius)
        return np.array([*xy, z])

    def step(self, i: int, cube_xy, q_measured=None) -> np.ndarray:
        cube = np.asarray(cube_xy, dtype=np.float64)[:2]
        measured = (self.kin.tool(np.asarray(q_measured, dtype=np.float64)[:6])[0]
                    if q_measured is not None else None)
        ref_prev = self.q_ref.copy()
        if q_measured is not None and i > 0:
            error = ref_prev - np.asarray(q_measured, dtype=np.float64)[:6]
            self.offset = np.clip(self.offset + JOINT_I_GAIN * error, -JOINT_I_MAX_RAD, JOINT_I_MAX_RAD)
        if i < self.approach:
            t = (i + 1) / self.approach
            ease = 0.5 - 0.5 * math.cos(math.pi * t)
            self.tip_target = self.hover
            return self._command(self.home * (1 - ease) + self.q_hover * ease, ref_prev)

        if self.queue:
            if self.phase == "approach":
                self.phase = "descend"
            tip = self.queue.pop(0)
            if not self.queue:
                self.phase = "settle"
        elif self.phase == "settle":
            self.settle_frames += 1
            settled = measured is None or float(np.linalg.norm(measured - self.down)) <= SETTLE_TOL_M
            if settled or self.settle_frames >= SETTLE_MAX_FRAMES:
                self.phase = "push"
            tip = self.down
        elif self.phase == "push":
            dist = float(np.linalg.norm(self.goal - cube))
            if dist <= SUCCESS_TOL_M / 2.0 or self.ahead(cube) <= STOP_AHEAD_M:
                self.phase = "hold"
                tip = (np.array([measured[0], measured[1], self.tip_target[2]])
                       if measured is not None else self.tip_target)
            elif (abs(self.lateral(cube)) > REAPPROACH_LATERAL_M and self.ahead(cube) > 0.03
                  and self.reapproaches < MAX_REAPPROACHES):
                self._reapproach(cube, self.tip_target)
                tip = self.queue.pop(0)
            else:
                tip = self._push_tip(cube)
        else:  # hold
            tip = self.tip_target
        self.tip_target = tip
        q_ref, _ = self._solve(tip, self.q_ref)
        return self._command(q_ref, ref_prev)

    def _command(self, q_ref, ref_prev) -> np.ndarray:
        """Reference + integral offset (clipped to the limits), and the
        reference's rate as the velocity feedforward."""
        self.q_ref = np.asarray(q_ref, dtype=np.float64)
        self.q_cmd = np.clip(self.q_ref + self.offset, self.kin.lower, self.kin.upper)
        self.velocity = ((self.q_ref - ref_prev) / self.dt).astype(np.float32)
        return self.q_cmd.astype(np.float32)
