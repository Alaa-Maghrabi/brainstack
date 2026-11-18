"""Unitree Z1 + gripper for Isaac Lab — the Isaac-Lab-FREE half (numpy + stdlib only).

PLAN.md §4.2: actions are an end-effector delta pose (translation + rotation
vector) plus a gripper command in [0, 1], run through differential IK. This
module holds everything about that contract that can be decided and tested
without Kit or Isaac Lab, so `test_z1_offline.py` runs on the host too:

  * the robot: joint names, URDF joint limits, the gripper's [0, 1] -> joint map,
    the TCP (tool centre point) on link06, the home pose — all READ from the
    vendored Unitree files in `isaac/assets/z1/` (`z1_urdf.py`), never retyped
  * the action layout and its frame convention (Isaac Lab's `apply_delta_pose`)
  * the reach post-condition (PLAN.md §4.3 #1: within 2 cm and 10 degrees)
  * a scripted reach controller (proportional, clipped) and URDF kinematics for
    the TCP (FK + DLS IK), used to prove the target distribution is reachable

The Isaac Lab half (articulation config, env config, gym id) is `z1_env.py`; the
GPU check is `z1_reach_check.py`.

Robot source: Unitree `unitree_ros` `robots/z1_description`, commit
`f10d1c6add85785542fed20fc5e3b4e66a13f64b`, BSD-3-Clause — `z1.urdf` vendored verbatim
plus the 63-line `UnitreeGripper:=true` xacro fragment (= `z1_gripper.urdf`'s
gripper) and box collisions measured off Unitree's gripper STLs. Provenance:
`isaac/assets/z1/PROVENANCE.md`. Upstream ships no pre-expanded
`z1_gripper.urdf`; `z1_urdf.prepare_urdf(gripper=True)` produces it.

Conventions (Isaac Lab v3.0.0-beta2.patch1):
  * quaternions are (x, y, z, w)
  * the relative pose command is applied in the ROBOT ROOT frame:
    p_target = p + dpos,  R_target = R(rotvec) @ R      (left-multiplied)
  * gripper command: 0 = OPEN (jointGripper at its lower limit, -pi/2),
    1 = CLOSED (jointGripper 0, pads touching); linear in between, clipped.
    Same 0-open / 1-closed sense as synergy/franka_adapter.py.
"""

from __future__ import annotations

import json
import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def isaac_dir() -> Path:
    """Where `z1_urdf.py` / `push_task.py` live: the sibling `isaac/` of the tree
    (host, or `/opt/brainstack-tree/{isaaclab,isaac}` bind mounts), else the copy
    baked into the brainstack-isaac image (`/opt/brainstack`). `BRAINSTACK_ISAAC_DIR`
    overrides."""
    candidates = [os.environ.get("BRAINSTACK_ISAAC_DIR"), HERE.parent / "isaac", "/opt/brainstack"]
    for c in candidates:
        if c and (Path(c) / "z1_urdf.py").is_file():
            return Path(c)
    raise FileNotFoundError(f"z1_urdf.py not found in any of {candidates}")


if str(isaac_dir()) not in sys.path:
    sys.path.insert(0, str(isaac_dir()))
import z1_urdf  # noqa: E402

# ---------------------------------------------------------------- the robot
URDF_SOURCE = {
    "repo": "https://github.com/unitreerobotics/unitree_ros",
    "path": "robots/z1_description/xacro/z1.urdf + robot.xacro (UnitreeGripper:=true)",
    "commit": "f10d1c6add85785542fed20fc5e3b4e66a13f64b",
    "licence": "BSD-3-Clause",
    "provenance": "isaac/assets/z1/PROVENANCE.md",
}
ARM_JOINTS = list(z1_urdf.JOINT_NAMES)              # joint1..joint6
GRIPPER_JOINT = z1_urdf.GRIPPER_JOINT_NAME          # jointGripper (joint 7, the one moving jaw)
JOINTS = ARM_JOINTS + [GRIPPER_JOINT]
# The IK body. The importer merges the fixed `gripperStator` (body + fixed jaw)
# into link06 (merge_fixed_joints=True; measured on GPU in t_e2248536), so the
# moving bodies are world, link01..link06, gripperMover.
EE_BODY = "link06"
EXPECTED_BODIES = ["link01", "link02", "link03", "link04", "link05", "link06", "gripperMover"]

# Home: TCP at (0.30, 0, 0.20) m in the root frame, tool axis pitched 45 deg down
# (URDF DLS IK, scratch/t_f47d5026/workspace2.py). Straight-down is NOT a good
# home on the Z1: joint4 (+-1.518 rad) runs out before the tool is vertical that
# close to the base. Gripper open.
HOME_ARM = (0.0, 1.178, -0.898, 0.506, 0.0, 0.0)

# Drives. Arm: Isaac Lab's high-PD IK setting (FRANKA_PANDA_HIGH_PD_CFG uses
# 400 / 80 with gravity off on the arm links); effort limits are the URDF's.
# Gripper: the harvest's jaw drive (isaac/push_task.py GRIPPER_STIFFNESS/DAMPING,
# chosen there, not identified). None of these gains is identified on hardware.
ARM_STIFFNESS = 400.0
ARM_DAMPING = 80.0
GRIPPER_STIFFNESS = 80.0
GRIPPER_DAMPING = 4.0
DISABLE_GRAVITY = True

# Control: Isaac Lab reach timing (sim 60 Hz, decimation 2) -> 30 Hz, inside
# PLAN.md §4.2's 20-50 Hz.
SIM_DT = 1.0 / 60.0
DECIMATION = 2
CONTROL_HZ = 1.0 / (SIM_DT * DECIMATION)

# Action: [dx, dy, dz (m), rx, ry, rz (rotation vector, rad), gripper in [0, 1]].
# The IK term's scale is 1, so the numbers ARE metres / radians per control step.
ACTION_DIM = 7
ARM_ACTION_SCALE = 1.0
IK_METHOD = "dls"

# PLAN.md §4.3 #1 reach post-condition.
REACH_POS_TOL_M = 0.02
REACH_ROT_TOL_DEG = 10.0

# Reach target distribution (TCP pose in the root frame; Isaac Lab euler xyz,
# R = Rz(yaw) Ry(pitch) Rx(roll)). Pitch pi/6..pi/3 = tool 30..60 deg below the
# horizon. Every pose of this box solved by URDF IK in 200/200 samples
# (scratch/t_f47d5026/workspace2.py); a straight-down or level tool did not.
TARGET_RANGES = {
    "pos_x": (0.30, 0.40),
    "pos_y": (-0.15, 0.15),
    "pos_z": (0.12, 0.28),
    "roll": (-math.pi / 4, math.pi / 4),
    "pitch": (math.pi / 6, math.pi / 3),
    "yaw": (-0.4, 0.4),
}


def joint_limits() -> dict[str, tuple[float, float]]:
    """URDF limits of all 7 joints (arm from z1.urdf, gripper from the fragment)."""
    return z1_urdf.joint_limits(gripper=True)


def gripper_limits() -> tuple[float, float]:
    """`(open, closed)` jointGripper angles: the lower limit (-pi/2) and 0."""
    lo, hi = joint_limits()[GRIPPER_JOINT]
    return lo, hi


def gripper_affine() -> tuple[float, float]:
    """`(scale, offset)` with joint target = offset + scale * command, so command
    0 -> open, 1 -> closed. Feeds Isaac Lab's JointPositionAction directly."""
    open_, closed = gripper_limits()
    return closed - open_, open_


def gripper_target(command) -> np.ndarray:
    """Joint target for a [0, 1] command (clipped, as the env clips it)."""
    scale, offset = gripper_affine()
    return offset + scale * np.clip(np.asarray(command, dtype=np.float64), 0.0, 1.0)


def gripper_command(joint_pos) -> np.ndarray:
    """Inverse of `gripper_target`: the [0, 1] closure a measured jaw angle is at."""
    scale, offset = gripper_affine()
    return (np.asarray(joint_pos, dtype=np.float64) - offset) / scale


def gripper_joint_types() -> dict[str, dict]:
    """The gripper fragment's joints as the URDF declares them: {joint: {type, parent, child}}.
    One of them is fixed (the stator jaw is part of link06) and one revolute (jointGripper,
    the 7th joint): the Z1 gripper has a SINGLE moving jaw."""
    out = {}
    for e in ET.fromstring(f"<fragment>{z1_urdf.GRIPPER_FRAGMENT.read_text()}</fragment>"):
        if e.tag == "joint":
            out[e.get("name")] = {"type": e.get("type"), "parent": e.find("parent").get("link"),
                                  "child": e.find("child").get("link")}
    return out


def _fragment_joint_xyz(name: str) -> np.ndarray:
    joints = {e.get("name"): e for e in ET.fromstring(
        f"<fragment>{z1_urdf.GRIPPER_FRAGMENT.read_text()}</fragment>") if e.tag == "joint"}
    return np.array([float(v) for v in joints[name].find("origin").get("xyz").split()])


def pad_geometry() -> dict:
    """Both jaw pads with the jaw CLOSED (joint 0), in link06's frame: centre and
    contact-face height of the fixed (stator) pad and the moving pad. The pads
    are the last box of each gripper link (`z1_gripper_collision.json`)."""
    boxes = json.loads(z1_urdf.GRIPPER_COLLISION.read_text())["links"]
    stator = _fragment_joint_xyz("gripperStator")
    hinge = stator + _fragment_joint_xyz(GRIPPER_JOINT)
    s = boxes["gripperStator"]["boxes"][-1]
    m = boxes["gripperMover"]["boxes"][-1]
    s_c, m_c = stator + np.array(s["xyz"]), hinge + np.array(m["xyz"])
    return {
        "stator_centre": s_c, "stator_face_z": float(s_c[2] + s["size"][2] / 2.0),
        "mover_centre": m_c, "mover_face_z": float(m_c[2] - m["size"][2] / 2.0),
        "pad_len_x": float(s["size"][0]),
    }


def tcp_offset() -> tuple[float, float, float]:
    """The TCP in link06's frame: centre of the fixed pad's contact face, i.e. the
    point the closed jaws pinch at. x along the tool axis (link06 x)."""
    g = pad_geometry()
    return (round(float(g["stator_centre"][0]), 4), 0.0, round(g["stator_face_z"], 4))


TCP_OFFSET = tcp_offset()            # (0.185, 0.0, -0.009)
TCP_ROT_XYZW = (0.0, 0.0, 0.0, 1.0)  # TCP axes = link06 axes (tool axis = +x)


# ------------------------------------------------------------- rotations (numpy)
def quat_xyzw_to_matrix(q) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(q, -1, 0)
    R = np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1)
    return R.reshape(q.shape[:-1] + (3, 3))


def matrix_to_rotvec(R) -> np.ndarray:
    """Rotation vector (axis * angle, angle in [0, pi]) of (..., 3, 3) matrices."""
    R = np.asarray(R, dtype=np.float64)
    flat = R.reshape(-1, 3, 3)
    out = np.zeros((flat.shape[0], 3))
    for i, M in enumerate(flat):
        angle = math.acos(max(-1.0, min(1.0, (np.trace(M) - 1.0) / 2.0)))
        if angle < 1e-9:
            continue
        if math.pi - angle < 1e-4:
            # Near pi the antisymmetric part vanishes: axis from (R + I) / 2.
            w, V = np.linalg.eigh((M + np.eye(3)) / 2.0)
            out[i] = V[:, -1] * angle
            continue
        v = np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])
        out[i] = v / (2.0 * math.sin(angle)) * angle
    return out.reshape(R.shape[:-2] + (3,))


def rotvec_to_matrix(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return np.eye(3)
    k = v / angle
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def euler_xyz_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Isaac Lab's `quat_from_euler_xyz` as a matrix: Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch),
                              math.sin(pitch), math.cos(yaw), math.sin(yaw))
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


# ------------------------------------------------------------ reach contract
def reach_errors(pos, quat_xyzw, target_pos, target_quat_xyzw) -> tuple[np.ndarray, np.ndarray]:
    """`(position error m, orientation error rad)` per row, any common frame."""
    pos, target_pos = np.atleast_2d(pos), np.atleast_2d(target_pos)
    R, Rt = quat_xyzw_to_matrix(np.atleast_2d(quat_xyzw)), quat_xyzw_to_matrix(np.atleast_2d(target_quat_xyzw))
    pos_err = np.linalg.norm(target_pos - pos, axis=-1)
    rot_err = np.linalg.norm(matrix_to_rotvec(Rt @ np.swapaxes(R, -1, -2)), axis=-1)
    return pos_err, rot_err


def reach_success(pos_err, rot_err) -> np.ndarray:
    """PLAN.md §4.3 #1: within 2 cm AND 10 degrees (inclusive)."""
    return (np.asarray(pos_err) <= REACH_POS_TOL_M) & (np.asarray(rot_err) <= math.radians(REACH_ROT_TOL_DEG))


# Scripted controller: proportional on the pose error, clipped per step so the
# DLS IK sees small deltas (the Jacobian is only locally valid).
REACH_GAIN = 0.5             # fraction of the remaining error commanded per step
REACH_MAX_DPOS_M = 0.02      # per control step (0.6 m/s at 30 Hz)
REACH_MAX_DROT_RAD = 0.10    # per control step (3 rad/s at 30 Hz)


def _clip_norm(v: np.ndarray, limit: float) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v * np.minimum(1.0, limit / np.maximum(n, 1e-12))


def scripted_reach_action(pos, quat_xyzw, target_pos, target_quat_xyzw, gripper,
                          gain: float = REACH_GAIN, max_dpos: float = REACH_MAX_DPOS_M,
                          max_drot: float = REACH_MAX_DROT_RAD) -> np.ndarray:
    """(N, 7) actions driving the TCP toward the target, in the env's convention:
    dpos = target - current, rotvec of R_target @ R_current^T (left-multiplied by
    Isaac Lab's apply_delta_pose), both scaled by `gain` and norm-clipped, then
    the gripper column."""
    pos, target_pos = np.atleast_2d(pos), np.atleast_2d(target_pos)
    R, Rt = quat_xyzw_to_matrix(np.atleast_2d(quat_xyzw)), quat_xyzw_to_matrix(np.atleast_2d(target_quat_xyzw))
    dpos = _clip_norm(gain * (target_pos - pos), max_dpos)
    drot = _clip_norm(gain * matrix_to_rotvec(Rt @ np.swapaxes(R, -1, -2)), max_drot)
    grip = np.broadcast_to(np.clip(np.asarray(gripper, dtype=np.float64), 0.0, 1.0), (pos.shape[0],))
    return np.concatenate([dpos, drot, grip[:, None]], axis=-1)


def apply_delta_pose(pos, R, action) -> tuple[np.ndarray, np.ndarray]:
    """numpy mirror of Isaac Lab's `apply_delta_pose` for ONE pose (the unit test
    checks the controller against it): p + dpos, R(rotvec) @ R."""
    a = np.asarray(action, dtype=np.float64)
    return np.asarray(pos) + a[:3] * ARM_ACTION_SCALE, rotvec_to_matrix(a[3:6] * ARM_ACTION_SCALE) @ R


def ideal_reach_rollout(T_start, T_target, reach_steps: int = 120, grip_steps: int = 30) -> dict:
    """The scripted reach on an IDEAL arm, CPU only: every delta-pose action is applied
    exactly (`apply_delta_pose`, i.e. a perfect differential IK and a perfect drive) and the
    jaw sits at its commanded angle. It exercises the ACTION CONTRACT (what a 7-number action
    means, and that the controller converges under it), not the simulated arm: tracking error,
    joint limits and the IK itself are what `z1_reach_check.py` measures on the GPU.

    Jaw open (command 0) for ``reach_steps`` steps, then closed (1) for ``grip_steps``.
    Returns per-step lists: ``actions`` (7,), ``pos_err_m``, ``rot_err_rad`` (after the
    step), ``gripper_cmd``, ``jaw_rad``; and the final 4x4 ``T``."""
    T_start, T_target = np.asarray(T_start, dtype=np.float64), np.asarray(T_target, dtype=np.float64)
    pos, R = T_start[:3, 3].copy(), T_start[:3, :3].copy()
    out = {"actions": [], "pos_err_m": [], "rot_err_rad": [], "gripper_cmd": [], "jaw_rad": []}

    def quat(M):
        v = matrix_to_rotvec(M)
        a = float(np.linalg.norm(v))
        return np.array([0.0, 0.0, 0.0, 1.0]) if a < 1e-12 else np.concatenate([np.sin(a / 2) * v / a, [np.cos(a / 2)]])

    q_target = quat(T_target[:3, :3])
    for t in range(reach_steps + grip_steps):
        cmd = 0.0 if t < reach_steps else 1.0
        a = scripted_reach_action(pos, quat(R), T_target[:3, 3], q_target, cmd)[0]
        pos, R = apply_delta_pose(pos, R, a)
        pe, re = reach_errors(pos, quat(R), T_target[:3, 3], q_target)
        out["actions"].append(a.tolist())
        out["pos_err_m"].append(float(pe[0]))
        out["rot_err_rad"].append(float(re[0]))
        out["gripper_cmd"].append(cmd)
        out["jaw_rad"].append(float(gripper_target(a[6])))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, pos
    out["T"] = T
    return out


# ----------------------------------------------------------- URDF kinematics
class TcpKinematics:
    """FK / DLS IK of the TCP from the URDF (joint1..joint6). Reuses
    `push_task.Z1Kinematics` (matches PhysX link06 to 0.0 mm, t_0ff46c33/t_e2248536)."""

    SEEDS = ((0.0, 1.5, -1.0, -0.5, 0.0, 0.0), (0.0, 1.0, -1.5, 0.5, 0.0, 0.0),
             (0.0, 2.0, -2.0, 0.0, 0.0, 0.0), (0.0, 0.8, -0.8, -0.8, 0.0, 0.0))

    def __init__(self) -> None:
        import push_task

        self.kin = push_task.Z1Kinematics(gripper=True)
        self.lower, self.upper = self.kin.lower, self.kin.upper
        self.offset = np.array(TCP_OFFSET)

    def tcp(self, q) -> np.ndarray:
        """4x4 TCP pose in the root (= URDF `world`) frame."""
        T = self.kin.frames(q)[-1].copy()
        T[:3, 3] = T[:3, :3] @ self.offset + T[:3, 3]
        return T

    def _err(self, q, T_des) -> np.ndarray:
        T = self.tcp(q)
        return np.concatenate([T_des[:3, 3] - T[:3, 3], matrix_to_rotvec(T_des[:3, :3] @ T[:3, :3].T)])

    def solve(self, T_des, seeds=None, iters: int = 200, damping: float = 1e-4):
        """`(q, pos_err, rot_err)`: best of the seeds, joints clamped to the URDF limits."""
        best = None
        for seed in seeds if seeds is not None else (HOME_ARM,) + self.SEEDS:
            q = np.array(seed, dtype=np.float64)
            for _ in range(iters):
                e = self._err(q, T_des)
                if np.linalg.norm(e[:3]) < 1e-4 and np.linalg.norm(e[3:]) < 1e-3:
                    break
                J = np.empty((6, 6))
                for i in range(6):
                    d = np.zeros(6)
                    d[i] = 1e-6
                    J[:, i] = (e - self._err(q + d, T_des)) / 1e-6
                dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), e)
                q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lower, self.upper)
            e = self._err(q, T_des)
            cand = (q, float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:])))
            if best is None or cand[1] + 0.1 * cand[2] < best[1] + 0.1 * best[2]:
                best = cand
            if cand[1] < 0.005 and cand[2] < math.radians(2):
                break
        return best


def sample_targets(rng: np.random.Generator, n: int, ranges: dict = TARGET_RANGES) -> list[np.ndarray]:
    """n 4x4 TCP targets from `ranges`, sampled like Isaac Lab's UniformPoseCommand."""
    out = []
    for _ in range(n):
        T = np.eye(4)
        T[:3, :3] = euler_xyz_matrix(rng.uniform(*ranges["roll"]), rng.uniform(*ranges["pitch"]),
                                     rng.uniform(*ranges["yaw"]))
        T[:3, 3] = [rng.uniform(*ranges["pos_x"]), rng.uniform(*ranges["pos_y"]), rng.uniform(*ranges["pos_z"])]
        out.append(T)
    return out


# ------------------------------------------------------------ GPU check verdict
MIN_REACH_RATE = 0.95        # of the scripted reaches, the GPU check's pass bar
GRIPPER_TOL_RAD = 0.05       # measured jaw vs its open/closed target
JOINT_LIMIT_SLACK_RAD = 1e-3


def evaluate_reach(stats: dict, min_rate: float = MIN_REACH_RATE) -> list[str]:
    """Failed criteria of a `z1_reach_check.py` run (empty = pass). Keys: device,
    action_dim, joint_names, body_names, joint_limits_sim, reach_success, reach_total,
    gripper_open_err_max, gripper_closed_err_max, joint_limit_violation_max,
    links_without_collision, finite."""
    problems = []
    if not str(stats.get("device", "")).startswith("cuda"):
        problems.append(f"env device {stats.get('device')!r} is not a GPU")
    if stats.get("action_dim") != ACTION_DIM:
        problems.append(f"action dim {stats.get('action_dim')}, expected {ACTION_DIM}")
    names = list(stats.get("joint_names") or [])
    if sorted(names) != sorted(JOINTS) or len(names) != len(JOINTS):
        problems.append(f"joints {names}, expected {JOINTS} (any order)")
    missing = [b for b in EXPECTED_BODIES if b not in (stats.get("body_names") or [])]
    if missing:
        problems.append(f"bodies missing from the articulation: {missing}")
    urdf = joint_limits()
    for name, (lo, hi) in (stats.get("joint_limits_sim") or {}).items():
        ulo, uhi = urdf[name]
        if abs(lo - ulo) > 1e-3 or abs(hi - uhi) > 1e-3:
            problems.append(f"{name} sim limits ({lo:.4f}, {hi:.4f}) != URDF ({ulo:.4f}, {uhi:.4f})")
    if set(stats.get("joint_limits_sim") or {}) != set(JOINTS):
        problems.append(f"sim joint limits for {sorted(stats.get('joint_limits_sim') or {})}, expected all 7")
    if not stats.get("finite", False):
        problems.append("non-finite joint state or TCP pose")
    total = stats.get("reach_total") or 0
    rate = (stats.get("reach_success") or 0) / total if total else 0.0
    if not total:
        problems.append("no reach target was scored")
    elif rate < min_rate:
        problems.append(f"reach success {stats.get('reach_success')}/{total} = {rate:.3f} < {min_rate}")
    for key in ("gripper_open_err_max", "gripper_closed_err_max"):
        v = stats.get(key)
        if v is None or not math.isfinite(v) or v > GRIPPER_TOL_RAD:
            problems.append(f"{key} {v} rad > {GRIPPER_TOL_RAD}")
    v = stats.get("joint_limit_violation_max")
    if v is None or v > JOINT_LIMIT_SLACK_RAD:
        problems.append(f"joint limit violated by {v} rad")
    if stats.get("links_without_collision"):
        problems.append(f"links without a collision shape in the USD: {stats['links_without_collision']}")
    return problems
