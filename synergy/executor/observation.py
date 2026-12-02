"""The ONE privileged observation of the executor, for every primitive (PLAN.md §4.5: "o").

The executor is one network, so transport, tilt, lift, push and press must all hand it the
same vector. The envs do not: the transport / tilt teachers read 48 values that contain
their own command and progress, the pour scene 47 with a bowl and a bead count
(``isaaclab/README.md``). This module defines the shared vector and builds it from
simulator state; no env's own observation is changed, and each PPO teacher keeps the
input it was trained on (``isaaclab/executor_teacher.py`` builds that one separately).

    obs = observation.build(state)            # (N, OBS_DIM), numpy in -> numpy out, torch -> torch

WHAT IS IN IT, AND WHAT IS NOT. Only what a primitive needs to act: the arm, the tool, ONE
object, what has happened to that object since the primitive became active, the contact
force, and the previous command. The primitive and its parameters are NOT here: they
reach the network as ``k`` and ``theta`` (``primitives.pack_params``), so the same
observation serves any primitive, the null and a fused pair. Task-level quantities (the
pour bowl, the bead fraction, the wipe path) are not here either: they belong to whoever
sets ``theta`` and the weights.

LAYOUT ``priv-v1`` (``FIELDS``; all in the robot ROOT frame, SI units, float32):

    joint_pos       9   arm joints 1-7 (rad), finger joints 1-2 (m), ABSOLUTE positions
    joint_vel       9   rad/s, m/s
    tcp_pos         3   tool centre point (m)
    tcp_rot6        6   TCP orientation: columns x and y of its rotation matrix
    obj_pos         3   centre of THE object (m): the held one, or the one pushed
    obj_rot6        6   object orientation, as tcp_rot6
    obj_size        3   object extents along its OWN x, y, z (m)
    obj_disp        3   object centre now minus at activation (m)
    obj_rotvec      3   rotation since activation, rotation vector of q_now * conj(q_ref) (rad)
    contact_force   3   net contact force on the fingertips (N)
    force_valid     1   1 = the scene has the contact sensor, 0 = it has none (force is 0)
    last_command    7   the previous command: delta translation (m), delta rotation vector
                        (rad), gripper in [0, 1]; in COMMAND units, after the env's bound

    OBS_DIM = 56

Choices (to be logged in DECISIONS.md by the task that owns it):

* Orientations are two columns of the rotation matrix, not a quaternion. q and -q are the
  same rotation, and the Franka holds its tool pointing down, i.e. at w = 0, exactly where
  "make w positive" flips the sign from one step to the next. The 6 numbers are continuous
  and unique.
* Joint positions are absolute (the envs' own observation is relative to a default pose
  that differs between scenes).
* "Activation" is when the primitive became active (D9): the reset in a primitive env.
  ``obj_disp`` and ``obj_rotvec`` are what lift, push and tilt measure their progress in;
  they carry no target, so they do not leak ``theta``.
* ``contact_force`` is what press and wipe regulate. A scene without the sensor (transport,
  tilt, pour today) writes zeros and ``force_valid = 0``; zero force with the flag at 1
  means "measured, not touching".
* ``last_command`` after a reset is (0, 0, 0, 0, 0, 0, 1): no motion, gripper closed (the
  held-object envs start closed).
* Room for push and press: push reads ``obj_*`` of an object that is not held and
  ``obj_disp``; press reads ``contact_force``. No slot is reserved beyond that; a new field
  means a new ``OBS_VERSION``, and checkpoints record the version they were trained on.

Not covered by ``priv-v1``: an arm with another joint count (the Z1 has 6 + 1).

Pure numpy / torch (whichever the state arrays are), no Isaac Lab import.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

OBS_VERSION = "priv-v1"
N_JOINTS = 9  # Franka: 7 arm + 2 finger
COMMAND_DIM = 7
GRIPPER_DIM = 6  # index of the gripper in a command
RESET_COMMAND = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)  # no motion, gripper closed


@dataclass(frozen=True)
class Field:
    name: str
    dim: int
    unit: str
    frame: str
    what: str


FIELDS: tuple[Field, ...] = (
    Field("joint_pos", 9, "rad (7 arm), m (2 finger)", "joint", "absolute joint positions"),
    Field("joint_vel", 9, "rad/s, m/s", "joint", "joint velocities"),
    Field("tcp_pos", 3, "m", "root", "tool centre point"),
    Field("tcp_rot6", 6, "1", "root", "TCP rotation matrix, columns x and y"),
    Field("obj_pos", 3, "m", "root", "object centre"),
    Field("obj_rot6", 6, "1", "root", "object rotation matrix, columns x and y"),
    Field("obj_size", 3, "m", "object", "object extents along its own x, y, z"),
    Field("obj_disp", 3, "m", "root", "object centre now minus at activation"),
    Field("obj_rotvec", 3, "rad", "root", "object rotation since activation (rotation vector)"),
    Field("contact_force", 3, "N", "root", "net contact force on the fingertips"),
    Field("force_valid", 1, "0/1", "-", "1 = contact sensor present"),
    Field("last_command", 7, "m, rad, [0, 1]", "root", "previous command, command units"),
)
OBS_DIM = sum(f.dim for f in FIELDS)
SLICES: dict[str, slice] = {}
_start = 0
for _f in FIELDS:
    SLICES[_f.name] = slice(_start, _start + _f.dim)
    _start += _f.dim
assert OBS_DIM == 56

# What ``build`` reads. Everything in the frame the simulator reports it in (WORLD), one
# row per env; quaternions (x, y, z, w). ``contact_force`` may be None (no sensor).
STATE_KEYS = (
    "joint_pos",  # (N, 9) absolute
    "joint_vel",  # (N, 9)
    "root_pos",  # (N, 3) robot root, world
    "root_quat",  # (N, 4)
    "ee_pos",  # (N, 3) TCP, world
    "ee_quat",  # (N, 4)
    "obj_pos",  # (N, 3) world
    "obj_quat",  # (N, 4)
    "obj_size",  # (N, 3) along the object's own axes
    "ref_obj_pos",  # (N, 3) world, at activation
    "ref_obj_quat",  # (N, 4)
    "contact_force",  # (N, 3) world, or None
    "last_command",  # (N, 7) command units
)
_SHAPES = {
    "joint_pos": N_JOINTS,
    "joint_vel": N_JOINTS,
    "root_pos": 3,
    "root_quat": 4,
    "ee_pos": 3,
    "ee_quat": 4,
    "obj_pos": 3,
    "obj_quat": 4,
    "obj_size": 3,
    "ref_obj_pos": 3,
    "ref_obj_quat": 4,
    "contact_force": 3,
    "last_command": COMMAND_DIM,
}


# --------------------------------------------------------------------------- #
# numpy / torch backend
# --------------------------------------------------------------------------- #
def is_torch(x) -> bool:
    return type(x).__module__.split(".")[0] == "torch"


def _xp(x):
    if is_torch(x):
        import torch

        return torch
    return np


def cat(xs):
    if is_torch(xs[0]):
        import torch

        return torch.cat(list(xs), -1)
    return np.concatenate(list(xs), -1)


def stack(xs):
    return _xp(xs[0]).stack(list(xs), -1)


def norm(x):
    return (x * x).sum(-1) ** 0.5


def quat_mul(a, b):
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ]
    )


def quat_conj(q):
    return stack([-q[..., 0], -q[..., 1], -q[..., 2], q[..., 3]])


def quat_unit(q):
    return q / norm(q)[..., None]


def quat_apply(q, v):
    """Rotate vectors ``v`` (N, 3) by unit quaternions ``q`` (N, 4)."""
    u, w = q[..., :3], q[..., 3:4]
    xp = _xp(v)
    uv = xp.cross(u, v) if xp is np else xp.linalg.cross(u, v)
    uuv = xp.cross(u, uv) if xp is np else xp.linalg.cross(u, uv)
    return v + 2.0 * (w * uv + uuv)


def rot6(q):
    """(N, 4) unit quaternion -> (N, 6): the x column then the y column of its rotation
    matrix. The same for q and -q."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y + z * w),
            2 * (x * z - y * w),
            2 * (x * y - z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z + x * w),
        ]
    )


def rotvec_from_quat(q):
    """(N, 4) -> (N, 3) rotation vector of the SHORTEST rotation
    (``synergy.primitives.rotvec_from_quat`` per row)."""
    xp = _xp(q)
    q = quat_unit(q)
    q = xp.where((q[..., 3] < 0)[..., None], -q, q)
    v = q[..., :3]
    s = norm(v)
    angle = 2 * (xp.atan2(s, q[..., 3]) if xp is not np else np.arctan2(s, q[..., 3]))
    small = s < 1e-12
    scale = xp.where(small, s * 0, angle / xp.where(small, s * 0 + 1, s))
    return v * scale[..., None]


# --------------------------------------------------------------------------- #
# The observation
# --------------------------------------------------------------------------- #
def check_state(state: dict) -> int:
    """Rows of a well-formed state; raises with the key that is wrong."""
    missing = [k for k in STATE_KEYS if k not in state]
    if missing:
        raise KeyError(f"privileged state lacks {missing}; needs {STATE_KEYS}")
    n = int(state["joint_pos"].shape[0])
    for key, dim in _SHAPES.items():
        value = state[key]
        if value is None:
            if key != "contact_force":
                raise ValueError(f"{key} is None; only contact_force may be (no sensor)")
            continue
        if tuple(value.shape) != (n, dim):
            raise ValueError(f"{key} has shape {tuple(value.shape)}, expected {(n, dim)}")
    return n


def build(state: dict):
    """``STATE_KEYS`` (world frame) -> the shared observation, (N, OBS_DIM) float32."""
    n = check_state(state)
    ref = state["joint_pos"]
    xp = _xp(ref)
    f32 = xp.float32

    def f(x):
        return x.to(f32) if is_torch(x) else np.asarray(x, dtype=np.float64)

    root_pos, root_inv = f(state["root_pos"]), quat_conj(quat_unit(f(state["root_quat"])))
    ee_quat = quat_unit(f(state["ee_quat"]))
    obj_quat = quat_unit(f(state["obj_quat"]))
    ref_quat = quat_unit(f(state["ref_obj_quat"]))

    def to_root(v):  # a free vector: rotate only
        return quat_apply(root_inv, v)

    force = state["contact_force"]
    if force is None:
        zeros = f(state["obj_pos"]) * 0
        force_b, valid = zeros, zeros[..., :1]
    else:
        force_b = to_root(f(force))
        valid = force_b[..., :1] * 0 + 1
    parts = {
        "joint_pos": f(state["joint_pos"]),
        "joint_vel": f(state["joint_vel"]),
        "tcp_pos": to_root(f(state["ee_pos"]) - root_pos),
        "tcp_rot6": rot6(quat_mul(root_inv, ee_quat)),
        "obj_pos": to_root(f(state["obj_pos"]) - root_pos),
        "obj_rot6": rot6(quat_mul(root_inv, obj_quat)),
        "obj_size": f(state["obj_size"]),
        "obj_disp": to_root(f(state["obj_pos"]) - f(state["ref_obj_pos"])),
        "obj_rotvec": to_root(rotvec_from_quat(quat_mul(obj_quat, quat_conj(ref_quat)))),
        "contact_force": force_b,
        "force_valid": valid,
        "last_command": f(state["last_command"]),
    }
    out = cat([parts[field.name] for field in FIELDS])
    if tuple(out.shape) != (n, OBS_DIM):
        raise AssertionError(f"observation has shape {tuple(out.shape)}, expected {(n, OBS_DIM)}")
    return out if is_torch(out) else out.astype(np.float32)


def split(obs) -> dict:
    """The named fields of an observation (views)."""
    if obs.shape[-1] != OBS_DIM:
        raise ValueError(f"observation has {obs.shape[-1]} values, {OBS_VERSION} has {OBS_DIM}")
    return {name: obs[..., s] for name, s in SLICES.items()}


def table() -> str:
    """The layout as a Markdown table (for the README of the task that documents it)."""
    rows = ["| field | values | index | unit | frame | what |", "|---|---|---|---|---|---|"]
    for field in FIELDS:
        s = SLICES[field.name]
        rows.append(
            f"| `{field.name}` | {field.dim} | {s.start}-{s.stop - 1} | {field.unit} | "
            f"{field.frame} | {field.what} |"
        )
    return "\n".join(rows)
