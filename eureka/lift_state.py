"""Franka lift: the state a reward function receives (Isaac-Lift-Cube-Franka-v0).

The source text of this file is the "environment code" the Eureka prompt sends to the
LLM, so it documents every key. Nothing else from the repo is sent.

Task: a Franka Panda arm stands on a table with a cube in front of it. At reset the
cube is placed at a random pose on the table and a goal position is sampled in the
air above the table (x 0.4..0.6 m, y -0.25..0.25 m, z 0.25..0.5 m in the robot base
frame). One episode lasts 5 s = 250 policy steps (50 Hz). The policy commands the
7 arm joints (joint position targets, relative to the default pose, scale 0.5) and a
binary gripper (open / close). The episode ends early if the cube falls off the
table.

Every tensor has num_envs rows. Positions are in metres in the robot base frame
(x forward, y left, z up; the table top is at z = 0, the cube's centre rests at
about z = 0.055 when it lies on the table).

    object_pos       (N, 3)  cube centre
    object_quat      (N, 4)  cube orientation, (w, x, y, z)
    object_lin_vel   (N, 3)  cube linear velocity, m/s
    ee_pos           (N, 3)  gripper tool centre point (between the fingertips)
    goal_pos         (N, 3)  commanded goal position for the cube
    finger_pos       (N, 2)  the two finger joint positions, m (0.04 open, 0.0 closed)
    joint_pos        (N, 9)  arm (7) + finger (2) joint positions minus their defaults, rad / m
    joint_vel        (N, 9)  joint velocities, rad/s / m/s
    action           (N, 8)  this step's action (7 arm + 1 gripper)
    prev_action      (N, 8)  the previous step's action
    progress         (N,)    fraction of the episode elapsed, 0..1
"""

from __future__ import annotations


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def extract(env) -> dict:
    """State dict for the reward function, read from the live Isaac Lab env."""
    from isaaclab.utils.math import subtract_frame_transforms

    robot = env.scene["robot"]
    obj = env.scene["object"]
    ee = env.scene["ee_frame"]
    root_pos = _t(robot.data.root_pos_w)
    root_quat = _t(robot.data.root_quat_w)
    object_pos, object_quat = subtract_frame_transforms(
        root_pos, root_quat, _t(obj.data.root_pos_w)[:, :3], _t(obj.data.root_quat_w))
    ee_pos, _ = subtract_frame_transforms(root_pos, root_quat, _t(ee.data.target_pos_w)[..., 0, :])
    joint_pos = _t(robot.data.joint_pos)
    return {
        "object_pos": object_pos,
        "object_quat": object_quat,
        "object_lin_vel": _t(obj.data.root_lin_vel_w),
        "ee_pos": ee_pos,
        "goal_pos": env.command_manager.get_command("object_pose")[:, :3],
        "finger_pos": joint_pos[:, -2:],
        "joint_pos": joint_pos - _t(robot.data.default_joint_pos),
        "joint_vel": _t(robot.data.joint_vel),
        "action": env.action_manager.action,
        "prev_action": env.action_manager.prev_action,
        "progress": env.episode_length_buf.float() / float(env.max_episode_length),
    }


# --- end of environment code ---
# Everything below is NOT sent to the LLM (eureka/prompts.py cuts here). The harness
# uses it only to log the training-time success curve that goes into the reflection
# feedback (same definition as isaaclab/lift_eval.py, PLAN.md 4.3 #4).
HEIGHT_TOL = 0.01
HELD_TOL = 0.05
REACH_TOL = 0.02    # stage diagnostic: the TCP came within 2 cm of the cube centre
LIFT_MIN = 0.02     # "held" diagnostic counts only once the cube is >= 2 cm above its reset height


def stages(object_pos, ee_pos, object_z0):
    """(near, held), each (N,) bool, for the reflection's stage diagnostics (any frame, same
    frame for all three): near = TCP within REACH_TOL of the cube centre; held = cube within
    HELD_TOL of the TCP while at least LIFT_MIN above its height at reset (off the table)."""
    dist = (object_pos - ee_pos).norm(dim=-1)
    near = dist <= REACH_TOL
    held = (dist <= HELD_TOL) & ((object_pos[:, 2] - object_z0) >= LIFT_MIN)
    return near, held


def success_now(s: dict):
    """(N,) bool: cube at the goal height +-1 cm and within 5 cm of the TCP right now."""
    at_height = (s["object_pos"][:, 2] - s["goal_pos"][:, 2]).abs() <= HEIGHT_TOL
    held = (s["object_pos"] - s["ee_pos"]).norm(dim=-1) <= HELD_TOL
    return at_height & held
