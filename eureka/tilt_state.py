"""Franka tilt: the state a reward function receives (Isaac-Synergy-Tilt-Franka-v0).

The source text of this file is the "environment code" the Eureka prompt sends to the
LLM, so it documents every key. Nothing else from the repo is sent.

Task: a Franka Panda arm stands at a table. Every episode STARTS with the arm already
holding a small box between its closed fingers, in the air above the table (the arm's
start pose varies by up to 0.1 rad per joint). The box is 4.5 to 4.8 cm along each edge
(each edge drawn separately), weighs 0.08 to 0.20 kg and has a friction coefficient of
0.8 to 1.2. At reset a horizontal axis (any direction in the x-y plane) and an angle
(30 to 60 degrees = 0.524 to 1.047 rad) are drawn. The arm must tilt the box by that angle
about that axis without letting go, and keep it tilted. One episode lasts 5 s = 250 policy
steps (50 Hz). The policy commands a change of the gripper tool centre point pose
(3 position offsets and 3 rotation-vector offsets in the robot base frame; an action of 1
asks for 5 cm / 0.2 rad, at most 15 cm / 0.6 rad per step) and one gripper command (above
0.5 = closed, otherwise open; the episode starts with it closed). The episode ends early
if the box centre is more than 10 cm from the tool centre point (the box was let go).

Every tensor has num_envs rows. Positions are in metres in the robot base frame
(x forward, y left, z up; the table top is at z = 0). Quaternions are (x, y, z, w).
Rotation vectors are axis x angle in rad, in the robot base frame.

    object_pos        (N, 3)  box centre
    object_quat       (N, 4)  box orientation
    object_lin_vel    (N, 3)  box linear velocity, m/s
    object_ang_vel    (N, 3)  box angular velocity, rad/s
    object_size       (N, 3)  box edge lengths along its own x, y, z, m (y is across the fingers)
    object_start_pos  (N, 3)  box centre at the start of the episode
    object_start_quat (N, 4)  box orientation at the start of the episode
    object_rotvec     (N, 3)  rotation of the box since the start of the episode, as a rotation vector
    ee_pos            (N, 3)  gripper tool centre point (between the fingertips)
    ee_quat           (N, 4)  gripper tool orientation
    tilt_axis         (N, 3)  commanded tilt axis, a unit vector with z = 0
    tilt_angle_goal   (N,)    commanded tilt angle about tilt_axis, rad
    tilt_angle        (N,)    tilt so far: object_rotvec projected on tilt_axis, rad
    gripper_width     (N,)    finger opening, m (0.08 fully open, the box width while gripping it)
    gripper_closed    (N,)    bool, the gripper command of this step is "closed"
    joint_pos         (N, 9)  arm (7) + finger (2) joint positions minus their defaults, rad / m
    joint_vel         (N, 9)  joint velocities, rad/s / m/s
    action            (N, 7)  this step's action (6 tool pose offsets + 1 gripper command)
    prev_action       (N, 7)  the previous step's action
    progress          (N,)    fraction of the episode elapsed, 0..1
"""

from __future__ import annotations


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def extract(env) -> dict:
    """State dict for the reward function, read from the live Isaac Lab env."""
    import primitive_eval
    import primitive_mdp
    import torch
    from isaaclab.utils.math import subtract_frame_transforms

    robot = env.scene["robot"]
    obj = env.scene["object"]
    command = env.command_manager.get_term("primitive")
    sim = primitive_mdp.sim_state(env)  # world frame: what the success check reads
    root_pos = _t(robot.data.root_pos_w)
    root_quat = _t(robot.data.root_quat_w)
    object_pos, object_quat = subtract_frame_transforms(
        root_pos, root_quat, sim["obj_pos"], sim["obj_quat"]
    )
    ee_pos, ee_quat = subtract_frame_transforms(root_pos, root_quat, sim["ee_pos"], sim["ee_quat"])
    object_start_pos, object_start_quat = subtract_frame_transforms(
        root_pos, root_quat, command.ref_obj_pos_w, command.ref_obj_quat_w
    )
    axis_xy = command.command[:, :2]
    return {
        "object_pos": object_pos,
        "object_quat": object_quat,
        "object_lin_vel": _t(obj.data.root_lin_vel_w),
        "object_ang_vel": _t(obj.data.root_ang_vel_w),
        "object_size": primitive_mdp.object_size(env),
        "object_start_pos": object_start_pos,
        "object_start_quat": object_start_quat,
        "object_rotvec": primitive_eval.tilt_rotvec(sim, command.ref_obj_quat_w),
        "ee_pos": ee_pos,
        "ee_quat": ee_quat,
        "tilt_axis": torch.cat([axis_xy, torch.zeros_like(axis_xy[:, :1])], dim=-1),
        "tilt_angle_goal": command.command[:, 2],
        "tilt_angle": primitive_eval.tilt_angle(sim, command.ref_obj_quat_w, axis_xy),
        "gripper_width": sim["gripper_width"],
        "gripper_closed": sim["gripper_closed"],
        "joint_pos": _t(robot.data.joint_pos) - _t(robot.data.default_joint_pos),
        "joint_vel": _t(robot.data.joint_vel),
        "action": env.action_manager.action,
        "prev_action": env.action_manager.prev_action,
        "progress": env.episode_length_buf.float() / float(env.max_episode_length),
    }


# --- end of environment code ---
# Everything below is NOT sent to the LLM (eureka/prompts.py cuts here). The harness uses
# it only to log the training-time success curve that goes into the reflection feedback:
# the val scorer's own post-condition (isaaclab/primitive_eval.py, PLAN.md 4.3 #10) on the
# state dict above. tilt_angle is the scorer's own quantity (world frame; the robot root is
# not rotated, so the world's axes are the base frame's).
from eureka import held_state  # noqa: E402

PRIMITIVE = "tilt"


def success_now(s: dict):
    """(N,) bool: the box is held and tilted to within the tilt tolerance of the angle, now."""
    err = (s["tilt_angle"] - s["tilt_angle_goal"]).abs()
    return held_state.held(s) & (err <= held_state.scorer().tolerance(PRIMITIVE))
