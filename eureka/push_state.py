"""Franka push: the state a reward function receives (Isaac-Synergy-Push-Franka-v0).

The source text of this file is the "environment code" the Eureka prompt sends to the
LLM, so it documents every key. Nothing else from the repo is sent.

Task: a Franka Panda arm stands at a table. Every episode STARTS with the gripper fingers
closed on nothing (the gripper commanded closed) and the arm in the air above the table
(the arm's start pose varies by up to 0.1 rad per joint). A small box rests on the table
in front of the arm, unheld: x 0.40..0.60 m, y -0.25..0.25 m in the robot base frame, any
rotation about the vertical, at least 8 cm (in the table plane) from the gripper tool
centre point. The box is 4.5 to 4.8 cm along each edge (each edge drawn separately),
weighs 0.08 to 0.20 kg and has a friction coefficient of 0.8 to 1.2. At reset a push is
drawn: a horizontal direction pointing from the box towards the point (0.5, 0.0) of the
table, turned by up to 60 degrees either way, and a distance of 0.05..0.12 m. The arm
must push the box (not pick it up) by that distance along that direction. One episode
lasts 5 s = 250 policy steps (50 Hz). The policy commands a change of the gripper tool
centre point pose (3 position offsets and 3 rotation-vector offsets in the robot base
frame; an action of 1 asks for 5 cm / 0.2 rad, at most 15 cm / 0.6 rad per step) and one
gripper command (above 0.5 = closed, otherwise open). The episode ends early if the box
centre falls more than 5 cm below the table top (the box fell off the table).

Every tensor has num_envs rows. Positions are in metres in the robot base frame
(x forward, y left, z up; the table top is at z = 0). Quaternions are (x, y, z, w).

    object_pos            (N, 3)  box centre
    object_quat           (N, 4)  box orientation
    object_lin_vel        (N, 3)  box linear velocity, m/s
    object_ang_vel        (N, 3)  box angular velocity, rad/s
    object_size           (N, 3)  box edge lengths along its own x, y, z, m
    object_start_pos      (N, 3)  box centre at the start of the episode
    push_dir              (N, 3)  commanded push direction, unit vector, horizontal (z = 0)
    push_distance         (N,)    commanded push distance, m
    push_moved_along      (N,)    how far the box centre has moved along push_dir since the
                                  start (table plane), m (negative = backwards)
    push_moved_sideways   (N,)    how far the box centre has moved across push_dir since the
                                  start (table plane), m (>= 0)
    ee_pos                (N, 3)  gripper tool centre point (between the fingertips)
    ee_quat               (N, 4)  gripper tool orientation
    gripper_width         (N,)    finger opening, m (0.08 fully open, 0 closed on nothing)
    gripper_closed        (N,)    bool, the gripper command of this step is "closed"
    joint_pos             (N, 9)  arm (7) + finger (2) joint positions minus their defaults, rad / m
    joint_vel             (N, 9)  joint velocities, rad/s / m/s
    action                (N, 7)  this step's action (6 tool pose offsets + 1 gripper command)
    prev_action           (N, 7)  the previous step's action
    progress              (N,)    fraction of the episode elapsed, 0..1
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
    object_start_pos, _ = subtract_frame_transforms(root_pos, root_quat, command.ref_obj_pos_w)
    along, sideways = primitive_eval.push_components(sim, command.command, command.ref_obj_pos_w)
    d = command.command[:, :2]
    return {
        "object_pos": object_pos,
        "object_quat": object_quat,
        "object_lin_vel": _t(obj.data.root_lin_vel_w),
        "object_ang_vel": _t(obj.data.root_ang_vel_w),
        "object_size": primitive_mdp.object_size(env),
        "object_start_pos": object_start_pos,
        "push_dir": torch.cat([d, torch.zeros_like(d[:, :1])], dim=-1),
        "push_distance": command.command[:, 2],
        "push_moved_along": along,
        "push_moved_sideways": sideways,
        "ee_pos": ee_pos,
        "ee_quat": ee_quat,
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
# the val scorer's own post-condition (isaaclab/primitive_eval.py push_success, PLAN.md 4.3
# #7) on the state dict above. The base frame has the world's orientation (the robot root is
# not rotated), so base-frame positions give the scorer's world-frame components.
from eureka import held_state  # noqa: E402

PRIMITIVE = "push"


def success_now(s: dict):
    """(N,) bool: the box is NOT held and moved by the commanded distance (+-20 %) along the
    direction with less than 2 cm sideways, now."""
    pe = held_state.scorer()
    params = pe._stack([s["push_dir"][:, 0], s["push_dir"][:, 1], s["push_distance"]])
    sim = {
        "obj_pos": s["object_pos"],
        "ee_pos": s["ee_pos"],
        "gripper_width": s["gripper_width"],
        "gripper_closed": s["gripper_closed"],
        "object_width": s["object_size"][:, held_state.WIDTH_AXIS],
    }
    return pe.push_success(sim, params, s["object_start_pos"])
