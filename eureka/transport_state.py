"""Franka transport: the state a reward function receives (Isaac-Synergy-Transport-Franka-v0).

The source text of this file is the "environment code" the Eureka prompt sends to the
LLM, so it documents every key. Nothing else from the repo is sent.

Task: a Franka Panda arm stands at a table. Every episode STARTS with the arm already
holding a small box between its closed fingers, in the air above the table (the arm's
start pose varies by up to 0.1 rad per joint). The box is 4.5 to 4.8 cm along each edge
(each edge drawn separately), weighs 0.08 to 0.20 kg and has a friction coefficient of
0.8 to 1.2. At reset a target position is drawn (x 0.40..0.60 m, y -0.25..0.25 m,
z 0.10..0.30 m in the robot base frame), at least 10 cm from where the box starts. The arm
must carry the box to the target without letting go and keep it there. One episode lasts
5 s = 250 policy steps (50 Hz). The policy commands a change of the gripper tool centre
point pose (3 position offsets and 3 rotation-vector offsets in the robot base frame; an
action of 1 asks for 5 cm / 0.2 rad, at most 15 cm / 0.6 rad per step) and one gripper
command (above 0.5 = closed, otherwise open; the episode starts with it closed). The
episode ends early if the box centre is more than 10 cm from the tool centre point (the
box was let go).

Every tensor has num_envs rows. Positions are in metres in the robot base frame
(x forward, y left, z up; the table top is at z = 0). Quaternions are (x, y, z, w).

    object_pos        (N, 3)  box centre
    object_quat       (N, 4)  box orientation
    object_lin_vel    (N, 3)  box linear velocity, m/s
    object_ang_vel    (N, 3)  box angular velocity, rad/s
    object_size       (N, 3)  box edge lengths along its own x, y, z, m (y is across the fingers)
    object_start_pos  (N, 3)  box centre at the start of the episode
    ee_pos            (N, 3)  gripper tool centre point (between the fingertips)
    ee_quat           (N, 4)  gripper tool orientation
    target_pos        (N, 3)  commanded target position for the box centre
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
    import primitive_mdp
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
    return {
        "object_pos": object_pos,
        "object_quat": object_quat,
        "object_lin_vel": _t(obj.data.root_lin_vel_w),
        "object_ang_vel": _t(obj.data.root_ang_vel_w),
        "object_size": primitive_mdp.object_size(env),
        "object_start_pos": object_start_pos,
        "ee_pos": ee_pos,
        "ee_quat": ee_quat,
        "target_pos": command.command,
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
# the val scorer's own post-condition (isaaclab/primitive_eval.py, PLAN.md 4.3 #5) on the
# state dict above. The base frame has the world's orientation (the robot root is not
# rotated), so base-frame positions give the same distances as the scorer's world frame.
from eureka import held_state  # noqa: E402

PRIMITIVE = "transport"


def success_now(s: dict):
    """(N,) bool: the box is held and within the transport tolerance of the target, now."""
    pe = held_state.scorer()
    err = pe.transport_error({"obj_pos": s["object_pos"]}, s["target_pos"])
    return held_state.held(s) & (err <= pe.tolerance(PRIMITIVE))
