"""Franka press: the state a reward function receives (Isaac-Synergy-Press-Franka-v0).

The source text of this file is the "environment code" the Eureka prompt sends to the
LLM, so it documents every key. Nothing else from the repo is sent.

Task: a Franka Panda arm stands at a table on which lies a fixed flat plate, 40 x 70 cm,
2 cm thick, centred at x 0.50 m, y 0.0 m (its top face at z = 0.02 m). Every episode
STARTS with the gripper fingers closed on nothing (the gripper commanded closed) and the
arm in the air above the plate (the arm's start pose varies by up to 0.1 rad per joint).
A small box (4.5 to 4.8 cm along each edge, 0.08 to 0.20 kg) rests on the plate,
unheld, somewhere in x 0.40..0.60 m, y -0.25..0.25 m. The plate's friction coefficient
is 0.8 to 1.2. At reset a press is drawn: a point on the plate's top face (x 0.40..0.60
m, y -0.25..0.25 m, z 0.02 m), at least 12 cm from the box, and a force band
[force_min, force_max] with force_min 5.4..11 N and a width of 4..8 N (force_max at most
19 N). The arm must press its closed fingertips on the plate at the point and hold a
force inside the band. One episode lasts 5 s = 250 policy steps (50 Hz). The policy
commands a change of the gripper tool centre point pose (3 position offsets and 3
rotation-vector offsets in the robot base frame; an action of 1 asks for 5 cm / 0.2 rad,
at most 15 cm / 0.6 rad per step) and one gripper command (above 0.5 = closed, otherwise
open). The commanded pose is a target the arm's joint controllers follow; pressing the
tool centre point below the plate's surface is what makes the fingertips push on it. The
episode ends early if the box centre falls more than 5 cm below the plate top.

Every tensor has num_envs rows. Positions are in metres in the robot base frame
(x forward, y left, z up; the table top is at z = 0). Quaternions are (x, y, z, w).

    press_point       (N, 3)  commanded point on the plate's top face
    force_min         (N,)    lower end of the force band, N
    force_max         (N,)    upper end of the force band, N
    normal_force      (N,)    the plate's push on the two fingertips along the plate's upward
                              normal, N (0 when they do not touch it)
    in_band_time      (N,)    seconds the force has been inside [force_min, force_max]
                              without a break, counted from its first sample in the band
                              (0.0 on that sample); negative while it is outside the band
    plate_top_z       (N,)    height of the plate's top face, m
    ee_pos            (N, 3)  gripper tool centre point (between the fingertips)
    ee_quat           (N, 4)  gripper tool orientation
    ee_lin_vel        (N, 3)  gripper hand linear velocity, m/s
    object_pos        (N, 3)  centre of the box resting on the plate
    object_size       (N, 3)  box edge lengths along its own x, y, z, m
    object_start_pos  (N, 3)  box centre at the start of the episode
    gripper_width     (N,)    finger opening, m (0.08 fully open, 0 closed on nothing)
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
    import primitive_lab
    import primitive_mdp
    import torch
    from isaaclab.utils.math import subtract_frame_transforms

    robot = env.scene["robot"]
    command = env.command_manager.get_term("primitive")
    sim = primitive_mdp.sim_state(env)  # world frame: what the success check reads
    root_pos = _t(robot.data.root_pos_w)
    root_quat = _t(robot.data.root_quat_w)
    object_pos, _ = subtract_frame_transforms(root_pos, root_quat, sim["obj_pos"], sim["obj_quat"])
    ee_pos, ee_quat = subtract_frame_transforms(root_pos, root_quat, sim["ee_pos"], sim["ee_quat"])
    object_start_pos, _ = subtract_frame_transforms(root_pos, root_quat, command.ref_obj_pos_w)
    hand = robot.find_bodies(primitive_lab.HAND_BODY)[0][0]
    n = env.num_envs
    return {
        "press_point": command.command[:, :3],
        "force_min": command.command[:, 3],
        "force_max": command.command[:, 4],
        "normal_force": sim["normal_force"],
        "in_band_time": command.in_band_s.float(),
        "plate_top_z": torch.full((n,), primitive_lab.PRESS_SURFACE_TOP, device=env.device),
        "ee_pos": ee_pos,
        "ee_quat": ee_quat,
        "ee_lin_vel": _t(robot.data.body_lin_vel_w)[:, hand],
        "object_pos": object_pos,
        "object_size": primitive_mdp.object_size(env),
        "object_start_pos": object_start_pos,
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
# the val scorer's own post-condition (isaaclab/primitive_eval.py press_success, PLAN.md 4.3
# #11) on the state dict above: the force of this step in band AND in band for >= 0.5 s
# without a break (the env's PressTimer, read as in_band_time). The point is not part of it.
from eureka import held_state  # noqa: E402

PRIMITIVE = "press"


def success_now(s: dict):
    """(N,) bool: the normal force is inside the band now and has been for >= 0.5 s."""
    pe = held_state.scorer()
    p = s["press_point"]
    params = pe._stack([p[:, 0], p[:, 1], p[:, 2], s["force_min"], s["force_max"]])
    return pe.press_success(s["normal_force"], params, s["in_band_time"])
