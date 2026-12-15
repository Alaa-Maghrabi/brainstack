"""MDP terms of the Synergy primitive envs (`primitive_envs.py`) — import ONLY after Kit has booted.

Like `z1_mdp.py`: this imports `ik_actions.py`, which loads `pxr`, so `primitive_envs.py` names
everything here by string (`"primitive_mdp:<name>"`) and Isaac Lab resolves the names when
the env is built.

  * actions       `TcpDeltaPoseAction` (TCP delta pose through differential IK, PLAN.md 4.2,
                  with the corrected body-offset Jacobian of `ik_actions.TcpDifferentialIKAction`
                  and a per-step bound) and `GripperCommandAction` ([0, 1], 0 open, 1 closed)
  * reset         `reset_held_object`: the arm at a randomised hold pose, the object between
                  the closed fingers at the TCP (DECISIONS.md D20)
  * commands      `TransportCommand` (target xyz) and `TiltCommand` (horizontal axis, angle),
                  resampled every episode; they also keep the tilt reference orientation
  * state         `sim_state`: the tensors `primitive_eval`'s post-conditions read
  * observations, the hand-written reference reward terms (reward=handwritten, D19), the
    release termination, and the scripted reference controllers used by `primitive_check.py`

Frames: the Franka root sits at its env origin with identity rotation, so "root frame" and
"env-local world frame" differ only by the env origin. Quaternions are (x, y, z, w).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch  # noqa: E402

from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction  # noqa: E402
from isaaclab.managers import CommandTerm, SceneEntityCfg  # noqa: E402
from isaaclab.utils.math import (  # noqa: E402
    axis_angle_from_quat,
    combine_frame_transforms,
    quat_apply,
    quat_conjugate,
    quat_from_angle_axis,
    quat_mul,
    sample_uniform,
    subtract_frame_transforms,
)

import primitive_eval  # noqa: E402
import primitive_lab as lab  # noqa: E402
from ik_actions import TcpDifferentialIKAction  # noqa: E402

COMMAND = primitive_eval.COMMAND_NAME


def _t(x):
    return x.torch if hasattr(x, "torch") else x


# ------------------------------------------------------------------ actions
class TcpDeltaPoseAction(TcpDifferentialIKAction):
    """TCP delta pose [dx dy dz | rx ry rz] in the robot root frame: raw action x scale,
    then bounded to `cfg.max_delta` (m, rad) per control step. The bound is part of the
    action contract (it holds for any trainer): an unbounded policy sample would send the
    damped-least-squares IK metres away and slam the joints into their limits.

    The delta moves a HELD commanded target, not the measured pose (DECISIONS.md D34): the
    target is anchored on the measured TCP pose at the first step after a reset (or after
    `reanchor`), then every step sets target = target (+) delta, so a zero action keeps
    the target fixed for the whole episode. Isaac Lab's relative mode adds the delta to the
    pose MEASURED at each step instead, and the joint drives' give under a held object's
    weight then becomes the next target (the hold-still baseline of D33 sagged 38 mm)."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._max_delta = torch.tensor(
            cfg.max_delta, device=self.device, dtype=torch.float32
        ).expand(self.num_envs, self.action_dim)
        self._init_hold(self.num_envs, self.device)

    def _init_hold(self, num_envs: int, device) -> None:
        """The held target (root frame, quaternion x, y, z, w) and the per-env flag that
        re-anchors it on the measured pose at the next `process_actions`."""
        self._target_pos = torch.zeros(num_envs, 3, device=device)
        self._target_quat = torch.zeros(num_envs, 4, device=device)
        self._target_quat[:, 3] = 1.0
        self._anchor = torch.ones(num_envs, dtype=torch.bool, device=device)

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        self._processed_actions[:] = torch.clamp(
            self.raw_actions * self._scale, -self._max_delta, self._max_delta
        )
        if bool(self._anchor.any()):
            ids = self._anchor.nonzero(as_tuple=False).squeeze(-1)
            pos, quat = self._fresh_frame_pose()
            self._target_pos[ids] = pos[ids]
            self._target_quat[ids] = quat[ids]
            self._anchor[ids] = False
        self._ik_controller.set_command(
            self._processed_actions, self._target_pos, self._target_quat
        )
        self._target_pos[:] = self._ik_controller.ee_pos_des
        self._target_quat[:] = self._ik_controller.ee_quat_des

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        self.reanchor(env_ids)

    def reanchor(self, env_ids=None) -> None:
        """Take the measured TCP pose as the target again at the next step, for `env_ids`
        (default every env). Called by `reset`; anything that writes the robot's joints
        outside a reset (a start-state restore) must call it too."""
        if env_ids is None:
            self._anchor[:] = True
        else:
            self._anchor[env_ids] = True

    def hold_state(self) -> dict:
        """A copy of the held target and the anchor flags (for a state snapshot)."""
        return {
            "pos": self._target_pos.clone(),
            "quat": self._target_quat.clone(),
            "anchor": self._anchor.clone(),
        }

    def set_hold_state(self, state: dict) -> None:
        self._target_pos[:] = state["pos"]
        self._target_quat[:] = state["quat"]
        self._anchor[:] = state["anchor"]

    def _fresh_frame_pose(self):
        """The TCP pose in the root frame from forward kinematics of the joints as they are
        NOW: after a reset no physics step has run, and `body_pos_w` would still hold the
        previous episode's pose (`fresh_link_poses`)."""
        hand = fresh_link_poses(self._asset)[:, self._body_idx]
        pos_b, quat_b = subtract_frame_transforms(
            _t(self._asset.data.root_pos_w),
            _t(self._asset.data.root_quat_w),
            hand[:, :3],
            hand[:, 3:7],
        )
        if self.cfg.body_offset is not None:
            pos_b, quat_b = combine_frame_transforms(
                pos_b, quat_b, self._offset_pos, self._offset_rot
            )
        return pos_b, quat_b


class GripperCommandAction(JointPositionAction):
    """ONE gripper command in [0, 1] (0 open, 1 closed; clipped) -> the same position target on
    every finger joint: target = offset + scale * command (the Z1's `z1_env.gripper_action_cfg`
    contract, for a two-finger hand). An episode STARTS with the gripper commanded closed (the
    reset event closed the fingers on the object), so the term's reset sets the last command
    to 1, not 0."""

    @property
    def action_dim(self) -> int:
        return 1

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        command = torch.clamp(self._raw_actions, 0.0, 1.0)
        self._processed_actions = (command * self._scale + self._offset).expand(
            -1, self._num_joints
        )

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        self._raw_actions[env_ids] = 1.0

    @property
    def closed(self) -> torch.Tensor:
        """(N,) bool: the last gripper COMMAND was "close" (`primitives.SimState.gripper_closed`)."""
        return self._raw_actions[:, 0] > lab.GRIPPER_CLOSED_ABOVE


# ------------------------------------------------------------------- state
def object_size(env) -> torch.Tensor:
    """(N, 3) object extents (m) along its own x, y, z: the DexCube edge x the per-env scale
    the `randomize_rigid_body_scale` event authored on each env's prim. Read once from USD."""
    cached = getattr(env, "_synergy_object_size", None)
    if cached is not None:
        return cached
    import isaaclab.sim as sim_utils

    obj = env.scene["object"]
    stage = env.sim.stage
    default = tuple(float(v) for v in obj.cfg.spawn.scale)
    scales = []
    for path in sim_utils.find_matching_prim_paths(obj.cfg.prim_path):
        attr = stage.GetPrimAtPath(path).GetAttribute("xformOp:scale")
        value = attr.Get() if attr and attr.IsValid() else None
        scales.append(tuple(float(v) for v in value) if value is not None else default)
    if len(scales) != env.num_envs:
        raise RuntimeError(f"found {len(scales)} object prims for {env.num_envs} envs")
    size = torch.tensor(scales, device=env.device, dtype=torch.float32) * lab.OBJECT_BASE_EDGE
    env._synergy_object_size = size
    return size


def _finger_ids(env, robot) -> list[int]:
    ids = getattr(env, "_synergy_finger_ids", None)
    if ids is None:
        ids, _ = robot.find_joints(lab.FINGER_JOINTS)
        ids = [int(i) for i in ids]
        env._synergy_finger_ids = ids
    return ids


def sim_state(env) -> dict:
    """The post-condition inputs (`primitive_eval.STATE_KEYS`), one row per env, WORLD frame."""
    robot, obj, ee = env.scene["robot"], env.scene["object"], env.scene["ee_frame"]
    return {
        "ee_pos": _t(ee.data.target_pos_w)[..., 0, :],
        "ee_quat": _t(ee.data.target_quat_w)[..., 0, :],
        "gripper_width": _t(robot.data.joint_pos)[:, _finger_ids(env, robot)].sum(-1),
        "gripper_closed": env.action_manager.get_term("gripper_action").closed,
        "obj_pos": _t(obj.data.root_pos_w)[:, :3],
        "obj_quat": _t(obj.data.root_quat_w),
        "object_width": object_size(env)[:, lab.WIDTH_AXIS],
    }


# ------------------------------------------------------------------- reset
def fresh_link_poses(robot) -> torch.Tensor:
    """(num_envs, num_bodies, 7) link poses AFTER a joint write in the same step: forward
    kinematics is re-run first. `robot.data.body_link_pose_w` is cached per sim timestamp
    and would still hold the pre-reset pose."""
    import warp as wp

    robot.data._physics_sim_view.update_articulations_kinematic()
    return wp.to_torch(robot.root_view.get_link_transforms()).view(robot.num_instances, -1, 7)


def reset_held_object(
    env,
    env_ids,
    joint_noise: float,
    inhand_noise: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
):
    """Start the episode with the object HELD above the table (DECISIONS.md D20).

    Arm joints = `primitive_lab.HOLD_JOINT_POS` + U(+-joint_noise), clamped to the soft
    limits; fingers `FINGER_CLEARANCE` off the object's faces, their position target
    closed; the object at the TCP (+ U(+-inhand_noise) along the hand's x and z), its axes
    on the hand's, at rest. No physics step is taken: the first control step squeezes.
    """
    robot, obj = env.scene[asset_cfg.name], env.scene[object_cfg.name]
    n = len(env_ids)
    dev = env.device
    arm_ids, _ = robot.find_joints(lab.ARM_JOINTS)
    finger_ids = _finger_ids(env, robot)
    hand_idx = robot.find_bodies(lab.HAND_BODY)[0][0]
    width = object_size(env)[env_ids, lab.WIDTH_AXIS]

    q = _t(robot.data.default_joint_pos)[env_ids].clone()
    hold = torch.tensor(lab.HOLD_JOINT_POS, device=dev, dtype=torch.float32)
    q[:, arm_ids] = hold + sample_uniform(-joint_noise, joint_noise, (n, len(arm_ids)), dev)
    limits = _t(robot.data.soft_joint_pos_limits)[env_ids]
    q = torch.clamp(q, limits[..., 0], limits[..., 1])
    q[:, finger_ids] = (width / 2 + lab.FINGER_CLEARANCE)[:, None]
    robot.write_joint_position_to_sim_index(position=q, env_ids=env_ids)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), env_ids=env_ids)
    target = q.clone()
    target[:, finger_ids] = 0.0
    robot.set_joint_position_target_index(target=target, env_ids=env_ids)

    hand = fresh_link_poses(robot)[env_ids, hand_idx]
    offset = torch.tensor(lab.TCP_OFFSET, device=dev, dtype=torch.float32).expand(n, 3)
    tcp_pos, tcp_quat = combine_frame_transforms(hand[:, :3], hand[:, 3:7], offset)
    local = torch.zeros(n, 3, device=dev)
    local[:, 0] = sample_uniform(-inhand_noise, inhand_noise, (n,), dev)
    local[:, 2] = sample_uniform(-inhand_noise, inhand_noise, (n,), dev)
    pose = torch.cat([tcp_pos + quat_apply(tcp_quat, local), tcp_quat], dim=-1)
    obj.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
    obj.write_root_velocity_to_sim_index(
        root_velocity=torch.zeros(n, 6, device=dev), env_ids=env_ids
    )


# ---------------------------------------------------------------- commands
class PrimitiveCommand(CommandTerm):
    """Parameters of one primitive, drawn once per episode (never mid-episode: the env's
    resampling time is far beyond the episode). Keeps the object's pose at the draw, i.e.
    "when the primitive became active" (D9), and logs the post-condition as metrics."""

    primitive = ""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]
        self.obj = env.scene[cfg.object_name]
        self._command = torch.zeros(self.num_envs, 3, device=self.device)
        self.ref_obj_pos_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.ref_obj_quat_w = torch.zeros(self.num_envs, 4, device=self.device)
        self.ref_obj_quat_w[:, 3] = 1.0
        for name in ("error", "held", "success"):
            self.metrics[name] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self._command

    def _resample_command(self, env_ids):
        # the reset event has just written the object's pose; the asset buffer holds it
        self.ref_obj_pos_w[env_ids] = _t(self.obj.data.root_pos_w)[env_ids, :3]
        self.ref_obj_quat_w[env_ids] = _t(self.obj.data.root_quat_w)[env_ids]
        self._sample(env_ids)

    def _sample(self, env_ids):  # pragma: no cover - abstract
        raise NotImplementedError

    def params(self) -> torch.Tensor:
        """What `primitive_eval.error/success` take as `params` (world frame)."""
        return self._command

    def _update_command(self):
        pass

    def _update_metrics(self):
        state = sim_state(self._env)
        err = primitive_eval.error(self.primitive, state, self.params(), self.ref_obj_quat_w)
        is_held = primitive_eval.held(state)
        self.metrics["error"][:] = err
        self.metrics["held"][:] = is_held.float()
        self.metrics["success"][:] = (
            is_held & (err <= primitive_eval.tolerance(self.primitive))
        ).float()


class TransportCommand(PrimitiveCommand):
    """`command` = target position (x, y, z) in the robot root frame, uniform in the
    workspace box, at least `cfg.min_distance` from where the object starts."""

    primitive = "transport"

    @property
    def target_w(self) -> torch.Tensor:
        return self._command + _t(self.robot.data.root_pos_w)[:, :3]

    def params(self) -> torch.Tensor:
        return self.target_w

    def _sample(self, env_ids):
        lo = torch.tensor([r[0] for r in self.cfg.ranges], device=self.device)
        hi = torch.tensor([r[1] for r in self.cfg.ranges], device=self.device)
        start_b = self.ref_obj_pos_w[env_ids] - _t(self.robot.data.root_pos_w)[env_ids, :3]
        target = sample_uniform(lo, hi, (len(env_ids), 3), self.device)
        for _ in range(16):  # redraw the targets that sit on the start (trivial episodes)
            near = torch.linalg.norm(target - start_b, dim=-1) < self.cfg.min_distance
            if not bool(near.any()):
                break
            target[near] = sample_uniform(lo, hi, (int(near.sum()), 3), self.device)
        self._command[env_ids] = target


class TiltCommand(PrimitiveCommand):
    """`command` = (axis_x, axis_y, angle): a unit horizontal axis in the world frame and
    the angle (rad) to tilt the held object by about it."""

    primitive = "tilt"

    def _sample(self, env_ids):
        n = len(env_ids)
        heading = sample_uniform(0.0, 2 * math.pi, (n,), self.device)
        angle = sample_uniform(self.cfg.angle_range[0], self.cfg.angle_range[1], (n,), self.device)
        self._command[env_ids] = torch.stack(
            [torch.cos(heading), torch.sin(heading), angle], dim=-1
        )


def _term(env, command_name: str = COMMAND) -> PrimitiveCommand:
    return env.command_manager.get_term(command_name)


def primitive_error(env, command_name: str = COMMAND) -> torch.Tensor:
    term = _term(env, command_name)
    return primitive_eval.error(term.primitive, sim_state(env), term.params(), term.ref_obj_quat_w)


# ------------------------------------------------------------ observations
def tcp_pose_b(env) -> torch.Tensor:
    """(N, 7) TCP pose in the robot root frame."""
    ee = env.scene["ee_frame"]
    return torch.cat(
        [_t(ee.data.target_pos_source)[..., 0, :], _t(ee.data.target_quat_source)[..., 0, :]],
        dim=-1,
    )


def object_pose_b(env) -> torch.Tensor:
    """(N, 7) object pose in the robot root frame."""
    robot, obj = env.scene["robot"], env.scene["object"]
    pos, quat = subtract_frame_transforms(
        _t(robot.data.root_pos_w),
        _t(robot.data.root_quat_w),
        _t(obj.data.root_pos_w)[:, :3],
        _t(obj.data.root_quat_w),
    )
    return torch.cat([pos, quat], dim=-1)


def object_size_obs(env) -> torch.Tensor:
    return object_size(env)


def primitive_progress(env, command_name: str = COMMAND) -> torch.Tensor:
    """(N, 3) what is left / done, in the command's frame. transport: target - object (m);
    tilt: the object's rotation vector since the episode start (rad)."""
    term = _term(env, command_name)
    state = sim_state(env)
    if term.primitive == "transport":
        return term.target_w - state["obj_pos"]
    return primitive_eval.tilt_rotvec(state, term.ref_obj_quat_w)


# ------------------------------------------------- hand-written reference reward
# reward=handwritten (DECISIONS.md D19): a reference and a backup teacher. Never Eureka or
# H3 evidence. Every term reads the same post-condition code as the scorer.
def holding(env) -> torch.Tensor:
    """1 while the object is held (`primitive_eval.held`)."""
    return primitive_eval.held(sim_state(env)).float()


def held_tracking(env, std: float, command_name: str = COMMAND) -> torch.Tensor:
    """While held: 1 - tanh(error / std), error = the post-condition's (m or rad)."""
    term = _term(env, command_name)
    state = sim_state(env)
    err = primitive_eval.error(term.primitive, state, term.params(), term.ref_obj_quat_w)
    return primitive_eval.held(state).float() * (1 - torch.tanh(err / std))


def post_condition(env, command_name: str = COMMAND) -> torch.Tensor:
    """1 while the post-condition holds."""
    term = _term(env, command_name)
    return primitive_eval.success(
        term.primitive, sim_state(env), term.params(), term.ref_obj_quat_w
    ).float()


def off_axis_rotation(env, std: float, command_name: str = COMMAND) -> torch.Tensor:
    """tanh(|rotation since the start, off the commanded axis| / std): tilt about the axis, not around it."""
    term = _term(env, command_name)
    rv = primitive_eval.tilt_rotvec(sim_state(env), term.ref_obj_quat_w)
    axis = torch.cat([term.command[:, :2], torch.zeros_like(term.command[:, :1])], dim=-1)
    off = rv - (rv * axis).sum(-1, keepdim=True) * axis
    return torch.tanh(torch.linalg.norm(off, dim=-1) / std)


def position_drift(env, std: float, command_name: str = COMMAND) -> torch.Tensor:
    """tanh(|object - where it started| / std): a tilt is not a transport."""
    term = _term(env, command_name)
    return torch.tanh(
        torch.linalg.norm(sim_state(env)["obj_pos"] - term.ref_obj_pos_w, dim=-1) / std
    )


def arm_action_rate_l2(env) -> torch.Tensor:
    """Squared change of the 6 delta-pose actions (the gripper column is left out: one flip
    of it is not a jerk of the arm)."""
    am = env.action_manager
    return torch.sum(torch.square(am.action[:, :6] - am.prev_action[:, :6]), dim=1)


# ------------------------------------------------------------- terminations
def object_released(env, max_distance: float) -> torch.Tensor:
    """The object is more than `max_distance` from the TCP: it left the hand."""
    state = sim_state(env)
    return torch.linalg.norm(state["obj_pos"] - state["ee_pos"], dim=-1) > max_distance


# ------------------------------------------------ scripted reference controllers
def _clip_norm(v: torch.Tensor, limit: float) -> torch.Tensor:
    n = torch.linalg.norm(v, dim=-1, keepdim=True)
    return v * torch.clamp(limit / torch.clamp(n, min=1e-9), max=1.0)


def _rotvec_to_quat(rv: torch.Tensor) -> torch.Tensor:
    angle = torch.linalg.norm(rv, dim=-1)
    axis = rv / torch.clamp(angle, min=1e-12)[:, None]
    axis[angle < 1e-12] = torch.tensor([1.0, 0.0, 0.0], device=rv.device, dtype=rv.dtype)
    return quat_from_angle_axis(angle, axis)


def lead_compensated_delta(delta, target_pos, target_quat, meas_pos, meas_quat, anchor=None):
    """(N, 6) delta that moves the HELD target (D34) to measured (+) `delta`: what the same
    delta meant before D34. The target leads the measured TCP by (target - measured,
    target * conj(measured)); this delta first takes that lead back. Envs flagged `anchor`
    re-anchor on the measured pose at this step, so their delta is returned unchanged."""
    out = delta.clone()
    goal_quat = quat_mul(_rotvec_to_quat(delta[:, 3:]), meas_quat)
    out[:, :3] = meas_pos + delta[:, :3] - target_pos
    out[:, 3:] = axis_angle_from_quat(quat_mul(goal_quat, quat_conjugate(target_quat)))
    if anchor is not None:
        out[anchor] = delta[anchor]
    return out


def scripted_action(env, command_name: str = COMMAND) -> torch.Tensor:
    """(N, 7) RAW actions of a proportional controller that solves the primitive with the
    gripper closed. Not a teacher: `primitive_check.py` uses it to show the sampled
    parameters are reachable through the differential IK and that the scorer says yes.
    The proportional step is taken from the MEASURED pose (`lead_compensated_delta`): on the
    held target of D34 the same step would integrate and overshoot."""
    term = _term(env, command_name)
    state = sim_state(env)
    if term.primitive == "transport":
        dpos = _clip_norm(term.target_w - state["obj_pos"], lab.SCRIPT_MAX_DPOS)
        drot = torch.zeros_like(dpos)
    else:
        axis = torch.cat([term.command[:, :2], torch.zeros_like(term.command[:, :1])], dim=-1)
        left = term.command[:, 2] - primitive_eval.tilt_angle(
            state, term.ref_obj_quat_w, term.command[:, :2]
        )
        drot = axis * torch.clamp(left, -lab.SCRIPT_MAX_DROT, lab.SCRIPT_MAX_DROT)[:, None]
        dpos = _clip_norm(term.ref_obj_pos_w - state["obj_pos"], lab.SCRIPT_MAX_DPOS)
    arm = env.action_manager.get_term("arm_action")
    meas_pos, meas_quat = arm._compute_frame_pose()
    delta = lead_compensated_delta(
        torch.cat([dpos, drot], dim=-1),
        arm._target_pos,
        arm._target_quat,
        meas_pos,
        meas_quat,
        arm._anchor,
    )
    scale = torch.tensor(lab.ARM_ACTION_SCALE, device=env.device, dtype=torch.float32)
    grip = torch.ones(env.num_envs, 1, device=env.device)
    return torch.cat([delta / scale, grip], dim=-1)


def hold_action(env, gripper: float = 1.0) -> torch.Tensor:
    """(N, 7) zero delta pose + a constant gripper command."""
    a = torch.zeros(env.num_envs, lab.ACTION_DIM, device=env.device)
    a[:, 6] = gripper
    return a
