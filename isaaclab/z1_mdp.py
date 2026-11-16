"""Z1 TCP-frame MDP terms for `z1_env.py` — import ONLY after Kit has booted.

`isaaclab.envs.mdp.commands.pose_command` loads `pxr`; importing it before
`SimulationApp(...)` puts a second USD runtime in the process and Kit aborts at
startup (`free(): invalid pointer` in libusd_tf, measured on the first GPU smoke of
t_f47d5026). So `z1_env.py` names these by string (`"z1_mdp:TcpPoseCommand"`,
`"z1_mdp:tcp_position_error"`, ...) and Isaac Lab's managers resolve them with
`string_to_callable` when the env is built — after launch, like the stock
`"{DIR}.pose_command:UniformPoseCommand"` strings.

Every term works at the TCP (link06 + `z1_lab.TCP_OFFSET`), not link06's origin.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch  # noqa: E402

from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction  # noqa: E402
from isaaclab.envs.mdp.commands.pose_command import UniformPoseCommand  # noqa: E402
from isaaclab.managers import SceneEntityCfg  # noqa: E402
from isaaclab.utils.math import (  # noqa: E402
    combine_frame_transforms,
    compute_pose_error,
    quat_apply,
    quat_error_magnitude,
    quat_mul,
    skew_symmetric_matrix,
    subtract_frame_transforms,
)

import z1_lab  # noqa: E402


def _offsets(device) -> tuple[torch.Tensor, torch.Tensor]:
    return (torch.tensor(z1_lab.TCP_OFFSET, device=device, dtype=torch.float32),
            torch.tensor(z1_lab.TCP_ROT_XYZW, device=device, dtype=torch.float32))


def tcp_pose_w(asset, body_idx: int, offset_pos: torch.Tensor, offset_rot: torch.Tensor):
    """`(pos, quat xyzw)` of the TCP in the world frame."""
    pos_w = asset.data.body_pos_w.torch[:, body_idx]
    quat_w = asset.data.body_quat_w.torch[:, body_idx]
    n = pos_w.shape[0]
    return combine_frame_transforms(pos_w, quat_w, offset_pos.expand(n, 3), offset_rot.expand(n, 4))


def tcp_pose_b(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=[z1_lab.EE_BODY])):
    """(N, 7) TCP pose (pos, quat xyzw) in the robot root frame — the frame of the
    pose command and of the relative IK action. `asset_cfg` must be resolved."""
    asset = env.scene[asset_cfg.name]
    pos_w, quat_w = tcp_pose_w(asset, asset_cfg.body_ids[0], *_offsets(env.device))
    pos_b, quat_b = subtract_frame_transforms(asset.data.root_pos_w.torch, asset.data.root_quat_w.torch,
                                              pos_w, quat_w)
    return torch.cat([pos_b, quat_b], dim=-1)


def _command_w(env, asset, command_name: str):
    command = env.command_manager.get_command(command_name)
    return combine_frame_transforms(asset.data.root_pos_w.torch, asset.data.root_quat_w.torch,
                                    command[:, :3], command[:, 3:7])


def tcp_position_error(env, command_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    des_pos_w, _ = _command_w(env, asset, command_name)
    pos_w, _ = tcp_pose_w(asset, asset_cfg.body_ids[0], *_offsets(env.device))
    return torch.linalg.norm(pos_w - des_pos_w, dim=1)


def tcp_position_error_tanh(env, std: float, command_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    return 1 - torch.tanh(tcp_position_error(env, command_name, asset_cfg) / std)


def tcp_orientation_error(env, command_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    des_quat_w = quat_mul(asset.data.root_quat_w.torch, command[:, 3:7])
    _, quat_w = tcp_pose_w(asset, asset_cfg.body_ids[0], *_offsets(env.device))
    return quat_error_magnitude(quat_w, des_quat_w)


def disable_gravity_under(root) -> list[str]:
    """Set `physxRigidBody:disableGravity = True` on EVERY rigid body at/under `root`
    (a Usd.Prim); returns their paths. See `spawn_z1_from_urdf`."""
    # Authored generically (PhysxSchema's python module exists only once Kit has
    # loaded its extensions): same applied schema + attribute PhysxSchema writes.
    from pxr import Sdf, Usd, UsdPhysics

    done = []
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and not prim.IsInstanceProxy():
            if "PhysxRigidBodyAPI" not in prim.GetAppliedSchemas():
                prim.AddAppliedSchema("PhysxRigidBodyAPI")
            prim.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool).Set(True)
            done.append(str(prim.GetPath()))
    return done


def spawn_z1_from_urdf(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Isaac Lab's `spawn_from_urdf`, then gravity off on EVERY link when
    `cfg.rigid_props.disable_gravity` is set.

    Why: Isaac Sim 6.0's URDF importer nests the links (`Geometry/world/link01/link02/...`)
    and Isaac Lab applies `rigid_props` to the first rigid body down each branch only —
    on GPU just `.../Geometry/world` got `disableGravity`; link01..gripperMover kept
    gravity, the PD drives sagged (~0.04 rad on joint3) and the relative-mode IK, which
    re-anchors on the measured pose each step, drifted down: 0/8 reaches (diag_c,
    t_f47d5026). Done at spawn, i.e. before PhysX parses the stage."""
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_urdf
    from isaaclab.sim.utils.queries import find_matching_prims

    prim = spawn_from_urdf(prim_path, cfg, translation, orientation, **kwargs)
    if cfg.rigid_props is not None and cfg.rigid_props.disable_gravity:
        for root in find_matching_prims(prim_path) or [prim]:
            disable_gravity_under(root)
    return prim


def offset_jacobian(jacobian_b: torch.Tensor, body_quat_b: torch.Tensor, offset_pos: torch.Tensor) -> torch.Tensor:
    """Geometric Jacobian (N, 6, dof, root frame) of a point rigidly attached to a body
    at `offset_pos` (BODY frame): v_tcp = v_body + w x (R r) = v_body - [R r]x w.
    Angular rows are unchanged (same rigid body). Returns a new tensor."""
    r_b = quat_apply(body_quat_b, offset_pos.expand(body_quat_b.shape[0], 3))
    out = jacobian_b.clone()
    out[:, 0:3, :] = out[:, 0:3, :] - torch.bmm(skew_symmetric_matrix(r_b), jacobian_b[:, 3:, :])
    return out


class TcpDifferentialIKAction(DifferentialInverseKinematicsAction):
    """Isaac Lab's differential-IK action with a CORRECT body-offset Jacobian.

    beta2.patch1's `_compute_frame_jacobian` shifts the linear rows by
    `-skew(offset)` with the offset still in the BODY frame (it is never rotated into
    the root frame). For the Z1's TCP, 0.185 m along link06 x, that Jacobian is
    badly wrong: on GPU the arm moved AWAY from +z commands and reached 0/8 targets
    (smoke2, t_f47d5026); the logged Jacobian equals the body-frame formula to 5e-4
    and the root-frame one equals the URDF TCP Jacobian to 1e-11
    (scratch/t_f47d5026/check_jacobian.py). The pose itself (`_compute_frame_pose`)
    is right and is kept. Only the TCP's offset rotation must be identity (it is)."""

    def _compute_frame_jacobian(self):
        jacobian = self.jacobian_b
        if self.cfg.body_offset is None:
            return jacobian
        _, body_quat_b = subtract_frame_transforms(
            self._asset.data.root_pos_w.torch, self._asset.data.root_quat_w.torch,
            self._asset.data.body_pos_w.torch[:, self._body_idx], self._asset.data.body_quat_w.torch[:, self._body_idx])
        return offset_jacobian(jacobian, body_quat_b, self._offset_pos)


class TcpPoseCommand(UniformPoseCommand):
    """UniformPoseCommand whose target is the TCP, so `metrics` (position_error /
    orientation_error) are the reach post-condition's quantities. Sampling is stock."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._off_pos, self._off_rot = _offsets(self.device)

    def _update_metrics(self):
        self.pose_command_w[:, :3], self.pose_command_w[:, 3:] = combine_frame_transforms(
            self.robot.data.root_pos_w.torch, self.robot.data.root_quat_w.torch,
            self.pose_command_b[:, :3], self.pose_command_b[:, 3:])
        tcp_pos_w, tcp_quat_w = tcp_pose_w(self.robot, self.body_idx, self._off_pos, self._off_rot)
        pos_error, rot_error = compute_pose_error(self.pose_command_w[:, :3], self.pose_command_w[:, 3:],
                                                  tcp_pos_w, tcp_quat_w)
        self.metrics["position_error"] = torch.linalg.norm(pos_error, dim=-1)
        self.metrics["orientation_error"] = torch.linalg.norm(rot_error, dim=-1)
        if self._track_success:
            self._succeeded |= self.metrics["position_error"] < self.cfg.position_success_threshold
