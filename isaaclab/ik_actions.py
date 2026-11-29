"""Differential-IK action with a correct body-offset Jacobian, for any robot — import ONLY
after Kit has booted.

`isaaclab.envs.mdp.actions.task_space_actions` loads `pxr`; importing it before
`SimulationApp(...)` aborts Kit at startup (z1_mdp.py docstring). So env configs name the
term by string (`"ik_actions:TcpDifferentialIKAction"`) and Isaac Lab resolves it at env
build. This directory must be on `sys.path` for that string to resolve.

Shared by the Z1 reach env (`z1_mdp` re-exports both names), the Franka primitive / force /
pour / wipe envs (`primitive_mdp.TcpDeltaPoseAction` subclasses the term) and the synergy
generator's Franka adapter (`synergy/franka_adapter.configure`). Nothing here knows a robot.
"""

from __future__ import annotations

import torch

from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction
from isaaclab.utils.math import quat_apply, skew_symmetric_matrix, subtract_frame_transforms

IDENTITY_QUAT_XYZW = (0.0, 0.0, 0.0, 1.0)
IDENTITY_ROT_ATOL = 1.0e-6


def require_identity_offset_rot(rot) -> None:
    """Raise unless the body offset's rotation (quaternion x, y, z, w) is the identity.

    The corrected linear rows do not depend on the offset's rotation, but the stock term
    multiplies the angular rows by it, which is wrong for a delta pose given in the root
    frame, and this class has only been checked with an identity offset rotation (Z1,
    Franka). A rotated TCP frame needs its own derivation and test."""
    q = tuple(float(v) for v in rot)
    if len(q) != 4:
        raise ValueError(f"body_offset.rot must be a quaternion (x, y, z, w), got {q}")
    same = all(abs(a - b) <= IDENTITY_ROT_ATOL for a, b in zip(q, IDENTITY_QUAT_XYZW))
    flipped = all(abs(a + b) <= IDENTITY_ROT_ATOL for a, b in zip(q, IDENTITY_QUAT_XYZW))
    if not (same or flipped):
        raise ValueError(
            f"TcpDifferentialIKAction supports only an identity body_offset.rot (x, y, z, w) = "
            f"{IDENTITY_QUAT_XYZW}, got {q}: the corrected Jacobian was derived and tested for a "
            "TCP that is translated, not rotated, from its body. Put the rotation into the "
            "commands, or extend ik_actions.py with a tested angular-row transform."
        )


def offset_jacobian(
    jacobian_b: torch.Tensor, body_quat_b: torch.Tensor, offset_pos: torch.Tensor
) -> torch.Tensor:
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
    (scratch/t_f47d5026/check_jacobian.py). The Franka numbers (0.107 m along the hand's z)
    are in isaaclab/README.md "Franka IK check". The pose itself (`_compute_frame_pose`)
    is right and is kept. The TCP's offset rotation must be the identity: any other
    rotation is refused when the term is built (`require_identity_offset_rot`)."""

    def __init__(self, cfg, env):
        if cfg.body_offset is not None:
            require_identity_offset_rot(cfg.body_offset.rot)
        super().__init__(cfg, env)

    def _compute_frame_jacobian(self):
        jacobian = self.jacobian_b
        if self.cfg.body_offset is None:
            return jacobian
        _, body_quat_b = subtract_frame_transforms(
            self._asset.data.root_pos_w.torch,
            self._asset.data.root_quat_w.torch,
            self._asset.data.body_pos_w.torch[:, self._body_idx],
            self._asset.data.body_quat_w.torch[:, self._body_idx],
        )
        return offset_jacobian(jacobian, body_quat_b, self._offset_pos)
