"""Reward terms of the v2 hand-written transport / tilt rewards (reward=handwritten-v2).

DECISIONS.md D19 holds for v2 as for the reference: a hand-written reference and backup
teacher, never Eureka or H3 evidence. v2 adds ONE term per primitive to the reference reward
(`primitive_envs.{Transport,Tilt}RewardsV2Cfg`), so each teacher moves the object on its own
axes only (the D28 off-axis diagnostic of the reference teachers: the transport teacher turned
the object a median 22.7 deg, the tilt teacher moved it a median 41 mm):

  transport  `orientation_hold`  tanh(|object rotation since the episode start| / std)
  tilt       `position_hold`     tanh(|object displacement since the episode start| / std),
                                 a second, finer scale next to the reference's `drift` term

Both are penalties (negative weight in the config), 0 at the start pose, tanh(1) at `std`,
never above 1. The start pose is the command term's copy (`ref_obj_quat_w`, `ref_obj_pos_w`),
the one the scorer and the off-axis diagnostic measure from, in the world frame.

Variant 3 (`handwritten-v2c`, tilt only, DECISIONS.md D37) ramps the displacement penalties in
over training (`ramp`, by the env's `common_step_counter`) and adds a linear, non-saturating
displacement term (`displacement_ramped`).

No Isaac Lab import: the config names these by string (`"primitive_reward_v2:<name>"`) and
they read the env by attribute only, so the offline tests call them on a fake env with numpy
or torch arrays. Weights and scales are in `primitive_lab.py` (`REWARD_V2`).
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import primitive_eval  # noqa: E402

COMMAND = primitive_eval.COMMAND_NAME


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def _tanh(x):
    if primitive_eval._is_torch(x):
        import torch

        return torch.tanh(x)
    import numpy as np

    return np.tanh(x)


def rotation_from_start(obj_quat, ref_quat):
    """(N,) angle (rad) of the shortest rotation from `ref_quat` to `obj_quat` (x, y, z, w)."""
    return primitive_eval._norm(primitive_eval.tilt_rotvec({"obj_quat": obj_quat}, ref_quat))


def displacement_from_start(obj_pos, ref_pos):
    """(N,) distance (m) of the object's centre from `ref_pos`."""
    return primitive_eval._norm(obj_pos - ref_pos)


def saturating(value, std: float):
    """tanh(value / std): 0 at 0, tanh(1) = 0.76 at `std`, below 1 everywhere."""
    if not std > 0:
        raise ValueError(f"std must be positive, got {std}")
    return _tanh(value / std)


def _object(env):
    return env.scene["object"].data


def orientation_hold(env, std: float, command_name: str = COMMAND):
    """tanh(|object rotation since the episode start| / std): a transport is not a tilt."""
    term = env.command_manager.get_term(command_name)
    return saturating(rotation_from_start(_t(_object(env).root_quat_w), term.ref_obj_quat_w), std)


def _displacement(env, command_name: str):
    term = env.command_manager.get_term(command_name)
    return displacement_from_start(_t(_object(env).root_pos_w)[:, :3], term.ref_obj_pos_w)


def position_hold(env, std: float, command_name: str = COMMAND):
    """tanh(|object - where it started| / std): a tilt is not a transport."""
    return saturating(_displacement(env, command_name), std)


# ---------------------------------------------- variant 3 (handwritten-v2c, tilt, D37)
def ramp(step, ramp_steps: int) -> float:
    """Training curriculum factor: 0 at env step 0, rising linearly to 1 at `ramp_steps`,
    1 after. `step` is the env's `common_step_counter` (one per vectorised env step)."""
    if not ramp_steps > 0:
        raise ValueError(f"ramp_steps must be positive, got {ramp_steps}")
    return min(max(float(step) / ramp_steps, 0.0), 1.0)


def position_hold_ramped(env, std: float, ramp_steps: int, command_name: str = COMMAND):
    """`position_hold` times `ramp(common_step_counter)`: the same tanh drift penalty, brought
    in gradually over training (std 0.10 = the reference's `drift`, 0.02 = `drift_fine`)."""
    return ramp(env.common_step_counter, ramp_steps) * position_hold(env, std, command_name)


def displacement_ramped(env, ramp_steps: int, command_name: str = COMMAND):
    """|object - where it started| in metres, linear (no saturation: the gradient back is the
    same at 0.3 m as at 3 cm), times `ramp(common_step_counter)`."""
    return ramp(env.common_step_counter, ramp_steps) * _displacement(env, command_name)
