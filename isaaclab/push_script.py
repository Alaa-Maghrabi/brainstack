"""The generator's scripted push (`synergy/generator.py` `PrimitiveExpert._push`, D50) for all envs
at once: the expert that the Pilot A push teacher is distilled from (DECISIONS.md D57).

Four phases per env: 0 go above the point behind the object while turning the hand upright and
square to the push line, 1 go down behind the object, 2 push along the line while steering the
sideways drift out, 3 retreat upwards once the object has moved the commanded distance.

This is the batched form that finished 3356 of 4096 train episodes in D51's trace
(`scratch/t_829755e9/push_trace.py`), moved here unchanged. It differs from the generator's
per-episode code in three small ways, all kept as traced: phase 0 ends within 15 mm (generator
10 mm), phase 1 within 10 mm (8 mm), and the step on which the distance is reached still
commands the push (the generator commands zero on that one step).

Torch only, no Isaac Lab: `push_distill_lib.ScriptedPushPolicy` feeds it the env's state.
Scripted: not learned, never Eureka or H3 evidence.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from synergy import generator  # noqa: E402

LABEL = "scripted"  # the expert's reward label
MAX_DPOS, MAX_DROT = generator.MAX_STEP_POS, generator.MAX_STEP_ROT  # caps on one commanded step
ALIGNED = generator.PUSH_ALIGNED  # rad, hand upright and square before it goes down
PRE_BACK = 0.04  # m behind the object's face, phases 0 and 1
PRE_UP = 0.08  # m above the push height, phase 0
PRE_REACHED = 0.015  # m, phase 0 -> 1
LOW_REACHED = 0.010  # m, phase 1 -> 2
BEHIND = 0.012  # m behind the object's face while pushing
LEAD_MAX, LEAD_PAST = 0.03, 0.005  # m: lead of the contact point, and how far past the distance
STEER = 0.5  # the hand moves against the object's sideways drift by this share of it
RETREAT = 0.03  # m per step upwards, phase 3


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product of (N, 4) quaternions (x, y, z, w)."""
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dim=-1,
    )


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    return torch.cat([-q[..., :3], q[..., 3:]], dim=-1)


def rotvec_from_quat(q: torch.Tensor) -> torch.Tensor:
    """(N, 4) -> (N, 3) rotation vector of the SHORTEST rotation."""
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True)
    q = torch.where(q[..., 3:] < 0, -q, q)
    s = torch.linalg.norm(q[..., :3], dim=-1)
    angle = 2 * torch.atan2(s, q[..., 3])
    scale = torch.where(s < 1e-12, torch.zeros_like(s), angle / torch.clamp(s, min=1e-12))
    return q[..., :3] * scale[..., None]


def yaw_of(q: torch.Tensor) -> torch.Tensor:
    """Heading (rad) of the frame's x axis in the horizontal plane."""
    x, y, z, w = q.unbind(-1)
    return torch.atan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))


def push_hand_quat(ee_quat: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """`generator.push_hand_quat` per row: the hand straight down with its x axis on the push
    line, of the two senses the one nearer to the hand's present yaw."""
    yaw = yaw_of(ee_quat)
    turn = (direction - yaw + math.pi / 2) % math.pi - math.pi / 2
    half = 0.5 * (yaw + turn)
    zero = torch.zeros_like(half)
    about_z = torch.stack([zero, zero, torch.sin(half), torch.cos(half)], dim=-1)
    down = torch.zeros_like(about_z)
    down[..., 0] = 1.0  # x ahead, z down
    return quat_mul(about_z, down)


def clip_norm(v: torch.Tensor, limit: float) -> torch.Tensor:
    n = torch.linalg.norm(v, dim=-1, keepdim=True)
    return v * torch.clamp(limit / torch.clamp(n, min=1e-9), max=1.0)


class PushScript:
    """`delta(...)` once per control step -> the TCP offset the expert asks for, from the
    MEASURED pose. `reset(ids)` at the start of an episode: the next call reads that env's
    start (hand yaw, push height) again and its phase is 0."""

    def __init__(self, num_envs: int, device="cpu", dtype=torch.float32):
        self.phase = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.fresh = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.hand_quat = torch.zeros(num_envs, 4, device=device, dtype=dtype)
        self.push_z = torch.zeros(num_envs, device=device, dtype=dtype)

    def reset(self, env_ids=None) -> None:
        """`env_ids`: None (all), a bool mask or an index tensor."""
        if env_ids is None:
            self.fresh[:] = True
        else:
            self.fresh[env_ids] = True

    def delta(self, ee_pos, ee_quat, obj_pos, ref_obj_pos, width, command) -> torch.Tensor:
        """`ee_pos` / `obj_pos` / `ref_obj_pos` (N, 3) in one frame with z up (`ref` = the
        object at the episode start), `ee_quat` (N, 4), `width` (N,) of the object along the
        push, `command` (N, 3) = (dir_x, dir_y, distance) -> (N, 6) [dpos | rotation vector],
        capped at `MAX_DPOS` / `MAX_DROT`."""
        fresh = self.fresh
        if bool(fresh.any()):
            hand = push_hand_quat(ee_quat, torch.atan2(command[:, 1], command[:, 0]))
            self.hand_quat = torch.where(fresh[:, None], hand.to(self.hand_quat), self.hand_quat)
            self.push_z = torch.where(fresh, obj_pos[:, 2].to(self.push_z), self.push_z)
            self.phase = torch.where(fresh, torch.zeros_like(self.phase), self.phase)
            self.fresh = torch.zeros_like(fresh)
        phase, z = self.phase, self.push_z.to(obj_pos)
        distance = command[:, 2]
        u = torch.cat([command[:, :2], torch.zeros_like(command[:, :1])], dim=-1)
        half = 0.5 * width
        moved = ((obj_pos - ref_obj_pos) * u).sum(-1)
        drot = rotvec_from_quat(quat_mul(self.hand_quat.to(ee_quat), quat_conj(ee_quat)))
        pre = obj_pos - u * (half + PRE_BACK)[:, None]
        pre[:, 2] = z + PRE_UP
        low = pre.clone()
        low[:, 2] = z
        lateral = (obj_pos - ref_obj_pos) - u * moved[:, None]
        lateral[:, 2] = 0
        behind = obj_pos - u * (half + BEHIND)[:, None]
        behind[:, 2] = z
        lead = torch.clamp(distance - moved + LEAD_PAST, max=LEAD_MAX)
        push = behind - ee_pos + u * lead[:, None] - STEER * lateral
        up = torch.zeros_like(push)
        up[:, 2] = RETREAT
        dpos = torch.where((phase == 0)[:, None], pre - ee_pos, up)
        dpos = torch.where((phase == 1)[:, None], low - ee_pos, dpos)
        dpos = torch.where((phase == 2)[:, None], push, dpos)
        go1 = (
            (phase == 0)
            & (torch.linalg.norm(pre - ee_pos, dim=-1) < PRE_REACHED)
            & (torch.linalg.norm(drot, dim=-1) < ALIGNED)
        )
        go2 = (phase == 1) & (torch.linalg.norm(low - ee_pos, dim=-1) < LOW_REACHED)
        go3 = (phase == 2) & (moved >= distance)
        phase = torch.where(go1, torch.ones_like(phase), phase)
        phase = torch.where(go2, torch.full_like(phase, 2), phase)
        self.phase = torch.where(go3, torch.full_like(phase, 3), phase)
        out = torch.cat([clip_norm(dpos, MAX_DPOS), clip_norm(drot, MAX_DROT)], dim=-1)
        if not bool(torch.isfinite(out).all()):
            raise ValueError("non-finite state")
        return out
