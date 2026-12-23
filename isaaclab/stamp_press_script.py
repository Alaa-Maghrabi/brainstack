"""The press law of T7's scripted controller (`synergy/held_tool.py`), for all envs at once (D55).

Press ALONE on the held round stamp: the hand is turned tool-down, the ball foot goes over the
press point at `DESCENT`, and from `HOVER` on its commanded height integrates the force error
towards the middle of the band. The TCP follows an ABSOLUTE reference built from the stamp's place
in the hand at the start of the episode (steered by the measured foot the stamp topples, D47).

Constants are `held_tool`'s own, unchanged. Torch only, no Isaac Lab: `stamp_prim_mdp.ScriptedPress`
feeds it the env's state. Scripted: not learned, never Eureka or H3 evidence (D55(c)).
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from synergy import held_tool  # noqa: E402

LABEL = "scripted"  # the teacher's reward label, and its name on a command line
# What the law's commanded height does while ANOTHER controller drives the arm (data collection by
# take-over, D49(g)). "free": it integrates the force error all the time (D55 as run), so after a
# student's chunk the label is a jump back to a height the student cannot see. "held" (D64): the
# law is stepped only where it drives, and when it takes over its height is read from the arm's
# held target, so a label is the law's answer to the force from the command as it is.
REFERENCES = ("free", "held")
HOVER, DESCENT, XY_READY = held_tool.HOVER, held_tool.DESCENT, held_tool.XY_READY
FORCE_GAIN, PRESS_SPEED, MIN_HEIGHT = (
    held_tool.FORCE_GAIN,
    held_tool.PRESS_SPEED,
    held_tool.MIN_HEIGHT,
)
MAX_DPOS, MAX_DROT = held_tool.MAX_DPOS, held_tool.MAX_DROT


class PressScript:
    """`target(...)` once per control step -> where the centre of the ball foot should be.
    `reset(ids)` at the start of an episode: the next call reads that env's start again."""

    def __init__(self, num_envs: int, dt: float, radius: float, device="cpu"):
        self.dt, self.radius = float(dt), float(radius)
        self.height = torch.zeros(num_envs, device=device)  # commanded, foot above the surface
        self.fresh = torch.ones(num_envs, dtype=torch.bool, device=device)

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            self.fresh[:] = True
        else:
            self.fresh[env_ids] = True

    def rebase(self, height, mask) -> None:
        """The commanded height of the envs in `mask` (N,) bool becomes `height` (N,), and those
        envs have started: the law goes on from where another controller left the command
        (D64), not from the measured foot and not from where it had integrated to."""
        self.height = torch.where(mask, height.to(self.height.dtype), self.height)
        self.fresh = self.fresh & ~mask

    def target(self, centre, point, force, f_min, f_max, active=None) -> torch.Tensor:
        """`centre` (N, 3) measured centre of the ball, `point` (N, 3) the press point on the
        surface, `force` (N,) the load through the stamp, band (N,) each -> (N, 3). With `active`
        (N,) bool the law is stepped for those envs only: the others keep their commanded height
        (and their start, if they have not started), and their row of the result is not a
        command."""
        if active is not None:
            height, fresh = self.height.clone(), self.fresh.clone()
            out = self.target(centre, point, force, f_min, f_max)
            self.height = torch.where(active, self.height, height)
            self.fresh = torch.where(active, self.fresh, fresh)
            return out
        measured = centre[:, 2] - self.radius - point[:, 2]
        self.height = torch.where(self.fresh, measured, self.height)
        self.fresh = torch.zeros_like(self.fresh)
        above = self.height > HOVER
        ready = (
            (force > 0.0)
            | (torch.linalg.norm(point[:, :2] - centre[:, :2], dim=-1) < XY_READY)
            | (self.height < HOVER)
        )
        speed = torch.clamp(FORCE_GAIN * (0.5 * (f_min + f_max) - force), -PRESS_SPEED, PRESS_SPEED)
        pressed = torch.clamp(self.height - speed * self.dt, MIN_HEIGHT, HOVER)
        down = torch.clamp(self.height - DESCENT * self.dt, min=HOVER)
        self.height = torch.where(above, down, torch.where(ready, pressed, self.height))
        out = point.clone()
        out[:, 2] = point[:, 2] + self.radius + self.height
        if not bool(torch.isfinite(out).all()):
            raise ValueError("non-finite state or force")
        return out
