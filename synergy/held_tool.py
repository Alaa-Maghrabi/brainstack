"""Scripted expert for a HELD round stamp (T7, ``generator.COMPOUND_FAMILIES``).

Closed loop on privileged state, the host-side form of the scripted episodes of
``isaaclab/stamp_check.py`` (same speeds and force gain). One behaviour per primitive:

    press   the ball foot goes to the press point and its height integrates the force error;
            rotation is held where it was commanded (the hand is turned tool-down first)
            The TCP follows an ABSOLUTE reference built from the commanded rotation and the
            stamp's place in the hand at the start. Steering by the measured foot instead
            leaves the arm no sideways stiffness: the loaded stamp then topples in the hand
            (seen on the simulator, 20 to 90 deg; DECISIONS.md D47)
    tilt    the hand turns about the tilt axis at ``TILT_RATE``; ALONE it holds the TCP still

Co-active, press owns the position and tilt the rotation, so each still does only its own part:
a fixed script that drives sample episodes and the evaluator's demos. It is neither a
teacher nor a fusion operator, and no result of it says anything about one.

It speaks ``generator.ScriptedExpert``'s language: ``start_stage(stage, state)``, then
``act(state)`` -> [offset of the TCP from its MEASURED pose (m, rotation vector in rad),
gripper]; an adapter with ``contract_action`` turns that into its arm term's own delta.
"""

from __future__ import annotations

import math

import numpy as np

from synergy.primitives import (
    SimState,
    quat_apply,
    quat_conj,
    quat_from_rotvec,
    quat_mul,
    rotvec_from_quat,
)

TOOL_DOWN = np.array([1.0, 0.0, 0.0, 0.0])  # hand z = world -z
HOVER = 0.008  # m, the foot above the surface where the force loop takes over
DESCENT = 0.12  # m/s down to there
XY_READY = 0.01  # m, the foot over the press point before it goes below HOVER
FORCE_GAIN = 0.0015  # m/s per N of force error
PRESS_SPEED = 0.010  # m/s, bound of the force loop
MIN_HEIGHT = -0.03  # m, deepest commanded penetration
TILT_RATE = 0.6  # rad/s
MAX_DPOS, MAX_DROT = 0.05, 0.30  # caps on the commanded offset (generator.MAX_STEP_*)


def _cap(v: np.ndarray, limit: float) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v if n <= limit else v * (limit / n)


class HeldToolExpert:
    kind = "scripted"  # compound_eval refuses it under a fusion operator's name
    action_frame = "measured"  # offsets from the measured TCP pose

    def __init__(self, tool: dict, dt: float):
        if tool.get("foot") != "round":
            raise ValueError(
                f"the scripted expert drives the round stamp only, got {tool.get('foot')!r}"
            )
        self.radius, self.ball_depth = float(tool["foot_radius"]), float(tool["ball_depth"])
        self.dt = float(dt)
        self.params: dict = {}
        self.height: float | None = None  # commanded foot height above the surface
        self.goal_quat: np.ndarray | None = None  # commanded TCP orientation
        self.goal_pos: np.ndarray | None = None  # commanded TCP position
        self.turned = False  # a tilt has started: the hand is not turned tool-down again
        self.foot_in_hand: np.ndarray | None = None  # the ball's centre in the TCP frame

    def _centre(self, s: SimState) -> np.ndarray:
        """Centre of the ball foot."""
        return s.obj_pos + quat_apply(s.obj_quat, np.array([0.0, 0.0, self.ball_depth]))

    def start_stage(self, stage, s: SimState, regrasp: bool = True) -> None:
        """The commanded pose carries over from stage to stage: no jump at a switch."""
        self.params = stage.params
        if self.goal_pos is None:
            self.goal_pos, self.goal_quat = s.ee_pos.copy(), s.ee_quat.copy()
            self.foot_in_hand = quat_apply(quat_conj(s.ee_quat), self._centre(s) - s.ee_pos)
        self.tilt_from, self.angle = self.goal_quat.copy(), 0.0

    def act(self, s: SimState) -> np.ndarray:
        if "tilt" in self.params:
            p, self.turned = self.params["tilt"], True
            self.angle = min(p["angle"], self.angle + TILT_RATE * self.dt)
            turn = quat_from_rotvec(np.array([p["axis_x"], p["axis_y"], 0.0]) * self.angle)
            self.goal_quat = quat_mul(turn, self.tilt_from)
        elif not self.turned:
            self.goal_quat = TOOL_DOWN
        if "press" in self.params:
            self.goal_pos = self._press(s, self.params["press"])
        drot = rotvec_from_quat(quat_mul(self.goal_quat, quat_conj(s.ee_quat)))
        return np.concatenate(
            [_cap(self.goal_pos - s.ee_pos, MAX_DPOS), _cap(drot, MAX_DROT), [1.0]]
        ).astype(np.float32)

    def _press(self, s: SimState, p: dict) -> np.ndarray:
        centre = self._centre(s)
        # a ball that turns by the rotation vector r rolls r x (0, 0, radius) over the surface
        r = rotvec_from_quat(quat_mul(self.goal_quat, quat_conj(TOOL_DOWN)))
        spot = np.array([p["point_x"] + self.radius * r[1], p["point_y"] - self.radius * r[0]])
        if self.height is None:
            self.height = float(centre[2] - self.radius - p["point_z"])
        if self.height > HOVER:
            self.height = max(HOVER, self.height - DESCENT * self.dt)
        elif (
            s.press_force > 0.0
            or float(np.linalg.norm(spot - centre[:2])) < XY_READY
            or self.height < HOVER
        ):
            error = 0.5 * (p["force_min"] + p["force_max"]) - s.press_force
            speed = float(np.clip(FORCE_GAIN * error, -PRESS_SPEED, PRESS_SPEED))
            self.height = max(MIN_HEIGHT, min(HOVER, self.height - speed * self.dt))
        target = np.array([spot[0], spot[1], p["point_z"] + self.radius + self.height])
        if not math.isfinite(float(target.sum())):
            raise ValueError("non-finite state or force")
        return target - quat_apply(self.goal_quat, self.foot_in_hand)
