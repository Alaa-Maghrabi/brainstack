"""Induced-failure hooks (PLAN.md §6.5, from t_ed343bee).

Four failure types, each tied to the primitive it interrupts:

    knock_away          held object knocked out of the hand    during lift (grasp folded in)
    displace_transport  object displaced during transport      during transport
    slip_tilt           slip during tilt                       during tilt
    contact_loss_press  contact lost during press              during press

TIMING (DECISIONS.md D50). Each is injected at a random time inside a defined WINDOW,
measured in seconds after the TOUCH it breaks (``ANCHOR``): the first step of its
primitive on which the object is held (``primitives.held``), or, for a press, on which
the pressed surface carries at least ``CONTACT_MIN_N``. It fires on the first step at or
after the offset on which that touch still exists, so an injected failure always hits a
held object or a pressing hand. (Before D50 the window counted from the primitive's
ACTIVATION: every ``knock_away`` and ``contact_loss_press`` of ``pilotc-s1`` / ``-s2``
fired during the approach.) The offset inside the window and the perturbation's size /
direction are drawn from the EPISODE SEED (``splits.rng_for(seed, "failure")``) — never
from the arm — so every arm of a paired comparison gets the same failure at the same
offset into the same touch. If the primitive finishes or the episode ends before that,
nothing is injected and the episode records ``failure_step = -1`` (counted, never
hidden: the reasoner M5 run lost 42/150 failure episodes this way, reg 287).

EFFECT. A :class:`FailureEvent` is either an ``object_offset`` (the adapter
teleports the object by ``delta`` (env-local, m), zero velocity — knocked away,
displaced, slipped down in the fingers) or an ``action_override`` (the adapter
replaces the expert's action with ``action`` for ``duration_steps`` steps — the
hand jerks up off the pressed surface).

LOGGING. ``failure_injected`` is False before the injection step and True from it
on (latched), ``failure_type`` is 0 before and the type code from it on, so the
first True row IS the injection step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from synergy import primitives, splits

FAILURE_TYPES: tuple[str, ...] = ("none", "knock_away", "displace_transport", "slip_tilt", "contact_loss_press")
FAILURE_CODE = {name: i for i, name in enumerate(FAILURE_TYPES)}
PRIMITIVE_OF = {
    "knock_away": "lift",
    "displace_transport": "transport",
    "slip_tilt": "tilt",
    "contact_loss_press": "press",
}
# What the failure breaks; its window starts when this first exists inside the primitive.
HELD, CONTACT = "held", "contact"
ANCHOR = {
    "knock_away": HELD,
    "displace_transport": HELD,
    "slip_tilt": HELD,
    "contact_loss_press": CONTACT,
}
CONTACT_MIN_N = 0.5      # N, normal load that counts as contact (the press expert's own threshold)
# Seconds after the anchor. Chosen (D50) from how long the nominal pilotc-s2 stages last after
# their touch: lift 0.6-1.3, transport 0.02-1.9 (one in five under 0.5), tilt 0.3 and more,
# press 0.54-0.66 (its post-condition needs 0.5 s in the band).
WINDOWS = {
    "knock_away": (0.1, 0.6),
    "displace_transport": (0.1, 0.5),
    "slip_tilt": (0.1, 0.4),
    "contact_loss_press": (0.1, 0.4),
}


def normal_load(s: primitives.SimState) -> float:
    """N on the pressed surface: the load a press's post-condition reads."""
    return float(s.contact_force[2] if s.press_force is None else s.press_force)


def touching(failure_type: str, s: primitives.SimState) -> bool:
    """Does the touch ``failure_type`` breaks exist in ``s``?"""
    if ANCHOR[failure_type] == HELD:
        return primitives.held(s)
    return normal_load(s) >= CONTACT_MIN_N


@dataclass(frozen=True)
class FailureEvent:
    kind: str                       # "object_offset" | "action_override"
    delta: tuple[float, float, float] = (0.0, 0.0, 0.0)
    action: tuple[float, ...] = ()
    duration_steps: int = 0


@dataclass(frozen=True)
class FailureSchedule:
    failure_type: str
    primitive: str
    offset_s: float                 # inside WINDOWS[failure_type]
    event: FailureEvent

    @property
    def code(self) -> int:
        return FAILURE_CODE[self.failure_type]

    def to_meta(self) -> dict:
        return {"failure_type": self.failure_type, "primitive": self.primitive,
                "offset_s": self.offset_s, "window_s": list(WINDOWS[self.failure_type]),
                "anchor": ANCHOR[self.failure_type],
                "event": {"kind": self.event.kind, "delta": list(self.event.delta),
                          "action": list(self.event.action), "duration_steps": self.event.duration_steps}}


def _horizontal(rng) -> np.ndarray:
    a = rng.uniform(0, 2 * math.pi)
    return np.array([math.cos(a), math.sin(a), 0.0])


def schedule_failure(failure_type: str, seed: int) -> FailureSchedule:
    if failure_type not in PRIMITIVE_OF:
        raise KeyError(f"unknown failure type {failure_type!r}; one of {tuple(PRIMITIVE_OF)}")
    rng = splits.rng_for(seed, "failure")
    lo, hi = WINDOWS[failure_type]
    offset = float(rng.uniform(lo, hi))
    if failure_type == "knock_away":
        d = _horizontal(rng) * rng.uniform(0.08, 0.15)
        ev = FailureEvent("object_offset", delta=tuple(float(x) for x in d))
    elif failure_type == "displace_transport":
        d = _horizontal(rng) * rng.uniform(0.06, 0.12)
        ev = FailureEvent("object_offset", delta=tuple(float(x) for x in d))
    elif failure_type == "slip_tilt":
        ev = FailureEvent("object_offset", delta=(0.0, 0.0, -float(rng.uniform(0.02, 0.04))))
    else:  # contact_loss_press: hand jerks up (+z) for a few steps, gripper stays closed
        # action units = the schema's: commanded TCP offset (m) from the current pose
        # per step (IK-Rel; the arm realises ~10-15 % of it per step)
        up = float(rng.uniform(0.02, 0.04))
        ev = FailureEvent("action_override", action=(0.0, 0.0, up, 0.0, 0.0, 0.0, 1.0),
                          duration_steps=int(rng.integers(5, 11)))
    return FailureSchedule(failure_type, PRIMITIVE_OF[failure_type], round(offset, 6), ev)


class FailureInjector:
    """Per-episode state machine: arm it with a schedule (or None), feed it the
    active set and the observed state every step; it says when to fire and keeps the
    logging columns. ``anchor_step``: the step the window counts from (-1: no touch yet)."""

    def __init__(self, schedule: FailureSchedule | None, dt: float):
        self.schedule = schedule
        self.dt = float(dt)
        self.prim_started = False
        self.anchor_step: int = -1
        self.fired_step: int = -1
        self.missed = False
        self.override_left = 0

    def due(self, step: int, active, state: primitives.SimState) -> FailureEvent | None:
        """Call once per step BEFORE acting, with the state this step observes; returns the
        event on its injection step."""
        sch = self.schedule
        if sch is None or self.fired_step >= 0 or self.missed:
            return None
        if sch.primitive not in active:
            # the primitive finished before the offset: this episode's window is gone
            self.missed = self.prim_started
            return None
        self.prim_started = True
        if not touching(sch.failure_type, state):
            return None
        if self.anchor_step < 0:
            self.anchor_step = step
        if (step - self.anchor_step) * self.dt >= sch.offset_s:
            self.fired_step = step
            if sch.event.kind == "action_override":
                self.override_left = sch.event.duration_steps
            return sch.event
        return None

    def override(self) -> tuple[float, ...] | None:
        """The forced action while an action_override lasts (decrements)."""
        if self.override_left > 0:
            self.override_left -= 1
            return self.schedule.event.action
        return None

    def to_meta(self) -> dict | str:
        """The schedule plus the step its window counted from ("" without a schedule)."""
        return {**self.schedule.to_meta(), "anchor_step": self.anchor_step} if self.schedule else ""

    def columns(self, step: int) -> tuple[bool, int]:
        injected = self.fired_step >= 0 and step >= self.fired_step
        return injected, (self.schedule.code if injected else 0)
