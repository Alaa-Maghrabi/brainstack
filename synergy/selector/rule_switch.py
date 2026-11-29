"""Rule-based switching: the Pilot C baseline (PLAN.md §9.4, §6.3).

"Fixed order plus post-condition timeouts": the task is a fixed list of stages, each one
primitive (or a fixed set of co-active primitives) with its parameters and a timeout.
The controller runs the current stage and moves to the next one when

    the stage's post-condition holds          reason "postcond"
    the stage has run for its timeout         reason "timeout"

whichever comes first, and stops after the last stage. It reads nothing else: no
probabilities, no conformal set, no surprise. It never goes back, never repeats a stage
and never escalates, so after an induced failure (the object knocked away during
transport) it carries on with the next stage from wherever the object is. That is the
behaviour the selector-driven arm is compared with.

The timeout counts DECISIONS (calls of ``step``: one per chunk, the rate the selector
decides at). The post-condition is checked before each decision, so a stage whose
post-condition already holds is skipped without acting. Timeouts have no default: they
are part of the baseline's definition and are fixed with the pilot, not here.

``RuleSwitch`` is the controller; ``run`` drives it against two callables (``act``,
``postcond``), which is all it needs from an env.

Pure stdlib (runs on the host and on the robot).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from synergy.primitives import VOCAB

POSTCOND, TIMEOUT = "postcond", "timeout"


@dataclass(frozen=True)
class Stage:
    """One step of the fixed order. ``primitives``: a name or a tuple of co-active
    names; ``timeout``: the most decisions the stage may take (>= 1); ``params``:
    passed through to ``act`` untouched (the primitive parameters)."""

    primitives: tuple[str, ...]
    timeout: int
    params: Any = None

    def __post_init__(self):
        names = (self.primitives,) if isinstance(self.primitives, str) else tuple(self.primitives)
        if not names or len(set(names)) != len(names):
            raise ValueError(f"a stage needs distinct primitives, got {names}")
        unknown = [k for k in names if k not in VOCAB]
        if unknown:
            raise KeyError(f"not in the vocabulary: {unknown}")
        if isinstance(self.timeout, bool) or int(self.timeout) != self.timeout or self.timeout < 1:
            raise ValueError(
                f"timeout must be a whole number of decisions >= 1, got {self.timeout!r}"
            )
        object.__setattr__(self, "primitives", names)
        object.__setattr__(self, "timeout", int(self.timeout))


@dataclass(frozen=True)
class Transition:
    stage: int
    primitives: tuple[str, ...]
    reason: str  # POSTCOND or TIMEOUT
    decisions: int  # decisions spent in the stage
    at: int  # total decisions taken when the stage ended


@dataclass
class RunResult:
    transitions: list = field(default_factory=list)
    decisions: int = 0
    finished: bool = False  # the controller reached the end of the order

    @property
    def timeouts(self) -> int:
        return sum(t.reason == TIMEOUT for t in self.transitions)

    @property
    def all_postconds_met(self) -> bool:
        """Every stage ended on its post-condition. NOT task success: the env decides
        that (a later failure can undo an earlier post-condition)."""
        return self.finished and self.timeouts == 0


class RuleSwitch:
    """The fixed-order controller. ``step(postcond)`` returns the stage to run for the
    next decision, or ``None`` when the order is finished."""

    def __init__(self, order):
        self.order = tuple(s if isinstance(s, Stage) else Stage(*s) for s in order)
        if not self.order:
            raise ValueError("the fixed order needs at least one stage")
        self.reset()

    def reset(self) -> None:
        self.index = 0
        self.in_stage = 0
        self.decisions = 0
        self.transitions: list[Transition] = []

    @property
    def done(self) -> bool:
        return self.index >= len(self.order)

    @property
    def current(self) -> Stage | None:
        return None if self.done else self.order[self.index]

    def _advance(self, reason: str) -> None:
        st = self.order[self.index]
        self.transitions.append(
            Transition(self.index, st.primitives, reason, self.in_stage, self.decisions)
        )
        self.index += 1
        self.in_stage = 0

    def step(self, postcond: Callable[[Stage], bool]) -> Stage | None:
        """Advance past every stage that is over, then return the stage to run now.
        ``postcond(stage)``: does the stage's post-condition hold at this moment (for a
        co-active stage: all of them)?"""
        self.settle(postcond)
        if self.done:
            return None
        self.in_stage += 1
        self.decisions += 1
        return self.order[self.index]

    def settle(self, postcond: Callable[[Stage], bool]) -> None:
        """Advance past the stages that are over WITHOUT starting another decision (the
        last look at the env when an episode cap ends the run)."""
        while not self.done:
            st = self.order[self.index]
            if postcond(st):
                self._advance(POSTCOND)
            elif self.in_stage >= st.timeout:
                self._advance(TIMEOUT)
            else:
                return


def run(
    order,
    act: Callable[[Stage], Any],
    postcond: Callable[[Stage], bool],
    max_decisions: int | None = None,
) -> RunResult:
    """Drive a ``RuleSwitch`` through ``order``: ``act(stage)`` executes one decision's
    worth of the stage (one chunk), ``postcond(stage)`` reads the env. ``max_decisions``
    caps the whole run (the episode length; the sum of the timeouts bounds it anyway).
    When the cap ends the run mid-order, ``finished`` is False."""
    if max_decisions is not None and max_decisions < 0:
        raise ValueError(f"max_decisions must be >= 0, got {max_decisions}")
    ctl = RuleSwitch(order)
    while max_decisions is None or ctl.decisions < max_decisions:
        stage = ctl.step(postcond)
        if stage is None:
            break
        act(stage)
    ctl.settle(postcond)
    return RunResult(list(ctl.transitions), ctl.decisions, ctl.done)
