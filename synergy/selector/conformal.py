"""Split conformal sets over the activation head, and the decision rule (PLAN.md §4.6).

SCORE (PREREGISTRATION.md §3.2). For one row, s = max over the TRUE active set of
(1 - p_k). A row whose true active set is empty scores 0: the empty set is inside
every prediction set, so such a row is always covered.

QUANTILE (§3.2, alpha = 0.1). With n calibration scores, q_hat is the
ceil((n + 1)(1 - alpha))-th smallest score. The rank is computed in exact rational
arithmetic (``quantile_rank``), so a float product such as 0.9 * 70 cannot round it up.

RANK ABOVE n. ceil((n + 1)(1 - alpha)) exceeds n exactly when n < (1 - alpha) / alpha
(n <= 8 at alpha = 0.1): there is no such order statistic. Then q_hat = +inf, every
prediction set holds every primitive, and coverage is 1. This is the standard
split-conformal convention and the only value that keeps the guarantee; it is never
replaced by the largest score (that would under-cover). ``Calibration.saturated`` is
True in that case and ``min_calibration_rows(alpha)`` gives the smallest n that avoids
it; ``fit(..., require_finite=True)`` raises instead.

SET. C = {k : p_k >= 1 - q_hat}, evaluated as (1 - p_k) <= q_hat: the same condition,
but in the float form the scores were computed in, so the calibration row that defines
q_hat is itself inside its set (1 - (1 - p) is not always p in floating point).

GUARANTEE. P(true active set inside C) >= 1 - alpha, over the draw of the calibration
rows AND the new row, when they are exchangeable. It is marginal: not per row, not per
group, and steps of one episode are not exchangeable with each other.

CALIBRATION SPLIT ONLY. ``fit`` takes the split tag of every row and raises
``splits.SplitLeakError`` unless every row is tagged ``calib``: train and val rows were
used to fit and select the model, and no ``test_*`` row may be read before the prereg is
approved (D11). There is no way to call it without the tags.

DECISION RULE (§3.3), ``decide``:
    |C| = 1                               run that primitive
    |C| >= 2, every pair compatible       blend, weights from the weight head
    |C| >= 2, an incompatible pair        escalate (teacher VLM, otherwise a human)
    C empty                               none fits: logged to the queue, then escalate
Compatibility = the pairs seen co-active in the training compounds, plus the hard
physical constraint that two primitives wanting the gripper in opposite states are
never compatible. What a physically possible pair that training never showed counts as
(``unseen``: "blend" or "escalate") is NOT decided here; ``CompatTable`` has no default.

Pure stdlib + numpy (runs on the host and on the robot without torch).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from synergy import contract, splits
from synergy.primitives import VOCAB

CALIB = "calib"
PREREG_ALPHA = 0.1  # PREREGISTRATION.md §3.1 (open choice 1, default accepted in D17)


# --------------------------------------------------------------------------- score, quantile
def nonconformity(p_active, active) -> np.ndarray:
    """s = max over the true active set of (1 - p_k), per row; 0 when nothing is active."""
    p = contract.require_numeric("p_active", p_active).astype(float)
    a = np.asarray(active) > 0.5
    if p.ndim != 2 or p.shape != a.shape:
        raise ValueError(f"p_active {p.shape} and active {a.shape} must be the same (N, K)")
    if not np.isfinite(p).all() or p.min() < 0.0 or p.max() > 1.0:
        raise ValueError("p_active must be probabilities in [0, 1]")
    return np.where(a, 1.0 - p, 0.0).max(axis=1)


def _alpha_fraction(alpha: float) -> Fraction:
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    return Fraction(alpha).limit_denominator(10**9)  # 0.1 -> 1/10 exactly


def quantile_rank(n: int, alpha: float) -> int:
    """ceil((n + 1)(1 - alpha)), exactly. It can be n + 1 (see ``min_calibration_rows``)."""
    if int(n) != n or n < 1:
        raise ValueError(f"conformal calibration needs at least one score, got n={n}")
    return math.ceil((int(n) + 1) * (1 - _alpha_fraction(alpha)))


def min_calibration_rows(alpha: float) -> int:
    """The smallest n whose rank is <= n, i.e. ceil((1 - alpha) / alpha): 9 at alpha 0.1."""
    a = _alpha_fraction(alpha)
    return math.ceil((1 - a) / a)


@dataclass(frozen=True)
class Calibration:
    """A fitted threshold. ``saturated``: the rank exceeded n, q_hat is +inf and every
    set is the whole vocabulary."""

    q_hat: float
    alpha: float
    n: int
    rank: int

    @property
    def saturated(self) -> bool:
        return self.rank > self.n

    @property
    def p_threshold(self) -> float:
        """1 - q_hat: a primitive is in the set when its p_k is at least this (-inf when
        saturated). For display; ``prediction_sets`` compares (1 - p_k) with q_hat."""
        return 1.0 - self.q_hat

    def as_params(self) -> dict:
        return {
            "conformal.alpha": self.alpha,
            "conformal.n_calib": self.n,
            "conformal.rank": self.rank,
            "conformal.q_hat": self.q_hat,
            "conformal.saturated": self.saturated,
        }


def conformal_quantile(scores, alpha: float = PREREG_ALPHA) -> Calibration:
    """The ceil((n + 1)(1 - alpha))-th smallest of ``scores``; +inf when that rank is
    above n. No split check: ``fit`` is the entry point for data."""
    s = np.sort(np.asarray(scores, dtype=float).ravel())
    if s.size and not np.isfinite(s).all():
        raise ValueError("scores must be finite")
    rank = quantile_rank(s.size, alpha)
    q_hat = float("inf") if rank > s.size else float(s[rank - 1])
    return Calibration(q_hat=q_hat, alpha=float(alpha), n=int(s.size), rank=rank)


def require_calib(split, n_rows: int) -> None:
    """Raise ``SplitLeakError`` unless ``split`` (one tag per row) is ``calib`` on every
    row. A bare string or a tag array of another length is refused too: one tag for a
    whole table is how a mixed table gets through."""
    if isinstance(split, (str, bytes)) or split is None:
        raise splits.SplitLeakError(
            f"conformal fit needs the split tag of EVERY row (an array of length N), got {split!r}"
        )
    tags = [t.decode() if isinstance(t, bytes) else str(t) for t in np.asarray(split).ravel()]
    if len(tags) != n_rows:
        raise splits.SplitLeakError(f"{len(tags)} split tags for {n_rows} rows")
    counts: dict[str, int] = {}
    for t in tags:
        if t != CALIB:
            counts[t] = counts.get(t, 0) + 1
    if counts:
        test = sorted(t for t in counts if t in splits.TEST_SPLITS)
        why = (
            f"test rows ({', '.join(test)}) may not be read before the prereg is approved, "
            "and never for calibration (D11)"
            if test
            else "train / val rows fitted or selected the model, so their scores are not "
            "exchangeable with new rows"
        )
        raise splits.SplitLeakError(
            f"conformal is fitted on split '{CALIB}' only; got "
            + ", ".join(f"{n} x {t!r}" for t, n in sorted(counts.items()))
            + f": {why}"
        )


def fit(
    p_active, active, split, alpha: float = PREREG_ALPHA, require_finite: bool = False
) -> Calibration:
    """Fit q_hat on calibration rows. ``split``: the split tag of every row; anything
    but ``calib`` raises. ``require_finite``: raise instead of returning a saturated
    (+inf) threshold when there are too few rows for ``alpha``."""
    p = np.asarray(p_active)
    require_calib(split, len(p))
    cal = conformal_quantile(nonconformity(p, active), alpha)
    if require_finite and cal.saturated:
        raise ValueError(
            f"{cal.n} calibration rows are too few for alpha={alpha}: the rank {cal.rank} "
            f"exceeds n (need n >= {min_calibration_rows(alpha)})"
        )
    return cal


def calibrate(
    model, data: dict, alpha: float = PREREG_ALPHA, require_finite: bool = False
) -> Calibration:
    """``fit`` on a ``contract.Selector`` and a table with ``X``, ``active`` and ``split``."""
    if "split" not in data:
        raise splits.SplitLeakError(
            "the calibration table has no 'split' column, so its rows cannot be checked"
        )
    return fit(
        model.predict(data["X"])["p_active"], data["active"], data["split"], alpha, require_finite
    )


def _q(q_hat) -> float:
    return float(q_hat.q_hat if isinstance(q_hat, Calibration) else q_hat)


def prediction_sets(p_active, q_hat) -> np.ndarray:
    """C = {k : p_k >= 1 - q_hat} as a boolean (N, K) array (``q_hat``: a float or a
    ``Calibration``)."""
    p = contract.require_numeric("p_active", p_active).astype(float)
    return (1.0 - p) <= _q(q_hat)


def covered(sets, active) -> np.ndarray:
    """Per row: is the true active set inside the prediction set?"""
    return ~((np.asarray(active) > 0.5) & ~np.asarray(sets, dtype=bool)).any(axis=1)


# --------------------------------------------------------------------------- compatibility
# Hard physical constraint (PLAN.md §4.6): two primitives that want the gripper in
# opposite states are incompatible. "any" = the primitive does not constrain the gripper.
# Same reading of the vocabulary as the toy (synergy/toy_decision.py; a test keeps the
# two tables equal).
GRIPPER_WANT = {
    "reach": "any",
    "grasp": "closed",
    "release": "open",
    "lift": "closed",
    "transport": "closed",
    "place": "any",
    "push": "any",
    "pull": "closed",
    "rotate": "any",
    "tilt": "closed",
    "press": "any",
}
assert tuple(GRIPPER_WANT) == VOCAB
UNSEEN_POLICIES = ("blend", "escalate")


def pair(a: str, b: str) -> tuple[str, str]:
    return tuple(sorted((a, b)))


def gripper_conflict(a: str, b: str) -> bool:
    return {GRIPPER_WANT[a], GRIPPER_WANT[b]} == {"open", "closed"}


@dataclass(frozen=True)
class CompatTable:
    """Pair status: ``"incompatible"`` (gripper conflict; nothing overrides it),
    ``"seen"`` (co-active in the training compounds) or ``"unseen"``.

    ``unseen`` is required: ``"blend"`` treats an unseen, physically possible pair as
    compatible (the only way a held-out compound is ever blended; the decision lists it
    in ``novel_pairs``), ``"escalate"`` trusts seen pairs only. Which one the study uses
    is open (notebooks 07-09 blend, notebook 10 escalates)."""

    seen: frozenset
    unseen: str

    def __post_init__(self):
        if self.unseen not in UNSEEN_POLICIES:
            raise ValueError(f"unseen must be one of {UNSEEN_POLICIES}, got {self.unseen!r}")
        seen = frozenset(pair(*p) for p in self.seen)
        unknown = sorted({k for p in seen for k in p} - set(VOCAB))
        if unknown:
            raise KeyError(f"not in the vocabulary: {unknown}")
        bad = sorted(p for p in seen if gripper_conflict(*p))
        if bad:
            raise ValueError(f"gripper-incompatible pair(s) cannot be 'seen': {bad}")
        object.__setattr__(self, "seen", seen)

    @classmethod
    def from_training(cls, active_sets, unseen: str) -> "CompatTable":
        """Learn the seen pairs from TRAINING active sets (tuples of names per step)."""
        return cls(seen=frozenset(splits.coactive_pairs(active_sets)), unseen=unseen)

    def status(self, a: str, b: str) -> str:
        if gripper_conflict(a, b):
            return "incompatible"
        return "seen" if pair(a, b) in self.seen else "unseen"

    def compatible(self, a: str, b: str) -> bool:
        st = self.status(a, b)
        return st == "seen" or (st == "unseen" and self.unseen == "blend")


# --------------------------------------------------------------------------- decision rule
RUN, BLEND, ESCALATE, NONE_FITS = "run", "blend", "escalate", "none_fits"
KINDS = (RUN, BLEND, ESCALATE, NONE_FITS)
ESCALATION_ORDER = ("teacher_vlm", "human")


@dataclass(frozen=True)
class Decision:
    kind: str
    primitives: tuple[str, ...] = ()
    weights: dict = field(default_factory=dict)
    reason: str = ""
    novel_pairs: tuple = ()
    escalate_to: tuple[str, ...] = ()


class NewPrimitiveQueue(list):
    """Where "none fits" cases are logged (the Phase 3 growth loop reads it)."""

    def log(self, context) -> None:
        self.append(context)


def set_names(conformal_set) -> tuple[str, ...]:
    """A conformal set as names in VOCAB order, from names or from a boolean / 0-1
    vector of length K."""
    items = list(conformal_set)
    if not items:
        return ()
    if isinstance(items[0], str):
        unknown = [k for k in items if k not in VOCAB]
        if unknown:
            raise KeyError(f"not in the vocabulary: {unknown}")
        return tuple(k for k in VOCAB if k in items)
    vec = np.asarray(items, dtype=float)
    if vec.shape != (len(VOCAB),):
        raise ValueError(f"a conformal set vector has {len(VOCAB)} entries, got {vec.shape}")
    return tuple(k for k, on in zip(VOCAB, vec) if on > 0.5)


def decide(
    conformal_set,
    compat: CompatTable,
    weights=None,
    queue: NewPrimitiveQueue | None = None,
    context=None,
) -> Decision:
    """The §3.3 rule on one conformal set. ``weights``: the weight head's output in
    VOCAB order, used when blending (1.0 each when absent). An empty set is logged to
    ``queue`` with ``context``."""
    names = set_names(conformal_set)
    if not names:
        if queue is not None:
            queue.log(context)
        return Decision(
            NONE_FITS,
            reason="empty conformal set: no primitive fits; logged to the new-primitive queue",
            escalate_to=ESCALATION_ORDER,
        )
    if len(names) == 1:
        return Decision(RUN, names, {names[0]: 1.0}, reason="singleton conformal set")
    pairs = list(itertools.combinations(names, 2))
    bad = [p for p in pairs if not compat.compatible(*p)]
    if bad:
        why = ", ".join(
            f"{a}+{b} ("
            + (
                f"gripper {GRIPPER_WANT[a]} vs {GRIPPER_WANT[b]}"
                if gripper_conflict(a, b)
                else "unseen in training"
            )
            + ")"
            for a, b in bad
        )
        return Decision(
            ESCALATE, names, reason=f"incompatible pair(s): {why}", escalate_to=ESCALATION_ORDER
        )
    w = None if weights is None else np.asarray(weights, dtype=float)
    if w is not None and w.shape != (len(VOCAB),):
        raise ValueError(f"weights must have {len(VOCAB)} entries (VOCAB order), got {w.shape}")
    blend = {k: (1.0 if w is None else float(w[VOCAB.index(k)])) for k in names}
    if any(not math.isfinite(v) or v < 0 for v in blend.values()):
        raise ValueError(f"fusion weights must be finite and >= 0, got {blend}")
    novel = tuple(p for p in pairs if compat.status(*p) == "unseen")
    return Decision(BLEND, names, blend, reason="all pairs compatible", novel_pairs=novel)


def decide_all(sets, compat: CompatTable, weights=None, queue=None) -> list[Decision]:
    """The rule on every row of a boolean (N, K) array of conformal sets."""
    return [
        decide(row, compat, None if weights is None else weights[i], queue, context={"row": i})
        for i, row in enumerate(np.asarray(sets, dtype=bool))
    ]


def kind_counts(decisions) -> dict:
    return {kind: sum(d.kind == kind for d in decisions) for kind in KINDS}
