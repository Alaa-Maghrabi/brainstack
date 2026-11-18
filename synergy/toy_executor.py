"""Toy executor: a conditional flow field on end-effector deltas, and the fusion operators.

A STAND-IN for the Pilot B executor (PLAN.md §4.5), small enough to have an exact
answer. It exists so notebook 07 can test the fusion contract before the real executor
is trained; it is not a policy and nothing here touches a simulator.

THE TOY. An action is a D-dimensional end-effector delta (D = 2 or 3). Each toy
primitive CONTROLS some axes: ``transport`` x and y, ``lift`` z, ``recentre`` (the corrective one) y and z, so it
shares y with transport. Its parameter ``theta`` is the commanded delta on those axes. A "teacher" action
for (k, theta) is

    controlled axes:   theta + N(0, sigma^2)
    the other axes:    N(0, off_std^2)    off_std = sigma        ("pinned": the teacher
                                                                  holds them at zero)
                                          off_std = theta_scale  ("free": the teacher
                                                                  does not care; they
                                                                  vary as much as any
                                                                  commanded delta)

FLOW MATCHING on the straight path a_tau = (1 - tau) a_0 + tau a_1, a_0 ~ N(0, I). For
Gaussian targets the optimal velocity field is known in closed form (``ExactField``);
the null field of CONDITION DROPOUT is the same thing for the mixture of every
(k, theta) in the training data, because a dropped sample keeps its action and loses
its condition. ``fit_field`` learns both from samples by least squares with the
condition dropped on a fraction of them, and is checked against the exact field.

FUSION (``fused_velocity`` / ``integrate``), inside the Euler steps:
    F1  v = sum_i w_i v_i / sum_i w_i                      convex mix
    F2  v = v_null + sum_i w_i (v_i - v_null)              compositional guidance
    F3  a = sum_i w_i mean(a_i)                            action-space sum (no joint flow)
A CORRECTION is one more term in the same sum; ``integrate`` takes the terms per Euler
step, so a term can enter mid-integration, and ``rollout`` adds it mid-episode.

Pure numpy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

OPERATORS = ("F1", "F2", "F3")
NULLS = ("dropout", "idle")
DEFAULT_PRIMITIVES = (("transport", (0, 1)), ("lift", (2,)), ("recentre", (1, 2)))


@dataclass(frozen=True)
class ToySpec:
    dim: int = 3
    primitives: tuple = DEFAULT_PRIMITIVES     # (name, controlled axes)
    sigma: float = 0.10                        # teacher spread on a controlled axis
    theta_scale: float = 0.5                   # std of the commanded deltas in the data
    off_axis: str = "free"                     # "free" | "pinned"

    def __post_init__(self):
        if self.off_axis not in ("free", "pinned"):
            raise ValueError(f"off_axis must be 'free' or 'pinned', got {self.off_axis!r}")
        for name, axes in self.primitives:
            if not axes or min(axes) < 0 or max(axes) >= self.dim:
                raise ValueError(f"primitive {name!r} controls axes {axes} outside 0..{self.dim - 1}")

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(n for n, _ in self.primitives)

    def axes(self, k: str) -> tuple[int, ...]:
        for n, a in self.primitives:
            if n == k:
                return tuple(a)
        raise KeyError(f"unknown toy primitive {k!r}; one of {self.names}")

    def mask(self, k: str) -> np.ndarray:
        m = np.zeros(self.dim)
        m[list(self.axes(k))] = 1.0
        return m

    @property
    def off_std(self) -> float:
        return self.theta_scale if self.off_axis == "free" else self.sigma

    def mean(self, k: str, theta) -> np.ndarray:
        """Mean teacher action: theta on the controlled axes, zero elsewhere. ``theta``
        is a full D-vector (entries on uncontrolled axes are ignored)."""
        return np.asarray(theta, float) * self.mask(k)

    def std(self, k: str) -> np.ndarray:
        m = self.mask(k)
        return m * self.sigma + (1.0 - m) * self.off_std


def sample_teacher(spec: ToySpec, n: int, rng: np.random.Generator):
    """``n`` teacher samples: primitive index, theta (masked to its axes), action."""
    k = rng.integers(len(spec.names), size=n)
    masks = np.stack([spec.mask(name) for name in spec.names])[k]
    stds = np.stack([spec.std(name) for name in spec.names])[k]
    theta = rng.normal(0.0, spec.theta_scale, size=(n, spec.dim)) * masks
    action = theta + rng.standard_normal((n, spec.dim)) * stds
    return k, theta, action


# --------------------------------------------------------------------------- exact field
def _coef(tau: float, std: np.ndarray) -> np.ndarray:
    """d/dtau of the flow towards N(m, std^2) is  m + coef * (a - tau m)."""
    return (tau * std**2 - (1.0 - tau)) / ((1.0 - tau) ** 2 + tau**2 * std**2)


def _mixture_velocity(a: np.ndarray, tau: float, means: np.ndarray, stds: np.ndarray) -> np.ndarray:
    """Optimal flow-matching velocity towards an equal-weight mixture of diagonal
    Gaussians. ``means``, ``stds``: (M, D). Posterior-weighted per-component velocities."""
    var = (1.0 - tau) ** 2 + tau**2 * stds**2                       # (M, D)
    diff = a[:, None, :] - tau * means[None]                        # (N, M, D)
    logr = -0.5 * (diff**2 / var[None] + np.log(var)[None]).sum(-1)
    logr -= logr.max(1, keepdims=True)
    r = np.exp(logr)
    r /= r.sum(1, keepdims=True)
    comp = means[None] + _coef(tau, stds)[None] * diff              # (N, M, D)
    return (r[:, :, None] * comp).sum(1)


class ExactField:
    """The optimal field of the toy, in closed form.

    ``null="dropout"``: the null field condition dropout converges to, i.e. the field of
    the marginal over all (k, theta), as a mixture of ``n_components`` draws from the
    training distribution. ``null="idle"``: a "doing nothing" null, the field towards
    N(0, sigma^2 I), which is what the null head learns when it is trained on idle
    (zero-delta) actions instead of on condition-dropped teacher actions."""

    def __init__(self, spec: ToySpec, null: str = "dropout", n_components: int = 512, seed: int = 0):
        if null not in NULLS:
            raise ValueError(f"null must be one of {NULLS}, got {null!r}")
        self.spec, self.null, self.action_dim = spec, null, spec.dim
        rng = np.random.default_rng(seed)
        k, theta, _ = sample_teacher(spec, n_components, rng)
        self._null_means = theta
        self._null_stds = np.stack([spec.std(name) for name in spec.names])[k]

    def velocity(self, a, tau, k, theta=None, obs=None) -> np.ndarray:
        a = np.atleast_2d(np.asarray(a, float))
        if k is None:
            if self.null == "idle":
                return _coef(tau, np.full(self.action_dim, self.spec.sigma)) * a
            return _mixture_velocity(a, tau, self._null_means, self._null_stds)
        m = self.spec.mean(k, theta)
        return m + _coef(tau, self.spec.std(k)) * (a - tau * m)


# --------------------------------------------------------------------------- learned field
def _hat(tau: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Piecewise-linear basis in flow time (rows sum to 1)."""
    step = knots[1] - knots[0]
    return np.clip(1.0 - np.abs(tau[:, None] - knots[None]) / step, 0.0, None)


class LearnedField:
    """One regression "network" with a condition input: shared features of (a, tau,
    theta), one output head per condition, the null condition included. Fitted by
    ``fit_field``. Features: [1, a, theta] x a piecewise-linear basis in tau (the
    conditional fields are affine in a and theta at fixed tau), plus random Fourier
    features of (a, tau) for what is not (the null field of a multi-modal marginal)."""

    def __init__(self, spec: ToySpec, n_knots: int, n_rff: int, rff_scale: float, seed: int):
        self.spec, self.action_dim = spec, spec.dim
        self.knots = np.linspace(0.0, 1.0, n_knots)
        rng = np.random.default_rng(seed)
        self._omega = rng.standard_normal((spec.dim + 1, n_rff)) / rff_scale
        self._phase = rng.uniform(0.0, 2.0 * np.pi, n_rff)
        self.heads: dict[str | None, np.ndarray] = {}
        self.n_train: dict[str | None, int] = {}

    def features(self, a: np.ndarray, tau: np.ndarray, theta: np.ndarray) -> np.ndarray:
        n = len(a)
        lin = np.concatenate([np.ones((n, 1)), a, theta], axis=1)
        h = _hat(tau, self.knots)
        poly = (lin[:, :, None] * h[:, None, :]).reshape(n, -1)
        rff = np.cos(np.concatenate([a, tau[:, None]], axis=1) @ self._omega + self._phase)
        return np.concatenate([poly, rff * np.sqrt(2.0 / rff.shape[1])], axis=1)

    def velocity(self, a, tau, k, theta=None, obs=None) -> np.ndarray:
        a = np.atleast_2d(np.asarray(a, float))
        n = len(a)
        th = np.zeros((n, self.action_dim)) if k is None else np.broadcast_to(self.spec.mean(k, theta), a.shape)
        # the heads predict the final action E[a_1 | a_tau]; the velocity follows from it
        a1 = self.features(a, np.full(n, float(tau)), th) @ self.heads[k]
        return (a1 - a) / (1.0 - float(tau))


def fit_field(spec: ToySpec, n_samples: int = 80000, p_drop: float = 0.2, seed: int = 0, null: str = "dropout",
              n_knots: int = 41, n_rff: int = 256, rff_scale: float = 0.6, ridge: float = 1e-4) -> LearnedField:
    """Flow matching with condition dropout, by ridge regression.

    Each sample: a teacher action a_1 for (k, theta), noise a_0, a flow time tau, the
    regression target a_1 - a_0 at a_tau. With probability ``p_drop`` the condition is
    replaced by null (k and theta removed), and the sample trains the null head
    instead; nothing else distinguishes a null sample (``null="dropout"``, PLAN.md
    §4.5). With ``null="idle"`` those samples' ACTIONS are also replaced by idle ones,
    N(0, sigma^2): the null head then learns "do nothing" instead of "the average
    primitive"."""
    if null not in NULLS:
        raise ValueError(f"null must be one of {NULLS}, got {null!r}")
    if not 0.0 < p_drop < 1.0:
        raise ValueError(f"p_drop must be in (0, 1), got {p_drop}")
    rng = np.random.default_rng(seed)
    k, theta, a1 = sample_teacher(spec, n_samples, rng)
    dropped = rng.random(n_samples) < p_drop
    if null == "idle":
        a1 = np.where(dropped[:, None], rng.standard_normal(a1.shape) * spec.sigma, a1)
    a0 = rng.standard_normal(a1.shape)
    tau = rng.uniform(0.0, 1.0, n_samples)
    a_tau = (1.0 - tau[:, None]) * a0 + tau[:, None] * a1
    # Regression target: the final action a_1 ("x-prediction"). The velocity is then
    # (E[a_1 | a_tau] - a_tau) / (1 - tau), the same field as regressing a_1 - a_0, but
    # the target stays bounded as tau -> 1 where the velocity's coefficients blow up.
    target = a1
    theta_in = np.where(dropped[:, None], 0.0, theta)
    model = LearnedField(spec, n_knots, n_rff, rff_scale, seed)
    model.null = null
    feats = model.features(a_tau, tau, theta_in)
    eye = ridge * np.eye(feats.shape[1])
    conditions: list[tuple[str | None, np.ndarray]] = [(None, dropped)]
    conditions += [(name, (~dropped) & (k == i)) for i, name in enumerate(spec.names)]
    for cond, rows in conditions:
        f = feats[rows]
        model.heads[cond] = np.linalg.solve(f.T @ f + eye * len(f), f.T @ target[rows])
        model.n_train[cond] = int(rows.sum())
    return model


# --------------------------------------------------------------------------- fusion
@dataclass(frozen=True)
class Term:
    """One primitive in the sum: name, parameters, weight."""
    k: str
    theta: Any
    w: float = 1.0


def fused_velocity(fld, op: str, a: np.ndarray, tau: float, terms: Sequence[Term], obs=None) -> np.ndarray:
    """F1 or F2 velocity at (a, tau) for the active terms. No term = the null field."""
    if op not in ("F1", "F2"):
        raise ValueError(f"fused_velocity implements F1 and F2 (F3 fuses actions), got {op!r}")
    for t in terms:
        if t.w < 0:
            raise ValueError(f"weights must be >= 0, got {t.w} for {t.k}")
    if not terms:
        return fld.velocity(a, tau, None, None, obs)
    vs = [fld.velocity(a, tau, t.k, t.theta, obs) for t in terms]
    if op == "F1":
        total = sum(t.w for t in terms)
        if total <= 0:
            raise ValueError("F1 needs a positive total weight")
        return sum(t.w * v for t, v in zip(terms, vs)) / total
    v0 = fld.velocity(a, tau, None, None, obs)
    return v0 + sum(t.w * (v - v0) for t, v in zip(terms, vs))


def integrate(fld, op: str, terms, n_steps: int, noise: np.ndarray, obs=None) -> np.ndarray:
    """``n_steps`` Euler steps from ``noise`` (N, D) to actions (N, D).

    ``terms`` is a list of ``Term``, or a function ``step -> list`` so the active set
    can change between Euler steps of ONE integration (a correction entering mid-flow).
    F3 integrates each primitive alone from the same noise and returns the weighted sum
    of their MEAN actions (one row repeated: F3 is not a generative fusion)."""
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    at = terms if callable(terms) else (lambda _step: terms)
    a = np.array(noise, float, copy=True)
    if op == "F3":
        if callable(terms):
            raise ValueError("F3 fuses finished actions; its terms cannot change between Euler steps")
        out = np.zeros(a.shape[1])
        for t in terms:
            out += t.w * integrate(fld, "F2", [Term(t.k, t.theta, 1.0)], n_steps, noise, obs).mean(0)
        return np.broadcast_to(out, a.shape).copy()
    h = 1.0 / n_steps
    for j in range(n_steps):
        a = a + h * fused_velocity(fld, op, a, j * h, at(j), obs)
    return a


def achieved_fraction(fused: np.ndarray, solo: np.ndarray, axes) -> float:
    """How much of a primitive's own action survives fusion: the projection of the
    fused mean action on the primitive's solo mean action, over the axes it controls.
    1 = undiluted, 0.5 = halved."""
    idx = list(axes)
    f, s = np.asarray(fused, float)[..., idx], np.asarray(solo, float)[..., idx]
    f, s = (f.mean(0) if f.ndim == 2 else f), (s.mean(0) if s.ndim == 2 else s)
    return float(f @ s / (s @ s))


# --------------------------------------------------------------------------- property checks
@dataclass
class FusionProbe:
    """What a fusion check needs to know about a field: two primitives that act on
    different action axes, and a corrective primitive (toy and real executor alike)."""
    a: Term
    axes_a: tuple[int, ...]
    b: Term
    axes_b: tuple[int, ...]
    corrective: Term
    axes_c: tuple[int, ...]
    obs: Any = None
    note: str = ""


def toy_probe(spec: ToySpec) -> FusionProbe:
    d = spec.dim
    th_a, th_b, th_c = np.zeros(d), np.zeros(d), np.zeros(d)
    th_a[0], th_a[1] = 0.5, -0.4
    th_b[2] = 0.6
    th_c[1] = 0.3
    return FusionProbe(a=Term("transport", th_a), axes_a=spec.axes("transport"),
                       b=Term("lift", th_b), axes_b=spec.axes("lift"),
                       corrective=Term("recentre", th_c), axes_c=(1,), note="toy executor")


def check_fusion_properties(fld, probe: FusionProbe, n_steps: int = 10, n_samples: int = 512, seed: int = 0,
                            midflow: bool = True) -> dict:
    """The fusion properties notebook 07 asserts, measured on any ``VelocityField``.

    Returns the fraction of each primitive's solo action that survives F1 (weights
    1/2, 1/2), F2 (weights 1, 1) and F3 (weights 1, 1); how far the null velocity is
    from each conditional one (0 would mean the condition is ignored); and, with
    ``midflow``, the effect of a corrective term that enters at Euler step j of one
    integration."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((n_samples, fld.action_dim))
    solo_a = integrate(fld, "F2", [probe.a], n_steps, noise, probe.obs)
    solo_b = integrate(fld, "F2", [probe.b], n_steps, noise, probe.obs)
    half = [Term(probe.a.k, probe.a.theta, 0.5), Term(probe.b.k, probe.b.theta, 0.5)]
    one = [Term(probe.a.k, probe.a.theta, 1.0), Term(probe.b.k, probe.b.theta, 1.0)]
    out: dict = {"n_steps": n_steps, "n_samples": n_samples}
    for op, terms in (("F1", half), ("F2", one), ("F3", one)):
        fused = integrate(fld, op, terms, n_steps, noise, probe.obs)
        out[op] = {"a": achieved_fraction(fused, solo_a, probe.axes_a),
                   "b": achieved_fraction(fused, solo_b, probe.axes_b),
                   "spread": float(fused.std(0).max()), "mean_action": fused.mean(0)}
    v0 = fld.velocity(noise, 0.5, None, None, probe.obs)
    out["null_gap"] = {t.k: float(np.abs(fld.velocity(noise, 0.5, t.k, t.theta, probe.obs) - v0).mean())
                       for t in (probe.a, probe.b)}
    if not midflow:
        return out
    # a corrective term entering at Euler step j of the same integration (no restart)
    c_axis = list(probe.axes_c)
    shifts = []
    for j in range(n_steps + 1):
        fused = integrate(fld, "F2", lambda s, j=j: one + ([probe.corrective] if s >= j else []),
                          n_steps, noise, probe.obs)
        shifts.append(float(fused.mean(0)[c_axis].sum()))
    base = shifts[-1]                                   # j = n_steps: the term never enters
    out["midflow_shift"] = [s - base for s in shifts]   # along the corrective's axes
    return out


# --------------------------------------------------------------------------- closed loop
@dataclass
class Rollout:
    positions: np.ndarray            # (C + 1, D)
    actions: np.ndarray              # (C, D)
    n_terms: list = field(default_factory=list)
    knock_chunk: int | None = None

    def progress(self, axis: int) -> np.ndarray:
        return self.actions[:, axis]


def rollout(fld, op: str, schedule: Callable[[int, np.ndarray], list], n_chunks: int, n_steps: int = 10,
            seed: int = 0, knock: tuple[int, Sequence[float]] | None = None, n_samples: int = 64) -> Rollout:
    """A point end-effector driven chunk by chunk. Each chunk: ``schedule(chunk,
    position)`` gives the active terms, the fused field is integrated, the MEAN action
    over ``n_samples`` noise draws is applied (position += action). ``knock = (chunk,
    delta)`` displaces the end-effector after that chunk, the induced failure."""
    rng = np.random.default_rng(seed)
    p = np.zeros(fld.action_dim)
    pos, acts, counts = [p.copy()], [], []
    for c in range(n_chunks):
        terms = schedule(c, p.copy())
        if terms:
            a = integrate(fld, op, terms, n_steps, rng.standard_normal((n_samples, fld.action_dim))).mean(0)
        else:
            a = np.zeros(fld.action_dim)        # nothing active: the arm holds still
        p = p + a
        if knock is not None and c == knock[0]:
            p = p + np.asarray(knock[1], float)
        pos.append(p.copy())
        acts.append(a)
        counts.append(len(terms))
    return Rollout(np.asarray(pos), np.asarray(acts), counts, knock[0] if knock else None)


def reach_schedule(goal: Sequence[float], step: float = 0.2, mode: str = "superpose",
                   w_c: float = 1.0, tol: float = 0.02, lateral: Sequence[int] = (1, 2),
                   primitive: str = "transport", corrective: str = "recentre"):
    """Nominal task: move along axis 0 to ``goal[0]`` with ``primitive``, ``step`` per
    chunk. When the end-effector is off the line on the ``lateral`` axes by more than
    ``tol``, a ``corrective`` term commands the lateral error back to zero.

    ``mode="superpose"``: the corrective term is ADDED to the nominal one (the
    architecture's correction, H4). ``mode="stop"``: the nominal term is suspended
    while the corrective one runs (stop-and-correct, the baseline)."""
    if mode not in ("superpose", "stop"):
        raise ValueError(f"mode must be 'superpose' or 'stop', got {mode!r}")
    goal = np.asarray(goal, float)
    lat = list(lateral)

    def schedule(_chunk: int, p: np.ndarray) -> list:
        terms = []
        err = np.zeros_like(p)
        err[lat] = goal[lat] - p[lat]
        correcting = np.abs(err).max() > tol
        remaining = goal[0] - p[0]
        if abs(remaining) > tol and not (correcting and mode == "stop"):
            th = np.zeros_like(p)
            th[0] = np.clip(remaining, -step, step)
            terms.append(Term(primitive, th, 1.0))
        if correcting:
            terms.append(Term(corrective, np.clip(err, -step, step), w_c))
        return terms

    return schedule


def as_real():
    """The toy behind the REAL MODULE entry-point shape (``contract.load_real``), for
    the unit test of that code path."""
    spec = ToySpec()
    return ExactField(spec), toy_probe(spec)


REGIMES = (("pinned", "dropout"), ("pinned", "idle"), ("free", "dropout"), ("free", "idle"))


def fusion_regimes(n_steps: int = 10, n_samples: int = 2048, seed: int = 0, sigma: float = 0.10,
                   theta_scale: float = 0.5) -> list:
    """``check_fusion_properties`` on the exact field of every (teacher off-axis
    behaviour, null) combination: one dict per regime with the surviving fractions
    ``(a, b)`` per operator. The table notebook 07 is built around."""
    rows = []
    for off_axis, null in REGIMES:
        spec = ToySpec(sigma=sigma, theta_scale=theta_scale, off_axis=off_axis)
        r = check_fusion_properties(ExactField(spec, null=null, seed=seed), toy_probe(spec), n_steps, n_samples, seed,
                                    midflow=False)
        rows.append({"off_axis": off_axis, "null": null, "n_steps": n_steps,
                     **{op: (r[op]["a"], r[op]["b"]) for op in OPERATORS},
                     "F2_spread": r["F2"]["spread"]})
    return rows
