"""The fusion operators of PLAN.md §4.5, and fixed weight schedules (PLAN.md §9.3).

    F1  convex mix               v = sum_i w_i v_i                   with sum_i w_i = 1
    F2  compositional guidance   v = v_null + sum_i w_i (v_i - v_null)   w_i >= 0, NOT normalised
    F3  action-space sum         a = sum_i w_i a_hat_i               a_hat_i = primitive i's mean action

``v_i = v_phi(a_tau, tau | o, k_i, theta_i)`` and ``v_null`` is the same network under
the null condition. F1 and F2 fuse velocities inside the Euler steps; F3 integrates each
primitive alone and sums the finished mean actions (it is not a generative fusion).

ONE NETWORK CALL PER EULER STEP (DECISIONS.md D18): the active primitives, plus the null
for F2, are rows of one batch, so a chunk costs ``euler_steps`` calls whatever the
operator and however many primitives are active. Rows per call: ``model.rows_per_call``.

This module implements the three operators. It does not choose between them: that is
done later, on val, on training compounds only (never pour or wipe; D18).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from synergy.executor.model import OPERATORS, ExecutorNet
from synergy.executor.sample import euler_integrate, make_noise

SUM_TOL = 1e-5
MEAN_SAMPLES = 16  # F3: noise draws averaged into each primitive's mean action


# --------------------------------------------------------------------------- the operators
def _weights(w, v: torch.Tensor) -> torch.Tensor:
    """(P,) or (B, P) weights -> (B, P, 1, 1) on v's device, checked >= 0."""
    w = torch.as_tensor(w, dtype=v.dtype, device=v.device)
    if w.ndim == 1:
        w = w.expand(v.shape[0], -1)
    if w.shape != v.shape[:2]:
        raise ValueError(
            f"weights {tuple(w.shape)} do not match (batch, primitives) = {tuple(v.shape[:2])}"
        )
    if bool((w < 0).any()):
        raise ValueError(f"weights must be >= 0, got min {float(w.min())}")
    return w.reshape(*w.shape, *([1] * (v.ndim - 2)))


def f1(v: torch.Tensor, w) -> torch.Tensor:
    """F1: ``sum_i w_i v_i``. ``v`` (B, P, ...); the weights must already sum to 1 per
    row (``convex`` normalises a positive vector); anything else is refused."""
    ww = _weights(w, v)
    total = ww.reshape(v.shape[0], -1).sum(1)
    if bool(((total - 1.0).abs() > SUM_TOL).any()):
        raise ValueError(
            f"F1 needs weights that sum to 1, got sums {total.tolist()} (see fusion.convex)"
        )
    return (ww * v).sum(1)


def f2(v: torch.Tensor, v_null: torch.Tensor, w) -> torch.Tensor:
    """F2: ``v_null + sum_i w_i (v_i - v_null)``. ``v`` (B, P, ...), ``v_null`` (B, ...).
    Weights are >= 0 and are NOT normalised."""
    return v_null + (_weights(w, v) * (v - v_null.unsqueeze(1))).sum(1)


def f3(mean_actions: torch.Tensor, w) -> torch.Tensor:
    """F3: ``sum_i w_i a_hat_i``. ``mean_actions`` (B, P, ...), each primitive's mean
    action. Weights are >= 0 and are not normalised."""
    return (_weights(w, mean_actions) * mean_actions).sum(1)


def convex(w) -> torch.Tensor:
    """Positive weights divided by their sum (last dim), for F1."""
    w = torch.as_tensor(w, dtype=torch.float32)
    total = w.sum(-1, keepdim=True)
    if bool((w < 0).any()) or bool((total <= 0).any()):
        raise ValueError("convex weights need w_i >= 0 and a positive sum")
    return w / total


# --------------------------------------------------------------------------- fused sampling
@dataclass
class Fused:
    action: torch.Tensor  # (B, H, A) command units, gripper dims clamped to [0, 1]
    operator: str
    network_calls: int  # calls spent on this chunk
    rows_per_call: int


@torch.no_grad()
def fuse(
    net: ExecutorNet,
    op: str,
    obs: torch.Tensor,
    ks: Sequence,
    thetas: torch.Tensor,
    weights,
    n_steps: int | None = None,
    noise: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    mean_samples: int = MEAN_SAMPLES,
) -> Fused:
    """One fused action chunk per observation.

    ``obs`` (B, O). ``ks``: the P active primitives (names or indices), the same for
    every row. ``thetas`` (P, T) or (B, P, T). ``weights`` (P,) or (B, P): summing to 1
    for F1, >= 0 for F2 and F3. ``noise`` (B, H, A) for F1 / F2 and (B, mean_samples,
    H, A) for F3, drawn from ``generator`` when not given. F3 averages each primitive's
    chunk over ``mean_samples`` noise draws (shared by the primitives) to get its mean
    action."""
    if op not in OPERATORS:
        raise ValueError(f"op must be one of {OPERATORS}, got {op!r}")
    net.eval()
    cfg = net.cfg
    dev = net.action_scale.device
    obs = torch.as_tensor(obs, dtype=torch.float32, device=dev)
    b, p = obs.shape[0], len(ks)
    if p < 1:
        raise ValueError(
            "fuse needs at least one active primitive (use sample(..., k=None) for the null)"
        )
    k_idx = torch.tensor(
        [cfg.index(k) if (k is None or isinstance(k, str)) else int(k) for k in ks], device=dev
    )
    if bool((k_idx == cfg.null_index).any()):
        raise ValueError("the null is not an active primitive")
    th = torch.as_tensor(thetas, dtype=torch.float32, device=dev)
    th = th.expand(b, p, cfg.theta_dim) if th.ndim == 2 else th
    steps = cfg.euler_steps if n_steps is None else n_steps
    calls0 = net.n_calls
    shape = (cfg.horizon, cfg.action_dim)

    if op == "F3":
        s = mean_samples if noise is None else noise.shape[1]  # given noise sets the draw count
        a0 = make_noise(net, b * s, generator).reshape(b, s, *shape) if noise is None else noise
        rows = b * s * p
        obs_r = obs.reshape(b, 1, 1, -1).expand(b, s, p, cfg.obs_dim).reshape(rows, cfg.obs_dim)
        k_r = k_idx.reshape(1, 1, p).expand(b, s, p).reshape(rows)
        th_r = th.reshape(b, 1, p, -1).expand(b, s, p, cfg.theta_dim).reshape(rows, cfg.theta_dim)
        start = a0.reshape(b, s, 1, *shape).expand(b, s, p, *shape).reshape(rows, *shape)
        done = euler_integrate(
            lambda a, tau: net(a, torch.full((rows,), tau, device=dev), obs_r, k_r, th_r),
            start,
            steps,
        )
        mean_actions = done.reshape(b, s, p, *shape).mean(1)
        return Fused(
            net.denormalise_action(f3(mean_actions, weights)), op, net.n_calls - calls0, rows
        )

    a0 = make_noise(net, b, generator) if noise is None else noise
    m = p + (1 if op == "F2" else 0)  # F2 adds the null row
    rows = b * m
    k_r = (
        torch.cat([k_idx, k_idx.new_full((m - p,), cfg.null_index)])
        .reshape(1, m)
        .expand(b, m)
        .reshape(rows)
    )
    th_r = torch.cat([th, th.new_zeros(b, m - p, cfg.theta_dim)], dim=1).reshape(
        rows, cfg.theta_dim
    )
    obs_r = obs.reshape(b, 1, -1).expand(b, m, cfg.obs_dim).reshape(rows, cfg.obs_dim)
    if op == "F1":
        f1(
            torch.zeros(b, p, 1, 1, device=dev), weights
        )  # refuse bad weights before any network call

    def velocity(a: torch.Tensor, tau: float) -> torch.Tensor:
        v = net(
            a.reshape(b, 1, *shape).expand(b, m, *shape).reshape(rows, *shape),
            torch.full((rows,), tau, device=dev),
            obs_r,
            k_r,
            th_r,
        ).reshape(b, m, *shape)
        return f1(v, weights) if op == "F1" else f2(v[:, :p], v[:, p], weights)

    return Fused(
        net.denormalise_action(euler_integrate(velocity, a0, steps)), op, net.n_calls - calls0, rows
    )


# --------------------------------------------------------------------------- weight schedules
@dataclass(frozen=True)
class WeightSchedule:
    """Fixed weights per chunk index (Pilot B: the decision model is not in the loop).

    ``knots`` are increasing chunk indices starting at 0, ``values[i]`` the weights (one
    per name) from ``knots[i]``. ``interp="hold"`` keeps them until the next knot;
    ``"linear"`` interpolates between knots. After the last knot the last values hold."""

    names: tuple[str, ...]
    knots: tuple[int, ...]
    values: tuple[tuple[float, ...], ...]
    interp: str = "hold"

    def __post_init__(self):
        if self.interp not in ("hold", "linear"):
            raise ValueError(f"interp must be 'hold' or 'linear', got {self.interp!r}")
        if (
            not self.knots
            or self.knots[0] != 0
            or any(b <= a for a, b in zip(self.knots, self.knots[1:]))
        ):
            raise ValueError(f"knots must start at 0 and increase, got {self.knots}")
        if len(self.values) != len(self.knots) or any(
            len(v) != len(self.names) for v in self.values
        ):
            raise ValueError("values needs one weight per name at every knot")
        if any(w < 0 for v in self.values for w in v):
            raise ValueError("weights must be >= 0")

    def at(self, chunk: int) -> tuple[float, ...]:
        if chunk < 0:
            raise ValueError(f"chunk must be >= 0, got {chunk}")
        i = max(j for j, kn in enumerate(self.knots) if kn <= chunk)
        if self.interp == "hold" or i == len(self.knots) - 1:
            return tuple(float(w) for w in self.values[i])
        f = (chunk - self.knots[i]) / (self.knots[i + 1] - self.knots[i])
        return tuple(float((1 - f) * a + f * b) for a, b in zip(self.values[i], self.values[i + 1]))

    def active(self, chunk: int) -> tuple[tuple[str, ...], tuple[float, ...]]:
        """The names with a non-zero weight at ``chunk`` and those weights: what goes
        to ``fuse`` (a zero-weight primitive costs no batch row)."""
        pairs = [(n, w) for n, w in zip(self.names, self.at(chunk)) if w > 0]
        return tuple(n for n, _ in pairs), tuple(w for _, w in pairs)

    def as_params(self) -> dict:
        return {
            "schedule.names": ",".join(self.names),
            "schedule.knots": ",".join(map(str, self.knots)),
            "schedule.values": ";".join(",".join(f"{w:g}" for w in v) for v in self.values),
            "schedule.interp": self.interp,
        }


def constant(names: Sequence[str], weights: Sequence[float]) -> WeightSchedule:
    """The same weights on every chunk (the fusion arms)."""
    return WeightSchedule(tuple(names), (0,), (tuple(float(w) for w in weights),))


def sequence(names: Sequence[str], switch_chunks: Sequence[int]) -> WeightSchedule:
    """One primitive at a time, in order, switching at ``switch_chunks`` (the
    sequencing arm: transport then tilt; press then push)."""
    names = tuple(names)
    if len(switch_chunks) != len(names) - 1:
        raise ValueError("sequence needs one switch chunk per boundary between primitives")
    values = tuple(
        tuple(1.0 if j == i else 0.0 for j in range(len(names))) for i in range(len(names))
    )
    return WeightSchedule(names, (0, *switch_chunks), values)


def single(names: Sequence[str], name: str) -> WeightSchedule:
    """One primitive alone for the whole episode (the "each primitive alone" arms)."""
    names = tuple(names)
    if name not in names:
        raise KeyError(f"{name!r} is not one of {names}")
    return constant(names, [1.0 if n == name else 0.0 for n in names])
