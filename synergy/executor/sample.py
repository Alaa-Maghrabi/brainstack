"""Euler integration of the executor's flow into an action chunk (PLAN.md §4.5).

``euler_integrate`` is the one integrator: ``n_steps`` forward-Euler steps from noise at
tau = 0 to the chunk at tau = 1, ONE call of ``velocity_fn`` per step. ``fusion.py``
passes a fused velocity through the same function. The step count is config
(``ExecutorConfig.euler_steps``, PLAN.md: 5-10) and can be overridden per call.
"""

from __future__ import annotations

from typing import Callable

import torch

from synergy.executor.model import ExecutorNet


def euler_integrate(
    velocity_fn: Callable[[torch.Tensor, float], torch.Tensor], noise: torch.Tensor, n_steps: int
) -> torch.Tensor:
    """``a_{j+1} = a_j + velocity_fn(a_j, j / n_steps) / n_steps`` for j = 0..n_steps-1."""
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")
    a = noise
    h = 1.0 / n_steps
    for j in range(n_steps):
        a = a + h * velocity_fn(a, j * h)
    return a


def make_noise(net: ExecutorNet, n: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """(n, horizon, action_dim) standard normal noise on the net's device."""
    shape = (n, net.cfg.horizon, net.cfg.action_dim)
    return torch.randn(shape, generator=generator, device="cpu").to(net.action_scale.device)


def as_index(net: ExecutorNet, k, n: int) -> torch.Tensor:
    """A primitive name, ``None`` (null), an int or an (n,) index tensor -> (n,) long."""
    dev = net.action_scale.device
    if k is None or isinstance(k, str):
        return torch.full((n,), net.cfg.index(k), dtype=torch.long, device=dev)
    k = torch.as_tensor(k, dtype=torch.long, device=dev)
    return k.expand(n) if k.ndim == 0 else k


@torch.no_grad()
def sample(
    net: ExecutorNet,
    obs: torch.Tensor,
    k,
    theta: torch.Tensor | None = None,
    n_steps: int | None = None,
    noise: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """One primitive (or the null, ``k=None``) per row -> action chunks (N, H, A) in
    command units, gripper dims clamped to [0, 1]. ``obs`` (N, O); ``k`` a name, an
    index or (N,) indices; ``theta`` (N, T) or (T,)."""
    net.eval()
    dev = net.action_scale.device
    obs = torch.as_tensor(obs, dtype=torch.float32, device=dev)
    n = obs.shape[0]
    kk = as_index(net, k, n)
    th = (
        torch.zeros(n, net.cfg.theta_dim, device=dev)
        if theta is None
        else torch.as_tensor(theta, dtype=torch.float32, device=dev).expand(n, net.cfg.theta_dim)
    )
    a0 = make_noise(net, n, generator) if noise is None else noise
    steps = net.cfg.euler_steps if n_steps is None else n_steps

    def velocity(a: torch.Tensor, tau: float) -> torch.Tensor:
        return net(a, torch.full((n,), tau, device=dev), obs, kk, th)

    return net.denormalise_action(euler_integrate(velocity, a0, steps))
