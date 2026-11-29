"""DAgger distillation of the per-primitive teachers into the executor (PLAN.md §4.5).

Teachers label the states the executor itself visits. The loop talks to the simulator
through four callables, so the toy of the offline tests and the Isaac Lab envs of Pilot A
plug into the same code (batched over ``n`` parallel envs, torch tensors or numpy arrays):

    reset(n, generator)       -> obs (n, obs_dim)        start n episodes
    step(action)              -> obs (n, obs_dim)        action (n, action_dim): ONE control step
    sample_task(n, generator) -> (k, theta)              k (n,) primitive indices (ExecutorConfig.primitives
                                                         order), theta (n, theta_dim) packed parameters
    teacher(obs, k, theta)    -> chunk (n, horizon, action_dim)   the teacher's next ``horizon`` commands
                                                         from ``obs``, in command units (PLAN.md §4.2)

Every episode runs ONE primitive per env (the teachers are per primitive; compounds are
never distilled, they come from fusion). Iteration i executes the teacher's chunk with
probability ``beta_i = beta0 * beta_decay**i`` per env and chunk, and the executor's own
chunk otherwise; every visited observation is labelled with the teacher's chunk and added
to the aggregate dataset, which the executor is then trained on. Iteration 0 with
``beta0 = 1`` is plain behaviour cloning of teacher rollouts.

Data handed to this loop must come from train (and val for selection) only; the loop
itself never reads a split.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Callable

import torch

from synergy.executor.model import ExecutorNet, flow_matching_loss
from synergy.executor.sample import sample


@dataclass(frozen=True)
class DaggerConfig:
    iterations: int = 4
    n_envs: int = 64
    chunks_per_episode: int = 6
    execute_steps: int | None = (
        None  # steps of each chunk run before re-planning (None = the whole chunk)
    )
    beta0: float = 1.0  # probability of executing the teacher at iteration 0
    beta_decay: float = 0.5
    train_steps: int = 500  # optimiser steps per iteration
    batch_size: int = 256
    lr: float = 1e-3
    seed: int = 0

    def __post_init__(self):
        for name in ("iterations", "n_envs", "chunks_per_episode", "train_steps", "batch_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
        if not 0.0 <= self.beta0 <= 1.0 or not 0.0 <= self.beta_decay <= 1.0:
            raise ValueError("beta0 and beta_decay must be in [0, 1]")
        if self.execute_steps is not None and self.execute_steps < 1:
            raise ValueError("execute_steps must be >= 1")

    def beta(self, iteration: int) -> float:
        return self.beta0 * self.beta_decay**iteration

    def as_params(self) -> dict[str, Any]:
        return {f"dagger.{f.name}": getattr(self, f.name) for f in fields(self)}


@dataclass
class Dataset:
    """The aggregate: observation, primitive, parameters, teacher chunk per row."""

    obs: list = field(default_factory=list)
    k: list = field(default_factory=list)
    theta: list = field(default_factory=list)
    action: list = field(default_factory=list)

    def add(self, obs, k, theta, action) -> None:
        self.obs.append(obs.detach().cpu().float())
        self.k.append(k.detach().cpu().long())
        self.theta.append(theta.detach().cpu().float())
        self.action.append(action.detach().cpu().float())

    def __len__(self) -> int:
        return sum(len(x) for x in self.obs)

    def tensors(self):
        return torch.cat(self.obs), torch.cat(self.k), torch.cat(self.theta), torch.cat(self.action)


@dataclass
class DaggerResult:
    dataset: Dataset
    betas: list[float]
    rows: list[int]  # aggregate size after each iteration
    losses: list[float]  # mean loss over the last 10% of each iteration's steps
    executor_chunks: list[int]  # chunks executed by the executor (not the teacher) per iteration


def _to(x, dtype, device) -> torch.Tensor:
    return torch.as_tensor(x, dtype=dtype, device=device)


def collect(
    net: ExecutorNet,
    teacher: Callable,
    reset: Callable,
    step: Callable,
    sample_task: Callable,
    cfg: DaggerConfig,
    beta: float,
    generator: torch.Generator,
    dataset: Dataset,
) -> int:
    """One batch of episodes into ``dataset``; returns how many chunks the executor ran."""
    dev = net.action_scale.device
    horizon = net.cfg.horizon
    run = horizon if cfg.execute_steps is None else min(cfg.execute_steps, horizon)
    k, theta = sample_task(cfg.n_envs, generator)
    k, theta = _to(k, torch.long, dev), _to(theta, torch.float32, dev)
    obs = _to(reset(cfg.n_envs, generator), torch.float32, dev)
    own = 0
    for _ in range(cfg.chunks_per_episode):
        label = _to(teacher(obs, k, theta), torch.float32, dev)
        if label.shape != (cfg.n_envs, horizon, net.cfg.action_dim):
            raise ValueError(
                f"teacher returned {tuple(label.shape)}, expected "
                f"{(cfg.n_envs, horizon, net.cfg.action_dim)}"
            )
        dataset.add(obs, k, theta, label)
        use_teacher = torch.rand(cfg.n_envs, generator=generator) < beta
        chunk = label
        if not bool(use_teacher.all()):
            mine = sample(net, obs, k, theta, generator=generator)
            chunk = torch.where(use_teacher.to(dev).reshape(-1, 1, 1), label, mine)
            own += int((~use_teacher).sum())
        for h in range(run):
            obs = _to(step(chunk[:, h]), torch.float32, dev)
    return own


def train(
    net: ExecutorNet,
    dataset: Dataset,
    cfg: DaggerConfig,
    generator: torch.Generator,
    optimiser: torch.optim.Optimizer,
) -> float:
    """``cfg.train_steps`` flow-matching steps on the aggregate; the mean loss of the
    last tenth."""
    dev = net.action_scale.device
    obs, k, theta, action = (x.to(dev) for x in dataset.tensors())
    n = obs.shape[0]
    net.train()
    tail = []
    for i in range(cfg.train_steps):
        idx = torch.randint(n, (min(cfg.batch_size, n),), generator=generator).to(dev)
        loss = flow_matching_loss(net, action[idx], obs[idx], k[idx], theta[idx], generator)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        if i >= cfg.train_steps - max(1, cfg.train_steps // 10):
            tail.append(float(loss.detach()))
    net.eval()
    return sum(tail) / len(tail)


def run_dagger(
    net: ExecutorNet,
    teacher: Callable,
    reset: Callable,
    step: Callable,
    sample_task: Callable,
    cfg: DaggerConfig = DaggerConfig(),
    log: Callable[[str], None] | None = None,
) -> DaggerResult:
    """The DAgger loop. Normalisation is set once, from the first iteration's data."""
    generator = torch.Generator().manual_seed(cfg.seed)
    optimiser = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    out = DaggerResult(Dataset(), [], [], [], [])
    for it in range(cfg.iterations):
        beta = cfg.beta(it)
        own = collect(net, teacher, reset, step, sample_task, cfg, beta, generator, out.dataset)
        if it == 0:
            obs, _k, theta, action = out.dataset.tensors()
            net.set_normalisation(action, obs, theta)
        loss = train(net, out.dataset, cfg, generator, optimiser)
        out.betas.append(beta)
        out.rows.append(len(out.dataset))
        out.losses.append(loss)
        out.executor_chunks.append(own)
        if log:
            log(
                f"dagger iteration {it}: beta={beta:.3f} rows={len(out.dataset)} executor_chunks={own} "
                f"loss={loss:.5f}"
            )
    return out
