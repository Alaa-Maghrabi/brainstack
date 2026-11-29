"""A 2-D point mass with two scripted primitives on orthogonal axes (offline tests only).

Not a robot and not a result: the smallest task on which DAgger and the three fusion
operators have an exact expected answer.

* State and observation: the position (x, y).
* Action: a position delta (dx, dy) per control step; no gripper.
* ``move_x`` (theta[0] = target x) and ``move_y`` (theta[1] = target y): step towards the
  target on their own axis by at most ``STEP`` per control step, and command ZERO on the
  other axis (a teacher that holds what it does not control).

So over one 16-step chunk far from the targets, each teacher moves ``16 * STEP`` on its
axis. F1 with w = (1/2, 1/2) should move half of that on each axis, F3 with w = (1, 1) all
of it on both (the sum of the two mean actions), and F2 with w = (1, 1) all of it on both
when the null field is "doing nothing".
"""

from __future__ import annotations

import torch

from synergy.executor.model import ExecutorConfig

PRIMITIVES = ("move_x", "move_y")
STEP = 0.02  # largest move per control step
TARGET_RANGE = 1.0  # targets are uniform in [-TARGET_RANGE, TARGET_RANGE]
START_RANGE = 0.3  # start positions are uniform in [-START_RANGE, START_RANGE]


def config(**overrides) -> ExecutorConfig:
    base = dict(
        obs_dim=2,
        primitives=PRIMITIVES,
        theta_dim=2,
        action_dim=2,
        horizon=16,
        gripper_dims=(),
        hidden=128,
        depth=2,
        embed_dim=16,
        time_features=8,
    )
    base.update(overrides)
    return ExecutorConfig(**base)


def teacher(
    obs: torch.Tensor, k: torch.Tensor, theta: torch.Tensor, horizon: int = 16
) -> torch.Tensor:
    """The scripted teachers, batched: (n, horizon, 2) chunks from positions (n, 2)."""
    obs, theta = (
        torch.as_tensor(obs, dtype=torch.float32),
        torch.as_tensor(theta, dtype=torch.float32),
    )
    axis = torch.as_tensor(k, dtype=torch.long).reshape(-1, 1)  # move_x -> 0, move_y -> 1
    pos = obs.gather(1, axis).squeeze(1)
    target = theta.gather(1, axis).squeeze(1)
    chunk = torch.zeros(obs.shape[0], horizon, 2)
    for h in range(horizon):
        delta = (target - pos).clamp(-STEP, STEP)
        chunk[:, h].scatter_(1, axis, delta.reshape(-1, 1))
        pos = pos + delta
    return chunk


class PointMass:
    """``reset`` / ``step`` / ``sample_task`` for ``dagger.run_dagger``."""

    def __init__(self):
        self.pos = torch.zeros(0, 2)

    def reset(self, n: int, generator: torch.Generator | None = None) -> torch.Tensor:
        self.pos = (torch.rand(n, 2, generator=generator) * 2 - 1) * START_RANGE
        return self.pos.clone()

    def reset_to(self, pos) -> torch.Tensor:
        self.pos = torch.as_tensor(pos, dtype=torch.float32).reshape(-1, 2).clone()
        return self.pos.clone()

    def step(self, action: torch.Tensor) -> torch.Tensor:
        self.pos = self.pos + torch.as_tensor(action, dtype=torch.float32).cpu()
        return self.pos.clone()

    @staticmethod
    def sample_task(n: int, generator: torch.Generator | None = None):
        k = torch.randint(len(PRIMITIVES), (n,), generator=generator)
        theta = torch.zeros(n, 2)
        target = (torch.rand(n, generator=generator) * 2 - 1) * TARGET_RANGE
        theta.scatter_(
            1, k.reshape(-1, 1), target.reshape(-1, 1)
        )  # packed: own slot, zero elsewhere
        return k, theta


def theta_for(name: str, target: float) -> torch.Tensor:
    th = torch.zeros(2)
    th[PRIMITIVES.index(name)] = target
    return th
