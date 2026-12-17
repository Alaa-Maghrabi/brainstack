"""The push / press PPO's action distribution (DECISIONS.md D51): a Gaussian whose std is capped.

PPO's entropy bonus pushes every action std up at a constant rate; only the reward pushes
back. In push and press nothing depends on the gripper command (the env clips it to [0, 1] and
no reward term needs to read it), so its std grew to 2.4e6 in the first push run. Beyond the
env's clips a larger std is noise that no reward can judge, whatever the reward is.

`primitive_envs.{Push,Press}PPORunnerCfg` name this class by string; rsl_rl resolves it. The
parameter name and shape are rsl_rl's, so checkpoints load with either class.
"""

from __future__ import annotations

import math

import torch
from rsl_rl.modules.distribution import GaussianDistribution


class CappedGaussianDistribution(GaussianDistribution):
    """rsl_rl's Gaussian with a log std per dimension that never acts above `max_std`.

    The PARAMETER is put back on the cap before each use (a projected gradient step). Clamping
    the value in the forward pass instead would give a capped dimension a zero gradient, and
    it could never shrink again."""

    def __init__(
        self, output_dim: int, init_std: float = 1.0, std_type: str = "log", max_std: float = 1.0
    ) -> None:
        if std_type != "log":
            raise ValueError(f"the capped Gaussian needs std_type 'log', got {std_type!r}")
        if not 0 < init_std <= max_std:
            raise ValueError(f"need 0 < init_std <= max_std, got {init_std} and {max_std}")
        super().__init__(output_dim, init_std=init_std, std_type=std_type)
        self.max_std = float(max_std)

    def update(self, mlp_output: torch.Tensor) -> None:
        with torch.no_grad():
            self.log_std_param.clamp_(max=math.log(self.max_std))
        super().update(mlp_output)
