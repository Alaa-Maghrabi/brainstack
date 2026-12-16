"""The executor network: conditional flow matching over action chunks (PLAN.md §4.5).

    v_phi(a_tau, tau | o, k, theta)

* ``a_tau``  the noisy action chunk at flow time ``tau``: (N, horizon, action_dim). The
             default action is PLAN.md §4.2's task-space command: end-effector delta
             translation (3) + delta rotation vector (3) + gripper in [0, 1] (1), over
             16 steps.
* ``o``      the observation (privileged state in Phase 0).
* ``k``      the primitive, as an index into ``cfg.primitives`` (default: the 11 of
             ``vocab.VOCAB``); index ``cfg.null_index`` is the null condition.
* ``theta``  the primitive's parameters, as the flat ``primitives.pack_params`` vector.

FLOW. Straight path a_tau = (1 - tau) a_0 + tau a_1 with a_0 ~ N(0, I) and a_1 the
teacher's chunk; the network regresses the velocity a_1 - a_0 (``flow_matching_loss``).

CONDITION DROPOUT. On ``cfg.p_drop`` of the training samples (PLAN.md: 10-20%) the
condition is replaced by null: k becomes the null index and theta is zeroed (the
network zeroes theta itself on null rows, so a caller cannot leak it). The observation
stays. ``cfg.null_target`` says what such a sample regresses to:

    "dropout"  its own teacher chunk (PLAN.md §4.5 as written; the default). The null
               field is then the field of the action marginal over (k, theta).
    "idle"     the zero chunk. The null field is then "doing nothing", which is what
               PLAN.md's sentence about F2 assumes. NOT in the plan's training recipe;
               kept as a config value because the two differ measurably (notebook 07,
               synergy/README.md) and the choice is Alaa's.

PREDICTION. ``cfg.prediction`` says what the MLP outputs. "velocity": v itself, trained
on a_1 - a_0. "x1": the final chunk E[a_1 | a_tau], trained on a_1, with the velocity
read off as v = (x1 - a_tau) / (1 - tau). Both are the same flow field v_phi; they differ
in what the MLP has to extrapolate when fusion drives a_tau to where no single primitive
was trained. Measured on the toy (synergy/README.md): "x1" fuses exactly, "velocity" loses
10-20% of each primitive, so "x1" is the default.

NORMALISATION. Actions are divided by a per-dimension scale (no mean shift: a zero
action must stay zero, or "the null does nothing" and the sums of F2 / F3 would pick up
an offset). Observations and theta are standardised. ``set_normalisation`` fills the
buffers from data once, before training.

EDGE (DECISIONS.md D18). Size is config (``hidden``, ``depth``, ``embed_dim``); ~100M
parameters is a ceiling and a state-based Phase 0 model should be far below it. Ops are
Linear / LayerNorm / SiLU / Embedding / sin / cos: all export to ONNX and TensorRT at
FP16. Nothing here uses FP8 or FP4. ``executor_report`` gives parameters, FP16 weight
memory and network calls per chunk; it reports no latency (a desktop timing would be
``device=rtx5090`` and never an edge number).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any

import numpy as np
import torch
from torch import nn

from synergy import primitives as vocab

NULL_TARGETS = ("dropout", "idle")
PREDICTIONS = ("velocity", "x1")
PLAN_P_DROP = (0.10, 0.20)  # PLAN.md §4.5
PLAN_EULER_STEPS = (5, 10)  # PLAN.md §4.5
PARAM_CEILING = 100e6  # PLAN.md §4.8 executor row, a ceiling (D18)
TAU_EPS = 1e-3  # floor of 1 - tau in the x1 form (Euler never evaluates past 1 - 1/steps)
FP16_BYTES = 2  # as budget.BYTES_PER_PARAM["fp16"]; budget.py is not imported here because
# it loads groot/edge_recorder.py, which is absent where only synergy/ is mounted
OPERATORS = ("F1", "F2", "F3")


@dataclass(frozen=True)
class ExecutorConfig:
    obs_dim: int
    primitives: tuple[str, ...] = vocab.VOCAB
    theta_dim: int = vocab.PARAM_DIM
    action_dim: int = 7  # delta translation 3 + delta rotation vector 3 + gripper 1
    horizon: int = 16  # steps per chunk (PLAN.md §4.2)
    gripper_dims: tuple[int, ...] = (6,)  # action dims clamped to [0, 1] after sampling
    hidden: int = 256  # size: width of the MLP
    depth: int = 3  # size: residual blocks
    embed_dim: int = 32  # size: primitive embedding
    time_features: int = 16  # sin + cos pairs of the flow time
    p_drop: float = 0.15  # condition dropout rate
    null_target: str = "dropout"  # what a dropped sample regresses to
    prediction: str = "x1"  # what the MLP outputs: the final chunk a_1, or the velocity
    euler_steps: int = 8  # Euler steps per chunk at inference

    def __post_init__(self):
        object.__setattr__(self, "primitives", tuple(self.primitives))
        object.__setattr__(self, "gripper_dims", tuple(int(g) for g in self.gripper_dims))
        if not self.primitives or len(set(self.primitives)) != len(self.primitives):
            raise ValueError(f"primitives must be distinct and non-empty, got {self.primitives}")
        if vocab.NULL in self.primitives:
            raise ValueError(f"{vocab.NULL!r} is the null condition, not a primitive")
        for name in (
            "obs_dim",
            "action_dim",
            "horizon",
            "hidden",
            "depth",
            "embed_dim",
            "time_features",
        ):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
        if self.theta_dim < 0:
            raise ValueError(f"theta_dim must be >= 0, got {self.theta_dim}")
        if not 0.0 <= self.p_drop < 1.0:
            raise ValueError(f"p_drop must be in [0, 1), got {self.p_drop}")
        if self.null_target not in NULL_TARGETS:
            raise ValueError(f"null_target must be one of {NULL_TARGETS}, got {self.null_target!r}")
        if self.prediction not in PREDICTIONS:
            raise ValueError(f"prediction must be one of {PREDICTIONS}, got {self.prediction!r}")
        if self.euler_steps < 1:
            raise ValueError(f"euler_steps must be >= 1, got {self.euler_steps}")
        if any(g < 0 or g >= self.action_dim for g in self.gripper_dims):
            raise ValueError(f"gripper_dims {self.gripper_dims} outside 0..{self.action_dim - 1}")

    @property
    def null_index(self) -> int:
        return len(self.primitives)

    def index(self, k: str | None) -> int:
        """Embedding index of a primitive name; ``None`` or ``"null"`` = the null."""
        if k is None or k == vocab.NULL:
            return self.null_index
        try:
            return self.primitives.index(k)
        except ValueError:
            raise KeyError(f"unknown primitive {k!r}; one of {self.primitives}") from None

    def outside_plan(self) -> list[str]:
        """Config values outside the ranges PLAN.md §4.5 names ([] = none). A toy or an
        ablation may leave them; a tracked run logs this list."""
        out = []
        if not PLAN_P_DROP[0] <= self.p_drop <= PLAN_P_DROP[1]:
            out.append(f"p_drop={self.p_drop} outside {PLAN_P_DROP}")
        if not PLAN_EULER_STEPS[0] <= self.euler_steps <= PLAN_EULER_STEPS[1]:
            out.append(f"euler_steps={self.euler_steps} outside {PLAN_EULER_STEPS}")
        if self.null_target != "dropout":
            out.append(f"null_target={self.null_target} (the plan trains the null by dropout)")
        return out

    def as_params(self) -> dict[str, Any]:
        """Flat ``executor.*`` parameters for a tracked run (every config value)."""
        out = {}
        for f in fields(self):
            v = getattr(self, f.name)
            out[f"executor.{f.name}"] = ",".join(str(x) for x in v) if isinstance(v, tuple) else v
        return out


class _Block(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(self.norm(x))))


class ExecutorNet(nn.Module):
    """A residual MLP. ``forward`` works in NORMALISED action space; ``sample.py`` and
    ``fusion.py`` convert. ``n_calls`` counts forward calls (the pass budget of §4.8)."""

    def __init__(self, cfg: ExecutorConfig):
        super().__init__()
        self.cfg = cfg
        flat = cfg.horizon * cfg.action_dim
        self.embed = nn.Embedding(len(cfg.primitives) + 1, cfg.embed_dim)
        self.inp = nn.Linear(
            flat + 2 * cfg.time_features + cfg.obs_dim + cfg.embed_dim + cfg.theta_dim, cfg.hidden
        )
        self.blocks = nn.ModuleList(_Block(cfg.hidden) for _ in range(cfg.depth))
        self.norm = nn.LayerNorm(cfg.hidden)
        self.act = nn.SiLU()
        self.out = nn.Linear(cfg.hidden, flat)
        freqs = torch.exp(torch.linspace(0.0, math.log(64.0), cfg.time_features)) * math.pi
        self.register_buffer("time_freqs", freqs)
        self.register_buffer("action_scale", torch.ones(cfg.action_dim))
        self.register_buffer("obs_mean", torch.zeros(cfg.obs_dim))
        self.register_buffer("obs_std", torch.ones(cfg.obs_dim))
        self.register_buffer("theta_std", torch.ones(max(cfg.theta_dim, 1))[: cfg.theta_dim])
        self.n_calls = 0

    # ------------------------------------------------------------------ normalisation
    @torch.no_grad()
    def set_normalisation(
        self, actions: torch.Tensor, obs: torch.Tensor, theta: torch.Tensor
    ) -> None:
        """Scales from training data: actions (N, H, A), obs (N, O), theta (N, T). A
        dimension that never varies keeps scale 1. The data may live on another device than
        the net (DAgger's aggregate is kept on the CPU)."""

        def scale(x: torch.Tensor) -> torch.Tensor:
            s = x.pow(2).mean(0).sqrt()
            return torch.where(s > 1e-8, s, torch.ones_like(s))

        dev = self.obs_mean.device
        actions, obs, theta = actions.to(dev), obs.to(dev), theta.to(dev)
        self.action_scale.copy_(scale(actions.reshape(-1, self.cfg.action_dim).float()))
        self.obs_mean.copy_(obs.float().mean(0))
        self.obs_std.copy_(scale(obs.float() - self.obs_mean))
        if self.cfg.theta_dim:
            self.theta_std.copy_(scale(theta.float()))

    def normalise_action(self, a: torch.Tensor) -> torch.Tensor:
        return a / self.action_scale

    def denormalise_action(self, a: torch.Tensor) -> torch.Tensor:
        """Normalised chunk -> the command: rescaled, gripper dims clamped to [0, 1]."""
        a = a * self.action_scale
        if self.cfg.gripper_dims:
            lo = torch.full((self.cfg.action_dim,), -math.inf, device=a.device, dtype=a.dtype)
            hi = torch.full((self.cfg.action_dim,), math.inf, device=a.device, dtype=a.dtype)
            idx = list(self.cfg.gripper_dims)
            lo[idx], hi[idx] = 0.0, 1.0
            a = torch.maximum(torch.minimum(a, hi), lo)
        return a

    # ------------------------------------------------------------------ the field
    def forward(
        self,
        a_tau: torch.Tensor,
        tau: torch.Tensor,
        obs: torch.Tensor,
        k: torch.Tensor,
        theta: torch.Tensor,
    ) -> torch.Tensor:
        """Velocity (N, H, A) at normalised ``a_tau`` (N, H, A), ``tau`` (N,), ``obs``
        (N, O), ``k`` (N,) long, ``theta`` (N, T)."""
        raw = self.predict(a_tau, tau, obs, k, theta)
        if self.cfg.prediction == "velocity":
            return raw
        return (raw - a_tau) / (1.0 - tau).clamp(min=TAU_EPS).reshape(-1, 1, 1)

    def predict(
        self,
        a_tau: torch.Tensor,
        tau: torch.Tensor,
        obs: torch.Tensor,
        k: torch.Tensor,
        theta: torch.Tensor,
    ) -> torch.Tensor:
        """The MLP's raw output: the velocity (``prediction="velocity"``) or the final
        chunk a_1 (``"x1"``). One network call."""
        self.n_calls += 1
        cfg = self.cfg
        n = a_tau.shape[0]
        phase = tau.reshape(n, 1) * self.time_freqs
        keep = (k != cfg.null_index).to(a_tau.dtype).reshape(n, 1)
        x = torch.cat(
            [
                a_tau.reshape(n, cfg.horizon * cfg.action_dim),
                torch.sin(phase),
                torch.cos(phase),
                (obs - self.obs_mean) / self.obs_std,
                self.embed(k),
                theta / self.theta_std * keep,
            ],
            dim=1,
        )
        h = self.inp(x)
        for block in self.blocks:
            h = block(h)
        return self.out(self.act(self.norm(h))).reshape(n, cfg.horizon, cfg.action_dim)


def flow_matching_loss(
    net: ExecutorNet,
    actions: torch.Tensor,
    obs: torch.Tensor,
    k: torch.Tensor,
    theta: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Conditional flow-matching loss on one batch of teacher chunks (raw units), with
    condition dropout at ``net.cfg.p_drop`` (see the module docstring)."""
    cfg = net.cfg
    n = actions.shape[0]
    a1 = net.normalise_action(actions.float())
    dropped = torch.rand(n, generator=generator, device="cpu").to(a1.device) < cfg.p_drop
    k = torch.where(dropped, torch.full_like(k, cfg.null_index), k)
    if cfg.null_target == "idle":
        a1 = torch.where(dropped.reshape(n, 1, 1), torch.zeros_like(a1), a1)
    a0 = torch.randn(a1.shape, generator=generator, device="cpu").to(a1.device)
    tau = torch.rand(n, generator=generator, device="cpu").to(a1.device)
    t = tau.reshape(n, 1, 1)
    raw = net.predict(a0 + t * (a1 - a0), tau, obs.float(), k, theta.float())
    target = a1 if cfg.prediction == "x1" else a1 - a0
    return (raw - target).pow(2).mean()


# --------------------------------------------------------------------------- report
def network_calls_per_chunk(euler_steps: int) -> int:
    """Network calls for one action chunk: ONE per Euler step, for every operator and
    any number of active primitives (they are batched; see ``fusion.py``)."""
    return int(euler_steps)


def rows_per_call(op: str, n_active: int, batch: int = 1, mean_samples: int = 1) -> int:
    """Batch rows of each network call. F1: the active primitives. F2: those plus the
    null. F3: each active primitive on ``mean_samples`` noise draws (its mean action)."""
    if op not in OPERATORS:
        raise ValueError(f"op must be one of {OPERATORS}, got {op!r}")
    if n_active < 1:
        raise ValueError("n_active must be >= 1")
    per = {"F1": n_active, "F2": n_active + 1, "F3": n_active * mean_samples}[op]
    return batch * per


def executor_report(
    net: ExecutorNet,
    n_active: int = 2,
    euler_steps: int | None = None,
    op: str = "F2",
    mean_samples: int = 1,
) -> dict:
    """Parameters, FP16 weight memory and network calls per chunk (D18). No latency."""
    steps = net.cfg.euler_steps if euler_steps is None else int(euler_steps)
    params = int(sum(p.numel() for p in net.parameters()))
    return {
        "params": params,
        "fp16_weight_bytes": params * FP16_BYTES,
        "fp16_weight_mib": params * FP16_BYTES / 2**20,
        "param_ceiling": int(PARAM_CEILING),
        "within_ceiling": params <= PARAM_CEILING,
        "operator": op,
        "n_active": n_active,
        "euler_steps": steps,
        "network_calls_per_chunk": network_calls_per_chunk(steps),
        "rows_per_call": rows_per_call(op, n_active, 1, mean_samples),
        "chunk": f"{net.cfg.horizon}x{net.cfg.action_dim}",
        "precisions": "fp32 train, fp16 edge target (no fp8 / fp4)",
    }


def format_report(rep: dict) -> str:
    return (
        f"EXECUTOR_REPORT: params={rep['params']} ({rep['params'] / 1e6:.3f}M, ceiling "
        f"{rep['param_ceiling'] / 1e6:.0f}M, within={rep['within_ceiling']}) "
        f"fp16_weights={rep['fp16_weight_mib']:.3f} MiB "
        f"network_calls_per_chunk={rep['network_calls_per_chunk']} "
        f"({rep['euler_steps']} Euler steps x 1 call, {rep['operator']} with {rep['n_active']} active = "
        f"{rep['rows_per_call']} rows per call) chunk={rep['chunk']}"
    )


# --------------------------------------------------------------------------- checkpoints
def save_checkpoint(
    path, net: ExecutorNet, probe: dict | None = None, meta: dict | None = None
) -> None:
    """Config + weights (+ the notebook-07 probe, + free-form metadata such as the
    split, seed and git commit of the run). Plain types only, so it loads with
    ``weights_only=True``."""
    torch.save(
        {
            "config": asdict(net.cfg),
            "state_dict": net.state_dict(),
            "probe": probe or {},
            "meta": meta or {},
        },
        path,
    )


def load_checkpoint(path, map_location: str = "cpu") -> tuple[ExecutorNet, dict]:
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    net = ExecutorNet(ExecutorConfig(**ckpt["config"]))
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    return net, ckpt


# --------------------------------------------------------------------------- contract seam
class FieldAdapter:
    """A net as a ``contract.VelocityField`` for ``toy_executor.check_fusion_properties``
    (notebook 07): numpy in and out, the chunk flattened to (N, horizon * action_dim),
    in NORMALISED action space (so the checks start from N(0, I) noise). One network
    call per ``velocity``; the batched path the robot uses is ``fusion.fuse``."""

    def __init__(self, net: ExecutorNet):
        self.net = net.eval()
        self.action_dim = net.cfg.horizon * net.cfg.action_dim

    @torch.no_grad()
    def velocity(self, a, tau, k, theta=None, obs=None) -> np.ndarray:
        cfg = self.net.cfg
        dev = self.net.action_scale.device
        a = torch.as_tensor(np.atleast_2d(np.asarray(a, np.float32)), device=dev)
        n = a.shape[0]
        th = (
            torch.zeros(cfg.theta_dim)
            if theta is None
            else torch.as_tensor(np.asarray(theta, np.float32))
        )
        ob = (
            torch.zeros(cfg.obs_dim)
            if obs is None
            else torch.as_tensor(np.asarray(obs, np.float32))
        )
        v = self.net(
            a.reshape(n, cfg.horizon, cfg.action_dim),
            torch.full((n,), float(tau), device=dev),
            ob.to(dev).expand(n, cfg.obs_dim),
            torch.full((n,), cfg.index(k), device=dev),
            th.to(dev).expand(n, cfg.theta_dim),
        )
        return v.reshape(n, self.action_dim).cpu().numpy().astype(np.float64)


def probe_from_dict(d: dict):
    """A checkpoint's ``probe`` entry -> ``toy_executor.FusionProbe``. Each of ``a``,
    ``b``, ``corrective`` is ``{"k": name, "theta": [...], "axes": [flat chunk indices]}``."""
    from synergy import toy_executor as te

    def term(key: str):
        e = d[key]
        return te.Term(e["k"], np.asarray(e["theta"], float), float(e.get("w", 1.0))), tuple(
            int(i) for i in e["axes"]
        )

    (a, axes_a), (b, axes_b), (c, axes_c) = term("a"), term("b"), term("corrective")
    obs = None if d.get("obs") is None else np.asarray(d["obs"], float)
    return te.FusionProbe(
        a=a,
        axes_a=axes_a,
        b=b,
        axes_b=axes_b,
        corrective=c,
        axes_c=axes_c,
        obs=obs,
        note=str(d.get("note", "")),
    )
