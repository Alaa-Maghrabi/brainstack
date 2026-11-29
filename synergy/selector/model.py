"""The selector network: typed decision heads on a small MLP (PLAN.md §4.6, §9.4).

INPUT, Phase 0 (PLAN.md §4.6), one flat float vector per decision, in this order
(``SelectorConfig.layout``; ``pack_features`` builds it):

    state      privileged simulator state                      (state_dim)
    task       the task embedding, as numbers                   (task_dim)
    active     the primitives active now, multi-hot             (K, VOCAB order)
    time_in    seconds each of them has been active, 0 if not   (K)

Text never enters: the task is an embedding that something upstream computed, and the
selection is one forward pass over numbers (``contract.text_scoring_violations``).

HEADS, all from one trunk, so ONE network call gives every head for every primitive:

    p_active    sigmoid per primitive: "k should be active now" (multi-label; two
                co-active primitives are both right, which one softmax cannot say)
    weights     softplus per primitive: the fusion weight w_k >= 0
    p_done      sigmoid: the task is done
    params      linear, the flat ``primitives.pack_params`` layout
    p_postcond  sigmoid per primitive: its post-condition holds
    p_failing   sigmoid: the attempt is failing

The first three are what the conformal sets and the decision rule use. The last three
complete §4.6's list; they are trained only when their labels are in the table, and
nothing here thresholds the failure head (its target rate is an open prereg field).
The single-softmax ablation of §4.6 is not built.

MODEL. A residual MLP (Linear / LayerNorm / SiLU). No tiny transformer: the Phase 0
input is one vector, there is no sequence to attend over. Inputs are standardised with
buffers filled once from the training rows (``set_normalisation``).

EDGE (DECISIONS.md D18). 10-30M parameters is a CEILING for the decision heads; the
default here is about 0.07M and the size (``hidden``, ``depth``) is config, to be chosen
on val as the smallest that holds. Ops are Linear / LayerNorm / SiLU / Sigmoid /
Softplus: all export to ONNX and TensorRT at FP16 (no export was run here). Nothing
uses FP8 or FP4. ``selector_report`` gives parameters, FP16 weight memory and network
calls per decision; it reports no latency (a desktop timing would be ``device=rtx5090``
and never an edge number).

TRAINING DATA. ``train`` takes the split tag of every row and refuses anything but
``train``: calib must stay unseen by the model or the conformal guarantee is void, and
no ``test_*`` row is read before the prereg is approved. An optional second table,
tagged ``val`` on every row, picks the epoch (the net keeps the weights with the lowest
val loss): that is model selection, the one thing val is for.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any

import numpy as np
import torch
from torch import nn

from synergy import contract, splits
from synergy import primitives as vocab

PARAM_CEILING = 30e6  # PLAN.md §4.8 decision-heads row, upper end: a ceiling (D18)
FP16_BYTES = 2  # as budget.BYTES_PER_PARAM["fp16"]; budget.py is not imported here because
# it loads groot/edge_recorder.py, which is absent where only synergy/ is mounted
CALLS_PER_DECISION = 1  # every head, every primitive: one forward pass
OUTPUTS = ("p_active", "weights", "p_done", "params", "p_postcond", "p_failing")
EXPORT_OPS = (nn.Linear, nn.LayerNorm, nn.SiLU, nn.Sigmoid, nn.Softplus)
TRAIN = "train"


@dataclass(frozen=True)
class SelectorConfig:
    state_dim: int
    task_dim: int
    primitives: tuple[str, ...] = vocab.VOCAB
    param_dim: int = vocab.PARAM_DIM
    hidden: int = 128  # size: width of the MLP
    depth: int = 2  # size: residual blocks

    def __post_init__(self):
        object.__setattr__(self, "primitives", tuple(self.primitives))
        if not self.primitives or len(set(self.primitives)) != len(self.primitives):
            raise ValueError(f"primitives must be distinct and non-empty, got {self.primitives}")
        if vocab.NULL in self.primitives:
            raise ValueError(f"{vocab.NULL!r} is the executor's null condition, not a primitive")
        for name in ("state_dim", "hidden", "depth"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
        for name in ("task_dim", "param_dim"):
            if int(getattr(self, name)) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")

    @property
    def k(self) -> int:
        return len(self.primitives)

    @property
    def feature_dim(self) -> int:
        return self.state_dim + self.task_dim + 2 * self.k

    def layout(self) -> dict[str, slice]:
        """Where each input sits in the flat feature vector."""
        a = self.state_dim
        b = a + self.task_dim
        return {
            "state": slice(0, a),
            "task": slice(a, b),
            "active": slice(b, b + self.k),
            "time_in": slice(b + self.k, b + 2 * self.k),
        }

    def as_params(self) -> dict[str, Any]:
        """Flat ``selector.*`` parameters for a tracked run (every config value)."""
        out = {}
        for f in fields(self):
            v = getattr(self, f.name)
            out[f"selector.{f.name}"] = ",".join(str(x) for x in v) if isinstance(v, tuple) else v
        return out


def pack_features(cfg: SelectorConfig, state, task, active, time_in) -> np.ndarray:
    """(N, feature_dim) float32 from the four Phase 0 inputs. ``active``: multi-hot
    (N, K); ``time_in``: seconds (N, K), which must be 0 where ``active`` is 0."""
    parts = {
        "state": (state, cfg.state_dim),
        "task": (task, cfg.task_dim),
        "active": (active, cfg.k),
        "time_in": (time_in, cfg.k),
    }
    cols = []
    for name, (x, dim) in parts.items():
        arr = np.atleast_2d(contract.require_numeric(name, x)).astype(np.float32)
        if arr.shape[1] != dim:
            raise ValueError(f"{name} must have {dim} columns, got {arr.shape}")
        cols.append(arr)
    if len({len(c) for c in cols}) != 1:
        raise ValueError(f"inputs differ in rows: {[len(c) for c in cols]}")
    act, t = cols[2], cols[3]
    if not np.isin(act, (0.0, 1.0)).all():
        raise ValueError("active must be multi-hot (0 / 1)")
    if (t < 0).any() or (t[act == 0] != 0).any():
        raise ValueError("time_in must be >= 0 and 0 for a primitive that is not active")
    return np.concatenate(cols, axis=1)


class _Block(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(self.norm(x))))


class SelectorNet(nn.Module):
    """``forward(x)`` returns the tuple ``OUTPUTS`` (a fixed order, so the graph exports
    with named outputs); ``heads(x)`` is the same as a dict. ``n_calls`` counts forward
    passes of the trunk."""

    def __init__(self, cfg: SelectorConfig):
        super().__init__()
        self.cfg = cfg
        self.inp = nn.Linear(cfg.feature_dim, cfg.hidden)
        self.blocks = nn.ModuleList(_Block(cfg.hidden) for _ in range(cfg.depth))
        self.norm = nn.LayerNorm(cfg.hidden)
        self.act = nn.SiLU()
        self.head_active = nn.Linear(cfg.hidden, cfg.k)
        self.head_weights = nn.Linear(cfg.hidden, cfg.k)
        self.head_done = nn.Linear(cfg.hidden, 1)
        self.head_params = nn.Linear(cfg.hidden, max(cfg.param_dim, 1))
        self.head_postcond = nn.Linear(cfg.hidden, cfg.k)
        self.head_failing = nn.Linear(cfg.hidden, 1)
        self.sigmoid = nn.Sigmoid()
        self.softplus = nn.Softplus()
        self.register_buffer("in_mean", torch.zeros(cfg.feature_dim))
        self.register_buffer("in_std", torch.ones(cfg.feature_dim))
        self.n_calls = 0

    @torch.no_grad()
    def set_normalisation(self, x) -> None:
        """Standardise inputs with the mean / std of ``x`` (TRAINING rows). A column
        that is constant there keeps scale 1."""
        x = torch.as_tensor(np.asarray(x, np.float32))
        std = x.std(0)
        self.in_mean.copy_(x.mean(0))
        self.in_std.copy_(torch.where(std > 1e-6, std, torch.ones_like(std)))

    def logits(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.shape[-1] != self.cfg.feature_dim:
            raise ValueError(
                f"features must have {self.cfg.feature_dim} columns, got {tuple(x.shape)}"
            )
        self.n_calls += 1
        h = self.inp((x - self.in_mean) / self.in_std)
        for block in self.blocks:
            h = block(h)
        h = self.act(self.norm(h))
        return {
            "active": self.head_active(h),
            "weights": self.head_weights(h),
            "done": self.head_done(h).squeeze(-1),
            "params": self.head_params(h)[..., : self.cfg.param_dim],
            "postcond": self.head_postcond(h),
            "failing": self.head_failing(h).squeeze(-1),
        }

    def heads(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.logits(x)
        return {
            "p_active": self.sigmoid(z["active"]),
            "weights": self.softplus(z["weights"]),
            "p_done": self.sigmoid(z["done"]),
            "params": z["params"],
            "p_postcond": self.sigmoid(z["postcond"]),
            "p_failing": self.sigmoid(z["failing"]),
        }

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        out = self.heads(x)
        return tuple(out[name] for name in OUTPUTS)


# --------------------------------------------------------------------------- loss, training
LABELS_REQUIRED = ("active", "weights", "done")
LABELS_OPTIONAL = ("params", "postcond", "failing")


def param_mask(cfg: SelectorConfig, active: torch.Tensor) -> torch.Tensor:
    """(N, param_dim): 1 on the parameter slots of the active primitives."""
    m = torch.zeros(active.shape[0], cfg.param_dim, device=active.device)
    for i, k in enumerate(cfg.primitives):
        o, n = vocab.PARAM_OFFSETS[k], len(vocab.PARAMS[k])
        m[:, o : o + n] = active[:, [i]]
    return m


def selector_loss(net: SelectorNet, x: torch.Tensor, y: dict[str, torch.Tensor]) -> torch.Tensor:
    """Activation: binary cross-entropy per primitive. Weights: squared error on the
    ACTIVE primitives only (an inactive primitive has no weight to learn). Done: BCE.
    Params / postcond (active primitives only) / failing: added when ``y`` has them."""
    bce = nn.functional.binary_cross_entropy_with_logits
    z = net.logits(x)
    act = y["active"]
    loss = bce(z["active"], act, reduction="none").sum(1).mean()
    w_err = (nn.functional.softplus(z["weights"]) - y["weights"]) ** 2
    loss = loss + (act * w_err).sum(1).mean()
    loss = loss + bce(z["done"], y["done"])
    if "params" in y:
        loss = loss + (param_mask(net.cfg, act) * (z["params"] - y["params"]) ** 2).sum(1).mean()
    if "postcond" in y:
        post = bce(z["postcond"], y["postcond"], reduction="none")
        loss = loss + (act * post).sum(1).mean()
    if "failing" in y:
        loss = loss + bce(z["failing"], y["failing"])
    return loss


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 30
    batch_size: int = 256
    lr: float = 2e-3
    weight_decay: float = 0.0
    seed: int = 0


@dataclass
class TrainResult:
    history: list  # mean training loss per epoch
    val_history: list  # val loss per epoch ([] without a val table)
    best_epoch: int  # 1-based epoch whose weights the net holds (the last one without val)


def require_split(split, n_rows: int, want: str, what: str) -> None:
    """Raise ``SplitLeakError`` unless ``split`` holds one tag per row and all are ``want``."""
    if isinstance(split, (str, bytes)) or split is None:
        raise splits.SplitLeakError(f"{what} needs the split tag of EVERY row, got {split!r}")
    tags = [t.decode() if isinstance(t, bytes) else str(t) for t in np.asarray(split).ravel()]
    bad = sorted({t for t in tags if t != want})
    if len(tags) != n_rows or bad:
        raise splits.SplitLeakError(
            f"{what} uses split '{want}' only; got {len(tags)} tags for {n_rows} rows"
            + (f", including {bad}" if bad else "")
            + " (train fits, val selects, calib calibrates, test_* waits for the prereg)"
        )


def _table(data: dict, want: str, what: str, dev) -> tuple[torch.Tensor, dict]:
    if "split" not in data:
        raise splits.SplitLeakError(f"the {what} table has no 'split' column")
    x_np = contract.require_numeric("X", data["X"]).astype(np.float32)
    require_split(data["split"], len(x_np), want, what)
    missing = [k for k in LABELS_REQUIRED if k not in data]
    if missing:
        raise KeyError(f"the {what} table lacks {missing}")
    y = {
        k: torch.as_tensor(np.asarray(data[k], np.float32), device=dev)
        for k in LABELS_REQUIRED + LABELS_OPTIONAL
        if k in data
    }
    return torch.as_tensor(x_np, device=dev), y


def train(
    net: SelectorNet, data: dict, cfg: TrainConfig = TrainConfig(), val: dict | None = None
) -> TrainResult:
    """Fit ``net`` on a table with ``X``, the ``LABELS_REQUIRED`` columns (and any of
    ``LABELS_OPTIONAL``) and a per-row ``split`` column that must be all ``train``.
    Sets the input normalisation from it, then Adam on minibatches (seeded).

    ``val``: a table of the same shape tagged ``val``. When given, the loss on it is
    computed after every epoch and the net ends with the weights of the best epoch
    (early stopping is model selection, which is what val is for; calib is never used)."""
    dev = net.in_mean.device
    x, y = _table(data, TRAIN, "training", dev)
    held = None if val is None else _table(val, "val", "selection", dev)
    net.set_normalisation(x.cpu().numpy())
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    gen = torch.Generator().manual_seed(cfg.seed)
    res = TrainResult([], [], 0)
    best = None
    for epoch in range(1, cfg.epochs + 1):
        net.train()
        order = torch.randperm(len(x), generator=gen).to(dev)
        total = 0.0
        for i in range(0, len(x), cfg.batch_size):
            idx = order[i : i + cfg.batch_size]
            loss = selector_loss(net, x[idx], {k: v[idx] for k, v in y.items()})
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        res.history.append(total / len(x))
        res.best_epoch = epoch
        if held is not None:
            net.eval()
            with torch.no_grad():
                res.val_history.append(selector_loss(net, *held).item())
            if res.val_history[-1] <= min(res.val_history):
                best = (epoch, {k: v.detach().clone() for k, v in net.state_dict().items()})
    if best is not None:
        res.best_epoch = best[0]
        net.load_state_dict(best[1])
    net.eval()
    return res


# --------------------------------------------------------------------------- report
def selector_report(net: SelectorNet) -> dict:
    """Parameters, FP16 weight memory and network calls per decision (D18). No latency."""
    params = int(sum(p.numel() for p in net.parameters()))
    ops = sorted({type(m).__name__ for m in net.modules() if not list(m.children())})
    return {
        "params": params,
        "fp16_weight_bytes": params * FP16_BYTES,
        "fp16_weight_mib": params * FP16_BYTES / 2**20,
        "param_ceiling": int(PARAM_CEILING),
        "within_ceiling": params <= PARAM_CEILING,
        "network_calls_per_decision": CALLS_PER_DECISION,
        "heads": len(OUTPUTS),
        "primitives": net.cfg.k,
        "feature_dim": net.cfg.feature_dim,
        "ops": ",".join(ops),
        "precisions": "fp32 train, fp16 edge target (no fp8 / fp4)",
    }


def format_report(rep: dict) -> str:
    return (
        f"SELECTOR_REPORT: params={rep['params']} ({rep['params'] / 1e6:.3f}M, ceiling "
        f"{rep['param_ceiling'] / 1e6:.0f}M, within={rep['within_ceiling']}) "
        f"fp16_weights={rep['fp16_weight_mib']:.3f} MiB "
        f"network_calls_per_decision={rep['network_calls_per_decision']} "
        f"({rep['heads']} heads x {rep['primitives']} primitives in one pass) "
        f"features={rep['feature_dim']} ops={rep['ops']}"
    )


# --------------------------------------------------------------------------- checkpoints
def save_checkpoint(path, net: SelectorNet, meta: dict | None = None) -> None:
    """Config + weights (+ free-form metadata such as the split, seed and git commit of
    the run). Plain types only, so it loads with ``weights_only=True``."""
    torch.save(
        {"config": asdict(net.cfg), "state_dict": net.state_dict(), "meta": meta or {}}, path
    )


def load_checkpoint(path, map_location: str = "cpu") -> tuple[SelectorNet, dict]:
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    net = SelectorNet(SelectorConfig(**ckpt["config"]))
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    return net, ckpt


# --------------------------------------------------------------------------- contract seam
class SelectorAdapter:
    """A net as a ``contract.Selector``: numpy features in, numpy heads out, ONE network
    call per ``predict`` however many rows or primitives."""

    def __init__(self, net: SelectorNet):
        self.net = net.eval()

    @torch.no_grad()
    def predict(self, X) -> dict[str, np.ndarray]:
        x = np.atleast_2d(contract.require_numeric("X", X)).astype(np.float32)
        out = self.net.heads(torch.as_tensor(x, device=self.net.in_mean.device))
        return {k: v.cpu().numpy().astype(np.float64) for k, v in out.items()}
