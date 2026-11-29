"""Synthetic decision rows with a KNOWN label process (offline tests only).

Not a robot, not a simulator and not a result. Rows are independent draws, so a binomial
margin on their coverage is honest, and the label probabilities are known exactly:

    state    s ~ N(0, I)                              (STATE_DIM)
    task     one of N_TASKS, as a one-hot embedding    (TASK_DIM)
    active   the primitive active now: none, or one drawn uniformly
    time_in  seconds that primitive has been active, Exp(1)

    z_k = GAIN * a_k . s + b[task, k] + STAY * active_k * exp(-time_in_k) + BIAS
    pi_k = sigmoid(z_k)            the true probability that k should be active
    y_k ~ Bernoulli(pi_k)          independently per primitive (so sets of 0, 1, 2+ occur)

The labels are random given the features, so even the true pi cannot predict them: a
conformal set has to be wider than the top guess to reach 90% coverage. Weights are a
fixed function of the state on the active primitives; "done" is another Bernoulli.

The world (a_k, b, ...) comes from one fixed seed and is shared by every split; a split
only selects its own random stream. Train / val / calib only: a ``test_*`` name raises.

Pure numpy.
"""

from __future__ import annotations

import numpy as np

from synergy import splits
from synergy.primitives import VOCAB

K = len(VOCAB)
STATE_DIM, N_TASKS = 12, 4
TASK_DIM = N_TASKS
FEATURE_DIM = STATE_DIM + TASK_DIM + 2 * K
GAIN, BIAS, STAY = 2.0, -3.5, 2.0
_WORLD_SEED = 20261129


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def world() -> dict:
    rng = np.random.default_rng(_WORLD_SEED)
    unit = lambda m: m / np.linalg.norm(m, axis=-1, keepdims=True)  # noqa: E731
    return {
        "a": unit(rng.standard_normal((K, STATE_DIM))),
        "b": rng.standard_normal((N_TASKS, K)),
        "w": unit(rng.standard_normal((K, STATE_DIM))),
        "d": unit(rng.standard_normal(STATE_DIM)),
    }


def make(split: str, n: int, seed: int = 0) -> dict:
    """``n`` independent rows of ``split``: ``X`` (state | task | active | time_in, the
    ``model.SelectorConfig(STATE_DIM, TASK_DIM)`` layout), labels ``active`` / ``weights``
    / ``done``, the true probabilities ``p_true`` and a per-row ``split`` column."""
    if split not in splits.SPLITS:
        raise KeyError(f"unknown split {split!r}; one of {splits.SPLITS}")
    if split in splits.TEST_SPLITS:
        raise splits.SplitLeakError(
            f"refusing {split}: the synthetic selector rows exist for train / val / calib only"
        )
    w = world()
    rng = np.random.default_rng([_WORLD_SEED, splits.SPLITS.index(split), int(seed)])
    state = rng.standard_normal((n, STATE_DIM))
    task = rng.integers(N_TASKS, size=n)
    now = rng.integers(-1, K, size=n)  # -1: nothing active
    active_now = np.zeros((n, K))
    rows = np.flatnonzero(now >= 0)
    active_now[rows, now[rows]] = 1.0
    time_in = active_now * rng.exponential(1.0, size=(n, 1))
    z = GAIN * state @ w["a"].T + w["b"][task] + STAY * active_now * np.exp(-time_in) + BIAS
    p_true = _sigmoid(z)
    label = (rng.random((n, K)) < p_true).astype(np.float32)
    weights = label * np.logaddexp(0.0, state @ w["w"].T)
    done = (rng.random(n) < _sigmoid(2.0 * state @ w["d"] - 2.0)).astype(np.float32)
    x = np.concatenate([state, np.eye(N_TASKS)[task], active_now, time_in], axis=1)
    return {
        "X": x.astype(np.float32),
        "active": label,
        "weights": weights.astype(np.float32),
        "done": done,
        "p_true": p_true,
        "split": np.full(n, split),
    }


def distorted(p_true, seed: int = 0, temperature: float = 0.6, noise: float = 0.8) -> np.ndarray:
    """A deliberately WRONG model of the process: the true logits flattened and
    perturbed. Split conformal must still cover at 1 - alpha with it."""
    p = np.clip(np.asarray(p_true, float), 1e-9, 1 - 1e-9)
    z = np.log(p / (1 - p))
    rng = np.random.default_rng([_WORLD_SEED, 99, int(seed)])
    return _sigmoid(temperature * z + noise * rng.standard_normal(z.shape))
