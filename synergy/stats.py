"""Statistics for the v2 Synergy evaluation (PLAN.md §8: Wilson CIs on success, paired
bootstrap over start states / McNemar for paired arms, effect size with its CI, binomial
CI on conformal coverage, calibration error).

Pure python + numpy (no scipy: the host test run and the Isaac Lab image both have numpy,
neither is guaranteed scipy). Every function raises ``ValueError`` on empty input (n = 0)
except :func:`mcnemar_exact`, where zero discordant pairs is a legitimate outcome and
returns p = 1.0.

    from synergy import stats
    stats.wilson_ci(34, 50)                      # (lo, hi)
    r = stats.paired_bootstrap(arm_a, arm_b)     # same start states, same order
    r.mean_diff, r.lo, r.hi
    stats.mcnemar_exact(b=12, c=3)               # two-sided exact p
    stats.coverage_ci(452, 500); stats.coverage_holds(452, 500, target=0.9)
    stats.ece(confidences, correct, n_bins=10)
    stats.effect_size(arm_a, arm_b)              # risk difference + bootstrap CI + McNemar p
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import NamedTuple, Sequence

import numpy as np

__all__ = [
    "BootstrapResult", "EffectSize", "wilson_ci", "paired_bootstrap", "mcnemar_exact",
    "clopper_pearson_ci", "coverage_ci", "coverage_holds", "ece", "effect_size",
]


def _check_alpha(alpha: float) -> None:
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")


def _check_counts(k: int, n: int) -> None:
    if int(k) != k or int(n) != n:
        raise ValueError(f"counts must be integers, got k={k}, n={n}")
    if n <= 0:
        raise ValueError("n must be positive (no trials, no interval)")
    if not 0 <= k <= n:
        raise ValueError(f"k={k} outside [0, n={n}]")


def _z(alpha: float) -> float:
    return NormalDist().inv_cdf(1.0 - alpha / 2.0)


# --------------------------------------------------------------------------- Wilson
def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials (two-sided, 1 - alpha).

    The bounds are exact at the edges: lo = 0.0 when k = 0, hi = 1.0 when k = n.
    n = 0 raises ``ValueError``.
    """
    _check_counts(k, n)
    _check_alpha(alpha)
    z = _z(alpha)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo = 0.0 if k == 0 else max(0.0, centre - half)
    hi = 1.0 if k == n else min(1.0, centre + half)
    return lo, hi


# --------------------------------------------------------------------------- paired bootstrap
class BootstrapResult(NamedTuple):
    mean_diff: float   # mean(a - b) on the observed data
    lo: float          # percentile CI over the bootstrap means
    hi: float
    n: int             # number of paired start states
    n_boot: int
    seed: int
    alpha: float


def _paired_arrays(a: Sequence[float], b: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if a.shape != b.shape:
        raise ValueError(f"paired arms must have the same length, got {a.size} and {b.size}")
    if a.size == 0:
        raise ValueError("no paired outcomes (n = 0)")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("outcomes must be finite")
    return a, b


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n_boot: int = 10000,
                     seed: int = 0, alpha: float = 0.05) -> BootstrapResult:
    """Paired bootstrap of mean(a - b) over start states.

    ``a[i]`` and ``b[i]`` are the two arms' outcomes (0/1 or float) on the SAME start
    state i; start states are resampled with replacement, keeping each pair together.
    The CI is the (alpha/2, 1 - alpha/2) percentile interval of the bootstrap means
    (numpy's default linear interpolation). Deterministic for a given seed
    (``np.random.default_rng(seed)``). n = 0 raises ``ValueError``.
    """
    _check_alpha(alpha)
    if int(n_boot) != n_boot or n_boot < 1:
        raise ValueError(f"n_boot must be a positive integer, got {n_boot}")
    a, b = _paired_arrays(a, b)
    d = a - b
    n = d.size
    rng = np.random.default_rng(seed)
    means = np.empty(int(n_boot))
    chunk = max(1, 2_000_000 // n)   # bounds the index matrix to ~16 MB
    for start in range(0, int(n_boot), chunk):
        stop = min(int(n_boot), start + chunk)
        idx = rng.integers(0, n, size=(stop - start, n))
        means[start:stop] = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return BootstrapResult(float(d.mean()), float(lo), float(hi), n, int(n_boot), seed, alpha)


# --------------------------------------------------------------------------- McNemar
def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value from the discordant counts.

    b = start states where only arm A succeeded, c = only arm B. Under H0 the b + c
    discordant pairs split Binomial(b + c, 1/2); p = min(1, 2 * P(X <= min(b, c))).
    b = c = 0 (no discordant pair, no evidence either way) returns 1.0.
    """
    for name, v in (("b", b), ("c", c)):
        if int(v) != v or v < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {v}")
    b, c = int(b), int(c)
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1))
    # int / int true division is correctly rounded in python, for any n
    return min(1.0, 2 * tail / 2 ** n)


# --------------------------------------------------------------------------- Clopper-Pearson
def _log_binom_pmf(i: int, n: int, p: float) -> float:
    return (math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
            + i * math.log(p) + (n - i) * math.log1p(-p))


def _binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k), X ~ Binomial(n, p), for 0 < p < 1."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    logs = [_log_binom_pmf(i, n, p) for i in range(k + 1)]
    m = max(logs)
    return min(1.0, math.exp(m) * math.fsum(math.exp(x - m) for x in logs))


def _bisect(f, target: float, lo: float = 0.0, hi: float = 1.0) -> float:
    """p in (lo, hi) with f(p) = target for f decreasing in p."""
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid in (lo, hi):
            break
        if f(mid) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact (Clopper-Pearson) binomial CI by inverting the binomial tails.

    lo solves P(X >= k | lo) = alpha/2 (0.0 when k = 0); hi solves P(X <= k | hi) =
    alpha/2 (1.0 when k = n). Equals the Beta-quantile form. n = 0 raises.
    """
    _check_counts(k, n)
    _check_alpha(alpha)
    k, n = int(k), int(n)
    lo = 0.0 if k == 0 else _bisect(lambda p: _binom_cdf(k - 1, n, p), 1.0 - alpha / 2.0)
    hi = 1.0 if k == n else _bisect(lambda p: _binom_cdf(k, n, p), alpha / 2.0)
    return lo, hi


def coverage_ci(covered: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Binomial CI on empirical conformal coverage: ``covered`` of ``n`` test points had
    their true active set inside the prediction set (PLAN.md §4.6). Clopper-Pearson, so
    the interval never claims more than the data supports. n = 0 raises."""
    return clopper_pearson_ci(covered, n, alpha)


def coverage_holds(covered: int, n: int, target: float = 0.9, alpha: float = 0.05) -> bool:
    """True when the coverage target (1 - conformal alpha; 0.9 proposed) lies inside
    the coverage CI, i.e. the data do not contradict the target at level ``alpha``."""
    if not 0.0 < target < 1.0:
        raise ValueError(f"target must be in (0, 1), got {target}")
    lo, hi = coverage_ci(covered, n, alpha)
    return lo <= target <= hi


# --------------------------------------------------------------------------- ECE
def ece(confidences: Sequence[float], correct: Sequence[float], n_bins: int = 10) -> float:
    """Expected calibration error with ``n_bins`` equal-width bins on [0, 1].

    ECE = sum_b |B_b|/N * |acc(B_b) - conf(B_b)|. Bin b holds confidences in
    [b/n_bins, (b+1)/n_bins); confidence 1.0 goes in the last bin. Empty bins contribute
    0. Empty input (N = 0) raises ``ValueError``.
    """
    if int(n_bins) != n_bins or n_bins < 1:
        raise ValueError(f"n_bins must be a positive integer, got {n_bins}")
    conf = np.asarray(confidences, dtype=float).ravel()
    corr = np.asarray(correct, dtype=float).ravel()
    if conf.shape != corr.shape:
        raise ValueError(f"confidences and correct differ in length ({conf.size} vs {corr.size})")
    if conf.size == 0:
        raise ValueError("no predictions (N = 0)")
    if not np.isfinite(conf).all() or conf.min() < 0.0 or conf.max() > 1.0:
        raise ValueError("confidences must lie in [0, 1]")
    if not np.isin(corr, (0.0, 1.0)).all():
        raise ValueError("correct must be 0/1")
    idx = np.minimum((conf * n_bins).astype(int), int(n_bins) - 1)
    total = 0.0
    for b in range(int(n_bins)):
        m = idx == b
        cnt = int(m.sum())
        if cnt:
            total += cnt * abs(float(corr[m].mean()) - float(conf[m].mean()))
    return total / conf.size


# --------------------------------------------------------------------------- effect size
class EffectSize(NamedTuple):
    risk_difference: float   # p_a - p_b on the paired start states
    lo: float                # paired-bootstrap percentile CI
    hi: float
    p_a: float
    p_b: float
    n: int
    mcnemar_p: float         # exact McNemar on the discordant pairs (0/1 outcomes only, else nan)
    b: int                   # A-only successes (-1 when outcomes are not 0/1)
    c: int                   # B-only successes


def effect_size(a: Sequence[float], b: Sequence[float], n_boot: int = 10000, seed: int = 0,
                alpha: float = 0.05) -> EffectSize:
    """Risk difference p_a - p_b of two arms on the same start states, its paired
    bootstrap CI and (for 0/1 outcomes) the exact McNemar p. n = 0 raises."""
    a_arr, b_arr = _paired_arrays(a, b)
    r = paired_bootstrap(a_arr, b_arr, n_boot=n_boot, seed=seed, alpha=alpha)
    binary = np.isin(a_arr, (0.0, 1.0)).all() and np.isin(b_arr, (0.0, 1.0)).all()
    if binary:
        bb = int(((a_arr == 1) & (b_arr == 0)).sum())
        cc = int(((a_arr == 0) & (b_arr == 1)).sum())
        p = mcnemar_exact(bb, cc)
    else:
        bb = cc = -1
        p = float("nan")
    return EffectSize(r.mean_diff, r.lo, r.hi, float(a_arr.mean()), float(b_arr.mean()),
                      r.n, p, bb, cc)
