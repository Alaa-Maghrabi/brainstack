#!/usr/bin/env python3
"""Offline tests for synergy/stats.py (no GPU, numpy only): every function against
known values plus its n = 0 / edge behaviour.

    python3 synergy/test_stats_offline.py

Reference values were computed independently (closed forms, or scipy.stats on the dev
host: binomtest, beta.ppf); scipy is NOT needed to run this suite.
"""

from __future__ import annotations

import ast
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from synergy import stats  # noqa: E402


def _raises(exc, fn, *a, **kw) -> bool:
    try:
        fn(*a, **kw)
    except exc:
        return True
    return False


def _close(x, y, tol=1e-4) -> bool:
    return abs(x - y) <= tol


# =========================================================================== Wilson
def test_wilson_known_values():
    assert stats.wilson_ci(0, 50)[0] == 0.0
    assert stats.wilson_ci(50, 50)[1] == 1.0
    lo, hi = stats.wilson_ci(25, 50)
    assert _close(lo, 0.3664) and _close(hi, 0.6336), (lo, hi)
    # matches isaaclab/lift_eval.py's 95 % Wilson (49/50 published for the stock lift)
    lo, hi = stats.wilson_ci(49, 50)
    assert _close(lo, 0.895046, 1e-6) and _close(hi, 0.996461, 1e-6), (lo, hi)
    # k=0: upper = z^2 / (n + z^2)
    z2 = 1.959963984540054 ** 2
    assert _close(stats.wilson_ci(0, 50)[1], z2 / (50 + z2), 1e-12)
    # wider at 99 %
    assert stats.wilson_ci(25, 50, alpha=0.01)[0] < stats.wilson_ci(25, 50)[0]


def test_wilson_edges():
    assert _raises(ValueError, stats.wilson_ci, 0, 0)
    assert _raises(ValueError, stats.wilson_ci, 3, 2)
    assert _raises(ValueError, stats.wilson_ci, -1, 2)
    assert _raises(ValueError, stats.wilson_ci, 1, 2, alpha=0.0)
    assert stats.wilson_ci(1, 1) == (stats.wilson_ci(1, 1)[0], 1.0)


# =========================================================================== paired bootstrap
def test_paired_bootstrap_known_values():
    r = stats.paired_bootstrap([1] * 20, [0] * 20)
    assert (r.mean_diff, r.lo, r.hi) == (1.0, 1.0, 1.0), r
    r = stats.paired_bootstrap([1, 0, 1, 0], [1, 0, 1, 0])
    assert (r.mean_diff, r.lo, r.hi) == (0.0, 0.0, 0.0), r
    # 30/50 A-only, 0 B-only: diffs are 0/1 with mean 0.6; the bootstrap CI ~ normal CI
    a = np.array([1] * 30 + [0] * 20)
    b = np.zeros(50)
    r = stats.paired_bootstrap(a, b, n_boot=20000, seed=1)
    se = math.sqrt(0.6 * 0.4 / 50)
    assert r.mean_diff == 0.6 and r.n == 50 and r.n_boot == 20000
    assert _close(r.lo, 0.6 - 1.96 * se, 0.03) and _close(r.hi, 0.6 + 1.96 * se, 0.03), r
    assert r.lo < r.mean_diff < r.hi


def test_paired_bootstrap_is_deterministic_and_paired():
    rng = np.random.default_rng(7)
    a = rng.integers(0, 2, 40)
    b = rng.integers(0, 2, 40)
    r1 = stats.paired_bootstrap(a, b, n_boot=2000, seed=3)
    r2 = stats.paired_bootstrap(a, b, n_boot=2000, seed=3)
    r3 = stats.paired_bootstrap(a, b, n_boot=2000, seed=4)
    assert r1 == r2 and (r1.lo, r1.hi) != (r3.lo, r3.hi)
    # pairing matters: identical arms -> zero-width CI even though each arm varies
    r = stats.paired_bootstrap(a, a, n_boot=500)
    assert (r.lo, r.hi) == (0.0, 0.0)
    # float outcomes are accepted
    r = stats.paired_bootstrap([0.5, 0.7, 0.9], [0.4, 0.6, 0.8], n_boot=200)
    assert _close(r.mean_diff, 0.1, 1e-12) and _close(r.lo, 0.1, 1e-12) and _close(r.hi, 0.1, 1e-12)


def test_paired_bootstrap_edges():
    assert _raises(ValueError, stats.paired_bootstrap, [], [])
    assert _raises(ValueError, stats.paired_bootstrap, [1, 0], [1])
    assert _raises(ValueError, stats.paired_bootstrap, [1], [0], n_boot=0)
    assert _raises(ValueError, stats.paired_bootstrap, [float("nan")], [0])
    r = stats.paired_bootstrap([1], [0], n_boot=10)  # n = 1 is allowed, degenerate CI
    assert (r.mean_diff, r.lo, r.hi) == (1.0, 1.0, 1.0)


# =========================================================================== McNemar
def test_mcnemar_known_values():
    assert stats.mcnemar_exact(0, 0) == 1.0
    assert stats.mcnemar_exact(10, 0) == 0.001953125
    assert stats.mcnemar_exact(0, 10) == 0.001953125
    assert stats.mcnemar_exact(5, 5) == 1.0
    # scipy.stats.binomtest(2, 12, 0.5).pvalue == 0.03857421875 (= 2 * 79 / 4096)
    assert stats.mcnemar_exact(10, 2) == 0.03857421875
    assert stats.mcnemar_exact(1, 0) == 1.0
    # large n stays finite (2 * 2^-2000 underflows to 0.0); scipy binomtest(400, 1000) = 2.728464e-10
    assert 0.0 <= stats.mcnemar_exact(2000, 0) < 1e-300
    assert _close(stats.mcnemar_exact(600, 400), 2.728464e-10, 1e-15)


def test_mcnemar_edges():
    assert _raises(ValueError, stats.mcnemar_exact, -1, 0)
    assert _raises(ValueError, stats.mcnemar_exact, 1.5, 0)


# =========================================================================== coverage (Clopper-Pearson)
def test_coverage_ci_known_values():
    # closed forms at the edges: k=0 -> hi = 1 - (a/2)^(1/n); k=n -> lo = (a/2)^(1/n)
    lo, hi = stats.coverage_ci(0, 10)
    assert lo == 0.0 and _close(hi, 1 - 0.025 ** 0.1, 1e-9), hi
    lo, hi = stats.coverage_ci(10, 10)
    assert hi == 1.0 and _close(lo, 0.025 ** 0.1, 1e-9), lo
    # scipy.stats.beta.ppf: (5, 10) -> (0.187086, 0.812914); (90, 100) -> (0.823777, 0.950995)
    lo, hi = stats.coverage_ci(5, 10)
    assert _close(lo, 0.187086, 1e-6) and _close(hi, 0.812914, 1e-6), (lo, hi)
    lo, hi = stats.coverage_ci(90, 100)
    assert _close(lo, 0.823777, 1e-6) and _close(hi, 0.950995, 1e-6), (lo, hi)
    # Clopper-Pearson is never narrower than Wilson here
    w = stats.wilson_ci(90, 100)
    assert lo <= w[0] and hi >= w[1]


def test_coverage_holds_target():
    assert stats.coverage_holds(90, 100)               # 0.9 inside (0.824, 0.951)
    assert stats.coverage_holds(450, 500, target=0.9)
    assert not stats.coverage_holds(400, 500)          # 0.80 observed: CI ~ (0.762, 0.835)
    assert not stats.coverage_holds(500, 500)          # 1.0 observed: lo ~ 0.9926 > 0.9
    assert _raises(ValueError, stats.coverage_holds, 9, 10, target=1.0)


def test_coverage_edges():
    assert _raises(ValueError, stats.coverage_ci, 0, 0)
    assert _raises(ValueError, stats.coverage_ci, 11, 10)
    assert _raises(ValueError, stats.coverage_holds, 0, 0)


# =========================================================================== ECE
def test_ece_known_values():
    # perfectly calibrated: conf 0.25 with 1/4 right, conf 0.75 with 3/4 right
    conf = [0.25] * 4 + [0.75] * 4
    corr = [1, 0, 0, 0] + [1, 1, 1, 0]
    assert stats.ece(conf, corr) == 0.0
    assert stats.ece([1.0] * 10, [1, 0] * 5) == 0.5
    assert stats.ece([1.0, 1.0], [1, 1]) == 0.0
    # two bins of weight 1/2: |0 - 0.9| and |1 - 0.1| -> 0.9
    assert _close(stats.ece([0.9, 0.1], [0, 1]), 0.9, 1e-12)
    # binning: one bin merges 0.05 and 0.95 -> |0.5 - 0.5| = 0
    assert stats.ece([0.05, 0.95], [0, 1], n_bins=1) == 0.0
    assert _close(stats.ece([0.05, 0.95], [0, 1], n_bins=10), 0.05, 1e-12)
    # confidence 0.0 and 1.0 both land in a bin
    assert _close(stats.ece([0.0, 1.0], [0, 1]), 0.0, 1e-12)


def test_ece_edges():
    assert _raises(ValueError, stats.ece, [], [])
    assert _raises(ValueError, stats.ece, [0.5], [1, 0])
    assert _raises(ValueError, stats.ece, [1.2], [1])
    assert _raises(ValueError, stats.ece, [0.5], [0.5])
    assert _raises(ValueError, stats.ece, [0.5], [1], n_bins=0)


# =========================================================================== effect size
def test_effect_size_known_values():
    # 10 A-only, 0 B-only, 30 both, 10 neither on 50 start states
    a = [1] * 10 + [1] * 30 + [0] * 10
    b = [0] * 10 + [1] * 30 + [0] * 10
    e = stats.effect_size(a, b, n_boot=5000)
    assert e.risk_difference == 0.2 and e.p_a == 0.8 and e.p_b == 0.6 and e.n == 50
    assert (e.b, e.c) == (10, 0) and e.mcnemar_p == 0.001953125
    assert 0.0 < e.lo < 0.2 < e.hi, e
    r = stats.paired_bootstrap(a, b, n_boot=5000)
    assert (e.lo, e.hi) == (r.lo, r.hi)
    f = stats.effect_size([0.5, 0.2], [0.1, 0.1], n_boot=100)
    assert math.isnan(f.mcnemar_p) and (f.b, f.c) == (-1, -1) and _close(f.risk_difference, 0.25, 1e-12)


def test_effect_size_edges():
    assert _raises(ValueError, stats.effect_size, [], [])
    assert _raises(ValueError, stats.effect_size, [1, 1], [1])
    e = stats.effect_size([1, 0], [1, 0], n_boot=100)
    assert (e.risk_difference, e.lo, e.hi, e.mcnemar_p) == (0.0, 0.0, 0.0, 1.0)


# =========================================================================== hygiene
def test_stats_imports_only_stdlib_and_numpy():
    allowed = {"__future__", "math", "statistics", "typing", "numpy"}
    tree = ast.parse((HERE / "stats.py").read_text())
    for node in ast.walk(tree):
        mods = ([a.name for a in node.names] if isinstance(node, ast.Import)
                else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
        for mod in mods:
            assert mod.split(".")[0] in allowed, f"stats.py imports {mod}"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  FAIL  {fn.__name__}: {type(exc).__name__}: {exc}")
        else:
            print(f"  ok    {fn.__name__}")
    print(f"\nsynergy stats offline: {failed} failed, {len(tests) - failed} passed, 0 skipped")
    sys.exit(1 if failed else 0)
