"""Coverage, set size and calibration error of the conformal sets, per split (PLAN.md §9.4).

For the rows of ONE split and a fitted ``conformal.Calibration``:

    coverage        fraction of rows whose true active set is inside the prediction set,
                    with the exact (Clopper-Pearson) binomial interval of
                    ``stats.coverage_ci`` (prereg open choice 11, default accepted in D17)
    cluster CI      when an ``episode`` column is given: a percentile bootstrap over
                    whole episodes, reported beside the binomial one, because the steps
                    of one episode are correlated and the binomial interval is then too
                    narrow (same choice 11)
    mean set size   mean |C|, with the histogram of |C| and the fraction of sets equal
                    to the true set
    ECE             ``stats.ece`` of the activation head over every (row, primitive)
                    pair: confidence p_k against the label "k is active", 15 equal-width
                    bins (choice 12, accepted in D17)

Nothing here fits anything, so any split may be reported, with one guard: a ``test_*``
split needs an approved prereg version (``splits.check_generation_allowed``, D11). The
default version is "none", so a test split raises unless the caller passes the approved
tag on purpose.

Pure stdlib + numpy.
"""

from __future__ import annotations

import numpy as np

from synergy import splits, stats
from synergy.selector import conformal

ECE_BINS = 15  # PREREGISTRATION.md open choice 12 (D17)
CI_ALPHA = 0.05  # 95% intervals (PLAN.md §6.4)


def cluster_bootstrap_ci(
    ok, episode, n_boot: int = 2000, seed: int = 0, alpha: float = CI_ALPHA
) -> tuple[float, float]:
    """Percentile CI of the per-row mean of ``ok`` when whole episodes are resampled."""
    ok = np.asarray(ok, dtype=float).ravel()
    ep = np.asarray(episode).ravel()
    if ok.size == 0 or ok.shape != ep.shape:
        raise ValueError(f"ok ({ok.size}) and episode ({ep.size}) must be the same non-zero length")
    _, inv = np.unique(ep, return_inverse=True)
    hits = np.bincount(inv, weights=ok)
    rows = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(rows), size=(int(n_boot), len(rows)))
    means = hits[pick].sum(1) / rows[pick].sum(1)
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi)


def split_report(
    p_active,
    active,
    cal: conformal.Calibration,
    split: str,
    prereg_version: str = "none",
    episode=None,
    n_bins: int = ECE_BINS,
    ci_alpha: float = CI_ALPHA,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """The report of one split (see the module text). ``split`` names the rows; a
    ``test_*`` name raises ``SplitLeakError`` without an approved ``prereg_version``."""
    splits.check_generation_allowed(split, prereg_version)
    p = np.asarray(p_active, dtype=float)
    act = np.asarray(active) > 0.5
    if p.ndim != 2 or p.shape != act.shape or len(p) == 0:
        raise ValueError(f"p_active {p.shape} and active {act.shape} must be the same (N > 0, K)")
    sets = conformal.prediction_sets(p, cal)
    ok = conformal.covered(sets, act)
    n, k = int(len(ok)), int(ok.sum())
    lo, hi = stats.coverage_ci(k, n, ci_alpha)
    size = sets.sum(1)
    target = 1.0 - cal.alpha
    out = {
        "split": split,
        "prereg": prereg_version,
        "n": n,
        "covered": k,
        "coverage": k / n,
        "coverage_ci": (lo, hi),
        "ci_method": f"clopper-pearson {100 * (1 - ci_alpha):.0f}%",
        "target": target,
        "below_target": hi < target,  # the whole interval is under 1 - alpha
        "mean_set_size": float(size.mean()),
        "set_size_hist": np.bincount(size, minlength=p.shape[1] + 1).tolist(),
        "empty_sets": int((size == 0).sum()),
        "exact_sets": float((sets == act).all(1).mean()),
        "mean_true_size": float(act.sum(1).mean()),
        "ece": stats.ece(p.ravel(), act.ravel().astype(float), n_bins),
        "ece_bins": int(n_bins),
        "alpha": cal.alpha,
        "q_hat": cal.q_hat,
        "n_calib": cal.n,
        "saturated": cal.saturated,
    }
    if episode is not None:
        out["episodes"] = int(len(np.unique(np.asarray(episode))))
        out["coverage_ci_cluster"] = cluster_bootstrap_ci(ok, episode, n_boot, seed, ci_alpha)
    return out


def report(
    model, tables: dict, cal: conformal.Calibration, prereg_version: str = "none", **kw
) -> dict:
    """``split_report`` for each ``{split: table}``; a table has ``X`` and ``active``
    (and optionally ``episode``, and a per-row ``split`` column that must agree with its
    key). ``model``: a ``contract.Selector``."""
    out = {}
    for split, data in tables.items():
        if "split" in data:
            tags = {
                t.decode() if isinstance(t, bytes) else str(t)
                for t in np.asarray(data["split"]).ravel()
            }
            if tags != {split}:
                raise splits.SplitLeakError(
                    f"table {split!r} holds rows tagged {sorted(tags)}: splits are never mixed"
                )
        out[split] = split_report(
            model.predict(data["X"])["p_active"],
            data["active"],
            cal,
            split,
            prereg_version,
            episode=data.get("episode"),
            **kw,
        )
    return out


def format_split(rep: dict) -> str:
    lo, hi = rep["coverage_ci"]
    line = (
        f"SELECTOR_COVERAGE: split={rep['split']} n={rep['n']} coverage={rep['coverage']:.4f} "
        f"({rep['covered']}/{rep['n']}, {rep['ci_method']} CI [{lo:.4f}, {hi:.4f}], target "
        f"{rep['target']:.2f}) mean_set_size={rep['mean_set_size']:.3f} "
        f"(true {rep['mean_true_size']:.3f}, empty {rep['empty_sets']}) "
        f"ece={rep['ece']:.4f} ({rep['ece_bins']} bins) q_hat={rep['q_hat']:.4f} "
        f"n_calib={rep['n_calib']}"
    )
    if "coverage_ci_cluster" in rep:
        clo, chi = rep["coverage_ci_cluster"]
        line += f" episode-cluster CI [{clo:.4f}, {chi:.4f}] over {rep['episodes']} episodes"
    if rep["saturated"]:
        line += " SATURATED (too few calibration rows: every set is the whole vocabulary)"
    return line


def format_report(reports: dict) -> str:
    return "\n".join(format_split(r) for r in reports.values())
