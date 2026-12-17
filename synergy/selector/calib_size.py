"""How many calibration episodes does the selector need? (Pilot C, DECISIONS.md D50)

The split-conformal threshold is refitted on many random subsets of the ``calib``
episodes and each is judged on the SAME ``val`` episodes. Two calibrators, because the
decisions of one episode are correlated:

    rows      one score per decision (PREREGISTRATION.md §3.2 as written): aims at 90 % of
              the DECISIONS covered
    episodes  one score per episode, the largest of its decisions: aims at 90 % of the
              EPISODES with every decision covered; its scores are exchangeable

Subsets are drawn the way a dataset of that size is planned: whole manifest blocks (one
episode per family and object size), so every subset has the pool's family mix; half a
block is one episode per family. The spread over subsets is what a user who generates ONE
calib set of that size is exposed to. Subsets of more than half the pool overlap heavily:
their spread is too small and ``overlap`` says so.

``failure_rates`` does the same job for the failure head: thresholds at several target
false-alarm rates from nominal calib episodes, judged on val.

Pure numpy.
"""

from __future__ import annotations

import numpy as np

from synergy import splits, stats
from synergy.selector import conformal

CALIBRATORS = ("rows", "episodes")
FLOOR = 0.85  # H2's own margin (PREREGISTRATION.md §5.1): more than 5 points under 0.90 is a miss
SIZE_SLACK = 0.05  # mean set size may be this much (relative) above the largest subset's
DELTAS = (0.01, 0.02, 0.05, 0.10, 0.20)
DETECT_S = 1.0  # s after the injection within which an alarm counts as a detection
DETECT_MIN = 0.90


class Scored:
    """The running decisions of one split with a model's probabilities, grouped by episode."""

    def __init__(self, p_active, active, episode, split):
        self.p = np.asarray(p_active, dtype=float)
        self.active = np.asarray(active) > 0.5
        self.split = np.asarray(split)
        if not len(self.p) == len(self.active) == len(episode) == len(self.split) or not len(
            self.p
        ):
            raise ValueError("p_active, active, episode and split must be the same non-zero length")
        if not self.active.any(1).all():
            raise ValueError("a row with an empty active set is always covered: leave it out")
        self.seeds, self.ep = np.unique(np.asarray(episode), return_inverse=True)
        self.score = conformal.nonconformity(self.p, self.active)
        self.rows = np.bincount(self.ep)
        self.ep_score = np.zeros(len(self.seeds))
        np.maximum.at(self.ep_score, self.ep, self.score)


def blocks_of(seeds, families: int, instances: int = 2) -> np.ndarray:
    """(B, families, instances) episode indices (into sorted ``seeds``) of the manifest
    blocks: consecutive seeds, ``instances`` per family."""
    s = np.sort(np.asarray(seeds))
    n = families * instances
    if len(s) % n or (np.diff(s) != 1).any():
        raise ValueError(f"{len(s)} seeds are not whole, gap-free blocks of {n}")
    return np.arange(len(s)).reshape(-1, families, instances)


def draw(rng, blocks: np.ndarray, size: int) -> np.ndarray:
    """``size`` episode indices: whole blocks, or half of one (one episode per family)."""
    n = blocks.shape[1] * blocks.shape[2]
    if size == blocks.shape[1]:
        b = blocks[rng.integers(len(blocks))]
        return b[np.arange(len(b)), rng.integers(b.shape[1], size=len(b))]
    if size % n or not 0 < size // n <= len(blocks):
        raise ValueError(
            f"size {size} is not a half block ({blocks.shape[1]}) or whole blocks of {n}"
        )
    return blocks[rng.permutation(len(blocks))[: size // n]].ravel()


def fit(cal: Scored, take: np.ndarray, how: str, alpha: float) -> conformal.Calibration:
    """The threshold from the episodes ``take`` (indices into ``cal.seeds``)."""
    conformal.require_calib(cal.split, len(cal.score))
    if how == "rows":
        return conformal.conformal_quantile(cal.score[np.isin(cal.ep, take)], alpha)
    if how == "episodes":
        return conformal.conformal_quantile(cal.ep_score[take], alpha)
    raise ValueError(f"calibrator must be one of {CALIBRATORS}, got {how!r}")


def judge(val: Scored, q_hat: float, weight: np.ndarray | None = None) -> dict:
    """Coverage and set size on val. ``weight``: how often each episode counts (a
    bootstrap resample); None = once."""
    w = np.ones(len(val.seeds)) if weight is None else np.asarray(weight, float)
    size = conformal.prediction_sets(val.p, q_hat).sum(1)
    ok = val.score <= q_hat
    rw = w[val.ep]
    return {
        "row_coverage": float((ok * rw).sum() / rw.sum()),
        "episode_coverage": float(((val.ep_score <= q_hat) * w).sum() / w.sum()),
        "set_size": float((size * rw).sum() / rw.sum()),
        "empty": float(((size == 0) * rw).sum() / rw.sum()),
        "multi": float(((size > 1) * rw).sum() / rw.sum()),
    }


def _q(x, *levels) -> list[float]:
    return [float(v) for v in np.quantile(np.asarray(x, float), levels)]


def curve(
    cal: Scored,
    val: Scored,
    blocks: np.ndarray,
    sizes,
    n_subsets: int = 500,
    seed: int = 0,
    alpha: float = conformal.PREREG_ALPHA,
) -> list[dict]:
    """One record per (calibrator, size). Per metric: the mean over subsets, ``subset_90``
    = the 5th-95th percentile over subsets on the fixed val episodes, ``total_95`` = the
    2.5th-97.5th percentile when the val episodes are resampled too."""
    out = []
    n_ep = len(cal.seeds)
    for how in CALIBRATORS:
        for size in sizes:
            rng = np.random.default_rng([seed, CALIBRATORS.index(how), int(size)])
            res, boot, cals = [], [], []
            for _ in range(n_subsets):
                c = fit(cal, draw(rng, blocks, int(size)), how, alpha)
                cals.append(c)
                res.append(judge(val, c.q_hat))
                w = np.bincount(
                    rng.integers(len(val.seeds), size=len(val.seeds)), minlength=len(val.seeds)
                )
                boot.append(judge(val, c.q_hat, w))
            target = "row_coverage" if how == "rows" else "episode_coverage"
            cov = np.array([r[target] for r in res])
            rec = {
                "calibrator": how,
                "episodes": int(size),
                "scores": float(np.mean([c.n for c in cals])),
                "subsets": int(n_subsets),
                "overlap": bool(size > n_ep / 2),
                "target": target,
                "saturated": float(np.mean([c.saturated for c in cals])),
                "q_hat": _q([min(c.q_hat, 1.0) for c in cals], 0.05, 0.5, 0.95),
                "below_090": float((cov < 1 - alpha).mean()),
                "below_floor": float((cov < FLOOR).mean()),
            }
            for k in res[0]:
                x = [r[k] for r in res]
                rec[k] = {
                    "mean": float(np.mean(x)),
                    "subset_90": _q(x, 0.05, 0.95),
                    "total_95": _q([b[k] for b in boot], 0.025, 0.975),
                }
            out.append(rec)
    return out


def recommend(records: list[dict]) -> dict:
    """The rule of D50: the smallest size at which, for BOTH calibrators, no subset is
    saturated, the 5th percentile over subsets of the calibrator's own coverage is at least
    ``FLOOR``, and the mean set size is at most ``SIZE_SLACK`` above the largest size's.
    ``episodes`` is None when no size passes."""
    sizes = sorted({r["episodes"] for r in records})
    by = {(r["calibrator"], r["episodes"]): r for r in records}
    checks, pick = {}, None
    for n in sizes:
        bad = []
        for how in CALIBRATORS:
            r, ref = by[how, n], by[how, sizes[-1]]
            if r["saturated"] > 0:
                bad.append(f"{how}: saturated in {r['saturated']:.3f} of the subsets")
            if r[r["target"]]["subset_90"][0] < FLOOR:
                bad.append(
                    f"{how}: 5th percentile of coverage {r[r['target']]['subset_90'][0]:.3f} < {FLOOR}"
                )
            if r["set_size"]["mean"] > (1 + SIZE_SLACK) * ref["set_size"]["mean"]:
                bad.append(
                    f"{how}: mean set size {r['set_size']['mean']:.3f} vs {ref['set_size']['mean']:.3f}"
                )
        checks[n] = bad
        if not bad and pick is None:
            pick = n
    return {"episodes": pick, "failed_checks": checks}


# --------------------------------------------------------------------------- calibration error
def weighted_ece(p, y, w, n_bins: int = 15) -> float:
    """``stats.ece`` with a weight per value."""
    p, y, w = (np.asarray(x, float).ravel() for x in (p, y, w))
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    return float(np.abs(np.bincount(b, w * (p - y), n_bins)).sum() / w.sum())


def ece_report(val: Scored, n_boot: int = 1000, seed: int = 0) -> dict:
    """ECE of the activation head over every (decision, primitive) pair: each decision
    counts once, or each episode counts once; 95 % intervals resample episodes."""
    k = val.p.shape[1]
    y = val.active.astype(float)
    per_row = {"decisions": np.ones(len(val.seeds)), "episodes": 1.0 / val.rows}
    rng = np.random.default_rng(seed)
    picks = [
        np.bincount(rng.integers(len(val.seeds), size=len(val.seeds)), minlength=len(val.seeds))
        for _ in range(n_boot)
    ]
    out = {"stats_ece": float(stats.ece(val.p.ravel(), y.ravel(), 15))}
    for name, w in per_row.items():

        def one(m, w=w):
            return weighted_ece(val.p, y, np.repeat((w * m)[val.ep], k))

        out[name] = {
            "ece": one(np.ones(len(val.seeds))),
            "ci95": _q([one(m) for m in picks], 0.025, 0.975),
        }
    return out


# --------------------------------------------------------------------------- failure head
def alarm_scores(p_failing, episode, use=None) -> dict[int, float]:
    """seed -> the largest p(failing) over the episode's decisions (``use``: a row mask)."""
    p, ep = np.asarray(p_failing, float), np.asarray(episode)
    keep = np.ones(len(p), bool) if use is None else np.asarray(use, bool)
    return {int(s): float(p[keep & (ep == s)].max(initial=0.0)) for s in np.unique(ep)}


def failure_rates(cal: dict, val: dict, dt: float = 0.02, deltas=DELTAS) -> dict:
    """``cal`` / ``val``: {"p": p_failing, "episode", "step", "running", "failing", "split",
    "facts"}. The
    threshold for a target false-alarm rate d is the split-conformal quantile of the per-episode
    maximum over NOMINAL calib episodes (no failure scheduled, no object lost), so a new nominal
    episode raises an alarm with probability at most d. An alarm is p_failing > threshold.
    On val: false alarms per nominal episode; ``visible_val`` = injected failures with at least one
    decision labelled failing (a short contact loss can fall between two decisions); detections = an alarm on a decision from the
    injection to ``DETECT_S`` later; early = an alarm before the injection."""
    conformal.require_calib(cal["split"], len(cal["p"]))
    if set(np.unique(val["split"])) != {"val"}:
        raise splits.SplitLeakError("failure thresholds are judged on val only")

    def nominal(t):
        return [
            f["seed"]
            for f in t["facts"]
            if f["failure_type"] == "none" and f["recoveries_started"] == 0
        ]

    top = alarm_scores(cal["p"], cal["episode"], cal["running"])
    ref = np.array([top[s] for s in nominal(cal)])
    val_top = alarm_scores(val["p"], val["episode"], val["running"])
    nom = np.array([val_top[s] for s in nominal(val)])
    hit = [f for f in val["facts"] if f["failure_step"] >= 0 and f["lost_after"]]
    seen_failing = val["failing"] > 0.5  # a decision taken while the touch is gone
    visible = sum(bool((seen_failing & (val["episode"] == f["seed"])).any()) for f in hit)
    out = {
        "nominal_calib": len(ref),
        "nominal_val": len(nom),
        "injected_val": len(hit),
        "visible_val": visible,
        "rates": [],
    }
    for d in deltas:
        c = conformal.conformal_quantile(ref, d)
        seen, early, delay, by_type = 0, 0, [], {}
        for f in hit:
            rows = (val["episode"] == f["seed"]) & val["running"]
            alarm = val["step"][rows & (val["p"] > c.q_hat)]
            t = (alarm[alarm >= f["failure_step"]] - f["failure_step"]) * dt
            ok = bool(len(t) and t.min() <= DETECT_S + 1e-9)
            seen += ok
            early += bool((alarm < f["failure_step"]).any())
            if ok:
                delay.append(float(t.min()))
            a = by_type.setdefault(f["failure_type"], [0, 0])
            a[0] += ok
            a[1] += 1
        k = int((nom > c.q_hat).sum())
        out["rates"].append(
            {
                "target": d,
                "threshold": min(c.q_hat, 1.0),
                "saturated": c.saturated,
                "false_alarm": k / len(nom),
                "false_alarm_ci": list(stats.wilson_ci(k, len(nom))),
                "detected": seen / len(hit),
                "detected_ci": list(stats.wilson_ci(seen, len(hit))),
                "early": early / len(hit),
                "delay_s_median": float(np.median(delay)) if delay else None,
                "by_type": by_type,
            }
        )
    good = [r for r in out["rates"] if r["detected"] >= DETECT_MIN]
    if good:  # D50: the smallest target that detects enough
        out["recommended"], out["reached"] = good[0]["target"], True
    else:
        best = max(out["rates"], key=lambda r: r["detected"] - r["false_alarm"])
        out["recommended"], out["reached"] = best["target"], False
    return out
