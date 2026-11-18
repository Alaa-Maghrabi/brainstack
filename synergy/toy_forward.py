"""Toy forward model: latent dynamics, surprise, a conformal alarm threshold (PLAN.md §4.7).

A STAND-IN for the ~15M forward model (needed for H4 only, built last), so notebook 09
can test the surprise contract now: predict the next latent from the current latent and
the action chunk; SURPRISE = the prediction error normalised by its nominal scale; the
alarm threshold is CONFORMALLY calibrated on nominal rollouts to a target false-alarm
rate, then scored on induced failures.

THE TOY WORLD (``ToyWorld``). A latent z in R^8 (what the frozen encoder would give)
driven by action chunks (H end-effector deltas of 3 numbers, flattened):

    z' = A z + B a + 0.3 tanh(C z) + process noise

stable A, fixed seed. Nothing here is a robot or a simulator. The four induced failures
carry the PLAN.md §6.5 names and act on the latent the way the real ones act on the
scene: ``knock_away`` (the state jumps), ``displace_transport`` (a smaller jump),
``slip_tilt`` (the actions lose most of their effect from then on),
``contact_loss_press`` (part of the state stops responding and decays).

THE MODEL (``fit``). Ridge regression on [1, z, a, tanh features]; a deliberately small
model that leaves a nominal residual, so false alarms are a real quantity to calibrate.

Splits: train (fit), calib (threshold), val (false-alarm and detection rates). A test
split raises (DECISIONS.md D11). Pure numpy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from synergy import splits

FAILURES = ("knock_away", "displace_transport", "slip_tilt", "contact_loss_press")   # = failures.FAILURE_TYPES[1:]
LATENT, ACTION, HORIZON = 8, 3, 4
_WORLD_SEED = 20261118


@dataclass
class Episode:
    z: np.ndarray                 # (T + 1, LATENT)
    a: np.ndarray                 # (T, HORIZON * ACTION)
    seed: int
    failure: str | None = None
    failure_step: int | None = None     # the first transition the failure affects


class ToyWorld:
    def __init__(self, process_noise: float = 0.02):
        rng = np.random.default_rng(_WORLD_SEED)
        q, _ = np.linalg.qr(rng.standard_normal((LATENT, LATENT)))
        self.A = q @ np.diag(rng.uniform(0.80, 0.97, LATENT)) @ q.T
        self.B = rng.standard_normal((LATENT, HORIZON * ACTION)) * 0.15
        self.C = rng.standard_normal((LATENT, LATENT)) * 0.5
        self.process_noise = process_noise

    def step(self, z, a, rng, gain: float = 1.0, dead=None):
        nxt = self.A @ z + gain * (self.B @ a) + 0.3 * np.tanh(self.C @ z)
        nxt = nxt + rng.standard_normal(LATENT) * self.process_noise
        if dead is not None:                       # these latent dims lost contact: they just decay
            nxt[dead] = 0.5 * z[dead]
        return nxt

    def rollout(self, split: str, k: int, steps: int = 40, failure: str | None = None) -> Episode:
        """Episode ``k`` of ``split`` (seed from ``splits.seed_for``). With ``failure``,
        it is injected at a random step in the middle half of the episode."""
        _require_non_test(split)
        if failure is not None and failure not in FAILURES:
            raise KeyError(f"unknown failure {failure!r}; one of {FAILURES}")
        seed = splits.seed_for(split, k)
        rng = splits.rng_for(seed, "toy_forward")
        frng = splits.rng_for(seed, "toy_forward_failure")
        t_fail = int(frng.integers(steps // 4, 3 * steps // 4)) if failure else None
        jump = frng.standard_normal(LATENT)
        jump /= np.linalg.norm(jump)
        z = rng.standard_normal(LATENT) * 0.5
        a = np.zeros(HORIZON * ACTION)
        zs, acts = [z], []
        gain, dead = 1.0, None
        for t in range(steps):
            a = 0.8 * a + 0.6 * rng.standard_normal(HORIZON * ACTION)        # smooth random chunks
            if failure and t >= t_fail:
                if failure == "slip_tilt":
                    gain = 0.2
                elif failure == "contact_loss_press":
                    dead = [0, 1, 2]
            z = self.step(z, a, rng, gain, dead)
            if failure and t == t_fail:
                if failure == "knock_away":
                    z = z + 1.0 * jump
                elif failure == "displace_transport":
                    z = z + 0.4 * jump
            zs.append(z)
            acts.append(a.copy())
        return Episode(np.asarray(zs), np.asarray(acts), seed, failure, t_fail)


def _require_non_test(split: str) -> None:
    if split not in splits.SPLITS:
        raise KeyError(f"unknown split {split!r}; one of {splits.SPLITS}")
    if split in splits.TEST_SPLITS:
        raise splits.SplitLeakError(
            f"refusing {split}: the forward-model toy rollouts exist for train / val / calib only; no test split "
            "is read or generated before PREREGISTRATION.md is approved (PLAN.md §3 rule 3, DECISIONS.md D11)")


def rollouts(world: ToyWorld, split: str, n: int, steps: int = 40, failure: str | None = None, first: int = 0):
    return [world.rollout(split, k, steps, failure) for k in range(first, first + n)]


# --------------------------------------------------------------------------- model
class RidgeForwardModel:
    """z' ~ W^T [1, z, a, tanh(P [z, a])]. ``n_inputs``: latent size + action-chunk size
    (default: the toy world's)."""

    def __init__(self, n_features: int = 32, seed: int = 0, n_inputs: int = LATENT + HORIZON * ACTION):
        rng = np.random.default_rng(seed)
        self._P = rng.standard_normal((n_inputs, n_features)) * 0.3
        self.W = None

    def _phi(self, z, a):
        za = np.concatenate([np.atleast_2d(z), np.atleast_2d(a)], axis=1)
        return np.concatenate([np.ones((len(za), 1)), za, np.tanh(za @ self._P)], axis=1)

    def predict(self, z, action_chunk) -> np.ndarray:
        return self._phi(z, action_chunk) @ self.W


def _pairs(episodes):
    z = np.concatenate([e.z[:-1] for e in episodes])
    a = np.concatenate([e.a for e in episodes])
    nxt = np.concatenate([e.z[1:] for e in episodes])
    return z, a, nxt


def fit(train_episodes, n_features: int = 32, ridge: float = 1e-3, seed: int = 0):
    """Fit on nominal training rollouts. Returns ``(model, scale)``: ``scale`` is the
    per-dimension residual std on the LAST fifth of the training episodes, which the
    regression does not see, so the scale is not flattered by the fit."""
    if any(e.failure for e in train_episodes):
        raise ValueError("the forward model is fitted on nominal rollouts only")
    if len(train_episodes) < 5:
        raise ValueError("need at least 5 training rollouts")
    cut = len(train_episodes) - max(1, len(train_episodes) // 5)
    z, a, nxt = _pairs(train_episodes[:cut])
    model = RidgeForwardModel(n_features, seed, n_inputs=z.shape[1] + a.shape[1])
    f = model._phi(z, a)
    model.W = np.linalg.solve(f.T @ f + ridge * len(f) * np.eye(f.shape[1]), f.T @ nxt)
    z, a, nxt = _pairs(train_episodes[cut:])
    scale = (nxt - model.predict(z, a)).std(axis=0) + 1e-9
    return model, scale


# --------------------------------------------------------------------------- surprise
def surprise(model, episode: Episode, scale) -> np.ndarray:
    """Per transition: the RMS over latent dimensions of (prediction error / nominal
    residual std). About 1 on a nominal step, whatever the latent's units."""
    err = episode.z[1:] - model.predict(episode.z[:-1], episode.a)
    return np.sqrt(((err / np.asarray(scale)) ** 2).mean(axis=1))


def conformal_threshold(nominal_scores, alpha: float) -> float:
    """The ceil((n + 1)(1 - alpha))-th smallest nominal score: a new nominal score
    exceeds it with probability <= alpha. +inf when n is too small for alpha."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    s = np.sort(np.asarray(nominal_scores, float))
    if s.size == 0:
        raise ValueError("calibration needs at least one nominal score")
    rank = math.ceil((s.size + 1) * (1.0 - alpha))
    return float("inf") if rank > s.size else float(s[rank - 1])


def calibrate(model, calib_episodes, scale, alpha: float, level: str = "episode") -> float:
    """Threshold from nominal calibration rollouts. ``level="episode"``: the score is an
    episode's MAXIMUM surprise, so alpha is the chance that a nominal episode raises any
    alarm (episodes are independent draws: the guarantee is exact). ``level="step"``:
    alpha is the per-step false-alarm rate (steps of an episode are correlated)."""
    if level not in ("episode", "step"):
        raise ValueError(f"level must be 'episode' or 'step', got {level!r}")
    if any(e.failure for e in calib_episodes):
        raise ValueError("the threshold is calibrated on nominal rollouts only")
    per = [surprise(model, e, scale) for e in calib_episodes]
    scores = [s.max() for s in per] if level == "episode" else np.concatenate(per)
    return conformal_threshold(scores, alpha)


def first_alarm(scores: np.ndarray, threshold: float) -> int | None:
    hit = np.flatnonzero(np.asarray(scores) > threshold)
    return int(hit[0]) if hit.size else None


def evaluate(model, episodes, scale, threshold: float, window: int | None = None) -> dict:
    """Alarms over a list of episodes. Nominal episode: ``false_alarms`` counts those
    with any alarm. Failure episode: DETECTED when the first alarm at or after the
    injection comes within ``window`` steps of it (any time when ``window`` is None);
    an alarm BEFORE the injection is counted in ``early_alarms`` and is not a detection
    of anything. ``delays`` are in steps from the injection."""
    out = {"n": len(episodes), "false_alarms": 0, "detected": 0, "early_alarms": 0, "delays": [],
           "step_alarms": 0, "steps": 0}
    for e in episodes:
        s = surprise(model, e, scale)
        if e.failure is None:
            out["false_alarms"] += int((s > threshold).any())
            out["step_alarms"] += int((s > threshold).sum())
            out["steps"] += len(s)
            continue
        out["early_alarms"] += int((s[:e.failure_step] > threshold).any())
        after = first_alarm(s[e.failure_step:], threshold)
        if after is not None and (window is None or after <= window):
            out["detected"] += 1
            out["delays"].append(after)
    return out


def as_real():
    """The toy behind the REAL MODULE entry-point shape (``contract.load_real``), for
    the unit test of that code path."""
    world = ToyWorld()
    model, scale = fit(rollouts(world, "train", 40))
    return {"model": model, "scale": scale, "calib": rollouts(world, "calib", 60),
            "val_nominal": rollouts(world, "val", 60),
            "val_failures": rollouts(world, "val", 20, failure="knock_away", first=1000)}


def tradeoff(model, calib_episodes, val_nominal, val_failures, scale, alphas, window: int | None = 5,
             level: str = "episode") -> list:
    """Detection against false alarms as the target rate moves: one row per alpha with
    the threshold, the nominal val episodes that alarmed, and the failures detected."""
    rows = []
    for alpha in alphas:
        thr = calibrate(model, calib_episodes, scale, alpha, level)
        nom = evaluate(model, val_nominal, scale, thr)
        det = evaluate(model, val_failures, scale, thr, window)
        rows.append({"alpha": float(alpha), "threshold": thr, "false_alarms": nom["false_alarms"], "n_nominal": nom["n"],
                     "detected": det["detected"], "n_failures": det["n"], "early_alarms": det["early_alarms"]})
    return rows


def fit_quality(model, episodes) -> dict:
    """R^2 of the one-step prediction, next to "the latent does not change"."""
    z, a, nxt = _pairs(episodes)
    total = ((nxt - nxt.mean(0)) ** 2).sum()
    return {"r2_model": float(1 - ((nxt - model.predict(z, a)) ** 2).sum() / total),
            "r2_persistence": float(1 - ((nxt - z) ** 2).sum() / total)}
