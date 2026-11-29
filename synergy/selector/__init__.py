"""synergy/selector/ — the Pilot C selector core (PLAN.md §4.6, §9.4; DECISIONS.md D18).

A small decision model with typed heads, split-conformal prediction sets over its
activation head, the decision rule they feed, and the rule-switching baseline.

    model        ``SelectorConfig`` (size: config), ``SelectorNet`` (multi-label activation,
                 softplus weights, p(task done), and §4.6's other heads, one network call
                 per decision), ``train`` (train rows; val rows pick the epoch), ``selector_report``
                 (parameters, FP16 weight memory, calls per decision), checkpoints,
                 ``SelectorAdapter`` (the ``contract.Selector`` view of a net)
    conformal    ``fit`` (calib rows only; q_hat = the ceil((n + 1)(1 - alpha))-th smallest
                 score), ``prediction_sets``, ``CompatTable`` + ``decide`` (run / blend /
                 escalate / none fits, gripper-state hard constraint)
    report       coverage with a binomial CI, mean set size and ECE per split
    rule_switch  the baseline: a fixed primitive order plus post-condition timeouts
    synth        synthetic rows with a known label process (offline tests only)

``model`` needs torch (the Isaac Lab image); THIS file, ``conformal``, ``report``,
``rule_switch`` and ``synth`` do not, so the package imports on the host, where
``contract.load_real("selector")`` looks for it.

``notebook_probe`` is the real-module entry point of ``synergy/contract.py``. It hands
notebook 08 a trained selector read from the checkpoint named by
``BRAINSTACK_SELECTOR_CKPT`` and its ``calib`` / ``val`` rows from the directory named
by ``BRAINSTACK_SELECTOR_DATA``; while either is unset it raises ``contract.NotReady``
(a SKIP in the notebook): the code is here, a trained Pilot C selector is not.
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path

import numpy as np

from synergy import contract, splits

CKPT_ENV = "BRAINSTACK_SELECTOR_CKPT"
DATA_ENV = "BRAINSTACK_SELECTOR_DATA"
_SUBMODULES = ("model", "conformal", "report", "rule_switch", "synth")
_HERE = Path(__file__).resolve().parent
METHOD_PATH = tuple(str(_HERE / name) for name in ("__init__.py", "model.py", "conformal.py"))


def __getattr__(name: str):
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def load_rows(directory, split: str) -> dict:
    """``<directory>/<split>.npz`` as a table (``X``, ``active``, per-row ``split``, and
    whatever else it holds). Only ``calib`` and ``val`` are read, and every row must
    carry that tag."""
    if split not in ("calib", "val"):
        raise splits.SplitLeakError(
            f"the notebook entry point reads calib and val only, not {split!r}"
        )
    path = Path(directory) / f"{split}.npz"
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    for key in ("X", "active", "split"):
        if key not in data:
            raise KeyError(f"{path}: no {key!r} array")
    tags = {str(t) for t in data["split"].ravel()}
    if tags != {split} or len(data["split"]) != len(data["X"]):
        raise splits.SplitLeakError(f"{path}: rows tagged {sorted(tags)}, expected only {split!r}")
    return data


def notebook_probe():
    """``{"model", "calib", "val", "sources"}`` for ``contract.load_real("selector")``."""
    ckpt, data = os.environ.get(CKPT_ENV), os.environ.get(DATA_ENV)
    if not ckpt or not data:
        raise contract.NotReady(
            f"synergy.selector has no trained Pilot C checkpoint yet (set {CKPT_ENV} to one "
            f"and {DATA_ENV} to the directory holding its calib.npz and val.npz)"
        )
    from synergy.selector import model

    net, _ = model.load_checkpoint(ckpt)
    return {
        "model": model.SelectorAdapter(net),
        "calib": load_rows(data, "calib"),
        "val": load_rows(data, "val"),
        "sources": list(METHOD_PATH),
    }
