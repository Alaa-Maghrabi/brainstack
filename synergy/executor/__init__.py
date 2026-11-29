"""synergy/executor/ — the Pilot B executor core (PLAN.md §4.5, §9.3; DECISIONS.md D18).

One conditional flow-matching network v_phi(a_tau, tau | o, k, theta) over 16-step
task-space action chunks, distilled from per-primitive teachers with DAgger, and the
three fusion operators that combine concurrent primitives.

    model    ``ExecutorConfig`` (size, condition dropout, Euler steps: all config),
             ``ExecutorNet``, ``flow_matching_loss``, ``executor_report`` (parameters,
             FP16 weight memory, network calls per chunk), checkpoints, ``FieldAdapter``
             (the ``contract.VelocityField`` view of a net, for notebook 07)
    sample   Euler integration of one primitive (or the null) into an action chunk
    fusion   F1 / F2 / F3 exactly as PLAN.md §4.5, every active primitive plus the null
             in ONE network call per Euler step, and fixed weight schedules
    dagger   the DAgger loop over ``teacher(obs, k, theta)`` and env reset / step callables
    toy      a 2-D point mass with two scripted primitives (offline tests only)
    track    the ``scripts/track.sh log`` argv of a run (MLflow ``synergy/w3/<name>``)

The submodules need torch (the Isaac Lab image); THIS file does not, so the package
imports on the host, where ``contract.load_real("executor")`` looks for it.

``notebook_probe`` is the real-module entry point of ``synergy/contract.py``. It hands
notebook 07 a trained executor read from the checkpoint named by
``BRAINSTACK_EXECUTOR_CKPT``; while that is unset it raises ``contract.NotReady`` (a
SKIP in the notebook): the code is here, a trained Pilot B executor is not.
"""

from __future__ import annotations

import importlib
import os

from synergy import contract

CKPT_ENV = "BRAINSTACK_EXECUTOR_CKPT"
_SUBMODULES = ("model", "sample", "fusion", "dagger", "toy", "track")


def __getattr__(name: str):
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def notebook_probe():
    """``(field, probe)`` for ``contract.load_real("executor")``: a
    ``contract.VelocityField`` over the flattened, normalised chunk and a
    ``toy_executor.FusionProbe`` read from the checkpoint. The checkpoint must come
    from train / val data and its probe pair must not be a held-out pair (notebook 07
    refuses one)."""
    path = os.environ.get(CKPT_ENV)
    if not path:
        raise contract.NotReady(
            f"synergy.executor has no trained Pilot B checkpoint yet (set {CKPT_ENV} to one)"
        )
    from synergy.executor import model

    net, ckpt = model.load_checkpoint(path)
    if not ckpt.get("probe"):
        raise ValueError(
            f"{path}: the checkpoint has no 'probe' entry (model.save_checkpoint(probe=...))"
        )
    return model.FieldAdapter(net), model.probe_from_dict(ckpt["probe"])
