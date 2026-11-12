#!/usr/bin/env python3
"""The Jetson memory budget, enforced on the desktop GPU (ENVIRONMENT.md, "Edge measurement protocol").

`--edge-budget` (env BRAINSTACK_EDGE_BUDGET=1) on `serve_policy.py`,
`eval_libero.py` and the reasoner means:

  1. `torch.cuda.set_per_process_memory_fraction(12.5/32)` is called BEFORE the
     model is loaded (`apply`). The fraction is of the device's total memory, so
     on the 32 GB RTX 5090 the process may hold about 12.4 GiB — the share of a
     16 GB Orin NX that is left for the models. The cap is PER PROCESS and binds
     torch's caching allocator only: two capped processes (the reasoner and the
     policy server) are capped separately, and memory another library takes
     outside torch is not counted. Co-residency is E4 and is measured on the
     Jetson, not emulated here.
  2. Batch size 1 (`require_batch_one`, `force_one`) and one request at a time
     (`SingleFlight`).
  3. An out-of-memory error under the cap is a RESULT, not a failure to work
     around: `run` raises `DoesNotFit` carrying a record with
     `fits_jetson_budget: false`. Nothing here ever raises the cap or retries.

This module caps memory. It does not make the 5090 a Jetson: a latency measured
under the cap is still a desktop latency (`device=rtx5090`, see edge_recorder.py).

stdlib only — torch is handed in by the caller, so the offline test drives the
whole cap/OOM path with a fake (`groot/test_edge_offline.py`).
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Callable

JETSON_BUDGET_GIB = 12.5
REFERENCE_GIB = 32.0
FRACTION = JETSON_BUDGET_GIB / REFERENCE_GIB  # 0.390625
ENV = "BRAINSTACK_EDGE_BUDGET"
# "The run completed and the answer is: does not fit." Distinct from 1 (the run
# failed) and 2 (a precondition was missing), so no wrapper mistakes it for either.
EXIT_DOES_NOT_FIT = 3
# Orin-supported precisions only; the 5090 can run these two, the Jetson cannot.
FORBIDDEN_PRECISIONS = ("fp8", "fp4")


class EdgeBudgetError(RuntimeError):
    """The budget cannot be enforced as asked (no CUDA device, a forbidden precision)."""


class BatchNotOne(EdgeBudgetError):
    """An edge-budget request carried a batch larger than one."""


class Busy(EdgeBudgetError):
    """A second request arrived while one was in flight."""


class DoesNotFit(RuntimeError):
    """An OOM under the cap. `.record` is the budget record with fits_jetson_budget false."""

    def __init__(self, record: dict) -> None:
        self.record = record
        oom = record.get("oom") or {}
        super().__init__(f"does not fit the {JETSON_BUDGET_GIB} GiB Jetson budget: OOM during "
                         f"{oom.get('stage')} ({oom.get('type')})")


def env_enabled(environ: dict | None = None) -> bool:
    value = (os.environ if environ is None else environ).get(ENV, "")
    return value.strip().lower() in ("1", "true", "yes", "on")


def add_argument(ap) -> None:
    ap.add_argument("--edge-budget", action="store_true", default=env_enabled(),
                    help=f"enforce the Jetson budget (env {ENV}=1): torch.cuda.set_per_process_memory_fraction"
                         f"({JETSON_BUDGET_GIB}/{REFERENCE_GIB:.0f}) before the model load, batch 1, one request "
                         "at a time; an OOM is recorded as fits_jetson_budget=false (exit "
                         f"{EXIT_DOES_NOT_FIT}), never retried with a larger cap")


def disabled() -> dict:
    return {"enabled": False, "fits_jetson_budget": None}


def apply(torch: Any, device: int = 0) -> dict:
    """Set the cap. Call BEFORE the model is loaded; returns the budget record (fits not yet known)."""
    if not torch.cuda.is_available():
        raise EdgeBudgetError("--edge-budget needs a CUDA device: the cap is a torch.cuda setting and "
                              "cannot be enforced on CPU")
    torch.cuda.set_per_process_memory_fraction(FRACTION, device)
    _free, total = torch.cuda.mem_get_info(device)
    return {
        "enabled": True,
        "fraction": FRACTION,
        "budget_gib": JETSON_BUDGET_GIB,
        "reference_gib": REFERENCE_GIB,
        "device_total_gib": round(total / 2**30, 3),
        "cap_gib": round(FRACTION * total / 2**30, 3),
        "batch_size": 1,
        "max_concurrent_requests": 1,
        "scope": "per process, torch caching allocator",
        "fits_jetson_budget": None,
        "retried_with_larger_cap": False,
        "applied_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def is_oom(exc: BaseException) -> bool:
    """torch.OutOfMemoryError (any torch version), or a RuntimeError that says so. No torch import."""
    if any(c.__name__ == "OutOfMemoryError" for c in type(exc).__mro__):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def says_oom(message: str) -> bool:
    """The same judgement on an error that crossed the wire as text (a server's {"error": ...})."""
    return "out of memory" in (message or "").lower()


def fits(budget: dict | None) -> dict:
    """The record of a capped run that finished: fits_jetson_budget true (unchanged when not enabled)."""
    if not budget or not budget.get("enabled"):
        return disabled()
    return {**budget, "fits_jetson_budget": True}


def does_not_fit(budget: dict, exc: BaseException | str, stage: str) -> dict:
    return {**budget, "fits_jetson_budget": False, "retried_with_larger_cap": False,
            "oom": {"stage": stage,
                    "type": exc if isinstance(exc, str) else type(exc).__name__,
                    "message": ("" if isinstance(exc, str) else str(exc))[:500]}}


def run(budget: dict | None, stage: str, fn: Callable[[], Any]) -> Any:
    """`fn()` once. Under an enabled budget an OOM becomes `DoesNotFit`; anything else passes through."""
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001
        if budget and budget.get("enabled") and is_oom(exc):
            raise DoesNotFit(does_not_fit(budget, exc, stage)) from exc
        raise


def write_record(path: str, record: dict) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    doc = {**record, "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    tmp = f"{path}.tmp"
    with open(tmp, "w") as fh:
        json.dump(doc, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, path)
    return path


def read_record(path: str | None, newer_than: float | None = None) -> dict | None:
    """The record at `path`, or None when it is absent, unreadable, or older than `newer_than` (a stale run's)."""
    if not path:
        return None
    try:
        if newer_than is not None and os.path.getmtime(path) < newer_than:
            return None
        with open(path) as fh:
            doc = json.load(fh)
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def batch_of(observation: dict) -> int | None:
    """Batch dimension of a GR00T observation ({"video": {cam: (B, T, H, W, 3)}, ...}); None if unknown."""
    for modality in ("video", "state"):
        for value in (observation.get(modality) or {}).values():
            shape = getattr(value, "shape", None)
            if shape:
                return int(shape[0])
    return None


def require_batch_one(observation: dict) -> None:
    b = batch_of(observation)
    if b is not None and b != 1:
        raise BatchNotOne(f"edge budget: batch size {b} refused — edge-targeted runs are batch 1")


def force_one(name: str, value: int, log: Callable[[str], None] = print) -> int:
    if value != 1:
        log(f"edge budget: {name} {value} -> 1 (edge-targeted runs are batch 1, one request at a time)")
    return 1


def check_precision(name: str) -> str:
    if name.strip().lower() in FORBIDDEN_PRECISIONS:
        raise EdgeBudgetError(f"precision {name!r} is not allowed in an edge-targeted config: the Orin "
                              "supports FP16/BF16, INT8 (W8A8) and W4A16 only")
    return name


class SingleFlight:
    """One request at a time: a second one that arrives while the first runs is refused, not queued."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def __enter__(self) -> "SingleFlight":
        if not self._lock.acquire(blocking=False):
            raise Busy("edge budget: a request is already in flight — one request at a time")
        return self

    def __exit__(self, *_exc) -> None:
        self._lock.release()
