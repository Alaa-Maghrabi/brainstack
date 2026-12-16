"""GPU-hour (and LLM spend) accounting per primitive — PLAN.md section 3 rule 6.

One append-only JSONL ledger shared by every Eureka run (``<EUREKA_ROOT>/ledger/gpu_hours.jsonl``):
the cap is per PRIMITIVE, across runs, so re-starting a run does not reset the budget.

Each GPU unit is one entry: a proxy PPO run of one candidate, the winner's full run, its
evaluation, or a local-LLM generation call (the local model holds the 5090 while it
generates, D2). The 5090 is used exclusively by each unit (one GPU job at a time), so a
unit's wall-clock is its GPU time. Hosted generation costs 0 GPU-hours and is metered in
USD instead, against Alaa's spending cap. Generation on the lab server on another machine
(provider ``lab``, D40) costs 0 GPU-hours and 0 USD; its wall time is reported apart
(``llm_wall_hours_run``).

``check_budget`` is called BEFORE every unit with the unit's estimate: a unit that would
take the primitive past the cap (default 12 GPU-hours) is not started; the harness
writes a report and stops (PLAN.md 12.2: "report immediately").
"""

from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

CAP_GPU_HOURS = 12.0          # PLAN.md 3.6: "at most about 12 GPU-hours per primitive"
PHASES = ("gen", "proxy", "full", "eval")


class BudgetExceeded(RuntimeError):
    def __init__(self, msg: str, report: dict):
        super().__init__(msg)
        self.report = report


def _utc(t: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


class Ledger:
    def __init__(self, path: str | os.PathLike, clock=time.time):
        self.path = Path(path)
        self.clock = clock

    def append(self, entry: dict) -> dict:
        if entry.get("phase") not in PHASES:
            raise ValueError(f"phase must be one of {PHASES}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(entry, sort_keys=True)
        with open(self.path, "a") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())
        return entry

    def entries(self, primitive: str | None = None) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text().splitlines():
            if line.strip():
                e = json.loads(line)
                if primitive is None or e.get("primitive") == primitive:
                    out.append(e)
        return out

    def gpu_hours(self, primitive: str, run: str | None = None) -> float:
        return sum(e.get("gpu_s", 0.0) for e in self.entries(primitive)
                   if run is None or e.get("run") == run) / 3600.0

    def usd(self, primitive: str | None = None, run: str | None = None) -> float:
        return sum(e.get("usd", 0.0) for e in self.entries(primitive)
                   if run is None or e.get("run") == run)

    def report(self, primitive: str, cap: float = CAP_GPU_HOURS, run: str | None = None) -> dict:
        es = [e for e in self.entries(primitive) if run is None or e.get("run") == run]
        by_phase = {p: round(sum(e.get("gpu_s", 0.0) for e in es if e["phase"] == p) / 3600.0, 4)
                    for p in PHASES}
        total = self.gpu_hours(primitive)
        return {
            "primitive": primitive,
            "run": run,
            "cap_gpu_hours": cap,
            "gpu_hours_primitive_total": round(total, 4),
            "gpu_hours_run": round(sum(by_phase.values()), 4),
            "gpu_hours_by_phase": by_phase,
            "units": len(es),
            "usd": round(sum(e.get("usd", 0.0) for e in es), 4),
            "llm_wall_hours_run": round(sum(e.get("wall_s", 0.0) for e in es
                                            if e["phase"] == "gen" and not e.get("gpu_s")) / 3600.0, 4),
            "remaining_gpu_hours": round(max(0.0, cap - total), 4),
        }

    @contextmanager
    def unit(self, primitive: str, run: str, phase: str, name: str, gpu: bool = True,
             note: str = "", extra: dict | None = None):
        """Times a unit and appends it to the ledger even when the unit raises. ``extra``
        adds fields (the run's LLM model and server, D40); it cannot replace the core ones."""
        t0 = self.clock()
        info = {"usd": 0.0, "note": note}
        try:
            yield info
        finally:
            t1 = self.clock()
            entry = dict(extra or {})
            entry.update({
                "primitive": primitive, "run": run, "phase": phase, "unit": name,
                "started_utc": _utc(t0), "ended_utc": _utc(t1), "wall_s": round(t1 - t0, 3),
                "gpu_s": round(t1 - t0, 3) if gpu else 0.0, "usd": round(info.get("usd", 0.0), 6),
                "note": info.get("note", ""),
            })
            self.append(entry)


def check_budget(ledger: Ledger, primitive: str, estimate_h: float,
                 cap: float = CAP_GPU_HOURS, what: str = "unit") -> None:
    spent = ledger.gpu_hours(primitive)
    if spent + estimate_h > cap:
        rep = ledger.report(primitive, cap)
        raise BudgetExceeded(
            f"GPU-hour cap: {primitive} has used {spent:.2f} h; the next {what} "
            f"(~{estimate_h:.2f} h) would pass the {cap:.1f} h cap (PLAN.md 3.6) — stopping", rep)


def check_spend(ledger: Ledger, cap_usd: float | None, estimate_usd: float = 0.0) -> None:
    if cap_usd is None:
        return
    spent = ledger.usd()
    if spent + estimate_usd > cap_usd:
        raise BudgetExceeded(f"LLM spending cap: {spent:.2f} USD spent, cap {cap_usd:.2f} USD — stopping",
                             {"usd_spent": round(spent, 4), "usd_cap": cap_usd})
