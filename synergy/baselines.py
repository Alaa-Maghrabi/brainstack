"""Baseline rows for notebook 12 (PLAN.md §6.3, workstream W7): GR00T N1.7 and ACT.

The two recorded LIBERO-spatial rows (both ``device=rtx5090``, desktop references):

* GR00T N1.7-3B fine-tuned, behind the policy server (ZMQ, port 8604), the E0(a')
  teacher row: ``make groot.eval.paired`` -> ``summary.json`` (0.802, 401/500).
* ACT, one policy for the suite, the E0(d) row: ``make lerobot.train POLICY=act`` then
  the lerobot eval -> ``eval_info.json`` (0.698, 349/500).

Both evals start episode k of task t from LIBERO's benchmark init state k (50 per task),
so the rows can be PAIRED on (task, init state): ``groot_rows`` + ``act_rows`` ->
``pair`` -> McNemar / paired bootstrap from ``synergy.stats``. The pairing is on the init
state id. The two harnesses seed differently and LIBERO's fixtures still jitter 1-2 cm
per reset, so it is "same benchmark start", not "bit-identical start"; a row that pairs
through restored start states (``--start-states``) says so in its summary.

``REGISTRY`` lists every §6.3 baseline with its status; the two that have no code yet
(monolithic small VLA, imitation-only primitives) are placeholders that ``load_row``
reports as absent with a message, like ``contract.load_real``.

LIBERO is a public benchmark, not one of the Synergy splits: nothing here touches
``test_id`` / ``test_shift`` / ``test_compound``. numpy + stdlib.
"""

from __future__ import annotations

import json
import re
import socket
from pathlib import Path

import numpy as np

from synergy import stats

GROOT_PORT = 8604
EPISODES_PER_TASK = 50
_KEY = re.compile(r"^task(\d+)_seed(\d+)$")

# PLAN.md §6.3, in the table's order. status: "recorded" (a measured row exists),
# "in notebook" (another notebook covers it on the toy contract), "placeholder" (no code yet).
REGISTRY = (
    {"key": "monolithic_small_vla", "name": "Monolithic small VLA (VLA-Adapter recipe, same data, same budget)",
     "isolates": "whether composition beats one model (H1)", "phase": "1-2", "status": "placeholder",
     "needs": "Phase 1 training data and the equal-budget rule confirmed in PREREGISTRATION.md"},
    {"key": "groot_n17", "name": "GR00T N1.7 (teacher today; compressed E0 / W8A8 / distilled student later)",
     "isolates": "a big model squeezed into the same budget", "phase": "1-2", "status": "recorded",
     "needs": "the compressed and distilled rows (E1+) do not exist yet"},
    {"key": "sequencing_only", "name": "Our primitives, sequencing only",
     "isolates": "the value of concurrent fusion (H1)", "phase": "0-2", "status": "placeholder",
     "needs": "the Pilot B executor"},
    {"key": "vlm_planner_rule_switching", "name": "VLM planner with rule-based switching, PrimitiveVLA style",
     "isolates": "the value of the calibrated decision model (H2)", "phase": "0-2", "status": "placeholder",
     "needs": "the Pilot C selector to compare against (the v1 reasoner loop is the planner half)"},
    {"key": "f1_convex_mix", "name": "GPC-style convex mix (F1) / MCP-style gating",
     "isolates": "the choice of fusion operator", "phase": "0-2", "status": "in notebook",
     "needs": "notebook 07 measures F1 against F2 / F3 on the toy field; the real comparison is Pilot B's"},
    {"key": "text_selector", "name": "Text VLM selector (Cosmos-Reason2-2B) / KnowNo-style LLM selector",
     "isolates": "small typed selector vs large text selectors (H2)", "phase": "2", "status": "placeholder",
     "needs": "the Pilot C selector"},
    {"key": "imitation_only_primitives", "name": "Imitation-only primitives (behaviour cloning, no RL, no DAgger)",
     "isolates": "the value of Eureka plus RL (H3)", "phase": "1-2", "status": "placeholder",
     "needs": "the Pilot B executor and the scripted-planner demonstrations"},
    {"key": "stop_and_replan", "name": "Stop-and-replan recovery",
     "isolates": "the value of correction by superposition (H4)", "phase": "2", "status": "in notebook",
     "needs": "notebooks 07 and 10 run it on the toy loop; the real arm needs the executor"},
    {"key": "act", "name": "ACT, one policy per task (here: one policy for the LIBERO-spatial suite)",
     "isolates": "a cheap single-task reference", "phase": "2", "status": "recorded", "needs": ""},
)
# where a placeholder's row will be looked for (relative to a results root) once it exists
ROW_FILES = {
    "monolithic_small_vla": "baselines/monolithic_small_vla/summary.json",
    "imitation_only_primitives": "baselines/imitation_only_primitives/summary.json",
}


def registry(key: str) -> dict:
    for row in REGISTRY:
        if row["key"] == key:
            return row
    raise KeyError(f"unknown baseline {key!r}; one of {[r['key'] for r in REGISTRY]}")


def load_row(key: str, root: str | Path) -> tuple[dict | None, str]:
    """``(summary, message)`` for a placeholder baseline: its ``summary.json`` under
    ``root`` once someone has run it, else ``None`` and a SKIP message. A file that
    exists but does not parse is an error, not a skip."""
    entry = registry(key)
    if key not in ROW_FILES:
        raise KeyError(f"{key} is not a placeholder baseline (status: {entry['status']})")
    path = Path(root) / ROW_FILES[key]
    if not path.is_file():
        return None, (f"SKIP {key}: no row yet ({ROW_FILES[key]} does not exist). Needs: {entry['needs']}. "
                      f"Isolates: {entry['isolates']} (PLAN.md §6.3, phase {entry['phase']})")
    return json.loads(path.read_text(encoding="utf-8")), f"{key}: row loaded from {path}"


# --------------------------------------------------------------------------- recorded rows
def init_state_ids(seeds_doc: dict) -> dict[str, tuple[int, int]]:
    """``{episode key: (task id, init state id)}`` from a paired run's ``seeds.json``."""
    out = {}
    for e in seeds_doc["entries"]:
        if e.get("init_state_id") is None:
            raise ValueError(f"{e['key']} has no init_state_id: the run was not started from benchmark init states")
        out[e["key"]] = (int(e["task_id"]), int(e["init_state_id"]))
    return out


def groot_rows(summary: dict, seeds_doc: dict) -> np.ndarray:
    """(tasks, episodes) 0/1 success matrix of a ``groot.eval.paired`` run, column =
    init state id. Built from the per-task ``failed_episodes`` and the run's seed list."""
    ids = init_state_ids(seeds_doc)
    tasks = sorted({t for t, _ in ids.values()})
    n_ep = max(k for _, k in ids.values()) + 1
    if not summary.get("complete", False):
        raise ValueError("the GR00T run is not complete")
    ok = np.ones((len(tasks), n_ep), dtype=int)
    for row in summary["per_task"]:
        t = tasks.index(int(row["task_id"]))
        if int(row["n_episodes"]) != n_ep:
            raise ValueError(f"task {row['task_id']}: {row['n_episodes']} episodes, the seed list has {n_ep}")
        for key in row["failed_episodes"]:
            if not _KEY.match(key) or key not in ids or ids[key][0] != int(row["task_id"]):
                raise ValueError(f"failed episode {key!r} is not in the seed list of task {row['task_id']}")
            ok[t, ids[key][1]] = 0
        if int(ok[t].sum()) != int(row["n_success"]):
            raise ValueError(f"task {row['task_id']}: {int(ok[t].sum())} successes rebuilt, summary says {row['n_success']}")
    if int(ok.sum()) != int(summary["n_success"]):
        raise ValueError(f"{int(ok.sum())} successes rebuilt, summary says {summary['n_success']}")
    return ok


def act_rows(eval_info: dict) -> np.ndarray:
    """(tasks, episodes) 0/1 success matrix of a lerobot eval (``eval_info.json``):
    ``per_task[].metrics.successes`` is ordered by episode k = init state k."""
    per = sorted(eval_info["per_task"], key=lambda r: int(r["task_id"]))
    ok = np.asarray([[int(bool(s)) for s in r["metrics"]["successes"]] for r in per], dtype=int)
    n = int(eval_info["overall"]["n_episodes"])
    if ok.size != n:
        raise ValueError(f"{ok.size} per-episode rows, overall says {n}")
    if abs(ok.mean() * 100.0 - float(eval_info["overall"]["pc_success"])) > 1e-6:
        raise ValueError(f"success rebuilt {ok.mean():.4f}, overall says {eval_info['overall']['pc_success']} %")
    return ok


def rate(ok: np.ndarray, alpha: float = 0.05) -> dict:
    k, n = int(np.sum(ok)), int(np.size(ok))
    lo, hi = stats.wilson_ci(k, n, alpha)
    return {"k": k, "n": n, "rate": k / n, "ci": (lo, hi)}


def pair(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Paired comparison of two (tasks, episodes) success matrices on the same start
    states: the 2x2 table, exact McNemar, and the paired bootstrap of mean(a - b)."""
    a, b = np.asarray(a, int), np.asarray(b, int)
    if a.shape != b.shape:
        raise ValueError(f"the two rows do not pair: shapes {a.shape} and {b.shape}")
    both, only_a = int(((a == 1) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
    only_b, neither = int(((a == 0) & (b == 1)).sum()), int(((a == 0) & (b == 0)).sum())
    boot = stats.paired_bootstrap(a.ravel(), b.ravel(), n_boot=n_boot, seed=seed, alpha=alpha)
    return {"n": int(a.size), "both": both, "only_a": only_a, "only_b": only_b, "neither": neither,
            "mcnemar_p": stats.mcnemar_exact(only_a, only_b), "diff": boot.mean_diff, "diff_ci": (boot.lo, boot.hi),
            "n_boot": int(n_boot), "seed": seed, "a": rate(a, alpha), "b": rate(b, alpha),
            "per_task": [{"task": t, "a": int(a[t].sum()), "b": int(b[t].sum()),
                          "only_a": int(((a[t] == 1) & (b[t] == 0)).sum()),
                          "only_b": int(((a[t] == 0) & (b[t] == 1)).sum())} for t in range(a.shape[0])]}


def subset(ok: np.ndarray, tasks, episodes: int) -> np.ndarray:
    """The rows of a short eval's tasks and first ``episodes`` init states."""
    return np.asarray(ok)[list(tasks), :episodes]


# --------------------------------------------------------------------------- the policy server
def probe_server(host: str = "127.0.0.1", port: int = GROOT_PORT, timeout: float = 1.0) -> dict:
    """Is something listening on the GR00T policy server's port? A TCP connect only (no
    ZMQ request, nothing is sent). Never raises: absence is a message. The server is not
    kept running; ``make groot.serve`` starts it and a paired eval starts its own."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return {"up": True, "message": f"a server is listening on {host}:{port}"}
    except OSError as exc:
        return {"up": False, "message": f"no GR00T policy server on {host}:{port} ({type(exc).__name__}); "
                                        "expected: it runs only inside `make groot.serve` / `make groot.eval.paired`"}
