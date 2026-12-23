"""Pilot B on T7 "rock a held stamp": the design, the paired table and the choice rule of D61.

    python3 synergy/pilot_b.py --dropout DIR --idle DIR --scripted DIR --split val [--out report.json]

``DIR`` = one finished ``make synergy.policy`` run (rows.jsonl, summary.json, and fusion.npz for an
executor's run). Kit-free, numpy only. Everything that decides something is a constant of this
module and a line of DECISIONS.md D61, written before the val runs; nothing here is fitted.

THREE RUNS on the same saved starts: the executor with the ``dropout`` null, the executor with the
``idle`` null (each: F1, F2, F3, sequencing, press_only, tilt_only), and the scripted controller
(scene control only). An arm's label is ``<evaluator arm>@<executor>``; the scripted arm is
``scripted``.

STARTS. Only starts that every run kept are used, the same for every arm. A start that any run
dropped (a refused restore, D58) is dropped for all; more than ``compound_eval.max_dropped`` of
them and there is no result.

RULE (``choose``), over the six fusion arms (F1, F2, F3 on each executor):
  1. best = the highest success count (several: the preferred one, see 3);
  2. tied = best and every arm whose paired 95 % bootstrap interval of (best - arm) includes 0;
  3. chosen = the tied arm with the fewest network passes per co-active chunk, then the
     ``dropout`` null before ``idle``;
  4. an arm BEATS sequencing when its paired interval against the sequencing arm of EACH executor
     is above 0. If no fusion arm does, the choice is NONE.
The outcome is PROVISIONAL (the preregistration is a draft) and holds for T7 only.

TRACE (``overlap``). Per executed step of every co-active chunk and per arm axis: the command of
press alone, of tilt alone and the fused one (same observation, same noise). It is a description
and decides nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from synergy import compound_eval, stats  # noqa: E402

EXECUTORS = ("dropout", "idle")  # the null target of training; also the order of preference
RUNS = (*EXECUTORS, "scripted")
EXECUTOR_ARMS = ("F1", "F2", "F3", "sequencing", "press_only", "tilt_only")
# sha256 of executor.pt of `pilotb1`, the two executors D61(b) names; a run of another file is refused
CHECKPOINTS = {
    "dropout": "5eb40dcf8cbeb1472cf11f9af0387249f8a10937ded76a6a89344126c87ca641",
    "idle": "352107b7f66763dfe766b7d63282de0f080c3e90e40bb4d80d8755ec1def8fee",
}
OPERATORS = compound_eval.OPERATORS
PRIMITIVES = ("press", "tilt")
# fixed weights of the co-active stage, every chunk, every start; not tuned
WEIGHTS = {
    "F1": {"press": 0.5, "tilt": 0.5},
    "F2": {"press": 1.0, "tilt": 1.0},
    "F3": {"press": 1.0, "tilt": 1.0},
}
EULER_STEPS = 8
F3_DRAWS = 16
# network passes per co-active chunk = Euler steps x rows of one batched call
PASSES = {"F1": EULER_STEPS * 2, "F2": EULER_STEPS * 3, "F3": EULER_STEPS * 2 * F3_DRAWS}
PASSES_ALONE = EULER_STEPS
N_BOOT, BOOT_SEED, ALPHA = 10_000, 0, 0.05
AXES = ("x", "y", "z", "rx", "ry", "rz")
MODES = ("success", "no_approach", "dropped", "press_lost", "tilt_missed", "both_missed")


def label(arm: str, executor: str | None = None) -> str:
    return arm if executor is None else f"{arm}@{executor}"


ARMS = {label(a, e): (e, a) for e in EXECUTORS for a in EXECUTOR_ARMS}  # label -> (run, arm)
ARMS["scripted"] = ("scripted", "scripted")
CANDIDATES = tuple(label(op, e) for op in OPERATORS for e in EXECUTORS)
SEQUENCING = tuple(label("sequencing", e) for e in EXECUTORS)


def preference(candidate: str) -> tuple:
    """Smaller is preferred among tied arms: fewer network passes, then the dropout null."""
    op, executor = candidate.split("@")
    return (PASSES[op], EXECUTORS.index(executor))


# ------------------------------------------------------------------ the runs
def load_run(path, split: str, arms) -> dict:
    """One run directory -> its rows, the ids it was asked for, the ones it dropped."""
    path = Path(path)
    rows = compound_eval.read_rows(path / "rows.jsonl")
    summary = json.loads((path / "summary.json").read_text())
    if summary["split"] != split or {r["split"] for r in rows} != {split}:
        raise ValueError(f"{path}: not a {split} run")
    if set(summary["arms"]) != set(arms) or {r["arm"] for r in rows} != set(arms):
        raise ValueError(f"{path}: arms {summary['arms']}, expected {sorted(arms)}")
    for key in ("git_commit", "device", "policy"):  # a row of another run does not belong here
        if {r[key] for r in rows} != {summary[key]}:
            raise ValueError(f"{path}: rows and summary differ in {key}")
    kept = list(summary["start_state_ids"])
    dropped = [d["start_state_id"] for d in summary["dropped"]]
    for arm in arms:
        if sorted(r["start_state_id"] for r in rows if r["arm"] == arm) != sorted(kept):
            raise ValueError(f"{path}: arm {arm} does not cover the kept starts")
    trace = path / "fusion.npz"
    return {
        "path": str(path),
        "rows": rows,
        "asked": sorted(kept + dropped),
        "dropped": summary["dropped"],
        "git_commit": summary["git_commit"],
        "device": summary["device"],
        "policy": summary["policy"],
        "weights": summary.get("weights"),
        "trace": dict(np.load(trace)) if trace.is_file() else None,
    }


def load(dirs: dict, split: str) -> dict:
    """{run: directory} -> the three runs, checked against each other, and the common starts."""
    compound_eval.check_split(split)
    if set(dirs) != set(RUNS):
        raise ValueError(f"need one directory for each of {RUNS}")
    runs = {
        r: load_run(dirs[r], split, ("scripted",) if r == "scripted" else EXECUTOR_ARMS)
        for r in RUNS
    }
    for key in ("asked", "git_commit", "device"):
        if any(runs[r][key] != runs[RUNS[0]][key] for r in RUNS):
            raise ValueError(f"the runs differ in {key}")
    commit = runs[RUNS[0]]["git_commit"]
    if commit == "unknown" or commit.endswith("-dirty"):
        raise ValueError(f"the runs are of an unclean tree: {commit}")
    for e in EXECUTORS:
        if f"null={e} " not in runs[e]["policy"]:
            raise ValueError(f"run {e!r} used {runs[e]['policy']!r}")
        if runs[e]["policy"].rsplit("sha256=", 1)[-1] != CHECKPOINTS[e]:
            raise ValueError(f"run {e!r} is not of D61's executor: {runs[e]['policy']!r}")
        if runs[e]["weights"] != WEIGHTS:
            raise ValueError(f"run {e!r} used the weights {runs[e]['weights']}, not {WEIGHTS}")
        if runs[e]["trace"] is None:
            raise ValueError(f"run {e!r} has no fusion.npz")
    asked = runs[RUNS[0]]["asked"]
    dropped = {r: [d["start_state_id"] for d in runs[r]["dropped"]] for r in RUNS}
    gone = sorted({i for ids in dropped.values() for i in ids})
    if len(gone) > compound_eval.max_dropped(len(asked)):
        raise compound_eval.TooManyDropped(
            f"{len(gone)} of {len(asked)} starts were dropped by some run: {gone}"
        )
    by_seed = {r["start_state_id"]: r["seed"] for run in runs.values() for r in run["rows"]}
    ids = sorted((i for i in asked if i not in gone), key=lambda i: (by_seed[i], i))
    if not ids:
        raise ValueError("no start is left")
    return {"runs": runs, "ids": ids, "asked": len(asked), "dropped": dropped, "split": split}


def arm_rows(data: dict, name: str) -> list[dict]:
    """The rows of one labelled arm on the common starts, in their order."""
    run, arm = ARMS[name]
    mine = {r["start_state_id"]: r for r in data["runs"][run]["rows"] if r["arm"] == arm}
    return [mine[i] for i in data["ids"]]


def outcomes(data: dict, key: str = "success") -> dict:
    """{label: 0/1 per common start}, every arm on the same starts in the same order."""
    return {name: np.array([float(r[key]) for r in arm_rows(data, name)]) for name in ARMS}


# ------------------------------------------------------------------ the rule
def effect(a, b) -> stats.EffectSize:
    return stats.effect_size(a, b, n_boot=N_BOOT, seed=BOOT_SEED, alpha=ALPHA)


def choose(out: dict) -> dict:
    """The rule of the module docstring on {label: outcomes}. -> best, tied, preferred, which arms
    beat sequencing, and ``chosen`` (a label, or None when no fusion arm beats sequencing)."""
    missing = [c for c in (*CANDIDATES, *SEQUENCING) if c not in out]
    if missing:
        raise ValueError(f"no outcomes for {missing}")
    n = {len(out[c]) for c in (*CANDIDATES, *SEQUENCING)}
    if len(n) != 1:
        raise ValueError("the arms do not cover the same starts")
    top = max(float(out[c].sum()) for c in CANDIDATES)
    best = min((c for c in CANDIDATES if float(out[c].sum()) == top), key=preference)
    against_best = {c: effect(out[best], out[c]) for c in CANDIDATES if c != best}
    tied = [best] + [c for c, e in against_best.items() if e.lo <= 0.0 <= e.hi]
    preferred = min(tied, key=preference)
    against_seq = {c: {s: effect(out[c], out[s]) for s in SEQUENCING} for c in CANDIDATES}
    beats = {c: all(e.lo > 0.0 for e in against_seq[c].values()) for c in CANDIDATES}
    return {
        "best": best,
        "tied": sorted(tied, key=preference),
        "preferred": preferred,
        "beats_sequencing": beats,
        "chosen": preferred if any(beats.values()) else None,
        "chosen_beats_sequencing": beats[preferred],
        "against_best": {c: e._asdict() for c, e in against_best.items()},
        "against_sequencing": {
            c: {s: e._asdict() for s, e in d.items()} for c, d in against_seq.items()
        },
    }


# ------------------------------------------------------------------ the table
def mode(row: dict) -> str:
    """Why an episode ended as it did, from its row; the first that applies."""
    if row["success"]:
        return "success"
    if not row["approach_done"]:
        return "no_approach"  # press alone never held its band for 0.5 s within the 6 s
    if not row["held_at_end"]:
        return "dropped"
    if row["tilt_at_end"]:
        return "press_lost"
    return "tilt_missed" if row["press_at_end"] else "both_missed"


def passes(name: str) -> int | None:
    """Network passes of one chunk of the arm's scored stage (None: no network)."""
    arm = ARMS[name][1]
    return None if arm == "scripted" else PASSES.get(arm, PASSES_ALONE)


def table(data: dict) -> list[dict]:
    """One line per arm: counts, Wilson interval, failure modes, network passes, and the paired
    difference to the sequencing arm of the same executor."""
    out = outcomes(data)
    lines = []
    for name, (run, arm) in ARMS.items():
        rows = arm_rows(data, name)
        k, n = int(out[name].sum()), len(rows)
        lo, hi = stats.wilson_ci(k, n, ALPHA)
        modes = [mode(r) for r in rows]
        line = {
            "arm": name,
            "executor": None if run == "scripted" else run,
            "successes": k,
            "episodes": n,
            "rate": k / n,
            "wilson95": [lo, hi],
            "ever": sum(r["ever"] for r in rows),
            "modes": {m: modes.count(m) for m in MODES},
            "passes_per_chunk": passes(name),
            "vs_sequencing": None,
        }
        own = label("sequencing", run)
        if run != "scripted" and name != own:
            line["vs_sequencing"] = effect(out[name], out[own])._asdict()
        lines.append(line)
    return lines


# ------------------------------------------------------------------ the trace
def check_passes(data: dict) -> dict:
    """The measured cost of every traced chunk must be the constant the rule uses."""
    seen = {}
    for e in EXECUTORS:
        t = data["runs"][e]["trace"]
        for op in OPERATORS:
            m = t["arm"] == op
            got = set((t["network_calls"][m] * t["rows_per_call"][m]).tolist())
            if got - {PASSES[op]}:
                raise ValueError(f"{label(op, e)}: {sorted(got)} passes a chunk, not {PASSES[op]}")
            w = np.unique(t["weights"][m], axis=0)
            want = [WEIGHTS[op][p] for p in PRIMITIVES]
            if len(w) and (len(w) != 1 or not np.allclose(w[0], want)):
                raise ValueError(f"{label(op, e)}: weights {w.tolist()}, not {want}")
            seen[label(op, e)] = int(m.sum())
    return seen


def overlap(trace: dict, arm: str, ids) -> dict | None:
    """Per arm axis, over the executed steps of the arm's co-active chunks on the starts ``ids``.

    p, t, f = the command of press alone, tilt alone and the fused one at one step (m or rad).
      press_abs / tilt_abs / fused_abs   median |p|, |t|, |f|
      overlap        median of min(|p|, |t|) / max(|p|, |t|): 0 = one primitive has the axis to
                     itself, 1 = both command it equally
      opposed        share of steps where p and t have opposite signs
      gap_sum        median |f - (p + t)|
      gap_weighted   median |f - (w_press p + w_tilt t)|: 0 by construction for F3
    and over the three translation / the three rotation axes together:
      rel_gap_sum    median of |f - (p + t)| / |p + t| (vector norms)
    """
    m = (trace["arm"] == arm) & np.isin(trace["start_state_id"], list(ids))
    if not m.any():
        return None
    steps = np.arange(trace["fused"].shape[1])[None] < trace["executed"][m][:, None]
    p, t, f = (trace[k][m][steps][:, :6].astype(float) for k in ("press", "tilt", "fused"))
    w = trace["weights"][m][np.nonzero(steps)[0]].astype(float)
    big = np.maximum(np.abs(p), np.abs(t))
    ratio = np.minimum(np.abs(p), np.abs(t)) / np.where(big > 0, big, 1.0)
    gap = np.abs(f - (p + t))
    weighted = np.abs(f - (w[:, :1] * p + w[:, 1:] * t))

    def per_axis(x):
        return dict(zip(AXES, np.median(x, axis=0).tolist()))

    out = {
        "chunks": int(m.sum()),
        "steps": len(p),
        "press_abs": per_axis(np.abs(p)),
        "tilt_abs": per_axis(np.abs(t)),
        "fused_abs": per_axis(np.abs(f)),
        "overlap": per_axis(ratio),
        "opposed": dict(zip(AXES, (p * t < 0).mean(axis=0).tolist())),
        "gap_sum": per_axis(gap),
        "gap_weighted": per_axis(weighted),
        "rel_gap_sum": {},
    }
    for name, sl in (("translation", slice(0, 3)), ("rotation", slice(3, 6))):
        total = np.linalg.norm((p + t)[:, sl], axis=1)
        rel = np.linalg.norm((f - p - t)[:, sl], axis=1) / np.where(total > 0, total, 1.0)
        out["rel_gap_sum"][name] = float(np.median(rel))
    return out


# ------------------------------------------------------------------ the report
def report(dirs: dict, split: str) -> dict:
    data = load(dirs, split)
    chunks = check_passes(data)
    out = outcomes(data)
    runs = data["runs"]
    return {
        "status": "PROVISIONAL: PREREGISTRATION.md is a draft; T7 only (D61)",
        "split": split,
        "git_commit": runs[RUNS[0]]["git_commit"],
        "device": runs[RUNS[0]]["device"],
        "policies": {r: runs[r]["policy"] for r in RUNS},
        "weights": WEIGHTS,
        "starts_asked": data["asked"],
        "starts_used": len(data["ids"]),
        "dropped": data["dropped"],
        "n_boot": N_BOOT,
        "boot_seed": BOOT_SEED,
        "table": table(data),
        "choice": choose(out),
        "traced_chunks": chunks,
        "overlap": {
            label(op, e): overlap(runs[e]["trace"], op, data["ids"])
            for op in OPERATORS
            for e in EXECUTORS
        },
    }


def _pct(x: float) -> str:
    return f"{100 * x:.1f}"


def markdown(rep: dict) -> str:
    """The paired table and the rule's outcome as text."""
    head = (
        "| arm | executor | success | Wilson 95 % | ever | no approach | dropped | press lost "
        "| tilt missed | both missed | passes / chunk | minus its sequencing (95 %) | McNemar p |"
    )
    lines = [head, "|" + "---|" * 13]
    for r in rep["table"]:
        m, v = r["modes"], r["vs_sequencing"]
        diff = "" if v is None else (
            f"{100 * v['risk_difference']:+.1f} [{100 * v['lo']:+.1f}, {100 * v['hi']:+.1f}]"
        )  # fmt: skip
        lines.append(
            f"| {r['arm']} | {r['executor'] or 'none'} | {r['successes']}/{r['episodes']} "
            f"({_pct(r['rate'])}) | {_pct(r['wilson95'][0])} to {_pct(r['wilson95'][1])} "
            f"| {r['ever']} | {m['no_approach']} | {m['dropped']} | {m['press_lost']} "
            f"| {m['tilt_missed']} | {m['both_missed']} | {r['passes_per_chunk'] or ''} "
            f"| {diff} | {'' if v is None else format(v['mcnemar_p'], '.4f')} |"
        )
    c = rep["choice"]
    lines += [
        "",
        f"starts: {rep['starts_used']} of {rep['starts_asked']} ({rep['split']}); "
        f"dropped: {json.dumps(rep['dropped'])}",
        f"best by count: {c['best']}; tied with it: {', '.join(c['tied'])}; "
        f"preferred among them: {c['preferred']}",
        "beats both sequencing arms: "
        + (", ".join(k for k, v in c["beats_sequencing"].items() if v) or "no fusion arm"),
        f"CHOSEN: {c['chosen'] or 'NONE'} ({rep['status']})",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for r in RUNS:
        p.add_argument(f"--{r}", required=True, help=f"the run directory of {r!r}")
    p.add_argument("--split", required=True, choices=compound_eval.ALLOWED_SPLITS)
    p.add_argument("--out", help="write the report as JSON (never overwritten)")
    args = p.parse_args(argv)
    try:
        rep = report({r: getattr(args, r) for r in RUNS}, args.split)
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        print(f"PILOTB_FAIL: {type(exc).__name__}: {exc}")
        return 1
    if args.out:
        with open(args.out, "x") as f:
            f.write(json.dumps(rep, indent=1) + "\n")
    print(markdown(rep))
    print("PILOTB_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
