"""Paired evaluation of ONE training compound, T7 ``rock_stamp`` (DECISIONS.md D18, D46, D47).

What it is for: later, Pilot B may choose its fusion operator on val with it. This module only
runs arms and writes rows. It never ranks arms and has no "best arm" function.

    store = start_states.HeldStartStore(root)
    rows = evaluate(adapter, store, ids, {"F2": make_policy, "sequencing": ...}, split="val",
                    provenance={"git_commit": ..., "device": ..., "policy": ...})
    write_rows("rows.jsonl", rows)
    p = paired_outcomes(read_rows("rows.jsonl"), "F2", "sequencing")
    stats.effect_size(p.a, p.b)          # same start states, same order

SPLITS. train and val only. calib and every test split are refused by name, by the seed of
every start state, and again when rows are written, read or paired.

ARMS (``ARMS``). Every arm restores the same saved held start and gets the same task
parameters from it; only the stages differ:

    F1, F2, F3      press, then press + tilt co-active (the operator is the policy's business)
    scripted        the same stages, for the scripted expert; no operator
    sequencing      press, then tilt
    press_only      press, then press
    tilt_only       tilt alone, from the held start

The first stage of a two-stage arm is the single-primitive APPROACH: it ends on the step press's
post-condition holds, or fails the episode after ``APPROACH_STEPS``. The last stage is the SCORED
one: always ``PHASE_STEPS`` long, never ended early, the same length for every arm.

SUCCESS (D46(d)). Press AND tilt true together at the LAST step of the scored stage, with the
checkers of ``primitives`` started at that stage's first step: tilt is measured from the stamp's
orientation there and press needs 0.5 s in band from there. The rule does not look at the arm.
``ever`` = true together at any step of the scored stage.

POLICY. ``factory(start, dt)`` -> an object with ``start_stage(stage, state)`` and ``act(state)``
-> the schema's 7-number action, and two attributes: ``kind`` ("scripted" may not run under a
fusion operator's name) and ``action_frame``: "measured" (an offset from the measured TCP pose,
as the scripted experts give; converted by the adapter's ``contract_action``) or "held" (already
the arm term's delta from its held target, as the executor's chunks are; sent as it is).

A restore mismatch or an aborted episode raises: a row that is quietly missing would break the
pairing, so there is no partial result.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np

from synergy import generator, primitives, splits, start_states, stats

FAMILY = "rock_stamp"
PAIR = ("press", "tilt")
ALLOWED_SPLITS = ("train", "val")
APPROACH_STEPS = 300  # 6 s; the scripted approach needs 2 to 3 s
PHASE_STEPS = 150  # 3 s: 40 deg at the scripted 0.6 rad/s take 1.2 s, then 1.8 s to settle
FUSION = (("press",), ("press", "tilt"))
ARMS: dict[str, tuple[tuple[str, ...], ...]] = {
    "F1": FUSION,
    "F2": FUSION,
    "F3": FUSION,
    "scripted": FUSION,
    "sequencing": (("press",), ("tilt",)),
    "press_only": (("press",), ("press",)),
    "tilt_only": (("tilt",),),
}
OPERATORS = ("F1", "F2", "F3")
ROW_KEYS = (
    "start_state_id", "seed", "split", "family", "arm", "policy_kind", "success", "ever",
    "approach_done", "press_at_end", "tilt_at_end", "held_at_end", "steps", "phase_steps",
    "tilt_error_deg", "press_force_n",
)  # fmt: skip
PROVENANCE_KEYS = ("git_commit", "device", "policy")


def check_split(split: str) -> str:
    """Refuse everything but train and val."""
    if split not in ALLOWED_SPLITS:
        raise splits.SplitLeakError(
            f"the compound evaluator runs on {ALLOWED_SPLITS} only, not on {split!r}"
        )
    return split


def check_arm(arm: str, held_out_pairs) -> tuple:
    """The arm's stages; only press + tilt may be co-active, and it must not be held out."""
    if arm not in ARMS:
        raise KeyError(f"unknown arm {arm!r}; one of {tuple(ARMS)}")
    stages = ARMS[arm]
    for split in ALLOWED_SPLITS:
        splits.check_episode_split(split, stages, held_out_pairs)
    if not splits.coactive_pairs(stages) <= {PAIR}:
        raise splits.SplitLeakError(f"arm {arm!r} co-activates more than {PAIR}")
    return stages


def _check_start(start, split: str) -> None:
    splits.check_seed(split, start.seed)
    if start.split != split:
        raise splits.SplitLeakError(f"start state {start.id} is a {start.split} state, not {split}")
    generator.make_plan(FAMILY, start.seed, start)  # right scene, valid parameters


def _stage(names, task: dict) -> generator.Stage:
    return generator.Stage(
        params={p: dict(task[p]) for p in names}, weights={p: 1.0 / len(names) for p in names}
    )


def run_arm(adapter, start, arm: str, policy) -> dict:
    """One episode of one arm from the saved held start -> the outcome columns."""
    if policy.kind == "scripted" and arm in OPERATORS:
        raise ValueError(f"a scripted policy may not be recorded as fusion operator {arm}")
    if policy.action_frame not in ("measured", "held"):
        raise ValueError(f"unknown action_frame {policy.action_frame!r}")
    convert = (
        getattr(adapter, "contract_action", None) if policy.action_frame == "measured" else None
    )

    def step(s):
        action = np.asarray(policy.act(s), dtype=np.float32)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError(f"arm {arm}: bad action {action}")
        return adapter.step(action if convert is None else convert(action))

    s, _ = adapter.restore(start)
    *approach, scored = ARMS[arm]
    steps, reached = 0, True
    for names in approach:
        stage = _stage(names, start.task)
        checkers = [primitives.make_checker(p, v) for p, v in stage.params.items()]
        for c in checkers:
            c.start(s)
        policy.start_stage(stage, s)
        reached = False
        while not reached and steps < APPROACH_STEPS:
            s = step(s)
            steps += 1
            reached = all([c.update(s) for c in checkers])
        if not reached:
            break
    ok = {p: False for p in PAIR}
    score = {p: primitives.make_checker(p, start.task[p]) for p in PAIR}
    ever = False
    if reached:
        for c in score.values():
            c.start(s)
        policy.start_stage(_stage(scored, start.task), s)
        for _ in range(PHASE_STEPS):
            s = step(s)
            steps += 1
            ok = {p: c.update(s) for p, c in score.items()}
            ever = ever or all(ok.values())
    return {
        "policy_kind": policy.kind,
        "success": int(all(ok.values())),
        "ever": int(ever),
        "approach_done": int(reached),
        "press_at_end": int(ok["press"]),
        "tilt_at_end": int(ok["tilt"]),
        "held_at_end": int(primitives.held(s)),
        "steps": steps,
        "phase_steps": PHASE_STEPS,
        # null when the scored stage never started: there is no reference to measure from
        "tilt_error_deg": round(math.degrees(score["tilt"].error(s)), 4) if reached else None,
        "press_force_n": round(float(s.press_force), 4),
    }


# D58: the only reasons a start state may leave a run, both raised by the restore, before the arm acts
RESTORE_REFUSALS = (start_states.SettledElsewhere, start_states.InvalidHeldStart)
MAX_DROPPED_FRACTION = 0.05


class TooManyDropped(RuntimeError):
    """More start states were dropped than D58 allows: the run is not a result."""


def max_dropped(n_starts: int) -> int:
    """How many of ``n_starts`` start states a run may drop."""
    return int(MAX_DROPPED_FRACTION * n_starts + 1e-9)


def evaluate(
    adapter,
    store,
    start_ids,
    arms: dict,
    split: str,
    provenance: dict,
    held_out_pairs=None,
    log=None,
    dropped: list | None = None,
) -> list[dict]:
    """Run every arm from every saved start state -> one row per (start state, arm).

    ``arms``: {arm name: policy factory}. The arms of one start state run one after the other,
    so a drift of the process does not line up with an arm.

    ``dropped``: a list to fill (D58). A start whose restore is refused (it settles elsewhere, or
    the stamp is not held: both are found before the arm's first action) then leaves the run for
    EVERY arm: its earlier rows are removed, its other arms are not run, and it is appended with
    the arm and the reason. More than ``MAX_DROPPED_FRACTION`` of the starts -> ``TooManyDropped``.
    Without the list a refused restore raises, as before. Nothing else drops a start."""
    check_split(split)
    held = (
        splits.load_compound_split()["held_out_pairs"] if held_out_pairs is None else held_out_pairs
    )
    missing = [k for k in PROVENANCE_KEYS if not provenance.get(k)]
    if missing:
        raise ValueError(f"provenance needs {missing}")
    if set(provenance) & set(ROW_KEYS):
        raise ValueError(f"provenance may not set {sorted(set(provenance) & set(ROW_KEYS))}")
    start_ids = list(start_ids)
    if not start_ids or not arms:
        raise ValueError("nothing to evaluate: no start state or no arm")
    if len(set(start_ids)) != len(start_ids):
        raise ValueError("a start state is listed twice")
    for arm in arms:
        check_arm(arm, held)
    starts = [store.load(i) for i in start_ids]
    for start in starts:  # all of them before the first step
        _check_start(start, split)
    rows = []
    for sid, start in zip(start_ids, starts):
        mine = []
        for arm, factory in arms.items():
            try:
                out = run_arm(adapter, start, arm, factory(start, adapter.dt))
            except RESTORE_REFUSALS as exc:
                if dropped is None:
                    raise
                dropped.append({"start_state_id": sid, "seed": start.seed, "split": split,
                                "arm": arm, "rows_removed": len(mine),
                                "reason": f"{type(exc).__name__}: {exc}"})  # fmt: skip
                mine = []
                if len(dropped) > max_dropped(len(start_ids)):
                    raise TooManyDropped(
                        f"{len(dropped)} of {len(start_ids)} start states were dropped, more than "
                        f"{MAX_DROPPED_FRACTION:.0%}: {[d['start_state_id'] for d in dropped]}"
                    ) from exc
                break
            mine.append({"start_state_id": sid, "seed": start.seed, "split": split, "family": FAMILY,
                         "arm": arm, **out, **provenance})  # fmt: skip
        rows += mine
        if log is not None:
            for r in mine:
                log(r)
    return rows


# ------------------------------------------------------------------ rows
def check_rows(rows: list[dict]) -> list[dict]:
    """Every row complete, of train or val, its seed in that split's block; each (start state, arm)
    once. The refusal also covers a file somebody else wrote."""
    if not rows:
        raise ValueError("no rows")
    seen = set()
    for r in rows:
        missing = [k for k in (*ROW_KEYS, *PROVENANCE_KEYS) if k not in r]
        if missing:
            raise ValueError(f"row misses {missing}")
        check_split(r["split"])
        splits.check_seed(r["split"], r["seed"])
        if r["family"] != FAMILY or r["arm"] not in ARMS:
            raise ValueError(f"not a {FAMILY} row: family {r['family']!r}, arm {r['arm']!r}")
        if r["success"] not in (0, 1) or r["ever"] not in (0, 1) or r["success"] > r["ever"]:
            raise ValueError(
                f"success {r['success']!r} / ever {r['ever']!r} is not a valid outcome"
            )
        key = (r["start_state_id"], r["arm"])
        if key in seen:
            raise ValueError(f"two rows for start state {key[0]}, arm {key[1]}")
        seen.add(key)
    return rows


def write_rows(path, rows: list[dict]) -> Path:
    """JSON lines. An existing file is never overwritten."""
    check_rows(rows)
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists: rows are never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    os.replace(tmp, path)
    return path


def read_rows(path) -> list[dict]:
    return check_rows([json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()])


class Paired(NamedTuple):
    start_state_ids: tuple[str, ...]
    a: np.ndarray  # arm a's outcome per start state, float
    b: np.ndarray  # arm b's, same order


def paired_outcomes(rows: list[dict], arm_a: str, arm_b: str, key: str = "success") -> Paired:
    """The two arms' outcomes on the SAME start states in the same order, for
    ``stats.effect_size(p.a, p.b)`` / ``stats.paired_bootstrap``. A start state only one arm has, two
    splits, or two code versions in one comparison raise: nothing is dropped."""
    check_rows(rows)
    if key not in ("success", "ever"):
        raise ValueError(f"key must be 'success' or 'ever', got {key!r}")
    if arm_a == arm_b:
        raise ValueError("an arm is not paired with itself")
    by = {arm: {r["start_state_id"]: r for r in rows if r["arm"] == arm} for arm in (arm_a, arm_b)}
    if not by[arm_a] or set(by[arm_a]) != set(by[arm_b]):
        odd = sorted(set(by[arm_a]) ^ set(by[arm_b]))
        raise ValueError(f"{arm_a} and {arm_b} do not cover the same start states: {odd[:5]}")
    used = [*by[arm_a].values(), *by[arm_b].values()]
    for k in ("split", "git_commit", "device", "phase_steps"):
        if len({r[k] for r in used}) != 1:
            raise ValueError(
                f"rows of one comparison differ in {k}: {sorted({r[k] for r in used}, key=str)}"
            )
    ids = sorted(by[arm_a], key=lambda i: (by[arm_a][i]["seed"], i))
    a, b = (np.array([float(by[arm][i][key]) for i in ids]) for arm in (arm_a, arm_b))
    return Paired(tuple(ids), a, b)


def counts(rows: list[dict]) -> dict:
    """Per-arm counts with a Wilson interval, in ``ARMS`` order. Not a ranking."""
    check_rows(rows)
    out = {}
    for arm in ARMS:
        mine = [r for r in rows if r["arm"] == arm]
        if mine:
            k, n = sum(r["success"] for r in mine), len(mine)
            lo, hi = stats.wilson_ci(k, n)
            out[arm] = {"successes": k, "episodes": n, "wilson95": [round(lo, 4), round(hi, 4)],
                        "ever": sum(r["ever"] for r in mine),
                        "approach_done": sum(r["approach_done"] for r in mine)}  # fmt: skip
    return out


# ------------------------------------------------------------------ the GPU check's verdict
MIN_RESTORES = 3  # of every saved state, after different episodes


def restore_summary(log: list[dict]) -> dict:
    """Per saved state: how often it was restored, the largest static error per quantity and the
    spread of the settled states. ``log``: the adapter's ``restore_log``."""
    out = {}
    for sid in dict.fromkeys(e["start_state_id"] for e in log):
        mine = [e for e in log if e["start_state_id"] == sid]
        # np.max: a NaN anywhere stays NaN and fails, max() would depend on the order
        worst = {
            k: float(np.max([e["errors"][k] for e in mine])) for k in start_states.HELD_RESTORE_TOL
        }
        settled = [e["settled"] for e in mine]
        spread = start_states.settled_spread(settled) if len(mine) > 1 else None
        out[sid] = {"restores": len(mine), "error_max": worst, "settled_spread": spread}
    return out


def evaluate_restores(summary: dict, start_ids) -> list[str]:
    """Failed criteria (empty = pass): every saved state restored often enough, every quantity
    inside ``HELD_RESTORE_TOL`` each time, the settled states inside ``HELD_SETTLED_TOL``."""
    problems = []
    for sid in start_ids:
        r = summary.get(sid)
        if not r or r["restores"] < MIN_RESTORES:
            problems.append(f"{sid}: {r['restores'] if r else 0} restores, need {MIN_RESTORES}")
            continue
        for k, tol in start_states.HELD_RESTORE_TOL.items():
            if not r["error_max"][k] <= tol:
                problems.append(f"{sid}: {k} restored {r['error_max'][k]} off, above {tol}")
        problems += [f"{sid}: {x}" for x in start_states.settled_problems(r["settled_spread"])]
    return problems or ([] if summary else ["no restore was recorded"])


def evaluate_demo(rows: list[dict]) -> list[str]:
    """Failed criteria of the scripted demo: the scripted press + tilt succeeds at least once, at
    least one episode fails, and a single primitive never passes as the compound."""
    c = counts(rows)
    problems = []
    if not c.get("scripted", {}).get("successes"):
        problems.append("the scripted press + tilt never succeeded")
    if all(r["success"] for r in rows):
        problems.append("no episode failed")
    for arm in ("press_only", "tilt_only"):
        if arm not in c:
            problems.append(f"{arm}: not run")
        elif c[arm]["ever"]:
            problems.append(
                f"{arm}: press and tilt together in {c[arm]['ever']} episodes, expected 0"
            )
    return problems
