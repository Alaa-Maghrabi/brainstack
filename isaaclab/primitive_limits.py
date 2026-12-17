"""Pass limits of the v2 hand-written transport / tilt teachers, and the check against them.

    python3 isaaclab/primitive_limits.py --primitive transport|tilt --summary offaxis_*.json
                                         [--baseline offaxis_holdstill_*.json] [--v1 offaxis_*.json]
    python3 isaaclab/primitive_limits.py --primitive transport|tilt --baseline-only
                                         --baseline offaxis_holdstill_*.json
    python3 isaaclab/primitive_limits.py --primitive transport|tilt --summary <eureka offaxis>.json
                                         --handwritten <kept teacher offaxis>.json

DECISIONS.md D33 (t_c1c4c41e). The limits were written down and committed BEFORE any v2
training run, after the hold-still baseline was measured. A teacher passes when, on the val
seed block 1,000,000 with 4096 episodes scored in its OWN env (never pour or wipe):

  transport  final object rotation from its start: median <= 5 deg, p95 <= 10 deg
  tilt       final object displacement from its start: median <= 10 mm, p95 <= 25 mm;
             final rotation off the commanded axis: median no worse than the reference
             teacher's (2.2348 deg, D28)
  both       Wilson 95% lower bound of the val success rate >= 0.95, with early ends and
             non-finite episodes counted as failures

"Final" = the scored step (249), the `_final` columns of the off-axis diagnostic
(`primitive_eval.py --off-axis`); median and p95 as that diagnostic reports them (absolute
per-episode values, numpy linear percentile) over the full-length finite episodes.

The hold-still baseline (no policy: zero arm action, gripper closed) shows what the grasp
settling and the IK do alone. If it is at or above HALF of a limit, a reward change cannot be
expected to meet that limit: `--baseline-only` then says STOP and nothing is trained.

`--handwritten` adds the teacher rule of DECISIONS.md D48 (`choose_teacher`): which of the
Eureka checkpoint and the kept hand-written teacher the primitive uses from now on, printed as
`PRIMITIVE_TEACHER`. The limits and the exit code are unchanged by it.

Exit codes: 0 every limit met (or the baseline is below half of every limit) · 1 a limit
failed (or the baseline says stop) · 2 usage / a summary that is not the protocol's.
Stdlib + `synergy.stats` (numpy); no Isaac Lab.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from synergy import stats  # noqa: E402

PRIMITIVES = ("transport", "tilt")
DECISION = "D33"
VAL_SEED = 1_000_000
VAL_EPISODES = 4096
MIN_WILSON_LO = 0.95  # Wilson 95% lower bound of the val success rate
BASELINE_FRACTION = 0.5  # a hold-still baseline at or above this share of a limit stops the task
HOLD_STILL = "hold-still"  # primitive_eval.HOLD_STILL

# The reference (v1) tilt teacher's final off-commanded-axis rotation, median over 4096 val
# episodes (D28, run 7a918ee6..., offaxis_model_1499_seed1000000_n4096.json): 2.2348 deg.
V1_TILT_OFFAXIS_MEDIAN = 0.03900434449315071  # rad

# (column of the off-axis diagnostic, statistic, limit in the column's unit: rad or m)
OFF_AXIS_LIMITS = {
    "transport": (
        ("rot_angle_final", "median", math.radians(5.0)),
        ("rot_angle_final", "p95", math.radians(10.0)),
    ),
    "tilt": (
        ("disp_norm_final", "median", 0.010),
        ("disp_norm_final", "p95", 0.025),
        ("offaxis_angle_final", "median", V1_TILT_OFFAXIS_MEDIAN),
    ),
}

# The off-axis motion whose p95 the teacher rule (D48) compares with the hand-written teacher's.
TEACHER_DECISION = "D48"
TEACHER_COLUMN = {"transport": "rot_angle_final", "tilt": "disp_norm_final"}


class NotTheProtocol(ValueError):
    """The summary is not a val, 4096-episode off-axis run of this primitive."""


def off_axis_stat(summary: dict, column: str, stat: str) -> float:
    """One statistic of one object-motion column (rad or m); raises if it is missing."""
    try:
        value = summary["off_axis"]["object_motion"]["stats"][column][stat]
    except KeyError as exc:
        raise NotTheProtocol(f"the summary has no off-axis statistic {column}.{stat}") from exc
    if value is None or not math.isfinite(value):
        raise NotTheProtocol(f"off-axis statistic {column}.{stat} is {value!r}")
    return float(value)


def display(column: str, value: float) -> tuple[float, str]:
    """A value in the unit a person reads: degrees for an angle, millimetres for a distance."""
    if column.startswith("disp"):
        return value * 1000.0, "mm"
    return math.degrees(value), "deg"


def check_protocol(primitive: str, summary: dict, hold_still: bool = False) -> None:
    """Raises `NotTheProtocol` unless the summary is THE run the limits are about."""
    if primitive not in PRIMITIVES:
        raise NotTheProtocol(f"no limits for {primitive!r}; one of {PRIMITIVES}")
    oa = summary.get("off_axis")
    problems = []
    if summary.get("primitive") != primitive:
        problems.append(f"primitive {summary.get('primitive')!r}, expected {primitive!r}")
    if not isinstance(oa, dict):
        raise NotTheProtocol(
            "the summary has no off-axis diagnostic (run the eval with --off-axis)"
        )
    if summary.get("split") != "val" or summary.get("seed") != VAL_SEED:
        problems.append(
            f"split {summary.get('split')!r} seed {summary.get('seed')!r}, expected val {VAL_SEED}"
        )
    if summary.get("episodes") != VAL_EPISODES or oa.get("episodes") != VAL_EPISODES:
        problems.append(f"{summary.get('episodes')} episodes, expected {VAL_EPISODES}")
    if (summary.get("policy") == HOLD_STILL) != hold_still:
        problems.append(
            f"policy {summary.get('policy')!r}: "
            + ("not a hold-still baseline" if hold_still else "a baseline, not a teacher's run")
        )
    counted = oa.get("used", 0) + oa.get("early_done", 0) + oa.get("nonfinite_full_length", 0)
    if counted != VAL_EPISODES:
        problems.append(f"used + early + non-finite = {counted}, not {VAL_EPISODES}")
    if problems:
        raise NotTheProtocol("; ".join(problems))


def success_lower_bound(summary: dict) -> dict:
    """Wilson 95% lower bound of the val success rate with early ends AND non-finite episodes
    counted as failures. `successes` already leaves out early ends; every non-finite episode
    is subtracted from it as well (the most a non-finite value can have hidden)."""
    n = int(summary["episodes"])
    nonfinite = int(summary["off_axis"]["nonfinite"])
    k = max(0, int(summary["successes"]) - nonfinite)
    lo, hi = stats.wilson_ci(k, n)
    return {
        "successes_counted": k,
        "episodes": n,
        "early_done": int(summary["early_done"]),
        "nonfinite": nonfinite,
        "wilson95_lo": float(lo),
        "wilson95_hi": float(hi),
    }


def evaluate(primitive: str, summary: dict) -> list[dict]:
    """One row per limit: name, value, limit, unit (as read by a person), ok. The first row is
    the success bound; the rest are the off-axis limits. A value AT its limit passes."""
    check_protocol(primitive, summary)
    s = success_lower_bound(summary)
    rows = [
        {
            "name": "val success, Wilson 95% lower bound",
            "value": s["wilson95_lo"],
            "limit": MIN_WILSON_LO,
            "unit": "",
            "sense": ">=",
            "ok": s["wilson95_lo"] >= MIN_WILSON_LO,
            "detail": (
                f"{s['successes_counted']}/{s['episodes']} counted "
                f"(early {s['early_done']}, non-finite {s['nonfinite']})"
            ),
        }
    ]
    for column, stat, limit in OFF_AXIS_LIMITS[primitive]:
        raw = off_axis_stat(summary, column, stat)
        value, unit = display(column, raw)
        rows.append(
            {
                "name": f"{column} {stat}",
                "value": value,
                "limit": display(column, limit)[0],
                "unit": unit,
                "sense": "<=",
                "ok": raw <= limit,
                "detail": "",
            }
        )
    return rows


def baseline_rows(primitive: str, baseline: dict) -> list[dict]:
    """One row per off-axis limit for the hold-still baseline: its value, the limit, and
    whether it is BELOW `BASELINE_FRACTION` of the limit (ok). At or above = stop."""
    check_protocol(primitive, baseline, hold_still=True)
    rows = []
    for column, stat, limit in OFF_AXIS_LIMITS[primitive]:
        raw = off_axis_stat(baseline, column, stat)
        value, unit = display(column, raw)
        rows.append(
            {
                "name": f"{column} {stat}",
                "value": value,
                "limit": display(column, limit)[0],
                "half": display(column, BASELINE_FRACTION * limit)[0],
                "unit": unit,
                "ok": raw < BASELINE_FRACTION * limit,
            }
        )
    return rows


def baseline_held(baseline: dict) -> str | None:
    """None when every hold-still episode ran its full length with finite values and the
    object held at the scored step, else what went wrong (then the baseline is not one)."""
    oa = baseline["off_axis"]
    if oa["used"] != VAL_EPISODES or baseline.get("held_final") != VAL_EPISODES:
        return (
            f"hold-still: {oa['used']}/{VAL_EPISODES} full-length finite episodes, "
            f"{baseline.get('held_final')} held at the scored step"
        )
    return None


def choose_teacher(primitive: str, eureka: dict, handwritten: dict) -> tuple[str, list[str]]:
    """D48: ("eureka" | "handwritten", the clauses as read). The Eureka checkpoint is used if it
    meets every D33 limit, or if its success bound is >= `MIN_WILSON_LO` AND its p95 off-axis
    motion is no worse than the hand-written teacher's (equal counts as no worse)."""
    for name, s in (("eureka:", eureka), ("handwritten", handwritten)):
        if not str(s.get("reward")).startswith(name):
            raise NotTheProtocol(f"expected a {name} summary, got reward {s.get('reward')!r}")
    rows = evaluate(primitive, eureka)
    check_protocol(primitive, handwritten)
    column = TEACHER_COLUMN[primitive]
    ours, theirs = (off_axis_stat(s, column, "p95") for s in (eureka, handwritten))
    limits_met = all(row["ok"] for row in rows)
    bound_met, no_worse = rows[0]["ok"], ours <= theirs
    (a, unit), (b, _) = display(column, ours), display(column, theirs)
    clauses = [
        f"every {DECISION} limit met: {'yes' if limits_met else 'no'}",
        f"success bound {rows[0]['value']:.4f} >= {MIN_WILSON_LO}: {'yes' if bound_met else 'no'}",
        f"{column} p95 {a:.2f} <= {b:.2f} {unit} (hand-written): {'yes' if no_worse else 'no'}",
    ]
    return ("eureka" if limits_met or (bound_met and no_worse) else "handwritten"), clauses


def _column(summary: dict | None, column: str, stat: str) -> str:
    if summary is None:
        return "-"
    try:
        value, _ = display(column, off_axis_stat(summary, column, stat))
    except NotTheProtocol:
        return "-"
    return f"{value:.2f}"


def report(primitive: str, summary: dict, baseline: dict | None = None, v1: dict | None = None):
    """(lines, failed limit names) of a teacher's run against the limits, with the hold-still
    baseline and the reference teacher beside each off-axis number when given."""
    rows = evaluate(primitive, summary)
    lines = [f"limits {DECISION}, {primitive}, reward={summary.get('reward')}:"]
    first = rows[0]
    lines.append(
        f"  {'PASS' if first['ok'] else 'FAIL'}  {first['name']}: {first['value']:.4f} "
        f">= {first['limit']:.2f}  [{first['detail']}]"
    )
    for row, (column, stat, _) in zip(rows[1:], OFF_AXIS_LIMITS[primitive], strict=True):
        lines.append(
            f"  {'PASS' if row['ok'] else 'FAIL'}  {row['name']}: {row['value']:.2f} "
            f"<= {row['limit']:.2f} {row['unit']}  [reference v1 {_column(v1, column, stat)}, "
            f"hold-still {_column(baseline, column, stat)}]"
        )
    extra = {"transport": ("rot_angle_final",), "tilt": ("disp_norm_final", "offaxis_angle_final")}
    for column in extra[primitive]:
        unit = display(column, 0.0)[1]
        lines.append(
            f"        {column} max: {_column(summary, column, 'max')} {unit}  "
            f"[reference v1 {_column(v1, column, 'max')}, hold-still {_column(baseline, column, 'max')}]"
        )
    return lines, [row["name"] for row in rows if not row["ok"]]


def baseline_report(primitive: str, baseline: dict):
    """(lines, reasons to stop) of the hold-still baseline against half of each limit."""
    rows = baseline_rows(primitive, baseline)
    lines = [f"hold-still baseline vs half of each limit ({DECISION}), {primitive}:"]
    stop = []
    held = baseline_held(baseline)
    if held:
        stop.append(held)
        lines.append(f"  STOP  {held}")
    for row in rows:
        lines.append(
            f"  {'ok  ' if row['ok'] else 'STOP'}  {row['name']}: {row['value']:.3f} {row['unit']} "
            f"(half of the limit {row['limit']:.2f} = {row['half']:.2f})"
        )
        if not row["ok"]:
            stop.append(f"{row['name']} {row['value']:.3f} >= {row['half']:.2f} {row['unit']}")
    return lines, stop


def _load(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--primitive", required=True, choices=PRIMITIVES)
    ap.add_argument("--summary", help="the teacher's off-axis summary JSON (val, 4096 episodes)")
    ap.add_argument("--baseline", help="the hold-still baseline's off-axis summary JSON")
    ap.add_argument("--v1", help="the reference teacher's off-axis summary JSON (for the report)")
    ap.add_argument("--baseline-only", action="store_true")
    ap.add_argument("--handwritten", help="the kept hand-written teacher's summary (teacher rule)")
    a = ap.parse_args(argv)
    try:
        if a.baseline_only:
            if not a.baseline or a.summary or a.handwritten:
                print("primitive limits: --baseline-only takes --baseline and no teacher summary")
                return 2
            lines, stop = baseline_report(a.primitive, _load(a.baseline))
            print("\n".join(lines))
            if stop:
                print(f"PRIMITIVE_BASELINE_STOP: {a.primitive}: " + "; ".join(stop))
                return 1
            print(f"PRIMITIVE_BASELINE_OK: {a.primitive}: below half of every limit")
            return 0
        if not a.summary:
            print("primitive limits: --summary is required (or --baseline-only)")
            return 2
        baseline = _load(a.baseline) if a.baseline else None
        v1 = _load(a.v1) if a.v1 else None
        if baseline is not None:
            check_protocol(a.primitive, baseline, hold_still=True)
        if v1 is not None:
            check_protocol(a.primitive, v1)
        summary = _load(a.summary)
        lines, failed = report(a.primitive, summary, baseline, v1)
        if a.handwritten:
            teacher, clauses = choose_teacher(a.primitive, summary, _load(a.handwritten))
            lines += [f"teacher rule {TEACHER_DECISION}:", *(f"  {c}" for c in clauses)]
            lines.append(f"PRIMITIVE_TEACHER: {a.primitive}: {teacher}")
    except (NotTheProtocol, OSError, json.JSONDecodeError, KeyError) as exc:
        print(f"primitive limits: refused: {type(exc).__name__}: {exc}")
        return 2
    print("\n".join(lines))
    if failed:
        print(f"PRIMITIVE_LIMITS_FAIL: {a.primitive}: " + "; ".join(failed))
        return 1
    print(f"PRIMITIVE_LIMITS_PASS: {a.primitive}: every limit met")
    return 0


if __name__ == "__main__":
    sys.exit(main())
