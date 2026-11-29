"""Franka IK check: cases, metrics, and the confirmation rule — pure numpy, no Isaac Lab.

The question (t_b04ddf36): Isaac Lab beta2's `DifferentialInverseKinematicsAction` builds the
Jacobian of an offset TCP with the offset left in the BODY frame. The Z1 env replaced it
(`ik_actions.TcpDifferentialIKAction`). The stock Franka scene `Isaac-Lift-Cube-Franka-IK-Rel-v0`
that `synergy/franka_adapter.py` drives goes through the same code with a 0.107 m offset, and
what that costs there was never measured. `franka_ik_check.py` measures it on the GPU, once
per term, on identical start joints and commands; `compare()` applies the rule below.

THE RULE WAS WRITTEN AND COMMITTED BEFORE THE FIRST RUN. The constants named `TOL_*` and
`verdict()` are that rule; do not edit them to fit a result.

  valid          both runs finished on the GPU with the same commit, seed, cases and start
                 joints (<= TOL_START_JOINT rad apart), every value finite, no contact on
                 the wrist, hand or fingers (<= TOL_CONTACT_N), each run's term is the class
                 it claims and its Jacobian equals its own formula, and at least
                 TOL_MIN_TILTED_POSES hand poses are >= TOL_TILT_DEG from the home orientation
  CONFIRMED      valid, and at EVERY hand pose the stock term's linear Jacobian rows differ
                 from the numerical TCP Jacobian by >= TOL_JAC_WRONG (relative Frobenius
                 norm) while the corrected term's differ by <= TOL_JAC_OK, and over the
                 open-loop pure rotations about horizontal axes the stock term's median TCP
                 displacement is >= TOL_LEAK_MM while the corrected term's median is
                 <= TOL_LEAK_RATIO x the stock's
  NOT_CONFIRMED  valid, and the stock term's linear rows are within TOL_JAC_OK at every pose
  INCONCLUSIVE   anything else (an invalid pair included): no code path is switched

Only CONFIRMED lets `synergy/franka_adapter.py` select the corrected term.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

TASK = "Isaac-Lift-Cube-Franka-IK-Rel-v0"
TERMS = ("stock", "corrected")
STOCK_CLASS = "isaaclab.envs.mdp.actions.task_space_actions.DifferentialInverseKinematicsAction"
CORRECTED_CLASS = "ik_actions.TcpDifferentialIKAction"
CORRECTED_CLASS_TYPE = "ik_actions:TcpDifferentialIKAction"

# ------------------------------------------------------------------ hand poses
# Arm joints 1..7 (rad). `home` is the stock default of the lift scene, `hold` the Pilot A hold
# pose (primitive_lab.HOLD_JOINT_POS, D20(b)); the three others tilt the hand off `hold` with
# the wrist joints. Offline FK (scratch/t_b04ddf36/fk_poses.py, public DH parameters) puts the
# hand's z axis 46, 3, 32, 30 and 30 deg from the vertical.
HOME = (0.0, -0.569, 0.0, -2.810, 0.0, 3.037, 0.741)
HOLD = (0.0444, -0.1894, -0.1107, -2.5148, 0.0044, 2.3775, 0.6952)
POSES = {
    "home": HOME,
    "hold": HOLD,
    "tilt_j6": (0.0444, -0.1894, -0.1107, -2.5148, 0.0044, 1.7775, 0.6952),
    "tilt_j5": (0.0444, -0.1894, -0.1107, -2.5148, 0.7044, 2.3775, 0.6952),
    "tilt_mixed": (0.4444, -0.1894, -0.1107, -2.5148, -0.4956, 1.9775, 0.9952),
}
FINGER_OPEN = 0.04

# -------------------------------------------------------------------- commands
_S = math.sqrt(0.5)
TRANSLATIONS = {
    "t+x": (1.0, 0.0, 0.0),
    "t-x": (-1.0, 0.0, 0.0),
    "t+y": (0.0, 1.0, 0.0),
    "t-y": (0.0, -1.0, 0.0),
    "t+z": (0.0, 0.0, 1.0),
    "t-z": (0.0, 0.0, -1.0),
}
ROTATIONS_HORIZONTAL = {
    "r+h000": (1.0, 0.0, 0.0),
    "r-h000": (-1.0, 0.0, 0.0),
    "r+h045": (_S, _S, 0.0),
    "r-h045": (-_S, -_S, 0.0),
    "r+h090": (0.0, 1.0, 0.0),
    "r-h090": (0.0, -1.0, 0.0),
    "r+h135": (-_S, _S, 0.0),
    "r-h135": (_S, -_S, 0.0),
}
ROTATIONS_VERTICAL = {"r+v": (0.0, 0.0, 1.0), "r-v": (0.0, 0.0, -1.0)}
MODES = ("open", "closed")

# Open loop: the SAME delta pose every control step (root frame), no feedback.
OPEN_STEPS = 40
OPEN_DELTA_M = 0.02
OPEN_DELTA_RAD = 0.10
# Closed loop: a target pose (start + 8 cm, or the start orientation turned 0.4 rad about the
# axis with the TCP position kept), delta = the whole pose error, clipped per step.
CLOSED_STEPS = 100
CLOSED_TARGET_M = 0.08
CLOSED_TARGET_RAD = 0.40
CLOSED_CLIP_M = 0.05
CLOSED_CLIP_RAD = 0.25
REACHED_M = 0.005
REACHED_DEG = 2.0
SETTLE_STEPS = 10  # zero-delta steps after the joint write, before step 0
FD_EPS = 5.0e-3  # rad, central difference of the numerical TCP Jacobian
AT_LIMIT_RAD = 0.01  # a joint closer than this to a soft limit counts as "at its limit"

# ------------------------------------------------- the rule (see the docstring)
TOL_JAC_OK = 0.02
TOL_JAC_WRONG = 0.10
TOL_LEAK_MM = 10.0  # the lift post-condition's +-1 cm (DECISIONS.md D9)
TOL_LEAK_RATIO = 0.5
TOL_TILT_DEG = 15.0
TOL_MIN_TILTED_POSES = 2
TOL_START_JOINT = 1.0e-4
TOL_CONTACT_N = 0.01
TOL_SELF_JAC = 1.0e-5  # a term's Jacobian vs its own formula, largest entry
TEST_SEED_FROM = 2_000_000  # synergy/splits.py: train [0, 1e6), val [1e6, 2e6)


def check_seed(seed: int) -> None:
    if not 0 <= int(seed) < TEST_SEED_FROM:
        raise ValueError(
            f"seed {seed} is outside the train and val blocks: test splits are never used"
        )


def commands() -> list[dict]:
    out = []
    for name, u in TRANSLATIONS.items():
        out.append({"command": name, "kind": "translation", "axis_class": "none", "u": u})
    for name, u in ROTATIONS_HORIZONTAL.items():
        out.append({"command": name, "kind": "rotation", "axis_class": "horizontal", "u": u})
    for name, u in ROTATIONS_VERTICAL.items():
        out.append({"command": name, "kind": "rotation", "axis_class": "vertical", "u": u})
    return out


def cases() -> list[dict]:
    """One env per case: mode x hand pose x command, in a fixed order."""
    out = []
    for mode in MODES:
        for pose, q in POSES.items():
            for c in commands():
                out.append({"mode": mode, "pose": pose, "joint_pos": list(q), **c})
    return out


# ------------------------------------------------------------------ rotations
def quat_to_matrix(q) -> np.ndarray:
    """(x, y, z, w) -> 3x3."""
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_to_rotvec(R) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64)
    c = min(1.0, max(-1.0, (np.trace(R) - 1.0) / 2.0))
    angle = math.acos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if angle < 1.0e-9:
        return v / 2.0
    if math.pi - angle < 1.0e-6:  # near pi: axis from the symmetric part
        a = np.sqrt(np.maximum(np.diag(R) + 1.0, 0.0) / 2.0)
        k = int(np.argmax(a))
        a = np.array([R[k, i] + R[i, k] for i in range(3)]) / (4.0 * a[k])
        a[k] = math.sqrt(max((R[k, k] + 1.0) / 2.0, 0.0))
        return angle * a / np.linalg.norm(a)
    return angle * v / (2.0 * math.sin(angle))


def rotvec_to_matrix(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    angle = float(np.linalg.norm(v))
    if angle < 1.0e-12:
        return np.eye(3)
    k = v / angle
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * (K @ K)


def rotation_between(R_from, R_to) -> np.ndarray:
    """Rotation vector (root frame) of `R_to @ R_from.T`: Isaac Lab's left-multiplied delta."""
    return matrix_to_rotvec(np.asarray(R_to) @ np.asarray(R_from).T)


def _angle_deg(a, b) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1.0e-12 or nb < 1.0e-12:
        return float("nan")
    return math.degrees(math.acos(min(1.0, max(-1.0, float(np.dot(a, b)) / (na * nb)))))


# -------------------------------------------------------------------- metrics
def jacobian_errors(J, J_num) -> dict:
    """Linear (rows 0..2) and angular (rows 3..5) error of `J` against the numerical one."""
    J, J_num = np.asarray(J, dtype=np.float64), np.asarray(J_num, dtype=np.float64)
    out = {}
    for name, rows in (("lin", slice(0, 3)), ("ang", slice(3, 6))):
        d = J[rows] - J_num[rows]
        out[f"{name}_rel"] = float(np.linalg.norm(d) / np.linalg.norm(J_num[rows]))
        out[f"{name}_max_abs"] = float(np.abs(d).max())
    return out


def numerical_jacobian(tcp_plus, tcp_minus, eps: float) -> np.ndarray:
    """(6, dof) from the TCP pose at q + eps and q - eps per joint.
    `tcp_plus[j]` / `tcp_minus[j]` = (position (3,), rotation matrix (3, 3)), root frame."""
    dof = len(tcp_plus)
    J = np.zeros((6, dof))
    for j in range(dof):
        (pp, Rp), (pm, Rm) = tcp_plus[j], tcp_minus[j]
        J[:3, j] = (np.asarray(pp, dtype=np.float64) - np.asarray(pm, dtype=np.float64)) / (2 * eps)
        J[3:, j] = rotation_between(Rm, Rp) / (2 * eps)
    return J


def joint_margins(joint_pos, lower, upper) -> np.ndarray:
    """(dof,) smallest distance to either soft limit over a (T, dof) joint path, rad."""
    q = np.asarray(joint_pos, dtype=np.float64)
    lo, hi = np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)
    return np.minimum(q - lo, hi - q).min(axis=0)


def case_metrics(case: dict, pos, rot, joint_pos, lower, upper) -> dict:
    """Metrics of one case from its path: `pos` (T+1, 3) and `rot` (T+1, 3, 3) of the TCP in
    the root frame (index 0 = the start), `joint_pos` (T+1, 7).

    open:   `end` = after OPEN_STEPS steps of the constant delta.
            translation  along_mm, lateral_mm (displacement across the commanded direction),
                         direction_err_deg, rot_leak_deg (rotation picked up)
            rotation     about_deg (rotation about the commanded axis), off_axis_deg,
                         axis_err_deg, leak_mm (TCP displacement at `end`), leak_peak_mm,
                         leak_mm_per_rad
    closed: `end` = after CLOSED_STEPS steps.
            pos_err_mm / rot_err_deg at `end` against the target, path_dev_mm (translation:
            largest distance from the straight line; rotation: largest TCP displacement),
            rot_dev_deg (translation: largest rotation from the start; rotation: largest
            rotation off the commanded axis), steps_to_reach (-1 = never)
    both:   margin_min_rad, margin_joint (1-based joint with the smallest margin),
            margin_j6_rad, joints_at_limit (1-based)
    """
    pos = np.asarray(pos, dtype=np.float64)
    rot = np.asarray(rot, dtype=np.float64)
    u = np.asarray(case["u"], dtype=np.float64)
    mode, kind = case["mode"], case["kind"]
    end = OPEN_STEPS if mode == "open" else CLOSED_STEPS
    if pos.shape[0] <= end:
        raise ValueError(f"path has {pos.shape[0] - 1} steps, the {mode} case needs {end}")
    disp = pos[: end + 1] - pos[0]
    rv = np.stack([rotation_between(rot[0], rot[t]) for t in range(end + 1)])
    m: dict = {}
    if mode == "open":
        if kind == "translation":
            along = float(disp[end] @ u)
            m["along_mm"] = 1e3 * along
            m["lateral_mm"] = 1e3 * float(np.linalg.norm(disp[end] - along * u))
            m["direction_err_deg"] = _angle_deg(disp[end], u)
            m["rot_leak_deg"] = math.degrees(float(np.linalg.norm(rv[end])))
        else:
            about = float(rv[end] @ u)
            m["about_deg"] = math.degrees(about)
            m["off_axis_deg"] = math.degrees(float(np.linalg.norm(rv[end] - about * u)))
            m["axis_err_deg"] = _angle_deg(rv[end], u)
            m["leak_mm"] = 1e3 * float(np.linalg.norm(disp[end]))
            m["leak_peak_mm"] = 1e3 * float(np.linalg.norm(disp, axis=1).max())
            m["leak_mm_per_rad"] = m["leak_mm"] / abs(about) if abs(about) > 1e-6 else float("nan")
    else:
        if kind == "translation":
            target_pos, target_rot = pos[0] + CLOSED_TARGET_M * u, rot[0]
            along = disp @ u
            m["path_dev_mm"] = 1e3 * float(np.linalg.norm(disp - along[:, None] * u, axis=1).max())
            m["rot_dev_deg"] = math.degrees(float(np.linalg.norm(rv, axis=1).max()))
        else:
            target_pos, target_rot = pos[0], rotvec_to_matrix(CLOSED_TARGET_RAD * u) @ rot[0]
            about = rv @ u
            m["path_dev_mm"] = 1e3 * float(np.linalg.norm(disp, axis=1).max())
            m["rot_dev_deg"] = math.degrees(
                float(np.linalg.norm(rv - about[:, None] * u, axis=1).max())
            )
        pe = np.linalg.norm(pos[: end + 1] - target_pos, axis=1)
        re = np.array(
            [np.linalg.norm(rotation_between(rot[t], target_rot)) for t in range(end + 1)]
        )
        m["pos_err_mm"] = 1e3 * float(pe[end])
        m["rot_err_deg"] = math.degrees(float(re[end]))
        ok = (pe <= REACHED_M) & (np.degrees(re) <= REACHED_DEG)
        m["steps_to_reach"] = int(np.argmax(ok)) if ok.any() else -1
    margins = joint_margins(np.asarray(joint_pos)[: end + 1], lower, upper)
    m["margin_min_rad"] = float(margins.min())
    m["margin_joint"] = int(np.argmin(margins)) + 1
    m["margin_j6_rad"] = float(margins[5])
    m["joints_at_limit"] = [int(j) + 1 for j in np.nonzero(margins < AT_LIMIT_RAD)[0]]
    return m


# -------------------------------------------------------------------- verdict
def _finite(x) -> bool:
    if isinstance(x, dict):
        return all(_finite(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return all(_finite(v) for v in x)
    if isinstance(x, float):
        return math.isfinite(x)
    return True


def run_problems(s: dict) -> list[str]:
    """Why one run cannot be used; [] = usable."""
    term = s.get("term")
    bad = []
    if term not in TERMS:
        return [f"unknown term {term!r}"]
    if not str(s.get("device", "")).startswith("cuda"):
        bad.append(f"{term}: device {s.get('device')!r} is not the GPU")
    want = STOCK_CLASS if term == "stock" else CORRECTED_CLASS
    if s.get("term_class") != want:
        bad.append(f"{term}: the arm term is {s.get('term_class')!r}, expected {want!r}")
    if s.get("task") != TASK:
        bad.append(f"{term}: task {s.get('task')!r}")
    try:
        check_seed(s.get("seed", -1))
    except ValueError as exc:
        bad.append(f"{term}: {exc}")
    if (
        not s.get("finite", False)
        or not _finite(s.get("cases", []))
        or not _finite(s.get("poses", {}))
    ):
        # NaN is allowed nowhere except the two ratio fields of a case that did not move
        bad.append(f"{term}: a non-finite value")
    if float(s.get("max_contact_force_n", float("inf"))) > TOL_CONTACT_N:
        bad.append(f"{term}: contact force {s.get('max_contact_force_n')} N on the wrist / hand")
    if float(s.get("start_joint_err", float("inf"))) > TOL_START_JOINT:
        bad.append(f"{term}: start joints {s.get('start_joint_err')} rad from the written pose")
    if sorted(s.get("poses", {})) != sorted(POSES):
        bad.append(f"{term}: hand poses {sorted(s.get('poses', {}))}")
    else:
        for name, p in s["poses"].items():
            own = p["jacobian"]["term_vs_own_formula_max_abs"]
            if own > TOL_SELF_JAC:
                bad.append(f"{term}: {name}: the term's Jacobian is {own} off its own formula")
    want_cases = [(c["mode"], c["pose"], c["command"]) for c in cases()]
    got_cases = [(c.get("mode"), c.get("pose"), c.get("command")) for c in s.get("cases", [])]
    if got_cases != want_cases:
        bad.append(f"{term}: {len(got_cases)} cases, not the {len(want_cases)} of ik_lab.cases()")
    return bad


def _median(rows, key) -> float:
    return float(np.median([r[key] for r in rows]))


def _select(s: dict, **where) -> list[dict]:
    return [c for c in s["cases"] if all(c.get(k) == v for k, v in where.items())]


def term_stats(s: dict) -> dict:
    """The per-term numbers `verdict` and the README read."""
    hor = _select(s, mode="open", kind="rotation", axis_class="horizontal")
    ver = _select(s, mode="open", kind="rotation", axis_class="vertical")
    tra = _select(s, mode="open", kind="translation")
    c_rot = _select(s, mode="closed", kind="rotation")
    c_tra = _select(s, mode="closed", kind="translation")
    every = s["cases"]
    out = {
        "jac_lin_rel": {
            k: p["jacobian"]["term_vs_numerical"]["lin_rel"] for k, p in s["poses"].items()
        },
        "jac_ang_rel": {
            k: p["jacobian"]["term_vs_numerical"]["ang_rel"] for k, p in s["poses"].items()
        },
        "jac_lin_max_abs": {
            k: p["jacobian"]["term_vs_numerical"]["lin_max_abs"] for k, p in s["poses"].items()
        },
        "open_rot_horizontal_leak_mm_median": _median(hor, "leak_mm"),
        "open_rot_horizontal_leak_mm_max": max(c["leak_mm"] for c in hor),
        "open_rot_horizontal_leak_mm_per_rad_median": float(
            np.nanmedian([c["leak_mm_per_rad"] for c in hor])
        ),
        "open_rot_horizontal_about_deg_median": _median(
            [{"v": abs(c["about_deg"])} for c in hor], "v"
        ),
        "open_rot_horizontal_axis_err_deg_median": float(
            np.nanmedian([c["axis_err_deg"] for c in hor])
        ),
        "open_rot_vertical_leak_mm_median": _median(ver, "leak_mm"),
        "open_rot_vertical_leak_mm_max": max(c["leak_mm"] for c in ver),
        "open_trans_along_mm_median": _median(tra, "along_mm"),
        "open_trans_lateral_mm_median": _median(tra, "lateral_mm"),
        "open_trans_lateral_mm_max": max(c["lateral_mm"] for c in tra),
        "open_trans_direction_err_deg_median": float(
            np.nanmedian([c["direction_err_deg"] for c in tra])
        ),
        "open_trans_direction_err_deg_max": float(np.nanmax([c["direction_err_deg"] for c in tra])),
        "open_trans_rot_leak_deg_max": max(c["rot_leak_deg"] for c in tra),
        "closed_rot_pos_err_mm_median": _median(c_rot, "pos_err_mm"),
        "closed_rot_pos_err_mm_max": max(c["pos_err_mm"] for c in c_rot),
        "closed_rot_rot_err_deg_median": _median(c_rot, "rot_err_deg"),
        "closed_rot_rot_err_deg_max": max(c["rot_err_deg"] for c in c_rot),
        "closed_rot_path_dev_mm_median": _median(c_rot, "path_dev_mm"),
        "closed_rot_path_dev_mm_max": max(c["path_dev_mm"] for c in c_rot),
        "closed_rot_reached": sum(c["steps_to_reach"] >= 0 for c in c_rot),
        "closed_rot_cases": len(c_rot),
        "closed_trans_pos_err_mm_median": _median(c_tra, "pos_err_mm"),
        "closed_trans_pos_err_mm_max": max(c["pos_err_mm"] for c in c_tra),
        "closed_trans_path_dev_mm_median": _median(c_tra, "path_dev_mm"),
        "closed_trans_path_dev_mm_max": max(c["path_dev_mm"] for c in c_tra),
        "closed_trans_rot_dev_deg_max": max(c["rot_dev_deg"] for c in c_tra),
        "closed_trans_reached": sum(c["steps_to_reach"] >= 0 for c in c_tra),
        "closed_trans_cases": len(c_tra),
        "margin_min_rad": min(c["margin_min_rad"] for c in every),
        "margin_j6_min_rad": min(c["margin_j6_rad"] for c in every),
        "cases_with_a_joint_at_limit": sum(bool(c["joints_at_limit"]) for c in every),
        "cases_with_j6_at_limit": sum(6 in c["joints_at_limit"] for c in every),
        "cases": len(every),
    }
    return out


def _nan_ok(s: dict) -> dict:
    """A copy with the ratio fields that may be NaN (a case that did not move) removed, so
    the finiteness check covers everything else."""
    drop = {"leak_mm_per_rad", "axis_err_deg", "direction_err_deg"}
    out = dict(s)
    out["cases"] = [{k: v for k, v in c.items() if k not in drop} for c in s.get("cases", [])]
    return out


def compare(stock: dict, corrected: dict) -> dict:
    """The paired comparison and the verdict (the rule in the module docstring)."""
    problems = run_problems(_nan_ok(stock)) + run_problems(_nan_ok(corrected))
    if stock.get("term") != "stock" or corrected.get("term") != "corrected":
        problems.append(f"terms are {stock.get('term')!r} / {corrected.get('term')!r}")
    for key in ("commit", "seed"):
        if stock.get(key) != corrected.get(key):
            problems.append(f"{key} differs: {stock.get(key)!r} vs {corrected.get(key)!r}")
    if "dirty" in str(stock.get("commit", "")) or stock.get("commit") in (None, "unknown"):
        problems.append(f"commit {stock.get('commit')!r} is not a clean commit")
    out: dict = {"problems": problems, "tolerance": tolerance()}
    if problems:
        out.update(valid=False, verdict="INCONCLUSIVE", reasons=["the pair of runs is not valid"])
        return out
    pair_err = max(
        float(
            np.abs(
                np.asarray(stock["poses"][k]["start_joint_pos"])
                - np.asarray(corrected["poses"][k]["start_joint_pos"])
            ).max()
        )
        for k in POSES
    )
    tilted = [
        k
        for k in POSES
        if min(stock["poses"][k]["tilt_from_home_deg"], corrected["poses"][k]["tilt_from_home_deg"])
        >= TOL_TILT_DEG
    ]
    if pair_err > TOL_START_JOINT:
        problems.append(f"start joints differ between the runs by {pair_err} rad")
    if len(tilted) < TOL_MIN_TILTED_POSES:
        problems.append(f"only {len(tilted)} hand poses are >= {TOL_TILT_DEG} deg from home")
    a, b = term_stats(stock), term_stats(corrected)
    out.update(
        stock=a,
        corrected=b,
        start_joint_pair_err=pair_err,
        tilted_poses=tilted,
        commit=stock["commit"],
        seed=stock["seed"],
        formulas_on_the_other_run={
            # each run also evaluates BOTH formulas on its own state: they must agree across runs
            "stock_formula_lin_rel_in_corrected_run": {
                k: p["jacobian"]["stock_formula_vs_numerical"]["lin_rel"]
                for k, p in corrected["poses"].items()
            },
            "corrected_formula_lin_rel_in_stock_run": {
                k: p["jacobian"]["corrected_formula_vs_numerical"]["lin_rel"]
                for k, p in stock["poses"].items()
            },
        },
    )
    if problems:
        out.update(valid=False, verdict="INCONCLUSIVE", reasons=["the pair of runs is not valid"])
        return out
    out["valid"] = True
    out["verdict"], out["reasons"] = verdict(a, b)
    return out


def verdict(stock: dict, corrected: dict) -> tuple[str, list[str]]:
    """`(CONFIRMED | NOT_CONFIRMED | INCONCLUSIVE, reasons)` from two `term_stats` of a valid pair."""
    s_jac, c_jac = stock["jac_lin_rel"], corrected["jac_lin_rel"]
    s_leak = stock["open_rot_horizontal_leak_mm_median"]
    c_leak = corrected["open_rot_horizontal_leak_mm_median"]
    if all(v <= TOL_JAC_OK for v in s_jac.values()):
        return "NOT_CONFIRMED", [
            f"the stock term's linear rows are within {TOL_JAC_OK} of the numerical TCP "
            f"Jacobian at every pose (largest {max(s_jac.values()):.4f})"
        ]
    checks = [
        (
            all(v >= TOL_JAC_WRONG for v in s_jac.values()),
            f"stock linear rows >= {TOL_JAC_WRONG} off at every pose (smallest {min(s_jac.values()):.4f})",
        ),
        (
            all(v <= TOL_JAC_OK for v in c_jac.values()),
            f"corrected linear rows <= {TOL_JAC_OK} off at every pose (largest {max(c_jac.values()):.4f})",
        ),
        (
            s_leak >= TOL_LEAK_MM,
            f"stock median TCP displacement in open-loop horizontal rotations >= {TOL_LEAK_MM} mm ({s_leak:.2f})",
        ),
        (
            c_leak <= TOL_LEAK_RATIO * s_leak,
            f"corrected median <= {TOL_LEAK_RATIO} x the stock's ({c_leak:.2f} vs {s_leak:.2f} mm)",
        ),
    ]
    reasons = [("met: " if ok else "NOT met: ") + text for ok, text in checks]
    return ("CONFIRMED" if all(ok for ok, _ in checks) else "INCONCLUSIVE"), reasons


def tolerance() -> dict:
    return {
        "jac_ok": TOL_JAC_OK,
        "jac_wrong": TOL_JAC_WRONG,
        "leak_mm": TOL_LEAK_MM,
        "leak_ratio": TOL_LEAK_RATIO,
        "tilt_deg": TOL_TILT_DEG,
        "min_tilted_poses": TOL_MIN_TILTED_POSES,
        "start_joint": TOL_START_JOINT,
        "contact_n": TOL_CONTACT_N,
        "self_jac": TOL_SELF_JAC,
    }


def format_comparison(c: dict) -> str:
    lines = [f"FRANKA_IK_VERDICT: {c['verdict']}"]
    lines += [f"  problem: {p}" for p in c.get("problems", [])]
    lines += [f"  {r}" for r in c.get("reasons", [])]
    if "stock" in c:
        lines.append(f"  {'quantity':46s} {'stock':>12s} {'corrected':>12s}")
        for k in c["stock"]:
            a, b = c["stock"][k], c["corrected"][k]
            if isinstance(a, dict):
                for pose in a:
                    lines.append(f"  {k + '[' + pose + ']':46s} {a[pose]:12.5f} {b[pose]:12.5f}")
            else:
                lines.append(f"  {k:46s} {a:12.4f} {b:12.4f}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Compare a stock and a corrected Franka IK check run.")
    ap.add_argument("stock")
    ap.add_argument("corrected")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    c = compare(json.loads(Path(a.stock).read_text()), json.loads(Path(a.corrected).read_text()))
    print(format_comparison(c))
    if a.out:
        Path(a.out).write_text(json.dumps(c, indent=2, sort_keys=True) + "\n")
    return 0 if c["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
