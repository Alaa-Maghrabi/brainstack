"""T7 "rock a held stamp" (press + tilt, PREREGISTRATION.md 4.3): the Isaac-Lab-FREE half.

T7 is a train / val TRAINING compound (DECISIONS.md D18, D46): its pair, press + tilt, is not
held out. Everything that can be decided and tested without Kit is here (numpy; the evaluator
also takes torch tensors):

  * `StampParams` / `VARIANTS`   the stamp (a handle and a foot, one rigid body), the surface
  * `draw_episode`               start state + task of one episode, a function of its seed alone
  * `foot_height`, `reference`   where the TCP must be for the foot to touch at a given tilt
  * `hand_clearance`             how far the Franka hand stays off the surface at that tilt
  * the known-load check         `evaluate_force_check`, `require_force_check`: the tolerances,
                                 and the gate that keeps force-based success off until a
                                 record of this very stamp passed them
  * `StampEvaluator`             press AND tilt at the same control step, per env
  * `select_range`               the rule that picks the tilt range from train-seed episodes

Frames: the stamp's axes are the hand's while it is held (x, y = across the fingers, z = the
tool axis, so the FOOT is at +z). Quaternions are (x, y, z, w); angles in rad.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import force  # noqa: E402
import postcond  # noqa: E402
import primitive_eval  # noqa: E402
import primitive_lab as lab  # noqa: E402
from synergy import splits, start_states  # noqa: E402

TASK = "Isaac-Synergy-Stamp-Franka-v0"
COMPOUND = ("press", "tilt")  # the only co-active pair of T7
ALLOWED_SPLITS = ("train", "val")  # never calib, never a test split
FORCE_SOURCE = force.HELD_STAMP_FORCE
RECORD_FILE = HERE / "fixtures" / "stamp_force_check.json"
TOOL_DOWN = (1.0, 0.0, 0.0, 0.0)  # hand z = world -z, hand x = world x, hand y = world -y


class StampConfigError(ValueError):
    pass


class ForceNotValidated(StampConfigError):
    """Force-based success was asked for without a passing known-load check of this stamp."""


# ------------------------------------------------------------------ the scene
@dataclass(frozen=True)
class StampParams:
    name: str
    foot: str
    """`flat`: a square plate that rocks on its edge or corner. `round`: a ball that rolls."""
    tilt_range: tuple[float, float]
    """rad, the task's tilt angles. Above the 10 deg tolerance, or not tilting would pass."""
    length: float = 0.07  # m, TCP (the stamp's origin) to the foot's lowest point, upright
    handle_x: float = 0.03  # m
    width: float = 0.048  # m across the fingers (D20(d): the ID object width)
    handle_top: float = 0.02  # m above the TCP
    handle_bottom: float = 0.04  # m below the TCP, upright
    foot_half: float = 0.02  # m, flat: half the plate's side; its thickness is foot_thick
    foot_thick: float = 0.02  # m
    foot_radius: float = 0.024  # m, round
    friction: float = 1.0  # inside the ID interval 0.8 to 1.2
    mass_range: tuple[float, float] = lab.OBJECT_MASS_RANGE
    surface_size: tuple[float, float, float] = lab.PRESS_SURFACE_SIZE
    surface_pos: tuple[float, float, float] = lab.PRESS_SURFACE_POS
    surface_friction: float = 1.0
    press_xy: tuple[float, float] = (0.50, 0.0)
    joint_noise: float = 0.05  # rad
    inhand_noise: float = lab.INHAND_NOISE
    finger_clearance: float = lab.FINGER_CLEARANCE
    episode_s: float = 12.0

    @property
    def surface_top(self) -> float:
        return self.surface_pos[2] + self.surface_size[2] / 2

    @property
    def ball_depth(self) -> float:
        """m, TCP to the centre of the round foot."""
        return self.length - self.foot_radius

    def fingerprint(self) -> str:
        """What the force check's record is valid for: the bodies, the materials and the
        sensors. The task's tilt range and the randomisation of the start are not part of it."""
        skip = {"name", "tilt_range", "joint_noise", "inhand_noise", "episode_s", "press_xy"}
        body = {k: v for k, v in asdict(self).items() if k not in skip}
        body["source"] = asdict(FORCE_SOURCE)
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]


SWEEP_RANGE = (math.radians(15.0), math.radians(60.0))  # what the feasibility sweep draws from
# The tilt ranges and the default shape are what `select_range` / `select_shape` return on the
# train-seed sweeps recorded in fixtures/stamp_force_check.json (DECISIONS.md D46).
VARIANTS = {
    "flat": StampParams("flat", "flat", (math.radians(15.0), math.radians(35.0))),
    "round": StampParams("round", "round", (math.radians(15.0), math.radians(40.0))),
}
DEFAULT_VARIANT = "round"


def variant(name: str = DEFAULT_VARIANT) -> StampParams:
    if name not in VARIANTS:
        raise StampConfigError(f"unknown stamp variant {name!r}; one of {sorted(VARIANTS)}")
    return VARIANTS[name]


def stamp_boxes(p: StampParams) -> list[tuple[tuple, tuple]]:
    """(size, centre) of the stamp's cuboids in its own frame (the foot is at +z)."""
    h = p.handle_top + p.handle_bottom
    boxes = [((p.handle_x, p.width, h), (0.0, 0.0, (p.handle_bottom - p.handle_top) / 2))]
    if p.foot == "flat":
        top = p.length - p.foot_thick
        if top > p.handle_bottom:  # the neck between the handle and the plate
            boxes.append(
                ((0.02, 0.02, top - p.handle_bottom), (0.0, 0.0, (top + p.handle_bottom) / 2))
            )
        boxes.append(
            (
                (2 * p.foot_half, 2 * p.foot_half, p.foot_thick),
                (0.0, 0.0, p.length - p.foot_thick / 2),
            )
        )
    elif p.foot != "round":
        raise StampConfigError(f"unknown foot {p.foot!r}")
    return boxes


# ------------------------------------------------------------------ episodes
def check_seed(seed: int) -> str:
    """The split of `seed`; only the train and val blocks are accepted."""
    split = splits.split_of(int(seed))
    if split not in ALLOWED_SPLITS:
        raise StampConfigError(f"seed {seed} is a {split} seed: T7 uses {ALLOWED_SPLITS} only")
    return split


@dataclass(frozen=True)
class Episode:
    seed: int
    joint_pos: tuple  # 7 arm joints (rad)
    inhand_xz: tuple[float, float]  # m, the stamp's offset from the TCP along hand x and z
    mass: float  # kg
    axis_xy: tuple[float, float]  # unit horizontal world axis
    angle: float  # rad
    band: tuple[float, float]  # N


def draw_episode(seed: int, p: StampParams) -> Episode:
    """Start state and task of one episode. The band is drawn from the press env's TRAINING
    ranges (D41): not the wipe's band and not a preregistration field."""
    check_seed(seed)
    s, t = splits.rng_for(seed, "stamp_start"), splits.rng_for(seed, "stamp_task")
    q = np.asarray(lab.HOLD_JOINT_POS) + s.uniform(-p.joint_noise, p.joint_noise, 7)
    off = s.uniform(-p.inhand_noise, p.inhand_noise, 2)
    mass = float(s.uniform(*p.mass_range))
    heading = float(t.uniform(0.0, 2 * math.pi))
    angle = float(t.uniform(*p.tilt_range))
    f_min = float(t.uniform(*lab.PRESS_FORCE_MIN_RANGE))
    f_max = f_min + float(t.uniform(*lab.PRESS_BAND_WIDTH_RANGE))
    return Episode(
        int(seed), tuple(float(v) for v in q), (float(off[0]), float(off[1])), mass,
        (math.cos(heading), math.sin(heading)), angle, (f_min, f_max),
    )  # fmt: skip


def plan(axis_x, axis_y, angle, force_min, force_max, p: StampParams) -> dict:
    """T7 as primitive parameters (`postcond.evaluate`'s plan); values are floats or (N,)."""
    return {
        "press": {
            "point_x": p.press_xy[0],
            "point_y": p.press_xy[1],
            "point_z": p.surface_top,
            "force_min": force_min,
            "force_max": force_max,
        },
        "tilt": {"axis_x": axis_x, "axis_y": axis_y, "angle": angle},
    }


# ------------------------------------------------------------------ saved held starts (D47)
SCENE = "stamp"  # `start_states.HeldStartState.scene`
CLEAR_LIFT = 0.5  # m: the stamp is out of the hand's reach for one step (`stamp_mdp.clean_reset`)
ONE_FINGER = 0.055  # m along the stamp's y: beside the left finger, out of the right one's reach
SETTLE_STEPS = 25  # hold steps: the fingers close before a save, un-logged after a restore
# the stamp's offset in the clean reset's one-finger step, x ONE_FINGER, one per try (D47, D58):
# which place a start settles in depends on it and on what the process did before
RESTORE_FIRST_FINGER = (1.0, -1.0, 0.5, 0.75, 1.5, -1.5)
RESTORE_TRIES = len(RESTORE_FIRST_FINGER)  # clean resets per restore
HELD_DRIFT_MAX = 0.003  # m the stamp may move in the hand while they do, else the start is invalid


def held_fields(ep: Episode, p: StampParams) -> dict:
    """What a saved held start records next to the simulator's read-back: the scene, the
    gate's fingerprint, the tool's geometry and the episode's task."""
    return {
        "scene": SCENE,
        "variant": p.name,
        "fingerprint": p.fingerprint(),
        "tool": {
            "foot": p.foot,
            "length": p.length,
            "foot_radius": p.foot_radius,
            "ball_depth": p.ball_depth,
            "width": p.width,
        },
        "task": plan(*ep.axis_xy, ep.angle, *ep.band, p),
    }


def check_held_start(s: start_states.HeldStartState, p: StampParams) -> None:
    """The scene can restore `s`: same stamp, surface and sensor, a train or val seed."""
    if check_seed(s.seed) != s.split:
        raise StampConfigError(f"start state {s.id}: seed {s.seed} is not a {s.split} seed")
    if (s.scene, s.variant, s.fingerprint) != (SCENE, p.name, p.fingerprint()):
        raise StampConfigError(
            f"start state {s.id} is of {s.scene} / {s.variant} / {s.fingerprint}, the env of "
            f"{SCENE} / {p.name} / {p.fingerprint()}"
        )


# ------------------------------------------------------------------ geometry
def rotate(axis_xy, angle, v):
    """`v` (N, 3) turned by `angle` (N,) about the horizontal unit axis (N, 2) (Rodrigues)."""
    a = np.concatenate([np.asarray(axis_xy, float), np.zeros((len(axis_xy), 1))], -1)
    v = np.broadcast_to(np.asarray(v, float), a.shape)
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    return v * c + np.cross(a, v) * s + a * (a * v).sum(-1, keepdims=True) * (1 - c)


def _flat_corners(p: StampParams) -> np.ndarray:
    b = p.foot_half
    return np.array([(x, y, -p.length) for x in (-b, b) for y in (-b, b)])


def reference(p: StampParams, axis_xy, angle) -> tuple[np.ndarray, np.ndarray]:
    """TCP offset (N, 3) from the point of the surface under the upright stamp, and TCP
    orientation (N, 4), when the stamp is tilted by `angle` and its foot just touches.
    flat: it pivots about the corner that stays down. round: the ball rolls without slipping."""
    axis_xy, angle = np.asarray(axis_xy, float), np.asarray(angle, float)
    up = np.array([0.0, 0.0, p.length])
    if p.foot == "flat":
        corners = _flat_corners(p)
        # the corner that a small tilt about this axis moves down the most
        drop = np.stack([rotate(axis_xy, np.full(len(angle), 1e-3), c)[:, 2] for c in corners], -1)
        pivot = corners[drop.argmin(-1)]
        pos = up + pivot - rotate(axis_xy, angle, pivot)
    else:
        centre = np.array([0.0, 0.0, p.foot_radius])
        roll = (
            p.foot_radius
            * angle[:, None]
            * np.stack([axis_xy[:, 1], -axis_xy[:, 0], np.zeros(len(angle))], -1)
        )
        pos = centre + roll + rotate(axis_xy, angle, (0.0, 0.0, p.ball_depth))
    half = angle / 2
    turn = np.stack(
        [axis_xy[:, 0] * np.sin(half), axis_xy[:, 1] * np.sin(half), 0 * half, np.cos(half)], -1
    )
    quat = primitive_eval._quat_mul(turn, np.broadcast_to(np.array(TOOL_DOWN), turn.shape))
    return pos, quat


def foot_height(p: StampParams, axis_xy, angle) -> np.ndarray:
    """(N,) height of the TCP above the surface when the tilted foot just touches (m)."""
    return reference(p, axis_xy, angle)[0][:, 2]


# Franka hand and fingertips as boxes in the TCP frame, upright world axes (half x, half y,
# lowest z): the hand body is 20.4 cm wide and ends 3.7 cm above the TCP; the fingertips end
# 0.9 cm below it. Used for `hand_clearance` only.
HAND_BOX = (0.032, 0.102, 0.037)


def hand_clearance(p: StampParams, axis_xy, angle) -> np.ndarray:
    """(N,) height of the lowest corner of the hand and fingers above the surface (m)."""
    tip = (0.011, p.width / 2 + 0.014, -0.009)
    low = []
    for hx, hy, z in (HAND_BOX, tip):
        for sx in (-1, 1):
            for sy in (-1, 1):
                low.append(rotate(axis_xy, np.asarray(angle, float), (sx * hx, sy * hy, z))[:, 2])
    return foot_height(p, axis_xy, angle) + np.min(low, 0)


# --------------------------------------------------- the known-load check (the gate)
# WRITTEN BEFORE THE FIRST RUN JUDGED BY THEM (DECISIONS.md D46). A reading passes when
# |F - load| <= max(LOAD_TOL_REL x load, LOAD_TOL_ABS) in EVERY env, F = the mean over the last
# 0.5 s. "load" is known without any contact sensor: weight + a force applied to the stamp.
LOAD_TOL_REL = force.STATIC_TOL  # 5 %, D23's static tolerance
LOAD_TOL_ABS = 0.10  # N
GRIP_ONLY_MAX = 0.05  # N: what a stamp held in the air may read, at any sample of the window
MIN_GRIP = 10.0  # N per finger: below this "grip-only" would not test anything
EXTERNAL_LOADS = (0.0, 5.0, 10.0, 20.0)  # N, pushed down on the stamp; covers every D41 band
GRIP_ONLY_LOADS = (0.0, 10.0)  # N, the same push while the stamp hangs in the gripper
LOAD_CASES = ("free", "gripped")
RESET_MAX = force.RESET_FORCE_TOL  # N, right after a reset out of a press


def load_case(kind: str, external_n: float, readings, loads, grip=None) -> dict:
    """One known-load measurement: per-env mean force and per-env load (N)."""
    readings, loads = np.asarray(readings, float), np.asarray(loads, float)
    err = np.abs(readings - loads)
    allowed = np.maximum(LOAD_TOL_REL * loads, LOAD_TOL_ABS)
    out = {
        "case": kind,
        "external_n": float(external_n),
        "envs": int(len(readings)),
        "load_mean_n": round(float(loads.mean()), 5),
        "force_mean_n": round(float(readings.mean()), 5),
        "error_abs_max_n": round(float(err.max()), 5),
        "error_rel_max": round(float((err / np.maximum(loads, 1e-9)).max()), 5),
        "envs_outside_tol": int((~(err <= allowed)).sum()),
    }
    if grip is not None:
        out["grip_per_finger_min_n"] = round(float(np.min(grip)), 4)
    return out


def evaluate_force_check(record: dict) -> list[str]:
    """Failed criteria of a known-load record (empty = pass). A missing case is a failure."""
    problems = []
    if not str(record.get("device", "")).startswith("cuda"):
        problems.append(f"env device {record.get('device')!r} is not a GPU")
    if record.get("force_source") != FORCE_SOURCE.name:
        problems.append(
            f"force source {record.get('force_source')!r}, expected {FORCE_SOURCE.name!r}"
        )
    cases = record.get("loads") or []
    for kind in LOAD_CASES:
        for ext in EXTERNAL_LOADS:
            hit = [c for c in cases if c.get("case") == kind and c.get("external_n") == ext]
            if len(hit) != 1:
                problems.append(f"{kind} + {ext:g} N: {len(hit)} measurements, expected 1")
                continue
            c = hit[0]
            if not c.get("envs") or c.get("envs_outside_tol") != 0:
                problems.append(
                    f"{kind} + {ext:g} N: {c.get('envs_outside_tol')}/{c.get('envs')} envs outside "
                    f"max({LOAD_TOL_REL:.0%}, {LOAD_TOL_ABS} N) of the load (worst {c.get('error_abs_max_n')} N)"
                )
            grip = c.get("grip_per_finger_min_n")
            if kind == "gripped" and not (grip is not None and grip >= MIN_GRIP):
                problems.append(f"gripped + {ext:g} N: the fingers hold with {grip} N, not gripped")
    air = record.get("grip_only") or []
    for ext in GRIP_ONLY_LOADS:
        hit = [c for c in air if c.get("external_n") == ext]
        if len(hit) != 1:
            problems.append(f"grip-only + {ext:g} N: {len(hit)} measurements, expected 1")
            continue
        c = hit[0]
        f, grip = c.get("force_abs_max_n"), c.get("grip_per_finger_min_n")
        if f is None or not f <= GRIP_ONLY_MAX:
            problems.append(
                f"grip-only + {ext:g} N: the stamp sensor reads {f} N, above {GRIP_ONLY_MAX}"
            )
        if grip is None or not grip >= MIN_GRIP:
            problems.append(
                f"grip-only + {ext:g} N: the fingers hold with {grip} N, below {MIN_GRIP}"
            )
    reset = record.get("after_reset") or {}
    before, after = reset.get("before_n_min"), reset.get("after_abs_max_n")
    if before is None or not before >= force.PRESSING_MIN:
        problems.append(f"reset: the stamp was not pressing before it ({before} N)")
    if after is None or not after <= RESET_MAX:
        problems.append(f"reset: the helper reads {after} N right after it, expected 0")
    return problems


def require_force_check(record: dict | None, p: StampParams) -> dict:
    """The gate: `record` unless it is missing, of another stamp / sensor, or outside the
    written tolerances (re-judged here, its own verdict field is not trusted)."""
    if not record:
        raise ForceNotValidated(
            f"stamp {p.name!r}: no known-load record; run `make isaaclab.check TASK=stamp`"
        )
    if record.get("fingerprint") != p.fingerprint():
        raise ForceNotValidated(
            f"stamp {p.name!r} has fingerprint {p.fingerprint()}, the known-load record is of "
            f"{record.get('fingerprint')}: the stamp, the surface or the sensor changed"
        )
    problems = evaluate_force_check(record)
    if problems:
        raise ForceNotValidated(f"stamp {p.name!r}: the known-load check failed: {problems}")
    return record


def committed_record(p: StampParams, path: Path = RECORD_FILE) -> dict | None:
    """The committed known-load record of this variant (written by the GPU check), or None."""
    if not Path(path).is_file():
        return None
    return json.loads(Path(path).read_text())["records"].get(p.name)


# ------------------------------------------------------------------ success
class StampEvaluator:
    """T7's success, one row per env, numpy or torch.

    At every control step `update(state)` scores both post-conditions of PLAN.md 4.3 with the
    shared checkers (`postcond.evaluate`, D9 constants):

      press  the load through the stamp is inside the band now and has been, without a break,
             for >= 0.5 s (`primitive_eval.PressTimer`)
      tilt   the stamp is HELD and turned by the angle +- 10 deg about the axis since `start`

    `both` = press AND tilt at the SAME step. An episode succeeds when `both` is true at its
    LAST step (as the single-primitive teachers are scored), so a stamp that is dropped or a
    press that breaks afterwards is a failure; `ever` says whether it was true at any step.

    It cannot be built without a passing known-load record of this stamp, and it refuses a
    state whose `normal_force` is not `force.HELD_STAMP_FORCE`'s."""

    def __init__(self, num_envs: int, dt: float, p: StampParams, record: dict | None, like=None):
        self.record = require_force_check(record, p)
        self.p, self.num_envs = p, int(num_envs)
        self.timer = primitive_eval.PressTimer(num_envs, dt, like=like)
        self.plan = None
        self._ref = None
        self._started = self._flags()
        self.both, self.ever = self._flags(), self._flags()
        self.last = {}

    def _flags(self):
        return self.timer.count > 0  # all False, in the timer's backend

    def start(self, plan: dict, ref_quat, env_ids=None) -> None:
        """Press and tilt become co-active in `env_ids` (default all): the tilt is measured from
        `ref_quat` (N, 4), the in-band clock restarts. `plan`: `stamp_lab.plan`, (N,) values."""
        self.plan = plan
        ids = slice(None) if env_ids is None else env_ids
        if self._ref is None:
            self._ref = ref_quat * 0
        self._ref[ids] = ref_quat[ids]
        self.timer.reset(env_ids)
        self._started[ids] = True
        self.both[ids] = False
        self.ever[ids] = False

    def update(self, state: dict) -> dict:
        if state.get("force_source") != FORCE_SOURCE.name:
            raise ForceNotValidated(
                f"normal_force comes from {state.get('force_source')!r}; T7 needs {FORCE_SOURCE.name!r}"
            )
        if self.plan is None:
            raise RuntimeError("StampEvaluator.update() before start()")
        band = self.plan["press"]
        seconds = self.timer.update(state["normal_force"], band["force_min"], band["force_max"])
        refs = {"press": {"in_band_s": seconds}, "tilt": {"ref_quat": self._ref}}
        ok = postcond.evaluate(state, self.plan, refs)
        self.both = ok["press"] & ok["tilt"] & self._started
        self.ever = self.ever | self.both
        self.last = {**ok, "both": self.both, "in_band_s": seconds}
        return self.last

    def success(self):
        """(N,) bool: press and tilt hold together at the last step seen."""
        return self.both


# ------------------------------------------------------- choosing shape and range
# The rule, WRITTEN BEFORE THE SWEEP (DECISIONS.md D46). Train seeds only.
BIN_DEG = 5.0
MIN_BIN_SUCCESS = lab.MIN_SCRIPTED_RATE  # 0.90
MIN_BIN_EPISODES = 40
MIN_RANGE_DEG = 10.0  # a narrower range is not a usable tilt task: NOT FEASIBLE


def bin_table(angle_rad, success) -> list[dict]:
    """Success of the scripted episodes per 5 deg of commanded tilt, over the sweep range."""
    deg = np.round(np.degrees(np.asarray(angle_rad, float)), 6)  # 15 deg is 15, not 14.99..
    ok = np.asarray(success, bool)
    lo, hi = (math.degrees(v) for v in SWEEP_RANGE)
    rows = []
    for a in np.arange(round(lo), round(hi) - 1e-9, BIN_DEG):
        m = (deg >= a) & (deg < a + BIN_DEG)
        n = int(m.sum())
        rows.append(
            {
                "from_deg": float(a),
                "to_deg": float(a + BIN_DEG),
                "episodes": n,
                "successes": int(ok[m].sum()),
                "rate": round(float(ok[m].mean()), 4) if n else 0.0,
            }
        )
    return rows


def thin_bins(table: list[dict]) -> list[str]:
    """Bins with too few episodes to judge: the run was too small, which says nothing about
    feasibility."""
    return [
        f"sweep bin {t['from_deg']:g}-{t['to_deg']:g} deg: {t['episodes']} episodes, need {MIN_BIN_EPISODES}"
        for t in table
        if t["episodes"] < MIN_BIN_EPISODES
    ]


def select_range(table: list[dict]) -> tuple[float, float] | None:
    """The contiguous bins from the lowest angle up in which the scripted rock succeeds in at
    least 90 % of the episodes: (lo, hi) deg, or None when they span less than 10 deg."""
    hi = lo = table[0]["from_deg"]
    for row in table:
        if row["episodes"] < MIN_BIN_EPISODES or row["rate"] < MIN_BIN_SUCCESS:
            break
        hi = row["to_deg"]
    return (lo, hi) if hi - lo >= MIN_RANGE_DEG else None


def select_shape(tables: dict) -> tuple[str, tuple[float, float]] | None:
    """The shape with the widest selected range; a tie goes to the higher success inside it.
    None = no stamp supports a usable range: T7 is NOT FEASIBLE."""
    best = None
    for name, table in sorted(tables.items()):
        r = select_range(table)
        if r is None:
            continue
        inside = [t for t in table if t["to_deg"] <= r[1]]
        rate = sum(t["successes"] for t in inside) / sum(t["episodes"] for t in inside)
        key = (r[1] - r[0], rate)
        if best is None or key > best[0]:
            best = (key, name, r)
    return None if best is None else (best[1], best[2])


# ------------------------------------------------------------ the scripted episodes
# Not a policy and not a fusion operator: one time-indexed reference with an integral force
# loop on the height, to show that the scene can be solved and that the evaluator says no when
# it should. mode -> whether the episode may succeed.
MODES = {
    "rock": True,
    "force_only": False,  # presses, never tilts
    "tilt_only": False,  # tilts 3 cm above the surface
    "dropped": False,  # opens the gripper half way through the tilt
    "interrupted": False,  # leaves the surface every 0.4 s
}
MIN_ROCK_SUCCESS = lab.MIN_SCRIPTED_RATE
HOVER = 0.008  # m, foot above the surface before the press
AIR_GAP = 0.03  # m, tilt_only
TILT_RATE = 0.6  # rad/s
APPROACH_S, PRESS_S, HOLD_S = 2.0, 2.0, 1.5
FORCE_GAIN = 0.0015  # m/s per N of force error (the arm gives way ~3.5 N/mm, D23)
PRESS_SPEED = 0.010  # m/s, bound on the height change
INTERRUPT_S, INTERRUPT_LIFT, INTERRUPT_STEPS = 0.4, 0.02, 5  # every s, m up, control steps


def schedule(p: StampParams, dt: float) -> dict:
    """Control steps at which each part of a scripted episode starts."""
    press = round(APPROACH_S / dt)
    compound = press + round(PRESS_S / dt)
    hold = compound + math.ceil(p.tilt_range[1] / TILT_RATE / dt)
    return {"press": press, "compound": compound, "hold": hold, "total": hold + round(HOLD_S / dt)}


def evaluate_demos(demos: dict) -> list[str]:
    """Failed criteria of the scripted episodes on fresh train seeds."""
    problems = []
    for mode, may_succeed in MODES.items():
        d = demos.get(mode)
        if not d or not d.get("episodes"):
            problems.append(f"{mode}: not run")
        elif may_succeed and d["successes"] < MIN_ROCK_SUCCESS * d["episodes"]:
            problems.append(f"{mode}: {d['successes']}/{d['episodes']} < {MIN_ROCK_SUCCESS}")
        elif not may_succeed and (d["successes"] or d["ever"]):
            problems.append(
                f"{mode}: {d['successes']} successes, {d['ever']} at some step, expected 0"
            )
    return problems
