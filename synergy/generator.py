"""Task generator: families -> plans -> labelled episodes (PLAN.md §4.3, §9.2).

A PLAN is a list of STAGES; a stage is a set of co-active primitives, each with its
parameters and a fusion weight. Sequencing = several stages; a compound = one stage
with two primitives. The generator therefore knows, at every step, the active set,
the weights, the parameters and each post-condition (the free labels of §4.3).

FAMILIES below are the Phase 0 SAMPLE families, enough to exercise every Phase 0
primitive, a sequence, a training compound and the held-out compounds. They are
NOT the pre-registered task set: the training compounds and test_compound tasks
are fixed in PREREGISTRATION.md. A family is only offered for the splits the
held-out-pair rule allows (``families_for(split)``).

EXPERT. ``ScriptedExpert`` is a Cartesian controller on privileged state (task-space
deltas, §4.2), one behaviour per primitive; co-active primitives are superposed as
the weight-normalised sum of the per-primitive EE velocities (the F1-style fixed
schedule; Pilot B replaces it with the executor). It exists to drive the sample
datasets and to exercise the labels; it is not a teacher (Eureka + PPO are, §4.4).

RUNNER. ``run_episode(adapter, ...)``: restore the saved start state, then step:
failure hook -> expert action (or the failure's override) -> adapter.step ->
post-conditions -> stage advance. A stage completes on the first step where every
active post-condition holds; ``task_done`` latches when the last stage completes;
the episode ends ``settle_steps`` later, or at ``max_steps`` (task_done False, kept).

RECOVERY (DECISIONS.md D30). A single-primitive transport or tilt stage that follows a
lift stage (directly, or through other single transport / tilt stages in the three-stage
sequences) does not pick a lost object up again inside its own primitive.
The runner counts the consecutive steps on which ``primitives.held`` is false after the
object was held in the stage; at ``HOLD_LOSS_STEPS`` it interrupts the stage and runs
a lift-only RECOVERY stage (the grasp-included lift expert, a fresh lift checker,
height = back to the carry height, i.e. the height the plan's lift stage was asked to
reach, measured from where the object is when the recovery starts). When that lift's
post-condition holds, the interrupted stage starts again with its original
parameters, a fresh checker and a fresh reference. Lift is never active on the same
step as the interrupted primitive. At most ``MAX_RECOVERIES`` per episode; one more
qualifying loss ends the episode there (task_done False, kept).

TRAINING COMPOUND (DECISIONS.md D46, D47). ``COMPOUND_FAMILIES`` holds T7, "rock a held
stamp": press alone brings the held stamp into contact, then press + tilt are co-active.
It runs on another scene from a held start (``start_states.HeldStartState``), is offered
for train and val only, and is never part of the cube scene's default families.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from synergy import SCHEMA_VERSION, failures, held_tool, primitives, schema, splits, start_states
from synergy.primitives import SimState

# ---------------------------------------------------------------- families
# stage = tuple of primitive names (co-active); parameters are drawn per episode.
FAMILIES: dict[str, dict] = {
    "lift": {"stages": [("lift",)], "failure": "knock_away"},
    "push": {"stages": [("push",)], "failure": None},
    "press": {"stages": [("press",)], "failure": "contact_loss_press"},
    "lift_then_transport": {"stages": [("lift",), ("transport",)], "failure": "displace_transport"},
    "lift_then_tilt": {"stages": [("lift",), ("tilt",)], "failure": "slip_tilt"},
    # co-active families; which split may hold them is decided by compound_split.json
    # (under the prereg-v1-draft placeholder all three pairs are held out -> test_compound)
    "carry": {"stages": [("lift", "transport")], "failure": "knock_away"},             # lift+transport
    "lift_and_tilt": {"stages": [("lift", "tilt")], "failure": "slip_tilt"},           # lift+tilt
    "pour": {"stages": [("lift",), ("transport", "tilt")], "failure": "displace_transport"},  # transport+tilt
}
# Longer SEQUENTIAL families for Pilot C (PLAN.md §9.4, t_9fc01d85): three stages, one
# primitive each, so no pair is ever co-active and they are offered wherever the
# two-stage sequences are. They are planned by ``synergy.dataset_manifest`` only:
# ``FAMILIES`` / ``episode_specs`` (the single-run command, the toy decision rows) keep
# their eight sample families and their round-robin.
#   lift_then_transport_then_tilt   carry to the target, then tilt there
#   lift_then_tilt_then_transport   tilt, then carry. TRANSPORT DOES NOT HAVE TO KEEP THE
#       TILT: its post-condition stays the §4.3 one (held, within 3 cm of the target), no
#       tilt label, weight or post-condition is logged in that stage, and task_done does
#       not depend on the orientation at the end. (Keeping a tilt while carrying is the
#       co-active transport+tilt pair, which is held out.) The transport expert commands
#       no rotation, so the hand usually keeps the angle, and an object that was dropped
#       and picked up again in the transport stage arrives untilted; both are accepted.
# ``failures``: the hooks such a family can host; the manifest picks one from the seed.
SEQUENCE_FAMILIES: dict[str, dict] = {
    "lift_then_transport_then_tilt": {"stages": [("lift",), ("transport",), ("tilt",)],
                                      "failure": "displace_transport",
                                      "failures": ("displace_transport", "slip_tilt")},
    "lift_then_tilt_then_transport": {"stages": [("lift",), ("tilt",), ("transport",)],
                                      "failure": "slip_tilt",
                                      "failures": ("slip_tilt", "displace_transport")},
}
ALL_FAMILIES: dict[str, dict] = {**FAMILIES, **SEQUENCE_FAMILIES}
assert len(ALL_FAMILIES) == len(FAMILIES) + len(SEQUENCE_FAMILIES)
# Training compounds (D18, D46): a co-active pair that is NOT held out, for choosing the
# fusion operator on val. NOT in ALL_FAMILIES: they need their own scene and start states,
# so the cube scene's datasets and manifests must not pick them up. ``splits``: the only
# splits they exist in (a training compound has no calib or test episode).
#   rock_stamp   T7. The stamp is in the gripper from the start (a saved, validated held
#                start; grasping it is not part of the task); press alone reaches contact.
COMPOUND_FAMILIES: dict[str, dict] = {
    "rock_stamp": {"stages": [("press",), ("press", "tilt")], "failure": "contact_loss_press",
                   "splits": ("train", "val"), "scene": "stamp"},
}


def family_spec(name: str) -> dict:
    """The family's entry, training compounds included."""
    for pool in (ALL_FAMILIES, COMPOUND_FAMILIES):
        if name in pool:
            return pool[name]
    raise KeyError(f"unknown family {name!r}")


def family_pairs(name: str) -> set[tuple[str, str]]:
    return splits.coactive_pairs(family_spec(name)["stages"])


def check_family_split(name: str, split: str) -> None:
    allowed = family_spec(name).get("splits", splits.SPLITS)
    if split not in allowed:
        raise splits.SplitLeakError(f"family {name!r} exists in {allowed} only, not in {split!r}")


def family_failures(name: str) -> tuple[str, ...]:
    """The failure hooks a family can host (empty: none). The first one is the
    family's ``failure``, the only one ``episode_specs`` ever picks."""
    spec = family_spec(name)
    if "failures" in spec:
        return tuple(spec["failures"])
    return (spec["failure"],) if spec["failure"] else ()


def families_for(split: str, held_out_pairs, pool: dict | None = None) -> list[str]:
    """The families of ``pool`` (default: the eight sample ``FAMILIES``) the held-out-pair
    rule (and the family's own ``splits``, if it names any) allows in ``split``."""
    held = set(held_out_pairs)
    pool = FAMILIES if pool is None else pool
    pool = [f for f in pool if split in pool[f].get("splits", splits.SPLITS)]
    if split == "test_compound":
        return [f for f in pool if family_pairs(f) & held]
    return [f for f in pool if not family_pairs(f) & held]


# ---------------------------------------------------------------- plans
@dataclass
class Stage:
    params: dict[str, dict[str, float]]      # primitive -> its params
    weights: dict[str, float]

    @property
    def active(self) -> tuple[str, ...]:
        return tuple(self.params)


@dataclass
class Plan:
    family: str
    stages: list[Stage]
    instruction: str

    def to_meta(self) -> dict:
        return {"family": self.family, "instruction": self.instruction,
                "stages": [{"params": s.params, "weights": s.weights} for s in self.stages]}


def _unit(angle: float) -> tuple[float, float]:
    return math.cos(angle), math.sin(angle)


def _compound_plan(family: str, seed: int, start: start_states.HeldStartState) -> Plan:
    """A training compound's plan: the parameters SAVED in its held start state, so that the
    generator and every arm of a paired evaluation get the same task."""
    spec = family_spec(family)
    if getattr(start, "scene", None) != spec["scene"] or start.seed != seed:
        raise ValueError(f"{family} needs a saved held start of the {spec['scene']!r} scene made from seed {seed}")
    check_family_split(family, splits.split_of(seed))
    stages = []
    for names in spec["stages"]:
        for p in names:
            primitives.validate_params(p, start.task[p])
        stages.append(Stage(params={p: dict(start.task[p]) for p in names},
                            weights={p: 1.0 / len(names) for p in names}))
    press, tilt = start.task["press"], start.task["tilt"]
    push = f"press the held {spec['scene']} on the surface with {press['force_min']:.0f}-{press['force_max']:.0f} N"
    return Plan(family=family, stages=stages, instruction=(
        f"{push}, then keep pressing while tilting it by {math.degrees(tilt['angle']):.0f} degrees"))


def make_plan(family: str, seed: int, start) -> Plan:
    """Parameters for every stage, from the seed (``rng_for(seed, "plan")``) and the
    start state. Positions are env-local."""
    if family in COMPOUND_FAMILIES:
        return _compound_plan(family, seed, start)
    if family not in ALL_FAMILIES:
        raise KeyError(f"unknown family {family!r}")
    rng = splits.rng_for(seed, "plan")
    ox, oy, oz = start.object_pos
    height = float(rng.uniform(0.08, 0.20))
    tx, ty = float(rng.uniform(*start_states.OBJECT_X)), float(rng.uniform(*start_states.OBJECT_Y))
    t_axis = float(rng.uniform(0, 2 * math.pi))
    t_angle = float(rng.uniform(math.radians(30), math.radians(60)))
    # push towards the workspace centre +-60 deg so the object stays on the table
    centre = math.atan2(0.0 - oy, 0.5 - ox)
    p_dir = centre + float(rng.uniform(-math.pi / 3, math.pi / 3))
    p_dist = float(rng.uniform(0.05, 0.12))
    # press point: a table point at least 12 cm from the object
    for _ in range(100):
        px, py = float(rng.uniform(*start_states.OBJECT_X)), float(rng.uniform(*start_states.OBJECT_Y))
        if math.hypot(px - ox, py - oy) >= 0.12:
            break
    f_min = float(rng.uniform(5.0, 10.0))
    lifted_z = oz + height

    def params_of(prim: str, stage_index: int, stage: tuple) -> dict[str, float]:
        if prim == "lift":
            return {"height": height}
        if prim == "transport":
            # a co-active lift fixes the carry height; after a lift stage, keep z
            return {"target_x": tx, "target_y": ty, "target_z": lifted_z}
        if prim == "tilt":
            ax, ay = _unit(t_axis)
            return {"axis_x": ax, "axis_y": ay, "angle": t_angle}
        if prim == "push":
            dx, dy = _unit(p_dir)
            return {"dir_x": dx, "dir_y": dy, "distance": p_dist}
        if prim == "press":
            return {"point_x": px, "point_y": py, "point_z": start_states.TABLE_Z,
                    "force_min": f_min, "force_max": f_min + 10.0}
        raise NotImplementedError(prim)

    stages = []
    for i, names in enumerate(ALL_FAMILIES[family]["stages"]):
        params = {p: params_of(p, i, names) for p in names}
        for p, v in params.items():
            primitives.validate_params(p, v)
        stages.append(Stage(params=params, weights={p: 1.0 / len(names) for p in names}))
    words = {
        "lift": f"lift the cube by {height * 100:.0f} cm",
        "transport": f"carry it to ({tx:.2f}, {ty:.2f})",
        "tilt": f"tilt it by {math.degrees(t_angle):.0f} degrees",
        "push": f"push the cube {p_dist * 100:.0f} cm",
        "press": f"press the table with {f_min:.0f}-{f_min + 10:.0f} N",
    }
    parts = [" while ".join(words[p] for p in names) for names in ALL_FAMILIES[family]["stages"]]
    return Plan(family=family, stages=stages, instruction=", then ".join(parts))


# ---------------------------------------------------------------- expert
# The action is the TARGET offset of the TCP from its CURRENT pose for this control
# step (Isaac Lab IK-Rel semantics). The Franka's joint PD (HIGH_PD: stiffness 400,
# damping 80, tau ~ 0.2 s) covers only ~10 % of it per 20 ms step (measured in the
# t_e37df680 smoke: 0.7 mm/step for an 8 mm command), so the expert is a P-controller
# on the offset with a cap well above the realised speed, never a velocity command.
# D39 (t_b178938a): the Franka's arm term now HOLDS its commanded target (D34); the expert
# keeps computing this offset from the measured pose and an adapter with ``contract_action``
# turns it into the term's delta from the held target (same goal); the row records that one.
MAX_STEP_POS = 0.05      # m, cap on the commanded offset (~0.25 m/s realised)
MAX_STEP_ROT = 0.30      # rad, cap on the commanded rotation offset
PRESS_KI = 0.0002        # m of commanded penetration per N of force error per step
PRESS_MAX_OFFSET = 0.03  # m
GRASP_ABOVE = 0.08       # m, pre-grasp height above the object centre
CLOSE_STEPS = 12         # control steps to let the fingers close
# Push (D50). The stock scene's arm starts with the hand tilted about 45 deg; a push in that
# pose drags the cube with the palm and runs joint 6 into its limit.
PUSH_ALIGNED = 0.10      # rad, hand upright and square to the push before it goes down

# Recovery of a lost object (DECISIONS.md D30)
RECOVERABLE = ("transport", "tilt")   # single-primitive stages after a lift stage (see recoverable())
# Trigger: consecutive not-held control steps (0.4 s at 50 Hz) that start a recovery. Measured
# on 100 train episodes run with a 50-step trigger (t_6f05346f): no loss of hold ended by
# itself, and a dropped object was at rest after 6 to 14 not-held steps (8 drops), so at 20 the
# recovery height is read from an object that has landed.
HOLD_LOSS_STEPS = 20
RECOVERY_MIN_HEIGHT = 0.02   # m, recovery lift height when the object is less than this below the carry height
MAX_RECOVERIES = 3           # recovery lifts per episode; one more qualifying loss ends the episode


def _clip(v: np.ndarray, cap: float) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v if n <= cap else v * (cap / n)


def yaw_of(q: np.ndarray) -> float:
    x = primitives.quat_apply(q, np.array([1.0, 0.0, 0.0]))
    return math.atan2(x[1], x[0])


def push_hand_quat(ee_quat: np.ndarray, direction: float) -> np.ndarray:
    """The hand pointing straight down with its x axis along the push line, so that the
    fingers' flat side pushes and the wide palm (along y) stays off the object. Of the two
    senses of x (a half turn apart) the one nearer to the hand's present yaw."""
    down = np.array([1.0, 0.0, 0.0, 0.0])   # x ahead, z down
    turn = (direction - yaw_of(ee_quat) + math.pi / 2) % math.pi - math.pi / 2
    return primitives.quat_mul(primitives.quat_from_rotvec(np.array([0.0, 0.0, yaw_of(ee_quat) + turn])), down)


def _wrap_quarter(a: float) -> float:
    """Wrap to (-pi/4, pi/4]: a cube looks the same every 90 degrees."""
    return (a + math.pi / 4) % (math.pi / 2) - math.pi / 4


class GraspHelper:
    """Approach from above, align yaw, descend, close, wait. Shared by every
    primitive of an episode that needs the object in the hand."""

    def __init__(self):
        self.closing = 0
        self._memo: tuple[float, object] | None = None

    def act(self, s: SimState):
        """-> (dpos, drot, grip) until held, None once held. Co-active primitives
        each ask; the helper advances once per state object (memoised on identity:
        a failure re-observes the scene at the same ``t``)."""
        if self._memo is not None and self._memo[0] is s:
            return self._memo[1]
        out = self._act(s)
        self._memo = (s, out)
        return out

    def _act(self, s: SimState):
        if self.closing > 0:   # finish closing before judging the grasp
            self.closing += 1
            if self.closing > CLOSE_STEPS and primitives.held(s):
                self.closing = 0
                return None
            if self.closing > CLOSE_STEPS * 2:  # closed on nothing / lost it: reopen, retry
                self.closing = 0
                return np.array([0.0, 0.0, MAX_STEP_POS]), np.zeros(3), 0.0
            return np.zeros(3), np.zeros(3), 1.0
        if primitives.held(s):
            return None
        yaw_err = _wrap_quarter(yaw_of(s.obj_quat) - yaw_of(s.ee_quat))
        drot = np.array([0.0, 0.0, float(np.clip(yaw_err, -MAX_STEP_ROT, MAX_STEP_ROT))])
        xy_err = float(np.linalg.norm((s.obj_pos - s.ee_pos)[:2]))
        if xy_err > 0.01:
            target = s.obj_pos + np.array([0.0, 0.0, GRASP_ABOVE])
            if s.gripper_width < 0.06:   # keep clear of the object while re-approaching
                target[2] = max(target[2], s.ee_pos[2])
            return target - s.ee_pos, drot, 0.0
        dz = s.obj_pos[2] - s.ee_pos[2]
        if abs(dz) > 0.006 or abs(yaw_err) > 0.05:
            return np.array([s.obj_pos[0] - s.ee_pos[0], s.obj_pos[1] - s.ee_pos[1], dz]), drot, 0.0
        self.closing = 1
        return np.zeros(3), np.zeros(3), 1.0


class PrimitiveExpert:
    def __init__(self, prim: str, params: dict[str, float], grasp: GraspHelper, regrasp: bool = True):
        self.prim, self.p, self.grasp = prim, params, grasp
        # False = the runner recovers a lost object with a lift stage (D30): transport and
        # tilt then wait, fingers closed, instead of opening the hand to grasp again
        self.regrasp = regrasp
        self.ref: SimState | None = None
        self.phase = 0

    def start(self, s: SimState):
        self.ref = s
        self.phase = 0
        self.press_off = 0.0
        if self.prim == "push":
            self.hand_quat = push_hand_quat(s.ee_quat, math.atan2(self.p["dir_y"], self.p["dir_x"]))

    def act(self, s: SimState):
        """-> (dpos | None, drot | None, grip | None): None = no opinion on that part."""
        return getattr(self, f"_{self.prim}")(s)

    # lift: grasp folded in
    def _lift(self, s):
        g = self.grasp.act(s)
        if g is not None:
            return g
        target_obj_z = self.ref.obj_pos[2] + self.p["height"]
        return np.array([0.0, 0.0, target_obj_z - s.obj_pos[2]]), None, 1.0

    def _wait_if_lost(self, s):
        """Not held in a stage the runner recovers: stay put with the fingers closed (a
        momentary loss of hold must not open the hand; a lasting one becomes a lift)."""
        if primitives.held(s):
            return None
        return np.zeros(3), np.zeros(3), 1.0

    def _transport(self, s):
        g = self.grasp.act(s) if self.regrasp else self._wait_if_lost(s)
        if g is not None:
            return g
        target = np.array([self.p["target_x"], self.p["target_y"], self.p["target_z"]])
        return target - s.obj_pos, None, 1.0

    def _tilt(self, s):
        # slipped out / not yet grasped: regrasp (shared, memoised), or wait for the runner
        g = self.grasp.act(s) if self.regrasp else self._wait_if_lost(s)
        if g is not None:
            return g
        if s.obj_pos[2] < self.ref.obj_pos[2] - 0.03:   # regrasped low: back up before tilting
            return np.array([0.0, 0.0, self.ref.obj_pos[2] - s.obj_pos[2]]), None, 1.0
        rel = primitives.quat_mul(s.obj_quat, primitives.quat_conj(self.ref.obj_quat))
        axis = np.array([self.p["axis_x"], self.p["axis_y"], 0.0])
        cur = float(np.dot(primitives.rotvec_from_quat(rel), axis))
        return None, axis * float(np.clip(self.p["angle"] - cur, -MAX_STEP_ROT, MAX_STEP_ROT)), 1.0

    def _press(self, s):
        point = np.array([self.p["point_x"], self.p["point_y"], self.p["point_z"]])
        f = float(s.contact_force[2])
        f_target = 0.5 * (self.p["force_min"] + self.p["force_max"])
        xy = (point - s.ee_pos)[:2]
        if self.phase == 0:   # go above the point, fingers closed
            target = point + np.array([0.0, 0.0, 0.06])
            if np.linalg.norm(target - s.ee_pos) < 0.01:
                self.phase = 1
            return target - s.ee_pos, None, 1.0
        if f <= 0.5 and self.phase == 1:   # descend until contact
            return np.array([xy[0], xy[1], -0.01]), None, 1.0
        # in contact: the commanded penetration below the current pose sets the force
        # (PD pushing on a rigid table), so integrate it on the force error
        self.phase = 2
        self.press_off = float(np.clip(self.press_off + PRESS_KI * (f_target - f),
                                       0.0, PRESS_MAX_OFFSET))
        return np.array([xy[0], xy[1], -self.press_off]), None, 1.0

    def _push(self, s):
        u = np.array([self.p["dir_x"], self.p["dir_y"], 0.0])
        half = 0.5 * s.object_width
        moved = float(np.dot((s.obj_pos - self.ref.obj_pos), u))
        push_z = self.ref.obj_pos[2]
        drot = primitives.rotvec_from_quat(primitives.quat_mul(self.hand_quat, primitives.quat_conj(s.ee_quat)))
        if self.phase == 0:   # above the pre-push point
            pre = s.obj_pos - u * (half + 0.04)
            pre[2] = push_z + 0.08
            if np.linalg.norm(pre - s.ee_pos) < 0.01 and np.linalg.norm(drot) < PUSH_ALIGNED:
                self.phase = 1
            return pre - s.ee_pos, drot, 1.0
        if self.phase == 1:   # down behind the object
            pre = s.obj_pos - u * (half + 0.04)
            pre[2] = push_z
            if np.linalg.norm(pre - s.ee_pos) < 0.008:
                self.phase = 2
            return pre - s.ee_pos, drot, 1.0
        if self.phase == 2:   # push along u, steering the lateral error out
            if moved >= self.p["distance"]:
                self.phase = 3
                return np.zeros(3), drot, 1.0
            lateral = (s.obj_pos - self.ref.obj_pos) - u * moved
            lateral[2] = 0.0
            behind = s.obj_pos - u * (half + 0.012)
            aim = np.array([behind[0], behind[1], push_z]) - s.ee_pos
            # lead the contact point by at most the distance still to go
            lead = min(0.03, self.p["distance"] - moved + 0.005)
            # the flat fingers carry the object with them, so the hand moves against the drift
            # (the opposite sign finished 21 of 40 train pushes, this one 39, t_8b23e35f)
            return aim + u * lead - 0.5 * lateral, drot, 1.0
        return np.array([0.0, 0.0, 0.03]), drot, 1.0   # retreat up, object left at rest


class ScriptedExpert:
    def __init__(self):
        self.grasp = GraspHelper()
        self.experts: dict[str, PrimitiveExpert] = {}
        self.weights: dict[str, float] = {}

    def start_stage(self, stage: Stage, s: SimState, regrasp: bool = True):
        self.experts = {p: PrimitiveExpert(p, prm, self.grasp, regrasp) for p, prm in stage.params.items()}
        self.weights = dict(stage.weights)
        for e in self.experts.values():
            e.start(s)

    def act(self, s: SimState) -> np.ndarray:
        pos_sum, pos_w, rot_sum, rot_w, grips = np.zeros(3), 0.0, np.zeros(3), 0.0, []
        for p, e in self.experts.items():
            dpos, drot, g = e.act(s)
            w = self.weights[p]
            if dpos is not None:
                pos_sum += w * np.asarray(dpos, float)
                pos_w += w
            if drot is not None:
                rot_sum += w * np.asarray(drot, float)
                rot_w += w
            if g is not None:
                grips.append(float(g))
        dpos = _clip(pos_sum / pos_w, MAX_STEP_POS) if pos_w else np.zeros(3)
        drot = _clip(rot_sum / rot_w, MAX_STEP_ROT) if rot_w else np.zeros(3)
        grip = max(grips) if grips else 0.0   # closed if any opinionated primitive wants it
        return np.concatenate([dpos, drot, [grip]]).astype(np.float32)


# ---------------------------------------------------------------- runner
@dataclass
class EpisodeResult:
    data: dict[str, np.ndarray]
    meta: dict
    task: str
    restore_errors: dict = field(default_factory=dict)


def recoverable(plan: Plan, i: int) -> str | None:
    """The primitive of plan stage ``i`` if a loss of hold in it is recovered by a lift
    stage: a single transport or tilt that follows a single lift, directly or through
    other single transport / tilt stages (lift -> transport -> tilt: both). None
    otherwise (co-active stages keep the expert's own regrasp)."""
    def single(j):
        a = plan.stages[j].active
        return a[0] if len(a) == 1 else None

    if single(i) not in RECOVERABLE:
        return None
    j = i - 1
    while j >= 0 and single(j) in RECOVERABLE:
        j -= 1
    return single(i) if j >= 0 and single(j) == "lift" else None


def recovery_height(carry_z: float, obj_z: float) -> tuple[float, bool]:
    """-> (lift height, fallback). The height that brings the object from ``obj_z`` back
    to the interrupted stage's carry height. An object lost less than
    ``RECOVERY_MIN_HEIGHT`` below the carry height (still up there, or above it) gets
    ``RECOVERY_MIN_HEIGHT`` instead: the height is always positive and larger than the
    lift tolerance, so the lift's post-condition cannot hold without a rise."""
    h = float(carry_z) - float(obj_z)
    if not math.isfinite(h):
        raise ValueError(f"recovery height from carry_z={carry_z}, obj_z={obj_z}")
    if h < RECOVERY_MIN_HEIGHT:
        return RECOVERY_MIN_HEIGHT, True
    return h, False


def default_expert(family: str, start, dt: float):
    """The scripted expert that drives ``family``."""
    if family in COMPOUND_FAMILIES:
        return held_tool.HeldToolExpert(start.tool, dt)
    return ScriptedExpert()


def run_episode(adapter, start, start_state_id: str, family: str,
                failure_type: str | None = None, max_steps: int = 600, settle_steps: int = 10,
                prereg_version: str = "none", git_commit: str = "unknown",
                expert=None, hold_loss_steps: int = HOLD_LOSS_STEPS,
                max_recoveries: int = MAX_RECOVERIES) -> EpisodeResult:
    """One labelled episode. ``adapter`` provides ``dt``, ``restore(start) -> (SimState,
    errors)``, ``step(action) -> SimState`` and ``apply_failure(event)``.
    ``hold_loss_steps`` / ``max_recoveries`` default to the D30 constants; other values
    are for measuring them and for tests, and are recorded in the metadata."""
    if hold_loss_steps < 1 or max_recoveries < 0:
        raise ValueError("hold_loss_steps must be >= 1 and max_recoveries >= 0")
    seed, split = start.seed, start.split
    splits.check_seed(split, seed)
    plan = make_plan(family, seed, start)
    schedule = failures.schedule_failure(failure_type, seed) if failure_type else None
    if schedule is not None and not any(schedule.primitive in st.params for st in plan.stages):
        raise ValueError(f"{failure_type} needs {schedule.primitive}, which {family} never activates")
    injector = failures.FailureInjector(schedule, adapter.dt)
    expert = expert or default_expert(family, start, adapter.dt)

    s, errs = adapter.restore(start)
    stage_i = 0
    cur: Stage = plan.stages[0]      # the stage being run: a plan stage or a recovery lift
    checkers = {}
    carry_z: dict[int, float] = {}   # plan stage -> the height the lift stage before it was asked to reach
    recovering: dict | None = None
    recoveries: list[dict] = []
    ignored: list[list[int]] = []    # [first step, length] of not-held runs shorter than the trigger
    seen_held, unheld, cap_hit = False, 0, False

    def begin(st: Stage, state, regrasp=True):
        nonlocal cur, checkers
        cur = st
        checkers = {p: primitives.make_checker(p, prm) for p, prm in st.params.items()}
        for c in checkers.values():
            c.start(state)
        expert.start_stage(st, state, regrasp=regrasp)

    def begin_plan_stage(i, state):
        """Also the RESUME after a recovery: same parameters, fresh checker and expert,
        so the reference (tilt: the object's orientation) is ``state``."""
        nonlocal seen_held, unheld
        begin(plan.stages[i], state, regrasp=recoverable(plan, i) is None)
        if plan.stages[i].active == ("lift",):   # carry height of the stage that follows
            carry_z[i + 1] = float(state.obj_pos[2]) + plan.stages[i].params["lift"]["height"]
        elif i in carry_z:   # transport keeps z and tilt turns in place: same carry height
            carry_z[i + 1] = carry_z[i]
        seen_held, unheld = primitives.held(state), 0

    begin_plan_stage(0, s)
    rows = {k: [] for k in schema.FEATURES}
    done_at = None
    for step in range(max_steps):
        active = cur.active if done_at is None else ()
        event = injector.due(step, active, s)
        if event is not None and event.kind == "object_offset":
            adapter.apply_failure(event)
            s = adapter.observe()
        prim = recoverable(plan, stage_i) if (done_at is None and recovering is None) else None
        if prim is not None:
            if primitives.held(s):
                if unheld:
                    ignored.append([step - unheld, unheld])
                seen_held, unheld = True, 0
            elif seen_held:
                unheld += 1
                if unheld >= hold_loss_steps:
                    if len(recoveries) >= max_recoveries:
                        cap_hit = True   # this row is not logged: the episode ends here
                        break
                    height, fallback = recovery_height(carry_z[stage_i], s.obj_pos[2])
                    recovering = {
                        "primitive": prim, "stage": stage_i, "lost_step": step - unheld + 1,
                        "start_step": step, "end_step": -1, "height": height, "fallback": fallback,
                        "object_z": float(s.obj_pos[2]), "carry_z": carry_z[stage_i],
                        "resume_params": dict(plan.stages[stage_i].params[prim]),
                        "resume_obj_quat": None,
                    }
                    recoveries.append(recovering)
                    begin(Stage(params={"lift": {"height": height}}, weights={"lift": 1.0}), s)
                    active = cur.active
        override = injector.override()
        action = np.asarray(override, dtype=np.float32) if override is not None else expert.act(s)
        to_contract = getattr(adapter, "contract_action", None)   # D39: the arm term's own contract
        if to_contract is not None:
            action = np.asarray(to_contract(action), dtype=np.float32)
        rows["observation.state"].append(schema.state_vector(s))
        rows["action"].append(action)
        rows["active_primitives"].append(primitives.multi_hot(active))
        rows["weights"].append(primitives.weights_vec({p: cur.weights[p] for p in active}))
        rows["params"].append(primitives.pack_params({p: cur.params[p] for p in active}))
        s = adapter.step(action)
        pc = {p: checkers[p].update(s) for p in active}
        rows["postcond"].append(primitives.multi_hot([p for p, ok in pc.items() if ok]))
        inj, code = injector.columns(step)
        rows["failure_injected"].append(inj)
        rows["failure_type"].append(code)
        if done_at is None and active and all(pc.values()):
            if recovering is not None:   # back to the interrupted stage, original parameters
                recovering["end_step"] = step + 1
                recovering["resume_obj_quat"] = [float(x) for x in s.obj_quat]
                recovering = None
                begin_plan_stage(stage_i, s)
            elif stage_i + 1 < len(plan.stages):
                stage_i += 1
                begin_plan_stage(stage_i, s)
            else:
                done_at = step
        rows["task_done"].append(done_at is not None)
        if done_at is not None and step - done_at >= settle_steps:
            break
    T = len(rows["action"])
    data = {k: np.asarray(v) for k, v in rows.items() if k not in schema.NULLABLE}
    data["conformal_set"] = np.full((T, schema.NV), np.nan, dtype=np.float32)
    data["surprise"] = schema.nan_scalar(T)
    data["task_done"] = data["task_done"].astype(bool)
    data["failure_injected"] = data["failure_injected"].astype(bool)
    data["failure_type"] = data["failure_type"].astype(np.int64)
    meta = {
        "seed": seed, "start_state_id": start_state_id, "split": split,
        "embodiment": start.embodiment, "dr": start.dr, "prereg_version": prereg_version,
        "task_family": family, "plan": plan.to_meta(),
        "failure": injector.to_meta(),
        "failure_type": failure_type or "none", "failure_step": injector.fired_step,
        "task_done": done_at is not None, "steps": T,
        "schema_version": SCHEMA_VERSION, "git_commit": git_commit,
        # recovery lifts (D30): rows [start_step, end_step) are labelled lift; end_step -1 = not completed
        "recoveries": recoveries, "recoveries_started": len(recoveries),
        "recoveries_completed": sum(r["end_step"] >= 0 for r in recoveries),
        "recovery_cap_hit": cap_hit, "hold_loss_ignored": ignored,
        "recovery_rule": {"hold_loss_steps": int(hold_loss_steps), "max_recoveries": int(max_recoveries),
                          "min_height": RECOVERY_MIN_HEIGHT},
    }
    return EpisodeResult(data=data, meta=meta, task=plan.instruction, restore_errors=errs)


def episode_specs(split: str, n: int, held_out_pairs, failure_fraction: float = 0.5,
                  first: int = 0, pool: dict | None = None) -> list[dict]:
    """Deterministic (seed, family, failure) for the first ``n`` episodes of a split:
    families round-robin over those the split allows; every other episode (by
    ``failure_fraction``) gets its family's failure hook. ``pool``: as ``families_for``."""
    fams = families_for(split, held_out_pairs, pool)
    if not fams:
        raise ValueError(f"no family is allowed in {split} under held-out pairs {sorted(held_out_pairs)}")
    out = []
    for k in range(first, first + n):
        seed = splits.seed_for(split, k)
        fam = fams[k % len(fams)]
        rng = splits.rng_for(seed, "failure_pick")
        hook = family_spec(fam)["failure"]
        ft = hook if (hook and rng.random() < failure_fraction) else None
        out.append({"seed": seed, "family": fam, "failure_type": ft})
    return out
