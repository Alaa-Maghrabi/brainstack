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
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from synergy import SCHEMA_VERSION, failures, primitives, schema, splits, start_states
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


def family_pairs(name: str) -> set[tuple[str, str]]:
    return splits.coactive_pairs(FAMILIES[name]["stages"])


def families_for(split: str, held_out_pairs) -> list[str]:
    held = set(held_out_pairs)
    if split == "test_compound":
        return [f for f in FAMILIES if family_pairs(f) & held]
    return [f for f in FAMILIES if not family_pairs(f) & held]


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


def make_plan(family: str, seed: int, start: start_states.StartState) -> Plan:
    """Parameters for every stage, from the seed (``rng_for(seed, "plan")``) and the
    start state. Positions are env-local."""
    if family not in FAMILIES:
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
    for i, names in enumerate(FAMILIES[family]["stages"]):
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
    parts = [" while ".join(words[p] for p in names) for names in FAMILIES[family]["stages"]]
    return Plan(family=family, stages=stages, instruction=", then ".join(parts))


# ---------------------------------------------------------------- expert
# The action is the TARGET offset of the TCP from its CURRENT pose for this control
# step (Isaac Lab IK-Rel semantics). The Franka's joint PD (HIGH_PD: stiffness 400,
# damping 80, tau ~ 0.2 s) covers only ~10 % of it per 20 ms step (measured in the
# t_e37df680 smoke: 0.7 mm/step for an 8 mm command), so the expert is a P-controller
# on the offset with a cap well above the realised speed, never a velocity command.
MAX_STEP_POS = 0.05      # m, cap on the commanded offset (~0.25 m/s realised)
MAX_STEP_ROT = 0.30      # rad, cap on the commanded rotation offset
PRESS_KI = 0.0002        # m of commanded penetration per N of force error per step
PRESS_MAX_OFFSET = 0.03  # m
GRASP_ABOVE = 0.08       # m, pre-grasp height above the object centre
CLOSE_STEPS = 12         # control steps to let the fingers close


def _clip(v: np.ndarray, cap: float) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v if n <= cap else v * (cap / n)


def yaw_of(q: np.ndarray) -> float:
    x = primitives.quat_apply(q, np.array([1.0, 0.0, 0.0]))
    return math.atan2(x[1], x[0])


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
    def __init__(self, prim: str, params: dict[str, float], grasp: GraspHelper):
        self.prim, self.p, self.grasp = prim, params, grasp
        self.ref: SimState | None = None
        self.phase = 0

    def start(self, s: SimState):
        self.ref = s
        self.phase = 0
        self.press_off = 0.0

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

    def _transport(self, s):
        g = self.grasp.act(s)
        if g is not None:
            return g
        target = np.array([self.p["target_x"], self.p["target_y"], self.p["target_z"]])
        return target - s.obj_pos, None, 1.0

    def _tilt(self, s):
        g = self.grasp.act(s)
        if g is not None:   # slipped out / not yet grasped: regrasp (shared, memoised)
            return g
        if s.obj_pos[2] < self.ref.obj_pos[2] - 0.03:   # regrasped low: back up before tilting
            return np.array([0.0, 0.0, self.ref.obj_pos[2] - s.obj_pos[2]]), None, 1.0
        rel =primitives.quat_mul(s.obj_quat, primitives.quat_conj(self.ref.obj_quat))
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
        half = start_states.DEXCUBE_HALF * 0.8
        moved = float(np.dot((s.obj_pos - self.ref.obj_pos), u))
        push_z = self.ref.obj_pos[2]
        if self.phase == 0:   # above the pre-push point
            pre = s.obj_pos - u * (half + 0.04)
            pre[2] = push_z + 0.08
            if np.linalg.norm(pre - s.ee_pos) < 0.01:
                self.phase = 1
            return pre - s.ee_pos, None, 1.0
        if self.phase == 1:   # down behind the object
            pre = s.obj_pos - u * (half + 0.04)
            pre[2] = push_z
            if np.linalg.norm(pre - s.ee_pos) < 0.008:
                self.phase = 2
            return pre - s.ee_pos, None, 1.0
        if self.phase == 2:   # push along u, steering the lateral error out
            if moved >= self.p["distance"]:
                self.phase = 3
                return np.zeros(3), None, 1.0
            lateral = (s.obj_pos - self.ref.obj_pos) - u * moved
            lateral[2] = 0.0
            behind = s.obj_pos - u * (half + 0.012)
            aim = np.array([behind[0], behind[1], push_z]) - s.ee_pos
            # lead the contact point by at most the distance still to go
            lead = min(0.03, self.p["distance"] - moved + 0.005)
            return aim + u * lead - 0.5 * lateral, None, 1.0
        return np.array([0.0, 0.0, 0.03]), None, 1.0   # retreat up, object left at rest


class ScriptedExpert:
    def __init__(self):
        self.grasp = GraspHelper()
        self.experts: dict[str, PrimitiveExpert] = {}
        self.weights: dict[str, float] = {}

    def start_stage(self, stage: Stage, s: SimState):
        self.experts = {p: PrimitiveExpert(p, prm, self.grasp) for p, prm in stage.params.items()}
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


def run_episode(adapter, start: start_states.StartState, start_state_id: str, family: str,
                failure_type: str | None = None, max_steps: int = 600, settle_steps: int = 10,
                prereg_version: str = "none", git_commit: str = "unknown",
                expert: ScriptedExpert | None = None) -> EpisodeResult:
    """One labelled episode. ``adapter`` provides ``dt``, ``restore(start) -> (SimState,
    errors)``, ``step(action) -> SimState`` and ``apply_failure(event)``."""
    seed, split = start.seed, start.split
    splits.check_seed(split, seed)
    plan = make_plan(family, seed, start)
    schedule = failures.schedule_failure(failure_type, seed) if failure_type else None
    if schedule is not None and not any(schedule.primitive in st.params for st in plan.stages):
        raise ValueError(f"{failure_type} needs {schedule.primitive}, which {family} never activates")
    injector = failures.FailureInjector(schedule, adapter.dt)
    expert = expert or ScriptedExpert()

    s, errs = adapter.restore(start)
    stage_i = 0
    checkers = {}

    def begin(i, state):
        nonlocal checkers
        st = plan.stages[i]
        checkers = {p: primitives.make_checker(p, prm) for p, prm in st.params.items()}
        for c in checkers.values():
            c.start(state)
        expert.start_stage(st, state)

    begin(0, s)
    rows = {k: [] for k in schema.FEATURES}
    done_at = None
    for step in range(max_steps):
        st = plan.stages[stage_i]
        active = st.active if done_at is None else ()
        event = injector.due(step, active)
        if event is not None and event.kind == "object_offset":
            adapter.apply_failure(event)
            s = adapter.observe()
        override = injector.override()
        action = np.asarray(override, dtype=np.float32) if override is not None else expert.act(s)
        rows["observation.state"].append(schema.state_vector(s))
        rows["action"].append(action)
        rows["active_primitives"].append(primitives.multi_hot(active))
        rows["weights"].append(primitives.weights_vec({p: st.weights[p] for p in active}))
        rows["params"].append(primitives.pack_params({p: st.params[p] for p in active}))
        s = adapter.step(action)
        pc = {p: checkers[p].update(s) for p in active}
        rows["postcond"].append(primitives.multi_hot([p for p, ok in pc.items() if ok]))
        inj, code = injector.columns(step)
        rows["failure_injected"].append(inj)
        rows["failure_type"].append(code)
        if done_at is None and active and all(pc.values()):
            if stage_i + 1 < len(plan.stages):
                stage_i += 1
                begin(stage_i, s)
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
        "failure": schedule.to_meta() if schedule else "",
        "failure_type": failure_type or "none", "failure_step": injector.fired_step,
        "task_done": done_at is not None, "steps": T,
        "schema_version": SCHEMA_VERSION, "git_commit": git_commit,
    }
    return EpisodeResult(data=data, meta=meta, task=plan.instruction, restore_errors=errs)


def episode_specs(split: str, n: int, held_out_pairs, failure_fraction: float = 0.5,
                  first: int = 0) -> list[dict]:
    """Deterministic (seed, family, failure) for the first ``n`` episodes of a split:
    families round-robin over those the split allows; every other episode (by
    ``failure_fraction``) gets its family's failure hook."""
    fams = families_for(split, held_out_pairs)
    if not fams:
        raise ValueError(f"no family is allowed in {split} under held-out pairs {sorted(held_out_pairs)}")
    out = []
    for k in range(first, first + n):
        seed = splits.seed_for(split, k)
        fam = fams[k % len(fams)]
        rng = splits.rng_for(seed, "failure_pick")
        ft = FAMILIES[fam]["failure"] if (FAMILIES[fam]["failure"] and rng.random() < failure_fraction) else None
        out.append({"seed": seed, "family": fam, "failure_type": ft})
    return out
