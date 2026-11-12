#!/usr/bin/env python3
"""M5 criterion 3: an induced failure, a success judge and a re-plan, on the M5 loop.

The same closed loop as reasoner/loop_libero.py — same env, same policy server,
same stepping loop (`loop_libero.run_episode`, entered through its `feed` and
`hooks` seams), same saved start state restored for every arm — with a failure
injected mid-episode and the reasoner kept in the loop to notice and re-plan.

Arms, all from the same restored start state per (task, seed):

  flat_failure     the task instruction for the whole episode; failure injected.
                   No reasoner: the policy alone has to recover. The BASELINE the
                   other arms' recovery is paired against.
  subgoal_failure  the planned subgoals on the blind fixed budget (the M5 loop's
                   subgoal arm); failure injected; no judge, the schedule runs on.
  judge_replan     the same plan and budget, plus the judge; failure injected; a
                   not-achieved verdict after the failure re-plans from the
                   current frame.
  judge_control    judge_replan WITHOUT the failure (so never a re-plan): what
                   the judge says on undisturbed episodes, for the agreement score.

The failure (FailureInjector), once per episode:
  teleport      (default) the task's target object — the first object of interest
                with a free joint — is put back at its start pose through that
                joint (qpos 7, qvel zeroed), the observation re-rendered.
  gripper_open  the gripper action is forced open for `--inject-open-steps` steps.
  fired by `--inject-trigger move` (default: the first time the target is
  `--inject-move-threshold` m from its start pose — i.e. the policy has it) or
  `step` (after `--inject-step` env steps, whatever the object did). An episode
  whose trigger never fires is recorded `injected: false` and is left out of the
  recovery rate, never counted as a recovery. Logged per episode: the step, the
  object pose before and after, the displacement undone.
  "Start pose" is the REST pose, read after `--inject-settle-steps` env steps
  (default 20): a LIBERO reset leaves the objects a few cm above their support
  and they drop (measured on libero_spatial with a do-nothing policy: 7.2 cm on
  task 0, 8.8 on task 4, 14 on task 5, settled within 20 steps). Measured from
  the reset pose that drop alone would fire the move trigger at step 3. No
  failure is induced while the scene settles.

The judge (the plan phase's Cosmos-Reason2-2B, `Planner.judge`, contract in
reasoner/subgoals.py): given the current agentview frame and the TASK
instruction, is the goal achieved, and if not what remains. Asked at a chunk
boundary every `--judge-every` chunks, at the end of every subgoal budget, and
once on the final frame. A reply that fails the verdict checks is no verdict:
counted `invalid`, never acted on. Every verdict is compared with LIBERO's
info["success"] at that moment -> judge_agreement_with_info_success. The judge
never ends an episode: only info["success"] or the step budget does.

The re-plan: at a judge call AFTER the injection, a valid not-achieved verdict
asks the reasoner for a new plan from the CURRENT frame (the plan-phase prompt,
same checks). A valid plan is issued on a fresh fixed-budget schedule over the
steps that are left; an invalid one falls back to the flat instruction. At most
`--max-replans` (default 1); beyond the first, only once the current plan is on
its last subgoal. The loop knows it injected — the judge is not asked to DETECT
the failure, it confirms the goal is still unmet. The simulator is paused while
the reasoner thinks.

VRAM: llama-server (~26 GB) + served GR00T (~6 GiB) + reasoner (~4 GiB) do not
fit the 5090 together, so the in-loop judge runs on the CPU by default
(REASONER_JUDGE_DEVICE=cpu; float32). With REASONER_JUDGE_DEVICE=cuda the judge
is co-resident with the policy server and the summary's vram peak is their SUM.

Usage (scripts/reasoner_loop.sh --recover drives it; direct, inside brainstack-groot):
    python recover_libero.py --output /checkpoints/reasoner/recover/<run> --phase plan [--require-device cuda]
    python recover_libero.py --output /checkpoints/reasoner/recover/<run> --phase run --host 127.0.0.1 --port 8604
    python recover_libero.py --output X --dry-run        # resolved config, no torch/gym/zmq (host ok)
Exit 0 ok · 1 failed · 2 preconditions (missing plans/weights/assets, server never up).
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loop_libero as ll  # noqa: E402
import subgoal_plan as sp  # noqa: E402

ARMS = ("flat_failure", "subgoal_failure", "judge_replan", "judge_control")
# feed: what the policy is told · inject: a failure is induced · judge: the reasoner stays in the loop
ARM_SPEC = {
    "flat_failure": {"feed": "flat", "inject": True, "judge": False},
    "subgoal_failure": {"feed": "subgoal", "inject": True, "judge": False},
    "judge_replan": {"feed": "replan", "inject": True, "judge": True},
    "judge_control": {"feed": "replan", "inject": False, "judge": True},
}
BASELINE_ARM = "flat_failure"
INJECT_KINDS = ("teleport", "gripper_open")
INJECT_TRIGGERS = ("move", "step")
GRIPPER_OPEN = 1.0  # LiberoEnv's action.gripper: 1 = open, 0 = close (it flips the sign for LIBERO itself)
EXIT_PRECONDITION = ll.EXIT_PRECONDITION


# --------------------------------------------------------------------------- #
# the failure injector — pure logic over the simulator's flattened state
# --------------------------------------------------------------------------- #
def target_object(env, name: str | None = None) -> dict:
    """The object a failure is induced on: `name`, else the first object of interest with a free joint.

    Returns {name, joint, qpos: [lo, hi), qvel: [lo, hi)} — the joint's slices in
    MuJoCo's qpos/qvel. A fixture (welded, no joint) cannot be teleported and is skipped.
    """
    _lib, inner = ll._sim_env(env)
    domain = getattr(inner, "env", None)
    if domain is None or not hasattr(domain, "obj_of_interest") or not hasattr(domain, "objects_dict"):
        raise RuntimeError(f"{type(inner).__name__} exposes no task objects (needs .env.obj_of_interest and "
                           ".env.objects_dict, as LIBERO's bddl domain)")
    model = inner.sim.model
    names = [name] if name else list(domain.obj_of_interest)
    for n in names:
        obj = domain.objects_dict.get(n)
        joints = list(getattr(obj, "joints", None) or [])
        if not joints:
            continue
        qpos, qvel = model.get_joint_qpos_addr(joints[0]), model.get_joint_qvel_addr(joints[0])
        if isinstance(qpos, tuple) and qpos[1] - qpos[0] == 7:  # a free joint: xyz + quaternion
            return {"name": n, "joint": joints[0], "qpos": [int(qpos[0]), int(qpos[1])],
                    "qvel": [int(qvel[0]), int(qvel[1])]}
    raise RuntimeError(f"no object with a free joint among {names} — nothing to induce a failure on")


def object_pose(env, target: dict):
    """The target's pose (x, y, z, quaternion — 7 floats), read from the flattened sim state."""
    import numpy as np

    _lib, inner = ll._sim_env(env)
    lo, hi = target["qpos"]
    return np.array(np.asarray(inner.get_sim_state(), dtype=np.float64)[1 + lo:1 + hi])


def teleport_object(env, target: dict, pose):
    """Put the target at `pose` with zero velocity, everything else untouched; returns the re-rendered obs.

    The flattened state is (time, qpos, qvel); it is written back through
    set_init_state — the path the start-state restore uses — so the observation
    the policy sees next is the one after the teleport.
    """
    import numpy as np

    lib, inner = ll._sim_env(env)
    state = np.array(inner.get_sim_state(), dtype=np.float64)
    nq = int(inner.sim.model.nq)
    (lo, hi), (vlo, vhi) = target["qpos"], target["qvel"]
    state[1 + lo:1 + hi] = np.asarray(pose, dtype=np.float64)
    state[1 + nq + vlo:1 + nq + vhi] = 0.0
    return lib._process_observation(inner.set_init_state(state))


def _floats(a) -> list[float]:
    return [round(float(x), 6) for x in a]


class FailureInjector:
    """One induced failure per episode. `start` after the reset, `after_step` after every env step,
    `action` on every action about to be executed, `result` for the episode record."""

    def __init__(self, kind: str = "teleport", trigger: str = "move", at_step: int | None = None,
                 move_threshold: float = 0.08, open_steps: int = 16, target_name: str | None = None,
                 settle_steps: int = 20) -> None:
        if kind not in INJECT_KINDS:
            raise ValueError(f"kind must be one of {INJECT_KINDS}, got {kind!r}")
        if trigger not in INJECT_TRIGGERS:
            raise ValueError(f"trigger must be one of {INJECT_TRIGGERS}, got {trigger!r}")
        if trigger == "step" and (at_step is None or at_step < 1):
            raise ValueError("trigger 'step' needs at_step >= 1")
        if move_threshold <= 0 or open_steps < 1 or settle_steps < 0:
            raise ValueError("move_threshold must be > 0, open_steps >= 1 and settle_steps >= 0")
        if trigger == "step" and at_step < settle_steps:
            raise ValueError(f"at_step {at_step} is inside the {settle_steps} settle steps: the object is still "
                             "dropping onto its support then")
        self.kind, self.trigger, self.at_step = kind, trigger, at_step
        self.move_threshold, self.open_steps, self.target_name = float(move_threshold), int(open_steps), target_name
        self.settle_steps = int(settle_steps)
        # initial = the REST pose: the reference of the move trigger and where a teleport puts the object back
        self.target = self.reset_pose = self.initial = self.event = None
        self.max_displacement = 0.0
        self._open_until = None

    @property
    def injected(self) -> bool:
        return self.event is not None

    @property
    def step(self) -> int | None:
        return self.event["step"] if self.event else None

    def start(self, env) -> None:
        self.target = target_object(env, self.target_name)
        self.reset_pose = object_pose(env, self.target)
        self.initial = self.reset_pose if self.settle_steps == 0 else None
        self.event, self.max_displacement, self._open_until = None, 0.0, None

    def _displacement(self, pose) -> float:
        import numpy as np

        return float(np.linalg.norm(np.asarray(pose[:3]) - self.initial[:3]))

    def after_step(self, env, step: int):
        """After `step` env steps: inject if the trigger fires. Returns the re-rendered obs or None."""
        pose = object_pose(env, self.target)
        if self.initial is None:
            if step < self.settle_steps:
                return None  # the scene is still settling after the reset: no reference pose, no failure yet
            self.initial = pose
        moved = self._displacement(pose)
        if self.injected:
            if self._open_until is not None and step >= self._open_until and self.event["pose_after"] is None:
                self.settle(env)
            return None
        self.max_displacement = max(self.max_displacement, moved)
        fire = step >= self.at_step if self.trigger == "step" else moved >= self.move_threshold
        if not fire:
            return None
        self.event = {"step": int(step), "pose_before": _floats(pose), "pose_after": None,
                      "displacement_before_m": round(moved, 4), "displacement_after_m": None}
        if self.kind == "gripper_open":
            self._open_until = step + self.open_steps
            self.event["open_until_step"] = int(self._open_until)
            return None
        obs = teleport_object(env, self.target, self.initial)
        self.settle(env)
        return obs

    def settle(self, env) -> None:
        """Record where the object is once the failure has taken effect (right after a teleport;
        when the forced-open window closes, or the episode ends inside it)."""
        if self.event is not None and self.event["pose_after"] is None:
            pose = object_pose(env, self.target)
            self.event["pose_after"] = _floats(pose)
            self.event["displacement_after_m"] = round(self._displacement(pose), 4)

    def action(self, step: int, act: dict) -> dict:
        """The action for the env step numbered `step` (0-based): gripper forced open inside the window."""
        if self._open_until is None or not (self.event["step"] <= step < self._open_until):
            return act
        import numpy as np

        act = dict(act)
        act["action.gripper"] = np.full_like(np.asarray(act["action.gripper"], dtype=np.float32), GRIPPER_OPEN)
        return act

    def describe(self) -> dict:
        return {"kind": self.kind, "trigger": self.trigger, "at_step": self.at_step,
                "move_threshold_m": self.move_threshold if self.trigger == "move" else None,
                "open_steps": self.open_steps if self.kind == "gripper_open" else None,
                "settle_steps": self.settle_steps}

    def result(self) -> dict:
        out = {**self.describe(), "injected": self.injected,
               "target": (self.target or {}).get("name"), "joint": (self.target or {}).get("joint"),
               "reset_pose": _floats(self.reset_pose) if self.reset_pose is not None else None,
               "initial_pose": _floats(self.initial) if self.initial is not None else None,
               "settled_m": (round(float(sum((a - b) ** 2 for a, b in zip(self.initial[:3], self.reset_pose[:3]))
                                          ** 0.5), 4) if self.initial is not None else None),
               "max_displacement_before_m": round(self.max_displacement, 4)}
        if self.event:
            out.update(self.event)
        elif self.initial is None:
            out["not_injected_because"] = f"the episode ended inside the {self.settle_steps} settle steps"
        else:
            out["not_injected_because"] = (
                f"the target never moved {self.move_threshold} m from its rest pose" if self.trigger == "move"
                else f"the episode ended before step {self.at_step}")
        return out


# --------------------------------------------------------------------------- #
# the instruction feed whose plan can be replaced mid-episode
# --------------------------------------------------------------------------- #
class ReplanFeed:
    """The subgoal arm's feed (subgoal_plan.InstructionFeed's interface) with `replan`.

    A plan is a SubgoalSchedule over the steps that were left when it was issued;
    a missing/invalid plan is the flat instruction from there on. `at(step)` is
    read once per policy request, so a re-plan takes effect at a chunk boundary.
    """

    def __init__(self, arm: str, instruction: str, subgoals: list[str] | None, max_steps: int,
                 n_action_steps: int, steps_per_subgoal: int | None = None) -> None:
        if n_action_steps < 1 or max_steps < 1:
            raise ValueError("n_action_steps and max_steps must be >= 1")
        self.mode, self.instruction = arm, instruction
        self.max_steps, self.n_action_steps = int(max_steps), int(n_action_steps)
        self.steps_per_subgoal = steps_per_subgoal
        self.plans: list[dict] = []
        self.switches: list[dict] = []
        self._current = None
        self._install(0, subgoals, "plan")
        self.fallback_flat = self.plans[0]["schedule"] is None

    def _install(self, step: int, subgoals: list[str] | None, source: str) -> None:
        subs = list(subgoals) if subgoals else []
        left = self.max_steps - int(step)
        schedule = (sp.SubgoalSchedule(subs, left, self.n_action_steps, self.steps_per_subgoal)
                    if subs and left >= 1 else None)
        self.plans.append({"start_step": int(step), "source": source, "subgoals": subs, "schedule": schedule})

    def _local(self, step: int) -> tuple[dict, int]:
        plan = self.plans[-1]
        return plan, int(step) - plan["start_step"]

    def at(self, step: int) -> tuple[int, str]:
        plan, local = self._local(step)
        schedule = plan["schedule"]
        idx = schedule.index_at(local) if schedule is not None else 0
        text = schedule.subgoals[idx] if schedule is not None else self.instruction
        key = (len(self.plans) - 1, idx)
        if key != self._current:
            self.switches.append({"step": int(step), "plan": key[0], "index": idx, "instruction": text})
            self._current = key
        return idx, text

    def subgoal_budget_ended(self, step: int) -> bool:
        """True at the step where the current plan switches to its next subgoal."""
        plan, local = self._local(step)
        schedule = plan["schedule"]
        return (schedule is not None and local > 0 and local % schedule.budget == 0
                and local // schedule.budget < len(schedule.subgoals))

    def on_last_subgoal(self, step: int) -> bool:
        plan, local = self._local(step)
        schedule = plan["schedule"]
        return schedule is None or schedule.index_at(max(local, 0)) == len(schedule.subgoals) - 1

    def replan(self, step: int, subgoals: list[str] | None) -> None:
        """Replace the plan from env step `step` on; `None` = the flat instruction for the rest."""
        self._install(step, subgoals, "replan")

    def caption(self, idx: int, text: str, step: int) -> list[str]:
        schedule = self.plans[-1]["schedule"]
        n = len(self.plans) - 1
        where = (f"plan {n} subgoal {idx + 1}/{len(schedule.subgoals)}" if schedule is not None
                 else f"plan {n} flat")
        return [f"{where}  step {step}/{self.max_steps}", text]

    def record(self) -> dict:
        first = self.plans[0]
        return {"mode": self.mode,
                "instruction": self.instruction,
                "subgoals": list(first["subgoals"]) if first["schedule"] is not None else [],
                "n_subgoals": len(first["subgoals"]) if first["schedule"] is not None else 0,
                "fallback_flat": self.fallback_flat,
                "schedule": first["schedule"].describe() if first["schedule"] is not None else None,
                "switches": self.switches,
                "subgoals_issued": sum(1 for s in self.switches if self.plans[s["plan"]]["schedule"] is not None),
                "plans": [{"start_step": p["start_step"], "source": p["source"], "subgoals": p["subgoals"],
                           "flat": p["schedule"] is None,
                           "schedule": p["schedule"].describe() if p["schedule"] is not None else None}
                          for p in self.plans]}


# --------------------------------------------------------------------------- #
# the hooks that run_episode calls: injector + judge + re-plan
# --------------------------------------------------------------------------- #
class RecoveryHooks:
    """What one recovery-arm episode adds to loop_libero.run_episode.

    `judge` is anything with judge(frame, goal) -> {achieved, remaining, valid,
    latency_ms, ...} and plan(frame, instruction) -> a plan dict (`valid`,
    `subgoals`, `checks`); `frame` is the uint8 agentview image. `feed` is the
    arm's ReplanFeed when the arm may re-plan.
    """

    def __init__(self, *, arm: str, instruction: str, injector: FailureInjector | None = None, judge=None,
                 feed: ReplanFeed | None = None, judge_every: int = 4, max_replans: int = 1) -> None:
        self.arm, self.instruction = arm, instruction
        self.injector, self.judge, self.feed = injector, judge, feed
        self.judge_every, self.max_replans = int(judge_every), int(max_replans)
        self.chunks = 0
        self.verdicts: list[dict] = []
        self.replans: list[dict] = []

    # --- run_episode's hook interface
    def start(self, env, obs) -> None:
        if self.injector is not None:
            self.injector.start(env)

    def before_chunk(self, env, step: int, obs) -> None:
        chunk, self.chunks = self.chunks, self.chunks + 1
        if self.judge is None:
            return
        reasons = []
        if chunk > 0 and self.judge_every > 0 and chunk % self.judge_every == 0:
            reasons.append("every_k_chunks")
        if self.feed is not None and self.feed.subgoal_budget_ended(step):
            reasons.append("subgoal_budget_end")
        if reasons:
            self._maybe_replan(step, obs, self._ask(step, obs, reasons, info_success=False))

    def action(self, step: int, act: dict) -> dict:
        return self.injector.action(step, act) if self.injector is not None else act

    def after_step(self, env, step: int, obs):
        return self.injector.after_step(env, step) if self.injector is not None else None

    def finish(self, env, step: int, obs, success: bool) -> dict:
        if self.injector is not None:
            self.injector.settle(env)
        if self.judge is not None:
            self._ask(step, obs, ["episode_end"], info_success=success)
        injected = bool(self.injector is not None and self.injector.injected)
        valid = [v for v in self.verdicts if v["valid"]]
        return {"mode": self.arm,
                "arm": self.arm,
                "feed": ARM_SPEC[self.arm]["feed"] if self.arm in ARM_SPEC else None,
                "injection": self.injector.result() if self.injector is not None else None,
                "injected": injected,
                "recovered": bool(success and injected),
                "judge": {"enabled": self.judge is not None,
                          "every_chunks": self.judge_every if self.judge is not None else None,
                          "n_calls": len(self.verdicts),
                          "n_invalid": len(self.verdicts) - len(valid),
                          "n_achieved": sum(1 for v in valid if v["achieved"]),
                          "n_not_achieved": sum(1 for v in valid if not v["achieved"]),
                          "n_agree": sum(1 for v in valid if v["agrees"]),
                          "final": self.verdicts[-1] if self.verdicts else None,
                          "calls": self.verdicts},
                "replans": self.replans,
                "n_replans": len(self.replans)}

    # --- the judge and the re-plan
    def _ask(self, step: int, obs, reasons: list[str], *, info_success: bool) -> dict:
        out = self.judge.judge(obs["video.image"], self.instruction)
        valid = bool(out.get("valid"))
        achieved = bool(out.get("achieved")) if valid else None
        injected_at = self.injector.step if self.injector is not None else None
        verdict = {"step": int(step), "reasons": reasons, "valid": valid, "achieved": achieved,
                   "remaining": out.get("remaining", "") if valid else "",
                   "info_success": bool(info_success),
                   "agrees": (achieved == bool(info_success)) if valid else None,
                   "after_injection": injected_at is not None and step >= injected_at,
                   "latency_ms": out.get("latency_ms"), "raw_reply": out.get("raw_reply"),
                   "checks": out.get("checks")}
        self.verdicts.append(verdict)
        return verdict

    def _maybe_replan(self, step: int, obs, verdict: dict) -> None:
        if self.feed is None or self.injector is None or not self.injector.injected:
            return  # nothing failed (as far as the loop knows): the plan stands
        if not verdict["valid"] or verdict["achieved"]:
            return  # no verdict, or the judge says the goal is met: nothing to re-plan for
        if len(self.replans) >= self.max_replans:
            return
        if self.replans and not self.feed.on_last_subgoal(step):
            return  # a re-plan is already being executed: let it reach its last subgoal first
        plan = self.judge.plan(obs["video.image"], self.instruction)
        subs = sp.plan_subgoals(plan)
        self.feed.replan(step, subs)
        self.replans.append({"step": int(step), "steps_after_injection": int(step) - int(self.injector.step),
                             "verdict_index": len(self.verdicts) - 1, "judge_remaining": verdict["remaining"],
                             "valid": subs is not None, "fallback_flat": subs is None,
                             "subgoals": subs or [], "n_subgoals": len(subs or []),
                             "checks": plan.get("checks"), "latency_ms": plan.get("latency_ms"),
                             "raw_reply": plan.get("raw_reply")})


def build_arm(arm: str, *, instruction: str, subgoals: list[str] | None, max_steps: int, n_action_steps: int,
              steps_per_subgoal: int | None = None, judge=None, judge_every: int = 4, max_replans: int = 1,
              inject_kind: str = "teleport", inject_trigger: str = "move", inject_step: int | None = None,
              inject_move_threshold: float = 0.08, inject_open_steps: int = 16, inject_settle_steps: int = 20):
    """`(feed, hooks)` for one episode of `arm` — what run_episode takes as feed= and hooks=."""
    if arm not in ARM_SPEC:
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
    spec = ARM_SPEC[arm]
    if spec["judge"] and judge is None:
        raise ValueError(f"arm {arm!r} needs a judge")
    if spec["feed"] == "replan":
        feed = ReplanFeed(arm, instruction, subgoals, max_steps, n_action_steps, steps_per_subgoal)
    else:
        feed = sp.InstructionFeed(spec["feed"], instruction, subgoals if spec["feed"] == "subgoal" else None,
                                  max_steps, n_action_steps, steps_per_subgoal)
    injector = (FailureInjector(inject_kind, inject_trigger, inject_step, inject_move_threshold, inject_open_steps,
                                settle_steps=inject_settle_steps)
                if spec["inject"] else None)
    hooks = RecoveryHooks(arm=arm, instruction=instruction, injector=injector,
                          judge=judge if spec["judge"] else None,
                          feed=feed if spec["feed"] == "replan" else None,
                          judge_every=judge_every, max_replans=max_replans)
    return feed, hooks


class ReasonerJudge:
    """The real judge: subgoal_plan.Planner asked through its judge/plan contracts, frames as PIL."""

    def __init__(self, planner, judge_max_new_tokens: int = sp.JUDGE_MAX_NEW_TOKENS) -> None:
        self.planner, self.judge_max_new_tokens = planner, int(judge_max_new_tokens)

    @staticmethod
    def _image(frame):
        from PIL import Image

        return Image.fromarray(frame).convert("RGB")

    def judge(self, frame, goal: str) -> dict:
        return self.planner.judge(self._image(frame), goal, self.judge_max_new_tokens)

    def plan(self, frame, instruction: str) -> dict:
        return self.planner.plan(self._image(frame), instruction)


# --------------------------------------------------------------------------- #
# the summary
# --------------------------------------------------------------------------- #
def _rate(n: int, d: int) -> float | None:
    return (n / d) if d else None


def _agreement(verdicts: list[dict]) -> dict:
    """Agreement of valid verdicts with info['success'] (positive = success)."""
    valid = [v for v in verdicts if v.get("valid")]
    tp = sum(1 for v in valid if v["achieved"] and v["info_success"])
    tn = sum(1 for v in valid if not v["achieved"] and not v["info_success"])
    fp = sum(1 for v in valid if v["achieved"] and not v["info_success"])
    fn = sum(1 for v in valid if not v["achieved"] and v["info_success"])
    return {"calls": len(verdicts), "valid": len(valid), "invalid": len(verdicts) - len(valid),
            "agree": tp + tn, "agreement": _rate(tp + tn, len(valid)),
            "judge_achieved_info_success": tp, "judge_not_achieved_info_fail": tn,
            "judge_achieved_info_fail": fp, "judge_not_achieved_info_success": fn}


def _paired(a_rows: list[dict], b_rows: list[dict]) -> dict:
    """Arm A against arm B on the (task, seed) pairs both ran; recovery on the pairs both were injected in."""
    b_by = {(e.get("task_id"), e["seed"]): e for e in b_rows}
    pairs = [(a, b_by[(a.get("task_id"), a["seed"])]) for a in a_rows if (a.get("task_id"), a["seed"]) in b_by]
    both = [(a, b) for a, b in pairs if a.get("injected") and b.get("injected")]
    ra, rb = sum(1 for a, _ in both if a["success"]), sum(1 for _, b in both if b["success"])
    return {"pairs": len(pairs),
            "wins": sum(1 for a, b in pairs if a["success"] and not b["success"]),
            "losses": sum(1 for a, b in pairs if b["success"] and not a["success"]),
            "both_injected": len(both), "recovered": ra, "recovered_other": rb,
            "recovery_rate": _rate(ra, len(both)), "recovery_rate_other": _rate(rb, len(both)),
            "recovery_wins": sum(1 for a, b in both if a["success"] and not b["success"]),
            "recovery_losses": sum(1 for a, b in both if b["success"] and not a["success"]),
            "same_start_frame": sum(1 for a, b in pairs
                                    if a["start_frame_sha256"] == b["start_frame_sha256"])}


def summarize(episodes: list[dict], plans: dict | None = None, arms=None) -> dict:
    """Per-arm success and recovery, the paired comparisons, the judge's verdicts and agreement, re-plans."""
    arms = [a for a in (arms or ARMS) if any(e["arm"] == a for e in episodes)] or list(arms or ARMS)
    by_arm = {a: [e for e in episodes if e["arm"] == a] for a in arms}

    def mean(xs, nd=3):
        xs = [x for x in xs if x is not None]
        return round(statistics.fmean(xs), nd) if xs else None

    per_arm = {}
    for arm, rows in by_arm.items():
        injected = [e for e in rows if e.get("injected")]
        mismatched = [e for e in rows if not e.get("start_frame_match")]
        verdicts = [v for e in rows for v in e["judge"]["calls"]]
        replans = [r for e in rows for r in e["replans"]]
        block = {
            "episodes": len(rows),
            "n_success": sum(1 for e in rows if e["success"]),
            "success_rate": _rate(sum(1 for e in rows if e["success"]), len(rows)),
            "injected": len(injected),
            "not_injected": len(rows) - len(injected) if ARM_SPEC[arm]["inject"] else None,
            "recovered": sum(1 for e in injected if e["success"]),
            # successes after an injection / episodes with an injection; None for an arm that injects nothing
            "recovery_rate": _rate(sum(1 for e in injected if e["success"]), len(injected)),
            "success_without_injection": sum(1 for e in rows if e["success"] and not e.get("injected")),
            "mean_injection_step": mean([e["injection"]["step"] for e in injected], 1),
            "mean_steps": mean([e["steps"] for e in rows], 1),
            "plan_failures": sum(1 for e in rows if e.get("fallback_flat")) if ARM_SPEC[arm]["feed"] != "flat" else 0,
            "n_replans": len(replans),
            "episodes_replanned": sum(1 for e in rows if e["n_replans"]),
            "replans_valid": sum(1 for r in replans if r["valid"]),
            "replans_fallback_flat": sum(1 for r in replans if r["fallback_flat"]),
            "mean_replan_delay_steps": mean([r["steps_after_injection"] for r in replans], 1),
            "start_frame_matches": len(rows) - len(mismatched),
            "start_frame_mismatches": len(mismatched),
            "start_state_restored": sum(1 for e in rows if e.get("start_state_restored")),
            "policy_latency_ms": mean([e["policy_latency_ms"] for e in rows]),
        }
        if ARM_SPEC[arm]["judge"]:
            block["judge"] = {
                **_agreement(verdicts),
                "achieved": sum(1 for v in verdicts if v["valid"] and v["achieved"]),
                "not_achieved": sum(1 for v in verdicts if v["valid"] and not v["achieved"]),
                "final": _agreement([e["judge"]["final"] for e in rows if e["judge"]["final"]]),
                "latency_ms": (round(statistics.median([v["latency_ms"] for v in verdicts
                                                        if v.get("latency_ms") is not None]), 1)
                               if any(v.get("latency_ms") is not None for v in verdicts) else None),
            }
        per_arm[arm] = block

    judged = [e for e in episodes if e["judge"]["enabled"]]
    all_verdicts = [v for e in judged for v in e["judge"]["calls"]]
    finals = [e["judge"]["final"] for e in judged if e["judge"]["final"]]
    lat = [v["latency_ms"] for v in all_verdicts if v.get("latency_ms") is not None]
    judge = {
        **_agreement(all_verdicts),
        "final": _agreement(finals),
        # split by whether a failure was induced in the episode, so the score can be read on both
        "episodes_with_failure": _agreement([v for e in judged if e.get("injected") for v in e["judge"]["calls"]]),
        "episodes_without_failure": _agreement([v for e in judged if not e.get("injected")
                                                for v in e["judge"]["calls"]]),
        "latency_ms": round(statistics.median(lat), 1) if lat else None,
        "note": "agreement = valid verdicts whose `achieved` equals info['success'] at that step / valid verdicts; "
                "mid-episode calls are made only while info['success'] is false, `final` is the last frame only",
    }
    paired = {}
    for arm in arms:
        if arm != BASELINE_ARM and BASELINE_ARM in by_arm:
            paired[f"{arm}_vs_{BASELINE_ARM}"] = _paired(by_arm[arm], by_arm[BASELINE_ARM])
    if "judge_replan" in by_arm and "subgoal_failure" in by_arm:
        paired["judge_replan_vs_subgoal_failure"] = _paired(by_arm["judge_replan"], by_arm["subgoal_failure"])

    mismatched = [e for e in episodes if not e.get("start_frame_match")]
    per_task: dict = {}
    for e in episodes:
        row = per_task.setdefault(e.get("task_id"), {"task_id": e.get("task_id"), "task_name": e.get("task_name"),
                                                     "instruction": e.get("instruction")})
        for k, inc in ((f"n_{e['arm']}", 1), (f"success_{e['arm']}", int(e["success"])),
                       (f"injected_{e['arm']}", int(bool(e.get("injected"))))):
            row[k] = row.get(k, 0) + inc
    plan_rows = list((plans or {}).get("plans", {}).values())
    replan_lat = [r["latency_ms"] for e in episodes for r in e["replans"] if r.get("latency_ms") is not None]
    return {
        "recovery": True,
        "arms": arms,
        "baseline_arm": BASELINE_ARM,
        "episodes": len(episodes),
        "per_arm": per_arm,
        "paired": paired,
        "judge": judge,
        "judge_agreement_with_info_success": judge["agreement"],
        "n_replans": sum(e["n_replans"] for e in episodes),
        "replan_latency_ms": round(statistics.median(replan_lat), 1) if replan_lat else None,
        "reasoner_latency_ms": mean([p.get("latency_ms") for p in plan_rows]),
        "policy_latency_ms": mean([e["policy_latency_ms"] for e in episodes]),
        "start_frame_mismatches": len(mismatched),
        "start_frame_mismatch_episodes": [
            f"{e.get('plan_key') or ll.plan_key(e.get('task_id') or 0, e['seed'])}_{e['arm']}" for e in mismatched],
        "start_state_restored": sum(1 for e in episodes if e.get("start_state_restored")),
        "per_task": [per_task[k] for k in sorted(per_task, key=lambda x: (x is None, x))],
    }


def tracking(summary: dict) -> dict:
    """The flat metrics/params the wrapper logs to the tracked run (None = not measured, not logged)."""
    m: dict = {"episodes": summary["episodes"], "n_replans": summary["n_replans"],
               "start_frame_mismatches": summary["start_frame_mismatches"],
               "start_state_restored": summary["start_state_restored"],
               "judge_agreement_with_info_success": summary["judge"]["agreement"],
               "judge_agreement_final": summary["judge"]["final"]["agreement"],
               "judge_agreement_with_failure": summary["judge"]["episodes_with_failure"]["agreement"],
               "judge_agreement_without_failure": summary["judge"]["episodes_without_failure"]["agreement"],
               "judge_calls": summary["judge"]["calls"], "judge_invalid": summary["judge"]["invalid"],
               "judge_latency_ms": summary["judge"]["latency_ms"],
               "replan_latency_ms": summary.get("replan_latency_ms"),
               "policy_latency_ms": summary.get("policy_latency_ms"),
               "reasoner_latency_ms": summary.get("reasoner_latency_ms"),
               "loop_seconds": summary.get("loop_seconds"), "max_episode_steps": summary.get("max_episode_steps")}
    for arm, b in summary["per_arm"].items():
        m.update({f"success_rate_{arm}": b["success_rate"], f"recovery_rate_{arm}": b["recovery_rate"],
                  f"episodes_{arm}": b["episodes"], f"injected_{arm}": b["injected"],
                  f"start_frame_matches_{arm}": b["start_frame_matches"]})
        if ARM_SPEC[arm]["judge"]:
            m.update({f"n_replans_{arm}": b["n_replans"], f"judge_achieved_{arm}": b["judge"]["achieved"],
                      f"judge_not_achieved_{arm}": b["judge"]["not_achieved"]})
    for name, p in summary["paired"].items():
        m.update({f"paired_recovery_wins_{name}": p["recovery_wins"],
                  f"paired_recovery_losses_{name}": p["recovery_losses"],
                  f"paired_both_injected_{name}": p["both_injected"]})
    vram = summary.get("vram") or {}
    if vram.get("measured"):
        m["vram_peak_gib"] = vram["peak_allocated_gib"]
        for part in ("reasoner", "policy", "judge"):
            if (vram.get(part) or {}).get("measured"):
                m[f"vram_peak_gib_{part}"] = vram[part]["peak_allocated_gib"]
    inj = summary.get("injection") or {}
    params = {"policy": summary.get("policy"), "reasoner": (summary.get("reasoner") or {}).get("model_dir"),
              "env": f"libero/{summary.get('task_suite')}", "tasks": len(summary.get("task_ids") or []),
              "episodes_per_task": summary.get("episodes_per_task"), "arms": ",".join(summary["arms"]),
              "injection": f"{inj.get('kind')}@{inj.get('trigger')}", "judge_every_chunks": summary.get("judge_every"),
              "judge_device": (summary.get("judge_reasoner") or {}).get("device"),
              "max_replans": summary.get("max_replans"), "n_action_steps": summary.get("n_action_steps"),
              "seed": summary.get("seed"), "mujoco_gl": summary.get("mujoco_gl"), "finetuned": "true"}
    round4 = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items() if v is not None}
    return {"metrics": round4, "params": {k: v for k, v in params.items() if v is not None}}


# --------------------------------------------------------------------------- #
# the run phase (in-image) and the CLI
# --------------------------------------------------------------------------- #
def parse_arms(text: str) -> list[str]:
    arms = [a for a in text.split(",") if a]
    bad = [a for a in arms if a not in ARM_SPEC]
    if bad or not arms:
        print(f"--arms: unknown {bad}; choose from {ARMS}", file=sys.stderr)
        raise SystemExit(EXIT_PRECONDITION)
    return arms


def arm_kwargs(args) -> dict:
    return {"steps_per_subgoal": args.steps_per_subgoal, "judge_every": args.judge_every,
            "max_replans": args.max_replans, "inject_kind": args.inject, "inject_trigger": args.inject_trigger,
            "inject_step": args.inject_step, "inject_move_threshold": args.inject_move_threshold,
            "inject_open_steps": args.inject_open_steps, "inject_settle_steps": args.inject_settle_steps}


def run_phase(args, suite, task_ids: list[int], plans_doc: dict, out_dir: str,
              plans_dir: str | None = None, judge=None) -> dict:
    sys.path.insert(0, ll.GROOT_DIR)
    try:
        import policy_client as pc
    except ImportError as exc:
        print(f"BLOCKED: cannot import groot/policy_client.py from {ll.GROOT_DIR} ({exc}) — "
              "run inside brainstack-groot", file=sys.stderr)
        raise SystemExit(EXIT_PRECONDITION)

    arms = parse_arms(args.arms)
    max_steps = args.max_episode_steps or ll.DEFAULT_MAX_STEPS[args.task_suite]
    episodes_dir = os.path.join(out_dir, "episodes")
    os.makedirs(episodes_dir, exist_ok=True)
    plans = plans_doc.get("plans", {})
    plans_dir = plans_dir or out_dir
    stateless = sorted(k for k, p in plans.items() if not p.get("start_state"))
    if stateless:
        print(f"REFUSED: {len(stateless)}/{len(plans)} plans carry no saved start state (e.g. {stateless[0]}) — "
              "the arms cannot be paired on a seed-only reset; re-run --phase plan (with --overwrite)",
              file=sys.stderr)
        raise SystemExit(EXIT_PRECONDITION)
    video_dir = ll.resolve_video_dir(args, out_dir)
    if video_dir:
        os.makedirs(video_dir, exist_ok=True)
    t_start = time.time()

    if getattr(args, "edge_budget", False):
        print("note: --edge-budget in the recovery loop caps the plan-phase reasoner only; the in-loop judge is "
              "not capped and this summary carries no edge block (use make reasoner.loop for an edge row)",
              file=sys.stderr)
    # The judge: the reasoner stays loaded for the whole run phase, beside the policy server.
    planner = None
    judge_block = {"device": None, "note": "no arm with a judge"}
    if judge is None and any(ARM_SPEC[a]["judge"] for a in arms):
        planner = sp.load_planner(args.reasoner_model, args.judge_device, args.max_new_tokens, None,
                                  EXIT_PRECONDITION)
        judge = ReasonerJudge(planner, args.judge_max_new_tokens)
        judge_block = {**planner.describe(), "judge_max_new_tokens": args.judge_max_new_tokens}

    with pc.PolicyClient(args.host, args.port, args.timeout_ms) as client:
        print(f"waiting for tcp://{args.host}:{args.port} (up to {args.ready_timeout:.0f}s) ...", flush=True)
        try:
            waited = client.wait_ready(args.ready_timeout)
        except pc.PolicyClientError as exc:
            print(f"LOOP_FAILED: {exc}", file=sys.stderr)
            raise SystemExit(EXIT_PRECONDITION)
        info = client.info()
        modality = info["modality"]
        action_keys, state_keys, video_keys = modality["action"], modality["state"], modality["video"]
        language_key = modality["language"][0] if modality.get("language") else ll.LANGUAGE_KEY
        horizon = int(info["action_horizon"])
        if args.n_action_steps > horizon:
            print(f"--n-action-steps {args.n_action_steps} > server action_horizon {horizon}", file=sys.stderr)
            raise SystemExit(EXIT_PRECONDITION)
        print(f"server: {info.get('policy')} ({info.get('embodiment_tag')}), action_horizon {horizon}, "
              f"execute {args.n_action_steps}, answered after {waited:.1f}s")
        print(f"env: {args.task_suite}, {len(task_ids)} tasks x {args.episodes} episodes x {arms}, "
              f"max {max_steps} steps, MUJOCO_GL={os.environ.get('MUJOCO_GL', 'egl')}, seed {args.seed}")
        print(f"failure: {args.inject} on trigger {args.inject_trigger}"
              + (f" (step {args.inject_step})" if args.inject_trigger == "step"
                 else f" (target {args.inject_move_threshold} m from its rest pose)")
              + f", after {args.inject_settle_steps} settle steps"
              + f"; judge every {args.judge_every} chunks on {judge_block.get('device')}, "
                f"max {args.max_replans} re-plan(s)")

        records = []
        for task_id in task_ids:
            task = suite.get_task(task_id)
            env = ll.make_env(task)
            t_task = time.perf_counter()
            try:
                for ep in range(args.episodes):
                    seed = ll.episode_seed(args.seed, task_id, ep)
                    key = ll.plan_key(task_id, seed)
                    plan = plans.get(key)
                    subs = sp.plan_subgoals(plan)
                    try:
                        start_state = ll.load_start_state(plan, plans_dir)
                    except (OSError, ValueError) as exc:
                        print(f"LOOP_FAILED: task {task_id} seed {seed}: start state: {exc}", file=sys.stderr)
                        raise SystemExit(1)
                    planned_sha = (plan or {}).get("start_frame_sha256")
                    for arm in arms:
                        feed, hooks = build_arm(arm, instruction=task.language, subgoals=subs, max_steps=max_steps,
                                                n_action_steps=args.n_action_steps, judge=judge, **arm_kwargs(args))
                        recorder = (ll.EpisodeVideo(ll.video_path(video_dir, task_id, seed, arm))
                                    if video_dir else None)
                        try:
                            rec = ll.run_episode(env, client, mode=ARM_SPEC[arm]["feed"], instruction=task.language,
                                                 subgoals=subs, seed=seed, max_steps=max_steps,
                                                 n_action_steps=args.n_action_steps, action_keys=action_keys,
                                                 state_keys=state_keys, video_keys=video_keys,
                                                 language_key=language_key, action_horizon=horizon,
                                                 start_state=start_state, planned_frame_sha256=planned_sha,
                                                 recorder=recorder, feed=feed, hooks=hooks)
                        except (pc.PolicyClientError, pc.PolicyServerError) as exc:
                            print(f"LOOP_FAILED: task {task_id} seed {seed} {arm}: {exc}", file=sys.stderr)
                            raise SystemExit(1)
                        finally:
                            if recorder is not None:
                                recorder.close()
                        rec["video"] = (os.path.relpath(recorder.path, out_dir)
                                        if recorder is not None and recorder.n_frames else None)
                        rec["video_frames"] = recorder.n_frames if recorder is not None else None
                        rec.update({"task_id": task_id, "task_name": task.name, "task_suite": args.task_suite,
                                    "episode": ep, "plan_key": key, "plan_valid": bool(plan and plan.get("valid")),
                                    "plan_checks": (plan or {}).get("checks"),
                                    "reasoner_latency_ms": (plan or {}).get("latency_ms"),
                                    "policy": info.get("policy"), "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
                        with open(os.path.join(episodes_dir, f"{key}_{arm}.json"), "w") as fh:
                            json.dump(rec, fh, indent=2)
                            fh.write("\n")
                        records.append(rec)
                        inj = rec["injection"]
                        what = ("no failure" if inj is None else
                                f"failure @{inj['step']}" if inj["injected"] else "failure NOT injected")
                        jd = rec["judge"]
                        extra = (f", judge {jd['n_achieved']}+/{jd['n_not_achieved']}-/{jd['n_invalid']}?"
                                 f", {rec['n_replans']} re-plan(s)" if jd["enabled"] else "")
                        print(f"  {'ok ' if rec['success'] else '-- '} task {task_id:2d} seed {seed} {arm:15s} "
                              f"{rec['steps']:3d} steps, {what}{extra}"
                              + ("" if rec["start_frame_match"] else "  [START FRAME != PLANNED]"), flush=True)
            finally:
                env.close()
            done = [r for r in records if r["task_id"] == task_id]
            print(f"  task {task_id:2d}: " + "  ".join(
                f"{a} {sum(r['success'] for r in done if r['arm'] == a)}/{sum(1 for r in done if r['arm'] == a)}"
                for a in arms) + f"  {time.perf_counter() - t_task:.0f}s  {task.language}", flush=True)
        info_after = client.info()

    summary = summarize(records, plans_doc, arms)
    policy_vram = info_after.get("vram") or info.get("vram") or {"measured": False}
    reasoner_vram = (plans_doc.get("reasoner") or {}).get("vram") or {"measured": False}
    judge_vram = planner.close() if planner is not None else {"measured": False}
    co_resident = bool(judge_vram.get("measured") and policy_vram.get("measured"))
    peaks = [v["peak_allocated_gib"] for v in (policy_vram, reasoner_vram) if v.get("measured")]
    if co_resident:  # judge and policy held GPU memory at the same time: their peaks add up
        peaks.append(round(policy_vram["peak_allocated_gib"] + judge_vram["peak_allocated_gib"], 3))
    summary.update({
        "task_suite": args.task_suite, "task_ids": task_ids, "episodes_per_task": args.episodes,
        "seed": args.seed, "max_episode_steps": max_steps, "n_action_steps": args.n_action_steps,
        "steps_per_subgoal_override": args.steps_per_subgoal, "action_horizon": horizon,
        "injection": FailureInjector(args.inject, args.inject_trigger, args.inject_step,
                                     args.inject_move_threshold, args.inject_open_steps,
                                     settle_steps=args.inject_settle_steps).describe(),
        "judge_every": args.judge_every, "max_replans": args.max_replans,
        "policy": info.get("policy"), "embodiment_tag": info.get("embodiment_tag"), "host": args.host, "port": args.port,
        "server_requests_served": info_after.get("requests_served"), "ready_wait_s": round(waited, 1),
        "mujoco_gl": os.environ.get("MUJOCO_GL", "egl"), "video_dir": video_dir,
        "reasoner": plans_doc.get("reasoner"), "judge_reasoner": judge_block,
        "plans_json": os.path.join(plans_dir, "plans.json"),
        "plans_valid": plans_doc.get("n_valid"), "plans_total": plans_doc.get("n_plans"),
        "vram": {"measured": bool(peaks), "peak_allocated_gib": max(peaks) if peaks else None,
                 "reasoner": reasoner_vram, "policy": policy_vram, "judge": judge_vram,
                 "judge_co_resident_with_policy": co_resident,
                 "note": ("the judge shared the GPU with the policy server: peak = policy + judge" if co_resident
                          else "the in-loop judge ran on the CPU; plan-phase reasoner and policy server ran "
                               "sequentially: peak = max of the two")},
        "harness": "gr00t.eval.sim.LIBERO.libero_env (upstream) stepped by reasoner/loop_libero.run_episode with "
                   "reasoner/recover_libero.py hooks; policy via groot/policy_client.py -> serve_policy.py",
        "loop_seconds": round(time.time() - t_start, 1),
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    })
    summary["tracking"] = tracking(summary)
    path = os.path.join(out_dir, "summary.json")
    with open(path, "w") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    def pct(x):
        return "n/a" if x is None else f"{x:.4f}"

    print()
    for arm in arms:
        b = summary["per_arm"][arm]
        print(f"{arm:15s} success {b['n_success']}/{b['episodes']} = {pct(b['success_rate'])}   "
              f"recovery {b['recovered']}/{b['injected']} = {pct(b['recovery_rate'])}   "
              f"re-plans {b['n_replans']}")
    for name, p in summary["paired"].items():
        print(f"paired {name}: both injected {p['both_injected']}, recovered {p['recovered']} vs "
              f"{p['recovered_other']}, wins {p['recovery_wins']}, losses {p['recovery_losses']}")
    j = summary["judge"]
    print(f"judge: {j['calls']} calls ({j['invalid']} invalid), agreement with info success {pct(j['agreement'])} "
          f"(final frames {pct(j['final']['agreement'])}), median {j['latency_ms']} ms; "
          f"policy {summary['policy_latency_ms']} ms, peak VRAM {summary['vram']['peak_allocated_gib']} GiB, "
          f"{summary['loop_seconds']} s")
    n_bad = summary["start_frame_mismatches"]
    if n_bad:
        print(f"WARNING: {n_bad}/{summary['episodes']} episodes did NOT start on the planned frame "
              f"({', '.join(summary['start_frame_mismatch_episodes'][:6])}{' ...' if n_bad > 6 else ''}); "
              "the rates above include them", file=sys.stderr)
    else:
        print(f"start frames: all {summary['episodes']} episodes started on the planned frame "
              f"({summary['start_state_restored']} from a restored state)")
    print(f"summary.json: {path}")
    print("RECOVER_OK")
    return summary


def build_parser():
    ap = ll.build_parser(__doc__)
    ap.add_argument("--arms", default=",".join(ARMS), help=f"comma-separated subset of {','.join(ARMS)}")
    ap.add_argument("--inject", default="teleport", choices=INJECT_KINDS,
                    help="the induced failure: teleport the target object back to its start pose, or force the gripper open")
    ap.add_argument("--inject-trigger", default="move", choices=INJECT_TRIGGERS,
                    help="move: when the target first is --inject-move-threshold from its start pose; step: at --inject-step")
    ap.add_argument("--inject-step", type=int, default=None, help="env step of the failure (trigger step)")
    ap.add_argument("--inject-move-threshold", type=float, default=0.08, help="metres (trigger move)")
    ap.add_argument("--inject-open-steps", type=int, default=16, help="env steps the gripper is held open (gripper_open)")
    ap.add_argument("--inject-settle-steps", type=int, default=20,
                    help="env steps before the target's rest pose is read and a failure may be induced")
    ap.add_argument("--judge-every", type=int, default=4, help="judge every K chunks (0: only at subgoal budget ends and the end)")
    ap.add_argument("--judge-max-new-tokens", type=int, default=sp.JUDGE_MAX_NEW_TOKENS)
    ap.add_argument("--judge-device", default=os.environ.get("REASONER_JUDGE_DEVICE", "cpu"),
                    choices=["auto", "cuda", "cpu"],
                    help="device of the in-loop judge (env REASONER_JUDGE_DEVICE; default cpu — see the VRAM note)")
    ap.add_argument("--max-replans", type=int, default=1, help="re-plans allowed per episode")
    return ap


def parse_args(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.inject_trigger == "step" and (args.inject_step is None or args.inject_step < 1):
        ap.error("--inject-trigger step needs --inject-step N (N >= 1)")
    if args.judge_every < 0 or args.max_replans < 0 or args.judge_max_new_tokens < 1:
        ap.error("--judge-every and --max-replans must be >= 0, --judge-max-new-tokens >= 1")
    if args.inject_move_threshold <= 0 or args.inject_open_steps < 1 or args.inject_settle_steps < 0:
        ap.error("--inject-move-threshold must be > 0, --inject-open-steps >= 1, --inject-settle-steps >= 0")
    if args.inject_trigger == "step" and args.inject_step < args.inject_settle_steps:
        ap.error(f"--inject-step {args.inject_step} is inside the {args.inject_settle_steps} settle steps "
                 "(the object is still dropping onto its support); raise it or lower --inject-settle-steps")
    return args


def resolved_config(args) -> dict:
    cfg = ll.resolved_config(args)
    arms = parse_arms(args.arms)
    per_arm = cfg["episodes_total"] // max(1, len(cfg.pop("modes")))
    cfg.update({
        "arms": {a: ARM_SPEC[a] for a in arms}, "baseline_arm": BASELINE_ARM,
        "episodes_total": per_arm * len(arms),
        "injection": FailureInjector(args.inject, args.inject_trigger, args.inject_step,
                                     args.inject_move_threshold, args.inject_open_steps,
                                     settle_steps=args.inject_settle_steps).describe(),
        "judge": {"every_chunks": args.judge_every, "also": "at every subgoal budget end and on the final frame",
                  "device": args.judge_device, "max_new_tokens": args.judge_max_new_tokens,
                  "goal": "the task instruction", "contract": "reasoner/subgoals.py evaluate_verdict"},
        "replan": {"rule": "valid not-achieved verdict after the injection -> plan again from the current frame; "
                           "invalid new plan -> flat instruction", "max_replans": args.max_replans},
    })
    return cfg


def main(argv=None) -> int:
    return ll.run_cli(parse_args(argv), run_phase, resolved_config)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        sys.exit(1)
