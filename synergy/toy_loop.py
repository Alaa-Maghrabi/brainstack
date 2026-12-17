"""Toy end-to-end loop: the on-robot loop of PLAN.md §4.1 wired from the toy modules.

Notebook 10 runs this. Per ACTION CHUNK (``CHUNK`` control steps), on privileged state:

    observation -> decision model -> conformal set -> decision rule -> executor fusion
                -> environment -> post-conditions -> forward-model surprise -> (correction)

Every part is a stand-in that already has its own notebook; this file only wires them:

* observation    ``schema.state_vector`` of the kinematic fake (``fake_sim``), plus the task
                 family and the plan's parameters (``toy_decision.generator_features``).
* decision       ``toy_decision.fit`` on generator episodes, split-conformal sets,
                 ``toy_decision.decide``. A set the rule cannot act on (incompatible or
                 unseen pair, empty set, a primitive the plan has no parameters for) is
                 ESCALATED: the plan's current stage answers, as the stand-in for the
                 teacher VLM. An unseen pair is never blended here (``unseen="escalate"``),
                 so no held-out compound is co-activated before PREREGISTRATION.md is
                 approved; ``splits.check_episode_split`` re-checks every executed set.
* executor       ``toy_executor.ExactField`` over the vocabulary with the IDLE null (the
                 regime where F2 is an exact sum, notebook 07) and ``integrate`` (F2, Euler
                 steps). The commanded delta of each active primitive comes from the
                 generator's scripted per-primitive controller (``generator.PrimitiveExpert``)
                 with the PLAN's parameters; the decision model's parameter head is not
                 used for control. The flow carries 6 numbers (position and rotation
                 delta); the gripper bit is "closed if any active primitive wants it".
* environment    ``fake_sim.FakeFrankaScene`` and the generator's failure hooks.
* post-conds     ``primitives.make_checker`` per stage, as in ``generator.run_episode``.
* surprise       ``toy_forward`` (ridge model, normalised error, conformal threshold) on
                 an 8-number privileged latent and the chunk's actions.

CORRECTION (H4). When a chunk's surprise exceeds the threshold, the corrective primitive
``grasp`` (re-approach and close) is added to the sum as one more F2 term
(``correction="superpose"``), if a chosen primitive needs the object in the hand; for the
others (push, press) the toy has no corrective primitive and an alarm changes nothing.
Toy construction, stated plainly: a primitive that needs the object in the hand acquires
it at the start (grasp is folded into lift, as in the generator's labels), but once the
object has been held and is lost, that primitive has no command until the object is held
again. Re-acquiring it is the corrective term's job (while that term is in the sum the
primitive leaves the acquisition to it, so the command is not counted twice), so with
``correction="none"`` a lost object stays lost. ``correction="stop"`` is the
stop-and-replan baseline: zero actions for ``replan_chunks`` chunks, then the corrective
term alone. On the fake there is nothing a lift or transport can usefully do while the
object lies on the table, so superposition gains only the stall here; concurrent progress
under correction is what notebook 07 measures.

Train / val / calib only: a test split raises (DECISIONS.md D11). Pure numpy.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from synergy import failures, fake_sim, generator, primitives, schema, splits, start_states
from synergy import toy_decision as td
from synergy import toy_executor as te
from synergy import toy_forward as tf
from synergy.primitives import VOCAB

CHUNK = 4                                   # control steps per action chunk
FLOW_DIM = 6                                # position delta (3) + rotation delta (3)
CORRECTIVE = "grasp"
HOLDING = tuple(k for k, want in td.GRIPPER_WANT.items() if want == "closed" and k != CORRECTIVE)
CORRECTIONS = ("superpose", "stop", "none")
LATENT_NAMES = ("ee_x", "ee_y", "ee_z", "obj_x", "obj_y", "obj_z", "gripper_width", "obj_to_ee")
_CENTRE = np.array([0.5, 0.0, 0.0])
_LATENT_GAIN = 10.0                         # metres -> decimetres, so the latent is O(1)
# The S2 re-plan measured on the desktop (reasoner.edge, device=rtx5090, p50 1115 ms; a
# desktop reference, not an edge latency) in chunks of CHUNK * dt = 80 ms.
REPLAN_CHUNKS = 14


def _require_non_test(split: str) -> None:
    if split not in splits.SPLITS:
        raise KeyError(f"unknown split {split!r}; one of {splits.SPLITS}")
    if split in splits.TEST_SPLITS:
        raise splits.SplitLeakError(
            f"refusing {split}: the toy loop runs on train / val / calib only; no test split is read or "
            "generated before PREREGISTRATION.md is approved (PLAN.md §3 rule 3, DECISIONS.md D11)")


def latent(s: primitives.SimState) -> np.ndarray:
    """The 8-number privileged latent the toy forward model predicts (``LATENT_NAMES``)."""
    ee, obj = np.asarray(s.ee_pos, float), np.asarray(s.obj_pos, float)
    return _LATENT_GAIN * np.concatenate([ee - _CENTRE, obj - _CENTRE, [float(s.gripper_width)],
                                          [float(np.linalg.norm(obj - ee))]])


def executor_field(seed: int = 0) -> te.ExactField:
    """The toy flow field over the vocabulary: every primitive commands all six numbers,
    idle null, so F2 adds the active primitives' commands exactly (notebook 07)."""
    axes = tuple(range(FLOW_DIM))
    spec = te.ToySpec(dim=FLOW_DIM, primitives=tuple((k, axes) for k in VOCAB), off_axis="pinned")
    return te.ExactField(spec, null="idle", seed=seed)


# --------------------------------------------------------------------------- teachers
class TeacherBank:
    """The commanded delta of each primitive: the generator's scripted controllers with
    the plan's parameters, plus the corrective ``grasp`` (the shared ``GraspHelper``)."""

    def __init__(self, plan: generator.Plan):
        self.helper = generator.GraspHelper()
        self.params = {k: prm for st in plan.stages for k, prm in st.params.items()}
        self.experts: dict[str, generator.PrimitiveExpert] = {}
        self.held_once = False
        self.held_now = False               # held, and the grasp helper is not mid-closing
        self.lost = False                   # held before, not held now (privileged)

    def observe(self, s: primitives.SimState) -> None:
        """Once per chunk, before any ``command``."""
        self.held_now = primitives.held(s) and self.helper.closing == 0
        if self.held_now:
            self.held_once, self.lost = True, False
        elif self.held_once and not primitives.held(s):
            self.lost = True

    def command(self, k: str, s: primitives.SimState, corrective: bool = False):
        """``(dpos | None, drot | None, grip | None)``, or ``None`` when ``k`` has nothing
        to command in this state. ``KeyError`` when the plan has no parameters for ``k``.
        ``corrective``: the corrective grasp is in this chunk's sum, so a primitive that
        needs the object leaves acquiring it to that term (one command, not two)."""
        if k == CORRECTIVE:
            out = self.helper.act(s)
            if out is None:                 # held again: the correction is finished
                self.lost = False
            return out
        if k not in self.params:
            raise KeyError(f"the plan has no parameters for {k!r} (it names {sorted(self.params)})")
        if k not in self.experts:
            self.experts[k] = generator.PrimitiveExpert(k, self.params[k], self.helper)
            self.experts[k].start(s)
        if k in HOLDING and (self.lost or (corrective and not self.held_now)):
            return None
        return self.experts[k].act(s)


def theta_of(command) -> np.ndarray:
    """A teacher command as the flow field's 6-number condition (units of the generator's
    per-step caps, so a full-speed command has norm 1)."""
    dpos, drot, _ = command
    p = np.zeros(3) if dpos is None else generator._clip(np.asarray(dpos, float), generator.MAX_STEP_POS)
    r = np.zeros(3) if drot is None else generator._clip(np.asarray(drot, float), generator.MAX_STEP_ROT)
    return np.concatenate([p / generator.MAX_STEP_POS, r / generator.MAX_STEP_ROT])


def fuse(fld, terms, n_euler: int, rng: np.random.Generator, n_samples: int = 32, op: str = "F2") -> np.ndarray:
    """The executor: ``n_euler`` Euler steps of the fused field, mean over ``n_samples``
    noise draws, back in metres / radians and capped like the scripted expert's action."""
    if not terms:
        return np.zeros(FLOW_DIM)
    a = te.integrate(fld, op, list(terms), n_euler, rng.standard_normal((n_samples, FLOW_DIM))).mean(0)
    return np.concatenate([generator._clip(a[:3] * generator.MAX_STEP_POS, generator.MAX_STEP_POS),
                           generator._clip(a[3:] * generator.MAX_STEP_ROT, generator.MAX_STEP_ROT)])


# --------------------------------------------------------------------------- modules
@dataclass
class Modules:
    decision: object                        # contract.Selector
    qhat: float
    compat: td.CompatTable
    field: object                           # contract.VelocityField
    forward: object | None = None           # contract.ForwardModel
    scale: np.ndarray | None = None
    threshold: float = float("inf")
    info: dict = field(default_factory=dict)


@dataclass
class LoopRun:
    split: str
    seed: int
    family: str
    failure_type: str | None
    correction: str
    decide_with: str
    oracle: list = field(default_factory=list)          # per chunk: the plan's active stage (names)
    conformal_set: list = field(default_factory=list)   # per chunk: bool (K,)
    kind: list = field(default_factory=list)            # per chunk: td.KINDS
    source: list = field(default_factory=list)          # per chunk: "model" | "teacher" | "plan"
    terms: list = field(default_factory=list)           # per chunk: {name: weight} actually fused
    p_failing: list = field(default_factory=list)
    surprise: list = field(default_factory=list)
    alarm: list = field(default_factory=list)
    correcting: list = field(default_factory=list)
    stopped: list = field(default_factory=list)         # per chunk: a zero-action stall (stop-and-replan)
    held: list = field(default_factory=list)
    postcond: list = field(default_factory=list)        # per chunk: every active post-condition held at its end
    stage: list = field(default_factory=list)
    obj_pos: list = field(default_factory=list)
    z: list = field(default_factory=list)               # (C + 1) latents
    actions: list = field(default_factory=list)         # (C, CHUNK * 7) applied actions
    task_done: bool = False
    done_chunk: int | None = None
    failure_chunk: int | None = None
    alarm_chunk: int | None = None                      # first alarm at or after the failure
    recovered_chunk: int | None = None                  # first chunk after the failure with the object held
    queue: list = field(default_factory=list)           # "none fits" contexts (the new-primitive queue)
    k: int = -1                                         # episode index in the split

    @property
    def n_chunks(self) -> int:
        return len(self.kind)

    def set_sizes(self) -> np.ndarray:
        return np.asarray([int(np.sum(c)) for c in self.conformal_set])

    def weights(self) -> np.ndarray:
        """(C, K) fused weight per vocabulary slot (0 = not in the sum)."""
        out = np.zeros((self.n_chunks, len(VOCAB)))
        for c, t in enumerate(self.terms):
            for k, w in t.items():
                out[c, VOCAB.index(k)] = w
        return out

    def agreement(self) -> float:
        """Share of chunks where the conformal set IS the plan's active stage."""
        same = [tuple(td.set_names(c)) == tuple(k for k in VOCAB if k in o)
                for c, o in zip(self.conformal_set, self.oracle)]
        return float(np.mean(same)) if same else float("nan")

    def episode(self) -> tf.Episode:
        """The run as a forward-model episode (latent per chunk boundary, chunk actions)."""
        return tf.Episode(np.asarray(self.z), np.asarray(self.actions), self.seed, self.failure_type,
                          self.failure_chunk)


def _surprise(mods: Modules, z0, a, z1, seed: int) -> float:
    if mods.forward is None:
        return float("nan")
    return float(tf.surprise(mods.forward, tf.Episode(np.stack([z0, z1]), a[None], seed), mods.scale)[0])


def run_loop(mods: Modules, split: str, k: int, family: str, failure_type: str | None = None,
             correction: str = "superpose", decide_with: str = "model", max_chunks: int = 300,
             replan_chunks: int = REPLAN_CHUNKS, n_euler: int = 10, n_samples: int = 32,
             held_out_pairs=None) -> LoopRun:
    """Episode ``k`` of ``split`` through the whole loop. ``decide_with="plan"`` skips the
    decision model (the plan's stage is executed; used to collect forward-model data)."""
    _require_non_test(split)
    if correction not in CORRECTIONS:
        raise ValueError(f"correction must be one of {CORRECTIONS}, got {correction!r}")
    if decide_with not in ("model", "plan"):
        raise ValueError(f"decide_with must be 'model' or 'plan', got {decide_with!r}")
    if not 5 <= n_euler <= 10:
        raise ValueError(f"the executor integrates in 5-10 Euler steps (PLAN.md §4.5), got {n_euler}")
    held_out = splits.load_compound_split()["held_out_pairs"] if held_out_pairs is None else held_out_pairs
    seed = splits.seed_for(split, k)
    scene = fake_sim.FakeFrankaScene()
    start = start_states.sample_start_state(split, seed, scene.default_joint_pos)
    plan = generator.make_plan(family, seed, start)
    splits.check_episode_split(split, [st.active for st in plan.stages], held_out)
    schedule = failures.schedule_failure(failure_type, seed) if failure_type else None
    if schedule is not None and schedule.primitive not in {p for st in plan.stages for p in st.params}:
        raise ValueError(f"{failure_type} needs {schedule.primitive}, which {family} never activates")
    injector = failures.FailureInjector(schedule, scene.dt)
    bank = TeacherBank(plan)
    rng = splits.rng_for(seed, "toy_loop")
    queue = td.NewPrimitiveQueue()
    plan_meta = plan.to_meta()
    run = LoopRun(split, seed, family, failure_type, correction, decide_with, queue=queue, k=k)

    s, _ = scene.restore(start)
    stage_i, checkers = 0, {}

    def begin(i, state):
        nonlocal checkers
        checkers = {p: primitives.make_checker(p, prm) for p, prm in plan.stages[i].params.items()}
        for c in checkers.values():
            c.start(state)

    begin(0, s)
    step, grip, correcting, stall = 0, 0.0, False, 0
    run.z.append(latent(s))
    for c in range(max_chunks):
        st = plan.stages[stage_i]
        oracle = st.active
        # observation -> decision model -> conformal set -> decision rule
        pred = mods.decision.predict(td.generator_features(schema.state_vector(s), family, plan_meta))
        cset = td.prediction_sets(pred["p_active"], mods.qhat)[0]
        d = td.decide(cset, mods.compat, pred["weights"][0], queue, context={"seed": seed, "chunk": c})
        executable = d.kind in ("act", "blend") and all(p in bank.params for p in d.primitives)
        if executable and td.splits.coactive_pairs([d.primitives]) & set(held_out):
            executable = False                          # never co-activate a held-out pair
        if decide_with == "plan":
            chosen, source = dict(st.weights), "plan"
        elif executable:
            chosen, source = dict(d.weights), "model"
        else:                                           # escalate / none fits -> the teacher answers
            chosen, source = dict(st.weights), "teacher"
        if len(chosen) == 1:
            chosen = {p: 1.0 for p in chosen}           # a single primitive runs at full weight

        # correction: one more term in the sum, or the stop-and-replan baseline
        # (the toy has one corrective primitive, the re-grasp; it applies when a chosen
        # primitive needs the object in the hand, otherwise an alarm changes nothing)
        bank.observe(s)
        stopped = False
        needs_object = any(p in HOLDING for p in chosen)
        if correcting and correction == "stop" and stall > 0:
            stall, stopped, chosen = stall - 1, True, {}
        elif correcting and not needs_object:
            correcting = False
        elif correcting and correction == "stop":
            chosen = {CORRECTIVE: 1.0}
        elif correcting and correction == "superpose":
            chosen[CORRECTIVE] = 1.0
        terms, grips = [], []
        for p, w in chosen.items():
            cmd = bank.command(p, s, corrective=CORRECTIVE in chosen)
            if cmd is None:
                continue
            terms.append(te.Term(p, theta_of(cmd), w))
            if cmd[2] is not None:
                grips.append(float(cmd[2]))
        if correcting and not stopped and not bank.lost and CORRECTIVE not in {t.k for t in terms}:
            correcting = False                          # the corrective term had nothing left to do
        if grips:
            grip = max(grips)
        action = np.concatenate([fuse(mods.field, terms, n_euler, rng, n_samples), [grip]]).astype(np.float32)

        # environment, CHUNK control steps, with the generator's failure hooks and checkers
        applied, ok = [], False
        for _ in range(CHUNK):
            active = plan.stages[stage_i].active if run.done_chunk is None else ()
            event = injector.due(step, active, s)
            if event is not None and event.kind == "object_offset":
                scene.apply_failure(event)
            if event is not None and run.failure_chunk is None:
                run.failure_chunk = c
            override = injector.override()
            a = np.asarray(override, np.float32) if override is not None else action
            s = scene.step(a)
            applied.append(a)
            step += 1
            pc = {p: checkers[p].update(s) for p in active}
            if active:                              # done inside this chunk: its last check stands
                ok = all(pc.values())
            if run.done_chunk is None and ok:
                if stage_i + 1 < len(plan.stages):
                    stage_i += 1
                    begin(stage_i, s)
                else:
                    run.done_chunk, run.task_done = c, True
        z0, z1, flat = run.z[-1], latent(s), np.concatenate(applied)
        sur = _surprise(mods, z0, flat, z1, seed)
        alarm = bool(sur > mods.threshold)
        if alarm and not correcting and correction != "none":
            correcting, stall = True, replan_chunks
        if alarm and run.failure_chunk is not None and run.alarm_chunk is None:
            run.alarm_chunk = c
        if run.failure_chunk is not None and c > run.failure_chunk and run.recovered_chunk is None \
                and primitives.held(s):
            run.recovered_chunk = c

        run.oracle.append(tuple(oracle))
        run.conformal_set.append(np.asarray(cset, bool))
        run.kind.append(d.kind)
        run.source.append(source)
        run.terms.append({t.k: float(t.w) for t in terms})
        run.p_failing.append(float(pred["p_failing"][0]))
        run.surprise.append(sur)
        run.alarm.append(alarm)
        run.correcting.append(bool(correcting))
        run.stopped.append(stopped)
        run.held.append(bool(primitives.held(s)))
        run.postcond.append(ok)
        run.stage.append(stage_i)
        run.obj_pos.append(np.asarray(s.obj_pos, float).copy())
        run.z.append(z1)
        run.actions.append(flat)
        if run.task_done:
            break
    # D11 belt and braces: nothing that ran co-activated a held-out pair
    splits.check_episode_split(split, [tuple(t) for t in run.terms], held_out)
    return run


# --------------------------------------------------------------------------- building the toy stack
def loop_specs(split: str, n: int, failure_fraction: float = 0.0, held_out_pairs=None, first: int = 0,
               families=None) -> list[dict]:
    """``generator.episode_specs`` with the episode index, optionally only some families."""
    _require_non_test(split)
    held_out = splits.load_compound_split()["held_out_pairs"] if held_out_pairs is None else held_out_pairs
    out = []
    for i, spec in enumerate(generator.episode_specs(split, n, held_out, failure_fraction, first)):
        if families is None or spec["family"] in families:
            out.append({**spec, "k": first + i})
    return out


def build_modules(n_train: int = 40, n_calib: int = 40, n_forward: int = 30, alpha: float = 0.1,
                  alpha_alarm: float = 0.1, epochs: int = 40, seed: int = 0, families=None) -> Modules:
    """Fit and calibrate the toy stack: decision model on generator episodes of ``train``,
    q-hat on ``calib``; the forward model on nominal loop rollouts of ``train`` (run with
    the fitted decision model), its alarm threshold on nominal loop rollouts of ``calib``
    (per episode: ``alpha_alarm`` is the chance that a nominal episode raises an alarm)."""
    g_train = td.generator_dataset("train", n_train)
    decision = td.fit(g_train, epochs=epochs, seed=seed)
    qhat = td.calibrate(decision, td.generator_dataset("calib", n_calib), alpha)
    compat = td.CompatTable.from_training(td.active_sets_of(g_train["active"]), unseen="escalate")
    mods = Modules(decision, qhat, compat, executor_field(seed))
    nominal = {split: [run_loop(mods, split, sp["k"], sp["family"])
                       for sp in loop_specs(split, n_forward, families=families)]
               for split in ("train", "calib")}
    mods.forward, mods.scale = tf.fit([r.episode() for r in nominal["train"]], seed=seed)
    mods.threshold = tf.calibrate(mods.forward, [r.episode() for r in nominal["calib"]], mods.scale, alpha_alarm)
    mods.info = {"n_train_rows": int(len(g_train["X"])), "n_forward_train": len(nominal["train"]),
                 "n_forward_calib": len(nominal["calib"]), "alpha": alpha, "alpha_alarm": alpha_alarm,
                 "nominal_done": {sp: int(sum(r.task_done for r in rs)) for sp, rs in nominal.items()}}
    return mods


def scripted_episode(split: str, k: int, family: str, failure_type: str | None = None):
    """The same episode driven by the generator's scripted expert at control rate
    (``generator.run_episode`` on the fake): the reference the loop is compared with."""
    _require_non_test(split)
    scene = fake_sim.FakeFrankaScene()
    start = start_states.sample_start_state(split, splits.seed_for(split, k), scene.default_joint_pos)
    return generator.run_episode(scene, start, start.id, family, failure_type)


def failure_suite(mods: Modules, split: str, n_scan: int, corrections=CORRECTIONS, families=None, **kw) -> dict:
    """Induced-failure episodes under each correction arm, on the same start states.

    Scans the first ``n_scan`` episodes of ``split`` with every family's failure hook
    armed and keeps those whose failure actually FIRES under the first arm (a hook
    whose primitive finishes before its time offset never fires; ``armed`` counts
    them). Returns ``{"armed": n, "fired": [spec], arm: [LoopRun]}``."""
    specs = [sp for sp in loop_specs(split, n_scan, failure_fraction=1.0, families=families) if sp["failure_type"]]
    out: dict = {"armed": len(specs), "fired": []}
    out.update({arm: [] for arm in corrections})
    for sp in specs:
        first = run_loop(mods, split, sp["k"], sp["family"], sp["failure_type"], correction=corrections[0], **kw)
        if first.failure_chunk is None:
            continue
        out["fired"].append(sp)
        out[corrections[0]].append(first)
        for arm in corrections[1:]:
            out[arm].append(run_loop(mods, split, sp["k"], sp["family"], sp["failure_type"], correction=arm, **kw))
    return out


def summarise(runs) -> dict:
    """Counts over a list of ``LoopRun``."""
    runs = list(runs)
    failed = [r for r in runs if r.failure_chunk is not None]
    kinds = {kind: int(sum(r.kind.count(kind) for r in runs)) for kind in td.KINDS}
    chunks = int(sum(r.n_chunks for r in runs))
    return {
        "n": len(runs), "task_done": int(sum(r.task_done for r in runs)), "chunks": chunks,
        "kinds": kinds, "escalated_chunks": int(sum(r.source.count("teacher") for r in runs)),
        "stopped_chunks": int(sum(sum(r.stopped) for r in runs)),
        "n_failures": len(failed), "detected": int(sum(r.alarm_chunk is not None for r in failed)),
        "recovered": int(sum(r.recovered_chunk is not None for r in failed)),
        "failed_and_done": int(sum(r.task_done for r in failed)),
        "false_alarm_episodes": int(sum(any(r.alarm) for r in runs if r.failure_chunk is None)),
        "n_nominal": len(runs) - len(failed),
        "chunks_after_failure": [r.done_chunk - r.failure_chunk for r in failed if r.task_done],
        "agreement": float(np.mean([r.agreement() for r in runs])) if runs else float("nan"),
    }
