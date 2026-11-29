"""Toy decision model: typed heads, split conformal sets, the decision rule (PLAN.md §4.6).

A STAND-IN for the Pilot C selector, so notebook 08 can test the decision contract
before the real selector exists. Everything is numbers in, numbers out: the selection
never goes through text (text / LLM selectors are an H2 BASELINE, PLAN.md §6.3).

DATA, two sources, both train / val / calib only (a test split raises, D11):

* ``make_stream``: a LABEL-LEVEL toy over the full vocabulary. Episodes are plans in
  the task generator's format (stages of co-active primitives, weights, parameters;
  labels encoded with ``primitives.multi_hot`` / ``weights_vec`` and the generator's
  parameter slots) but the "privileged state" is synthetic: one prototype direction
  per primitive, blended at stage boundaries, plus noise. Its compounds are the
  PROPOSED training compounds of PREREGISTRATION.md §4.3 (draft, not approved); every
  episode goes through ``splits.check_episode_split`` against the held-out pairs.
* ``generator_dataset``: real ``generator.run_episode`` episodes on the kinematic fake
  (``fake_sim``), i.e. the generator's own labels on its own state vector. Under the
  placeholder compound split these are single and sequential tasks only.

MODEL. ``fit``: a one-hidden-layer MLP in numpy with the §4.6 heads: activation
(sigmoid per primitive; ``activation="softmax"`` is the single-softmax ablation),
weights (softplus), parameters, p(post-condition), p(failing), p(done).

CONFORMAL (calibration split only). Score s = max over the true active set of
(1 - p_k); q = the ceil((n + 1)(1 - alpha)) / n quantile; set C = {k : p_k >= 1 - q}.

DECISION RULE (``decide``): |C| = 1 act; >= 2 and all pairs compatible blend; an
incompatible pair escalate; empty "none fits" -> queue + escalate.

Pure numpy.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from synergy import primitives, splits
from synergy.primitives import VOCAB

K = len(VOCAB)

# --------------------------------------------------------------------------- compatibility
# Hard physical constraint (PLAN.md §4.6): two primitives that want the gripper in
# opposite states cannot be co-active. The toy's reading of the vocabulary: these hold
# an object, release opens, the others do not care (reach+grasp "close on the fly",
# transport+place and transport+push with a held stick are PROPOSED training compounds).
GRIPPER_WANT = {
    "reach": "any", "grasp": "closed", "release": "open", "lift": "closed", "transport": "closed",
    "place": "any", "push": "any", "pull": "closed", "rotate": "any", "tilt": "closed", "press": "any",
}
assert tuple(GRIPPER_WANT) == VOCAB

# PREREGISTRATION.md §4.3, PROPOSED (prereg-v1-draft; Alaa approves by Dec 20). A unit
# test keeps this tuple equal to the table in the file.
PROPOSED_TRAINING_COMPOUNDS = (
    ("lift", "rotate"), ("tilt", "rotate"), ("grasp", "lift"), ("grasp", "rotate"), ("transport", "place"),
    ("lift", "pull"), ("press", "tilt"), ("place", "rotate"), ("transport", "push"), ("release", "reach"),
    ("reach", "grasp"),
)


def pair(a: str, b: str) -> tuple[str, str]:
    return tuple(sorted((a, b)))


def gripper_conflict(a: str, b: str) -> bool:
    return {GRIPPER_WANT[a], GRIPPER_WANT[b]} == {"open", "closed"}


@dataclass(frozen=True)
class CompatTable:
    """Pair status: ``"incompatible"`` (gripper conflict; overrides everything),
    ``"seen"`` (co-active in the training compounds) or ``"unseen"``.

    ``unseen``: what an unseen, physically possible pair counts as. ``"blend"`` treats
    it as compatible (a held-out compound can only ever be blended this way; the
    decision is flagged ``novel_pairs``); ``"escalate"`` trusts seen pairs only."""
    seen: frozenset
    unseen: str = "blend"

    def __post_init__(self):
        if self.unseen not in ("blend", "escalate"):
            raise ValueError(f"unseen must be 'blend' or 'escalate', got {self.unseen!r}")

    @classmethod
    def from_training(cls, active_sets, unseen: str = "blend") -> "CompatTable":
        """Learn the seen pairs from training active sets (tuples of names)."""
        seen = frozenset(splits.coactive_pairs(active_sets))
        bad = sorted(p for p in seen if gripper_conflict(*p))
        if bad:
            raise ValueError(f"training data co-activates gripper-incompatible pair(s) {bad}")
        return cls(seen=seen, unseen=unseen)

    def status(self, a: str, b: str) -> str:
        if gripper_conflict(a, b):
            return "incompatible"
        return "seen" if pair(a, b) in self.seen else "unseen"

    def compatible(self, a: str, b: str) -> bool:
        st = self.status(a, b)
        return st == "seen" or (st == "unseen" and self.unseen == "blend")


# --------------------------------------------------------------------------- decision rule
KINDS = ("act", "blend", "escalate", "none_fits")
ESCALATION_ORDER = ("teacher_vlm", "human")


@dataclass(frozen=True)
class Decision:
    kind: str
    primitives: tuple[str, ...] = ()
    weights: dict = field(default_factory=dict)
    reason: str = ""
    novel_pairs: tuple = ()
    escalate_to: tuple[str, ...] = ()


class NewPrimitiveQueue(list):
    """Where "none fits" cases are logged (the Phase 3 growth loop reads it)."""

    def log(self, context) -> None:
        self.append(context)


def set_names(conformal_set) -> tuple[str, ...]:
    """A conformal set as names, from names or from a boolean / 0-1 vector in VOCAB order."""
    items = list(conformal_set)
    if not items:
        return ()                                  # an empty list of names: the empty set
    if isinstance(items[0], str):
        unknown = [k for k in items if k not in VOCAB]
        if unknown:
            raise KeyError(f"not in the vocabulary: {unknown}")
        return tuple(k for k in VOCAB if k in items)
    vec = np.asarray(items, dtype=float)
    if vec.shape != (K,):
        raise ValueError(f"a conformal set vector has {K} entries, got shape {vec.shape}")
    return tuple(k for k, on in zip(VOCAB, vec) if on > 0.5)


def decide(conformal_set, compat: CompatTable, weights=None, queue: NewPrimitiveQueue | None = None,
           context=None) -> Decision:
    """The §4.6 rule on one conformal set. ``weights``: the weight head's output (VOCAB
    order), used when blending. An empty set is logged to ``queue`` with ``context``."""
    names = set_names(conformal_set)
    w = None if weights is None else np.asarray(weights, dtype=float)
    if not names:
        if queue is not None:
            queue.log(context)
        return Decision("none_fits", reason="empty conformal set: no primitive fits; logged to the "
                        "new-primitive queue", escalate_to=ESCALATION_ORDER)
    if len(names) == 1:
        return Decision("act", names, {names[0]: 1.0}, reason="singleton conformal set")
    pairs = list(itertools.combinations(names, 2))
    bad = [p for p in pairs if not compat.compatible(*p)]
    if bad:
        why = ", ".join(f"{a}+{b} ({compat.status(a, b)})" for a, b in bad)
        return Decision("escalate", names, reason=f"incompatible pair(s): {why}", escalate_to=ESCALATION_ORDER)
    novel = tuple(p for p in pairs if compat.status(*p) == "unseen")
    blend = {k: (1.0 if w is None else float(w[VOCAB.index(k)])) for k in names}
    if any(v < 0 for v in blend.values()):
        raise ValueError(f"fusion weights must be >= 0, got {blend}")
    return Decision("blend", names, blend, reason="all pairs compatible", novel_pairs=novel)


# --------------------------------------------------------------------------- conformal
def nonconformity(p_active: np.ndarray, active: np.ndarray) -> np.ndarray:
    """s = max over the TRUE active set of (1 - p_k); 0 when nothing is active (the empty
    set is inside every prediction set)."""
    p, a = np.asarray(p_active, float), np.asarray(active) > 0.5
    return np.where(a, 1.0 - p, 0.0).max(axis=1)


def conformal_quantile(scores, alpha: float) -> float:
    """The split-conformal quantile: the ceil((n + 1)(1 - alpha))-th smallest score, or
    +inf when n is too small for alpha (then every primitive is in every set)."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    s = np.sort(np.asarray(scores, float))
    if s.size == 0:
        raise ValueError("conformal calibration needs at least one score")
    rank = math.ceil((s.size + 1) * (1.0 - alpha))
    return float("inf") if rank > s.size else float(s[rank - 1])


def prediction_sets(p_active: np.ndarray, qhat: float) -> np.ndarray:
    """C = {k : p_k >= 1 - qhat}, as a boolean (N, K) array."""
    return np.asarray(p_active, float) >= 1.0 - qhat


def covered(sets: np.ndarray, active: np.ndarray) -> np.ndarray:
    """Per row: is the true active set inside the prediction set?"""
    return ~((np.asarray(active) > 0.5) & ~np.asarray(sets, bool)).any(axis=1)


def alarm_threshold(nominal_scores, alpha: float) -> float:
    """SAFE-style threshold for the failure head: alarm when p(failing) exceeds the
    conformal quantile of its value on NOMINAL calibration steps (false alarms <= alpha)."""
    return conformal_quantile(nominal_scores, alpha)


# --------------------------------------------------------------------------- toy label stream
SEQUENCES = {
    "pick_transport_place": [("reach",), ("grasp",), ("lift",), ("transport",), ("place",), ("release",)],
    "push_to": [("reach",), ("push",)],
    "press_button": [("reach",), ("press",)],
    "open_drawer": [("reach",), ("grasp",), ("pull",), ("release",)],
    "turn_knob": [("reach",), ("grasp",), ("rotate",), ("release",)],
    "pick_and_tilt": [("reach",), ("grasp",), ("lift",), ("tilt",)],
}


def toy_families() -> dict[str, list[tuple[str, ...]]]:
    """Singles, sequences and the PROPOSED training compounds (a alone, a+b, b alone)."""
    fams = {f"single_{k}": [(k,)] for k in VOCAB}
    fams.update(SEQUENCES)
    for a, b in PROPOSED_TRAINING_COMPOUNDS:
        fams[f"compound_{a}_{b}"] = [(a,), (a, b), (b,)]
    return fams


STATE_F, WEIGHT_F, PARAM_F, TASK_F = 24, 8, 16, 8
_ENCODER_SEED = 20261118
PROGRESS_GAIN = 3.0          # the stage-progress channel, in units of the feature noise scale
WEIGHT_GAIN = 3.0            # same for the channels that carry the fusion weights


def _encoders():
    rng = np.random.default_rng(_ENCODER_SEED)
    n_fam = len(toy_families())
    unit = lambda m: m / np.linalg.norm(m, axis=1, keepdims=True)  # noqa: E731
    return {
        "proto": unit(rng.standard_normal((K, STATE_F))),
        "fail": unit(rng.standard_normal((1, STATE_F)))[0],
        "done": unit(rng.standard_normal((1, STATE_F)))[0],
        "novel": unit(rng.standard_normal((6, STATE_F))),
        "weights": rng.standard_normal((K, WEIGHT_F)) / math.sqrt(WEIGHT_F),
        "params": rng.standard_normal((primitives.PARAM_DIM, PARAM_F)) / math.sqrt(PARAM_F),
        "task": unit(rng.standard_normal((n_fam + 1, TASK_F))),       # last row: an unknown task
    }


FEATURE_DIM = STATE_F + 1 + WEIGHT_F + PARAM_F + TASK_F
LABELS = ("active", "weights", "params", "postcond", "done", "failing")


def _require_non_test(split: str) -> None:
    if split not in splits.SPLITS:
        raise KeyError(f"unknown split {split!r}; one of {splits.SPLITS}")
    if split in splits.TEST_SPLITS:
        raise splits.SplitLeakError(
            f"refusing {split}: the decision-model toy data exist for train / val / calib only; no test split "
            "is read or generated before PREREGISTRATION.md is approved (PLAN.md §3 rule 3, DECISIONS.md D11)")


def _stack(rows: dict) -> dict:
    out = {k: np.asarray(v) for k, v in rows.items()}
    out["X"] = out["X"].astype(np.float32)
    return out


def make_stream(split: str, n_episodes: int, held_out_pairs=None, noise: float = 0.3,
                failure_fraction: float = 0.5, first: int = 0) -> dict:
    """``n_episodes`` toy episodes of ``split`` as per-step arrays: ``X`` (features),
    the label arrays in ``LABELS``, and ``episode`` / ``step`` / ``family`` / ``seed``."""
    _require_non_test(split)
    held = splits.load_compound_split()["held_out_pairs"] if held_out_pairs is None else held_out_pairs
    enc, fams = _encoders(), toy_families()
    names = list(fams)
    rows = {k: [] for k in ("X", *LABELS, "episode", "step", "family", "seed")}
    for e in range(first, first + n_episodes):
        seed = splits.seed_for(split, e)
        rng = splits.rng_for(seed, "toy_decision")
        fam_i = e % len(names)
        stages = fams[names[fam_i]]
        splits.check_episode_split(split, stages, held)
        fail_stage = int(rng.integers(len(stages))) if rng.random() < failure_fraction else -1
        prev_state = np.zeros(STATE_F)
        step = 0

        def emit(state, progress, w_vec, p_vec, active, postcond, done, failing, task_row=fam_i):
            x = np.concatenate([state, [PROGRESS_GAIN * progress], WEIGHT_GAIN * (w_vec @ enc["weights"]), p_vec @ enc["params"],
                                enc["task"][task_row]])
            x = x + rng.standard_normal(x.shape) * noise
            for key, val in (("X", x), ("active", primitives.multi_hot(active)), ("weights", w_vec),
                             ("params", p_vec), ("postcond", primitives.multi_hot(postcond)),
                             ("done", float(done)), ("failing", float(failing)), ("episode", e),
                             ("step", step), ("family", fam_i), ("seed", seed)):
                rows[key].append(val)

        for s_i, active in enumerate(stages):
            w = {k: (1.0 if len(active) == 1 else float(rng.uniform(0.7, 1.3))) for k in active}
            w_vec = primitives.weights_vec(w).astype(float)
            p_vec = np.zeros(primitives.PARAM_DIM)
            for k in active:
                o, n = primitives.PARAM_OFFSETS[k], len(primitives.PARAMS[k])
                p_vec[o:o + n] = rng.uniform(-1.0, 1.0, n)
            target = sum(w[k] * enc["proto"][VOCAB.index(k)] for k in active)
            length = int(rng.integers(6, 13))
            fail_at = int(rng.integers(1, length - 1)) if s_i == fail_stage else -1
            i = 0
            while i < length:
                if i == fail_at:                      # an induced failure: progress lost for 4 steps
                    for _ in range(4):
                        emit(0.5 * target + enc["fail"], 0.1, w_vec, p_vec, active, (), False, True)
                        step += 1
                    fail_at = -1
                    i = max(0, i - 2)
                    continue
                blend = 0.5 if i == 0 else 0.0        # the first step of a stage still looks like the last one
                progress = (i + 1) / length
                post = active if progress >= 0.75 else ()
                emit((1 - blend) * target + blend * prev_state, progress, w_vec, p_vec, active, post, False, False)
                step += 1
                i += 1
            prev_state = target
        for _ in range(3):                            # settled: nothing active, task done
            emit(enc["done"], 1.0, np.zeros(K), np.zeros(primitives.PARAM_DIM), (), (), True, False)
            step += 1
    return _stack(rows)


def make_novel(split: str, n: int, noise: float = 0.3) -> dict:
    """``n`` steps the vocabulary does not cover: a state direction that belongs to no
    primitive, under an unknown task. The right answer is the empty set ("none fits")."""
    _require_non_test(split)
    enc = _encoders()
    rng = splits.rng_for(splits.seed_for(split, splits.SEED_BLOCK - 1), "toy_decision_novel")
    rows = {k: [] for k in ("X", *LABELS)}
    for _ in range(n):
        state = enc["novel"][rng.integers(len(enc["novel"]))] * rng.uniform(0.8, 1.2)
        x = np.concatenate([state, [PROGRESS_GAIN * rng.uniform(0.0, 1.0)], np.zeros(WEIGHT_F), np.zeros(PARAM_F), enc["task"][-1]])
        rows["X"].append(x + rng.standard_normal(x.shape) * noise)
        rows["active"].append(np.zeros(K))
        rows["weights"].append(np.zeros(K))
        rows["params"].append(np.zeros(primitives.PARAM_DIM))
        rows["postcond"].append(np.zeros(K))
        rows["done"].append(0.0)
        rows["failing"].append(0.0)
    return _stack(rows)


def active_sets_of(active: np.ndarray) -> list[tuple[str, ...]]:
    return [tuple(k for k, on in zip(VOCAB, row) if on > 0.5) for row in np.asarray(active)]


# --------------------------------------------------------------------------- generator labels
def generator_features(state_rows, family: str, plan_meta: dict) -> np.ndarray:
    """Decision-model features for generator episodes: the 39-number privileged state
    (``schema.state_vector`` rows), the task family (one-hot over ``generator.FAMILIES``)
    and the plan's parameters (the numbers the instruction carries). (N, 39 + F + P)."""
    from synergy import generator

    rows = np.atleast_2d(np.asarray(state_rows, float))
    fam_names = list(generator.FAMILIES)
    task = np.zeros(len(fam_names))
    task[fam_names.index(family)] = 1.0
    plan = np.zeros(primitives.PARAM_DIM)
    for stage in plan_meta["stages"]:
        plan += primitives.pack_params(stage["params"])
    return np.concatenate([rows, np.tile(task, (len(rows), 1)), np.tile(plan, (len(rows), 1))], axis=1)


def generator_dataset(split: str, n_episodes: int, held_out_pairs=None, failure_fraction: float = 0.5,
                      max_steps: int = 600) -> dict:
    """Real generator episodes on the kinematic fake, as decision-model rows. Features:
    the 39-number privileged state, the task family (one-hot) and the plan's parameters
    (the numbers the instruction carries). Labels: the generator's own columns;
    ``failing`` is its ``failure_injected`` flag, which LATCHES from the injection to
    the end of the episode (the generator has no per-step "attempt failing" label).
    ``recovery`` marks the rows of a recovery lift (DECISIONS.md D30): an object lost in
    a transport / tilt stage is picked up again under the lift label, so ``active``
    goes transport -> lift -> transport there; it is a row tag, not a model label."""
    from synergy import fake_sim, generator, schema, start_states   # the simulator-free generator path

    _require_non_test(split)
    held = splits.load_compound_split()["held_out_pairs"] if held_out_pairs is None else held_out_pairs
    fam_names = list(generator.FAMILIES)
    rows = {k: [] for k in ("X", *LABELS, "episode", "step", "family", "seed", "recovery")}
    for e, spec in enumerate(generator.episode_specs(split, n_episodes, held, failure_fraction)):
        scene = fake_sim.FakeFrankaScene()
        start = start_states.sample_start_state(split, spec["seed"], scene.default_joint_pos)
        res = generator.run_episode(scene, start, start.id, spec["family"], spec["failure_type"], max_steps=max_steps)
        d = res.data
        steps = len(d["action"])
        x = generator_features(d["observation.state"], spec["family"], res.meta["plan"])
        failing = np.asarray(d["failure_injected"]).reshape(-1).astype(float)
        rows["X"] += list(x)
        rows["active"] += list(d["active_primitives"])
        rows["weights"] += list(d["weights"])
        rows["params"] += list(d["params"])
        rows["postcond"] += list(d["postcond"])
        rows["done"] += list(np.asarray(d["task_done"]).reshape(-1).astype(float))
        rows["failing"] += list(failing)
        rows["episode"] += [e] * steps
        rows["step"] += list(range(steps))
        rows["family"] += [fam_names.index(spec["family"])] * steps
        rows["seed"] += [spec["seed"]] * steps
        rows["recovery"] += list(schema.recovery_rows(res.meta, steps))
    return _stack(rows)


# --------------------------------------------------------------------------- model
def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def _softplus(z):
    return np.logaddexp(0.0, z)


def _param_mask(active: np.ndarray) -> np.ndarray:
    """(N, PARAM_DIM): 1 on the parameter slots of the active primitives."""
    m = np.zeros((len(active), primitives.PARAM_DIM))
    for i, k in enumerate(VOCAB):
        o, n = primitives.PARAM_OFFSETS[k], len(primitives.PARAMS[k])
        m[:, o:o + n] = active[:, [i]]
    return m


class DecisionModel:
    """Shared trunk (tanh) + the §4.6 heads. ``activation``: ``"sigmoid"`` (multi-label,
    the design) or ``"softmax"`` (one distribution over the K primitives + "none", the
    ablation). Built by ``fit``."""

    HEADS = ("act", "weights", "params", "post", "fail", "done")

    def __init__(self, activation: str, n_in: int, hidden: int, seed: int):
        if activation not in ("sigmoid", "softmax"):
            raise ValueError(f"activation must be 'sigmoid' or 'softmax', got {activation!r}")
        self.activation = activation
        rng = np.random.default_rng(seed)
        sizes = {"act": K + (activation == "softmax"), "weights": K, "params": primitives.PARAM_DIM,
                 "post": K, "fail": 1, "done": 1}
        self.p = {"W1": rng.standard_normal((n_in, hidden)) / math.sqrt(n_in), "b1": np.zeros(hidden)}
        for h, n in sizes.items():
            self.p[f"W_{h}"] = rng.standard_normal((hidden, n)) / math.sqrt(hidden)
            self.p[f"b_{h}"] = np.zeros(n)
        self.mean, self.std = np.zeros(n_in), np.ones(n_in)
        self.loss_history: list[float] = []

    def _forward(self, X):
        h = np.tanh(((X - self.mean) / self.std) @ self.p["W1"] + self.p["b1"])
        return h, {k: h @ self.p[f"W_{k}"] + self.p[f"b_{k}"] for k in self.HEADS}

    def predict(self, X) -> dict[str, np.ndarray]:
        X = np.asarray(X)
        if X.dtype.kind not in "fiub":
            raise TypeError(f"features must be numeric, got dtype {X.dtype} (text is not a selector input)")
        _, z = self._forward(X.astype(float))
        if self.activation == "softmax":
            e = np.exp(z["act"] - z["act"].max(1, keepdims=True))
            prob = e / e.sum(1, keepdims=True)
            p_active, p_none = prob[:, :K], prob[:, K]
        else:
            p_active, p_none = _sigmoid(z["act"]), None
        out = {"p_active": p_active, "weights": _softplus(z["weights"]), "params": z["params"],
               "p_postcond": _sigmoid(z["post"]), "p_failing": _sigmoid(z["fail"][:, 0]),
               "p_done": _sigmoid(z["done"][:, 0])}
        if p_none is not None:
            out["p_none"] = p_none
        return out

    def _grads(self, X, y):
        n = len(X)
        h, z = self._forward(X)
        act = y["active"]
        dz = {}
        if self.activation == "softmax":
            tgt = np.concatenate([act, (act.sum(1, keepdims=True) == 0)], axis=1).astype(float)
            tgt /= tgt.sum(1, keepdims=True)                 # co-active primitives share the mass
            e = np.exp(z["act"] - z["act"].max(1, keepdims=True))
            prob = e / e.sum(1, keepdims=True)
            loss = -(tgt * np.log(prob + 1e-12)).sum() / n
            dz["act"] = (prob - tgt) / n
        else:
            p = _sigmoid(z["act"])
            loss = -(act * np.log(p + 1e-12) + (1 - act) * np.log(1 - p + 1e-12)).sum() / n
            dz["act"] = (p - act) / n
        w_hat = _softplus(z["weights"])
        loss += (act * (w_hat - y["weights"]) ** 2).sum() / n
        dz["weights"] = 2 * act * (w_hat - y["weights"]) * _sigmoid(z["weights"]) / n
        pm = _param_mask(act)
        loss += (pm * (z["params"] - y["params"]) ** 2).sum() / n
        dz["params"] = 2 * pm * (z["params"] - y["params"]) / n
        pp = _sigmoid(z["post"])
        loss += -(act * (y["postcond"] * np.log(pp + 1e-12) + (1 - y["postcond"]) * np.log(1 - pp + 1e-12))).sum() / n
        dz["post"] = act * (pp - y["postcond"]) / n
        for name, key in (("fail", "failing"), ("done", "done")):
            q = _sigmoid(z[name][:, 0])
            t = y[key]
            loss += -(t * np.log(q + 1e-12) + (1 - t) * np.log(1 - q + 1e-12)).sum() / n
            dz[name] = ((q - t) / n)[:, None]
        grads, dh = {}, np.zeros_like(h)
        for k in self.HEADS:
            grads[f"W_{k}"] = h.T @ dz[k]
            grads[f"b_{k}"] = dz[k].sum(0)
            dh += dz[k] @ self.p[f"W_{k}"].T
        dpre = dh * (1 - h**2)
        grads["W1"] = ((X - self.mean) / self.std).T @ dpre
        grads["b1"] = dpre.sum(0)
        return float(loss), grads


def fit(data: dict, activation: str = "sigmoid", hidden: int = 64, epochs: int = 40, batch: int = 256,
        lr: float = 3e-3, seed: int = 0) -> DecisionModel:
    """Train the toy decision model on ``data`` (Adam, minibatches, seeded)."""
    X = np.asarray(data["X"], float)
    y = {k: np.asarray(data[k], float) for k in LABELS}
    model = DecisionModel(activation, X.shape[1], hidden, seed)
    model.mean, model.std = X.mean(0), X.std(0) + 1e-6
    rng = np.random.default_rng(seed + 1)
    m = {k: np.zeros_like(v) for k, v in model.p.items()}
    v = {k: np.zeros_like(val) for k, val in model.p.items()}
    t = 0
    for _ in range(epochs):
        order = rng.permutation(len(X))
        total = 0.0
        for i in range(0, len(X), batch):
            idx = order[i:i + batch]
            loss, g = model._grads(X[idx], {k: val[idx] for k, val in y.items()})
            total += loss * len(idx)
            t += 1
            for k in model.p:
                m[k] = 0.9 * m[k] + 0.1 * g[k]
                v[k] = 0.999 * v[k] + 0.001 * g[k] ** 2
                model.p[k] -= lr * (m[k] / (1 - 0.9**t)) / (np.sqrt(v[k] / (1 - 0.999**t)) + 1e-8)
        model.loss_history.append(total / len(X))
    return model


# --------------------------------------------------------------------------- evaluation
def calibrate(model, calib: dict, alpha: float) -> float:
    """q-hat from the calibration split (and nothing else)."""
    return conformal_quantile(nonconformity(model.predict(calib["X"])["p_active"], calib["active"]), alpha)


def evaluate_sets(model, data: dict, qhat: float, rng_seed: int = 0) -> dict:
    """Coverage and set size of the conformal sets on ``data``.

    ``covered`` / ``n``: per step. ``covered_one`` / ``n_one``: ONE random step per
    episode, independent draws, which is what a binomial interval assumes (steps of
    one episode are correlated, so the per-step interval is too narrow)."""
    sets = prediction_sets(model.predict(data["X"])["p_active"], qhat)
    ok = covered(sets, data["active"])
    out = {"n": int(len(ok)), "covered": int(ok.sum()), "coverage": float(ok.mean()),
           "mean_set_size": float(sets.sum(1).mean()), "sets": sets,
           "exact": float((sets == (np.asarray(data["active"]) > 0.5)).all(1).mean()),
           "size_hist": np.bincount(sets.sum(1), minlength=K + 1)}
    if "episode" in data:
        rng = np.random.default_rng(rng_seed)
        pick = [int(rng.choice(np.flatnonzero(data["episode"] == e))) for e in np.unique(data["episode"])]
        out["n_one"], out["covered_one"] = len(pick), int(ok[pick].sum())
    return out


def as_real():
    """The toy behind the REAL MODULE entry-point shape (``contract.load_real``), for
    the unit test of that code path."""
    return {"model": fit(make_stream("train", 60), epochs=10), "calib": make_stream("calib", 60),
            "val": make_stream("val", 60), "sources": [__file__]}


def head_metrics(model, data: dict) -> dict:
    """How well each head does on ``data``; regression heads next to the error of
    predicting the mean (``*_baseline``), so "learned something" is visible."""
    pred = model.predict(data["X"])
    act = np.asarray(data["active"]) > 0.5
    compound = act & (act.sum(1, keepdims=True) >= 2)
    pm = _param_mask(act.astype(float)) > 0.5
    rmse = lambda a, b, m: float(np.sqrt(((a - b)[m] ** 2).mean())) if m.any() else float("nan")  # noqa: E731
    spread = lambda a, m: float(a[m].std()) if m.any() else float("nan")  # noqa: E731
    return {
        "activation_exact": float(((pred["p_active"] > 0.5) == act).all(1).mean()),
        "weights_rmse_compound": rmse(pred["weights"], data["weights"], compound),
        "weights_baseline": spread(np.asarray(data["weights"], float), compound),
        "params_rmse": rmse(pred["params"], data["params"], pm),
        "params_baseline": spread(np.asarray(data["params"], float), pm),
        "postcond_acc": float(((pred["p_postcond"] > 0.5) == (np.asarray(data["postcond"]) > 0.5))[act].mean()),
        "done_acc": float(((pred["p_done"] > 0.5) == (np.asarray(data["done"]) > 0.5)).mean()),
        "failing_acc": float(((pred["p_failing"] > 0.5) == (np.asarray(data["failing"]) > 0.5)).mean()),
    }


def group_coverage(sets: np.ndarray, active: np.ndarray) -> dict:
    """Coverage and mean set size by the size of the TRUE active set. Split conformal
    promises the overall rate only; this shows where the misses are."""
    act = np.asarray(active) > 0.5
    ok, size = covered(sets, act), act.sum(1)
    out = {}
    for name, rows in (("settled (0 active)", size == 0), ("single (1 active)", size == 1),
                       ("compound (2+ active)", size >= 2)):
        if rows.any():
            out[name] = {"n": int(rows.sum()), "covered": int(ok[rows].sum()), "coverage": float(ok[rows].mean()),
                         "mean_set_size": float(np.asarray(sets)[rows].sum(1).mean())}
    return out


def decide_all(sets: np.ndarray, compat: CompatTable, weights=None, queue: NewPrimitiveQueue | None = None) -> list:
    """The decision rule on every row of a boolean (N, K) array of conformal sets."""
    return [decide(row, compat, None if weights is None else weights[i], queue, context={"row": i})
            for i, row in enumerate(np.asarray(sets, bool))]


def kind_counts(decisions) -> dict:
    return {kind: sum(d.kind == kind for d in decisions) for kind in KINDS}
