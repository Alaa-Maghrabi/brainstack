#!/usr/bin/env python3
"""Offline tests for the toy stand-ins of notebooks 07-09 (no GPU, numpy only):
synergy/contract.py, toy_executor.py, toy_decision.py, toy_forward.py.

    python3 synergy/test_toy_offline.py
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from synergy import contract, failures, primitives, splits, stats  # noqa: E402
from synergy import toy_decision as td  # noqa: E402
from synergy import toy_executor as te  # noqa: E402
from synergy import toy_forward as tf  # noqa: E402


def _raises(exc, fn, *a, **kw) -> bool:
    try:
        fn(*a, **kw)
    except exc:
        return True
    return False


class _Env:
    def __init__(self, **kv):
        self.kv, self.old = kv, {}

    def __enter__(self):
        for k, v in self.kv.items():
            self.old[k] = os.environ.get(k)
            os.environ[k] = v

    def __exit__(self, *exc):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# =========================================================================== contract
def test_real_modules_skip_today_with_the_module_name():
    """forward_model / loop do not exist; synergy.executor (the Pilot B core) and
    synergy.selector (the Pilot C core) exist but have no trained checkpoint, so their
    entry points raise NotReady."""
    for var in ("BRAINSTACK_EXECUTOR_CKPT", "BRAINSTACK_SELECTOR_CKPT", "BRAINSTACK_SELECTOR_DATA"):
        os.environ.pop(var, None)
    for part in contract.PARTS:
        result, msg = contract.load_real(part)
        assert result is None and msg.startswith(f"SKIP real {part}"), msg
        assert contract.REAL_ENTRY[part].split(":")[0] in msg
        assert ("does not exist yet" in msg) == (part not in ("executor", "selector")), msg


def test_not_ready_is_a_skip_with_its_reason_and_nothing_else_is():
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "half_built_mod.py").write_text(
            "from synergy import contract\n"
            "def notebook_probe():\n    raise contract.NotReady('half_built_mod has no checkpoint yet')\n"
            "def broken():\n    raise RuntimeError('boom')\n")
        sys.path.insert(0, tmp)
        try:
            with _Env(BRAINSTACK_REAL_SELECTOR="half_built_mod:notebook_probe"):
                result, msg = contract.load_real("selector")
                assert result is None and msg.startswith("SKIP real selector: half_built_mod has no checkpoint yet")
            with _Env(BRAINSTACK_REAL_SELECTOR="half_built_mod:broken"):
                assert _raises(RuntimeError, contract.load_real, "selector")
        finally:
            sys.path.remove(tmp)
            sys.modules.pop("half_built_mod", None)


def test_real_entry_point_override_loads_and_the_toys_meet_the_protocols():
    with _Env(BRAINSTACK_REAL_EXECUTOR="synergy.toy_executor:as_real",
              BRAINSTACK_REAL_SELECTOR="synergy.toy_decision:as_real",
              BRAINSTACK_REAL_FORWARD_MODEL="synergy.toy_forward:as_real"):
        (fld, probe), msg = contract.load_real("executor")
        assert "loaded" in msg and isinstance(fld, contract.VelocityField) and isinstance(probe, te.FusionProbe)
        sel, _ = contract.load_real("selector")
        assert isinstance(sel["model"], contract.Selector) and {"calib", "val", "sources"} <= set(sel)
        fwd, _ = contract.load_real("forward_model")
        assert isinstance(fwd["model"], contract.ForwardModel) and len(fwd["scale"]) == tf.LATENT


def test_a_real_module_that_exists_but_is_broken_is_an_error_not_a_skip():
    with _Env(BRAINSTACK_REAL_EXECUTOR="synergy.toy_executor:no_such_function"):
        assert _raises(AttributeError, contract.load_real, "executor")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "broken_real_mod.py").write_text("import a_dependency_that_is_missing\n")
        sys.path.insert(0, tmp)
        try:
            with _Env(BRAINSTACK_REAL_SELECTOR="broken_real_mod:notebook_probe"):
                assert _raises(ModuleNotFoundError, contract.load_real, "selector")
        finally:
            sys.path.remove(tmp)
    assert _raises(KeyError, contract.load_real, "planner")
    with _Env(BRAINSTACK_REAL_EXECUTOR="no_colon"):
        assert _raises(ValueError, contract.load_real, "executor")


def test_text_scoring_check_passes_the_toy_and_catches_an_llm_selector():
    assert contract.text_scoring_violations([HERE / "toy_decision.py", HERE / "contract.py"]) == []
    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / "llm_selector.py"
        bad.write_text("import numpy as np\n\n\ndef pick(prompt):\n    from transformers import pipeline\n"
                       "    import urllib.request\n    return client.chat(prompt)\n")
        found = contract.text_scoring_violations([bad])
        assert any("transformers" in f for f in found) and any("urllib" in f for f in found)
        assert any("chat()" in f for f in found) and all(f.startswith("llm_selector.py:") for f in found)
    assert _raises(TypeError, contract.require_numeric, "features", np.array(["lift the cube"]))
    assert contract.require_numeric("features", [[1.0, 2.0]]).shape == (1, 2)


# =========================================================================== toy executor
def _fractions(fld, spec, n_steps=10):
    r = te.check_fusion_properties(fld, te.toy_probe(spec), n_steps=n_steps, n_samples=2048)
    return {op: (r[op]["a"], r[op]["b"]) for op in te.OPERATORS}, r


def test_spec_validates_and_teacher_samples_follow_it():
    assert _raises(ValueError, te.ToySpec, off_axis="loose")
    assert _raises(ValueError, te.ToySpec, dim=2)                   # the default primitives need 3 axes
    spec2 = te.ToySpec(dim=2, primitives=(("x", (0,)), ("y", (1,))))
    assert spec2.names == ("x", "y") and _raises(KeyError, spec2.axes, "z")
    for off, off_std in (("pinned", 0.1), ("free", 0.5)):
        spec = te.ToySpec(off_axis=off)
        k, theta, a = te.sample_teacher(spec, 20000, np.random.default_rng(0))
        lift = k == spec.names.index("lift")
        assert np.all(theta[lift][:, :2] == 0)                      # theta lives on the controlled axes
        assert abs((a - theta)[lift][:, 2].std() - spec.sigma) < 0.01
        assert abs((a - theta)[lift][:, 0].std() - off_std) < 0.02


def test_single_primitive_flow_lands_on_its_commanded_delta():
    spec = te.ToySpec(off_axis="pinned")
    fld = te.ExactField(spec)
    noise = np.random.default_rng(0).standard_normal((2048, 3))
    for n in (5, 10):
        out = te.integrate(fld, "F2", [te.Term("transport", [0.5, -0.4, 0.0])], n, noise)
        assert np.allclose(out.mean(0), [0.5, -0.4, 0.0], atol=0.02), out.mean(0)
        assert out.std(0).max() < 0.2


def test_no_term_is_the_null_field_and_bad_inputs_raise():
    spec = te.ToySpec()
    fld = te.ExactField(spec)
    a = np.random.default_rng(0).standard_normal((8, 3))
    assert np.allclose(te.fused_velocity(fld, "F2", a, 0.3, []), fld.velocity(a, 0.3, None))
    assert _raises(ValueError, te.fused_velocity, fld, "F3", a, 0.3, [])
    assert _raises(ValueError, te.fused_velocity, fld, "F2", a, 0.3, [te.Term("lift", [0, 0, 1], -0.5)])
    assert _raises(ValueError, te.integrate, fld, "F2", [], 0, a)
    assert _raises(ValueError, te.integrate, fld, "F3", lambda j: [], 5, a)
    assert _raises(ValueError, te.ExactField, spec, null="zero")
    assert _raises(ValueError, te.fit_field, spec, n_samples=100, null="zero")


def test_f1_dilutes_orthogonal_primitives_in_every_regime():
    for off in ("pinned", "free"):
        spec = te.ToySpec(off_axis=off)
        frac, _ = _fractions(te.ExactField(spec), spec)
        assert max(frac["F1"]) < 0.85, (off, frac["F1"])
    spec = te.ToySpec(off_axis="pinned")
    frac, _ = _fractions(te.ExactField(spec), spec)
    assert all(abs(f - 0.5) < 0.03 for f in frac["F1"])              # exactly halved when both pin


def test_f2_keeps_both_primitives_when_the_null_matches_the_teachers():
    # idle null + teachers that hold the other axes: an exact vector sum
    spec = te.ToySpec(off_axis="pinned")
    frac, _ = _fractions(te.ExactField(spec, null="idle"), spec)
    assert all(abs(f - 1.0) < 0.02 for f in frac["F2"]), frac["F2"]
    # dropout null + teachers that do not care about the other axes
    spec = te.ToySpec(off_axis="free")
    frac, _ = _fractions(te.ExactField(spec, null="dropout"), spec)
    assert all(abs(f - 1.0) < 0.05 for f in frac["F2"]), frac["F2"]


def test_f2_with_a_dropout_null_dilutes_when_teachers_pin_the_other_axes():
    """The finding of notebook 07: PLAN.md §4.5's recipe as written (dropout null) on
    teachers that hold the uncontrolled axes at zero does NOT give an undiluted sum."""
    spec = te.ToySpec(off_axis="pinned")
    for n in (5, 10):
        frac, _ = _fractions(te.ExactField(spec, null="dropout"), spec, n)
        assert all(0.5 < f < 0.8 for f in frac["F2"]), (n, frac["F2"])


def test_f3_is_a_deterministic_sum_of_mean_actions():
    spec = te.ToySpec(off_axis="pinned")
    frac, r = _fractions(te.ExactField(spec), spec)
    assert all(abs(f - 1.0) < 0.03 for f in frac["F3"]) and r["F3"]["spread"] < 1e-9


def test_dropout_trains_the_null_head_towards_the_marginal_field():
    spec = te.ToySpec(off_axis="pinned")
    learned, exact = te.fit_field(spec, n_samples=40000, seed=0), te.ExactField(spec)
    n = sum(learned.n_train.values())
    assert n == 40000 and abs(learned.n_train[None] / n - 0.2) < 0.02      # the dropped share
    assert set(learned.heads) == {None, *spec.names}
    rng = np.random.default_rng(1)
    for tau in (0.0, 0.3, 0.6):
        a = (1 - tau) * rng.standard_normal((2000, 3)) + tau * te.sample_teacher(spec, 2000, rng)[2]
        v_null = exact.velocity(a, tau, None)
        err = np.abs(learned.velocity(a, tau, None) - v_null).mean()
        assert err < 0.35 * np.abs(v_null).mean(), (tau, err)
        th = [0.5, -0.4, 0.0]
        v_c = exact.velocity(a, tau, "transport", th)
        assert np.abs(learned.velocity(a, tau, "transport", th) - v_c).mean() < 0.15 * np.abs(v_c).mean()
        # and the null head is NOT a conditional head in disguise
        assert np.abs(learned.velocity(a, tau, None) - learned.velocity(a, tau, "transport", th)).mean() > 0.2
    # an idle-trained null head learns "do nothing" instead
    idle = te.fit_field(spec, n_samples=40000, seed=0, null="idle")
    a = rng.standard_normal((2000, 3))
    ref = te.ExactField(spec, null="idle").velocity(a, 0.0, None)
    assert np.abs(idle.velocity(a, 0.0, None) - ref).mean() < 0.1 * np.abs(ref).mean()


def test_a_corrective_term_can_enter_between_euler_steps_of_one_integration():
    spec = te.ToySpec(off_axis="pinned")
    r = te.check_fusion_properties(te.ExactField(spec, null="idle"), te.toy_probe(spec), n_steps=10, n_samples=1024)
    shift = r["midflow_shift"]
    assert shift[-1] == 0.0 and abs(shift[0] - 0.3) < 0.01            # never entered / there from the start
    assert all(a >= b - 1e-9 for a, b in zip(shift, shift[1:]))       # the later it enters, the smaller its effect
    assert shift[5] > 0.25                                            # entering half-way still does most of it


def test_superposed_correction_never_stops_while_stop_and_correct_does():
    spec = te.ToySpec(off_axis="pinned")
    fld = te.ExactField(spec, null="idle")
    knock = (2, [0.0, 0.25, -0.15])
    sup = te.rollout(fld, "F2", te.reach_schedule([1.0, 0, 0], mode="superpose"), 10, knock=knock)
    stop = te.rollout(fld, "F2", te.reach_schedule([1.0, 0, 0], mode="stop"), 10, knock=knock)
    for ro in (sup, stop):
        assert abs(ro.positions[-1, 0] - 1.0) < 0.03 and np.abs(ro.positions[-1, 1:]).max() < 0.03
        assert np.abs(ro.positions[3, 1:]).max() > 0.2                # the knock happened
    correcting = [c for c, n in enumerate(sup.n_terms) if n == 2]
    assert correcting == [3, 4], sup.n_terms
    assert sup.progress(0)[correcting].min() > 0.15                   # still advancing at ~0.2 per chunk
    assert np.abs(stop.progress(0)[correcting]).max() < 0.05          # the baseline stood still
    reached = lambda ro: int(np.argmax(np.abs(ro.positions[:, 0] - 1.0) < 0.03))  # noqa: E731
    assert reached(sup) < reached(stop)
    assert _raises(ValueError, te.reach_schedule, [1, 0, 0], mode="pause")


# =========================================================================== toy decision
def test_proposed_training_compounds_match_the_preregistration_table_and_avoid_held_out_pairs():
    text = (HERE.parent / "PREREGISTRATION.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| T\d+ \|[^|]*\| (\w+) \+ (\w+) \|", text, flags=re.M)
    assert [tuple(r) for r in rows] == list(td.PROPOSED_TRAINING_COMPOUNDS), rows
    held = splits.load_compound_split()["held_out_pairs"]
    assert not {td.pair(*p) for p in td.PROPOSED_TRAINING_COMPOUNDS} & set(held)


def test_gripper_constraint_spares_every_training_and_held_out_pair():
    assert td.gripper_conflict("grasp", "release") and td.gripper_conflict("transport", "release")
    assert not td.gripper_conflict("reach", "release") and not td.gripper_conflict("lift", "transport")
    held = splits.load_compound_split()["held_out_pairs"]
    for a, b in list(td.PROPOSED_TRAINING_COMPOUNDS) + sorted(held):
        assert not td.gripper_conflict(a, b), (a, b)                  # PREREGISTRATION.md §4.5


def test_compat_table_is_learned_from_training_sets_and_refuses_a_conflicting_one():
    table = td.CompatTable.from_training([("lift",), ("lift", "rotate"), ("reach", "grasp")])
    assert table.seen == frozenset({("lift", "rotate"), ("grasp", "reach")})
    assert table.status("rotate", "lift") == "seen" and table.status("transport", "tilt") == "unseen"
    assert table.status("grasp", "release") == "incompatible"
    assert table.compatible("transport", "tilt") and not table.compatible("lift", "release")
    strict = td.CompatTable.from_training([("lift", "rotate")], unseen="escalate")
    assert strict.compatible("lift", "rotate") and not strict.compatible("transport", "tilt")
    assert _raises(ValueError, td.CompatTable.from_training, [("grasp", "release")])
    assert _raises(ValueError, td.CompatTable, frozenset(), "maybe")


def test_decision_rule_has_exactly_the_four_branches():
    table = td.CompatTable.from_training([("lift", "rotate")])
    queue = td.NewPrimitiveQueue()
    d = td.decide([], table, queue=queue, context={"step": 7})
    assert d.kind == "none_fits" and queue == [{"step": 7}] and d.escalate_to == ("teacher_vlm", "human")
    assert td.decide(np.zeros(td.K), table).kind == "none_fits" and len(queue) == 1   # no queue given: not logged
    d = td.decide(["lift"], table, queue=queue)
    assert (d.kind, d.primitives, d.weights) == ("act", ("lift",), {"lift": 1.0}) and len(queue) == 1
    w = np.zeros(td.K)
    w[primitives.VOCAB.index("lift")], w[primitives.VOCAB.index("rotate")] = 0.8, 1.2
    d = td.decide(["rotate", "lift"], table, weights=w)
    assert d.kind == "blend" and d.weights == {"lift": 0.8, "rotate": 1.2} and d.novel_pairs == ()
    d = td.decide(["transport", "tilt"], table)
    assert d.kind == "blend" and d.novel_pairs == (("transport", "tilt"),)
    d = td.decide(["grasp", "lift", "release"], table)
    assert d.kind == "escalate" and "grasp+release" in d.reason and "release+lift" in d.reason
    strict = td.CompatTable.from_training([("lift", "rotate")], unseen="escalate")
    assert td.decide(["transport", "tilt"], strict).kind == "escalate"
    vec = primitives.multi_hot(["lift"])
    assert td.decide(vec, table).primitives == ("lift",) and td.decide(vec > 0.5, table).kind == "act"
    assert _raises(KeyError, td.decide, ["fly"], table) and _raises(ValueError, td.decide, np.zeros(3), table)
    assert set(td.KINDS) == {"act", "blend", "escalate", "none_fits"}


def test_nonconformity_quantile_and_sets_follow_plan_4_6():
    p = np.array([[0.9, 0.2, 0.7], [0.1, 0.8, 0.3], [0.5, 0.5, 0.5]])
    active = np.array([[1, 0, 1], [0, 1, 0], [0, 0, 0]])
    assert np.allclose(td.nonconformity(p, active), [0.3, 0.2, 0.0])   # max over the true set; 0 when empty
    assert td.conformal_quantile([0.1, 0.2, 0.3, 0.4], 0.5) == 0.3     # ceil(5 * 0.5) = 3rd smallest
    assert td.conformal_quantile(np.arange(1, 10) / 10, 0.1) == 0.9            # ceil(10 * 0.9) = 9th of 9
    assert td.conformal_quantile(np.arange(1, 9) / 10, 0.1) == float("inf")    # n = 8 is too small for alpha
    assert _raises(ValueError, td.conformal_quantile, [], 0.1) and _raises(ValueError, td.conformal_quantile, [0.1], 1.0)
    sets = td.prediction_sets(p, 0.3)
    assert sets.tolist() == [[True, False, True], [False, True, False], [False, False, False]]
    assert td.covered(sets, active).tolist() == [True, True, True]
    assert td.covered(td.prediction_sets(p, 0.25), active).tolist() == [False, True, True]
    assert td.prediction_sets(p, float("inf")).all()


def test_conformal_coverage_holds_over_many_calibration_draws():
    """The guarantee is marginal over calibration draws: average over 200 draws."""
    rng = np.random.default_rng(0)
    cov = []
    for _ in range(200):
        s_cal, s_new = rng.beta(2, 5, 200), rng.beta(2, 5, 200)
        cov.append((s_new <= td.conformal_quantile(s_cal, 0.1)).mean())
    assert 0.9 <= np.mean(cov) < 0.92, np.mean(cov)


def test_stream_is_deterministic_labelled_like_the_generator_and_refuses_test_splits():
    a, b = td.make_stream("train", 28), td.make_stream("train", 28)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert a["X"].shape[1] == td.FEATURE_DIM and a["X"].dtype == np.float32
    assert a["active"].shape[1] == len(primitives.VOCAB) and a["params"].shape[1] == primitives.PARAM_DIM
    assert set(np.unique(a["seed"])) == {splits.seed_for("train", k) for k in range(28)}
    sizes = a["active"].sum(1)
    assert set(np.unique(sizes)) == {0.0, 1.0, 2.0}                    # settled, single, compound
    assert np.all(a["done"][sizes == 0] == 1) and np.all(a["postcond"] <= a["active"])
    assert np.all((a["weights"] > 0) == (a["active"] > 0)) and a["failing"].sum() > 0
    used = splits.coactive_pairs(td.active_sets_of(a["active"]))
    assert used == {td.pair(*p) for p in td.PROPOSED_TRAINING_COMPOUNDS}
    assert not used & set(splits.load_compound_split()["held_out_pairs"])
    val = td.make_stream("val", 28)
    assert not set(np.unique(val["seed"])) & set(np.unique(a["seed"]))
    for split in splits.TEST_SPLITS:
        assert _raises(splits.SplitLeakError, td.make_stream, split, 1), split
        assert _raises(splits.SplitLeakError, td.make_novel, split, 1), split
        assert _raises(splits.SplitLeakError, td.generator_dataset, split, 1), split
    assert _raises(KeyError, td.make_stream, "holdout", 1)
    # a training compound that is a held-out pair is refused by the split rule itself
    assert _raises(splits.SplitLeakError, td.make_stream, "train", 28, [("lift", "rotate")])


def test_generator_dataset_carries_the_generators_own_labels():
    g = td.generator_dataset("calib", 10)
    assert g["X"].shape[1] == 39 + 8 + primitives.PARAM_DIM and len(np.unique(g["episode"])) == 10
    assert g["active"].sum(1).max() == 1.0                              # placeholder split: no compound in calib
    assert g["done"].sum() > 0 and g["failing"].sum() > 0
    assert set(np.unique(g["seed"])) == {splits.seed_for("calib", k) for k in range(10)}
    assert g["recovery"].dtype == bool and g["recovery"].shape == g["done"].shape


def test_generator_dataset_labels_a_recovered_object_as_lift():
    # every hook armed: train episode 3 (lift_then_transport) loses its object mid-transport
    g = td.generator_dataset("train", 5, failure_fraction=1.0)
    lift, transport = primitives.VOCAB.index("lift"), primitives.VOCAB.index("transport")
    ep = g["episode"] == 3
    rec = g["recovery"] & ep
    assert rec.sum() > 10 and not (g["recovery"] & ~ep).any()
    assert (g["active"][rec, lift] == 1.0).all() and g["active"][rec].sum() == rec.sum()
    assert not (g["active"][:, lift] * g["active"][:, transport]).any()
    steps = g["step"][rec]
    before = ep & (g["step"] == steps.min() - 1)
    after = ep & (g["step"] == steps.max() + 1)
    assert g["active"][before, transport] == 1.0 and g["active"][after, transport] == 1.0
    assert np.array_equal(g["params"][before], g["params"][after])     # the target is kept
    assert g["failing"][rec].all() and g["done"][ep].sum() > 0


def test_model_learns_the_heads_and_sigmoid_beats_softmax_on_concurrent_steps():
    train, calib, val = td.make_stream("train", 280), td.make_stream("calib", 140), td.make_stream("val", 140)
    out = {}
    for act in ("sigmoid", "softmax"):
        m = td.fit(train, activation=act, epochs=25, seed=0)
        assert m.loss_history[-1] < 0.3 * m.loss_history[0]
        q = td.calibrate(m, calib, 0.1)
        ev = td.evaluate_sets(m, val, q)
        multi = val["active"].sum(1) >= 2
        out[act] = (ev, td.covered(ev["sets"], val["active"])[multi].mean(), m, q)
        assert stats.coverage_ci(ev["covered"], ev["n"])[1] >= 0.88, (act, ev["coverage"])
        assert ev["n_one"] == 140 and 0 <= ev["covered_one"] <= 140
    assert out["sigmoid"][1] > out["softmax"][1] + 0.15                 # concurrent steps
    m, q = out["sigmoid"][2], out["sigmoid"][3]
    pred = m.predict(val["X"])
    assert set(pred) >= {"p_active", "weights", "params", "p_postcond", "p_failing", "p_done"}
    assert (pred["weights"] >= 0).all() and "p_none" in out["softmax"][2].predict(val["X"][:2])
    assert ((pred["p_done"] > 0.5) == (val["done"] > 0.5)).mean() > 0.95
    assert ((pred["p_failing"] > 0.5) == (val["failing"] > 0.5)).mean() > 0.95
    novel = td.make_novel("val", 200)
    empty = lambda mm, qq: (td.prediction_sets(mm.predict(novel["X"])["p_active"], qq).sum(1) == 0).mean()  # noqa: E731
    assert empty(m, q) > 0.6 > empty(out["softmax"][2], out["softmax"][3])
    assert _raises(TypeError, m.predict, np.array([["lift the cube"]]))
    assert _raises(ValueError, td.fit, train, "argmax")


# =========================================================================== toy forward
def test_world_is_seeded_bounded_and_refuses_test_splits():
    w = tf.ToyWorld()
    a, b = w.rollout("train", 3), w.rollout("train", 3)
    assert np.array_equal(a.z, b.z) and a.z.shape == (41, tf.LATENT) and a.a.shape == (40, tf.HORIZON * tf.ACTION)
    assert a.seed == splits.seed_for("train", 3) and a.failure is None and a.failure_step is None
    assert np.abs(a.z).max() < 50
    f = w.rollout("val", 3, failure="knock_away")
    assert 10 <= f.failure_step < 30
    assert np.array_equal(f.z[:f.failure_step + 1], w.rollout("val", 3).z[:f.failure_step + 1])  # paired until the failure
    assert tuple(tf.FAILURES) == tuple(failures.FAILURE_TYPES[1:])
    for split in splits.TEST_SPLITS:
        assert _raises(splits.SplitLeakError, w.rollout, split, 0), split
    assert _raises(KeyError, w.rollout, "val", 0, 40, "earthquake") and _raises(KeyError, w.rollout, "dev", 0)


def test_surprise_is_about_one_on_nominal_steps_and_jumps_at_a_failure():
    w = tf.ToyWorld()
    model, scale = tf.fit(tf.rollouts(w, "train", 100))
    nominal = np.concatenate([tf.surprise(model, e, scale) for e in tf.rollouts(w, "val", 50)])
    assert 0.8 < nominal.mean() < 1.2, nominal.mean()
    e = w.rollout("val", 7, failure="knock_away")
    s = tf.surprise(model, e, scale)
    assert s[e.failure_step] > 1.5 * nominal.max() and s[:e.failure_step].max() < nominal.max()
    assert _raises(ValueError, tf.fit, [e] * 5) and _raises(ValueError, tf.fit, tf.rollouts(w, "train", 3))


def test_threshold_is_the_conformal_quantile_and_calibrates_on_nominal_only():
    assert tf.conformal_threshold([1, 2, 3, 4], 0.5) == 3.0
    assert tf.conformal_threshold([1.0] * 18, 0.05) == float("inf")      # ceil(19 * 0.95) = 19 > 18
    assert tf.conformal_threshold(np.arange(19.0), 0.05) == 18.0
    assert _raises(ValueError, tf.conformal_threshold, [], 0.05) and _raises(ValueError, tf.conformal_threshold, [1], 0)
    w = tf.ToyWorld()
    model, scale = tf.fit(tf.rollouts(w, "train", 60))
    assert _raises(ValueError, tf.calibrate, model, [w.rollout("calib", 0, failure="slip_tilt")], scale, 0.05)
    assert _raises(ValueError, tf.calibrate, model, tf.rollouts(w, "calib", 5), scale, 0.05, "frame")
    cal = tf.rollouts(w, "calib", 100)
    assert tf.calibrate(model, cal, scale, 0.05, "step") < tf.calibrate(model, cal, scale, 0.05, "episode")


def test_false_alarm_rate_meets_its_target_and_failures_are_detected():
    w = tf.ToyWorld()
    model, scale = tf.fit(tf.rollouts(w, "train", 100))
    thr = tf.calibrate(model, tf.rollouts(w, "calib", 200), scale, 0.05)
    ev = tf.evaluate(model, tf.rollouts(w, "val", 200), scale, thr)
    assert stats.clopper_pearson_ci(ev["false_alarms"], ev["n"])[0] <= 0.05, ev["false_alarms"]
    assert ev["detected"] == 0 and ev["steps"] == 200 * 40
    big = tf.evaluate(model, tf.rollouts(w, "val", 50, failure="knock_away", first=1000), scale, thr, window=5)
    small = tf.evaluate(model, tf.rollouts(w, "val", 50, failure="displace_transport", first=1000), scale, thr, window=5)
    assert big["detected"] >= 48 and small["detected"] < big["detected"]
    assert max(big["delays"]) <= 5 and big["early_alarms"] <= 5


def test_an_alarm_before_the_injection_is_not_a_detection():
    class Zero:
        def predict(self, z, a):
            return np.zeros_like(z)

    z = np.zeros((6, tf.LATENT))
    z[2] = 5.0                                                           # a spike at transition 1, before the failure
    e = tf.Episode(z=z, a=np.zeros((5, tf.HORIZON * tf.ACTION)), seed=0, failure="knock_away", failure_step=3)
    r = tf.evaluate(Zero(), [e], np.ones(tf.LATENT), threshold=1.0)
    assert (r["detected"], r["early_alarms"]) == (0, 1)
    assert tf.first_alarm(np.array([0.0, 2.0, 3.0]), 1.0) == 1 and tf.first_alarm(np.zeros(3), 1.0) is None


# =========================================================================== hygiene
def test_toy_modules_import_only_stdlib_numpy_and_synergy():
    import ast
    allowed = {"__future__", "ast", "importlib", "itertools", "math", "os", "pathlib", "dataclasses", "typing",
               "numpy", "synergy"}
    for name in ("contract.py", "toy_executor.py", "toy_decision.py", "toy_forward.py"):
        tree = ast.parse((HERE / name).read_text())
        for node in ast.walk(tree):
            mods = ([a.name for a in node.names] if isinstance(node, ast.Import)
                    else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            for mod in mods:
                assert mod.split(".")[0] in allowed, f"{name} imports {mod}"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  FAIL  {fn.__name__}: {type(exc).__name__}: {exc}")
        else:
            print(f"  ok    {fn.__name__}")
    print(f"\nsynergy toy offline: {failed} failed, {len(tests) - failed} passed, 0 skipped")
    sys.exit(1 if failed else 0)
