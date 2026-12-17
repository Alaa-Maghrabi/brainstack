#!/usr/bin/env python3
"""Offline tests for synergy/selector/ (CPU only, no GPU job, no simulator, no test_* data).

    python3 synergy/selector/test_selector_offline.py [--require-torch]

The numpy cases (conformal, decision rule, report, rule switch) run everywhere. The torch
cases (the network, its training, the size report) run in the Isaac Lab image on the tree
(``make synergy.test``); on a host without torch they are reported as skipped
(``--require-torch`` turns a missing torch into a failure).

Data: ``synergy/selector/synth.py``, independent rows with a known label process. The
numbers show that the code does what PREREGISTRATION.md §3.2 defines; they are not results.

Stated margin for held-out coverage at alpha = 0.1 (ALPHA): with n calibration rows and m
held-out rows, all independent, the coverage estimate has standard deviation
sqrt(0.9 * 0.1 * (1/n + 1/m)): binomial sampling of the held-out rows plus, to first order,
the same from the calibration quantile. The tests require

    coverage >= 0.9 - MARGIN_SD * sqrt(0.09 * (1/n + 1/m))        MARGIN_SD = 3

which is 0.9 - 0.0246 at n = 2000, m = 4000.
"""

from __future__ import annotations

import ast
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from synergy import contract, splits, stats  # noqa: E402
from synergy import toy_decision as td  # noqa: E402
from synergy.primitives import VOCAB  # noqa: E402
from synergy.selector import CKPT_ENV, DATA_ENV, METHOD_PATH, conformal, report, rule_switch, synth  # noqa: E402

try:
    import torch
except ModuleNotFoundError:
    torch = None
if torch is not None:
    from synergy.selector import model

ALPHA = 0.1
MARGIN_SD = 3.0
N_TRAIN, N_SELECT, N_CALIB, N_HELD = 12000, 2000, 2000, 4000
SELECT_SEED = 1  # the val rows that pick the epoch; the held-out val rows are seed 0
K = len(VOCAB)
_FIT: dict = {}


def margin(n: int, m: int, alpha: float = ALPHA) -> float:
    return MARGIN_SD * math.sqrt(alpha * (1 - alpha) * (1.0 / n + 1.0 / m))


def _raises(exc, fn, *a, **kw) -> bool:
    try:
        fn(*a, **kw)
    except exc:
        return True
    return False


def _hot(*names) -> np.ndarray:
    return np.array([float(k in names) for k in VOCAB])


class _Env:
    def __init__(self, **kv):
        self.kv = kv

    def __enter__(self):
        self.old = {k: os.environ.get(k) for k in self.kv}
        for k, v in self.kv.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)

    def __exit__(self, *exc):
        for k, v in self.old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


# =========================================================================== package
def test_package_imports_without_torch_and_reports_not_ready_until_a_checkpoint_exists():
    with _Env(**{CKPT_ENV: None, DATA_ENV: None, "BRAINSTACK_REAL_SELECTOR": None}):
        result, msg = contract.load_real("selector")
    assert result is None and msg.startswith("SKIP real selector"), msg
    assert "synergy.selector" in msg and CKPT_ENV in msg and DATA_ENV in msg


def test_selector_sources_import_only_stdlib_numpy_torch_and_synergy():
    allowed = {
        "__future__",
        "dataclasses",
        "fractions",
        "importlib",
        "itertools",
        "math",
        "os",
        "pathlib",
        "typing",
        "numpy",
        "torch",
        "synergy",
    }
    torch_free = {
        "__init__.py",
        "calib_size.py",
        "conformal.py",
        "decisions.py",
        "report.py",
        "rule_switch.py",
        "synth.py",
    }
    for path in sorted(HERE.glob("*.py")):
        if path.name.startswith("test_"):
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            mods = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
                if isinstance(node, ast.ImportFrom)
                else []
            )
            for mod in mods:
                assert mod.split(".")[0] in allowed, f"{path.name} imports {mod}"
                assert mod != "synergy.budget", (
                    f"{path.name}: budget.py needs groot/ (not mounted in the image test)"
                )
                assert path.name not in torch_free or mod.split(".")[0] != "torch", (
                    f"{path.name} must stay torch-free"
                )


def test_method_path_has_no_text_scoring():
    assert {Path(p).name for p in METHOD_PATH} == {"__init__.py", "model.py", "conformal.py"}
    assert contract.text_scoring_violations(METHOD_PATH) == []
    assert _raises(TypeError, conformal.prediction_sets, np.array([["reach"]]), 0.5)


# =========================================================================== conformal
def test_nonconformity_is_the_max_over_the_true_set_and_zero_for_an_empty_one():
    p = np.array([[0.9, 0.2, 0.6] + [0.0] * (K - 3), [0.1] * K])
    act = np.array([[1, 0, 1] + [0] * (K - 3), [0] * K])
    s = conformal.nonconformity(p, act)
    assert np.allclose(s, [0.4, 0.0]), s
    assert _raises(ValueError, conformal.nonconformity, p[:, :3], act)
    assert _raises(ValueError, conformal.nonconformity, p + 1.0, act)


def test_quantile_is_the_ceil_n_plus_1_times_1_minus_alpha_th_smallest_score():
    for n in range(1, 3000):  # exact integer form of ceil((n + 1) * 9 / 10)
        assert conformal.quantile_rank(n, 0.1) == -(-(n + 1) * 9 // 10), n
    assert conformal.quantile_rank(19, 0.1) == 18 and conformal.quantile_rank(99, 0.1) == 90
    assert conformal.quantile_rank(70, 0.1) == 64 and conformal.quantile_rank(19, 0.05) == 19
    scores = np.random.default_rng(0).permutation(np.arange(1, 100) / 100.0)  # 0.01 .. 0.99
    cal = conformal.conformal_quantile(scores, 0.1)
    assert (cal.q_hat, cal.n, cal.rank, cal.saturated) == (0.90, 99, 90, False), cal
    assert cal.q_hat != float(np.quantile(scores, 0.9))  # not numpy's interpolated quantile
    assert _raises(ValueError, conformal.conformal_quantile, [], 0.1)
    assert _raises(ValueError, conformal.conformal_quantile, [0.5], 0.0)
    assert _raises(ValueError, conformal.conformal_quantile, [0.5, float("nan")], 0.1)


def test_rank_above_n_gives_an_infinite_threshold_and_full_sets_never_the_largest_score():
    assert conformal.min_calibration_rows(0.1) == 9 and conformal.min_calibration_rows(0.05) == 19
    small = conformal.conformal_quantile(np.linspace(0.1, 0.8, 8), 0.1)  # rank 9 > n = 8
    assert small.rank == 9 and small.saturated and small.q_hat == float("inf")
    sets = conformal.prediction_sets(np.zeros((3, K)), small)
    assert sets.all(), "a saturated threshold puts every primitive in every set"
    enough = conformal.conformal_quantile(np.linspace(0.1, 0.9, 9), 0.1)  # rank 9 = n
    assert not enough.saturated and enough.q_hat == 0.9
    p, act = np.full((8, K), 0.5), np.tile(_hot("lift"), (8, 1))
    tags = np.full(8, "calib")
    assert conformal.fit(p, act, tags).saturated
    assert _raises(ValueError, conformal.fit, p, act, tags, 0.1, True)  # require_finite


def test_fit_raises_on_any_row_that_is_not_calib():
    d = synth.make("calib", 50)
    p = d["p_true"]
    assert conformal.fit(p, d["active"], d["split"]).n == 50
    for bad in ("train", "val", "test_id", "test_shift", "test_compound", "CALIB", ""):
        assert _raises(splits.SplitLeakError, conformal.fit, p, d["active"], np.full(50, bad)), bad
        mixed = d["split"].astype(object).copy()
        mixed[17] = bad  # ONE foreign row is enough
        assert _raises(splits.SplitLeakError, conformal.fit, p, d["active"], mixed), bad
    assert _raises(
        splits.SplitLeakError, conformal.fit, p, d["active"], "calib"
    )  # one tag for the table
    assert _raises(splits.SplitLeakError, conformal.fit, p, d["active"], None)
    assert _raises(splits.SplitLeakError, conformal.fit, p, d["active"], d["split"][:49])
    assert _raises(TypeError, conformal.fit, p, d["active"])  # no call without the tags
    try:
        conformal.fit(p, d["active"], np.full(50, "test_shift"))
    except splits.SplitLeakError as exc:
        assert "test_shift" in str(exc) and "prereg" in str(exc)

    class _M:
        def predict(self, X):
            return {"p_active": p}

    assert conformal.calibrate(_M(), d).n == 50
    assert _raises(
        splits.SplitLeakError, conformal.calibrate, _M(), {"X": d["X"], "active": d["active"]}
    )
    assert _raises(
        splits.SplitLeakError, conformal.calibrate, _M(), {**d, "split": np.full(50, "val")}
    )


def test_prediction_set_rule_and_the_row_that_defines_q_hat_is_inside_its_set():
    sets = conformal.prediction_sets(np.array([[0.75, 0.74, 0.0, 1.0]]), 0.25)
    assert sets.tolist() == [[True, False, False, True]]  # p_k >= 1 - q_hat
    rng = np.random.default_rng(3)
    p = rng.random((200, K))
    act = (rng.random((200, K)) < 0.15).astype(float)
    cal = conformal.fit(p, act, np.full(200, "calib"))
    ok = conformal.covered(conformal.prediction_sets(p, cal), act)
    s = conformal.nonconformity(p, act)
    assert np.array_equal(ok, s <= cal.q_hat) and ok.sum() == cal.rank, (ok.sum(), cal.rank)
    assert conformal.covered(np.zeros((1, K), bool), np.zeros((1, K))).all()  # empty true set


def test_held_out_coverage_meets_1_minus_alpha_minus_the_binomial_margin_with_a_wrong_model():
    """Known label process, a deliberately miscalibrated model: split conformal covers anyway."""
    calib, held = synth.make("calib", N_CALIB), synth.make("val", N_HELD)
    for name, p_cal, p_held in (
        ("true probabilities", calib["p_true"], held["p_true"]),
        (
            "distorted model",
            synth.distorted(calib["p_true"], 1),
            synth.distorted(held["p_true"], 2),
        ),
    ):
        cal = conformal.fit(p_cal, calib["active"], calib["split"], ALPHA)
        rep = report.split_report(p_held, held["active"], cal, "val")
        floor = 1 - ALPHA - margin(N_CALIB, N_HELD)
        print(
            f"  SYNTH_COVERAGE: {name}: coverage {rep['coverage']:.4f} >= {floor:.4f} "
            f"(0.9 - {margin(N_CALIB, N_HELD):.4f}, n_calib {N_CALIB}, held-out {N_HELD}), "
            f"mean set size {rep['mean_set_size']:.2f} of {K} (true {rep['mean_true_size']:.2f})"
        )
        assert rep["coverage"] >= floor, rep
        assert rep["coverage"] <= 1 - ALPHA + margin(N_CALIB, N_HELD), (
            "sets are wider than the rule needs"
        )
        assert 0 < rep["mean_set_size"] < K
    # averaged over 200 independent calibration / held-out draws the rate is 1 - alpha itself
    covs = []
    for s in range(200):
        c, h = synth.make("calib", 500, s), synth.make("val", 1000, s)
        cal = conformal.fit(synth.distorted(c["p_true"], s), c["active"], c["split"], ALPHA)
        sets = conformal.prediction_sets(synth.distorted(h["p_true"], 1000 + s), cal)
        covs.append(conformal.covered(sets, h["active"]).mean())
    mean = float(np.mean(covs))
    print(f"  SYNTH_COVERAGE: mean over 200 draws (n_calib 500, held-out 1000): {mean:.4f}")
    assert 1 - ALPHA - 0.005 <= mean <= 1 - ALPHA + 1 / 501 + 0.005, mean


def test_a_wrong_quantile_rule_would_fail_the_coverage_test():
    """The margin is tight enough to tell the rule from a near miss (alpha 0.15 as 0.1)."""
    calib, held = synth.make("calib", N_CALIB), synth.make("val", N_HELD)
    cal = conformal.fit(synth.distorted(calib["p_true"], 1), calib["active"], calib["split"], 0.15)
    sets = conformal.prediction_sets(synth.distorted(held["p_true"], 2), cal)
    assert conformal.covered(sets, held["active"]).mean() < 1 - ALPHA - margin(N_CALIB, N_HELD)


# =========================================================================== decision rule
def _compat(unseen="escalate"):
    return conformal.CompatTable(
        seen=frozenset({("transport", "tilt"), ("press", "push")}), unseen=unseen
    )


def test_decide_singleton_runs_that_primitive():
    d = conformal.decide(_hot("transport"), _compat())
    assert (d.kind, d.primitives, d.weights) == ("run", ("transport",), {"transport": 1.0})
    assert conformal.decide(["press"], _compat()).kind == conformal.RUN


def test_decide_compatible_set_blends_with_the_weight_head():
    w = np.zeros(K)
    w[VOCAB.index("transport")], w[VOCAB.index("tilt")] = 0.8, 1.3
    d = conformal.decide(_hot("transport", "tilt"), _compat(), weights=w)
    assert d.kind == "blend" and d.primitives == ("transport", "tilt")
    assert d.weights == {"transport": 0.8, "tilt": 1.3} and d.novel_pairs == ()
    assert conformal.decide(["tilt", "transport"], _compat()).weights == {
        "transport": 1.0,
        "tilt": 1.0,
    }
    w[VOCAB.index("tilt")] = -0.1
    assert _raises(ValueError, conformal.decide, _hot("transport", "tilt"), _compat(), w)
    assert _raises(ValueError, conformal.decide, _hot("transport", "tilt"), _compat(), np.ones(3))


def test_decide_opposite_gripper_states_escalate_whatever_the_table_says():
    for a, b in (("grasp", "release"), ("transport", "release"), ("tilt", "release")):
        assert conformal.gripper_conflict(a, b)
        for unseen in conformal.UNSEEN_POLICIES:  # even when unseen pairs may blend
            d = conformal.decide(_hot(a, b), _compat(unseen))
            assert d.kind == "escalate" and d.escalate_to == ("teacher_vlm", "human"), d
            assert "gripper" in d.reason and d.weights == {}
    d = conformal.decide(
        _hot("transport", "tilt", "release"), _compat("blend")
    )  # one bad pair is enough
    assert d.kind == "escalate" and "tilt+transport" not in d.reason
    # a table cannot declare a gripper conflict compatible
    assert _raises(ValueError, conformal.CompatTable, frozenset({("grasp", "release")}), "blend")
    assert _raises(ValueError, conformal.CompatTable.from_training, [("release", "lift")], "blend")


def test_decide_unseen_pair_follows_the_table_policy_which_has_no_default():
    pair = _hot("lift", "rotate")  # possible, not in the table
    d = conformal.decide(pair, _compat("blend"))
    assert d.kind == "blend" and d.novel_pairs == (("lift", "rotate"),)
    d = conformal.decide(pair, _compat("escalate"))
    assert d.kind == "escalate" and "unseen in training" in d.reason
    assert _raises(TypeError, conformal.CompatTable, frozenset())  # unseen is required
    assert _raises(ValueError, conformal.CompatTable, frozenset(), "maybe")
    assert _raises(KeyError, conformal.CompatTable, frozenset({("lift", "juggle")}), "blend")
    learned = conformal.CompatTable.from_training(
        [("transport",), ("tilt", "transport")], "escalate"
    )
    assert (
        learned.status("transport", "tilt") == "seen"
        and learned.status("press", "push") == "unseen"
    )


def test_decide_empty_set_is_none_fits_logged_to_the_queue_and_escalated():
    queue = conformal.NewPrimitiveQueue()
    d = conformal.decide(np.zeros(K), _compat(), queue=queue, context={"row": 7})
    assert (
        d.kind == "none_fits" and d.primitives == () and d.escalate_to == ("teacher_vlm", "human")
    )
    assert queue == [{"row": 7}]
    assert conformal.decide([], _compat()).kind == conformal.NONE_FITS
    sets = np.array(
        [_hot(), _hot("lift"), _hot("transport", "tilt"), _hot("grasp", "release")], bool
    )
    counts = conformal.kind_counts(conformal.decide_all(sets, _compat(), queue=queue))
    assert counts == {"run": 1, "blend": 1, "escalate": 1, "none_fits": 1} and len(queue) == 2
    assert _raises(KeyError, conformal.decide, ["juggle"], _compat())
    assert _raises(ValueError, conformal.decide, np.zeros(3), _compat())


def test_gripper_table_matches_the_toy_and_the_prereg_example_pairs():
    assert conformal.GRIPPER_WANT == td.GRIPPER_WANT and tuple(conformal.GRIPPER_WANT) == VOCAB
    for a, b in splits.load_compound_split()[
        "held_out_pairs"
    ]:  # no held-out pair is a conflict (§4.5)
        assert not conformal.gripper_conflict(a, b), (a, b)


# =========================================================================== report
def test_report_gives_coverage_with_the_exact_binomial_ci_set_size_and_ece_per_split():
    calib, val = synth.make("calib", 1000), synth.make("val", 1500)
    p_cal, p_val = synth.distorted(calib["p_true"], 1), synth.distorted(val["p_true"], 2)
    cal = conformal.fit(p_cal, calib["active"], calib["split"], ALPHA)
    rep = report.split_report(p_val, val["active"], cal, "val")
    sets = conformal.prediction_sets(p_val, cal)
    ok = conformal.covered(sets, val["active"])
    assert (rep["n"], rep["covered"]) == (1500, int(ok.sum())) and rep["coverage"] == ok.mean()
    assert rep["coverage_ci"] == stats.coverage_ci(int(ok.sum()), 1500)
    assert rep["coverage_ci"][0] < rep["coverage"] < rep["coverage_ci"][1]
    assert rep["mean_set_size"] == sets.sum(1).mean() and sum(rep["set_size_hist"]) == 1500
    assert rep["ece_bins"] == 15 and rep["ece"] == stats.ece(
        p_val.ravel(), val["active"].ravel(), 15
    )
    truth = report.split_report(val["p_true"], val["active"], cal, "val")
    assert truth["ece"] < 0.02 < rep["ece"], (truth["ece"], rep["ece"])  # the distortion is visible
    assert rep["target"] == 0.9 and rep["below_target"] is False and rep["n_calib"] == 1000
    line = report.format_split(rep)
    for word in ("SELECTOR_COVERAGE: split=val", "coverage=", "CI [", "mean_set_size=", "ece="):
        assert word in line, line

    class _M:
        def __init__(self):
            self.p = {1000: p_cal, 1500: p_val}

        def predict(self, X):
            return {"p_active": self.p[len(X)]}

    both = report.report(_M(), {"calib": calib, "val": val}, cal)
    assert list(both) == ["calib", "val"] and both["val"]["coverage"] == rep["coverage"]
    assert both["calib"]["covered"] == cal.rank  # in-sample: exactly the rank
    assert _raises(
        splits.SplitLeakError, report.report, _M(), {"val": calib}, cal
    )  # rows tagged calib


def test_report_refuses_a_test_split_without_an_approved_prereg_and_flags_under_coverage():
    val = synth.make("val", 300)
    cal = conformal.conformal_quantile(conformal.nonconformity(val["p_true"], val["active"]), ALPHA)
    for split in sorted(splits.TEST_SPLITS):
        for version in ("none", "", "prereg-v1-draft"):
            assert _raises(
                splits.SplitLeakError,
                report.split_report,
                val["p_true"],
                val["active"],
                cal,
                split,
                version,
            ), (split, version)
    assert _raises(KeyError, report.split_report, val["p_true"], val["active"], cal, "holdout")
    low = conformal.Calibration(
        q_hat=0.2, alpha=ALPHA, n=300, rank=271
    )  # far too tight a threshold
    rep = report.split_report(val["p_true"], val["active"], low, "val")
    assert rep["below_target"] is True and rep["coverage_ci"][1] < 0.9


def test_episode_cluster_interval_is_wider_than_the_binomial_one_on_correlated_steps():
    ok_ep = (np.random.default_rng(0).random(60) < 0.9).astype(float)
    ok = np.repeat(ok_ep, 20)  # 20 identical steps per episode
    episode = np.repeat(np.arange(60), 20)
    lo, hi = report.cluster_bootstrap_ci(ok, episode)
    blo, bhi = stats.coverage_ci(int(ok.sum()), len(ok))
    assert hi - lo > 2 * (bhi - blo), (lo, hi, blo, bhi)
    assert lo <= ok.mean() <= hi
    p = np.repeat(np.where(ok_ep[:, None] > 0, 0.9, 0.1) * np.ones((60, K)), 20, axis=0)
    act = np.tile(_hot("lift"), (len(p), 1))
    rep = report.split_report(
        p, act, conformal.Calibration(0.5, ALPHA, 100, 91), "val", episode=episode
    )
    assert rep["episodes"] == 60 and rep["coverage_ci_cluster"] == (lo, hi)
    assert "episode-cluster CI" in report.format_split(rep)


# =========================================================================== rule switch
class _FakeEnv:
    """Each primitive's post-condition turns true after ``need[k]`` decisions spent on
    it (never, if absent). ``knock(k)`` undoes one (an induced failure)."""

    def __init__(self, need):
        self.need, self.spent, self.log = dict(need), {}, []

    def act(self, stage):
        self.log.append(stage.primitives)
        for k in stage.primitives:
            self.spent[k] = self.spent.get(k, 0) + 1

    def postcond(self, stage):
        return all(
            k in self.need and self.spent.get(k, 0) >= self.need[k] for k in stage.primitives
        )

    def knock(self, k):
        self.spent[k] = 0


ORDER = (("lift", 5), ("transport", 6), ("tilt", 4))


def test_rule_switch_steps_through_the_fixed_order_and_advances_on_postcondition():
    env = _FakeEnv({"lift": 2, "transport": 3, "tilt": 1})
    res = rule_switch.run(ORDER, env.act, env.postcond)
    assert env.log == [("lift",)] * 2 + [("transport",)] * 3 + [("tilt",)]
    assert [(t.primitives[0], t.reason, t.decisions, t.at) for t in res.transitions] == [
        ("lift", "postcond", 2, 2),
        ("transport", "postcond", 3, 5),
        ("tilt", "postcond", 1, 6),
    ]
    assert res.finished and res.decisions == 6 and res.timeouts == 0 and res.all_postconds_met


def test_rule_switch_advances_on_timeout_and_never_goes_back():
    env = _FakeEnv({"lift": 2, "tilt": 1})  # transport never succeeds
    res = rule_switch.run(ORDER, env.act, env.postcond)
    assert env.log == [("lift",)] * 2 + [("transport",)] * 6 + [("tilt",)]
    assert [(t.reason, t.decisions) for t in res.transitions] == [
        ("postcond", 2),
        ("timeout", 6),
        ("postcond", 1),
    ]
    assert res.finished and res.timeouts == 1 and not res.all_postconds_met
    # an induced failure: lift's post-condition is undone during transport; the baseline carries on
    env = _FakeEnv({"lift": 2, "transport": 3, "tilt": 1})
    ctl = rule_switch.RuleSwitch(ORDER)
    seen = []
    while (stage := ctl.step(env.postcond)) is not None:
        env.act(stage)
        seen.append(stage.primitives[0])
        if len(seen) == 3:
            env.knock("lift")
    assert seen == ["lift"] * 2 + ["transport"] * 3 + ["tilt"] and "lift" not in seen[2:]
    assert not env.postcond(rule_switch.Stage("lift", 1))  # the task state is broken
    assert ctl.done and all(
        t.reason == "postcond" for t in ctl.transitions
    )  # and the baseline did not notice
    ctl.reset()
    assert (
        ctl.index == 0
        and ctl.decisions == 0
        and ctl.transitions == []
        and ctl.current.primitives == ("lift",)
    )


def test_rule_switch_skips_a_met_stage_caps_the_run_and_validates_its_order():
    env = _FakeEnv({"lift": 0, "transport": 2, "tilt": 1})  # lift already holds
    res = rule_switch.run(ORDER, env.act, env.postcond)
    assert env.log[0] == ("transport",) and res.transitions[0].decisions == 0
    env = _FakeEnv({"lift": 2, "transport": 3, "tilt": 1})
    capped = rule_switch.run(ORDER, env.act, env.postcond, max_decisions=5)
    assert capped.decisions == 5 and not capped.finished and len(capped.transitions) == 2
    exact = rule_switch.run(
        ORDER, _FakeEnv({"lift": 2, "transport": 3, "tilt": 1}).act, env.postcond, 0
    )
    assert exact.decisions == 0
    env = _FakeEnv({"lift": 2, "transport": 3, "tilt": 1})
    assert rule_switch.run(
        ORDER, env.act, env.postcond, max_decisions=6
    ).finished  # the last look counts
    env = _FakeEnv({"press": 2, "push": 3})  # a co-active stage needs both
    res = rule_switch.run([(("press", "push"), 9)], env.act, env.postcond)
    assert res.decisions == 3 and res.transitions[0].primitives == ("press", "push")
    assert _raises(TypeError, rule_switch.Stage, "lift")  # a timeout has no default
    for bad in (0, -1, 2.5, True):
        assert _raises(ValueError, rule_switch.Stage, "lift", bad), bad
    assert _raises(KeyError, rule_switch.Stage, "juggle", 3)
    assert _raises(ValueError, rule_switch.Stage, ("lift", "lift"), 3)
    assert _raises(ValueError, rule_switch.RuleSwitch, [])
    assert _raises(ValueError, rule_switch.run, ORDER, env.act, env.postcond, -1)


# =========================================================================== torch: the network
def _cfg(**kw):
    return model.SelectorConfig(state_dim=synth.STATE_DIM, task_dim=synth.TASK_DIM, **kw)


def _fitted():
    """The synthetic selector, trained once on train rows; the epoch is picked on val
    rows that are NOT the held-out rows of the coverage test (another seed)."""
    if not _FIT:
        torch.manual_seed(0)
        net = model.SelectorNet(_cfg())
        res = model.train(
            net,
            synth.make("train", N_TRAIN),
            model.TrainConfig(epochs=20, seed=0),
            val=synth.make("val", N_SELECT, SELECT_SEED),
        )
        _FIT.update(net=net, res=res, sel=model.SelectorAdapter(net))
    return _FIT


def test_config_layout_and_feature_packing():
    cfg = _cfg()
    assert cfg.k == K and cfg.feature_dim == synth.FEATURE_DIM == 12 + 4 + 2 * K
    lay = cfg.layout()
    assert [lay[n].stop - lay[n].start for n in ("state", "task", "active", "time_in")] == [
        12,
        4,
        K,
        K,
    ]
    d = synth.make("train", 5)
    x = d["X"]
    packed = model.pack_features(
        cfg, x[:, lay["state"]], x[:, lay["task"]], x[:, lay["active"]], x[:, lay["time_in"]]
    )
    assert np.array_equal(packed, x) and packed.dtype == np.float32
    t = x[:, lay["time_in"]].copy()
    t[:, 0] = np.where(
        x[:, lay["active"]][:, 0] == 0, 1.0, t[:, 0]
    )  # time on an inactive primitive
    assert _raises(
        ValueError,
        model.pack_features,
        cfg,
        x[:, lay["state"]],
        x[:, lay["task"]],
        x[:, lay["active"]],
        t,
    )
    assert _raises(
        TypeError,
        model.pack_features,
        cfg,
        x[:, lay["state"]],
        np.array([["pour"] * 4] * 5),
        x[:, lay["active"]],
        x[:, lay["time_in"]],
    )  # the task is an embedding, not text
    assert _raises(ValueError, model.SelectorConfig, 0, 4)
    assert _raises(ValueError, model.SelectorConfig, 12, 4, ("lift", "lift"))
    assert _raises(ValueError, model.SelectorConfig, 12, 4, ("lift", "null"))
    assert "selector.hidden" in cfg.as_params() and cfg.as_params()["selector.depth"] == cfg.depth


def test_heads_have_the_plan_types_and_one_call_gives_all_of_them():
    torch.manual_seed(0)
    net = model.SelectorNet(_cfg()).eval()
    x = torch.as_tensor(synth.make("train", 64)["X"])
    with torch.no_grad():
        out = net(x)
        named = net.heads(x)
    assert len(out) == len(model.OUTPUTS) == 6 and net.n_calls == 2
    assert (
        named["p_active"].shape == (64, K)
        and 0 < float(named["p_active"].min())
        and float(named["p_active"].max()) < 1
    )
    assert (named["p_active"].sum(1) > 1.5).any(), "sigmoid heads are not forced to sum to 1"
    assert named["weights"].shape == (64, K) and float(named["weights"].min()) >= 0  # softplus
    assert (
        named["p_done"].shape == (64,)
        and 0 < float(named["p_done"].min())
        and float(named["p_done"].max()) < 1
    )
    assert named["params"].shape == (64, net.cfg.param_dim) and named["p_postcond"].shape == (64, K)
    assert named["p_failing"].shape == (64,)
    sel = model.SelectorAdapter(net)
    assert isinstance(sel, contract.Selector)
    before = net.n_calls
    pred = sel.predict(x.numpy())
    assert net.n_calls - before == model.CALLS_PER_DECISION == 1  # 64 rows, 6 heads, 11 primitives
    assert set(pred) == set(model.OUTPUTS) and pred["p_active"].dtype == np.float64
    assert _raises(TypeError, sel.predict, np.array([["lift"]]))
    assert _raises(ValueError, sel.predict, np.zeros((2, 3)))


def test_size_report_gives_parameters_fp16_memory_and_calls_per_decision():
    for label, net in (
        ("default size, synthetic inputs", model.SelectorNet(_cfg())),
        ("default size, state 48 + task 16", model.SelectorNet(model.SelectorConfig(48, 16))),
    ):
        rep = model.selector_report(net)
        print(f"  {model.format_report(rep)}  [{label}, random weights]")
        assert rep["params"] == sum(p.numel() for p in net.parameters()) > 0
        assert rep["fp16_weight_bytes"] == 2 * rep["params"]
        assert abs(rep["fp16_weight_mib"] - rep["params"] * 2 / 2**20) < 1e-12
        assert rep["network_calls_per_decision"] == 1 and rep["param_ceiling"] == 30_000_000
        assert rep["within_ceiling"] and rep["params"] < 1_000_000, (
            "the Phase 0 default is far below the ceiling"
        )
        assert "latency" not in " ".join(rep) and "fp8" not in rep["precisions"].replace(
            "no fp8", ""
        )
    big = model.selector_report(model.SelectorNet(_cfg(hidden=4096, depth=1)))
    assert big["params"] > 30e6 and not big["within_ceiling"]  # the ceiling is checked, not assumed


def test_network_uses_only_export_friendly_ops_at_fp32():
    net = model.SelectorNet(_cfg())
    leaves = [m for m in net.modules() if not list(m.children())]
    assert leaves and all(isinstance(m, model.EXPORT_OPS) for m in leaves), {
        type(m).__name__ for m in leaves
    }
    assert {p.dtype for p in net.parameters()} == {torch.float32}


def test_training_refuses_rows_that_are_not_train():
    net = model.SelectorNet(_cfg())
    for split in ("val", "calib"):
        assert _raises(
            splits.SplitLeakError,
            model.train,
            net,
            synth.make(split, 32),
            model.TrainConfig(epochs=1),
        )
    d = synth.make("train", 32)
    assert _raises(
        splits.SplitLeakError, model.train, net, {k: v for k, v in d.items() if k != "split"}
    )
    mixed = {**d, "split": np.array(["train"] * 31 + ["test_id"])}
    assert _raises(splits.SplitLeakError, model.train, net, mixed, model.TrainConfig(epochs=1))
    assert _raises(
        splits.SplitLeakError,
        model.train,
        net,
        {**d, "split": "train"},
        model.TrainConfig(epochs=1),
    )
    assert _raises(splits.SplitLeakError, synth.make, "test_shift", 4)
    one = model.TrainConfig(epochs=1)
    for split in ("train", "calib"):  # selection is on val rows only
        assert _raises(splits.SplitLeakError, model.train, net, d, one, synth.make(split, 32)), (
            split
        )
    res = model.train(net, d, model.TrainConfig(epochs=3), val=synth.make("val", 32))
    assert len(res.history) == len(res.val_history) == 3 and 1 <= res.best_epoch <= 3
    assert model.train(net, d, one).val_history == [] and not net.training


def test_trained_selector_keeps_coverage_on_held_out_rows_and_reports_set_size_and_ece():
    fit = _fitted()
    res = fit["res"]
    print(
        f"  SELECTOR_SYNTH: trained {len(res.history)} epochs on {N_TRAIN} train rows, kept epoch "
        f"{res.best_epoch} (lowest loss on {N_SELECT} val rows: {min(res.val_history):.3f}, last epoch "
        f"{res.val_history[-1]:.3f})"
    )
    assert res.history[-1] < res.history[0] and res.val_history[res.best_epoch - 1] == min(
        res.val_history
    )
    assert not np.array_equal(synth.make("val", 8, SELECT_SEED)["X"], synth.make("val", 8)["X"])
    calib, held = synth.make("calib", N_CALIB), synth.make("val", N_HELD)
    cal = conformal.calibrate(fit["sel"], calib, ALPHA)
    reps = report.report(fit["sel"], {"calib": calib, "val": held}, cal)
    for line in report.format_report(reps).splitlines():
        print(f"  {line}")
    rep, floor = reps["val"], 1 - ALPHA - margin(N_CALIB, N_HELD)
    print(
        f"  SELECTOR_SYNTH: held-out coverage {rep['coverage']:.4f} >= {floor:.4f} "
        f"(0.9 - {margin(N_CALIB, N_HELD):.4f}); mean set size {rep['mean_set_size']:.2f} of {K}"
    )
    assert rep["coverage"] >= floor and not rep["below_target"], rep
    assert rep["coverage"] <= 1 - ALPHA + margin(N_CALIB, N_HELD), (
        "sets are wider than the rule needs"
    )
    # the learned model is closer to the label process than the distorted one: smaller sets, lower ECE
    wrong = report.split_report(
        synth.distorted(held["p_true"], 2),
        held["active"],
        conformal.fit(synth.distorted(calib["p_true"], 1), calib["active"], calib["split"]),
        "val",
    )
    oracle = report.split_report(
        held["p_true"],
        held["active"],
        conformal.fit(calib["p_true"], calib["active"], calib["split"]),
        "val",
    )
    print(
        f"  SELECTOR_SYNTH: mean set size: true probabilities {oracle['mean_set_size']:.2f}, trained "
        f"{rep['mean_set_size']:.2f}, distorted {wrong['mean_set_size']:.2f}; ECE {oracle['ece']:.4f} / "
        f"{rep['ece']:.4f} / {wrong['ece']:.4f}"
    )
    assert rep["mean_set_size"] < wrong["mean_set_size"] and rep["ece"] < 0.03 < wrong["ece"]


def test_weight_and_done_heads_learn_their_labels():
    fit = _fitted()
    held = synth.make("val", N_HELD)
    pred = fit["sel"].predict(held["X"])
    on = held["active"] > 0.5
    rmse = float(np.sqrt(((pred["weights"] - held["weights"])[on] ** 2).mean()))
    assert rmse < 0.5 * float(held["weights"][on].std()), (rmse, held["weights"][on].std())
    base = max(held["done"].mean(), 1 - held["done"].mean())
    acc = float(((pred["p_done"] > 0.5) == (held["done"] > 0.5)).mean())
    assert acc > base + 0.03, (acc, base)


def test_checkpoint_round_trip_and_the_notebook_entry_point():
    fit = _fitted()
    calib, val = synth.make("calib", 400), synth.make("val", 400)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "selector.pt"
        model.save_checkpoint(ckpt, fit["net"], meta={"split": "train", "seed": 0})
        net2, raw = model.load_checkpoint(ckpt)
        assert raw["meta"] == {"split": "train", "seed": 0} and net2.cfg == fit["net"].cfg
        a, b = fit["sel"].predict(val["X"]), model.SelectorAdapter(net2).predict(val["X"])
        assert all(np.array_equal(a[k], b[k]) for k in a)
        for name, d in (("calib", calib), ("val", val)):
            np.savez(Path(tmp) / f"{name}.npz", **{k: d[k] for k in ("X", "active", "split")})
        with _Env(**{CKPT_ENV: str(ckpt), DATA_ENV: tmp, "BRAINSTACK_REAL_SELECTOR": None}):
            real, msg = contract.load_real("selector")
            assert real is not None and msg.startswith("real selector: loaded"), msg
            assert isinstance(real["model"], contract.Selector) and set(real) == {
                "model",
                "calib",
                "val",
                "sources",
            }
            cal = conformal.calibrate(real["model"], real["calib"], ALPHA)
            assert 0 < cal.q_hat < 1 and contract.text_scoring_violations(real["sources"]) == []
            np.savez(
                Path(tmp) / "calib.npz", X=val["X"], active=val["active"], split=val["split"]
            )  # val rows as calib
            assert _raises(splits.SplitLeakError, contract.load_real, "selector")
        with _Env(**{CKPT_ENV: str(ckpt), DATA_ENV: None, "BRAINSTACK_REAL_SELECTOR": None}):
            assert (
                contract.load_real("selector")[0] is None
            )  # a checkpoint without its rows: still a skip


if __name__ == "__main__":
    require = "--require-torch" in sys.argv[1:]
    needs_torch = {
        "test_config_layout_and_feature_packing",
        "test_heads_have_the_plan_types_and_one_call_gives_all_of_them",
        "test_size_report_gives_parameters_fp16_memory_and_calls_per_decision",
        "test_network_uses_only_export_friendly_ops_at_fp32",
        "test_training_refuses_rows_that_are_not_train",
        "test_trained_selector_keeps_coverage_on_held_out_rows_and_reports_set_size_and_ece",
        "test_weight_and_done_heads_learn_their_labels",
        "test_checkpoint_round_trip_and_the_notebook_entry_point",
    }
    if torch is not None:
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    assert needs_torch <= {fn.__name__ for fn in tests}
    failed = skipped = 0
    for fn in tests:
        if torch is None and fn.__name__ in needs_torch:
            skipped += 1
            print(
                f"  skip  {fn.__name__}: torch is not installed here (runs in the Isaac Lab image)"
            )
            continue
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  FAIL  {fn.__name__}: {type(exc).__name__}: {exc}")
        else:
            print(f"  ok    {fn.__name__}")
    if require and torch is None:
        failed += 1
        print("  FAIL  --require-torch: torch is not installed")
    print(
        f"\nsynergy selector offline: {failed} failed, {len(tests) - failed - skipped} passed, {skipped} skipped"
    )
    sys.exit(1 if failed else 0)
