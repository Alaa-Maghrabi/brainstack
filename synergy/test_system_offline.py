#!/usr/bin/env python3
"""Offline tests for the modules behind notebooks 10-12 (no GPU, numpy only):
synergy/toy_loop.py (the end-to-end toy loop), budget.py (edge budget arithmetic),
baselines.py (paired GR00T / ACT rows).

    python3 synergy/test_system_offline.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

from synergy import baselines as bl  # noqa: E402
from synergy import budget, contract, generator, splits  # noqa: E402
from synergy import toy_decision as td  # noqa: E402
from synergy import toy_executor as te  # noqa: E402
from synergy import toy_forward as tf  # noqa: E402
from synergy import toy_loop as tl  # noqa: E402


def _raises(exc, fn, *a, **kw) -> bool:
    try:
        fn(*a, **kw)
    except exc:
        return True
    return False


_MODS = None


def _mods():
    global _MODS
    if _MODS is None:
        _MODS = tl.build_modules(n_train=150, n_calib=60, epochs=60)
    return _MODS


def _fired(family, failure, correction, want=1, limit=120):
    """The first ``want`` val episodes of ``family`` where ``failure`` actually fires."""
    out = []
    for sp in tl.loop_specs("val", limit, failure_fraction=1.0, families=(family,)):
        if sp["failure_type"] != failure:
            continue
        r = tl.run_loop(_mods(), "val", sp["k"], family, failure, correction=correction)
        if r.failure_chunk is not None:
            out.append((sp["k"], r))
        if len(out) == want:
            break
    return out


# =========================================================================== toy_loop
def test_loop_refuses_every_test_split_and_bad_arguments():
    mods = tl.Modules(None, 0.1, td.CompatTable(frozenset()), tl.executor_field())
    for split in sorted(splits.TEST_SPLITS):
        assert _raises(splits.SplitLeakError, tl.run_loop, mods, split, 0, "lift"), split
        assert _raises(splits.SplitLeakError, tl.loop_specs, split, 1), split
    assert _raises(ValueError, tl.run_loop, mods, "val", 0, "lift", correction="pause")
    assert _raises(ValueError, tl.run_loop, mods, "val", 0, "lift", n_euler=3)
    assert _raises(ValueError, tl.run_loop, mods, "val", 0, "lift", n_euler=20)
    # a held-out compound family cannot be run on val, whatever the modules are
    assert _raises(splits.SplitLeakError, tl.run_loop, mods, "val", 0, "carry")


def test_the_executor_field_adds_commands_exactly_under_f2_and_halves_them_under_f1():
    fld = tl.executor_field()
    assert isinstance(fld, contract.VelocityField) and fld.action_dim == tl.FLOW_DIM
    rng = np.random.default_rng(0)
    a = np.array([0.6, 0.0, 0.0, 0.0, 0.0, 0.0])
    b = np.array([0.0, 0.0, -0.5, 0.0, 0.2, 0.0])
    terms = [te.Term("transport", a, 1.0), te.Term("grasp", b, 1.0)]
    for n_euler in (5, 10):
        out = tl.fuse(fld, terms, n_euler, rng, n_samples=256)
        want = np.concatenate([(a + b)[:3] * generator.MAX_STEP_POS, (a + b)[3:] * generator.MAX_STEP_ROT])
        assert np.abs(out - want).max() < 0.004, (n_euler, out, want)
    f1 = tl.fuse(fld, terms, 10, rng, n_samples=256, op="F1")
    assert abs(f1[0] - 0.3 * generator.MAX_STEP_POS) < 0.004, f1
    assert not tl.fuse(fld, [], 10, rng).any()
    # the action is capped like the scripted expert's
    big = tl.fuse(fld, [te.Term("lift", np.array([3.0, 0, 0, 0, 0, 0]), 1.0)], 10, rng)
    assert np.linalg.norm(big[:3]) <= generator.MAX_STEP_POS + 1e-9


def test_nominal_loop_finishes_the_tasks_and_never_blends_an_unseen_pair():
    mods = _mods()
    runs = [tl.run_loop(mods, "val", sp["k"], sp["family"]) for sp in tl.loop_specs("val", 20)]
    s = tl.summarise(runs)
    assert s["task_done"] >= 18, s
    assert s["kinds"]["blend"] == 0, "training holds no co-active stage: every pair is unseen and must escalate"
    assert s["stopped_chunks"] == 0 and s["n_failures"] == 0
    assert s["agreement"] > 0.8, s
    for r in runs:
        assert len(r.z) == r.n_chunks + 1 and np.asarray(r.actions).shape == (r.n_chunks, tl.CHUNK * 7)
        assert all(len(t) <= 1 for t in r.terms), "a nominal run fuses one primitive at a time"
        assert set(r.source) <= {"model", "teacher"}
        assert r.weights().shape == (r.n_chunks, len(td.VOCAB))
        # an escalated chunk executes the plan's stage
        for c, src in enumerate(r.source):
            if src == "teacher":
                assert set(r.terms[c]) <= set(r.oracle[c])
    # deterministic for a seed
    again = tl.run_loop(mods, "val", 0, runs[0].family)
    assert np.array_equal(np.asarray(again.actions), np.asarray(runs[0].actions))


def test_the_plan_driven_loop_matches_the_scripted_generator_on_success():
    mods = _mods()
    for sp in tl.loop_specs("val", 5):
        r = tl.run_loop(mods, "val", sp["k"], sp["family"], decide_with="plan")
        assert r.task_done and set(r.source) == {"plan"}, (sp, r.n_chunks)


def test_a_lost_object_is_recovered_by_the_corrective_term_and_only_by_it():
    (k, sup), = _fired("lift_then_transport", "displace_transport", "superpose")
    none = tl.run_loop(_mods(), "val", k, "lift_then_transport", "displace_transport", correction="none")
    stop = tl.run_loop(_mods(), "val", k, "lift_then_transport", "displace_transport", correction="stop")
    f = sup.failure_chunk
    assert sup.alarm_chunk is not None and sup.alarm_chunk - f <= 1, (f, sup.alarm_chunk)
    assert sup.surprise[sup.alarm_chunk] > 2 * _mods().threshold
    # the corrective term is in the sum on the chunk after the alarm, with weight 1, and never a stall
    assert sup.terms[sup.alarm_chunk + 1].get(tl.CORRECTIVE) == 1.0, sup.terms[sup.alarm_chunk + 1]
    assert sum(sup.stopped) == 0 and sup.recovered_chunk is not None and sup.task_done
    assert not any(tl.CORRECTIVE in t for t in sup.terms[:sup.alarm_chunk + 1])
    # the term leaves the sum once the regrasp is confirmed (the fingers get generator.CLOSE_STEPS
    # chunks to close), and the nominal primitive is back in it until the task is done
    with_c = [c for c, t in enumerate(sup.terms) if tl.CORRECTIVE in t]
    assert with_c == list(range(with_c[0], with_c[-1] + 1)) and len(with_c) < 40, with_c
    assert with_c[-1] <= sup.recovered_chunk + generator.CLOSE_STEPS + 2 and with_c[-1] < sup.done_chunk
    # (the decision model may pick lift again first: the regrasped cube is back at table height)
    after = sup.terms[with_c[-1] + 1:]
    assert all(set(t) <= {"lift", "transport"} for t in after) and set(after[-1]) == {"transport"}, after
    # without the term the object stays lost
    assert none.failure_chunk == f and none.recovered_chunk is None and not none.task_done
    assert not any(tl.CORRECTIVE in t for t in none.terms)
    # stop-and-replan stalls for the re-plan time, then recovers later than superposition
    assert sum(stop.stopped) >= tl.REPLAN_CHUNKS and stop.task_done
    # (not always by the whole stall: the hand that stalled is still above the place of the loss)
    assert stop.recovered_chunk > sup.recovered_chunk + tl.REPLAN_CHUNKS // 2
    assert stop.done_chunk > sup.done_chunk
    first = stop.stopped.index(True)
    assert all(not t for t in stop.terms[first:first + tl.REPLAN_CHUNKS]), "a stalled chunk fuses nothing"


def test_a_task_finished_inside_a_chunk_logs_its_post_condition_as_held():
    runs = [tl.run_loop(_mods(), "val", sp["k"], sp["family"], decide_with="plan") for sp in tl.loop_specs("val", 20)]
    done = [r for r in runs if r.task_done]
    assert len(done) >= 15 and all(r.postcond[-1] for r in done), [(r.k, r.postcond[-1]) for r in done]


def test_a_false_alarm_costs_superposition_nothing():
    mods = _mods()
    loud = tl.Modules(mods.decision, mods.qhat, mods.compat, mods.field, mods.forward, mods.scale, threshold=0.0)
    sp = tl.loop_specs("val", 5, families=("lift",))[0]
    quiet = tl.run_loop(mods, "val", sp["k"], "lift")
    sup = tl.run_loop(loud, "val", sp["k"], "lift")                       # every chunk alarms
    stop = tl.run_loop(loud, "val", sp["k"], "lift", correction="stop")
    assert all(sup.alarm) and sup.task_done and sum(sup.stopped) == 0
    assert sup.n_chunks <= quiet.n_chunks + 2, (sup.n_chunks, quiet.n_chunks)
    assert sum(stop.stopped) >= tl.REPLAN_CHUNKS and stop.n_chunks >= quiet.n_chunks + tl.REPLAN_CHUNKS


def test_summarise_counts_and_the_forward_episode_shape():
    mods = _mods()
    (k, r), = _fired("lift", "knock_away", "superpose")
    s = tl.summarise([r])
    assert s["n"] == 1 and s["n_failures"] == 1 and s["detected"] == 1 and s["chunks"] == r.n_chunks
    ep = r.episode()
    assert ep.z.shape == (r.n_chunks + 1, len(tl.LATENT_NAMES)) and ep.failure == "knock_away"
    assert tf.surprise(mods.forward, ep, mods.scale).shape == (r.n_chunks,)
    assert np.allclose(tf.surprise(mods.forward, ep, mods.scale), r.surprise)
    assert mods.info["nominal_done"]["train"] >= 27 and np.isfinite(mods.threshold)


def test_ridge_forward_model_takes_its_input_width_from_the_data():
    world = tf.ToyWorld()
    model, scale = tf.fit(tf.rollouts(world, "train", 10))
    assert model._P.shape[0] == tf.LATENT + tf.HORIZON * tf.ACTION and len(scale) == tf.LATENT
    eps = [tf.Episode(np.random.default_rng(i).standard_normal((9, 5)), np.random.default_rng(i).standard_normal((8, 7)), i)
           for i in range(6)]
    model, scale = tf.fit(eps)
    assert model._P.shape[0] == 12 and model.predict(eps[0].z[:-1], eps[0].a).shape == (8, 5) and len(scale) == 5


def test_generator_features_are_the_rows_generator_dataset_builds():
    g = td.generator_dataset("calib", 2)
    assert g["X"].shape[1] == 39 + len(generator.FAMILIES) + td.primitives.PARAM_DIM
    plan = {"stages": [{"params": {"lift": {"height": 0.1}}}]}
    x = td.generator_features(np.zeros(39), "lift", plan)
    assert x.shape == (1, g["X"].shape[1]) and x[0, 39 + list(generator.FAMILIES).index("lift")] == 1.0
    assert abs(x[0, 39 + len(generator.FAMILIES) + td.primitives.PARAM_OFFSETS["lift"]] - 0.1) < 1e-6    # pack_params is float32


# =========================================================================== budget
def test_plan_budget_reads_the_section_4_8_table_and_the_proposed_caps():
    plan = budget.plan_budget()
    assert set(plan["rows"]) == set(budget.CONTRACT)
    assert plan["rows"]["vision_encoder"]["params"] == (90e6, 90e6)
    assert plan["rows"]["decision_model"]["params"] == (10e6, 30e6)
    assert plan["rows"]["decision_model"]["memory_gb"] == (0.0, 0.1)
    assert plan["rows"]["vision_encoder"]["memory_gb"] == (0.2, 0.3)
    assert plan["total"]["params"] == (0.7e9, 0.7e9) and plan["total"]["memory_gb"] == (2.0, 3.0)
    assert budget.proposed_caps() == {"memory_gb": 6.0, "action_hz": 20.0, "status": "proposed"}
    assert budget.contract_vs_plan(plan) == [], "the contract and PLAN.md §4.8 must agree on parameter counts"
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "PLAN.md"
        p.write_text("### 4.8 Edge budget\n\n| Part | Params | Precision | Memory (est.) | Rate (est.) |\n|---|---|---|---|---|\n"
                     "| Vision encoder, frozen | ~90M | FP16 | 0.2–0.3 GB | 5 Hz |\n")
        assert _raises(ValueError, budget.plan_budget, p)          # rows missing
        assert _raises(ValueError, budget.proposed_caps, p)        # no proposed cap
        p.write_text((REPO / "PLAN.md").read_text().replace("| ~100M |", "| ~300M |"))
        assert budget.contract_vs_plan(budget.plan_budget(p)) != []


def test_parsers_and_memory_arithmetic():
    assert budget.parse_params("~0.5B") == (5e8, 5e8) and budget.parse_params("**~0.7B**") == (7e8, 7e8)
    assert budget.parse_params("10–30M") == (1e7, 3e7)
    assert budget.parse_gb("<0.1 GB") == (0.0, 0.1) and budget.parse_gb("~0.3 GB") == (0.3, 0.3)
    assert budget.parse_gb("**2–3 GB with runtime**") == (2.0, 3.0)
    assert _raises(ValueError, budget.parse_params, "many") and _raises(ValueError, budget.parse_gb, "small")
    assert abs(budget.weights_gib(1024 ** 3 / 2, "fp16") - 1.0) < 1e-12
    assert abs(budget.weights_gib(1024 ** 3 / 4, "fp32") - 1.0) < 1e-12
    assert _raises(KeyError, budget.weights_gib, 1, "fp8") and _raises(ValueError, budget.weights_gib, -1)
    rows = {r["part"]: r for r in budget.budget_table(counted={"executor": 120e6, "forward_model": 14e6})}
    total = rows["total"]
    assert total["params"] == (715e6, 735e6)
    assert abs(total["weights_gib"][1] - 735e6 * 2 / 1024 ** 3) < 1e-12
    assert rows["executor"]["within_contract"] is False and rows["forward_model"]["within_contract"] is True
    assert rows["vision_encoder"]["counted"] is None and rows["vision_encoder"]["within_contract"] is None
    # weights alone sit below PLAN.md's estimate with runtime, and far below the proposed cap
    assert total["weights_gib"][1] < total["plan_memory_gb"][0] < budget.proposed_caps()["memory_gb"]
    c = budget.check_caps(5.9, 21.0)
    assert c["memory_ok"] and c["rate_ok"]
    c = budget.check_caps(6.1, 19.0)
    assert not c["memory_ok"] and not c["rate_ok"] and budget.check_caps(1.0, None)["rate_ok"] is None


def test_count_params_on_the_toy_modules_and_plain_containers():
    assert budget.count_params(np.zeros((3, 4))) == 12
    assert budget.count_params({"a": np.zeros(5), "b": [np.zeros(2), np.zeros(3, dtype=int)]}) == 7
    m = td.fit(td.make_stream("train", 6), epochs=1, hidden=16)
    want = sum(v.size for v in m.p.values()) + m.mean.size + m.std.size
    assert budget.count_params(m) == want
    world = tf.ToyWorld()
    fm, _ = tf.fit(tf.rollouts(world, "train", 10))
    assert budget.count_params(fm) == fm.W.size + fm._P.size

    class _Torchish:
        def parameters(self):
            class _P:
                def __init__(self, n):
                    self.n = n

                def numel(self):
                    return self.n
            return [_P(10), _P(5)]
    assert budget.count_params(_Torchish()) == 15
    assert budget.fmt_params(92142336) == "92.1M" and budget.fmt_params(5e8) == "500M" and budget.fmt_params(12) == "12"


def test_executor_rate_arithmetic():
    assert budget.executor_passes(2, 10) == 30 and budget.executor_passes(2, 10, "F1") == 20
    assert _raises(ValueError, budget.executor_passes, 0, 10) and _raises(ValueError, budget.executor_passes, 1, 10, "F9")
    assert abs(budget.max_pass_ms(20.0, 2, 10, 16) - 800.0 / 30) < 1e-9
    assert abs(budget.action_rate_hz(800.0 / 30, 2, 10, 16) - 20.0) < 1e-9
    assert abs(budget.action_rate_hz(10.0, 2, 10, 16, batched=True) - 160.0) < 1e-9
    assert budget.action_rate_hz(10.0, 1, 5, 16, overhead_ms=100.0) < budget.action_rate_hz(10.0, 1, 5, 16)
    assert _raises(ValueError, budget.action_rate_hz, 0.0, 1, 5, 16)


def test_latency_summary_drops_the_warm_up_and_interpolates():
    s = budget.latency_summary([900.0, 800.0] + [float(i) for i in range(1, 102)], warmup=2)
    assert s["count"] == 101 and s["warmup_dropped"] == 2 and s["p50_ms"] == 51.0 and s["p99_ms"] == 100.0
    assert s["max_ms"] == 101.0


def test_jetson_section_reports_absence_and_reads_a_tegrastats_log():
    off = budget.jetson(tegra_release="/nonexistent/nv_tegra_release")
    assert off["present"] is False and off["message"].startswith("SKIP Jetson")
    with tempfile.TemporaryDirectory() as tmp:
        marker = Path(tmp) / "nv_tegra_release"
        marker.write_text("# R36\n")
        no_log = budget.jetson(log_path=Path(tmp) / "missing.log", tegra_release=str(marker))
        assert no_log["present"] and "no tegrastats log" in no_log["message"] and "mean_w" not in no_log
        # the fixture is SYNTHETIC (groot/fixtures/README.md): it exercises the parser, it is not a measurement
        got = budget.jetson(log_path=REPO / "groot" / "fixtures" / "tegrastats_orin_nx.log", tegra_release=str(marker))
        assert got["present"] and got["measured"] and got["power_rail"] == "VDD_IN" and got["mean_w"] > 0
    assert budget.device_label() in ("rtx5090", "jetson") or budget.device_label()


def test_standin_shapes_hit_the_contract_sizes():
    for part, c in budget.CONTRACT.items():
        target = sum(c["params"]) / 2
        shape = budget.standin_shape(target)
        assert abs(shape["params"] - target) / target < 0.08, (part, shape)
        assert shape["width"] % shape["heads"] == 0
    assert _raises(ValueError, budget.standin_shape, 0)


# =========================================================================== baselines
def _recorded(rel):
    return json.loads((REPO / "notebooks" / "recorded" / "baselines" / rel).read_text())


def _seeds():
    return json.loads((REPO / "groot" / "pairing" / "e0_teacher_libero_spatial_seeds.json").read_text())


def test_recorded_rows_rebuild_to_the_recorded_rates():
    g = bl.groot_rows(_recorded("groot_teacher/summary.json"), _seeds())
    a = bl.act_rows(_recorded("act/eval_info.json"))
    assert g.shape == a.shape == (10, bl.EPISODES_PER_TASK)
    assert int(g.sum()) == 401 and int(a.sum()) == 349
    assert list(a.sum(1)) == [48, 31, 45, 43, 38, 16, 47, 18, 40, 23]
    assert list(g.sum(1)) == [44, 37, 47, 47, 38, 27, 43, 43, 41, 34]
    r = bl.rate(g)
    assert r["rate"] == 0.802 and r["ci"][0] < 0.802 < r["ci"][1]


def test_pair_counts_the_two_by_two_table_and_matches_stats():
    a = np.array([[1, 1, 0, 0, 1], [1, 0, 0, 1, 1]])
    b = np.array([[1, 0, 1, 0, 0], [1, 0, 0, 0, 1]])
    p = bl.pair(a, b, n_boot=200)
    assert (p["both"], p["only_a"], p["only_b"], p["neither"]) == (3, 3, 1, 3) and p["n"] == 10
    assert p["mcnemar_p"] == bl.stats.mcnemar_exact(3, 1) and abs(p["diff"] - 0.2) < 1e-12
    assert p["per_task"][0] == {"task": 0, "a": 3, "b": 2, "only_a": 2, "only_b": 1}
    assert _raises(ValueError, bl.pair, a, b[:, :4])
    assert bl.subset(a, [1], 3).tolist() == [[1, 0, 0]]
    g, act = bl.groot_rows(_recorded("groot_teacher/summary.json"), _seeds()), bl.act_rows(_recorded("act/eval_info.json"))
    full = bl.pair(g, act, n_boot=500)
    assert full["both"] + full["only_a"] == 401 and full["both"] + full["only_b"] == 349
    assert full["both"] + full["only_a"] + full["only_b"] + full["neither"] == 500
    assert abs(full["diff"] - 0.104) < 1e-9 and full["diff_ci"][0] > 0 and full["mcnemar_p"] < 0.01


def test_inconsistent_rows_are_refused():
    summary, seeds = _recorded("groot_teacher/summary.json"), _seeds()
    bad = json.loads(json.dumps(summary))
    bad["per_task"][0]["failed_episodes"] = bad["per_task"][0]["failed_episodes"][:-1]
    assert _raises(ValueError, bl.groot_rows, bad, seeds)             # successes no longer add up
    bad = json.loads(json.dumps(summary))
    bad["per_task"][0]["failed_episodes"][0] = "task01_seed1010"       # another task's episode
    assert _raises(ValueError, bl.groot_rows, bad, seeds)
    bad = json.loads(json.dumps(summary))
    bad["complete"] = False
    assert _raises(ValueError, bl.groot_rows, bad, seeds)
    info = _recorded("act/eval_info.json")
    bad = json.loads(json.dumps(info))
    bad["per_task"][0]["metrics"]["successes"][0] = not bad["per_task"][0]["metrics"]["successes"][0]
    assert _raises(ValueError, bl.act_rows, bad)


def test_registry_covers_plan_6_3_and_placeholders_skip_with_a_message():
    text = (REPO / "PLAN.md").read_text()
    section = text[text.index("### 6.3 Baselines"):text.index("### 6.4")]
    n_rows = sum(1 for line in section.splitlines() if line.startswith("| ") and "---" not in line) - 1
    keys = [r["key"] for r in bl.REGISTRY]
    assert n_rows == 9 == len(keys), "one registry row per PLAN.md 6.3 row"
    assert len(keys) == len(set(keys)) and {"monolithic_small_vla", "imitation_only_primitives", "act", "groot_n17"} <= set(keys)
    assert {r["status"] for r in bl.REGISTRY} <= {"recorded", "placeholder", "in notebook"}
    with tempfile.TemporaryDirectory() as tmp:
        for key in bl.ROW_FILES:
            row, msg = bl.load_row(key, tmp)
            assert row is None and msg.startswith(f"SKIP {key}") and "PLAN.md §6.3" in msg
        path = Path(tmp) / bl.ROW_FILES["monolithic_small_vla"]
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"libero_success_rate": 0.5}))
        row, msg = bl.load_row("monolithic_small_vla", tmp)
        assert row == {"libero_success_rate": 0.5} and "loaded" in msg
        path.write_text("{not json")
        assert _raises(json.JSONDecodeError, bl.load_row, "monolithic_small_vla", tmp)
    assert _raises(KeyError, bl.load_row, "act", ".") and _raises(KeyError, bl.registry, "nope")


def test_server_probe_never_raises_and_reports_a_closed_port():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.listen(1)
        assert bl.probe_server(port=port)["up"] is True
    down = bl.probe_server(port=port, timeout=0.5)
    assert down["up"] is False and "make groot.serve" in down["message"]


def test_the_new_modules_import_no_simulator_and_no_network_client():
    import ast

    allowed = {"__future__", "dataclasses", "importlib", "json", "math", "os", "pathlib", "re", "socket", "time",
               "numpy", "synergy", "torch"}
    for name in ("toy_loop.py", "budget.py", "baselines.py"):
        tree = ast.parse((HERE / name).read_text())
        for node in ast.walk(tree):
            mods = ([a.name for a in node.names] if isinstance(node, ast.Import)
                    else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            for mod in mods:
                assert mod.split(".")[0] in allowed, f"{name} imports {mod}"
    assert "torch" not in sys.modules, "torch is imported only inside the FULL-mode measurement functions"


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
    print(f"\nsynergy system offline: {failed} failed, {len(tests) - failed} passed, 0 skipped")
    sys.exit(1 if failed else 0)
