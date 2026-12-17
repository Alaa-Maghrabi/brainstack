#!/usr/bin/env python3
"""Offline tests of Pilot C's decision rows, calib-size curve and failure rates (D50): numpy only,
the fake scene, train / val / calib seeds. The net itself is tested in selector/test_selector_offline.py.

    python3 synergy/test_pilot_c_offline.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from synergy import (  # noqa: E402
    dataset_manifest,
    fake_sim,
    failures,
    generator,
    primitives,
    schema,
    selector_pilot,
    splits,
    start_states,
)
from synergy.selector import calib_size as cs  # noqa: E402
from synergy.selector import conformal  # noqa: E402
from synergy.selector import decisions as D  # noqa: E402

HELD = frozenset(tuple(sorted(p)) for p in splits.load_compound_split()["held_out_pairs"])
OFFERED = dataset_manifest.default_families(
    "calib", HELD
)  # 7: what every split but test_compound offers
FAMS = len(OFFERED)
K = len(primitives.VOCAB)


def _raises(exc, fn, *a, **kw) -> bool:
    try:
        fn(*a, **kw)
    except exc:
        return True
    return False


def _episode(split, k, family, failure=None):
    scene = fake_sim.FakeFrankaScene()
    st = start_states.sample_start_state(split, splits.seed_for(split, k), scene.default_joint_pos)
    r = generator.run_episode(scene, st, st.id, family, failure)
    return r.meta, r.data


@lru_cache(maxsize=None)
def _split(split, blocks=2):
    """Whole manifest blocks on the fake scene; the second episode of each pair gets a failure."""
    out = []
    for k in range(blocks * FAMS * 2):
        fam = OFFERED[(k // 2) % FAMS]
        hooks = generator.family_failures(fam)
        out.append(_episode(split, k, fam, hooks[0] if hooks and k % 2 else None))
    return D.build(out)


def _scored(split, n_ep, rows, seed, seeds0=0):
    """Independent episodes; the rows of one episode share their score (fully correlated)."""
    rng = np.random.default_rng(seed)
    ep = np.repeat(np.arange(n_ep) + seeds0, rows)
    p = np.zeros((len(ep), K))
    p[:, 0] = np.repeat(rng.uniform(size=n_ep), rows)
    a = np.zeros_like(p)
    a[:, 0] = 1
    return cs.Scored(p, a, ep, np.full(len(ep), split))


# =========================================================================== rows
def test_a_decision_every_chunk_and_at_every_change_of_the_active_set():
    a = np.zeros((60, K))
    a[:20, 0] = 1
    a[20:55, 1] = 1
    assert D.decision_steps(a).tolist() == [0, 16, 20, 36, 52, 55]


def test_the_input_holds_the_set_before_the_decision_never_its_label():
    meta, data = _episode("train", 1, "lift_then_transport")
    r = D.episode_rows(meta, data, 0.02)
    act = data["active_primitives"]
    assert not r["was_active"][0].any() and not r["time_in"][0].any()
    for i, t in enumerate(r["step"][1:], 1):
        assert (r["was_active"][i] == act[t - 1]).all() and (r["active"][i] == act[t]).all()
    b = r["boundary"]
    assert b.any() and (r["was_active"][b] != r["active"][b]).any(1).all()
    assert ((r["time_in"] > 0) == (r["was_active"] > 0)).all()
    first = np.flatnonzero(b)[
        0
    ]  # at the first boundary the first stage ran for all the steps so far
    assert np.isclose(r["time_in"][first].max(), r["step"][first] * 0.02)
    assert np.isclose(r["task"][0, : len(D.FAMILIES)].sum(), 1) and r["task"].shape[1] == D.TASK_DIM


def test_failing_rows_start_when_the_touch_goes_and_end_when_it_is_back():
    for fam, ft in (
        ("lift", "knock_away"),
        ("press", "contact_loss_press"),
        ("lift_then_transport", "displace_transport"),
    ):
        meta, data = _episode("train", 3, fam, ft)
        k, f, touch = meta["failure_step"], D.failing_rows(meta, data), D.touch_rows(meta, data)
        assert k > 0 and touch[k - 1], (fam, k)
        assert f.any() and not f[:k].any() and not (f & touch).any(), fam
        on = np.flatnonzero(f)
        assert on[0] <= k + D.TOUCH_LOSS_STEPS and (np.diff(on) == 1).all(), fam
        facts = D.episode_facts(meta, data)
        assert facts["touch_before"] and facts["lost_after"]
    meta, data = _episode("train", 3, "lift")
    assert not D.failing_rows({**meta, "failure_type": "knock_away"}, data).any()


def test_the_hit_is_read_from_the_last_state_before_the_event_acts():
    fz = schema.STATE_NAMES.index("contact_force.z")
    meta, data = _episode("train", 3, "press", "contact_loss_press")
    k = meta["failure_step"]
    s = data["observation.state"] = data["observation.state"].copy()
    s[k - 1, fz] = 0.0  # a bouncing hand that lands on the very step of the injection
    assert s[k, fz] >= failures.CONTACT_MIN_N and D.episode_facts(meta, data)["touch_before"]
    s[k, fz] = 0.0
    assert not D.episode_facts(meta, data)["touch_before"]
    meta, data = _episode("train", 3, "lift", "knock_away")
    k, w = meta["failure_step"], schema.STATE_NAMES.index("gripper_width")
    assert not D.touch_rows(meta, data)[k] and D.episode_facts(meta, data)["touch_before"]
    s = data["observation.state"] = data["observation.state"].copy()
    s[k - 1, w] = 0.0  # empty fingers on the row before the object is moved
    assert not D.episode_facts(meta, data)["touch_before"]


def test_nominal_stage_length_after_the_touch():
    meta, data = _episode("train", 3, "press")
    s = D.nominal_touch_seconds(meta, data)
    assert set(s) == {"contact_loss_press"} and s["contact_loss_press"] >= 0.5 - 0.02, s


# =========================================================================== subsets
def test_subsets_are_whole_blocks_with_every_family_equally_often():
    blocks = cs.blocks_of(np.arange(1400, 1400 + 4 * 2 * FAMS), FAMS)
    rng = np.random.default_rng(0)
    for size in (FAMS, 2 * FAMS, 6 * FAMS):
        take = cs.draw(rng, blocks, size)
        assert len(set(take)) == size
        assert (np.bincount((take // 2) % FAMS) == size // FAMS).all()
    assert _raises(ValueError, cs.draw, rng, blocks, 10) and _raises(
        ValueError, cs.draw, rng, blocks, 10 * FAMS
    )
    assert _raises(ValueError, cs.blocks_of, np.r_[0:13, 14], FAMS)  # a gap


def test_calibrating_by_episode_keeps_episode_coverage_and_small_sets_saturate():
    cal, val = _scored("calib", 140, 10, 0), _scored("val", 2000, 10, 1)
    blocks = cs.blocks_of(cal.seeds, FAMS)
    rec = {
        (r["calibrator"], r["episodes"]): r
        for r in cs.curve(cal, val, blocks, (7, 14, 56, 140), 200)
    }
    r7, r14 = rec["episodes", 7], rec["episodes", 14]
    assert (
        r7["saturated"] == 1 and r7["set_size"]["mean"] == K and r7["episode_coverage"]["mean"] == 1
    )
    assert r14["saturated"] == 0 and r14["scores"] == 14
    assert rec["rows", 7]["saturated"] == 0 and rec["rows", 7]["scores"] == 70
    # 7 correlated episodes look like 70 scores: the spread stays that of 7 episodes
    w = [np.ptp(rec["rows", n]["row_coverage"]["subset_90"]) for n in (7, 14, 56)]
    assert min(w[:2]) > 0.2 > w[2], w
    assert abs(rec["episodes", 140]["episode_coverage"]["mean"] - 0.9) < 0.08
    assert rec["episodes", 140]["overlap"] and not rec["episodes", 56]["overlap"]
    t = rec["episodes", 56]["episode_coverage"]
    assert t["total_95"][0] < t["subset_90"][0]


def test_the_threshold_is_fitted_on_calib_rows_only():
    val = _scored("val", 14, 3, 0)
    for how in cs.CALIBRATORS:
        assert _raises(splits.SplitLeakError, cs.fit, val, np.arange(14), how, 0.1)
    assert _raises(ValueError, cs.Scored, np.ones((2, K)), np.zeros((2, K)), [0, 1], ["val"] * 2)


def test_the_size_rule_takes_the_smallest_size_both_calibrators_pass():
    def r(how, n, low, size, sat=0.0):
        key = "row_coverage" if how == "rows" else "episode_coverage"
        return {
            "calibrator": how,
            "episodes": n,
            "target": key,
            "saturated": sat,
            key: {"subset_90": [low, 1.0]},
            "set_size": {"mean": size},
        }

    recs = [
        r("rows", 7, 0.7, 1.0),
        r("rows", 14, 0.86, 1.0),
        r("rows", 28, 0.88, 1.0),
        r("episodes", 7, 1.0, 11.0, 1.0),
        r("episodes", 14, 0.86, 1.2),
        r("episodes", 28, 0.86, 1.1),
    ]
    out = cs.recommend(recs)
    assert (
        out["episodes"] == 28
        and len(out["failed_checks"][7]) == 3
        and out["failed_checks"][28] == []
    )
    assert cs.recommend(recs[:1] + recs[3:4])["episodes"] is None


def test_ece_matches_stats_and_counts_episodes_equally_on_request():
    val = _scored("val", 60, 4, 3)
    e = cs.ece_report(val, 50)
    assert np.isclose(e["stats_ece"], e["decisions"]["ece"]) and np.isclose(
        e["decisions"]["ece"], e["episodes"]["ece"]
    )
    assert e["decisions"]["ci95"][0] <= e["decisions"]["ci95"][1]


# =========================================================================== failure head, report
def _fake_probs(t, seed):
    rng = np.random.default_rng(seed)
    p = np.clip(
        np.where(t["active"] > 0.5, 0.95, 0.03) + rng.normal(0, 0.02, t["active"].shape), 0, 1
    )
    f = np.clip(
        np.where(t["failing"] > 0.5, 0.9, 0.05) + rng.normal(0, 0.02, len(t["failing"])), 0, 1
    )
    return {"p_active": p, "p_failing": f}


def test_failure_rate_rule_finds_a_separating_head_and_refuses_other_splits():
    (tc, fc), (tv, fv) = _split("calib"), _split("val")

    def table(t, f, seed):
        return {
            "p": _fake_probs(t, seed)["p_failing"],
            "facts": f,
            **{k: t[k] for k in ("episode", "step", "running", "failing", "split")},
        }

    cal, val = table(tc, fc, 0), table(tv, fv, 1)
    out = cs.failure_rates(cal, val)
    by = {r["target"]: r for r in out["rates"]}
    assert 0 < out["visible_val"] <= out["injected_val"]
    # 18 nominal calib episodes: too few for a 1 % rate, so that threshold never alarms
    assert by[0.01]["saturated"] and by[0.01]["detected"] == 0
    assert out["reached"] and by[out["recommended"]]["detected"] >= cs.DETECT_MIN
    assert _raises(splits.SplitLeakError, cs.failure_rates, val, val)
    assert _raises(splits.SplitLeakError, cs.failure_rates, cal, cal)


def test_the_whole_report_runs_serialises_and_becomes_tracker_commands():
    tables, facts = {}, {}
    for s in ("train", "val", "calib"):
        tables[s], facts[s] = _split(s)
    probs = {s: _fake_probs(tables[s], i) for i, s in enumerate(("val", "calib"))}
    ev = selector_pilot.evaluate(tables, facts, probs, (7, 14, 28), 20)
    data = selector_pilot.data_checks(facts)
    assert selector_pilot.stop_reason(data, {"val": 0}) is None
    assert "skipped" in selector_pilot.stop_reason(data, {"val": 1})
    bad = {**facts, "val": [{**f, "touch_before": False} for f in facts["val"]]}
    assert "touching" in selector_pilot.stop_reason(selector_pilot.data_checks(bad), {"val": 0})
    assert data["limits"]["every injected failure hits a held or touching object"], data
    rep = {
        "name": "t",
        "commit": "c",
        "device": "cpu",
        "data": data,
        "windows": selector_pilot.window_report([f for s in facts for f in facts[s]]),
        "datasets": {s: {"manifest_hash": "h", "episodes": 28} for s in facts},
        "selector": {"selector.hidden": 128},
        "size": {"params": 1, "fp16_weight_bytes": 2, "fp16_weight_mib": 0.1},
        "nets": [
            {
                "train_seed": 0,
                "best_epoch": 1,
                "epochs": 1,
                "batch_size": 2,
                "lr": 0.1,
                "val_loss": [1.0],
                **ev,
            }
        ],
    }
    rep = json.loads(json.dumps(rep))
    lines = selector_pilot.format_lines(rep)
    assert sum(x.startswith("SELECTOR_CURVE") for x in lines) == 6
    assert 0 < ev["copy_previous_set"] < 1 and ev["argmax_is_active"] == 1
    assert set(rep["windows"]) == set(failures.WINDOWS)
    spec = importlib.util.spec_from_file_location(
        "spt", REPO / "scripts" / "selector_pilot_track.py"
    )
    track = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(track)
    argv = track.argv_for(rep, rep["nets"][0], "t_x")
    assert (
        "split=val" in argv
        and "synergy/w4/selector-pilot" in argv
        and not any("test_" in a for a in argv)
    )
    mixed = {
        **tables,
        "val": {**tables["val"], "split": np.full(len(tables["val"]["split"]), "test_id")},
    }
    assert _raises(splits.SplitLeakError, selector_pilot.evaluate, mixed, facts, probs, (7,), 2)


def test_a_window_that_misses_is_shortened_and_one_that_hits_is_kept():
    def facts(ft, injected, secs):
        return [
            {
                "failure_type": ft,
                "failure_step": 5 if i < injected else -1,
                "touch_before": True,
                "lost_after": True,
            }
            for i in range(20)
        ] + [{"failure_type": "none", "failure_step": -1, "touch_s": {ft: s}} for s in secs]

    w = selector_pilot.window_report(facts("slip_tilt", 19, [0.3] * 10))
    assert w["slip_tilt"]["proposed_s"] == [0.1, 0.4]
    w = selector_pilot.window_report(facts("slip_tilt", 10, [0.3] * 10))["slip_tilt"]
    assert w["proposed_s"] == [0.1, 0.3] and w["proposed_expected"] > w["expected"]
    w = selector_pilot.window_report(facts("displace_transport", 10, [0.02] * 10))[
        "displace_transport"
    ]
    assert w["proposed_s"] == [0.1, 0.2]


def test_conformal_alpha_is_the_preregistered_one():
    assert conformal.PREREG_ALPHA == 0.1 and cs.FLOOR == 0.85


if __name__ == "__main__":
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  FAIL  {fn.__name__}: {type(exc).__name__}: {exc}")
        else:
            print(f"  ok    {fn.__name__}")
    print(f"\npilot C offline: {failed} failed, {len(tests) - failed} passed, 0 skipped")
    sys.exit(1 if failed else 0)
