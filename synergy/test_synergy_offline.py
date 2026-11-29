#!/usr/bin/env python3
"""Offline tests for synergy/ (no GPU, no Isaac): split assignment and leakage,
the Phase 0 post-condition checkers, start states, failure hooks, the schema and
the generator end to end on the kinematic fake.

    python3 synergy/test_synergy_offline.py            # host: numpy only
    docker run ... brainstack-isaaclab ... test_synergy_offline.py   # + the pyarrow cases

Cases that need pyarrow (writing + reading a LeRobot v3 dataset) print ``skip``
where pyarrow is missing (the host); ``make synergy.test`` also runs the suite in
the Isaac Lab image on the TREE, where they run. ``--require-pyarrow`` turns a
skip into a failure (the in-image run uses it).
"""

from __future__ import annotations

import ast
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from synergy import (SCHEMA_VERSION, failures, fake_sim, generator, primitives,  # noqa: E402
                     schema, splits, start_states)
from synergy.primitives import SimState  # noqa: E402

HELD_OUT = splits.load_compound_split()["held_out_pairs"]
REQUIRE_PYARROW = "--require-pyarrow" in sys.argv


class Skip(Exception):
    pass


def _need_pyarrow():
    try:
        import pyarrow  # noqa: F401
        import pandas  # noqa: F401
    except ImportError:
        if REQUIRE_PYARROW:
            raise
        raise Skip("pyarrow/pandas not installed here (runs in the Isaac Lab image)")


def _raises(exc, fn, *a, **kw) -> bool:
    try:
        fn(*a, **kw)
    except exc:
        return True
    return False


def _state(**kw) -> SimState:
    base = dict(t=0.0, ee_pos=np.array([0.5, 0.0, 0.2]), ee_quat=np.array([1.0, 0, 0, 0]),
                gripper_width=0.048, gripper_closed=True, obj_pos=np.array([0.5, 0.0, 0.2]),
                obj_quat=np.array([0.0, 0, 0, 1]), obj_lin_vel=np.zeros(3), contact_force=np.zeros(3),
                object_width=0.048)
    base.update(kw)
    return SimState(**base)


def _run(split, k, family, failure=None, **kw):
    seed = splits.seed_for(split, k)
    sc = fake_sim.FakeFrankaScene()
    st = start_states.sample_start_state(split, seed, sc.default_joint_pos)
    return generator.run_episode(sc, st, st.id, family, failure, **kw)


# =========================================================================== splits
def test_six_splits_in_plan_order_and_three_are_test():
    assert splits.SPLITS == ("train", "val", "calib", "test_id", "test_shift", "test_compound")
    assert splits.TEST_SPLITS == {"test_id", "test_shift", "test_compound"}


def test_seed_blocks_are_disjoint_and_split_of_inverts_seed_for():
    for i, sp in enumerate(splits.SPLITS):
        for k in (0, 1, 12345, splits.SEED_BLOCK - 1):
            seed = splits.seed_for(sp, k)
            assert splits.split_of(seed) == sp
            assert i * splits.SEED_BLOCK <= seed < (i + 1) * splits.SEED_BLOCK
    assert splits.split_of(splits.SEED_BLOCK - 1) == "train"
    assert splits.split_of(splits.SEED_BLOCK) == "val"
    assert _raises(ValueError, splits.split_of, -1)
    assert _raises(ValueError, splits.split_of, 6 * splits.SEED_BLOCK)
    assert _raises(ValueError, splits.seed_for, "train", splits.SEED_BLOCK)
    assert _raises(KeyError, splits.seed_for, "test", 0)


def test_a_seed_cannot_be_filed_under_another_split():
    seed = splits.seed_for("test_id", 7)
    splits.check_seed("test_id", seed)
    for other in splits.SPLITS:
        if other != "test_id":
            assert _raises(splits.SplitLeakError, splits.check_seed, other, seed)


def test_dr_partitions_are_disjoint():
    a, b = splits.DR_ID, splits.DR_SHIFT
    assert not set(a["object_scale"]) & set(b["object_scale"])
    for key in ("object_mass", "object_friction"):
        (a0, a1), (b0, b1) = a[key], b[key]
        assert a1 < b0 or b1 < a0, f"{key} intervals overlap: {a[key]} vs {b[key]}"


def test_only_test_shift_draws_from_the_shift_partition():
    for sp in splits.SPLITS:
        for k in range(300):
            dr = splits.sample_dr(sp, splits.seed_for(sp, k))
            if sp == "test_shift":
                assert dr["partition"] == "shift" and splits.in_partition(dr, splits.DR_SHIFT)
                assert not splits.in_partition(dr, splits.DR_ID)
            else:
                assert dr["partition"] == "id" and splits.in_partition(dr, splits.DR_ID)
                assert not splits.in_partition(dr, splits.DR_SHIFT)
            assert all(dr[k2] is None for k2 in splits.RESERVED_VISUAL)


def test_dr_is_a_pure_function_of_the_seed_and_streams_are_independent():
    s = splits.seed_for("train", 3)
    assert splits.sample_dr("train", s) == splits.sample_dr("train", s)
    assert splits.sample_dr("train", s) != splits.sample_dr("train", s + 1)
    a = splits.rng_for(s, "dr").random(4)
    b = splits.rng_for(s, "plan").random(4)
    assert not np.allclose(a, b)
    assert _raises(splits.SplitLeakError, splits.sample_dr, "val", s)


def test_compound_split_file_is_an_unapproved_placeholder_of_valid_pairs():
    data = splits.load_compound_split()
    assert data["approved"] is False and data["prereg_version"] == "none"
    assert data["held_out_pairs"]
    for a, b in data["held_out_pairs"]:
        assert a in primitives.VOCAB and b in primitives.VOCAB and a < b


def test_coactive_pairs_ignore_sequencing():
    seq = [("lift",), ("lift",), ("tilt",)]
    assert splits.coactive_pairs(seq) == set()
    assert splits.coactive_pairs([("tilt", "lift")]) == {("lift", "tilt")}


def test_held_out_pair_is_rejected_in_every_non_compound_split():
    leak = [("lift",), ("lift", "tilt"), ()]
    for sp in splits.SPLITS:
        if sp == "test_compound":
            assert splits.check_episode_split(sp, leak, HELD_OUT) == {("lift", "tilt")}
        else:
            assert _raises(splits.SplitLeakError, splits.check_episode_split, sp, leak, HELD_OUT), sp
            # the same primitives SEQUENCED are fine anywhere
            splits.check_episode_split(sp, [("lift",), ("tilt",)], HELD_OUT)


def test_test_compound_needs_a_held_out_pair():
    assert _raises(splits.SplitLeakError, splits.check_episode_split, "test_compound",
                   [("lift", "rotate")], HELD_OUT)   # a PROPOSED training pair (prereg draft T1)
    assert ("lift", "rotate") not in HELD_OUT


def test_families_offered_per_split_respect_the_held_out_pairs():
    for sp in splits.SPLITS:
        fams = generator.families_for(sp, HELD_OUT)
        assert fams, sp
        for f in fams:
            used = generator.family_pairs(f) & set(HELD_OUT)
            assert bool(used) == (sp == "test_compound"), (sp, f)
    # with no held-out pairs there is no test_compound family to draw
    assert generator.families_for("test_compound", frozenset()) == []
    assert _raises(ValueError, generator.episode_specs, "test_compound", 3, frozenset())


def test_episode_specs_are_deterministic_unique_and_never_cross_splits():
    seen = {}
    for sp in splits.SPLITS:
        a = generator.episode_specs(sp, 40, HELD_OUT)
        assert a == generator.episode_specs(sp, 40, HELD_OUT)
        seeds = [e["seed"] for e in a]
        assert len(set(seeds)) == 40
        for s in seeds:
            assert splits.split_of(s) == sp
            assert s not in seen
            seen[s] = sp
        # a second batch continues, never repeats
        b = generator.episode_specs(sp, 10, HELD_OUT, first=40)
        assert not {e["seed"] for e in b} & set(seeds)


# =========================================================================== primitives
def test_vocabulary_and_param_layout_are_frozen():
    assert primitives.VOCAB == ("reach", "grasp", "release", "lift", "transport", "place",
                                "push", "pull", "rotate", "tilt", "press")
    assert primitives.PHASE0 == ("lift", "transport", "tilt", "press", "push")
    assert primitives.PARAM_DIM == 35 and len(primitives.PARAM_NAMES) == 35
    assert primitives.PARAM_OFFSETS["lift"] == 7 and primitives.PARAM_OFFSETS["press"] == 30


def test_tolerances_are_the_plan_4_3_starting_values():
    t = primitives.TOL
    assert (t["lift_height"], t["transport_pos"], t["push_rel"], t["push_lateral"]) == (0.01, 0.03, 0.20, 0.02)
    assert (t["tilt_angle_deg"], t["press_hold_s"], t["reach_pos"], t["reach_angle_deg"]) == (10.0, 0.5, 0.02, 10.0)


def test_params_pack_unpack_roundtrip_and_inactive_slots_are_zero():
    p = {"lift": {"height": 0.12}, "push": {"dir_x": 0.6, "dir_y": 0.8, "distance": 0.1}}
    v = primitives.pack_params(p)
    assert v.shape == (35,)
    assert primitives.unpack_params(v, "lift") == {"height": np.float32(0.12)}
    assert abs(primitives.unpack_params(v, "push")["dir_y"] - 0.8) < 1e-6
    mask = np.ones(35, bool)
    for prim in p:
        mask[primitives.PARAM_OFFSETS[prim]:primitives.PARAM_OFFSETS[prim] + len(primitives.PARAMS[prim])] = False
    assert np.all(v[mask] == 0)
    assert _raises(ValueError, primitives.pack_params, {"lift": {"h": 1.0}})


def test_param_validation_rejects_unscorable_parameters():
    assert _raises(ValueError, primitives.validate_params, "tilt", {"axis_x": 1.0, "axis_y": 1.0, "angle": 0.5})
    assert _raises(ValueError, primitives.validate_params, "press",
                   {"point_x": 0, "point_y": 0, "point_z": 0, "force_min": 10, "force_max": 5})
    assert _raises(ValueError, primitives.validate_params, "lift", {"height": -0.1})
    assert _raises(ValueError, primitives.validate_params, "push", {"dir_x": 1.0, "dir_y": 0.0, "distance": math.nan})


def test_only_phase0_primitives_have_checkers():
    assert _raises(NotImplementedError, primitives.make_checker, "reach", {})
    assert _raises(KeyError, primitives.make_checker, "fly", {})


def test_quaternions_are_xyzw_and_rotvec_roundtrips():
    q = primitives.quat_from_rotvec(np.array([0.0, 0.0, math.pi / 2]))
    assert np.allclose(q, [0, 0, math.sin(math.pi / 4), math.cos(math.pi / 4)])
    assert np.allclose(primitives.quat_apply(q, np.array([1.0, 0, 0])), [0, 1, 0], atol=1e-9)
    rv = np.array([0.3, -0.2, 0.5])
    assert np.allclose(primitives.rotvec_from_quat(primitives.quat_from_rotvec(rv)), rv)


def test_held_needs_closed_fingers_stopped_at_the_object_near_the_tcp():
    assert primitives.held(_state())
    assert not primitives.held(_state(gripper_closed=False))
    assert not primitives.held(_state(gripper_width=0.07))       # still closing through it
    assert not primitives.held(_state(gripper_width=0.002))      # closed on nothing
    assert not primitives.held(_state(obj_pos=np.array([0.5, 0.0, 0.26])))   # 6 cm away


def test_lift_is_height_plus_minus_1cm_from_where_lift_started_while_held():
    c = primitives.make_checker("lift", {"height": 0.10})
    c.start(_state(obj_pos=np.array([0.5, 0.0, 0.024]), ee_pos=np.array([0.5, 0.0, 0.024])))
    for dz, ok in ((0.10, True), (0.109, True), (0.091, True), (0.112, False), (0.088, False)):
        z = 0.024 + dz
        s = _state(obj_pos=np.array([0.5, 0.0, z]), ee_pos=np.array([0.5, 0.0, z]))
        assert c.update(s) is ok, (dz, ok)
    z = 0.124
    assert not c.update(_state(obj_pos=np.array([0.5, 0, z]), ee_pos=np.array([0.5, 0, z]), gripper_closed=False))
    assert _raises(RuntimeError, primitives.make_checker("lift", {"height": 0.1}).update, _state())


def test_transport_is_within_3cm_of_the_target_while_held():
    c = primitives.make_checker("transport", {"target_x": 0.5, "target_y": 0.1, "target_z": 0.2})
    c.start(_state())
    for off, ok in ((0.0, True), (0.029, True), (0.031, False)):
        p = np.array([0.5, 0.1 + off, 0.2])
        assert c.update(_state(obj_pos=p, ee_pos=p)) is ok
    p = np.array([0.5, 0.1, 0.2])
    assert not c.update(_state(obj_pos=p, ee_pos=p, gripper_width=0.0))


def test_tilt_is_angle_plus_minus_10deg_about_the_axis_since_tilt_started():
    c = primitives.make_checker("tilt", {"axis_x": 0.0, "axis_y": 1.0, "angle": math.radians(40)})
    q0 = primitives.quat_from_rotvec(np.array([0.0, 0.0, 0.4]))  # a yawed object
    c.start(_state(obj_quat=q0))
    for deg, ok in ((40, True), (49, True), (31, True), (51.5, False), (28, False)):
        q = primitives.quat_mul(primitives.quat_from_rotvec(np.array([0.0, math.radians(deg), 0.0])), q0)
        assert c.update(_state(obj_quat=q)) is ok, deg
    # 40 deg about the PERPENDICULAR horizontal axis is not a tilt about this one
    q = primitives.quat_mul(primitives.quat_from_rotvec(np.array([math.radians(40), 0.0, 0.0])), q0)
    assert not c.update(_state(obj_quat=q))
    q = primitives.quat_mul(primitives.quat_from_rotvec(np.array([0.0, math.radians(40), 0.0])), q0)
    assert not c.update(_state(obj_quat=q, gripper_closed=False))


def test_push_is_distance_plus_minus_20pct_lateral_under_2cm_and_unheld():
    c = primitives.make_checker("push", {"dir_x": 1.0, "dir_y": 0.0, "distance": 0.10})
    start = np.array([0.45, 0.0, 0.024])
    c.start(_state(obj_pos=start, gripper_width=0.0))
    far_ee = np.array([0.2, 0.0, 0.3])
    for along, lat, ok in ((0.10, 0.0, True), (0.119, 0.0, True), (0.081, 0.019, True),
                           (0.121, 0.0, False), (0.079, 0.0, False), (0.10, 0.021, False)):
        s = _state(obj_pos=start + [along, lat, 0], ee_pos=far_ee, gripper_width=0.0)
        assert c.update(s) is ok, (along, lat)
    held_s = _state(obj_pos=start + [0.1, 0, 0], ee_pos=start + [0.1, 0, 0])
    assert not c.update(held_s)


def test_press_needs_the_band_continuously_for_half_a_second():
    c = primitives.make_checker("press", {"point_x": 0.5, "point_y": 0.0, "point_z": 0.0,
                                          "force_min": 5.0, "force_max": 15.0})
    c.start(_state())
    dt = 0.02
    f = lambda v, t: _state(t=t, contact_force=np.array([0.0, 0.0, v]))  # noqa: E731
    out = [c.update(f(10.0, i * dt)) for i in range(30)]
    assert out.index(True) == 25            # 0.50 s after the first in-band sample
    assert not c.update(f(16.0, 0.62))      # leaves the band: clock resets
    out = [c.update(f(10.0, 0.64 + i * dt)) for i in range(26)]
    assert out[-2] is False and out[-1] is True
    c2 = primitives.make_checker("press", {"point_x": 0, "point_y": 0, "point_z": 0,
                                           "force_min": 5.0, "force_max": 15.0})
    c2.start(_state())
    assert not any(c2.update(f(4.9, i * dt)) for i in range(60))


# =========================================================================== start states
def test_start_state_is_a_pure_function_of_the_seed_with_a_content_id():
    q0 = np.zeros(9)
    s = splits.seed_for("val", 5)
    a = start_states.sample_start_state("val", s, q0)
    b = start_states.sample_start_state("val", s, q0)
    c = start_states.sample_start_state("val", s + 1, q0)
    assert a == b and a.id == b.id and len(a.id) == 16
    assert a.id != c.id
    x, y, z = a.object_pos
    assert start_states.OBJECT_X[0] <= x <= start_states.OBJECT_X[1]
    assert start_states.OBJECT_Y[0] <= y <= start_states.OBJECT_Y[1]
    assert abs(z - (start_states.DEXCUBE_HALF * a.dr["object_scale"] + start_states.SPAWN_CLEARANCE)) < 1e-9
    assert np.abs(np.asarray(a.joint_pos[:7])).max() <= start_states.ARM_JOINT_NOISE
    assert a.joint_pos[7:] == (0.0, 0.0)
    assert _raises(splits.SplitLeakError, start_states.sample_start_state, "train", s, q0)


def test_store_roundtrips_and_detects_an_edited_file():
    st = start_states.sample_start_state("calib", splits.seed_for("calib", 0), np.zeros(9))
    with tempfile.TemporaryDirectory() as d:
        store = start_states.StartStateStore(d)
        sid = store.save(st)
        assert sid == st.id and store.save(st) == sid   # idempotent
        assert store.load(sid) == st
        p = store.path(sid)
        p.write_text(p.read_text().replace('"seed":', '"seed": ', 1).replace(str(st.seed), str(st.seed + 1)))
        assert _raises(RuntimeError, store.load, sid)


def test_restore_check_catches_a_moved_object_and_accepts_q_equals_minus_q():
    st = start_states.sample_start_state("train", 3, np.zeros(9))
    start_states.assert_restored(st, st.joint_pos, st.object_pos, [-v for v in st.object_quat])
    moved = np.asarray(st.object_pos) + [0.002, 0, 0]
    assert _raises(RuntimeError, start_states.assert_restored, st, st.joint_pos, moved, st.object_quat)


def test_paired_arms_from_one_saved_state_produce_identical_episodes():
    st = start_states.sample_start_state("test_id", splits.seed_for("test_id", 2), np.zeros(9))
    with tempfile.TemporaryDirectory() as d:
        store = start_states.StartStateStore(d)
        sid = store.save(st)
        runs = [generator.run_episode(fake_sim.FakeFrankaScene(), store.load(sid), sid, "lift_then_transport",
                                      "displace_transport") for _ in range(2)]
    a, b = runs
    assert a.meta == b.meta
    for k in schema.FEATURES:
        assert np.array_equal(a.data[k], b.data[k], equal_nan=k in schema.NULLABLE), k
    assert np.allclose(a.data["observation.state"][0, 26:29], np.asarray(st.object_pos), atol=0.01)


# =========================================================================== failures
def test_failure_offsets_lie_in_their_window_and_depend_on_the_seed_only():
    for ft in failures.PRIMITIVE_OF:
        lo, hi = failures.WINDOWS[ft]
        offs = []
        for k in range(300):
            sch = failures.schedule_failure(ft, splits.seed_for("train", k))
            assert lo <= sch.offset_s <= hi
            assert sch == failures.schedule_failure(ft, splits.seed_for("train", k))
            offs.append(sch.offset_s)
        assert np.std(offs) > 0.1 * (hi - lo)   # actually random across seeds
        assert failures.PRIMITIVE_OF[ft] in primitives.PHASE0


def test_failure_types_cover_plan_6_5_and_every_family_hook_is_reachable():
    assert set(failures.FAILURE_TYPES[1:]) == {"knock_away", "displace_transport", "slip_tilt", "contact_loss_press"}
    for fam, spec in generator.FAMILIES.items():
        if spec["failure"]:
            prim = failures.PRIMITIVE_OF[spec["failure"]]
            assert any(prim in st for st in spec["stages"]), fam


def test_injector_fires_at_activation_plus_offset_and_latches_the_columns():
    sch = failures.schedule_failure("knock_away", 11)
    inj = failures.FailureInjector(sch, dt=0.02)
    fired = None
    for step in range(200):
        active = ("lift",) if step >= 10 else ()
        ev = inj.due(step, active)
        if ev is not None:
            fired = step
    assert fired == 10 + math.ceil(sch.offset_s / 0.02 - 1e-9)
    assert inj.columns(fired - 1) == (False, 0)
    assert inj.columns(fired) == (True, failures.FAILURE_CODE["knock_away"])
    assert inj.columns(199) == (True, failures.FAILURE_CODE["knock_away"])


def test_a_primitive_that_ends_before_the_offset_misses_its_window_visibly():
    sch = failures.schedule_failure("slip_tilt", 5)
    inj = failures.FailureInjector(sch, dt=0.02)
    for step in range(100):
        assert inj.due(step, ("tilt",) if step < 3 else ("tilt",) if step > 50 else ()) is None
    assert inj.fired_step == -1 and inj.missed


def test_contact_loss_overrides_the_action_for_its_duration_in_schema_units():
    sch = failures.schedule_failure("contact_loss_press", 4)
    assert sch.event.kind == "action_override"
    a = np.asarray(sch.event.action)
    assert a.shape == (7,) and 0 < a[2] <= generator.MAX_STEP_POS and a[6] == 1.0
    inj = failures.FailureInjector(sch, dt=0.02)
    step = 0
    while inj.due(step, ("press",)) is None:
        step += 1
    n = 0
    while inj.override() is not None:
        n += 1
    assert n == sch.event.duration_steps


# =========================================================================== schema
def test_schema_has_every_plan_4_9_column():
    for k in ("active_primitives", "weights", "params", "postcond", "task_done", "failure_injected",
              "failure_type", "conformal_set", "surprise"):
        assert k in schema.FEATURES
    assert schema.FEATURES["observation.state"]["shape"] == (39,) == (len(schema.STATE_NAMES),)
    assert schema.FEATURES["params"]["shape"] == (primitives.PARAM_DIM,)
    for k in ("task_done", "failure_injected", "failure_type", "surprise"):
        assert schema.FEATURES[k]["shape"] == (1,)   # scalar parquet columns
    assert set(schema.META_KEYS) >= {"seed", "start_state_id", "split", "embodiment", "dr", "prereg_version"}


def test_validator_rejects_malformed_episodes():
    good = _run("train", 0, "lift").data
    schema.validate_episode_arrays(good)

    def broken(key, fn):
        d = {k: np.array(v, copy=True) for k, v in good.items()}
        fn(d[key])
        return d

    def set_inactive(a, j=0):
        a[0, j] = 0.5

    cases = [
        broken("active_primitives", lambda a: a.__setitem__((0, 0), 0.5)),
        broken("weights", set_inactive),                                     # weight on inactive reach
        broken("postcond", lambda a: a.__setitem__((0, 0), 1.0)),           # postcond on inactive
        broken("params", lambda a: a.__setitem__((0, 0), 0.3)),             # reach param while inactive
        broken("observation.state", lambda a: a.__setitem__((0, 0), np.nan)),
        broken("task_done", lambda a: (a.__setitem__(-1, False), a.__setitem__(-2, True))),
        broken("failure_type", lambda a: a.__setitem__(0, 2)),
    ]
    for d in cases:
        assert _raises(ValueError, schema.validate_episode_arrays, d)


def test_generated_episode_labels_are_consistent():
    r = _run("train", 3, "lift_then_transport")
    d = r.data
    schema.validate_episode_arrays(d)
    schema.validate_meta(r.meta)
    assert r.meta["task_done"] and d["task_done"][-1]
    assert np.isnan(d["conformal_set"]).all() and np.isnan(d["surprise"]).all()
    sets = schema.active_sets_of(d["active_primitives"])
    first_t = sets.index(("transport",))
    assert set(sets[:first_t]) == {("lift",)}
    # the stage advanced on the step lift's post-condition held
    assert d["postcond"][first_t - 1][primitives.VOCAB.index("lift")] == 1.0
    lift_p = d["params"][0][primitives.PARAM_OFFSETS["lift"]]
    assert abs(lift_p - r.meta["plan"]["stages"][0]["params"]["lift"]["height"]) < 1e-6
    assert r.meta["schema_version"] == SCHEMA_VERSION and r.meta["prereg_version"] == "none"


# =========================================================================== generator (fake)
def test_every_family_completes_on_the_fake_without_failures():
    for i, fam in enumerate(generator.FAMILIES):
        sp = "test_compound" if generator.family_pairs(fam) & set(HELD_OUT) else "train"
        r = _run(sp, i, fam)
        assert r.meta["task_done"], (fam, r.meta["steps"])
        assert r.meta["failure_step"] == -1


def test_failure_episodes_log_the_injection_and_the_expert_recovers_on_the_fake():
    hits = 0
    for k in range(12):
        r = _run("val", k, "lift", "knock_away")
        d, m = r.data, r.meta
        inj = d["failure_injected"]
        if m["failure_step"] >= 0:
            hits += 1
            assert inj.argmax() == m["failure_step"] and inj[m["failure_step"]:].all()
            assert set(d["failure_type"][inj].tolist()) == {failures.FAILURE_CODE["knock_away"]}
            # the injection row already observes the perturbed scene (the hook runs
            # before the row is logged): the object jumped between fs-1 and fs
            fs = m["failure_step"]
            jump = np.linalg.norm(d["observation.state"][fs, 26:28] - d["observation.state"][fs - 1, 26:28])
            assert jump > 0.05, (k, jump)
        else:
            assert not inj.any()
        assert m["task_done"]
    assert hits >= 6


def test_run_episode_refuses_a_failure_its_family_cannot_host():
    assert _raises(ValueError, _run, "train", 0, "push", "slip_tilt")


def test_run_episode_keeps_an_unfinished_episode_as_a_negative():
    r = _run("train", 1, "lift_then_transport", max_steps=20)
    assert r.meta["steps"] == 20 and not r.meta["task_done"] and not r.data["task_done"].any()


def test_recording_scene_keeps_the_states_the_runner_scored_and_changes_nothing():
    seed = splits.seed_for("train", 3)
    st = start_states.sample_start_state("train", seed, np.zeros(9))
    plain = generator.run_episode(fake_sim.FakeFrankaScene(), st, st.id, "lift_then_transport", "displace_transport")
    rec_scene = fake_sim.RecordingScene()
    rec = generator.run_episode(rec_scene, st, st.id, "lift_then_transport", "displace_transport")
    assert rec.meta == plain.meta
    for k in schema.FEATURES:
        assert np.array_equal(rec.data[k], plain.data[k], equal_nan=k in schema.NULLABLE), k
    T = rec.meta["steps"]
    assert len(rec_scene.states) == T + 1
    # row i is observed BEFORE step i: states[i], except on the injection row (re-observed)
    fs = rec.meta["failure_step"]
    assert fs >= 0 and [i for i, _ in rec_scene.failure_states] == [fs]
    for i in range(T):
        seen = rec_scene.failure_states[0][1] if i == fs else rec_scene.states[i]
        assert np.array_equal(rec.data["observation.state"][i], schema.state_vector(seen)), i
    # the knocked-away object is no longer held on the injection row; it was one row earlier
    assert primitives.held(rec_scene.states[fs]) and not primitives.held(rec_scene.failure_states[0][1])
    # a second restore starts a fresh record
    rec_scene.restore(st)
    assert len(rec_scene.states) == 1 and rec_scene.failure_states == []


# =========================================================================== recovery (fake, D30)
N_LOSS = generator.HOLD_LOSS_STEPS
LIFT, TRANSPORT, TILT = (primitives.VOCAB.index(p) for p in ("lift", "transport", "tilt"))
DATA_COLS = [k for k in schema.FEATURES if k not in schema.NULLABLE]


def _legacy_run(adapter, start, family, failure_type=None, max_steps=600, settle_steps=10):
    """The runner as it was before D30 (git 32dae81): labels from the plan stage, the
    stage index only moves forward, transport and tilt regrasp inside their primitive."""
    plan = generator.make_plan(family, start.seed, start)
    schedule = failures.schedule_failure(failure_type, start.seed) if failure_type else None
    injector = failures.FailureInjector(schedule, adapter.dt)
    expert = generator.ScriptedExpert()
    s, _ = adapter.restore(start)
    stage_i, checkers = 0, {}

    def begin(i, state):
        nonlocal checkers
        st = plan.stages[i]
        checkers = {p: primitives.make_checker(p, prm) for p, prm in st.params.items()}
        for c in checkers.values():
            c.start(state)
        expert.start_stage(st, state)

    begin(0, s)
    rows = {k: [] for k in DATA_COLS}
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
    return {k: np.asarray(v) for k, v in rows.items()}, injector.fired_step


class _BlinkScene(fake_sim.RecordingScene):
    """Reports the fingers as closed on nothing on the rows in ``blink`` (so ``held`` is
    false there); the scene itself is untouched and the object stays in the hand."""

    def __init__(self, blink=()):
        super().__init__()
        self.blink = set(blink)

    def step(self, action):
        out = super().step(action)
        if len(self.states) - 1 in self.blink:   # the state row len(states)-1 observes
            out.gripper_width = 0.0
        return out


class _SlipScene(fake_sim.RecordingScene):
    """An object offset moves the object inside the closed fingers; it stays attached.
    After the slip the hand turns ``slow`` times as fast as commanded, so the tilt can
    be made to last longer than the recovery trigger."""

    def __init__(self, slow=1.0):
        super().__init__()
        self.slow = slow

    def step(self, action):
        a = np.array(action, dtype=float)
        if self.failure_states:
            a[3:6] *= self.slow
        return super().step(a)

    def apply_failure(self, event):
        assert self.attached
        self.rel_pos = self.rel_pos + primitives.quat_apply(primitives.quat_conj(self.ee_quat),
                                                            np.asarray(event.delta, dtype=float))
        self.obj_pos = self.ee_pos + primitives.quat_apply(self.ee_quat, self.rel_pos)
        self.failure_states.append((len(self.states) - 1, self.observe()))


class _HoverScene(fake_sim.RecordingScene):
    """A displaced object stays at the height it was lost at (as if it came to rest on
    something) until it is grasped again."""

    hover = False

    def apply_failure(self, event):
        self.hover = True
        super().apply_failure(event)

    def _gripper(self, close):
        super()._gripper(close)
        if self.attached:
            self.hover = False

    def _settle(self):
        if not self.hover:
            super()._settle()


class _TumbleScene(fake_sim.RecordingScene):
    """A dropped object lands on another face: turned a quarter about the world x axis,
    and it stays that way on the table (the plain fake stands it upright again)."""

    tumbled = False

    def restore(self, s):
        self.tumbled = False
        return super().restore(s)

    def apply_failure(self, event):
        super().apply_failure(event)
        self.tumbled = True
        self.obj_quat = primitives.quat_mul(primitives.quat_from_rotvec(np.array([math.pi / 2, 0.0, 0.0])),
                                            self.obj_quat)
        self.failure_states[-1] = (self.failure_states[-1][0], self.observe())

    def _settle(self):
        if not self.tumbled:
            return super()._settle()
        self.obj_pos[2] = start_states.TABLE_Z + self.half


class _ButterScene(fake_sim.RecordingScene):
    """Drops the object once the hand has carried it ``slip_after`` m sideways from where
    it was grasped (a lift is vertical, so only a transport loses it), ``drops`` times
    (None = every time)."""

    def __init__(self, drops=None, slip_after=0.01):
        super().__init__()
        self.drops, self.slip_after, self.grasp_xy = drops, slip_after, None

    def _gripper(self, close):
        was = self.attached
        super()._gripper(close)
        if self.attached and not was:
            self.grasp_xy = self.ee_pos[:2].copy()

    def step(self, action):
        fake_sim.FakeFrankaScene.step(self, action)
        if (self.attached and self.drops != 0
                and float(np.linalg.norm(self.ee_pos[:2] - self.grasp_xy)) > self.slip_after):
            self.drops = None if self.drops is None else self.drops - 1
            self.attached = False
            self._settle()
        self.states.append(self.observe())
        return self.states[-1]


def _run_on(scene, split, k, family, failure=None, **kw):
    seed = splits.seed_for(split, k)
    st = start_states.sample_start_state(split, seed, scene.default_joint_pos)
    return generator.run_episode(scene, st, st.id, family, failure, **kw), st


def _runs_of(sets):
    """The label sequence with repeats collapsed: [("lift",), ("transport",), ...]."""
    return [s for i, s in enumerate(sets) if i == 0 or s != sets[i - 1]]


def _check_recovery_episode(r, scene, prim):
    """What every finished single-recovery episode must satisfy; returns its record."""
    d, m = r.data, r.meta
    schema.validate_episode_arrays(d)
    schema.validate_meta(m)
    schema.validate_recoveries(d, m)
    assert m["recoveries_started"] == m["recoveries_completed"] == 1 and not m["recovery_cap_hit"]
    rec = m["recoveries"][0]
    a, b = rec["start_step"], rec["end_step"]
    act = d["active_primitives"]
    slot = primitives.VOCAB.index(prim)
    assert _runs_of([s for s in schema.active_sets_of(act) if s]) == [("lift",), (prim,), ("lift",), (prim,)]
    assert not (act[:, LIFT] * act[:, slot]).any()                       # never both on one step
    # recovery rows carry lift's labels and nothing else
    assert (act[a:b] == primitives.multi_hot(["lift"])).all()
    assert (d["weights"][a:b] == primitives.weights_vec({"lift": 1.0})).all()
    want = primitives.pack_params({"lift": {"height": rec["height"]}})
    assert (d["params"][a:b] == want).all()
    primitives.validate_params("lift", {"height": rec["height"]})
    # ... and the post-condition of a FRESH lift checker started on the row recovery began
    seen = dict(scene.failure_states).get(a, scene.states[a])
    chk = primitives.make_checker("lift", {"height": rec["height"]})
    chk.start(seen)
    post = [chk.update(scene.states[i + 1]) for i in range(a, b)]
    assert post[-1] and not any(post[:-1])
    assert (d["postcond"][a:b, LIFT] == np.array(post, dtype=np.float32)).all()
    assert d["postcond"][a:b].sum() == 1.0
    # the interrupted primitive comes back with the parameters it had
    assert (d["params"][act[:, slot] == 1.0] == d["params"][a - 1]).all()
    assert primitives.unpack_params(d["params"][b], prim) == primitives.unpack_params(
        primitives.pack_params({prim: m["plan"]["stages"][1]["params"][prim]}), prim)
    assert rec["resume_params"] == m["plan"]["stages"][1]["params"][prim]
    assert rec["resume_obj_quat"] == [float(x) for x in scene.states[b].obj_quat]
    assert (schema.recovery_rows(m) == (np.arange(m["steps"]) >= a) & (np.arange(m["steps"]) < b)).all()
    return rec


def test_recovery_constants_are_the_logged_rule():
    assert generator.HOLD_LOSS_STEPS == 20 and generator.MAX_RECOVERIES == 3
    assert generator.RECOVERY_MIN_HEIGHT == 0.02 > primitives.TOL["lift_height"]
    assert generator.RECOVERABLE == schema.RECOVERABLE == ("transport", "tilt")
    assert SCHEMA_VERSION == "synergy-v0.2" and schema.SCHEMA_VERSIONS == ("synergy-v0.1", "synergy-v0.2")
    st = start_states.sample_start_state("train", 0, np.zeros(9))
    want = {"lift": [None], "push": [None], "press": [None], "lift_then_transport": [None, "transport"],
            "lift_then_tilt": [None, "tilt"], "carry": [None], "lift_and_tilt": [None], "pour": [None, None]}
    for fam in generator.FAMILIES:   # only a single transport / tilt right after a single lift
        plan = generator.make_plan(fam, 0, st)
        assert [generator.recoverable(plan, i) for i in range(len(plan.stages))] == want[fam], fam
    # hand-made plans: the stage right before must be a lift alone (no family has these today)
    one = lambda *names: generator.Stage(params={n: {} for n in names}, weights={})   # noqa: E731
    for names, expect in (((("push",), ("transport",)), [None, None]),
                          ((("lift", "tilt"), ("transport",)), [None, None]),
                          ((("lift",), ("transport",), ("tilt",)), [None, "transport", None]),
                          ((("lift",), ("press",)), [None, None]),
                          ((("transport",), ("lift",), ("tilt",)), [None, None, "tilt"])):
        plan = generator.Plan(family="x", stages=[one(*n) for n in names], instruction="")
        assert [generator.recoverable(plan, i) for i in range(len(names))] == expect, names
    assert _raises(ValueError, _run, "train", 0, "lift", hold_loss_steps=0)
    assert _raises(ValueError, _run, "train", 0, "lift", max_recoveries=-1)


def test_recovery_height_returns_to_the_carry_height_and_is_never_below_the_minimum():
    h, fb = generator.recovery_height(0.30, 0.05)
    assert abs(h - 0.25) < 1e-12 and not fb
    assert generator.recovery_height(0.30, 0.27) == (0.30 - 0.27, False)
    for z in (0.30, 0.2999, 0.285, 0.35, 5.0):         # at, just under, or above the carry height
        h, fb = generator.recovery_height(0.30, z)
        assert h == generator.RECOVERY_MIN_HEIGHT and fb, z
        primitives.validate_params("lift", {"height": h})
    for bad in (float("nan"), float("inf"), -float("inf")):
        assert _raises(ValueError, generator.recovery_height, 0.30, bad)
        assert _raises(ValueError, generator.recovery_height, bad, 0.05)


def test_episodes_without_a_loss_of_hold_are_unchanged_by_recovery():
    compared = lost = 0
    for fam in generator.FAMILIES:
        sp = "test_compound" if generator.family_pairs(fam) & set(HELD_OUT) else "train"
        hook = generator.FAMILIES[fam]["failure"]
        for k in range(4):
            for failure in ([None, hook] if hook else [None]):
                r, st = _run_on(fake_sim.FakeFrankaScene(), sp, k, fam, failure)
                old, fired = _legacy_run(fake_sim.FakeFrankaScene(), st, fam, failure)
                if r.meta["recoveries_started"] or r.meta["hold_loss_ignored"]:
                    lost += 1
                    assert failure in ("displace_transport", "slip_tilt") and fam.startswith("lift_then_")
                    continue
                compared += 1
                assert fired == r.meta["failure_step"]
                for c in DATA_COLS:
                    assert np.array_equal(old[c], r.data[c]), (fam, k, failure, c)
                assert not r.meta["recovery_cap_hit"] and r.meta["recoveries"] == []
    assert compared == 58 and lost == 2, (compared, lost)
    # the same episodes against numbers recorded from the code before the change (git 32dae81)
    pins = {("lift", 0, None): (102, -1, 50.89894943276158), ("lift", 0, "knock_away"): (114, 20, 51.860159849273714),
            ("push", 1, None): (91, -1, 95.15911582897752),
            ("press", 0, "contact_loss_press"): (146, 19, 150.87816419497722),
            ("lift_then_transport", 0, None): (118, -1, 68.12983243708004),
            ("lift_then_transport", 1, "displace_transport"): (119, -1, 72.84363412739913),
            ("lift_then_tilt", 0, None): (114, -1, 68.3159750500854),
            ("lift_then_tilt", 1, "slip_tilt"): (116, -1, 74.37693130544358)}
    for (fam, k, failure), (steps, fs, abs_sum) in pins.items():
        r = _run("train", k, fam, failure)
        assert (r.meta["steps"], r.meta["failure_step"]) == (steps, fs), (fam, k, failure)
        assert abs(float(np.abs(r.data["action"].astype(np.float64)).sum()) - abs_sum) < 1e-6, (fam, k, failure)
        assert r.meta["task_done"] and r.meta["recoveries_started"] == 0


def test_displaced_object_in_transport_is_recovered_under_the_lift_label():
    scene = fake_sim.RecordingScene()
    r, st = _run_on(scene, "train", 3, "lift_then_transport", "displace_transport")
    d, m = r.data, r.meta
    rec = _check_recovery_episode(r, scene, "transport")
    fs = m["failure_step"]
    assert fs >= 0 and m["task_done"] and d["task_done"][-1]
    assert rec["primitive"] == "transport" and rec["stage"] == 1
    # the trigger: the N-th consecutive not-held row after the object was held in the stage
    assert rec["lost_step"] == fs and rec["start_step"] == fs + N_LOSS - 1
    seen = lambda i: dict(scene.failure_states).get(i, scene.states[i])   # noqa: E731
    assert primitives.held(seen(fs - 1)) and not any(primitives.held(seen(i)) for i in range(fs, rec["start_step"] + 1))
    # while it waits for the trigger the transport expert keeps still, fingers closed
    wait = d["action"][fs:rec["start_step"]]
    assert len(wait) == N_LOSS - 1 and (wait[:, :6] == 0).all() and (wait[:, 6] == 1).all()
    # the height brings the object from the table back to the carry height
    # carry height = the height the plan's lift stage was asked to reach
    lift_h = m["plan"]["stages"][0]["params"]["lift"]["height"]
    assert rec["carry_z"] == float(scene.states[0].obj_pos[2]) + lift_h
    assert abs(rec["carry_z"] - m["plan"]["stages"][1]["params"]["transport"]["target_z"]) < 0.005
    assert rec["object_z"] == float(seen(rec["start_step"]).obj_pos[2]) < rec["carry_z"] - 0.05
    assert not rec["fallback"] and rec["height"] == rec["carry_z"] - rec["object_z"] > generator.RECOVERY_MIN_HEIGHT
    back = scene.states[rec["end_step"]]
    assert primitives.held(back) and abs(back.obj_pos[2] - rec["carry_z"]) <= primitives.TOL["lift_height"]
    # the original, absolute target is the one reached
    target = m["plan"]["stages"][1]["params"]["transport"]
    done_row = int(np.argmax(d["task_done"]))
    chk = primitives.make_checker("transport", target)
    chk.start(scene.states[rec["end_step"]])
    assert chk.update(scene.states[done_row + 1]) and d["postcond"][done_row, TRANSPORT] == 1.0
    assert rec["resume_params"] == target


def test_an_object_lost_at_carry_height_gets_the_minimum_recovery_height():
    scene = _HoverScene()
    r, st = _run_on(scene, "train", 3, "lift_then_transport", "displace_transport")
    rec = _check_recovery_episode(r, scene, "transport")
    assert r.meta["failure_step"] >= 0 and r.meta["task_done"]
    lost = scene.failure_states[0][1]
    assert rec["object_z"] == float(lost.obj_pos[2]) == float(scene.states[r.meta["failure_step"]].obj_pos[2])
    assert not primitives.held(lost) and abs(rec["object_z"] - rec["carry_z"]) < 0.01   # lost, not fallen
    assert rec["fallback"] and rec["height"] == generator.RECOVERY_MIN_HEIGHT
    back = scene.states[rec["end_step"]]
    rise = back.obj_pos[2] - rec["object_z"]
    assert primitives.held(back) and abs(rise - generator.RECOVERY_MIN_HEIGHT) <= primitives.TOL["lift_height"]
    assert rise > 0.5 * generator.RECOVERY_MIN_HEIGHT                      # it did rise
    lifted = r.data["params"][rec["start_step"]][primitives.PARAM_OFFSETS["lift"]]
    assert lifted == np.float32(generator.RECOVERY_MIN_HEIGHT) > 0


def test_a_loss_of_hold_shorter_than_the_trigger_starts_no_recovery():
    base, st = _run_on(fake_sim.RecordingScene(), "train", 1, "lift_then_transport")
    first_t = int(np.argmax(base.data["active_primitives"][:, TRANSPORT]))
    row = first_t + 3
    for length in (1, N_LOSS - 1):
        scene = _BlinkScene(range(row, row + length))
        r, _ = _run_on(scene, "train", 1, "lift_then_transport")
        d, m = r.data, r.meta
        schema.validate_meta(m)
        schema.validate_recoveries(d, m)
        assert m["recoveries_started"] == 0 and m["recoveries"] == [] and m["task_done"], length
        assert m["hold_loss_ignored"] == [[row, length]], (length, m["hold_loss_ignored"])
        assert _runs_of([s for s in schema.active_sets_of(d["active_primitives"]) if s]) == [("lift",), ("transport",)]
        t_rows = d["active_primitives"][:, TRANSPORT] == 1.0
        assert (d["action"][t_rows, 6] == 1.0).all()                       # the hand never opened
        assert (d["action"][row:row + length, :6] == 0).all()              # it waited
        assert m["steps"] == base.meta["steps"] + length
    # exactly the trigger length does start one (the object is still in the hand: fallback height)
    scene = _BlinkScene(range(row, row + N_LOSS))
    r, _ = _run_on(scene, "train", 1, "lift_then_transport")
    rec = _check_recovery_episode(r, scene, "transport")
    assert (rec["lost_step"], rec["start_step"]) == (row, row + N_LOSS - 1) and rec["fallback"] and r.meta["task_done"]
    # the trigger is the parameter the metadata records
    scene = _BlinkScene([row])
    r, _ = _run_on(scene, "train", 1, "lift_then_transport", hold_loss_steps=1)
    assert r.meta["recoveries_started"] == 1 and r.meta["recovery_rule"]["hold_loss_steps"] == 1
    assert r.meta["recoveries"][0]["start_step"] == row
    schema.validate_recoveries(r.data, r.meta)


def test_a_slip_in_the_grip_during_tilt_starts_no_recovery():
    # slow = 1: the tilt ends a few rows after the slip. slow = 1/8: it lasts longer than the
    # trigger, so a runner that took the slipped (still held) object for a lost one WOULD start
    # a recovery; without that the test could not fail (t_6c2e7da5).
    longest = 0
    for k, slow in ((3, 1.0), (3, 0.125), (9, 0.125)):
        scene = _SlipScene(slow)
        r, st = _run_on(scene, "train", k, "lift_then_tilt", "slip_tilt")
        d, m = r.data, r.meta
        fs = m["failure_step"]
        assert fs >= 0 and d["active_primitives"][fs, TILT] == 1.0, (k, slow)
        before, after = scene.states[fs], scene.failure_states[0][1]
        slipped = before.obj_pos[2] - after.obj_pos[2]
        assert 0.02 <= slipped <= 0.04 and primitives.held(after), (k, slow)   # it moved, and is still held
        off_centre = float(np.linalg.norm(after.obj_pos - after.ee_pos))
        assert 0.015 < off_centre <= primitives.HELD_TOL, (k, slow, off_centre)
        assert m["task_done"], (k, slow)
        done_row = int(np.argmax(d["task_done"]))
        tilt_rows = int(d["active_primitives"][fs:, TILT].sum())
        assert tilt_rows == done_row - fs + 1
        longest = max(longest, tilt_rows) if slow < 1 else longest
        if slow < 1:
            assert tilt_rows > N_LOSS, (k, slow, tilt_rows)                   # long enough to trigger, if lost
        assert all(primitives.held(s) for s in scene.states[fs + 1:done_row + 2]), (k, slow)
        assert m["recoveries_started"] == 0 and m["recoveries"] == [] and m["hold_loss_ignored"] == [], (k, slow)
        assert not m["recovery_cap_hit"] and not schema.recovery_rows(m).any()
        assert _runs_of([s for s in schema.active_sets_of(d["active_primitives"]) if s]) == [("lift",), ("tilt",)]
        assert d["active_primitives"][fs:done_row + 1, LIFT].sum() == 0
        schema.validate_recoveries(d, m)
    assert longest >= N_LOSS + 10, longest


def test_a_true_drop_in_tilt_resumes_from_a_fresh_reference_with_the_full_angle():
    for scene in (fake_sim.RecordingScene(), _TumbleScene()):
        r, st = _run_on(scene, "train", 3, "lift_then_tilt", "slip_tilt")
        d, m = r.data, r.meta
        rec = _check_recovery_episode(r, scene, "tilt")
        assert m["failure_step"] >= 0 and m["task_done"] and rec["primitive"] == "tilt"
        assert not primitives.held(scene.failure_states[0][1])              # on the fake the slip is a drop
        plan_tilt = m["plan"]["stages"][1]["params"]["tilt"]
        first, b = int(np.argmax(d["active_primitives"][:, TILT])), rec["end_step"]
        done_row = int(np.argmax(d["task_done"]))
        final = scene.states[done_row + 1]
        # documented reference = the object's orientation on the step tilt is active again;
        # documented remaining angle = the whole commanded angle, the parameters unchanged
        fresh = primitives.make_checker("tilt", plan_tilt)
        fresh.start(scene.states[b])
        assert rec["resume_obj_quat"] == [float(x) for x in scene.states[b].obj_quat]
        assert fresh.update(final) and d["postcond"][done_row, TILT] == 1.0
        assert abs(fresh.tilt_angle(final) - plan_tilt["angle"]) <= math.radians(primitives.TOL["tilt_angle_deg"])
        assert abs(fresh.tilt_angle(scene.states[b])) < 1e-9                 # nothing carried over
        # the tilt made before the drop is not counted: the object was already part-way
        old = primitives.make_checker("tilt", plan_tilt)
        old.start(scene.states[first])
        assert old.tilt_angle(scene.states[m["failure_step"]]) > math.radians(5)
        if isinstance(scene, _TumbleScene):   # landed on another face: the old reference no longer fits
            assert abs(old.tilt_angle(final) - fresh.tilt_angle(final)) > math.radians(20)
            assert not old.update(final)


def test_recoveries_are_capped_and_one_more_loss_ends_the_episode():
    for cap, kw in ((generator.MAX_RECOVERIES, {}), (1, {"max_recoveries": 1}), (0, {"max_recoveries": 0})):
        scene = _ButterScene()
        r, _ = _run_on(scene, "train", 1, "lift_then_transport", **kw)
        d, m = r.data, r.meta
        schema.validate_episode_arrays(d)
        schema.validate_meta(m)
        schema.validate_recoveries(d, m)
        assert m["recoveries_started"] == m["recoveries_completed"] == cap and m["recovery_cap_hit"], cap
        assert m["recovery_rule"]["max_recoveries"] == cap
        assert not m["task_done"] and not d["task_done"].any() and m["steps"] < 600
        sets = _runs_of(schema.active_sets_of(d["active_primitives"]))
        assert sets == [("lift",), ("transport",)] * (cap + 1), (cap, sets)
        assert not (d["active_primitives"][:, LIFT] * d["active_primitives"][:, TRANSPORT]).any()
        # the episode stops on the row that would have started one more recovery
        tail = d["action"][-(N_LOSS - 1):]
        assert (d["active_primitives"][-(N_LOSS - 1):, TRANSPORT] == 1).all() and (tail[:, :6] == 0).all()
        assert not primitives.held(scene.states[-1])
        heights = [x["height"] for x in m["recoveries"]]
        assert all(h > 0.05 and not x["fallback"] for h, x in zip(heights, m["recoveries"]))
        assert len({x["carry_z"] for x in m["recoveries"]}) <= 1            # the carry height does not drift
    # fewer losses than the cap: every one is recovered and the task finishes
    scene = _ButterScene(drops=2)
    r, _ = _run_on(scene, "train", 1, "lift_then_transport")
    assert r.meta["recoveries_started"] == r.meta["recoveries_completed"] == 2
    assert r.meta["task_done"] and not r.meta["recovery_cap_hit"]
    schema.validate_meta(r.meta)
    schema.validate_recoveries(r.data, r.meta)


def test_the_failure_fires_once_at_its_seeded_time_and_recovery_is_deterministic():
    for fam, failure, prim in (("lift_then_transport", "displace_transport", TRANSPORT),
                               ("lift_then_tilt", "slip_tilt", TILT)):
        a_scene, b_scene = fake_sim.RecordingScene(), fake_sim.RecordingScene()
        a, st = _run_on(a_scene, "train", 3, fam, failure)
        b = generator.run_episode(b_scene, st, st.id, fam, failure)
        assert a.meta == b.meta and a.meta["recoveries_started"] == 1
        for c in schema.FEATURES:
            assert np.array_equal(a.data[c], b.data[c], equal_nan=c in schema.NULLABLE), (fam, c)
        d, m = a.data, a.meta
        first = int(np.argmax(d["active_primitives"][:, prim]))
        offset = failures.schedule_failure(failure, st.seed).offset_s
        due = first + next(n for n in range(10_000) if n * a_scene.dt >= offset)
        assert m["failure_step"] == due == int(np.argmax(d["failure_injected"]))
        # once: the primitive is active again after the recovery and nothing fires a second time
        assert [i for i, _ in a_scene.failure_states] == [due]
        assert d["active_primitives"][m["recoveries"][0]["end_step"]:, prim].sum() > 0
        assert (np.diff(d["failure_injected"].astype(int)) != 0).sum() == 1
    # a recovery that starts BEFORE the seeded time: the window is gone, nothing is injected later
    base, st = _run_on(fake_sim.RecordingScene(), "train", 3, "lift_then_transport")
    first = int(np.argmax(base.data["active_primitives"][:, TRANSPORT]))
    scene = _BlinkScene(range(first + 1, first + 1 + N_LOSS))
    r, _ = _run_on(scene, "train", 3, "lift_then_transport", "displace_transport")
    assert r.meta["recoveries_started"] == 1 and r.meta["recoveries"][0]["start_step"] == first + N_LOSS
    assert r.meta["failure_step"] == -1 and not r.data["failure_injected"].any() and scene.failure_states == []
    assert r.meta["task_done"]


def test_recovery_metadata_is_validated_against_the_labels():
    scene = fake_sim.RecordingScene()
    r, _ = _run_on(scene, "train", 3, "lift_then_transport", "displace_transport")
    d, m = r.data, r.meta
    rec = m["recoveries"][0]
    a, b = rec["start_step"], rec["end_step"]

    def data_with(key, row, value):
        out = {k: v.copy() for k, v in d.items()}
        out[key][row] = value
        return out

    def meta_with(**kw):
        return dict(json.loads(json.dumps(m)), **kw)

    def rec_with(**kw):
        return meta_with(recoveries=[dict(rec, **kw)])

    schema.validate_recoveries(d, m)
    both = primitives.multi_hot(["lift", "transport"])
    bad_data = [
        data_with("active_primitives", a, primitives.multi_hot(["transport"])),   # recovery row still "transport"
        data_with("active_primitives", a + 1, both),                               # co-active
        data_with("active_primitives", b, primitives.multi_hot(["lift"])),         # resume row not transport
        data_with("params", a + 2, primitives.pack_params({"lift": {"height": rec["height"] + 0.01}})),
        data_with("postcond", b - 1, np.zeros(schema.NV, dtype=np.float32)),       # ended without the post-condition
        data_with("weights", a, primitives.weights_vec({"lift": 0.5})),
        data_with("params", b, primitives.pack_params({"transport": {"target_x": 0.5, "target_y": 0.0, "target_z": 0.3}})),
    ]
    for i, bad in enumerate(bad_data):
        assert _raises(ValueError, schema.validate_recoveries, bad, m), i
    for i, bad in enumerate((rec_with(start_step=a + 1), rec_with(end_step=b + 1), rec_with(lost_step=rec["lost_step"] - 1),
                             rec_with(primitive="tilt"))):
        assert _raises(ValueError, schema.validate_recoveries, d, bad), i
    bad_meta = [
        meta_with(recoveries_started=2), meta_with(recoveries_completed=0), meta_with(recovery_cap_hit=True),
        meta_with(recovery_rule=dict(m["recovery_rule"], max_recoveries=0)),
        meta_with(recovery_rule={"hold_loss_steps": 5}),
        rec_with(height=0.0), rec_with(height=-0.1), rec_with(height=float("nan")), rec_with(fallback=True),
        rec_with(height=rec["height"] + 0.01), rec_with(primitive="push"), rec_with(end_step=-1),
        meta_with(recoveries=[{k: v for k, v in rec.items() if k != "carry_z"}]),
    ]
    for i, bad in enumerate(bad_meta):
        assert _raises(ValueError, schema.validate_meta, bad), i
    schema.validate_meta(meta_with())


def test_readers_accept_both_schema_versions_and_name_the_stale_episodes():
    for fam in ("lift", "push", "press", "lift_then_transport", "lift_then_tilt"):
        r = _run("train", 2, fam)
        new = r.meta
        old = {k: v for k, v in new.items() if k in schema.META_KEYS_V01}
        old["schema_version"] = "synergy-v0.1"
        assert set(old) == set(schema.META_KEYS_V01) and set(new) == set(schema.META_KEYS)
        schema.validate_meta(new)
        schema.validate_meta(old)                                  # a v0.1 episode has no recovery keys
        schema.validate_recoveries(r.data, old)                    # and nothing to check them against
        assert not schema.recovery_rows(old).any() and len(schema.recovery_rows(old)) == r.meta["steps"]
        assert schema.stale_recovery_labels(old) == fam.startswith("lift_then_"), fam
        assert not schema.stale_recovery_labels(new)
        assert _raises(ValueError, schema.validate_meta, {k: v for k, v in old.items() if k != "plan"})
        assert _raises(ValueError, schema.validate_meta, {k: v for k, v in new.items() if k != "recoveries"})
        assert _raises(ValueError, schema.validate_meta, dict(new, schema_version="synergy-v0.3"))
        assert _raises(ValueError, schema.validate_meta, dict(old, schema_version=None))
    # co-active stages are not relabelled, so their v0.1 episodes are not stale
    for fam in ("carry", "lift_and_tilt", "pour"):
        r = _run("test_compound", 0, fam)
        old = dict({k: v for k, v in r.meta.items() if k in schema.META_KEYS_V01}, schema_version="synergy-v0.1")
        assert not schema.stale_recovery_labels(old), fam


# =========================================================================== writer (pyarrow)
def _write(root, split, n, held=HELD_OUT, prereg="none"):
    w = schema.SynergyWriter(root, split=split, fps=50, held_out_pairs=held, prereg_version=prereg)
    for spec in generator.episode_specs(split, n, held):
        sc = fake_sim.FakeFrankaScene()
        st = start_states.sample_start_state(split, spec["seed"], sc.default_joint_pos)
        r = generator.run_episode(sc, st, st.id, spec["family"], spec["failure_type"], max_steps=300)
        w.add_synergy_episode(r.data, r.meta, r.task)
    return w


def test_writer_roundtrips_a_lerobot_v3_dataset_per_split():
    _need_pyarrow()
    with tempfile.TemporaryDirectory() as d:
        for sp in splits.SPLITS:
            root = Path(d) / sp
            w = _write(root, sp, 3)
            info = w.finalize()
            assert info["codebase_version"] == "v3.0" and info["splits"] == {sp: "0:3"}
            summ = schema.validate_dataset(root)
            assert summ["split"] == sp and summ["episodes"] == 3
            assert all(splits.split_of(s) == sp for s in summ["seeds"])
            disk = json.loads((root / "meta" / "info.json").read_text())
            assert disk["synergy"]["split"] == sp and disk["synergy"]["quat_order"] == "xyzw"
            for k in schema.EXTRA_COLUMNS:
                assert k in disk["features"]
            lines = (root / "meta" / "synergy_episodes.jsonl").read_text().splitlines()
            assert [json.loads(x)["split"] for x in lines] == [sp] * 3
            import pyarrow.parquet as pq
            t = pq.read_table(root / "data/chunk-000/file-000.parquet")
            types = {k: str(t.schema.field(k).type) for k in ("task_done", "failure_type", "surprise",
                                                                    "active_primitives")}
            assert types["task_done"] == "bool" and types["failure_type"] == "int64", types
            assert types["surprise"] == "float", types                       # scalar column
            assert types["active_primitives"].startswith("list<") and "float" in types["active_primitives"], types


def test_writer_refuses_leaks_wrong_split_wrong_seed_and_duplicates():
    _need_pyarrow()
    with tempfile.TemporaryDirectory() as d:
        w = schema.SynergyWriter(Path(d) / "train", split="train", fps=50, held_out_pairs=HELD_OUT)
        ok = _run("train", 0, "lift")
        w.add_synergy_episode(ok.data, ok.meta, ok.task)
        assert _raises(ValueError, w.add_synergy_episode, ok.data, ok.meta, ok.task)        # same seed
        val = _run("val", 0, "lift")
        assert _raises(splits.SplitLeakError, w.add_synergy_episode, val.data, val.meta, val.task)
        forged = dict(_run("train", 1, "lift").meta, seed=splits.seed_for("test_id", 1))
        assert _raises(splits.SplitLeakError, w.add_synergy_episode, ok.data, forged, ok.task)
        # a held-out compound episode relabelled as train is caught by the pair rule
        leak = _run("test_compound", 0, "lift_and_tilt")
        leak_meta = dict(leak.meta, split="train", seed=splits.seed_for("train", 99))
        assert _raises(splits.SplitLeakError, w.add_synergy_episode, leak.data, leak_meta, leak.task)
        assert len(w.metas) == 1


def test_validate_dataset_catches_a_tampered_split():
    _need_pyarrow()
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "val"
        _write(root, "val", 2).finalize()
        info_p = root / "meta" / "info.json"
        info = json.loads(info_p.read_text())
        info["splits"] = {"train": "0:2"}
        info_p.write_text(json.dumps(info))
        assert _raises(splits.SplitLeakError, schema.validate_dataset, root)
        info["splits"] = {"train": "0:1", "val": "1:2"}
        info_p.write_text(json.dumps(info))
        assert _raises(splits.SplitLeakError, schema.validate_dataset, root)


def test_validate_dataset_reads_both_schema_versions_and_counts_recoveries():
    _need_pyarrow()
    import pyarrow.parquet as pq

    cases = [(0, "lift", "knock_away"), (5, "lift_then_transport", "displace_transport"),
             (3, "lift_then_tilt", "slip_tilt"), (1, "lift_then_transport", None)]
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "train"
        w = schema.SynergyWriter(root, split="train", fps=50, held_out_pairs=HELD_OUT)
        runs = [_run("train", k, fam, failure) for k, fam, failure in cases]
        for r in runs:
            w.add_synergy_episode(r.data, r.meta, r.task)
        # the writer writes the current version only, and checks the labels against the records
        old_meta = dict({k: v for k, v in runs[0].meta.items() if k in schema.META_KEYS_V01},
                        schema_version="synergy-v0.1", seed=splits.seed_for("train", 50))
        assert _raises(ValueError, w.add_synergy_episode, runs[0].data, old_meta, runs[0].task)
        forged = dict(runs[1].meta, seed=splits.seed_for("train", 51))
        bad = {k: v.copy() for k, v in runs[1].data.items()}
        bad["active_primitives"][forged["recoveries"][0]["start_step"]] = primitives.multi_hot(["transport"])
        assert _raises(ValueError, w.add_synergy_episode, bad, forged, runs[1].task)
        w.finalize()
        started = sum(r.meta["recoveries_started"] for r in runs)
        assert started == 2 and runs[1].meta["recoveries_started"] == runs[2].meta["recoveries_started"] == 1
        summ = schema.validate_dataset(root)
        assert summ["schema_version"] == SCHEMA_VERSION == "synergy-v0.2" and summ["episodes"] == 4
        assert summ["recoveries"] == {"started": 2, "completed": 2, "cap_hit": 0, "stale_label_episodes": 0}
        ep_path = root / "meta/episodes/chunk-000/file-000.parquet"
        table = pq.read_table(ep_path)
        for k in schema.RECOVERY_META_KEYS:
            assert f"synergy/{k}" in table.column_names, k
        rows = table.to_pylist()
        back = schema.decode_meta(rows[1])
        assert back == json.loads(json.dumps(runs[1].meta))                   # the records survive the disk
        lines = [json.loads(x) for x in (root / "meta" / "synergy_episodes.jsonl").read_text().splitlines()]
        assert lines[1]["recoveries"] == back["recoveries"] and lines[1]["schema_version"] == SCHEMA_VERSION
        # a tampered record is caught from disk
        import pyarrow as pa
        broken = [dict(r) for r in rows]
        recs = json.loads(broken[1]["synergy/recoveries"])
        recs[0]["start_step"] += 2
        broken[1]["synergy/recoveries"] = json.dumps(recs)
        pq.write_table(pa.Table.from_pylist(broken, schema=table.schema), ep_path)
        assert _raises(ValueError, schema.validate_dataset, root)

        # --- the same on-disk layout as a synergy-v0.1 dataset: no recovery columns at all
        old_root = Path(d) / "old"
        w = schema.SynergyWriter(old_root, split="train", fps=50, held_out_pairs=HELD_OUT)
        for k, fam in ((0, "lift"), (1, "push"), (3, "lift_then_transport"), (4, "lift_then_tilt")):
            r = _run("train", k, fam)
            w.add_synergy_episode(r.data, r.meta, r.task)
        w.finalize()
        ep_path = old_root / "meta/episodes/chunk-000/file-000.parquet"
        table = pq.read_table(ep_path)
        old = table.drop_columns([f"synergy/{k}" for k in schema.RECOVERY_META_KEYS])
        i = old.column_names.index("synergy/schema_version")
        old = old.set_column(i, "synergy/schema_version", pa.array(["synergy-v0.1"] * old.num_rows))
        pq.write_table(old, ep_path)
        info_p = old_root / "meta" / "info.json"
        info = json.loads(info_p.read_text())
        assert info["synergy"]["schema_version"] == SCHEMA_VERSION
        assert _raises(ValueError, schema.validate_dataset, old_root)         # episodes and info.json disagree
        info["synergy"]["schema_version"] = "synergy-v0.1"
        info_p.write_text(json.dumps(info))
        summ = schema.validate_dataset(old_root)
        assert summ["schema_version"] == "synergy-v0.1" and summ["episodes"] == 4
        assert summ["recoveries"] == {"started": 0, "completed": 0, "cap_hit": 0, "stale_label_episodes": 2}
        metas = [schema.decode_meta(r) for r in pq.read_table(ep_path).to_pylist()]
        assert [schema.stale_recovery_labels(m) for m in metas] == [False, False, True, True]
        assert all(set(m) == set(schema.META_KEYS_V01) for m in metas)
        info["synergy"]["schema_version"] = "synergy-v0.3"
        info_p.write_text(json.dumps(info))
        assert _raises(ValueError, schema.validate_dataset, old_root)


# =========================================================================== wrapper (host)
def test_wrapper_dry_run_mounts_the_tree_and_the_nas_and_validates_args():
    import subprocess

    script = HERE.parent / "scripts" / "synergy.sh"
    if not script.exists():
        raise Skip("scripts/ not mounted here (host-only case)")
    env = {"PATH": "/usr/bin:/bin", "HOME": "/tmp", "NAS_DATASETS": "/tmp/nas-ds"}
    r = subprocess.run(["bash", str(script), "gen", "--split", "calib", "--episodes", "3",
                        "--name", "p0sample", "--dry-run"], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    out = r.stdout
    for frag in ("/opt/brainstack-tree/synergy/generate.py", "--headless", "--split calib",
                 "--episodes 3", "/tmp/nas-ds:/data", "synergy:/opt/brainstack-tree/synergy:ro",
                 "isaac:/opt/brainstack-tree/isaac:ro", "--prereg none", "--git-commit",
                 "isaaclab:/opt/brainstack-tree/isaaclab:ro", "synergy_franka_p0sample_calib"):
        assert frag in out, (frag, out)
    assert "--ik-term" not in out   # the default (corrected) is generate.py's, not the wrapper's
    assert "--hold-loss-steps" not in out   # likewise the recovery trigger (generator.HOLD_LOSS_STEPS)
    r = subprocess.run(["bash", str(script), "gen", "--split", "train", "--hold-loss-steps", "50", "--dry-run"],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0 and "--hold-loss-steps 50" in r.stdout, (r.stdout, r.stderr)
    r = subprocess.run(["bash", str(script), "gen", "--split", "val", "--ik-term", "stock", "--dry-run"],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0 and "--ik-term stock" in r.stdout, (r.stdout, r.stderr)
    r = subprocess.run(["bash", str(script), "gen", "--split", "val", "--ik-term", "other", "--dry-run"],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 2, (r.stdout, r.stderr)
    for bad in (["--split", "test"], ["--split", "train", "--name", "a/b"], ["--split", "train", "--bogus"]):
        r = subprocess.run(["bash", str(script), "gen", *bad, "--dry-run"], capture_output=True, text=True, env=env)
        assert r.returncode == 2, (bad, r.stdout, r.stderr)


def test_gen_tracker_logs_recovery_counts_and_refuses_what_must_not_be_logged():
    import importlib.util

    path = HERE.parent / "scripts" / "synergy_gen_track.py"
    if not path.exists():
        raise Skip("scripts/ not mounted here (host-only case)")
    spec = importlib.util.spec_from_file_location("synergy_gen_track", path)
    trk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trk)

    def summary(split, picks, commit="0123456789ab"):
        eps = []
        for k, fam, failure in picks:
            m = _run(split, k, fam, failure).meta
            eps.append({"seed": m["seed"], "family": fam, "failure_type": m["failure_type"],
                        "failure_step": m["failure_step"], "task_done": m["task_done"], "steps": m["steps"],
                        "recoveries_started": m["recoveries_started"],
                        "recoveries_completed": m["recoveries_completed"],
                        "recovery_cap_hit": m["recovery_cap_hit"], "recoveries": m["recoveries"],
                        "hold_loss_ignored": m["hold_loss_ignored"]})
        return {"split": split, "git_commit": commit, "prereg": "none", "episodes": eps, "skipped": [],
                "episodes_written": len(eps), "task_done": sum(e["task_done"] for e in eps), "frames": 1,
                "failures_scheduled": sum(e["failure_type"] != "none" for e in eps),
                "failures_injected": sum(e["failure_step"] >= 0 for e in eps),
                "recoveries_started": sum(e["recoveries_started"] for e in eps),
                "recoveries_completed": sum(e["recoveries_completed"] for e in eps),
                "recovery_cap_hits": 0, "episodes_with_recovery": sum(e["recoveries_started"] > 0 for e in eps),
                "episodes_with_recovery_done": sum(e["recoveries_started"] > 0 and e["task_done"] for e in eps),
                "hold_loss_ignored_lengths": [], "wall_s": 12.5, "ik_term": "corrected",
                "schema_version": SCHEMA_VERSION, "object_instance_scale": 0.8,
                "recovery_rule": {"hold_loss_steps": 5, "max_recoveries": 3, "min_height": 0.02}}

    picks = [(0, "lift", "knock_away"), (3, "lift_then_transport", "displace_transport"),
             (1, "lift_then_transport", "displace_transport"), (4, "lift_then_tilt", None)]
    s = summary("train", picks)
    trk.check(s, "train")
    argv = trk.track_argv(s, "logs/x.json", "d30", wall_s=90.0, task_id="t_x")
    pairs = lambda flag: dict(argv[i + 1].split("=", 1) for i, a in enumerate(argv) if a == flag)   # noqa: E731
    tags, metrics, params = pairs("--tag"), pairs("--metric"), pairs("--param")
    assert argv[argv.index("--experiment") + 1] == "synergy/w1/franka-generator"
    assert tags == {"git_commit": "0123456789ab", "seed": "0..4", "split": "train", "prereg": "none",
                    "embodiment": "franka", "device": "rtx5090", "expert": "scripted", "ik_term": "corrected",
                    "schema_version": "synergy-v0.2", "dataset_name": "d30", "task_id": "t_x"}
    assert (metrics["failures_scheduled"], metrics["failures_injected"], metrics["failures_not_injected"]) == ("3", "2", "1")
    assert (metrics["recoveries_started"], metrics["recoveries_completed"], metrics["recovery_cap_hits"]) == ("1", "1", "0")
    assert (metrics["task_done"], metrics["episodes_not_done"], metrics["episodes_written"]) == ("4", "0", "4")
    assert (metrics["n_lift_then_transport"], metrics["recoveries_started_lift_then_transport"]) == ("2", "1")
    assert metrics["gpu_hours"] == "0.025" and params["recovery_hold_loss_steps"] == "5"
    assert argv[-2:] == ["--artifact", "logs/x.json"]
    # refusals
    assert _raises(trk.LogError, trk.check, s, "val")
    assert _raises(trk.LogError, trk.check, dict(s, split="calib"), "calib")
    assert _raises(trk.LogError, trk.check, dict(s, split="test_id"), "test_id")
    for commit in ("0123456789ab-dirty", "unknown"):
        assert _raises(trk.LogError, trk.check, dict(s, git_commit=commit), "train")
    assert _raises(trk.LogError, trk.check, dict(s, prereg="v1"), "train")
    assert _raises(trk.LogError, trk.check, dict(s, recoveries_started=2), "train")
    assert _raises(trk.LogError, trk.check, dict(s, task_done=3), "train")
    assert _raises(trk.LogError, trk.check, {k: v for k, v in s.items() if k != "recoveries_started"}, "train")
    assert _raises(trk.LogError, trk.check, dict(summary("val", picks[:1]), split="train"), "train")   # val seeds
    import contextlib
    import io

    with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as out, \
            contextlib.redirect_stderr(io.StringIO()):
        assert trk.main(["--split", "train", "--name", "nope", "--store", d, "--print"]) == 2    # no summary
        p = trk.summary_path(d, "d30", "val")
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps(summary("val", picks[:2])))
        assert trk.main(["--split", "val", "--name", "d30", "--store", d, "--print"]) == 0
        assert json.loads(out.getvalue())[-1] == "logs/synergy_gen_d30_val.json"
        assert trk.main(["--split", "train", "--name", "d30", "--store", d, "--print"]) == 2


def test_wrapper_refuses_every_test_split_while_the_prereg_is_a_draft():
    """D11: no data on test_* before PREREGISTRATION.md is approved — refused even in a
    dry run, even with a non-none --prereg, while the file still carries the draft header."""
    import subprocess

    script = HERE.parent / "scripts" / "synergy.sh"
    if not script.exists():
        raise Skip("scripts/ not mounted here (host-only case)")
    env = {"PATH": "/usr/bin:/bin", "HOME": "/tmp", "NAS_DATASETS": "/tmp/nas-ds"}
    with tempfile.TemporaryDirectory() as d:
        draft = Path(d) / "PREREG_draft.md"
        draft.write_text("> **DRAFT - not approved (DECISIONS.md D7).**\n")
        approved = Path(d) / "PREREG_ok.md"
        approved.write_text("> Approved by Alaa on 2026-12-01.\n")
        for sp in sorted(splits.TEST_SPLITS):
            for prereg, f in (("none", approved), ("prereg-v1-draft", approved), ("prereg-v1", draft)):
                r = subprocess.run(["bash", str(script), "gen", "--split", sp, "--prereg", prereg, "--dry-run"],
                                   capture_output=True, text=True, env={**env, "SYNERGY_PREREG_FILE": str(f)})
                assert r.returncode == 2 and "refusing" in r.stderr, (sp, prereg, f.name, r.stdout, r.stderr)
                assert "docker" not in r.stdout
            # the mechanism opens only with an approved file AND an approved version
            r = subprocess.run(["bash", str(script), "gen", "--split", sp, "--prereg", "prereg-v1", "--dry-run"],
                               capture_output=True, text=True, env={**env, "SYNERGY_PREREG_FILE": str(approved)})
            assert r.returncode == 0, (sp, r.stderr)
        for sp in sorted(splits.NON_TEST_SPLITS):
            r = subprocess.run(["bash", str(script), "gen", "--split", sp, "--dry-run"],
                               capture_output=True, text=True, env={**env, "SYNERGY_PREREG_FILE": str(draft)})
            assert r.returncode == 0, (sp, r.stderr)


def test_the_repo_prereg_is_still_a_draft_so_test_splits_are_refused_today():
    prereg = HERE.parent / "PREREGISTRATION.md"
    if not prereg.exists():
        raise Skip("PREREGISTRATION.md not mounted here (host-only case)")
    if "DRAFT - not approved" not in prereg.read_text():
        raise Skip("PREREGISTRATION.md is approved: the D11 refusal no longer applies")
    import subprocess

    r = subprocess.run(["bash", str(HERE.parent / "scripts" / "synergy.sh"), "gen", "--split", "test_id",
                        "--dry-run"], capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin", "HOME": "/tmp", "NAS_DATASETS": "/tmp/nas-ds"})
    assert r.returncode == 2 and "refusing" in r.stderr, (r.stdout, r.stderr)


def test_generation_guard_refuses_test_splits_without_an_approved_prereg():
    for sp in splits.TEST_SPLITS:
        for prereg in ("none", "", "prereg-v1-draft", "DRAFT"):
            assert _raises(splits.SplitLeakError, splits.check_generation_allowed, sp, prereg), (sp, prereg)
        splits.check_generation_allowed(sp, "prereg-v1")
    for sp in splits.NON_TEST_SPLITS:
        splits.check_generation_allowed(sp, "none")
    assert _raises(KeyError, splits.check_generation_allowed, "test", "prereg-v1")


def test_generate_entry_point_checks_the_guard_before_kit_boots():
    """generate.main must call check_generation_allowed before launch_simulation."""
    src = (HERE / "generate.py").read_text()
    main_src = src[src.index("def main()"):src.index("def _run(")]
    assert "check_generation_allowed(args.split, args.prereg)" in main_src
    assert main_src.index("check_generation_allowed") < main_src.index("launch_simulation(")


def test_franka_adapter_selects_the_corrected_ik_term_by_default():
    """D29: the generator's Franka adapter uses the corrected IK term unless told otherwise.
    Host half: constants, the refusal, and generate.py's wiring (the Isaac Lab half, the real
    scene config, is isaaclab/test_ik_offline.py::AdapterTermTest)."""
    from synergy import franka_adapter as fa

    assert fa.DEFAULT_IK_TERM == "corrected" and sorted(fa.IK_TERMS) == ["corrected", "stock"]
    assert fa.IK_TERMS["corrected"] == ("ik_actions:TcpDifferentialIKAction",
                                        "ik_actions.TcpDifferentialIKAction")
    assert fa.IK_TERMS["stock"][0] is None      # the stock scene's own term is left in place

    class _Cfg:
        pass

    assert _raises(ValueError, fa.select_ik_term, _Cfg(), "pinv")
    cfg = _Cfg()
    fa.select_ik_term(cfg, "stock")
    assert not hasattr(cfg, "actions")          # stock = nothing touched
    src = (HERE / "generate.py").read_text()
    assert 'p.add_argument("--ik-term", default="corrected", choices=("corrected", "stock")' in src
    assert "ik_term=args.ik_term)" in src[src.index("franka_adapter.configure("):][:200]
    assert "FrankaLiftAdapter(env, scale, ik_term=args.ik_term)" in src
    assert '"ik_term": adapter.ik_term, "ik_term_class": adapter.ik_term_class' in src


# =========================================================================== hygiene
def test_pure_modules_never_import_isaac():
    banned = ("isaacsim", "isaaclab", "isaaclab_tasks", "omni", "carb", "pxr", "torch", "warp")
    for name in ("__init__.py", "primitives.py", "splits.py", "start_states.py", "failures.py",
                 "schema.py", "generator.py", "fake_sim.py", "test_synergy_offline.py"):
        tree = ast.parse((HERE / name).read_text())
        for node in ast.walk(tree):
            mods = ([a.name for a in node.names] if isinstance(node, ast.Import)
                    else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            for mod in mods:
                assert mod.split(".")[0] not in banned, f"{name} imports {mod}"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = skipped = 0
    for fn in tests:
        try:
            fn()
        except Skip as exc:
            skipped += 1
            print(f"  skip  {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  FAIL  {fn.__name__}: {type(exc).__name__}: {exc}")
        else:
            print(f"  ok    {fn.__name__}")
    print(f"\nsynergy offline: {failed} failed, {len(tests) - failed - skipped} passed, {skipped} skipped")
    sys.exit(1 if failed else 0)
