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
    r = subprocess.run(["bash", str(script), "gen", "--split", "val", "--ik-term", "stock", "--dry-run"],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0 and "--ik-term stock" in r.stdout, (r.stdout, r.stderr)
    r = subprocess.run(["bash", str(script), "gen", "--split", "val", "--ik-term", "other", "--dry-run"],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 2, (r.stdout, r.stderr)
    for bad in (["--split", "test"], ["--split", "train", "--name", "a/b"], ["--split", "train", "--bogus"]):
        r = subprocess.run(["bash", str(script), "gen", *bad, "--dry-run"], capture_output=True, text=True, env=env)
        assert r.returncode == 2, (bad, r.stdout, r.stderr)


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
