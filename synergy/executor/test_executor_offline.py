#!/usr/bin/env python3
"""Offline tests for synergy/executor/ (CPU only, no GPU job, no simulator).

    python3 synergy/executor/test_executor_offline.py [--require-torch]

The torch cases run in the Isaac Lab image on the tree (``make synergy.test``); on a host
without torch they are reported as skipped and only the torch-free cases run
(``--require-torch`` turns a missing torch into a failure). The toy is
``synergy/executor/toy.py``: a 2-D point mass, two scripted primitives on orthogonal axes.
Its numbers show that the code does what PLAN.md §4.5 defines; they are not results.

Stated tolerances (the toy's targets span [-1, 1], a full chunk moves 16 * 0.02 = 0.32):
    single primitive, closed loop   final error on its own axis <= REACH_TOL, drift on the
                                    other axis <= REACH_TOL
    F1, w = (1/2, 1/2)              F1_BAND of a full chunk on each axis
    F2, w = (1, 1), idle null       F2_BAND of a full chunk on each axis, and RATIO_BAND x F1
    F3, w = (1, 1)                  within F3_TOL of a full chunk on each axis (the analytic sum)
"""

from __future__ import annotations

import ast
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from synergy import contract, primitives  # noqa: E402
from synergy import toy_executor as te  # noqa: E402
from synergy.executor import CKPT_ENV, track  # noqa: E402

try:
    import torch
except ModuleNotFoundError:
    torch = None
if torch is not None:
    from synergy.executor import dagger, fusion, model, sample, toy

REACH_TOL = 0.03
F1_BAND = (0.42, 0.58)
F2_BAND = (0.88, 1.12)
RATIO_BAND = (1.7, 2.3)
F3_TOL = 0.05
TRAIN = dict(iterations=4, n_envs=256, train_steps=2000, batch_size=512, seed=0)
_NETS: dict = {}


def _raises(exc, fn, *a, **kw) -> bool:
    try:
        fn(*a, **kw)
    except exc:
        return True
    return False


def _trained(null_target: str):
    """The toy executor distilled by DAgger, once per null target."""
    if null_target not in _NETS:
        torch.manual_seed(0)
        net = model.ExecutorNet(toy.config(null_target=null_target))
        env = toy.PointMass()
        res = dagger.run_dagger(
            net, toy.teacher, env.reset, env.step, env.sample_task, dagger.DaggerConfig(**TRAIN)
        )
        _NETS[null_target] = (net, res)
    return _NETS[null_target]


def _fused_fraction(net, op, w, targets=(0.9, 0.9), seed=1):
    """Displacement of one fused chunk from the origin, per axis, as a fraction of what a
    teacher moves on its own axis in one chunk (signed towards the target)."""
    th = torch.stack([toy.theta_for("move_x", targets[0]), toy.theta_for("move_y", targets[1])])
    g = torch.Generator().manual_seed(seed)
    out = fusion.fuse(net, op, torch.zeros(32, 2), toy.PRIMITIVES, th, w, generator=g)
    sign = torch.tensor([1.0 if t > 0 else -1.0 for t in targets])
    return (out.action.sum(1).mean(0) * sign / (net.cfg.horizon * toy.STEP)).tolist()


# =========================================================================== no torch needed
def test_package_imports_without_torch_and_reports_not_ready_until_a_checkpoint_exists():
    old = os.environ.pop(CKPT_ENV, None)
    try:
        result, msg = contract.load_real("executor")
    finally:
        if old is not None:
            os.environ[CKPT_ENV] = old
    assert result is None and msg.startswith("SKIP real executor"), msg
    assert "synergy.executor" in msg and CKPT_ENV in msg


def test_tracked_run_names_the_w3_experiment_and_refuses_test_splits():
    params = {
        "executor.p_drop": 0.15,
        "executor.euler_steps": 8,
        "executor.hidden": 256,
        "executor.depth": 3,
    }
    argv = track.track_argv(
        "toy-distill",
        "run0",
        params,
        {"loss": 0.1},
        git_commit="abc",
        split="none",
        seed=0,
        task_id="t_x",
    )
    assert argv[argv.index("--experiment") + 1] == "synergy/w3/toy-distill"
    for tag in (
        "git_commit=abc",
        "split=none",
        "seed=0",
        "prereg=none",
        "device=cpu",
        "task_id=t_x",
    ):
        assert tag in argv, tag
    assert "executor.p_drop=0.15" in argv and "executor.euler_steps=8" in argv
    for split in ("test_id", "test_shift", "test_compound", "calib"):
        assert _raises(
            ValueError, track.track_argv, "x", "r", params, {}, git_commit="a", split=split, seed=0
        )
    assert _raises(
        ValueError,
        track.track_argv,
        "x",
        "r",
        {"executor.hidden": 1},
        {},
        git_commit="a",
        split="val",
        seed=0,
    )
    assert _raises(ValueError, track.experiment, "W3/Bad Name")


def test_executor_sources_import_only_stdlib_numpy_torch_and_synergy():
    allowed = {
        "__future__",
        "dataclasses",
        "importlib",
        "math",
        "os",
        "pathlib",
        "re",
        "typing",
        "numpy",
        "torch",
        "synergy",
    }
    for path in sorted(HERE.glob("*.py")):
        if path.name.startswith("test_"):
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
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
                    f"{path.name}: budget.py needs groot/ (not mounted with synergy/)"
                )


# =========================================================================== config + network
def test_default_config_is_the_plan_action_space_vocabulary_and_ranges():
    cfg = model.ExecutorConfig(obs_dim=48)
    assert (cfg.horizon, cfg.action_dim, cfg.gripper_dims) == (16, 7, (6,))
    assert cfg.primitives == primitives.VOCAB and len(cfg.primitives) == 11 and cfg.null_index == 11
    assert (
        cfg.theta_dim == primitives.PARAM_DIM
        and cfg.null_target == "dropout"
        and cfg.prediction == "x1"
    )
    assert cfg.index(None) == cfg.index("null") == 11 and cfg.index("reach") == 0
    assert _raises(KeyError, cfg.index, "wave")
    assert model.PLAN_P_DROP[0] <= cfg.p_drop <= model.PLAN_P_DROP[1]
    assert model.PLAN_EULER_STEPS[0] <= cfg.euler_steps <= model.PLAN_EULER_STEPS[1]
    assert cfg.outside_plan() == []
    net = model.ExecutorNet(cfg)
    assert net.embed.num_embeddings == 12  # 11 primitives + null


def test_size_dropout_and_euler_steps_are_config_values_and_bad_ones_are_refused():
    small = model.ExecutorNet(model.ExecutorConfig(obs_dim=8, hidden=32, depth=1))
    big = model.ExecutorNet(model.ExecutorConfig(obs_dim=8, hidden=64, depth=3))
    assert model.executor_report(small)["params"] < model.executor_report(big)["params"]
    cfg = model.ExecutorConfig(obs_dim=8, p_drop=0.3, euler_steps=3, null_target="idle")
    assert len(cfg.outside_plan()) == 3
    params = cfg.as_params()
    assert params["executor.p_drop"] == 0.3 and params["executor.euler_steps"] == 3
    assert {
        "executor.hidden",
        "executor.depth",
        "executor.embed_dim",
        "executor.null_target",
    } <= set(params)
    for bad in (
        dict(p_drop=1.0),
        dict(p_drop=-0.1),
        dict(euler_steps=0),
        dict(null_target="mean"),
        dict(hidden=0),
        dict(prediction="eps"),
        dict(primitives=("a", "a")),
        dict(primitives=("null",)),
        dict(gripper_dims=(7,)),
    ):
        assert _raises(ValueError, model.ExecutorConfig, obs_dim=8, **bad), bad


def test_the_null_condition_ignores_theta_and_the_observation_is_used():
    torch.manual_seed(0)
    cfg = toy.config()
    net = model.ExecutorNet(cfg).eval()
    a, tau, obs = torch.randn(5, 16, 2), torch.rand(5), torch.randn(5, 2)
    null = torch.full((5,), cfg.null_index)
    with torch.no_grad():
        v0 = net(a, tau, obs, null, torch.zeros(5, 2))
        assert torch.equal(v0, net(a, tau, obs, null, torch.randn(5, 2)))
        k = torch.zeros(5, dtype=torch.long)
        assert not torch.allclose(
            net(a, tau, obs, k, torch.zeros(5, 2)), net(a, tau, obs, k, torch.ones(5, 2))
        )
        assert not torch.allclose(v0, net(a, tau, obs + 1.0, null, torch.zeros(5, 2)))


def test_both_prediction_forms_are_the_same_kind_of_velocity_field():
    torch.manual_seed(0)
    a, tau, obs = (
        torch.randn(5, 16, 2),
        torch.tensor([0.0, 0.3, 0.5, 0.875, 0.9]),
        torch.randn(5, 2),
    )
    k, th = torch.zeros(5, dtype=torch.long), torch.randn(5, 2)
    x1 = model.ExecutorNet(toy.config(prediction="x1")).eval()
    vel = model.ExecutorNet(toy.config(prediction="velocity")).eval()
    with torch.no_grad():
        before = x1.n_calls
        v = x1(a, tau, obs, k, th)
        assert x1.n_calls == before + 1  # the x1 form is still ONE call
        assert torch.allclose(
            v, (x1.predict(a, tau, obs, k, th) - a) / (1 - tau).reshape(5, 1, 1), atol=1e-5
        )
        assert torch.equal(vel(a, tau, obs, k, th), vel.predict(a, tau, obs, k, th))
    # one training step lowers each form's own loss target without error
    for net in (x1, vel):
        loss = model.flow_matching_loss(
            net,
            torch.randn(64, 16, 2),
            torch.randn(64, 2),
            torch.zeros(64, dtype=torch.long),
            torch.randn(64, 2),
            torch.Generator().manual_seed(0),
        )
        loss.backward()
        assert np.isfinite(float(loss.detach())) and net.out.weight.grad is not None


def test_condition_dropout_rate_follows_the_config():
    class Recorder(model.ExecutorNet):
        def predict(self, a_tau, tau, obs, k, theta):
            self.seen_k = k.clone()
            return super().predict(a_tau, tau, obs, k, theta)

    n = 20000
    for p in (0.0, 0.10, 0.20):
        net = Recorder(toy.config(p_drop=p))
        g = torch.Generator().manual_seed(0)
        model.flow_matching_loss(
            net,
            torch.zeros(n, 16, 2),
            torch.zeros(n, 2),
            torch.zeros(n, dtype=torch.long),
            torch.zeros(n, 2),
            g,
        )
        frac = float((net.seen_k == net.cfg.null_index).float().mean())
        assert abs(frac - p) < 0.01, (p, frac)


def test_only_export_friendly_ops_and_fp16_weights_match_the_report():
    net = model.ExecutorNet(model.ExecutorConfig(obs_dim=48))
    kinds = {type(m).__name__ for m in net.modules()}
    assert kinds <= {
        "ExecutorNet",
        "_Block",
        "ModuleList",
        "Linear",
        "LayerNorm",
        "SiLU",
        "Embedding",
    }, kinds
    rep = model.executor_report(net)
    half = net.half()
    assert all(p.dtype == torch.float16 for p in half.parameters())
    assert sum(p.numel() * p.element_size() for p in half.parameters()) == rep["fp16_weight_bytes"]


def test_report_prints_parameters_fp16_memory_and_network_calls_per_chunk():
    net = model.ExecutorNet(model.ExecutorConfig(obs_dim=48))
    rep = model.executor_report(net, n_active=2, op="F2")
    assert rep["params"] == sum(p.numel() for p in net.parameters())
    assert rep["fp16_weight_bytes"] == 2 * rep["params"] and rep["within_ceiling"]
    assert (
        rep["params"] < 0.05 * model.PARAM_CEILING
    )  # a state-based model is far below the ceiling
    assert rep["network_calls_per_chunk"] == net.cfg.euler_steps and rep["rows_per_call"] == 3
    assert model.executor_report(net, euler_steps=5)["network_calls_per_chunk"] == 5
    assert (
        model.rows_per_call("F1", 3) == 3
        and model.rows_per_call("F3", 2, batch=4, mean_samples=16) == 128
    )
    line = model.format_report(rep)
    assert "params=" in line and "fp16_weights=" in line and "network_calls_per_chunk=8" in line
    assert not any(
        w in line for w in (" ms", "Hz", "latency")
    )  # no timing: a CPU number is not an edge number
    assert not any("latency" in key or key.endswith("_ms") for key in rep)
    print("  " + line + "  [default Phase 0 size, obs_dim=48, random weights]")
    toy_net, _ = _trained("dropout")
    print("  " + model.format_report(model.executor_report(toy_net)) + "  [toy]")


def test_gripper_dims_are_clamped_to_0_1_and_the_rest_is_not():
    torch.manual_seed(0)
    net = model.ExecutorNet(model.ExecutorConfig(obs_dim=4, hidden=32, depth=1))
    with torch.no_grad():
        net.out.bias.fill_(5.0)
    chunk = sample.sample(
        net, torch.zeros(6, 4), "lift", generator=torch.Generator().manual_seed(0)
    )
    assert chunk.shape == (6, 16, 7)
    assert float(chunk[..., 6].min()) >= 0.0 and float(chunk[..., 6].max()) <= 1.0
    assert float(chunk[..., :6].abs().max()) > 1.0


# =========================================================================== sampling + operators
def test_euler_integration_is_exact_on_a_constant_field_and_calls_once_per_step():
    calls = []

    def velocity(a, tau):
        calls.append(tau)
        return torch.full_like(a, 2.0)

    out = sample.euler_integrate(velocity, torch.zeros(3, 4), 5)
    assert torch.allclose(out, torch.full((3, 4), 2.0)) and np.allclose(
        calls, [0.0, 0.2, 0.4, 0.6, 0.8]
    )
    assert _raises(ValueError, sample.euler_integrate, velocity, torch.zeros(1), 0)


def test_operators_are_the_plan_formulas():
    torch.manual_seed(0)
    v, v0 = torch.randn(4, 2, 16, 7), torch.randn(4, 16, 7)
    # F1: sum w_i v_i with sum w_i = 1, anything else refused
    assert torch.allclose(fusion.f1(v, (0.25, 0.75)), 0.25 * v[:, 0] + 0.75 * v[:, 1])
    assert _raises(ValueError, fusion.f1, v, (1.0, 1.0)) and _raises(
        ValueError, fusion.f1, v, (0.4, 0.4)
    )
    assert torch.allclose(fusion.convex((1.0, 3.0)), torch.tensor([0.25, 0.75]))
    # F2: v_null + sum w_i (v_i - v_null), no normalisation
    assert torch.allclose(fusion.f2(v, v0, (1.0, 1.0)), v[:, 0] + v[:, 1] - v0, atol=1e-6)
    assert torch.allclose(
        fusion.f2(v, v0, (2.0, 0.5)), v0 + 2.0 * (v[:, 0] - v0) + 0.5 * (v[:, 1] - v0), atol=1e-6
    )
    assert torch.allclose(fusion.f2(v, v0, (1.0, 0.0)), v[:, 0], atol=1e-6)
    assert torch.allclose(fusion.f2(v, v0, (0.0, 0.0)), v0)
    # F3: sum w_i a_hat_i, the analytic sum of the mean actions
    assert torch.allclose(fusion.f3(v, (1.0, 1.0)), v[:, 0] + v[:, 1])
    per_row = torch.tensor([[1.0, 0.0], [0.5, 2.0], [1.0, 1.0], [0.0, 3.0]])
    assert torch.allclose(fusion.f3(v, per_row), (per_row.reshape(4, 2, 1, 1) * v).sum(1))
    for op in (fusion.f1, fusion.f3):
        assert _raises(ValueError, op, v, (-0.5, 1.5))
    assert _raises(ValueError, fusion.f2, v, v0, (-1.0, 1.0)) and _raises(
        ValueError, fusion.f3, v, (1.0, 1.0, 1.0)
    )


def test_one_network_call_per_euler_step_for_every_operator_and_active_count():
    net, _ = _trained("dropout")
    obs = torch.zeros(3, 2)
    for steps in (5, 10):
        for names in (("move_x",), ("move_x", "move_y")):
            th = torch.stack([toy.theta_for(n, 0.5) for n in names])
            for op in ("F1", "F2", "F3"):
                w = fusion.convex([1.0] * len(names)) if op == "F1" else [1.0] * len(names)
                before = net.n_calls
                out = fusion.fuse(
                    net,
                    op,
                    obs,
                    names,
                    th,
                    w,
                    n_steps=steps,
                    mean_samples=4,
                    generator=torch.Generator().manual_seed(0),
                )
                assert net.n_calls - before == steps == out.network_calls, (op, names, steps)
                assert out.network_calls == model.network_calls_per_chunk(steps)
                assert out.rows_per_call == model.rows_per_call(
                    op, len(names), batch=3, mean_samples=4
                )
                assert out.action.shape == (3, 16, 2)
    before = net.n_calls
    sample.sample(net, obs, "move_x", toy.theta_for("move_x", 0.5), n_steps=7)
    assert net.n_calls - before == 7
    assert _raises(
        ValueError, fusion.fuse, net, "F1", obs, toy.PRIMITIVES, torch.zeros(2, 2), (1.0, 1.0)
    )
    assert _raises(
        ValueError, fusion.fuse, net, "F4", obs, toy.PRIMITIVES, torch.zeros(2, 2), (1.0, 1.0)
    )
    assert _raises(ValueError, fusion.fuse, net, "F2", obs, (None,), torch.zeros(1, 2), (1.0,))


def test_a_single_primitive_at_weight_one_is_that_primitive_alone_under_f1_and_f2():
    net, _ = _trained("dropout")
    obs = torch.tensor([[0.1, -0.2], [0.0, 0.0]])
    th = toy.theta_for("move_x", 0.7)
    noise = sample.make_noise(net, 2, torch.Generator().manual_seed(3))
    alone = sample.sample(net, obs, "move_x", th, noise=noise)
    for op in ("F1", "F2"):
        fused = fusion.fuse(net, op, obs, ("move_x",), th.reshape(1, 2), (1.0,), noise=noise)
        assert torch.allclose(fused.action, alone, atol=1e-5), op


def test_fixed_weight_schedules():
    names = ("transport", "tilt")
    both = fusion.constant(names, (1.0, 1.0))
    assert both.at(0) == both.at(99) == (1.0, 1.0) and both.active(5) == (names, (1.0, 1.0))
    seq = fusion.sequence(names, (4,))
    assert seq.at(0) == seq.at(3) == (1.0, 0.0) and seq.at(4) == seq.at(50) == (0.0, 1.0)
    assert seq.active(2) == (("transport",), (1.0,)) and seq.active(4) == (("tilt",), (1.0,))
    assert fusion.single(names, "tilt").active(0) == (("tilt",), (1.0,))
    ramp = fusion.WeightSchedule(names, (0, 4), ((1.0, 0.0), (1.0, 1.0)), interp="linear")
    assert (
        ramp.at(0) == (1.0, 0.0)
        and ramp.at(2) == (1.0, 0.5)
        and ramp.at(4) == ramp.at(9) == (1.0, 1.0)
    )
    assert set(ramp.as_params()) == {
        "schedule.names",
        "schedule.knots",
        "schedule.values",
        "schedule.interp",
    }
    assert _raises(ValueError, fusion.WeightSchedule, names, (1,), ((1.0, 1.0),))
    assert _raises(ValueError, fusion.WeightSchedule, names, (0,), ((1.0,),))
    assert _raises(ValueError, fusion.WeightSchedule, names, (0,), ((1.0, -1.0),))
    assert _raises(ValueError, fusion.sequence, names, ()) and _raises(
        KeyError, fusion.single, names, "push"
    )
    assert _raises(ValueError, both.at, -1)


# =========================================================================== DAgger on the toy
def test_dagger_loop_aggregates_teacher_labels_on_states_the_executor_visits():
    net, res = _trained("dropout")
    cfg = dagger.DaggerConfig(**TRAIN)
    assert res.betas == [1.0, 0.5, 0.25, 0.125]
    per_iter = cfg.n_envs * cfg.chunks_per_episode
    assert res.rows == [per_iter * (i + 1) for i in range(4)] and len(res.dataset) == 4 * per_iter
    assert res.executor_chunks[0] == 0 and all(c > 0 for c in res.executor_chunks[1:])
    assert res.executor_chunks[3] > res.executor_chunks[1]  # beta decays: the executor drives more
    obs, k, theta, action = res.dataset.tensors()
    assert torch.allclose(action, toy.teacher(obs, k, theta))  # every label is the teacher's chunk
    assert all(np.isfinite(res.losses))


def test_dagger_refuses_a_teacher_with_the_wrong_chunk_shape_and_bad_configs():
    net = model.ExecutorNet(toy.config(hidden=16, depth=1))
    env = toy.PointMass()
    cfg = dagger.DaggerConfig(iterations=1, n_envs=4, chunks_per_episode=1, train_steps=1)
    assert _raises(
        ValueError,
        dagger.run_dagger,
        net,
        lambda o, k, t: torch.zeros(4, 8, 2),
        env.reset,
        env.step,
        env.sample_task,
        cfg,
    )
    for bad in (dict(iterations=0), dict(beta0=1.5), dict(execute_steps=0), dict(batch_size=0)):
        assert _raises(ValueError, dagger.DaggerConfig, **bad), bad
    assert set(cfg.as_params()) >= {"dagger.iterations", "dagger.beta0", "dagger.seed"}
    short = dagger.DaggerConfig(
        iterations=2, n_envs=8, chunks_per_episode=2, execute_steps=4, train_steps=5, beta0=0.0
    )
    res = dagger.run_dagger(net, toy.teacher, env.reset, env.step, env.sample_task, short)
    assert res.rows == [16, 32] and res.executor_chunks == [
        16,
        16,
    ]  # beta 0: the executor drives every chunk


def test_distilled_executor_reaches_each_single_primitive_target():
    """Closed loop on the point mass, the PLAN default (dropout) executor: 6 chunks."""
    net, _ = _trained("dropout")
    env = toy.PointMass()
    g = torch.Generator().manual_seed(11)
    for ax, name in enumerate(toy.PRIMITIVES):
        obs = env.reset(64, g)
        start = obs.clone()
        theta = torch.zeros(64, 2)
        theta[:, ax] = (torch.rand(64, generator=g) * 2 - 1) * toy.TARGET_RANGE
        for _ in range(6):
            chunk = sample.sample(net, obs, name, theta, generator=g)
            for h in range(net.cfg.horizon):
                obs = env.step(chunk[:, h])
        err = float((obs[:, ax] - theta[:, ax]).abs().max())
        drift = float((obs[:, 1 - ax] - start[:, 1 - ax]).abs().max())
        print(
            f"  TOY_SINGLE: {name}: max final error {err:.4f}, max drift on the other axis {drift:.4f} "
            f"(tolerance {REACH_TOL}, 64 episodes, targets in [-1, 1])"
        )
        assert err <= REACH_TOL and drift <= REACH_TOL, (name, err, drift)


def test_f2_gets_both_displacements_and_f1_halves_each_with_an_idle_null():
    net, _ = _trained("idle")
    for targets in ((0.9, 0.9), (-0.8, 0.7)):
        f1 = _fused_fraction(net, "F1", (0.5, 0.5), targets)
        f2 = _fused_fraction(net, "F2", (1.0, 1.0), targets)
        print(
            f"  TOY_FUSION: null=idle targets={targets}: F1 w=(.5,.5) {f1[0]:.2f} {f1[1]:.2f}; "
            f"F2 w=(1,1) {f2[0]:.2f} {f2[1]:.2f} of a full chunk per axis"
        )
        for a, b in zip(f1, f2):
            assert F1_BAND[0] <= a <= F1_BAND[1], f1
            assert F2_BAND[0] <= b <= F2_BAND[1], f2
            assert RATIO_BAND[0] <= b / a <= RATIO_BAND[1], (f1, f2)
    null = sample.sample(net, torch.zeros(32, 2), None, generator=torch.Generator().manual_seed(2))
    assert (
        float(null.sum(1).abs().max()) < 0.1 * net.cfg.horizon * toy.STEP
    )  # the idle null does nothing


def test_f1_halves_under_the_plan_dropout_null_and_f2_is_measured_not_assumed():
    """With the null trained by dropout exactly as PLAN.md writes it, on teachers that
    hold their other axis at zero, F2 is NOT a full sum (notebook 07 measured the same on
    the exact field): the null field is the average primitive, not "doing nothing". The
    numbers are printed. Asserted: F1 still halves, and F2's mean over the two axes stays
    below the full-sum band. If a change makes this case a full sum, this test fails on
    purpose: update it and synergy/README.md together."""
    net, _ = _trained("dropout")
    idle, _ = _trained("idle")
    f1 = _fused_fraction(net, "F1", (0.5, 0.5))
    f2 = _fused_fraction(net, "F2", (1.0, 1.0))
    f2_idle = _fused_fraction(idle, "F2", (1.0, 1.0))
    print(
        f"  TOY_FUSION: null=dropout targets=(0.9, 0.9): F1 w=(.5,.5) {f1[0]:.2f} {f1[1]:.2f}; "
        f"F2 w=(1,1) {f2[0]:.2f} {f2[1]:.2f} of a full chunk per axis (idle null: {f2_idle[0]:.2f} {f2_idle[1]:.2f})"
    )
    assert all(F1_BAND[0] <= a <= F1_BAND[1] for a in f1), f1
    assert 0.2 < sum(f2) / 2 < F2_BAND[0] <= sum(f2_idle) / 2, (f2, f2_idle)


def test_f3_equals_the_analytic_sum_of_the_mean_actions():
    net, _ = _trained("dropout")
    obs = torch.zeros(4, 2)
    th = torch.stack([toy.theta_for("move_x", 0.9), toy.theta_for("move_y", -0.8)])
    w = (1.0, 0.5)
    noise = torch.randn(
        4, 6, 16, 2, generator=torch.Generator().manual_seed(5)
    )  # 6 draws, not the default 16
    fused = fusion.fuse(net, "F3", obs, toy.PRIMITIVES, th, w, noise=noise)
    assert fused.rows_per_call == 4 * 6 * 2
    # exactly the weighted sum of each primitive's own mean action over the same noise
    means = [
        torch.stack(
            [sample.sample(net, obs, name, th[i], noise=noise[:, s]) for s in range(6)], 1
        ).mean(1)
        for i, name in enumerate(toy.PRIMITIVES)
    ]
    assert torch.allclose(fused.action, w[0] * means[0] + w[1] * means[1], atol=1e-5)
    # and, for the distilled executor, the sum of the teachers' actions
    k = torch.tensor([0, 1])
    teach = toy.teacher(torch.zeros(2, 2), k, th)
    analytic = w[0] * teach[0] + w[1] * teach[1]
    full = net.cfg.horizon * toy.STEP
    err = (fused.action.sum(1) - analytic.sum(0)).abs().max() / full
    print(
        f"  TOY_FUSION: F3 w={w}: chunk displacement differs from the sum of the teachers' by {float(err):.3f} "
        f"of a full chunk (tolerance {F3_TOL})"
    )
    assert float(err) <= F3_TOL
    f3 = _fused_fraction(net, "F3", (1.0, 1.0))
    assert all(abs(x - 1.0) <= F3_TOL for x in f3), f3


# =========================================================================== contract seam
def test_checkpoint_roundtrip_feeds_the_notebook_entry_point_and_the_contract_checks():
    net, _ = _trained("idle")
    h = net.cfg.horizon
    probe = {
        "a": {"k": "move_x", "theta": [0.9, 0.0], "axes": [2 * i for i in range(h)]},
        "b": {"k": "move_y", "theta": [0.0, 0.9], "axes": [2 * i + 1 for i in range(h)]},
        "corrective": {"k": "move_y", "theta": [0.0, -0.3], "axes": [2 * i + 1 for i in range(h)]},
        "obs": [0.0, 0.0],
        "note": "toy point mass (test fixture, not Pilot B)",
    }
    old = os.environ.get(CKPT_ENV)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "toy.pt"
        model.save_checkpoint(path, net, probe=probe, meta={"split": "none", "seed": 0})
        loaded, ckpt = model.load_checkpoint(path)
        assert loaded.cfg == net.cfg and ckpt["meta"] == {"split": "none", "seed": 0}
        g = torch.Generator().manual_seed(0)
        noise = sample.make_noise(net, 3, g)
        assert torch.equal(
            sample.sample(
                loaded, torch.zeros(3, 2), "move_x", toy.theta_for("move_x", 0.4), noise=noise
            ),
            sample.sample(
                net, torch.zeros(3, 2), "move_x", toy.theta_for("move_x", 0.4), noise=noise
            ),
        )
        os.environ[CKPT_ENV] = str(path)
        try:
            (fld, real_probe), msg = contract.load_real("executor")
            model.save_checkpoint(path, net)  # no probe: an error, not a skip
            assert _raises(ValueError, contract.load_real, "executor")
        finally:
            if old is None:
                os.environ.pop(CKPT_ENV, None)
            else:
                os.environ[CKPT_ENV] = old
    assert (
        "loaded" in msg
        and isinstance(fld, contract.VelocityField)
        and isinstance(real_probe, te.FusionProbe)
    )
    assert fld.action_dim == h * net.cfg.action_dim
    r = te.check_fusion_properties(fld, real_probe, n_steps=8, n_samples=64, seed=0, midflow=False)
    for key in ("a", "b"):
        assert F1_BAND[0] <= r["F1"][key] <= F1_BAND[1], r["F1"]
        assert F2_BAND[0] <= r["F2"][key] <= F2_BAND[1], r["F2"]
        assert abs(r["F3"][key] - 1.0) <= F3_TOL, r["F3"]
    assert min(r["null_gap"].values()) > 0.0


def test_tracked_run_parameters_carry_every_config_value_and_the_report():
    net, _ = _trained("dropout")
    rep = model.executor_report(net)
    params = track.run_params(
        net.cfg, dagger.DaggerConfig(**TRAIN), fusion.constant(toy.PRIMITIVES, (1.0, 1.0)), rep
    )
    for key in (
        "executor.p_drop",
        "executor.null_target",
        "executor.hidden",
        "executor.depth",
        "executor.embed_dim",
        "executor.euler_steps",
        "executor.horizon",
        "dagger.iterations",
        "dagger.beta_decay",
        "schedule.values",
        "report.params",
        "report.fp16_weight_bytes",
        "report.network_calls_per_chunk",
    ):
        assert key in params, key
    assert params["executor.p_drop"] == net.cfg.p_drop and params["report.params"] == rep["params"]
    assert params["executor.outside_plan"] == "none"
    argv = track.track_argv("toy-distill", "r", params, {}, git_commit="abc", split="none", seed=0)
    assert f"executor.euler_steps={net.cfg.euler_steps}" in argv


if __name__ == "__main__":
    require = "--require-torch" in sys.argv[1:]
    no_torch = {
        "test_package_imports_without_torch_and_reports_not_ready_until_a_checkpoint_exists",
        "test_tracked_run_names_the_w3_experiment_and_refuses_test_splits",
        "test_executor_sources_import_only_stdlib_numpy_torch_and_synergy",
    }
    if torch is not None:
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    failed = skipped = 0
    for fn in tests:
        if torch is None and fn.__name__ not in no_torch:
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
        f"\nsynergy executor offline: {failed} failed, {len(tests) - failed - skipped} passed, {skipped} skipped"
    )
    sys.exit(1 if failed else 0)
