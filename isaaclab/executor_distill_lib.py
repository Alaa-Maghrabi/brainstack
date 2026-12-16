"""Pilot B step 2: DAgger distillation of the two Pilot A teachers into ONE executor, and the
executor's single-primitive val score, minus Kit.

`executor_distill.py` builds the Isaac Lab env and calls the functions here; the offline tests
(`test_executor_distill_offline.py`) call them on the fake port of the adapter's tests.

TEACHERS (D36, D37). transport = `handwritten-v2`, tilt = `handwritten-v2b`, each checked
against the sha256 row of its table in isaaclab/README.md before it is loaded
(`teacher_sha256`). Both are hand-written-reward backups (D19): never Eureka or H3 evidence,
and they carry their D33 misses (transport turns the object ~11 deg while carrying it, tilt
moves it 43 / 290 mm median / p95).

DISTILLATION. `run_distill` = `TeacherAdapter` (split train) + `dagger.run_dagger` with the
executor defaults of D26 (null by condition dropout, x1 prediction, hidden 256 x depth 3; NO
idle null, no fusion, no compound rollout). Every env runs ONE primitive per episode, drawn
50 / 50. `check_fits` refuses a DAgger config whose last teacher chunk would reach the env's
time-out.

SINGLE-PRIMITIVE VAL. `ExecutorPolicy` drives the env like an rsl_rl inference policy (one
RAW action per call, `reset(dones)`), so `primitive_eval.run_eval` scores it with the same
rollout, scorer and off-axis columns as the teachers. It samples a 16-step chunk from the
executor (`sample.sample`, `ExecutorConfig.euler_steps` Euler steps) for every env whose
chunk ran out, from the shared observation (`priv-v1`) and the env's own command (k = the
primitive, theta = its 3 parameters in `primitives.pack_params` slots).

PAIRING. `paired` compares two per-episode files of the off-axis diagnostic (student and
teacher) of the SAME val start states: it refuses files whose parameters differ.

Torch (Kit-free) except `paired` and `error_stats` (numpy).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import executor_teacher as et  # noqa: E402
import primitive_eval  # noqa: E402
import primitive_lab as lab  # noqa: E402
from synergy import primitives, stats  # noqa: E402
from synergy.executor import observation  # noqa: E402

# The teachers of D36 / D37 (the reward label names their README sha256 table).
TEACHER_REWARDS = {"transport": "handwritten-v2", "tilt": "handwritten-v2b"}
DISTILL_SPLIT = "train"
EXPERIMENT = "franka-executor"  # MLflow synergy/w3/<this>
# DAgger settings of the Pilot B run (DaggerConfig fields). 14 chunks of 16 executed steps
# = 224 steps, + one 16-step teacher chunk = 240 < 250 (the env's time-out).
DISTILL_DAGGER = {
    "iterations": 10,
    "n_envs": 4096,
    "chunks_per_episode": 14,
    "execute_steps": None,
    "beta0": 1.0,
    "beta_decay": 0.5,
    "train_steps": 4000,
    "batch_size": 1024,
    "lr": 1e-3,
    "seed": 0,
}


def _torch():
    import torch

    return torch


def teacher_sha256(primitive: str, readme=None) -> str:
    """The README sha256 of the kept teacher of `primitive` (D36 / D37)."""
    reward = TEACHER_REWARDS[et.check_primitive(primitive)]
    return primitive_eval.readme_checkpoint_sha256(
        primitive, readme=readme, label=primitive_eval.readme_label(reward)
    )


def check_fits(dagger_cfg, horizon: int, episode_steps: int) -> int:
    """Steps executed per DAgger episode; raises when the last teacher chunk (`horizon`
    steps from the last executed state) would reach the time-out (the adapter would raise
    there, after minutes of GPU work)."""
    run = horizon if dagger_cfg.execute_steps is None else min(dagger_cfg.execute_steps, horizon)
    executed = dagger_cfg.chunks_per_episode * run
    if executed + horizon >= episode_steps:
        raise ValueError(
            f"{dagger_cfg.chunks_per_episode} chunks x {run} steps + a {horizon}-step teacher "
            f"chunk do not fit before the time-out at step {episode_steps}"
        )
    return executed


def actor_policy(actor):
    """rsl_rl 5 `MLPModel` (the inference policy, deterministic mean) -> `policy(x (M, 48))
    -> raw (M, 7)`, the adapter's form. The actor reads ONE observation group."""
    from tensordict import TensorDict

    groups = list(getattr(actor, "obs_groups", ["policy"]))
    if len(groups) != 1:
        raise ValueError(f"the actor reads {groups}: the adapter rebuilds ONE 48-value group")

    def policy(x):
        return actor(TensorDict({groups[0]: x}, batch_size=[x.shape[0]]))

    return policy


def run_distill(
    port,
    policies: dict,
    dagger_cfg,
    exec_cfg=None,
    *,
    clip_actions=None,
    device=None,
    first_episode: int = 0,
    log=print,
):
    """DAgger through the adapter. Returns (net, record): the trained executor (eval mode)
    and a JSON-able record of the run (settings, per-iteration rows / losses / executor
    chunks / wall time, the adapter's counts and the largest restore error it saw)."""
    torch = _torch()
    from synergy.executor import dagger, model

    check_fits(dagger_cfg, et.HORIZON, int(port.episode_steps))
    if dagger_cfg.n_envs != int(port.num_envs):
        raise ValueError(f"n_envs {dagger_cfg.n_envs} != the env's {port.num_envs}")
    cfg = exec_cfg or model.ExecutorConfig(obs_dim=observation.OBS_DIM)
    if cfg.obs_dim != observation.OBS_DIM:
        raise ValueError(f"obs_dim {cfg.obs_dim} != priv-v1's {observation.OBS_DIM}")
    torch.manual_seed(dagger_cfg.seed)
    net = model.ExecutorNet(cfg).to(device or port.device)
    adapter = et.TeacherAdapter(
        port, policies, split=DISTILL_SPLIT, first_episode=first_episode,
        vocab=cfg.primitives, clip_actions=clip_actions,
    )  # fmt: skip
    t0 = time.time()
    lines = []

    def _log(msg):
        lines.append({"t_s": round(time.time() - t0, 1), "msg": msg})
        log(f"[{time.time() - t0:7.1f} s] {msg}")

    res = dagger.run_dagger(
        net, adapter.teacher, adapter.reset, adapter.step, adapter.sample_task, dagger_cfg, log=_log
    )
    _obs, k, _theta, action = res.dataset.tensors()
    rows = {name: int((k == cfg.index(name)).sum()) for name in adapter.names}
    record = {
        "split": DISTILL_SPLIT,
        "seeds": [adapter.seeds[0], adapter.seeds[-1]] if adapter.seeds else [],
        "episodes": len(adapter.seeds),
        "dagger": {f: getattr(dagger_cfg, f) for f in DISTILL_DAGGER},
        "executor": dict(cfg.as_params()),
        "obs_version": observation.OBS_VERSION,
        "obs_dim": observation.OBS_DIM,
        "clip_actions": clip_actions,
        "betas": res.betas,
        "rows": res.rows,
        "rows_per_primitive": rows,
        "losses": res.losses,
        "executor_chunks": res.executor_chunks,
        "adapter": _plain(adapter.stats),
        "action_scale": [float(x) for x in net.action_scale.cpu()],
        "label_gripper_closed_frac": float(
            (action[..., 6] > lab.GRIPPER_CLOSED_ABOVE).float().mean()
        ),
        "log": lines,
        "dagger_s": round(time.time() - t0, 1),
    }
    net.eval()
    return net, record


def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x


def size_report(net) -> dict:
    """D18: parameters, FP16 weight memory, network calls per chunk, for one primitive alone
    (F1 with one active primitive = 1 row per call) and for two primitives under F2."""
    from synergy.executor import model

    alone = model.executor_report(net, n_active=1, op="F1")
    pair = model.executor_report(net, n_active=2, op="F2")
    return {"alone": alone, "f2_pair": pair, "latency": "not measured (no edge device; D18)"}


class ExecutorPolicy:
    """The executor as an rsl_rl-style policy for ONE primitive over every env:
    `__call__(obs)` -> RAW action (N, 7) (the env's own observation is ignored; the shared
    `priv-v1` state is read from `port`), `reset(dones)` after each env step.

    `term` is the env's command term (`command` (N, 3), `ref_obj_pos_w`, `ref_obj_quat_w`):
    theta and the observation's reference are read from it, so an env that auto-reset
    continues with its new episode's parameters. `execute_steps` steps of each chunk are
    run before a new one is sampled (None = the whole chunk)."""

    def __init__(
        self,
        net,
        port,
        term,
        primitive: str,
        *,
        execute_steps=None,
        clip_actions=None,
        seed: int = 0,
    ):
        torch = _torch()
        self.net, self.port, self.term = net, port, term
        self.primitive = et.check_primitive(primitive)
        self.k = int(net.cfg.index(primitive))
        h = int(net.cfg.horizon)
        self.run = h if execute_steps is None else min(int(execute_steps), h)
        if self.run < 1:
            raise ValueError("execute_steps must be >= 1")
        self.n, self.device = int(port.num_envs), port.device
        self.clip_actions = clip_actions
        self.chunk = torch.zeros(self.n, h, lab.ACTION_DIM, device=self.device)
        self.pos = torch.full((self.n,), self.run, dtype=torch.long, device=self.device)
        self.reset_command = torch.tensor(observation.RESET_COMMAND, device=self.device)
        self.last_command = self.reset_command.repeat(self.n, 1)
        self.generator = torch.Generator().manual_seed(int(seed))
        self.stats = {"chunks": 0, "calls": 0, "resets": 0}
        self._slots = et._slots(self.primitive)

    def observe(self):
        state = self.port.state()
        return observation.build(
            et.priv_state(
                state, self.term.ref_obj_pos_w, self.term.ref_obj_quat_w, self.last_command
            )
        )

    def theta(self, rows):
        torch = _torch()
        out = torch.zeros(len(rows), primitives.PARAM_DIM, device=self.device)
        out[:, self._slots] = self.term.command[rows].to(torch.float32)
        return out

    def __call__(self, _obs=None):
        torch = _torch()
        from synergy.executor import sample

        need = self.pos >= self.run
        if bool(need.any()):
            rows = need.nonzero().squeeze(-1)
            obs = self.observe()[rows]
            chunk = sample.sample(self.net, obs, self.k, self.theta(rows), generator=self.generator)
            self.chunk[rows] = chunk.to(self.device, torch.float32)
            self.pos[rows] = 0
            self.stats["chunks"] += int(rows.numel())
        command = self.chunk[torch.arange(self.n, device=self.device), self.pos]
        raw = et.to_raw(command)
        if self.clip_actions is not None:
            raw = torch.clamp(raw, -self.clip_actions, self.clip_actions)
        self.last_command = et.to_command(raw)
        self.pos = self.pos + 1
        self.stats["calls"] += 1
        return raw

    def reset(self, dones=None) -> None:
        if dones is None:
            return
        d = dones.bool().to(self.device)
        if bool(d.any()):
            self.pos[d] = self.run
            self.last_command[d] = self.reset_command
            self.stats["resets"] += int(d.sum())


# --------------------------------------------------------------------------- #
# Student vs teacher on the same val start states (numpy, host or image)
# --------------------------------------------------------------------------- #
PAIR_PARAMS_TOL = 1e-6


def error_stats(cols: dict) -> dict:
    """Final post-condition error over full-length, finite episodes: median, p95, max
    (transport: m to the target; tilt: rad from the commanded angle)."""
    import numpy as np

    err = np.asarray(cols["error"], dtype=np.float64)
    use = ~np.asarray(cols["early"], dtype=bool) & np.isfinite(err)
    e = np.abs(err[use])
    if e.size == 0:
        return {"used": 0, "median": None, "p95": None, "max": None}
    return {
        "used": int(e.size),
        "median": float(np.median(e)),
        "p95": float(np.percentile(e, 95)),
        "max": float(e.max()),
    }


def _rate(k: int, n: int) -> dict:
    lo, hi = stats.wilson_ci(int(k), int(n))
    return {"successes": int(k), "episodes": int(n), "rate": k / n, "wilson95": [lo, hi]}


def paired(primitive: str, student: dict, teacher: dict) -> dict:
    """Two per-episode files (`primitive_eval.load_per_episode`) of the SAME val episodes:
    success of each with its Wilson CI, the 2 x 2 table, error statistics of each. Raises
    unless every episode's parameters agree (same start states, same draws)."""
    import numpy as np

    ps, pt = np.asarray(student["params"]), np.asarray(teacher["params"])
    if ps.shape != pt.shape or not np.allclose(ps, pt, atol=PAIR_PARAMS_TOL, rtol=0):
        raise ValueError("student and teacher files are not the same val episodes (params differ)")
    s = np.asarray(student["success"], dtype=bool) & ~np.asarray(student["early"], dtype=bool)
    t = np.asarray(teacher["success"], dtype=bool) & ~np.asarray(teacher["early"], dtype=bool)
    n = int(s.size)
    both = int((s & t).sum())
    only_s = int((s & ~t).sum())
    only_t = int((~s & t).sum())
    return {
        "primitive": primitive,
        "episodes": n,
        "student": {**_rate(int(s.sum()), n), "early_done": int(np.sum(student["early"])),
                    "error": error_stats(student)},
        "teacher": {**_rate(int(t.sum()), n), "early_done": int(np.sum(teacher["early"])),
                    "error": error_stats(teacher)},
        "table": {"both": both, "student_only": only_s, "teacher_only": only_t,
                  "neither": n - both - only_s - only_t},
        "mcnemar_exact_p": stats.mcnemar_exact(only_s, only_t),
        "error_unit": "m" if primitive == "transport" else "rad",
        "tolerance": primitive_eval.tolerance(primitive),
    }  # fmt: skip
