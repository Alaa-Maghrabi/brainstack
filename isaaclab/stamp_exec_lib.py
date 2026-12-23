"""The two executors of D49(g)-(h), minus Kit: data once, then one fit per null. Torch.

  * `collect_takeover`   stamp-scene rows. The teacher and the student take turns by chunks of 16
                         steps; only chunks the teacher really executed are rows. Nothing is
                         restored, so the contact, the force sensor and the press clock are real
  * `distil_cube`        cube-scene rows: D38's DAgger run (`executor_distill_lib`), its data kept
  * `save_rows` / `load_rows`   a scene's rows on disk
  * `fit`                one executor from a FIXED aggregate: same initial weights, normalisation,
                         batches and steps for every `null_target`. `FITS` names the two recipes:
                         `d49` (D49(h)) and `d64b` (D64's second variant)
  * `ChunkPolicy`        an executor alone on one primitive, as an rsl_rl-style policy

Every aggregate is checked by `stamp_prim_lab.check_alone`: press and tilt are never co-active.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch  # noqa: E402

import executor_distill_lib as dl  # noqa: E402
import executor_teacher as et  # noqa: E402
import primitive_lab as lab  # noqa: E402
import stamp_prim_lab as plab  # noqa: E402
from synergy import splits  # noqa: E402
from synergy.executor import dagger, model, observation, sample  # noqa: E402

NULLS = ("dropout", "idle")  # D26(b)
FIT_STEPS = 40_000  # D38's total (10 x 4000)
TAKEOVER = {  # D49(g)
    "iterations": 10,
    "n_envs": 4096,
    "chunks_per_episode": 15,
    "beta0": 1.0,
    "beta_decay": 0.5,
    "train_steps": 4000,
    "batch_size": 1024,
    "lr": 1e-3,
    "seed": 0,
}
BETA_MIN = 0.5  # the teacher acts on at least this share of the chunks
TOUCH_N = 0.2  # N, `force.CONTACT_THRESHOLD`: a press row "starts touching" above this
# The fit's recipes. `d49`: D49(h), constant learning rate, every row drawn alike. `d64b` (D64,
# second variant): three times the steps, the learning rate falling to 0 along a half cosine, and
# the press rows that start touching drawn `touch_weight` times as often as any other row.
FITS = {
    "d49": {"steps": FIT_STEPS, "schedule": "constant", "touch_weight": 1},
    "d64b": {"steps": 3 * FIT_STEPS, "schedule": "cosine", "touch_weight": 4},
}
SCHEDULES = ("constant", "cosine")


def teacher_share(iteration: int, cfg=None) -> float:
    cfg = cfg or dagger.DaggerConfig(**TAKEOVER)
    return max(cfg.beta(iteration), BETA_MIN)


# ------------------------------------------------------------------ the stamp scene
def collect_takeover(env, net, cfg, share: float, generator, dataset) -> dict:
    """One batch of episodes into `dataset` -> counts. `env` (`stamp_exec.StampSceneEnv`, or the
    tests' fake): `reset()`, `observe()` (N, 56), `k()` (N,), `theta()` (N, T), `held()` (N,) bool,
    `begin_chunk(teach)` the envs (N,) bool whose teacher drives the coming chunk,
    `teacher_raw()` (N, 7) each env's own teacher at its present state, `step(raw)`."""
    h = net.cfg.horizon
    env.reset()
    dev = env.device
    k, theta = env.k(), env.theta()
    plab.check_alone(theta)
    out = {"rows": 0, "not_held_rows": 0, "student_chunks": 0}
    for _ in range(cfg.chunks_per_episode):
        teach = (torch.rand(cfg.n_envs, generator=generator) < share).to(dev)
        obs, held = env.observe(), env.held()
        env.begin_chunk(teach)
        mine = torch.zeros(cfg.n_envs, h, lab.ACTION_DIM, device=dev)
        if not bool(teach.all()):
            rows = (~teach).nonzero().squeeze(-1)
            mine[rows] = sample.sample(
                net, obs[rows], k[rows], theta[rows], generator=generator
            ).to(dev)
            out["student_chunks"] += len(rows)
        done = torch.zeros(cfg.n_envs, h, lab.ACTION_DIM, device=dev)
        for i in range(h):
            raw = torch.where(teach[:, None], env.teacher_raw(), et.to_raw(mine[:, i]))
            done[:, i] = et.to_command(raw)
            env.step(raw)
        rows = teach.nonzero().squeeze(-1)
        dataset.add(obs[rows], k[rows], theta[rows], done[rows])
        out["rows"] += len(rows)
        out["not_held_rows"] += int((~held[rows]).sum())
    return out


def run_takeover(env, prior, cfg=None, log=print, device=None):
    """D49(g), stamp scene. `prior`: the cube scene's `Dataset`. The student (dropout null) is
    trained on all rows so far after every iteration, from fresh weights and a normalisation over
    the cube rows and the first iteration. -> (stamp `Dataset`, record)."""
    cfg = cfg or dagger.DaggerConfig(**TAKEOVER)
    torch.manual_seed(cfg.seed)
    net = model.ExecutorNet(model.ExecutorConfig(obs_dim=observation.OBS_DIM)).to(
        device or env.device
    )
    generator = torch.Generator().manual_seed(cfg.seed)
    optimiser = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    stamp, record = dagger.Dataset(), []
    for it in range(cfg.iterations):
        share = teacher_share(it, cfg)
        seen = collect_takeover(env, net, cfg, share, generator, stamp)
        both = merge(prior, stamp)
        if it == 0:
            obs, _k, theta, action = both.tensors()
            net.set_normalisation(action, obs, theta)
        # the last student would never act: its data are complete
        loss = (
            dagger.train(net, both, cfg, generator, optimiser) if it + 1 < cfg.iterations else None
        )
        record.append({"iteration": it, "teacher_share": share, **seen, "loss": loss})
        log(f"takeover {record[-1]}")
    return stamp, record


def merge(*datasets) -> dagger.Dataset:
    out = dagger.Dataset()
    for d in datasets:
        for name in ("obs", "k", "theta", "action"):
            getattr(out, name).extend(getattr(d, name))
    return out


# ------------------------------------------------------------------ the cube scene
def distil_cube(port, policies, dagger_cfg, *, clip_actions=None, log=print):
    """D38's DAgger run on the cube scene; its rows are what is kept. -> (`Dataset`, record)."""
    dl.check_fits(dagger_cfg, et.HORIZON, int(port.episode_steps))
    torch.manual_seed(dagger_cfg.seed)
    net = model.ExecutorNet(model.ExecutorConfig(obs_dim=observation.OBS_DIM)).to(port.device)
    adapter = et.TeacherAdapter(
        port, policies, split=dl.DISTILL_SPLIT, vocab=net.cfg.primitives, clip_actions=clip_actions
    )
    res = dagger.run_dagger(
        net, adapter.teacher, adapter.reset, adapter.step, adapter.sample_task, dagger_cfg, log=log
    )
    record = {
        "seeds": [adapter.seeds[0], adapter.seeds[-1]],
        "rows": res.rows,
        "losses": res.losses,
        "executor_chunks": res.executor_chunks,
        "adapter": dl._plain(adapter.stats),
    }
    return res.dataset, record


# ------------------------------------------------------------------ rows on disk
def counts(dataset, vocab) -> dict:
    """Rows per primitive and the co-active count (0, or an error)."""
    _obs, k, theta, _action = dataset.tensors()
    names = {vocab[int(i)]: int((k == i).sum()) for i in torch.unique(k)}
    for name in plab.PRIMITIVES:  # no row carries the other primitive's parameters either
        other = next(p for p in plab.PRIMITIVES if p != name)
        mine = theta[k == vocab.index(name)]
        if bool((mine[:, plab._slots(other)] != 0).any()):
            raise RuntimeError(f"a {name} row carries parameters of {other}")
    return {"rows": len(dataset), "per_primitive": names, "coactive_rows": plab.check_alone(theta)}


def save_rows(path, dataset, meta: dict) -> None:
    if meta.get("split") != "train":
        raise splits.SplitLeakError(
            f"executor data come from train only, got {meta.get('split')!r}"
        )
    obs, k, theta, action = dataset.tensors()
    torch.save({"obs": obs, "k": k, "theta": theta, "action": action, "meta": meta}, path)


def load_rows(path) -> tuple[dagger.Dataset, dict]:
    d = torch.load(path, map_location="cpu", weights_only=True)
    if d["meta"].get("split") != "train":
        raise splits.SplitLeakError(f"{path}: split {d['meta'].get('split')!r}, not train")
    out = dagger.Dataset()
    out.add(d["obs"], d["k"], d["theta"], d["action"])
    return out, d["meta"]


# ------------------------------------------------------------------ the two fits
def touching_press_rows(dataset, vocab) -> torch.Tensor:
    """(M,) indices of the press rows whose chunk starts with the stamp on the surface: the
    surface's force in the row's observation is above `TOUCH_N`."""
    obs, k, _theta, _action = dataset.tensors()
    force = torch.linalg.norm(obs[:, observation.SLICES["contact_force"]].float(), dim=-1)
    return ((k == vocab.index("press")) & (force > TOUCH_N)).nonzero().squeeze(-1)


def draw_pool(dataset, vocab, touch_weight: int) -> torch.Tensor:
    """Row indices a batch is drawn from, uniformly: every row once, and the touching press rows
    `touch_weight` times in all."""
    if int(touch_weight) != touch_weight or touch_weight < 1:
        raise ValueError(f"touch_weight must be a whole number >= 1, got {touch_weight!r}")
    rows = torch.arange(len(dataset))
    extra = touching_press_rows(dataset, vocab).repeat(int(touch_weight) - 1)
    return torch.cat([rows, extra])


def learning_rate(schedule: str, lr: float, step: int, steps: int) -> float:
    """The learning rate of optimiser step `step` (0-based) of `steps`."""
    if schedule not in SCHEDULES:
        raise ValueError(f"schedule must be one of {SCHEDULES}, got {schedule!r}")
    if schedule == "constant":
        return float(lr)
    return float(lr) * 0.5 * (1.0 + math.cos(math.pi * step / steps))


def train_drawn(net, dataset, cfg, generator, optimiser, pool, schedule: str) -> float:
    """`dagger.train` with the batch drawn from `pool` and the learning rate of `schedule`; the
    mean loss of the last tenth."""
    dev = net.action_scale.device
    obs, k, theta, action = (x.to(dev) for x in dataset.tensors())
    n, tail = len(pool), []
    net.train()
    for i in range(cfg.train_steps):
        for group in optimiser.param_groups:
            group["lr"] = learning_rate(schedule, cfg.lr, i, cfg.train_steps)
        idx = pool[torch.randint(n, (min(cfg.batch_size, n),), generator=generator)].to(dev)
        loss = model.flow_matching_loss(net, action[idx], obs[idx], k[idx], theta[idx], generator)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        if i >= cfg.train_steps - max(1, cfg.train_steps // 10):
            tail.append(float(loss.detach()))
    net.eval()
    return sum(tail) / len(tail)


def fit(
    dataset,
    null_target: str,
    steps: int = FIT_STEPS,
    seed: int = 0,
    device="cpu",
    *,
    schedule: str = "constant",
    touch_weight: int = 1,
    vocab=None,
    **cfg_kw,
):
    """One executor from a fixed aggregate -> (net, mean loss of the last tenth). Called with the
    same `dataset`, `steps`, `seed`, `schedule` and `touch_weight`, two nulls differ in
    `null_target` only. The defaults are D49(h)'s fit, step for step."""
    cfg = dagger.DaggerConfig(
        **{**TAKEOVER, "iterations": 1, "train_steps": int(steps), "seed": int(seed)}
    )
    learning_rate(schedule, cfg.lr, 0, cfg.train_steps)
    torch.manual_seed(cfg.seed)
    net = model.ExecutorNet(
        model.ExecutorConfig(obs_dim=observation.OBS_DIM, null_target=null_target, **cfg_kw)
    ).to(device)
    obs, _k, theta, action = dataset.tensors()
    net.set_normalisation(action, obs, theta)
    generator = torch.Generator().manual_seed(cfg.seed)
    optimiser = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    if schedule == "constant" and touch_weight == 1:
        loss = dagger.train(net, dataset, cfg, generator, optimiser)
    else:
        pool = draw_pool(dataset, vocab if vocab is not None else net.cfg.primitives, touch_weight)
        loss = train_drawn(net, dataset, cfg, generator, optimiser, pool, schedule)
    return net.eval(), loss


# ------------------------------------------------------------------ one primitive alone
class ChunkPolicy:
    """`__call__(obs)` -> RAW action (N, 7), `reset(dones)`: the executor on ONE primitive. A new
    chunk is sampled where the last one ran out. `observe()` -> (N, 56), `theta()` -> (N, T)."""

    def __init__(self, net, primitive: str, observe, theta, *, clip_actions=None, seed: int = 0):
        self.net, self.k = net, int(net.cfg.index(primitive))
        self.observe, self.theta = observe, theta
        self.clip_actions = clip_actions
        self.generator = torch.Generator().manual_seed(int(seed))
        self.h = int(net.cfg.horizon)
        self.chunk = None
        self.pos = None

    def __call__(self, _obs=None):
        obs = self.observe()
        n, dev = len(obs), obs.device
        if self.chunk is None:
            self.chunk = torch.zeros(n, self.h, lab.ACTION_DIM, device=dev)
            self.pos = torch.full((n,), self.h, dtype=torch.long, device=dev)
        rows = (self.pos >= self.h).nonzero().squeeze(-1)
        if len(rows):
            self.chunk[rows] = sample.sample(
                self.net, obs[rows], self.k, self.theta()[rows], generator=self.generator
            ).to(dev)
            self.pos[rows] = 0
        raw = et.to_raw(self.chunk[torch.arange(n, device=dev), self.pos])
        self.pos = self.pos + 1
        if self.clip_actions is not None:
            raw = torch.clamp(raw, -self.clip_actions, self.clip_actions)
        return raw

    def reset(self, dones=None) -> None:
        if dones is not None and self.pos is not None:
            self.pos[dones.bool().to(self.pos.device)] = self.h
