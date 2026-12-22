"""Pilot A push teacher distilled from the scripted push with DAgger (DECISIONS.md D57). No Kit.

The expert is `push_script.PushScript` (the generator's scripted push, D50). The student is the
push env's own PPO actor (`primitive_envs.PushPPORunnerCfg`: the env's 59-value policy
observation -> MLP 256 x 128 x 64 -> 7 raw actions), saved in rsl_rl's checkpoint format, so
`primitive_eval.py` scores it and an executor's DAgger queries it like every other Pilot A
teacher. Only the actor's MLP is fitted (mean squared error on the expert's raw action); the
action std and the critic stay at their initial values and mean nothing.

Everything a run is judged by is a constant here, written before the first GPU run: the
schedule, the checkpoint rule and the gate. `push_distill.py` is the Kit side.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import primitive_lab as lab  # noqa: E402
from synergy import splits, stats  # noqa: E402  (primitive_lab put the tree root on sys.path)

PRIMITIVE = "push"
TASK = lab.PUSH_TASK
LABEL = "distilled-scripted"  # the student's reward label: distilled from the scripted expert
EXPERT_LABEL = "scripted"
COMMAND = "primitive"
ARM_TERM = "arm_action"

# ---- DAgger schedule (D57(c)); a run with any other value is marked `default_schedule: false`
ITERATIONS = 10  # episode seed i for iteration i: train seeds 0..9
NUM_ENVS = 4096
ENV_SEED = 0  # object size and friction per env
BETA0, BETA_DECAY = 1.0, 0.5  # share of steps on which the expert's action is executed
FIT_STEPS = 4000  # Adam steps per iteration, on the aggregate
BATCH = 4096
LR = 1e-3
SCHEDULE = {
    "iterations": ITERATIONS,
    "num_envs": NUM_ENVS,
    "env_seed": ENV_SEED,
    "beta0": BETA0,
    "beta_decay": BETA_DECAY,
    "fit_steps": FIT_STEPS,
    "batch": BATCH,
    "lr": LR,
}

# ---- choice and gate (D57(d), (e))
SELECT_SEED = 1_500_000  # val, another block than the gate's: the checkpoint is chosen here
GATE_SEED = 1_000_000  # val, the block of every Pilot A teacher: scored once, chosen nothing
EPISODES = 4096
GATE = 0.85  # Wilson 95 % lower bound of val success (D51(e))
PORT_SEED = 900_000  # train: D51's trace of the expert (3356 of 4096)
PORT_SUCCESSES, PORT_TOLERANCE = 3356, 82  # the port is wrong beyond 2 % of 4096 episodes
GPU_HOURS = 3.0


def beta(iteration: int) -> float:
    return BETA0 * BETA_DECAY**iteration


def raw_bound() -> tuple[float, ...]:
    """Largest raw arm action the env passes on (its per-step bound over its scale)."""
    pairs = zip(lab.ARM_MAX_DELTA, lab.ARM_ACTION_SCALE, strict=True)
    return tuple(round(m / s, 9) for m, s in pairs)


def check_split(seed: int, want: str) -> str:
    """The seed's split when it is `want` (train or val); raises otherwise."""
    split = splits.split_of(int(seed))
    if want not in ("train", "val") or split != want:
        raise splits.SplitLeakError(f"seed {seed} belongs to {split!r}, this step needs {want!r}")
    return split


def gate(successes: int, episodes: int) -> dict:
    lo, hi = stats.wilson_ci(successes, episodes)
    return {
        "limit": GATE,
        "wilson95": [lo, hi],
        "passed": bool(lo >= GATE),
        "rule": "Wilson 95% lower bound >= limit",
    }


def choose(scores: dict[int, int]) -> int:
    """The iteration whose checkpoint is kept: most successes on the selection block, the
    LATER iteration on a tie. `scores` must hold every iteration of the schedule it names."""
    if not scores:
        raise ValueError("no checkpoint was scored")
    best = max(scores.values())
    return max(i for i, k in scores.items() if k == best)


def port_ok(successes: int, episodes: int) -> bool:
    return episodes == EPISODES and abs(successes - PORT_SUCCESSES) <= PORT_TOLERANCE


def clamp_label(raw):
    """The expert's raw action as the env would execute it: arm within the per-step bound,
    gripper within [0, 1]. This is what the student is fitted to."""
    import torch

    bound = torch.tensor(raw_bound(), device=raw.device, dtype=raw.dtype)
    arm = torch.maximum(torch.minimum(raw[:, :6], bound), -bound)
    return torch.cat([arm, raw[:, 6:].clamp(0.0, 1.0)], dim=-1)


class ScriptedPushPolicy:
    """`push_script.PushScript` as a policy of the push env: `policy(obs)` -> (N, 7) raw
    actions, `policy.reset(dones)` after each step. It reads simulator state, not `obs`. The
    step is taken from the MEASURED pose (`lead_compensated_delta`, D34), gripper closed."""

    def __init__(self, uenv, sim_state, lead_compensated_delta):
        import torch

        import push_script

        self.uenv, self.sim_state, self.lead = uenv, sim_state, lead_compensated_delta
        self.script = push_script.PushScript(uenv.num_envs, uenv.device)
        self.scale = torch.tensor(lab.ARM_ACTION_SCALE, device=uenv.device, dtype=torch.float32)

    def __call__(self, obs=None):
        import torch

        s = self.sim_state(self.uenv)
        term = self.uenv.command_manager.get_term(COMMAND)
        delta = self.script.delta(
            s["ee_pos"], s["ee_quat"], s["obj_pos"], term.ref_obj_pos_w, s["object_width"],
            term.command,
        )  # fmt: skip
        arm = self.uenv.action_manager.get_term(ARM_TERM)
        meas_pos, meas_quat = arm._compute_frame_pose()
        delta = self.lead(
            delta, arm._target_pos, arm._target_quat, meas_pos, meas_quat, arm._anchor
        )
        grip = torch.ones(delta.shape[0], 1, device=delta.device, dtype=delta.dtype)
        return torch.cat([delta / self.scale, grip], dim=-1)

    def reset(self, dones=None) -> None:
        self.script.reset(None if dones is None else dones.bool())


class Aggregate:
    """Every (observation, expert action) pair seen so far, on one device."""

    def __init__(self, capacity: int, obs_dim: int, device="cpu"):
        import torch

        self.obs = torch.zeros(capacity, obs_dim, device=device)
        self.act = torch.zeros(capacity, lab.ACTION_DIM, device=device)
        self.n = 0

    def add(self, obs, act) -> None:
        m = obs.shape[0]
        if self.n + m > self.obs.shape[0]:
            raise ValueError("the aggregate is full")
        self.obs[self.n : self.n + m].copy_(obs)
        self.act[self.n : self.n + m].copy_(act)
        self.n += m


def collect(iteration, reset, observe, step, expert, student, aggregate, steps, generator) -> dict:
    """One DAgger rollout: every env one episode from a reset, `steps` control steps.

    `reset()` starts the episodes; `observe()` -> (N, D) the student's input now; `step(a)`
    -> (N,) done flags; `expert(None)` -> raw labels at the CURRENT state (with `.reset`);
    `student(obs)` -> raw actions. Each env executes the expert's action with probability
    beta(iteration), drawn per env and step, else the student's; every state is labelled by
    the expert whoever acted. Call without autograd."""
    import torch

    reset()
    expert.reset()
    b = beta(iteration)
    by_expert = rows = 0
    for _ in range(steps):
        obs = observe()
        label = clamp_label(expert(None))
        take = torch.rand(obs.shape[0], device=obs.device, generator=generator) < b
        action = torch.where(take[:, None], label, student(obs))
        aggregate.add(obs, label)
        by_expert += int(take.sum())
        rows += obs.shape[0]
        expert.reset(step(action))
    return {"iteration": iteration, "beta": b, "rows": rows, "expert_steps": by_expert}


def fit(mean_of, parameters, aggregate, steps=FIT_STEPS, batch=BATCH, lr=LR, generator=None):
    """`steps` Adam steps of mean squared error between `mean_of(obs)` and the expert's action
    on uniform batches of the aggregate (a new optimiser, the weights carry on). Returns the
    mean loss of the last 100 steps (or of all, if fewer)."""
    import torch

    opt = torch.optim.Adam(list(parameters), lr=lr)
    n, dev = aggregate.n, aggregate.obs.device
    losses = []
    for _ in range(steps):
        idx = torch.randint(0, n, (batch,), device=dev, generator=generator)
        loss = torch.mean((mean_of(aggregate.obs[idx]) - aggregate.act[idx]) ** 2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    tail = losses[-100:]
    return sum(tail) / len(tail)


def run_dagger(collect_one, fit_one, save, iterations=ITERATIONS, log=print) -> list[dict]:
    """`iterations` rounds of collect -> fit -> save; one record per round."""
    out = []
    for i in range(iterations):
        rec = dict(collect_one(i))
        rec["loss"] = fit_one(i)
        rec.update(save(i))
        out.append(rec)
        log(f"PUSH_DISTILL_ITERATION: {rec}")
    return out
