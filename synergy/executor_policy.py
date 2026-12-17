"""The distilled executor as a policy of ``compound_eval`` (T7, DECISIONS.md D47, D49(i)).

    net, _ = model.load_checkpoint("executor.pt")
    arms = factories(net, ("F1", "F2", "F3", "sequencing"), object_size, max_delta)
    compound_eval.evaluate(adapter, store, ids, arms, split="train", provenance=...)

One chunk of ``horizon`` steps at a time, executed whole. A new chunk is sampled when the last one
ran out AND when a stage starts. A stage with ONE primitive is sampled from that primitive alone
(``sample.sample``), whatever the arm. A stage with two is fused by the arm's operator
(``fusion.fuse``, F1 / F2 / F3); an arm without an operator refuses such a stage.

Observation: ``observation.build`` (``priv-v1``) of the adapter's ``SimState``, as the executor was
trained in ``isaaclab/stamp_prim_mdp.py``: the reference pose is the stamp's at the start of the
stage, ``contact_force`` the surface's force on the stamp, ``last_command`` what the adapter
applied (arm inside the env's bound, gripper 0 or 1).

Noise comes from a generator seeded by the start state, so every arm of one start draws from the
same stream. Weights: the stage's own (1 / number of primitives) unless ``weights`` names the
arm's; F1 needs a sum of 1, F2 and F3 only weights >= 0. This module chooses neither an operator
nor a weight.
"""

from __future__ import annotations

import numpy as np
import torch

from synergy import primitives
from synergy.executor import fusion, observation, sample

OPERATORS = ("F1", "F2", "F3")
GRIPPER_CLOSED_ABOVE = 0.5  # the adapter's threshold (franka_adapter._step_env)


class ExecutorPolicy:
    kind = "executor"
    action_frame = "held"  # chunks are deltas of the arm term's held target, sent as they are

    def __init__(self, net, operator, seed: int, object_size, max_delta, weights=None):
        if operator is not None and operator not in OPERATORS:
            raise ValueError(f"operator must be one of {OPERATORS} or None, got {operator!r}")
        if net.cfg.obs_dim != observation.OBS_DIM:
            raise ValueError(f"the executor reads {net.cfg.obs_dim} values, not priv-v1")
        self.net, self.operator, self.weights = net.eval(), operator, weights
        self.size = np.asarray(object_size, float).reshape(3)
        self.bound = np.asarray(max_delta, np.float32).reshape(6)
        self.generator = torch.Generator().manual_seed(int(seed))
        self.last = np.array(observation.RESET_COMMAND, np.float32)
        self.ref = self.names = self.chunk = None
        self.pos = 0

    def start_stage(self, stage, state) -> None:
        names = tuple(p for p in primitives.VOCAB if p in stage.params)
        if set(names) != set(stage.params) or not names:
            raise ValueError(f"unknown primitives in {sorted(stage.params)}")
        if len(names) > 1 and self.operator is None:
            raise ValueError(f"no fusion operator for the co-active stage {names}")
        own = self.weights if self.weights is not None and len(names) > 1 else stage.weights
        self.names = names
        self.w = [float(own[p]) for p in names]
        self.theta = torch.as_tensor(
            np.stack([primitives.pack_params({p: stage.params[p]}) for p in names])
        )
        self.ref = (np.array(state.obj_pos, float), np.array(state.obj_quat, float))
        self.chunk = None

    def observe(self, s) -> np.ndarray:
        """(1, OBS_DIM). The adapter's state is in the env's own frame = the robot root's."""

        def row(x):
            return np.asarray(x, float)[None]

        return observation.build(
            {
                "joint_pos": row(s.joint_pos),
                "joint_vel": row(s.joint_vel),
                "root_pos": np.zeros((1, 3)),
                "root_quat": np.array([[0.0, 0.0, 0.0, 1.0]]),
                "ee_pos": row(s.ee_pos),
                "ee_quat": row(s.ee_quat),
                "obj_pos": row(s.obj_pos),
                "obj_quat": row(s.obj_quat),
                "obj_size": row(self.size),
                "ref_obj_pos": row(self.ref[0]),
                "ref_obj_quat": row(self.ref[1]),
                "contact_force": row(s.contact_force),
                "last_command": row(self.last),
            }
        )

    def _plan(self, s) -> np.ndarray:
        dev = self.net.action_scale.device
        obs = torch.as_tensor(self.observe(s), device=dev)
        theta = self.theta.to(dev)
        if len(self.names) == 1:
            k = self.net.cfg.index(self.names[0])
            out = sample.sample(self.net, obs, k, theta, generator=self.generator)
        else:
            out = fusion.fuse(
                self.net, self.operator, obs, self.names, theta, self.w, generator=self.generator
            ).action
        return out[0].detach().cpu().numpy().astype(np.float32)

    def act(self, state) -> np.ndarray:
        if self.ref is None:
            raise RuntimeError("act() before start_stage()")
        if self.chunk is None or self.pos >= len(self.chunk):
            self.chunk, self.pos = self._plan(state), 0
        a = self.chunk[self.pos].copy()
        self.pos += 1
        a[:6] = np.clip(a[:6], -self.bound, self.bound)
        a[6] = float(a[6] > GRIPPER_CLOSED_ABOVE)
        self.last = a.copy()
        return a


def factories(net, arms, object_size, max_delta, weights=None) -> dict:
    """{arm: factory(start, dt)} for ``compound_eval.evaluate``. ``weights``: {arm: {primitive:
    weight}} for the co-active stage; an arm it does not name keeps the stage's own."""

    def make(arm):
        operator = arm if arm in OPERATORS else None
        own = (weights or {}).get(arm)
        return lambda start, dt: ExecutorPolicy(
            net, operator, start.seed, object_size, max_delta, own
        )

    return {arm: make(arm) for arm in arms}
