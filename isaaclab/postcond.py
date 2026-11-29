"""Per-step post-conditions and the PLAN.md 4.9 columns for the compound scenes (pour, wipe).

Kit-free (numpy OR torch for the checks, numpy for the log). One place that says, at every
control step, which primitive post-conditions of PLAN.md 4.3 hold, and that lays them out
under the column names of PLAN.md 4.9 (`synergy/schema.py`):

    active_primitives (11,)  weights (11,)  params (P,)  postcond (11,)  task_done
    failure_injected  failure_type  conformal_set (11,)  surprise

  * `CHECKS` maps a primitive to its vectorised checker `fn(state, params, ref) -> (N,) bool`.
    Here: transport (#5) and tilt (#10), from `primitive_eval` (the D9 constants of
    `synergy/primitives.py`). The wipe scene adds press (#11) and push (#7) with `register`.
  * `evaluate(state, plan, refs)` -> {primitive: (N,) bool}, NOW (no memory), for every
    primitive of the plan, active or not.
  * `EpisodeLog` collects one env's steps: `postcond` is masked by `active_primitives` and
    `task_done` is latched, as the schema demands; the unmasked values go to `raw_postcond`.
    `arrays()` passes `schema.validate_episode_arrays`.

`state` is a dict of per-env rows in ONE frame (`primitive_eval.STATE_KEYS`); `plan` is
`{primitive: {param name: value}}` with `primitives.PARAMS` names; `refs` holds what a checker
measures from (tilt: `ref_quat`, the object's orientation when tilt became active).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import primitive_eval  # noqa: E402
from synergy import primitives, schema  # noqa: E402

COLUMNS = schema.EXTRA_COLUMNS  # the PLAN.md 4.9 per-step column names
NV = len(primitives.VOCAB)


def _rows(like, values):
    """`values` (a flat list of floats or per-env rows) as an (N, k) array of `like`'s kind."""
    n = like.shape[0]
    if primitive_eval._is_torch(like):
        import torch

        cols = [
            v.to(like.device, like.dtype)
            if torch.is_tensor(v)
            else torch.full((n,), float(v), device=like.device, dtype=like.dtype)
            for v in values
        ]
        return torch.stack(cols, -1)
    return np.stack([np.broadcast_to(np.asarray(v, dtype=float), (n,)) for v in values], -1)


def _transport(state: dict, params: dict, ref: dict):
    target = _rows(state["obj_pos"], [params[k] for k in ("target_x", "target_y", "target_z")])
    return primitive_eval.success("transport", state, target)


def _tilt(state: dict, params: dict, ref: dict):
    if ref.get("ref_quat") is None:
        raise KeyError(
            "tilt needs refs['tilt']['ref_quat']: the orientation when tilt became active"
        )
    p = _rows(state["obj_pos"], [params[k] for k in ("axis_x", "axis_y", "angle")])
    return primitive_eval.success("tilt", state, p, ref["ref_quat"])


CHECKS = {"transport": _transport, "tilt": _tilt}


def register(primitive: str, fn) -> None:
    """Add a checker `fn(state, params, ref) -> (N,) bool` (the wipe scene: press, push)."""
    if primitive not in primitives.VOCAB:
        raise KeyError(f"{primitive!r} is not in the primitive vocabulary {primitives.VOCAB}")
    CHECKS[primitive] = fn


def evaluate(state: dict, plan: dict, refs: dict | None = None) -> dict:
    """{primitive: (N,) bool} for every primitive of `plan`: its post-condition NOW."""
    refs = refs or {}
    out = {}
    for prim, params in plan.items():
        if prim not in CHECKS:
            raise KeyError(f"no post-condition checker for {prim!r}; have {sorted(CHECKS)}")
        out[prim] = CHECKS[prim](state, params, refs.get(prim, {}))
    return out


def errors(state: dict, plan: dict, refs: dict | None = None) -> dict:
    """{primitive: (N,) error} in the checker's unit (transport m, tilt rad): diagnostics."""
    refs = refs or {}
    out = {}
    if "transport" in plan:
        t = plan["transport"]
        target = _rows(state["obj_pos"], [t[k] for k in ("target_x", "target_y", "target_z")])
        out["transport"] = primitive_eval.error("transport", state, target)
    if "tilt" in plan:
        t = plan["tilt"]
        p = _rows(state["obj_pos"], [t[k] for k in ("axis_x", "axis_y", "angle")])
        out["tilt"] = primitive_eval.error("tilt", state, p, refs["tilt"]["ref_quat"])
    return out


def state_row(
    joint_pos, joint_vel, ee_pos, ee_quat, gripper_width, obj_pos, obj_quat, obj_lin_vel,
    contact_force=(0.0, 0.0, 0.0), origin=(0.0, 0.0, 0.0),
) -> np.ndarray:  # fmt: skip
    """The (39,) `observation.state` row of the schema (env-local positions). `contact_force`
    is zero where a scene has no contact sensor (pour)."""
    s = primitives.SimState(
        t=0.0,
        ee_pos=np.asarray(ee_pos, dtype=float),
        ee_quat=np.asarray(ee_quat, dtype=float),
        gripper_width=float(gripper_width),
        gripper_closed=True,
        obj_pos=np.asarray(obj_pos, dtype=float),
        obj_quat=np.asarray(obj_quat, dtype=float),
        obj_lin_vel=np.asarray(obj_lin_vel, dtype=float),
        contact_force=np.asarray(contact_force, dtype=float),
        joint_pos=np.asarray(joint_pos, dtype=float),
        joint_vel=np.asarray(joint_vel, dtype=float),
    )
    return schema.state_vector(s, origin)


class EpisodeLog:
    """One env's episode under the schema's column names. Append once per control step."""

    def __init__(self):
        self._rows = {k: [] for k in schema.FEATURES}
        self._raw = []
        self._extras = {}
        self._done = False

    def __len__(self) -> int:
        return len(self._rows["task_done"])

    def append(
        self,
        *,
        state,
        action,
        active,
        plan: dict,
        postcond: dict,
        task_done: bool,
        weights: dict | None = None,
        extras: dict | None = None,
    ) -> None:
        """`active`: the primitives driving this step. `plan`: parameters of every primitive of
        the task (only the active ones are written to `params`). `postcond`: {primitive: bool}
        NOW, active or not. `task_done`: the task's success NOW; the column latches it.
        `weights`: fusion weight per active primitive (default 1 each)."""
        active = tuple(active)
        unknown = [p for p in active if p not in plan]
        if unknown:
            raise KeyError(f"active primitives {unknown} have no parameters in the plan")
        weights = {p: 1.0 for p in active} if weights is None else dict(weights)
        if set(weights) != set(active):
            raise ValueError(
                f"weights {sorted(weights)} do not match the active set {sorted(active)}"
            )
        raw = np.zeros(NV, dtype=np.float32)
        for prim, ok in postcond.items():
            raw[primitives.VOCAB.index(prim)] = float(bool(ok))
        act = primitives.multi_hot(active)
        self._done = self._done or bool(task_done)
        r = self._rows
        r["observation.state"].append(np.asarray(state, dtype=np.float32))
        r["action"].append(np.asarray(action, dtype=np.float32))
        r["active_primitives"].append(act)
        r["weights"].append(primitives.weights_vec(weights))
        r["params"].append(primitives.pack_params({p: plan[p] for p in active}))
        r["postcond"].append(raw * act)
        r["task_done"].append(self._done)
        r["failure_injected"].append(False)
        r["failure_type"].append(0)
        r["conformal_set"].append(np.full(NV, np.nan, dtype=np.float32))
        r["surprise"].append(np.nan)
        self._raw.append(raw)
        for k, v in (extras or {}).items():
            self._extras.setdefault(k, []).append(np.asarray(v))

    def arrays(self) -> dict:
        """The schema's columns, (T, ...) numpy arrays in the schema's dtypes."""
        out = {}
        for key, ft in schema.FEATURES.items():
            out[key] = np.asarray(self._rows[key], dtype=ft["dtype"])
        return out

    def raw_postcond(self) -> np.ndarray:
        """(T, 11) post-conditions NOT masked by the active set (0 for primitives off the plan)."""
        return np.asarray(self._raw, dtype=np.float32)

    def extras(self) -> dict:
        return {k: np.stack(v) for k, v in self._extras.items()}

    def validate(self) -> None:
        schema.validate_episode_arrays(self.arrays())
