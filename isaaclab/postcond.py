"""Per-step post-conditions and the PLAN.md 4.9 columns for the compound scenes (pour, wipe).

Kit-free (numpy OR torch for the checks, numpy for the log). One place that says, at every
control step, which primitive post-conditions of PLAN.md 4.3 hold, and that lays them out
under the column names of PLAN.md 4.9 (`synergy/schema.py`):

    active_primitives (11,)  weights (11,)  params (P,)  postcond (11,)  task_done
    failure_injected  failure_type  conformal_set (11,)  surprise

  * `CHECKS` maps a primitive to its vectorised checker `fn(state, params, ref) -> (N,) bool`.
    Pour: transport (#5) and tilt (#10), from `primitive_eval`. Wipe: push (#7) and press (#11),
    here. All use the D9 constants of `synergy/primitives.py` unchanged; `register` adds more.
  * `evaluate(state, plan, refs)` -> {primitive: (N,) bool}, NOW, for every primitive of the
    plan, active or not. A checker has no memory: what it measures from is in `refs`.
  * `PressClock` is the one piece of memory press needs: for how long the normal force has
    been inside the band without a break. Its output is press's ref.
  * `EpisodeLog` collects one env's steps: `postcond` is masked by `active_primitives` and
    `task_done` is latched, as the schema demands; the unmasked values go to `raw_postcond`.
    `arrays()` passes `schema.validate_episode_arrays`.

`state` is a dict of per-env rows in ONE frame (`primitive_eval.STATE_KEYS`; press also reads
`normal_force`, (N,) newtons from `force.normal_force`); `plan` is
`{primitive: {param name: value}}` with `primitives.PARAMS` names; `refs` holds what a checker
measures from:

    tilt   ref_quat    the object's orientation when tilt became active
    push   ref_pos     the object's position when push became active
    press  in_band_s   `PressClock.update(...)`: seconds in band without a break, < 0 = out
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


def push_components(state: dict, params: dict, ref: dict):
    """(along, lateral) movement of the object (m) in the table plane since `ref['ref_pos']`,
    along and across the push direction (`primitives.Push.components` per row)."""
    if ref.get("ref_pos") is None:
        raise KeyError(
            "push needs refs['push']['ref_pos']: the object's position when push became active"
        )
    d = state["obj_pos"] - ref["ref_pos"]
    ux, uy = params["dir_x"], params["dir_y"]
    along = d[..., 0] * ux + d[..., 1] * uy
    lateral = ((d[..., 0] - along * ux) ** 2 + (d[..., 1] - along * uy) ** 2) ** 0.5
    return along, lateral


def _push(state: dict, params: dict, ref: dict):
    along, lateral = push_components(state, params, ref)
    dist = params["distance"]
    return (
        ~primitive_eval.held(state)
        & (abs(along - dist) <= primitives.TOL["push_rel"] * dist)
        & (lateral < primitives.TOL["push_lateral"])
    )


def in_band(force, f_lo, f_hi):
    """(N,) bool: f_lo <= force <= f_hi, both ends inside (`primitives.Press`)."""
    return (force >= f_lo) & (force <= f_hi)


def _press(state: dict, params: dict, ref: dict):
    if ref.get("in_band_s") is None:
        raise KeyError(
            "press needs refs['press']['in_band_s']: PressClock.update(...) of this step"
        )
    return in_band(state["normal_force"], params["force_min"], params["force_max"]) & (
        ref["in_band_s"] >= primitives.TOL["press_hold_s"] - 1e-9
    )


class PressClock:
    """Seconds the normal force has been inside the band WITHOUT A BREAK, per env: PLAN.md 4.3
    #11's ">= 0.5 s". The first in-band sample reads 0 s (as `primitives.Press`: the time from
    the first in-band sample to now); a sample outside the band reads -dt and restarts it.
    Call `update` once per control step, `reset` when press becomes active again."""

    def __init__(self, dt: float):
        self.dt = float(dt)
        self.count = None  # (N,) consecutive in-band samples, this one included

    def reset(self) -> None:
        self.count = None

    def update(self, force, f_lo, f_hi) -> dict:
        ok = in_band(force, f_lo, f_hi)
        ok = ok.long() if primitive_eval._is_torch(ok) else np.asarray(ok).astype(np.int64)
        self.count = ok if self.count is None else (self.count + 1) * ok
        return {"in_band_s": (self.count - 1) * self.dt}


CHECKS = {"transport": _transport, "tilt": _tilt, "push": _push, "press": _press}


def register(primitive: str, fn) -> None:
    """Add (or replace) a checker `fn(state, params, ref) -> (N,) bool`."""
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
    """{primitive: (N,) error} in the checker's unit (transport m, tilt rad, push m along
    the direction, press N outside the band): diagnostics."""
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
    if "push" in plan:
        along, _ = push_components(state, plan["push"], refs.get("push", {}))
        out["push"] = abs(along - plan["push"]["distance"])
    if "press" in plan:
        f, lo, hi = state["normal_force"], plan["press"]["force_min"], plan["press"]["force_max"]
        out["press"] = (lo - f) * (f < lo) + (f - hi) * (f > hi)
    return out


def state_row(
    joint_pos, joint_vel, ee_pos, ee_quat, gripper_width, obj_pos, obj_quat, obj_lin_vel,
    contact_force=(0.0, 0.0, 0.0), origin=(0.0, 0.0, 0.0),
) -> np.ndarray:  # fmt: skip
    """The (39,) `observation.state` row of the schema (env-local positions). `contact_force`
    is zero where a scene has no contact sensor (pour); the wipe scene passes
    `force.contact_force`, the surface's force on the fingertips."""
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
