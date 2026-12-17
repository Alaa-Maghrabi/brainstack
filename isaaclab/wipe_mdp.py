"""Terms of the wipe scene (`wipe_env.py`) — import ONLY after Kit has booted.

  * state       `sim_state` (the swept object as push's object, plus `normal_force` and
                `contact_force` from `force.py`), `tcp_local`
  * success     `track_progress` (a termination term that never terminates: the per-step
                bookkeeping of `wipe_lab.advance`), `tracker`, `covered_cells`,
                `covered_fraction`, `wipe_success`, `last_episode`
  * start state `make_start_state` (seed -> draw -> forward kinematics -> `WipeStartState`),
                `set_start_state`, `settle_start_state` (call it after EVERY change of the
                start state, before scoring), `restore`, `read_back`, and the reset event
                `reset_to_start_state`: every reset writes the SAME saved state
  * observations `object_pose_b`, `normal_force_obs`, `path_obs`

Frames as in `primitive_mdp.py`: the Franka root sits at its env origin with identity
rotation, so "root frame" = "env-local frame". Quaternions are (x, y, z, w).
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch  # noqa: E402

from isaaclab.utils.math import subtract_frame_transforms  # noqa: E402

import force  # noqa: E402
import primitive_lab as lab  # noqa: E402
import wipe_lab  # noqa: E402
from pour_mdp import _joint_ids, _t, tcp_action, tcp_pose_at  # noqa: E402, F401  (robot-only helpers)


# -------------------------------------------------------------------- state
def params_of(env) -> wipe_lab.WipeSceneParams:
    p = getattr(env, "_wipe_params", None)
    if p is None:
        p = env._wipe_params = wipe_lab.variant(env.cfg.variant)
    return p


def tcp_local(env) -> torch.Tensor:
    """(N, 3) TCP position, env-local."""
    return _t(env.scene["ee_frame"].data.target_pos_w)[:, 0, :] - _t(env.scene.env_origins)


def normal_force(env, reduce: str | None = None) -> torch.Tensor:
    """(N,) force the surface puts on the two fingertips along its normal: THE force of the
    wipe (`force.normal_force` on the filtered finger sensors; 0 for a just-reset env)."""
    p = params_of(env)
    return force.normal_force(
        env, p.surface_normal, reduce=reduce or p.force_reduce, require_filtered=True
    )


def sim_state(env) -> dict:
    """`primitive_eval.STATE_KEYS` with the swept OBJECT as the object, one row per env, world
    frame, plus `normal_force` (N,) for press, `friction_force` (N, 3), and `contact_force`
    (N, 3) for the log: the surface's whole force on the fingertips, normal + friction."""
    friction = force.friction_force(env)
    robot, obj, ee = env.scene["robot"], env.scene["object"], env.scene["ee_frame"]
    _, fingers = _joint_ids(env, robot)
    return {
        "ee_pos": _t(ee.data.target_pos_w)[..., 0, :],
        "ee_quat": _t(ee.data.target_quat_w)[..., 0, :],
        "gripper_width": _t(robot.data.joint_pos)[:, fingers].sum(-1),
        "gripper_closed": env.action_manager.get_term("gripper_action").closed,
        "obj_pos": _t(obj.data.root_pos_w)[:, :3],
        "obj_quat": _t(obj.data.root_quat_w),
        "object_width": torch.full((env.num_envs,), params_of(env).object_width, device=env.device),
        "normal_force": normal_force(env),
        "friction_force": friction,
        "contact_force": force.contact_force(env, require_filtered=True) + friction,
    }


# ------------------------------------------------------------------ success
def tracker(env) -> dict:
    """Per-env path bookkeeping of the running episode (`cells` (N, PATH_CELLS) bool,
    `along` and `ok` of the last step) and the cell count of the episode the last reset ended
    (`last_covered`)."""
    tr = getattr(env, "_wipe_tracker", None)
    if tr is None:
        n, dev = env.num_envs, env.device
        tr = env._wipe_tracker = {
            "step": -1,
            "cells": torch.zeros(n, wipe_lab.PATH_CELLS, dtype=torch.bool, device=dev),
            "along": torch.zeros(n, device=dev),
            "ok": torch.zeros(n, dtype=torch.bool, device=dev),
            "last_covered": torch.zeros(n, dtype=torch.long, device=dev),
        }
    return tr


def track_progress(env) -> torch.Tensor:
    """Termination term that never terminates. The termination manager calls it once per
    control step, after the physics and before any reset: here the path cells the TCP passed
    this step are marked covered when the normal force is in `cfg.success_force_band`."""
    tr = tracker(env)
    state = getattr(env, "wipe_start", None)
    if state is not None and tr["step"] != env.common_step_counter:
        tr["step"] = env.common_step_counter
        along, lateral = wipe_lab.path_progress(tcp_local(env), state.path_start, state.path_dir)
        tr["cells"], tr["ok"] = wipe_lab.advance(
            tr["cells"],
            tr["along"],
            tr["ok"],
            along,
            lateral,
            normal_force(env),
            state.path_length,
            env.cfg.success_force_band,
            params_of(env),
        )
        tr["along"] = along
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def covered_cells(env) -> torch.Tensor:
    """(N,) path cells (of `wipe_lab.PATH_CELLS`) passed with the normal force in the band."""
    return tracker(env)["cells"].sum(-1)


def covered_fraction(env) -> torch.Tensor:
    return wipe_lab.covered_fraction(covered_cells(env))


def wipe_success(env) -> torch.Tensor:
    """(N,) bool: in band over >= 80 % of the path (`cfg.success_force_band` is REQUIRED)."""
    return wipe_lab.wipe_success(covered_cells(env), env.cfg.success_force_band)


def last_episode(env) -> dict:
    """What the episode ended by the last reset reached: covered fraction and success, (N,).
    After an auto-reset the running tracker is already back at zero; this is its last value."""
    count = tracker(env)["last_covered"]
    return {
        "covered_fraction": wipe_lab.covered_fraction(count),
        "success": wipe_lab.wipe_success(count, env.cfg.success_force_band),
    }


# ------------------------------------------------------------- observations
def object_pose_b(env) -> torch.Tensor:
    robot, obj = env.scene["robot"], env.scene["object"]
    pos, quat = subtract_frame_transforms(
        _t(robot.data.root_pos_w),
        _t(robot.data.root_quat_w),
        _t(obj.data.root_pos_w)[:, :3],
        _t(obj.data.root_quat_w),
    )
    return torch.cat([pos, quat], dim=-1)


def normal_force_obs(env) -> torch.Tensor:
    """(N, 1) the wipe's normal force (N). 0 right after a reset, never the last episode's."""
    return normal_force(env)[:, None]


def path_obs(env) -> torch.Tensor:
    """(N, 2): how far along the path the TCP is (fraction of its length, clipped to [0, 1]),
    and the fraction of the path passed with the force in the band."""
    state = getattr(env, "wipe_start", None)
    if state is None:  # the manager probes the term before a reset
        return torch.zeros(env.num_envs, 2, device=env.device)
    along, _ = wipe_lab.path_progress(tcp_local(env), state.path_start, state.path_dir)
    return torch.stack(
        [torch.clamp(along / state.path_length, 0.0, 1.0), covered_fraction(env)], dim=-1
    )


# -------------------------------------------------------------- start state
def start_state(env) -> wipe_lab.WipeStartState:
    s = getattr(env, "wipe_start", None)
    if s is None:
        raise RuntimeError("the wipe env has no start state yet: reset it first")
    return s


def set_start_state(env, state: wipe_lab.WipeStartState) -> None:
    """The state every following reset restores. Before a SCORED episode use
    `settle_start_state`: the first step after a change can move the box."""
    if state.variant != env.cfg.variant:
        raise wipe_lab.WipeConfigError(
            f"start state {state.id} is of variant {state.variant!r}, the env of {env.cfg.variant!r}"
        )
    if state.path_length < wipe_lab.MIN_PATH_LENGTH - 1e-9:
        raise wipe_lab.WipeConfigError(f"start state {state.id}: path below 20 cm")
    env.wipe_start = state


def hold_action(env) -> torch.Tensor:
    """(N, 7) zero delta pose, gripper closed: the arm holds still."""
    a = torch.zeros(env.num_envs, lab.ACTION_DIM, device=env.device)
    a[:, 6] = 1.0
    return a


def settle_start_state(env, state: wipe_lab.WipeStartState | None = None, measure: bool = False):
    """Switch every env to `state` (None: keep the env's own, e.g. at a process's first reset)
    and make it ready for a scored episode: reset, one hold step, reset -> (obs, info, moved).

    For the arm runner: call it after EVERY start-state change and start scoring from the
    returned observation. `measure` also reports what the hold step moved (env 0)."""
    return wipe_lab.settle_start_state(
        env,
        hold_action(env),
        install=None if state is None else lambda: set_start_state(env, state),
        watch=(lambda: read_back(env)) if measure else None,
    )


def make_start_state(env, seed: int, split: str | None = None) -> wipe_lab.WipeStartState:
    """The start state of `seed`: the draw (seed alone) + the TCP pose from the simulator's
    forward kinematics. Save it (`wipe_lab.WipeStartStore`) and pass its id to every arm."""
    p = params_of(env)
    draw = wipe_lab.draw_start(seed, p, split or env.cfg.start_split)
    tcp_pos, tcp_quat = tcp_pose_at(env, draw.joint_pos)
    return wipe_lab.realise(draw, tcp_pos, tcp_quat, p)


def _defaults(env):
    """Mass and inertia the object was spawned with (inertia is rescaled with the mass)."""
    d = getattr(env, "_wipe_defaults", None)
    if d is None:
        obj = env.scene["object"]
        d = env._wipe_defaults = {
            "mass": _t(obj.data.body_mass).reshape(env.num_envs, -1).clone(),
            "inertia": _t(obj.data.body_inertia).reshape(env.num_envs, -1, 9).clone(),
        }
    return d


def restore(env, state: wipe_lab.WipeStartState, env_ids=None) -> None:
    """Write `state` into the simulator for `env_ids` (default: every env): arm joints at
    rest with their position targets there, fingers closed, the object, the surface, zero
    velocities, the object's mass."""
    dev = env.device
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=dev)
    ids = torch.as_tensor(env_ids, device=dev, dtype=torch.long)
    n = len(ids)
    origins = _t(env.scene.env_origins)[ids]
    robot, obj, surface = (env.scene[k] for k in ("robot", "object", "surface"))
    arm, fingers = _joint_ids(env, robot)

    def f32(x):
        return torch.tensor(x, device=dev, dtype=torch.float32)

    q = _t(robot.data.default_joint_pos)[ids].clone()
    q[:, arm + fingers] = f32(state.joint_pos)
    robot.write_joint_position_to_sim_index(position=q, env_ids=ids)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), env_ids=ids)
    robot.set_joint_position_target_index(target=q, env_ids=ids)

    for body, pos, quat in (
        (obj, state.object_pos, state.object_quat),
        (surface, state.surface_pos, state.surface_quat),
    ):
        pose = torch.cat([f32(pos)[None] + origins, f32(quat).expand(n, 4)], dim=-1)
        body.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        body.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros(n, 6, device=dev), env_ids=ids
        )

    d = _defaults(env)
    mass = float(state.dr["object_mass"])
    m0, i0 = d["mass"][ids], d["inertia"][ids]
    obj.set_masses_index(masses=torch.full_like(m0, mass), env_ids=ids)
    obj.set_inertias_index(inertias=i0 * (mass / m0)[..., None], env_ids=ids)


def read_back(env, env_id: int = 0) -> dict:
    """`wipe_lab.READBACK_KEYS` of env `env_id`, env-local, float64 numpy, read from the
    PhysX views themselves (not from the asset buffers the writes filled)."""
    import warp as wp

    robot, obj, surface = (env.scene[k] for k in ("robot", "object", "surface"))
    arm, fingers = _joint_ids(env, robot)
    origin = _t(env.scene.env_origins)[env_id].double().cpu().numpy()

    def np64(x):
        return wp.to_torch(x).double().cpu().numpy()

    q = np64(robot.root_view.get_dof_positions()).reshape(env.num_envs, -1)[env_id]
    obj_pose = np64(obj.root_view.get_transforms()).reshape(env.num_envs, 7)[env_id]
    surf_pose = np64(surface.root_view.get_transforms()).reshape(env.num_envs, 7)[env_id]
    return {
        "joint_pos": q[arm + fingers],
        "object_pos": obj_pose[:3] - origin,
        "object_quat": obj_pose[3:],
        "surface_pos": surf_pose[:3] - origin,
        "surface_quat": surf_pose[3:],
    }


def reset_to_start_state(env, env_ids):
    """Reset event: restore the env's ONE start state and restart the path bookkeeping of
    `env_ids`. The first reset finds the state: the saved one `cfg.start_state_id` (from
    `cfg.start_state_dir`), else the state made from `cfg.seed`, which is saved when a
    directory is configured."""
    wipe_lab.require_force_band(env.cfg.success_force_band)
    if getattr(env, "wipe_start", None) is None:
        cfg = env.cfg
        store = wipe_lab.WipeStartStore(cfg.start_state_dir) if cfg.start_state_dir else None
        if cfg.start_state_id is not None:
            if store is None:
                raise wipe_lab.WipeConfigError("start_state_id needs start_state_dir")
            state = store.load(cfg.start_state_id)
            if cfg.seed is not None and state.seed != int(cfg.seed):
                raise wipe_lab.WipeConfigError(
                    f"start state {state.id} was made from seed {state.seed}, the env has seed {cfg.seed}"
                )
        else:
            if cfg.seed is None:
                raise wipe_lab.WipeConfigError("the wipe env needs an explicit seed (cfg.seed)")
            state = make_start_state(env, int(cfg.seed))
            if store is not None:
                store.save(state)
        set_start_state(env, state)
    restore(env, env.wipe_start, env_ids)
    tr = tracker(env)
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    tr["last_covered"][ids] = tr["cells"][ids].sum(-1)
    tr["cells"][ids] = False
    tr["ok"][ids] = False  # the first step of an episode has no "previous step in band"
