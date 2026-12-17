"""Terms of the T7 stamp scene (`stamp_env.py`) — import ONLY after Kit has booted.

  * `spawn_stamp`       the stamp: several colliders under one rigid body
  * `sim_state`         `primitive_eval.STATE_KEYS` with the stamp as the held object, plus
                        `normal_force` + `force_source` from `force.HELD_STAMP_FORCE`
  * episodes            `set_episodes` (one seed per env), the reset event `reset_to_episode`
  * saved held starts   `make_start_state` (seed -> `start_states.HeldStartState`),
                        `set_start_states` (one per env, every later reset restores it),
                        `clean_reset` (use it before EVERY scored episode), `read_back`
  * success             `enable_success` (needs a passing known-load record), `begin_compound`,
                        `track_success` (a termination term that never terminates), `success`,
                        `last_episode`

Frames as in `primitive_mdp.py`; quaternions are (x, y, z, w).
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from isaaclab.sim import schemas  # noqa: E402
from isaaclab.sim.utils import (  # noqa: E402
    bind_physics_material,
    bind_visual_material,
    clone,
    create_prim,
    get_current_stage,
)
from isaaclab.utils.math import combine_frame_transforms, quat_apply  # noqa: E402

import force  # noqa: E402
import primitive_lab as lab  # noqa: E402
import stamp_lab  # noqa: E402
from pour_mdp import _joint_ids, _t, tcp_action  # noqa: E402, F401  (robot-only helpers)
from primitive_mdp import fresh_link_poses, hold_action  # noqa: E402, F401
from synergy import start_states  # noqa: E402

GRIP_SENSORS = ("grip_left", "grip_right")


# ------------------------------------------------------------------ spawner
@clone
def spawn_stamp(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """`stamp_env.StampSpawnCfg` -> an Xform with the rigid-body and mass APIs and one collider
    per part under `<prim>/geometry` (as `pour_mdp.spawn_vessel`; `@clone` adds the contact
    reports)."""
    p = stamp_lab.variant(cfg.variant)
    stage = get_current_stage()
    if stage.GetPrimAtPath(prim_path).IsValid():
        raise ValueError(f"A prim already exists at path: '{prim_path}'.")
    create_prim(
        prim_path, prim_type="Xform", translation=translation, orientation=orientation, stage=stage
    )
    geom = prim_path + "/geometry"
    create_prim(geom, prim_type="Xform", stage=stage)
    visual, physics = f"{geom}/visual_material", f"{geom}/physics_material"
    cfg.visual_material.func(visual, cfg.visual_material)
    cfg.physics_material.func(physics, cfg.physics_material)
    parts = [
        ("Cube", pos, [d / min(size) for d in size], {"size": min(size)})
        for size, pos in stamp_lab.stamp_boxes(p)
    ]
    if p.foot == "round":
        parts.append(("Sphere", (0.0, 0.0, p.ball_depth), None, {"radius": p.foot_radius}))
    for i, (kind, pos, scale, attributes) in enumerate(parts):
        path = f"{geom}/part_{i:02d}"
        create_prim(path, kind, translation=pos, scale=scale, attributes=attributes, stage=stage)
        schemas.define_collision_properties(path, cfg.collision_props, stage=stage)
        bind_visual_material(path, visual, stage=stage)
        bind_physics_material(path, physics, stage=stage)
    schemas.define_mass_properties(prim_path, cfg.mass_props, stage=stage)
    schemas.define_rigid_body_properties(prim_path, cfg.rigid_props, stage=stage)
    return stage.GetPrimAtPath(prim_path)


# -------------------------------------------------------------------- state
def params_of(env) -> stamp_lab.StampParams:
    """The variant's parameters (the feasibility check overrides the tilt range only)."""
    return getattr(env, "_stamp_params", None) or stamp_lab.variant(env.cfg.variant)


def press_force(env) -> torch.Tensor:
    """(N,) the load passed through the held stamp to the surface (N), T7's press force."""
    return stamp_lab.FORCE_SOURCE.read(env)


def sim_state(env) -> dict:
    robot, obj, ee = env.scene["robot"], env.scene["object"], env.scene["ee_frame"]
    _, fingers = _joint_ids(env, robot)
    state = {
        "ee_pos": _t(ee.data.target_pos_w)[..., 0, :],
        "ee_quat": _t(ee.data.target_quat_w)[..., 0, :],
        "gripper_width": _t(robot.data.joint_pos)[:, fingers].sum(-1),
        "gripper_closed": env.action_manager.get_term("gripper_action").closed,
        "obj_pos": _t(obj.data.root_pos_w)[:, :3],
        "obj_quat": _t(obj.data.root_quat_w),
        "object_width": torch.full((env.num_envs,), params_of(env).width, device=env.device),
    }
    return stamp_lab.FORCE_SOURCE.fill(state, env)


def grip_per_finger(env) -> torch.Tensor:
    """(N, 2) size of the normal force between each finger and the stamp (N)."""
    return torch.stack(
        [torch.linalg.norm(force.contact_force(env, (s,), True), dim=-1) for s in GRIP_SENSORS], -1
    )


def balance_force(env) -> torch.Tensor:
    """(N,) the surface force a stamp at rest must feel from everything ELSE acting on it: its
    weight + what it passes on to the fingers (normal + friction, vertical). A cross-check
    of `press_force` from other contacts; it holds only while the stamp does not accelerate."""
    on_fingers = force.contact_force(env, GRIP_SENSORS, True) + force.friction_force(
        env, GRIP_SENSORS
    )
    return stamp_mass(env) * abs(float(env.cfg.sim.gravity[2])) + on_fingers[:, 2]


def stamp_mass(env) -> torch.Tensor:
    return _t(env.scene["object"].data.body_mass).reshape(env.num_envs, -1)[:, 0].to(env.device)


# ------------------------------------------------------------- observations
def press_force_obs(env) -> torch.Tensor:
    return press_force(env)[:, None]


def task_obs(env) -> torch.Tensor:
    """(N, 5): axis x, axis y, angle, force_min, force_max."""
    task = getattr(env, "stamp_task", None)
    return torch.zeros(env.num_envs, 5, device=env.device) if task is None else task


# ----------------------------------------------------------------- episodes
def set_episodes(env, first_seed: int) -> None:
    """Env i restores the episode of seed `first_seed + i` from the next reset on."""
    p = params_of(env)
    eps = [stamp_lab.draw_episode(first_seed + i, p) for i in range(env.num_envs)]

    def f32(x):
        return torch.tensor(x, device=env.device, dtype=torch.float32)

    env.stamp_saved = None
    env.stamp_episodes = eps
    env.stamp_start = {
        "joint_pos": f32([e.joint_pos for e in eps]),
        "inhand_xz": f32([e.inhand_xz for e in eps]),
        "mass": f32([e.mass for e in eps]),
    }
    env.stamp_task = f32([(*e.axis_xy, e.angle, *e.band) for e in eps])


def set_start_states(env, states) -> None:
    """Env i restores the saved held start `states[i]` from the next reset on: fingers, stamp pose,
    mass, inertia and task as they were saved, nothing is drawn again."""
    p = params_of(env)
    states = list(states)
    if len(states) != env.num_envs:
        raise stamp_lab.StampConfigError(f"{len(states)} start states for {env.num_envs} envs")
    for s in states:
        stamp_lab.check_held_start(s, p)

    def f32(x):
        return torch.tensor(x, device=env.device, dtype=torch.float32)

    env.stamp_saved = {
        k: f32([getattr(s, k) for s in states])
        for k in (
            "joint_pos",
            "gripper_target",
            "object_pos",
            "object_quat",
            "object_mass",
            "object_inertia",
        )
    }
    env.stamp_episodes = states
    tilt, press = ([s.task[k] for s in states] for k in ("tilt", "press"))
    env.stamp_task = f32(
        [
            (t["axis_x"], t["axis_y"], t["angle"], f["force_min"], f["force_max"])
            for t, f in zip(tilt, press)
        ]
    )


def task_plan(env) -> dict:
    return stamp_lab.plan(*env.stamp_task.unbind(-1), params_of(env))


def _spawned(env):
    """Mass and inertia the stamp was spawned with (the inertia is rescaled with the mass)."""
    d = getattr(env, "_stamp_spawned", None)
    if d is None:
        obj = env.scene["object"]
        d = env._stamp_spawned = (
            _t(obj.data.body_mass).reshape(env.num_envs, -1).clone(),
            _t(obj.data.body_inertia).reshape(env.num_envs, -1, 9).clone(),
        )
    return d


def reset_to_episode(env, env_ids) -> None:
    """Reset event: the arm at the episode's joints at rest, the stamp between the fingers at
    the TCP (the fingers' target closed, the first step squeezes, as D20(a)), its mass, and the
    success bookkeeping of `env_ids` restarted with this pose as the tilt's reference."""
    if getattr(env, "stamp_task", None) is None:
        set_episodes(env, env.cfg.first_seed)
    p = params_of(env)
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    n = len(ids)
    robot, obj = env.scene["robot"], env.scene["object"]
    arm, fingers = _joint_ids(env, robot)
    saved = getattr(env, "stamp_saved", None)
    start = None if saved is not None else env.stamp_start

    q = _t(robot.data.default_joint_pos)[ids].clone()
    if saved is not None:
        q[:, arm + fingers] = saved["joint_pos"][ids]
    else:
        q[:, arm] = start["joint_pos"][ids]
        q[:, fingers] = p.width / 2 + p.finger_clearance
    robot.write_joint_position_to_sim_index(position=q, env_ids=ids)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), env_ids=ids)
    target = q.clone()
    target[:, fingers] = 0.0 if saved is None else saved["gripper_target"][ids][:, None]
    robot.set_joint_position_target_index(target=target, env_ids=ids)

    m0, i0 = _spawned(env)
    if saved is not None:
        origins = _t(env.scene.env_origins)[ids]
        write_stamp(env, saved["object_pos"][ids] + origins, saved["object_quat"][ids], ids)
        mass = saved["object_mass"][ids].to(m0.device)[:, None]
        inertia = saved["object_inertia"][ids].to(i0.device).reshape(n, 1, 9).expand_as(i0[ids])
    else:
        hand = fresh_link_poses(robot)[ids, robot.find_bodies(lab.HAND_BODY)[0][0]]
        offset = torch.tensor(lab.TCP_OFFSET, device=env.device, dtype=torch.float32).expand(n, 3)
        pos, quat = combine_frame_transforms(hand[:, :3], hand[:, 3:7], offset)
        local = torch.zeros(n, 3, device=env.device)
        local[:, 0], local[:, 2] = start["inhand_xz"][ids, 0], start["inhand_xz"][ids, 1]
        write_stamp(env, pos + quat_apply(quat, local), quat, ids)
        mass = start["mass"][ids].to(m0.device)[:, None]
        inertia = i0[ids] * (mass / m0[ids])[..., None]
    obj.set_masses_index(masses=mass.expand_as(m0[ids]).clone(), env_ids=ids)
    obj.set_inertias_index(inertias=inertia.clone(), env_ids=ids)

    ev = getattr(env, "_stamp_evaluator", None)
    if ev is None and env.cfg.use_committed_record:
        enable_success(env, stamp_lab.committed_record(p))
        ev = env._stamp_evaluator
    if ev is not None:
        env._stamp_last["success"][ids] = ev.both[ids]
        env._stamp_last["ever"][ids] = ev.ever[ids]
        ev.start(task_plan(env), _t(obj.data.root_quat_w), ids)


def write_stamp(env, pos_w, quat, ids=None) -> None:
    ids = torch.arange(env.num_envs, device=env.device) if ids is None else ids
    obj = env.scene["object"]
    obj.write_root_pose_to_sim_index(root_pose=torch.cat([pos_w, quat], -1), env_ids=ids)
    obj.write_root_velocity_to_sim_index(
        root_velocity=torch.zeros(len(ids), 6, device=env.device), env_ids=ids
    )


# -------------------------------------------------------- saved held starts (D47)
def clean_reset(env, first_finger: float = 1.0):
    """Reset for ONE scored episode -> (obs, info): reset, one step with the stamp out of the
    hand, one step with it beside ONE finger only (1 = left, -1 = right), reset. Overwrites
    `last_episode`: read it first. PhysX keeps finger-stamp contact state that no view shows; the
    two steps set it (D47):

      * out of the hand: a plain reset writes the fingers and the stamp together, so their contact
        never breaks and is carried into the next episode, where the stamp then slips more
      * beside one finger: the same read-back state settles in one of two places 0.6 mm apart.
        Which contact is made first influences it but does NOT fix it (23 of 56 restores of the D47
        run missed): a paired episode must check where it settled and reset again with the other
        finger first, as `franka_adapter.FrankaStampAdapter.restore` does"""
    out = env.reset()
    obj = env.scene["object"]
    for world_z, stamp_y in (
        (stamp_lab.CLEAR_LIFT, 0.0),
        (0.0, first_finger * stamp_lab.ONE_FINGER),
    ):
        quat = _t(obj.data.root_quat_w).clone()
        side = torch.zeros(env.num_envs, 3, device=env.device)
        side[:, 1] = stamp_y
        pos = _t(obj.data.root_pos_w)[:, :3] + quat_apply(quat, side)
        pos[:, 2] += world_z
        write_stamp(env, pos, quat)
        env.step(hold_action(env))
        out = env.reset()
    return out


def make_start_state(env, seed: int) -> start_states.HeldStartState:
    """The held start of `seed` (one env): its draw, put into the simulator by a reset, the
    fingers CLOSED on the stamp by hold steps, then read back from PhysX (a restore starts it at
    rest). Not validated here: `franka_adapter.FrankaStampAdapter.restore` does that.

    `settled` is still missing: the adapter fills it in from the first restore."""
    if env.num_envs != 1:
        raise stamp_lab.StampConfigError("make_start_state reads env 0 of a one-env scene")
    set_episodes(env, seed)
    clean_reset(env)
    for _ in range(stamp_lab.SETTLE_STEPS):
        env.step(hold_action(env))
    fields = stamp_lab.held_fields(env.stamp_episodes[0], params_of(env))
    return start_states.make_held_start(seed=seed, readback=read_back(env), **fields)


def read_back(env, env_id: int = 0) -> dict:
    """`start_states.HELD_KEYS` + `velocity` of env `env_id`, env-local, from the PhysX views
    themselves (not from the asset buffers the writes filled)."""
    import warp as wp

    robot, obj = env.scene["robot"], env.scene["object"]
    arm, fingers = _joint_ids(env, robot)
    n = env.num_envs

    def np64(x):
        return wp.to_torch(x).double().cpu().numpy().reshape(n, -1)[env_id]

    pose = np64(obj.root_view.get_transforms())
    targets = np64(robot.root_view.get_dof_position_targets())[fingers]
    if abs(targets[0] - targets[1]) > 1e-7:
        raise RuntimeError(f"the fingers have different targets {targets}")
    shapes = wp.to_torch(obj.root_view.get_material_properties()).double().cpu().numpy()
    return {
        "joint_pos": np64(robot.root_view.get_dof_positions())[arm + fingers],
        "gripper_target": float(targets[0]),
        "gripper_closed": bool(env.action_manager.get_term("gripper_action").closed[env_id]),
        "object_pos": pose[:3] - _t(env.scene.env_origins)[env_id].double().cpu().numpy(),
        "object_quat": pose[3:],
        "object_mass": float(np64(obj.root_view.get_masses())[0]),
        "object_inertia": np64(obj.root_view.get_inertias()),
        "object_friction": shapes.reshape(n, -1, 3)[env_id, :, :2],
        "velocity": np.concatenate(
            [np64(robot.root_view.get_dof_velocities()), np64(obj.root_view.get_velocities())]
        ),
    }


# ------------------------------------------------------------------ success
def enable_success(env, record: dict | None) -> None:
    """Turn force-based success on. Raises `ForceNotValidated` without a passing known-load
    record of this very stamp, surface and sensor."""
    env._stamp_evaluator = stamp_lab.StampEvaluator(
        env.num_envs, env.step_dt, params_of(env), record, like=torch.zeros(1, device=env.device)
    )
    off = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    env._stamp_last = {"success": off, "ever": off.clone()}


def evaluator(env) -> stamp_lab.StampEvaluator:
    ev = getattr(env, "_stamp_evaluator", None)
    if ev is None:
        raise stamp_lab.ForceNotValidated("force-based success is off: stamp_mdp.enable_success")
    return ev


def begin_compound(env, env_ids=None) -> None:
    """Press and tilt become co-active now: the tilt is measured from the stamp's present
    orientation and the in-band clock restarts. Without this call they are from the reset on."""
    quat = _t(env.scene["object"].data.root_quat_w).clone()
    evaluator(env).start(task_plan(env), quat, env_ids)


def track_success(env) -> torch.Tensor:
    """Termination term that never terminates: one evaluator step per control step."""
    ev = getattr(env, "_stamp_evaluator", None)
    if ev is not None and ev.plan is not None:
        ev.update(sim_state(env))
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def success(env) -> torch.Tensor:
    """(N,) bool: press and tilt hold together now."""
    return evaluator(env).success()


def last_episode(env) -> dict:
    """`success` (both at the last step) and `ever` of the episode the last reset ended."""
    evaluator(env)
    return env._stamp_last
