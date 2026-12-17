"""Terms of the T7 stamp scene (`stamp_env.py`) — import ONLY after Kit has booted.

  * `spawn_stamp`       the stamp: several colliders under one rigid body
  * `sim_state`         `primitive_eval.STATE_KEYS` with the stamp as the held object, plus
                        `normal_force` + `force_source` from `force.HELD_STAMP_FORCE`
  * episodes            `set_episodes` (one seed per env), the reset event `reset_to_episode`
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

    env.stamp_episodes = eps
    env.stamp_start = {
        "joint_pos": f32([e.joint_pos for e in eps]),
        "inhand_xz": f32([e.inhand_xz for e in eps]),
        "mass": f32([e.mass for e in eps]),
    }
    env.stamp_task = f32([(*e.axis_xy, e.angle, *e.band) for e in eps])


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
    start = env.stamp_start

    q = _t(robot.data.default_joint_pos)[ids].clone()
    q[:, arm] = start["joint_pos"][ids]
    q[:, fingers] = p.width / 2 + p.finger_clearance
    robot.write_joint_position_to_sim_index(position=q, env_ids=ids)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), env_ids=ids)
    target = q.clone()
    target[:, fingers] = 0.0
    robot.set_joint_position_target_index(target=target, env_ids=ids)

    hand = fresh_link_poses(robot)[ids, robot.find_bodies(lab.HAND_BODY)[0][0]]
    offset = torch.tensor(lab.TCP_OFFSET, device=env.device, dtype=torch.float32).expand(n, 3)
    pos, quat = combine_frame_transforms(hand[:, :3], hand[:, 3:7], offset)
    local = torch.zeros(n, 3, device=env.device)
    local[:, 0], local[:, 2] = start["inhand_xz"][ids, 0], start["inhand_xz"][ids, 1]
    write_stamp(env, pos + quat_apply(quat, local), quat, ids)

    m0, i0 = _spawned(env)
    mass = start["mass"][ids].to(m0.device)[:, None]
    obj.set_masses_index(masses=mass.expand_as(m0[ids]).clone(), env_ids=ids)
    obj.set_inertias_index(inertias=i0[ids] * (mass / m0[ids])[..., None], env_ids=ids)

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
