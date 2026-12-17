"""Terms of the pour scene (`pour_env.py`) — import ONLY after Kit has booted.

  * spawner     `spawn_vessel`: the cup / bowl prism from cuboid colliders under one rigid body
  * state       `sim_state` (the cup as the held object, for `primitive_eval` / `postcond`),
                `bead_state`, `beads_in_bowl`, `bead_counts`, `pour_success`
  * start state `make_start_state` (seed -> draw -> forward kinematics -> `PourStartState`),
                `set_start_state`, `restore`, `read_back`, and the reset event
                `reset_to_start_state`: every reset writes the SAME saved state
  * observations `cup_pose_b`, `bowl_pose_b`, `bead_fraction_obs`
  * scripted    `tcp_action`: a proportional task-space controller towards a TCP pose

Frames as in `primitive_mdp.py`: the Franka root sits at its env origin with identity
rotation, so "root frame" = "env-local frame". Quaternions are (x, y, z, w).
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
from isaaclab.utils.math import (  # noqa: E402
    combine_frame_transforms,
    compute_pose_error,
    subtract_frame_transforms,
)

import pour_lab  # noqa: E402
import primitive_lab as lab  # noqa: E402
from primitive_mdp import fresh_link_poses, lead_compensated_delta  # noqa: E402


def _t(x):
    return x.torch if hasattr(x, "torch") else x


# ------------------------------------------------------------------ spawner
@clone
def spawn_vessel(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """`pour_env.VesselCfg` -> an Xform with the rigid-body and mass APIs and one Cube
    collider per part of `pour_lab.vessel_parts` under `<prim>/geometry` (the layout of
    Isaac Lab's own shape spawners)."""
    stage = get_current_stage()
    if stage.GetPrimAtPath(prim_path).IsValid():
        raise ValueError(f"A prim already exists at path: '{prim_path}'.")
    create_prim(
        prim_path, prim_type="Xform", translation=translation, orientation=orientation, stage=stage
    )
    geom = prim_path + "/geometry"
    create_prim(geom, prim_type="Xform", stage=stage)
    visual = physics = None
    if cfg.visual_material is not None:
        visual = cfg.visual_material_path
        visual = visual if visual.startswith("/") else f"{geom}/{visual}"
        cfg.visual_material.func(visual, cfg.visual_material)
    if cfg.physics_material is not None:
        physics = cfg.physics_material_path
        physics = physics if physics.startswith("/") else f"{geom}/physics_{physics}"
        cfg.physics_material.func(physics, cfg.physics_material)
    parts = pour_lab.vessel_parts(
        cfg.sides, cfg.inner_radius, cfg.wall, cfg.floor, cfg.height, cfg.spout_angle
    )
    for i, (size, pos, quat) in enumerate(parts):
        path = f"{geom}/part_{i:02d}"
        edge = min(size)
        create_prim(
            path,
            "Cube",
            translation=pos,
            orientation=quat,
            scale=[d / edge for d in size],
            attributes={"size": edge},
            stage=stage,
        )
        if cfg.collision_props is not None:
            schemas.define_collision_properties(path, cfg.collision_props, stage=stage)
        if visual is not None:
            bind_visual_material(path, visual, stage=stage)
        if physics is not None:
            bind_physics_material(path, physics, stage=stage)
    if cfg.mass_props is not None:
        schemas.define_mass_properties(prim_path, cfg.mass_props, stage=stage)
    if cfg.rigid_props is not None:
        schemas.define_rigid_body_properties(prim_path, cfg.rigid_props, stage=stage)
    return stage.GetPrimAtPath(prim_path)


# -------------------------------------------------------------------- state
def params_of(env) -> pour_lab.PourSceneParams:
    p = getattr(env, "_pour_params", None)
    if p is None:
        p = env._pour_params = pour_lab.variant(env.cfg.variant)
    return p


def _joint_ids(env, robot):
    ids = getattr(env, "_pour_joint_ids", None)
    if ids is None:
        arm, _ = robot.find_joints(lab.ARM_JOINTS)
        fingers, _ = robot.find_joints(lab.FINGER_JOINTS)
        ids = env._pour_joint_ids = ([int(i) for i in arm], [int(i) for i in fingers])
    return ids


def sim_state(env) -> dict:
    """`primitive_eval.STATE_KEYS` with the CUP as the held object, one row per env, world frame."""
    robot, cup, ee = env.scene["robot"], env.scene["cup"], env.scene["ee_frame"]
    _, fingers = _joint_ids(env, robot)
    return {
        "ee_pos": _t(ee.data.target_pos_w)[..., 0, :],
        "ee_quat": _t(ee.data.target_quat_w)[..., 0, :],
        "gripper_width": _t(robot.data.joint_pos)[:, fingers].sum(-1),
        "gripper_closed": env.action_manager.get_term("gripper_action").closed,
        "obj_pos": _t(cup.data.root_pos_w)[:, :3],
        "obj_quat": _t(cup.data.root_quat_w),
        "object_width": torch.full((env.num_envs,), params_of(env).cup_width, device=env.device),
    }


def bead_state(env) -> dict:
    """World-frame bead positions (N, B, 3) and speeds (N, B), and the bowl's pose."""
    beads, bowl = env.scene["beads"], env.scene["bowl"]
    return {
        "bead_pos": _t(beads.data.body_link_pos_w),
        "bead_speed": torch.linalg.norm(_t(beads.data.body_com_lin_vel_w), dim=-1),
        "bowl_pos": _t(bowl.data.root_pos_w)[:, :3],
        "bowl_quat": _t(bowl.data.root_quat_w),
    }


def beads_in_bowl(env, at_rest: bool = True) -> torch.Tensor:
    """(N, B) bool per bead prim (parked beads included: they are never in the bowl)."""
    s = bead_state(env)
    return pour_lab.beads_in_bowl(
        s["bead_pos"],
        s["bowl_pos"],
        s["bowl_quat"],
        params_of(env),
        s["bead_speed"] if at_rest else None,
    )


def bead_counts(env, at_rest: bool = True) -> torch.Tensor:
    """(N,) beads of the start state that are inside the bowl volume now."""
    return pour_lab.bead_count(beads_in_bowl(env, at_rest), start_state(env).num_beads)


def pour_success(env) -> torch.Tensor:
    """(N,) bool: fraction of beads in the bowl >= `cfg.success_bead_fraction` (REQUIRED)."""
    return pour_lab.pour_success(
        bead_counts(env), start_state(env).num_beads, env.cfg.success_bead_fraction
    )


# ------------------------------------------------------------- observations
def _pose_b(env, name: str) -> torch.Tensor:
    robot, obj = env.scene["robot"], env.scene[name]
    pos, quat = subtract_frame_transforms(
        _t(robot.data.root_pos_w),
        _t(robot.data.root_quat_w),
        _t(obj.data.root_pos_w)[:, :3],
        _t(obj.data.root_quat_w),
    )
    return torch.cat([pos, quat], dim=-1)


def cup_pose_b(env) -> torch.Tensor:
    return _pose_b(env, "cup")


def bowl_pose_b(env) -> torch.Tensor:
    return _pose_b(env, "bowl")


def bead_fraction_obs(env) -> torch.Tensor:
    """(N, 1) fraction of the start state's beads at rest inside the bowl volume."""
    if getattr(env, "pour_start", None) is None:  # the manager probes the term before a reset
        return torch.zeros(env.num_envs, 1, device=env.device)
    return (bead_counts(env).float() / env.pour_start.num_beads)[:, None]


# -------------------------------------------------------------- start state
def start_state(env) -> pour_lab.PourStartState:
    s = getattr(env, "pour_start", None)
    if s is None:
        raise RuntimeError("the pour env has no start state yet: reset it first")
    return s


def set_start_state(env, state: pour_lab.PourStartState) -> None:
    """The state every following reset restores."""
    if state.variant != env.cfg.variant:
        raise pour_lab.PourConfigError(
            f"start state {state.id} is of variant {state.variant!r}, the env of {env.cfg.variant!r}"
        )
    if state.num_beads > params_of(env).max_beads:
        raise pour_lab.PourConfigError(f"start state {state.id} has more beads than the scene")
    env.pour_start = state


def tcp_pose_at(env, joint_pos, env_id: int = 0):
    """Env-local TCP pose (numpy pos (3,), quat (4,)) at `joint_pos` (7 arm + 2 fingers).
    WRITES the joints of env `env_id`: call it only on the way into a reset."""
    robot = env.scene["robot"]
    arm, fingers = _joint_ids(env, robot)
    ids = torch.tensor([env_id], device=env.device, dtype=torch.long)
    q = _t(robot.data.default_joint_pos)[ids].clone()
    q[:, arm + fingers] = torch.tensor(joint_pos, device=env.device, dtype=torch.float32)
    robot.write_joint_position_to_sim_index(position=q, env_ids=ids)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), env_ids=ids)
    hand = fresh_link_poses(robot)[ids, robot.find_bodies(lab.HAND_BODY)[0][0]]
    offset = torch.tensor(lab.TCP_OFFSET, device=env.device, dtype=torch.float32)[None]
    pos, quat = combine_frame_transforms(hand[:, :3], hand[:, 3:7], offset)
    pos = pos - _t(env.scene.env_origins)[ids]
    return pos[0].double().cpu().numpy(), quat[0].double().cpu().numpy()


def make_start_state(env, seed: int, split: str | None = None) -> pour_lab.PourStartState:
    """The start state of `seed`: the draw (seed alone) + the TCP pose from the simulator's
    forward kinematics. Save it (`pour_lab.PourStartStore`) and pass its id to every arm."""
    p = params_of(env)
    draw = pour_lab.draw_start(seed, p, split or env.cfg.start_split)
    tcp_pos, tcp_quat = tcp_pose_at(env, draw.joint_pos)
    return pour_lab.realise(draw, tcp_pos, tcp_quat, p)


def _defaults(env):
    """Mass and inertia the assets were spawned with (inertia is rescaled with the mass)."""
    d = getattr(env, "_pour_defaults", None)
    if d is None:
        cup, beads = env.scene["cup"], env.scene["beads"]
        d = env._pour_defaults = {
            "cup_mass": _t(cup.data.body_mass).reshape(env.num_envs, -1).clone(),
            "cup_inertia": _t(cup.data.body_inertia).reshape(env.num_envs, -1, 9).clone(),
            "bead_mass": _t(beads.data.body_mass).reshape(env.num_envs, -1).clone(),
            "bead_inertia": _t(beads.data.body_inertia).reshape(env.num_envs, -1, 9).clone(),
        }
    return d


def restore(env, state: pour_lab.PourStartState, env_ids=None) -> None:
    """Write `state` into the simulator for `env_ids` (default: every env): arm and finger
    joints at rest with the fingers' position target closed, the cup, the bowl, the beads
    (unused ones parked), zero velocities, cup and bead masses."""
    p = params_of(env)
    dev = env.device
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=dev)
    ids = torch.as_tensor(env_ids, device=dev, dtype=torch.long)
    n = len(ids)
    origins = _t(env.scene.env_origins)[ids]
    robot, cup, bowl, beads = (env.scene[k] for k in ("robot", "cup", "bowl", "beads"))
    arm, fingers = _joint_ids(env, robot)

    def f32(x):
        return torch.tensor(x, device=dev, dtype=torch.float32)

    q = _t(robot.data.default_joint_pos)[ids].clone()
    q[:, arm + fingers] = f32(state.joint_pos)
    robot.write_joint_position_to_sim_index(position=q, env_ids=ids)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), env_ids=ids)
    target = q.clone()
    target[:, fingers] = 0.0  # closed: the first control step squeezes the cup
    robot.set_joint_position_target_index(target=target, env_ids=ids)

    for obj, pos, quat in (
        (cup, state.cup_pos, state.cup_quat),
        (bowl, state.bowl_pos, state.bowl_quat),
    ):
        pose = torch.cat([f32(pos)[None] + origins, f32(quat).expand(n, 4)], dim=-1)
        obj.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        obj.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros(n, 6, device=dev), env_ids=ids
        )

    local = pour_lab.parked_positions(p)
    local[: state.num_beads] = np.asarray(state.bead_pos, dtype=float)
    poses = torch.zeros(n, p.max_beads, 7, device=dev)
    poses[..., :3] = f32(local)[None] + origins[:, None, :]
    poses[..., 6] = 1.0
    beads.write_body_pose_to_sim_index(body_poses=poses, env_ids=ids)
    beads.write_body_velocity_to_sim_index(
        body_velocities=torch.zeros(n, p.max_beads, 6, device=dev), env_ids=ids
    )

    d = _defaults(env)
    cup_mass, bead_mass = float(state.dr["cup_mass"]), float(state.dr["bead_mass"])
    m0, i0 = d["cup_mass"][ids], d["cup_inertia"][ids]
    cup.set_masses_index(masses=torch.full_like(m0, cup_mass), env_ids=ids)
    cup.set_inertias_index(inertias=i0 * (cup_mass / m0)[..., None], env_ids=ids)
    beads.set_masses_index(masses=torch.full_like(d["bead_mass"][ids], bead_mass), env_ids=ids)
    _set_bead_inertias(beads, d["bead_inertia"] * (bead_mass / d["bead_mass"])[..., None])


def _set_bead_inertias(beads, inertias: torch.Tensor) -> None:
    """Full (N, B, 9) inertias into PhysX. `RigidObjectCollection.set_inertias_index` of
    Isaac Lab v3.0.0-beta2.patch1 arranges its (N, B, 9) buffer with the 2-D helper and PhysX
    refuses the result ("expected total size 180, received 20"), so the view is fed directly
    with the 3-D arrangement. One start state serves every env, so all of them are written."""
    import warp as wp

    data = wp.from_torch(inertias.detach().cpu().contiguous().float(), dtype=wp.float32)
    ordered = beads.reshape_data_to_view_3d(data, 9, device="cpu")
    view_ids = beads._env_body_ids_to_view_ids(
        beads._resolve_env_ids(None), beads._resolve_body_ids(None), device="cpu"
    )
    beads.root_view.set_inertias(ordered, indices=view_ids)


def read_back(env, env_id: int = 0) -> dict:
    """`pour_lab.READBACK_KEYS` of env `env_id`, env-local, float64 numpy, read from the
    PhysX views themselves (not from the asset buffers the writes filled)."""
    import warp as wp

    robot, cup, bowl, beads = (env.scene[k] for k in ("robot", "cup", "bowl", "beads"))
    arm, fingers = _joint_ids(env, robot)
    origin = _t(env.scene.env_origins)[env_id].double().cpu().numpy()
    n_beads = start_state(env).num_beads

    def np64(x):
        return wp.to_torch(x).double().cpu().numpy()

    q = np64(robot.root_view.get_dof_positions()).reshape(env.num_envs, -1)[env_id]
    cup_pose = np64(cup.root_view.get_transforms()).reshape(env.num_envs, 7)[env_id]
    bowl_pose = np64(bowl.root_view.get_transforms()).reshape(env.num_envs, 7)[env_id]
    raw = beads.root_view.get_transforms().view(wp.transformf)
    bead_pose = np64(beads.reshape_view_to_data_2d(raw, device=str(env.device))).reshape(
        env.num_envs, -1, 7
    )[env_id]
    return {
        "joint_pos": q[arm + fingers],
        "cup_pos": cup_pose[:3] - origin,
        "cup_quat": cup_pose[3:],
        "bowl_pos": bowl_pose[:3] - origin,
        "bowl_quat": bowl_pose[3:],
        "bead_pos": bead_pose[:n_beads, :3] - origin,
    }


def reset_to_start_state(env, env_ids):
    """Reset event: restore the env's ONE start state. The first reset finds it: the saved
    state `cfg.start_state_id` (from `cfg.start_state_dir`), else the state made from
    `cfg.seed`, which is saved when a directory is configured."""
    pour_lab.require_bead_fraction(env.cfg.success_bead_fraction)
    if getattr(env, "pour_start", None) is None:
        cfg = env.cfg
        store = pour_lab.PourStartStore(cfg.start_state_dir) if cfg.start_state_dir else None
        if cfg.start_state_id is not None:
            if store is None:
                raise pour_lab.PourConfigError("start_state_id needs start_state_dir")
            state = store.load(cfg.start_state_id)
            if cfg.seed is not None and state.seed != int(cfg.seed):
                raise pour_lab.PourConfigError(
                    f"start state {state.id} was made from seed {state.seed}, the env has seed {cfg.seed}"
                )
        else:
            if cfg.seed is None:
                raise pour_lab.PourConfigError("the pour env needs an explicit seed (cfg.seed)")
            state = make_start_state(env, int(cfg.seed))
            if store is not None:
                store.save(state)
        set_start_state(env, state)
    restore(env, env.pour_start, env_ids)


# ----------------------------------------------------------------- scripted
def tcp_action(
    env, tcp_pos, tcp_quat, max_dpos: float, max_drot: float, gripper: float = 1.0
) -> torch.Tensor:
    """(N, 7) RAW actions of a proportional task-space controller towards the env-local TCP
    pose (`tcp_pos` (N, 3), `tcp_quat` (N, 4)): the pose error, capped, through the env's own
    delta-pose action. Not a policy: the scene check tracks its scripted reference with it.
    The step is taken from the MEASURED pose (`lead_compensated_delta`): added to the held
    target of D34 as it is, the error would integrate and the arm overshoot."""
    ee = env.scene["ee_frame"]
    pos = _t(ee.data.target_pos_w)[:, 0, :] - _t(env.scene.env_origins)
    quat = _t(ee.data.target_quat_w)[:, 0, :]
    dpos, drot = compute_pose_error(pos, quat, tcp_pos, tcp_quat)
    dpos = dpos * torch.clamp(
        max_dpos / torch.clamp(torch.linalg.norm(dpos, dim=-1, keepdim=True), min=1e-9), max=1.0
    )
    drot = drot * torch.clamp(
        max_drot / torch.clamp(torch.linalg.norm(drot, dim=-1, keepdim=True), min=1e-9), max=1.0
    )
    arm = env.action_manager.get_term("arm_action")
    held = arm.hold_state()
    delta = lead_compensated_delta(
        torch.cat([dpos, drot], dim=-1), held["pos"], held["quat"], pos, quat, held["anchor"]
    )
    scale = torch.tensor(lab.ARM_ACTION_SCALE, device=env.device, dtype=torch.float32)
    grip = torch.full((env.num_envs, 1), float(gripper), device=env.device)
    return torch.cat([delta / scale, grip], dim=-1)
