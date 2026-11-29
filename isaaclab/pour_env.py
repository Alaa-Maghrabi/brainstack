"""Pilot B pour scene: a Franka holding a cup of beads over a table with a bowl, task-space action.

Config classes only (importable WITHOUT a Kit app, like `primitive_envs.py`); the terms live in
`pour_mdp.py` and are named by string. Gym id `Isaac-Synergy-Pour-Franka-v0`.

  * robot    FRANKA_PANDA_HIGH_PD_CFG at the hold pose of `primitive_lab.py`
  * action   the (7,) task-space action of the Pilot A envs, unchanged: TCP delta pose through
             differential IK + one gripper command (`primitive_envs.arm_action_cfg`, PLAN.md 4.2)
  * cup      an open prism built from cuboids (`VesselCfg`), dynamic, held by the fingers
  * beads    `max_beads` rigid spheres in one RigidObjectCollection; a start state uses 10 to
             20 of them and parks the rest on the ground
  * bowl     the same kind of prism, kinematic, standing on the table
  * reset    `pour_mdp:reset_to_start_state`: the env restores ONE explicit, saved start state
             (`cfg.seed` + `cfg.start_state_id`), never a draw of the reset RNG
  * success  the fraction of beads inside the bowl volume >= `cfg.success_bead_fraction`,
             which is REQUIRED and has NO default (an open preregistration field): building
             the env without it raises
  * reward   none. Pour is a held-out pair (DECISIONS.md D18): nothing is trained here

Every scene number comes from one `pour_lab.PourSceneParams` variant (`cfg.variant`); use
`make_env_cfg(...)` (or `apply_variant`) so the scene is rebuilt for the variant asked for.
"""

from __future__ import annotations

import sys
from dataclasses import MISSING
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# Config classes ONLY: nothing here may load pxr before Kit (z1_mdp.py docstring).
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg  # noqa: E402
from isaaclab.assets.rigid_object_collection.rigid_object_collection_cfg import (  # noqa: E402
    RigidObjectCollectionCfg,
)
from isaaclab.envs import ManagerBasedRLEnvCfg  # noqa: E402
from isaaclab.managers import EventTermCfg as EventTerm  # noqa: E402
from isaaclab.managers import ObservationGroupCfg as ObsGroup  # noqa: E402
from isaaclab.managers import ObservationTermCfg as ObsTerm  # noqa: E402
from isaaclab.managers import TerminationTermCfg as DoneTerm  # noqa: E402
from isaaclab.scene import InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import (  # noqa: E402
    FrameTransformerCfg,
    OffsetCfg,
)
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg, UsdFileCfg  # noqa: E402
from isaaclab.sim.spawners.shapes.shapes_cfg import ShapeCfg  # noqa: E402
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR  # noqa: E402
from isaaclab.utils.configclass import configclass  # noqa: E402

from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG  # noqa: E402
from isaaclab_physx.physics import PhysxCfg  # noqa: E402
from isaaclab_tasks.manager_based.manipulation.lift import mdp  # noqa: E402

import pour_lab  # noqa: E402
import primitive_envs  # noqa: E402
import primitive_lab as lab  # noqa: E402

MDP = "pour_mdp"
DECIMATION = 2
PHYSICS_DT = 0.01
PARK_POS = (0.5, 0.0, 0.5)  # config-time place holders; the reset writes every pose


@configclass
class VesselCfg(ShapeCfg):
    """An open prism (cup, bowl): `sides` flat walls around a regular-polygon floor, all
    cuboid colliders under ONE rigid body. Frame at the centre of the bounding prism."""

    func: type | str = f"{MDP}:spawn_vessel"
    sides: int = MISSING
    inner_radius: float = MISSING
    """Apothem of the inside: axis to the inner face of a wall (m)."""
    wall: float = MISSING
    floor: float = MISSING
    height: float = MISSING
    spout_angle: float = 0.0
    """4 sides only: the +x wall leans outward by this angle (rad) from the axis."""


def _rigid_props(kinematic: bool = False) -> sim_utils.RigidBodyPropertiesCfg:
    return sim_utils.RigidBodyPropertiesCfg(  # the stock lift object's solver settings
        kinematic_enabled=kinematic,
        solver_position_iteration_count=16,
        solver_velocity_iteration_count=1,
        max_angular_velocity=1000.0,
        max_linear_velocity=1000.0,
        max_depenetration_velocity=5.0,
        disable_gravity=False,
    )


def _material(friction: float, restitution: float = 0.0) -> sim_utils.RigidBodyMaterialCfg:
    return sim_utils.RigidBodyMaterialCfg(
        static_friction=friction, dynamic_friction=friction, restitution=restitution
    )


def robot_cfg(p: pour_lab.PourSceneParams) -> ArticulationCfg:
    cfg = FRANKA_PANDA_HIGH_PD_CFG.copy()
    cfg.prim_path = "{ENV_REGEX_NS}/Robot"
    joint_pos = {f"panda_joint{i + 1}": q for i, q in enumerate(lab.HOLD_JOINT_POS)}
    joint_pos["panda_finger_joint.*"] = p.cup_width / 2 + p.finger_clearance
    cfg.init_state.joint_pos = joint_pos
    return cfg


def ee_frame_cfg() -> FrameTransformerCfg:
    return FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_link0",
        debug_vis=False,
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/" + lab.HAND_BODY,
                name="end_effector",
                offset=OffsetCfg(pos=list(lab.TCP_OFFSET)),
            )
        ],
    )


def cup_cfg(p: pour_lab.PourSceneParams) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cup",
        init_state=RigidObjectCfg.InitialStateCfg(pos=list(PARK_POS)),
        spawn=VesselCfg(
            sides=p.cup_sides,
            inner_radius=p.cup_inner_radius,
            wall=p.cup_wall,
            floor=p.cup_floor,
            height=p.cup_height,
            spout_angle=p.cup_spout_angle,
            rigid_props=_rigid_props(),
            mass_props=sim_utils.MassPropertiesCfg(mass=sum(p.cup_mass_range) / 2),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=_material(p.cup_friction),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.75, 0.2)),
        ),
    )


def bowl_cfg(p: pour_lab.PourSceneParams) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Bowl",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=[sum(p.bowl_x) / 2, sum(p.bowl_y) / 2, p.bowl_center_z]
        ),
        spawn=VesselCfg(
            sides=p.bowl_sides,
            inner_radius=p.bowl_inner_radius,
            wall=p.bowl_wall,
            floor=p.bowl_floor,
            height=p.bowl_height,
            rigid_props=_rigid_props(kinematic=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=_material(p.bowl_friction),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.25, 0.45, 0.8)),
        ),
    )


def bead_name(i: int) -> str:
    return f"bead_{i:02d}"


def beads_cfg(p: pour_lab.PourSceneParams) -> RigidObjectCollectionCfg:
    parked = pour_lab.parked_positions(p)
    beads = {}
    for i in range(p.max_beads):
        beads[bead_name(i)] = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Bead_" + f"{i:02d}",
            init_state=RigidObjectCfg.InitialStateCfg(pos=[float(v) for v in parked[i]]),
            spawn=sim_utils.SphereCfg(
                radius=p.bead_radius,
                rigid_props=_rigid_props(),
                mass_props=sim_utils.MassPropertiesCfg(mass=sum(p.bead_mass_range) / 2),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                physics_material=_material(p.bead_friction, p.bead_restitution),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.2, 0.2)),
            ),
        )
    return RigidObjectCollectionCfg(rigid_objects=beads)


_DEFAULT = pour_lab.variant()


@configclass
class PourSceneCfg(InteractiveSceneCfg):
    robot: ArticulationCfg = robot_cfg(_DEFAULT)
    ee_frame: FrameTransformerCfg = ee_frame_cfg()
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0.5, 0, 0], rot=[0, 0, 0.707, 0.707]),
        spawn=UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/SeattleLabTable/table_instanceable.usd"
        ),
    )
    plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0, 0, -1.05]),
        spawn=GroundPlaneCfg(),
    )
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )
    cup: RigidObjectCfg = cup_cfg(_DEFAULT)
    bowl: RigidObjectCfg = bowl_cfg(_DEFAULT)
    beads: RigidObjectCollectionCfg = beads_cfg(_DEFAULT)


@configclass
class ActionsCfg:
    arm_action = primitive_envs.arm_action_cfg()
    gripper_action = primitive_envs.gripper_action_cfg()


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """Privileged state, poses in the robot root frame."""

        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        tcp_pose = ObsTerm(func="primitive_mdp:tcp_pose_b")
        cup_pose = ObsTerm(func=f"{MDP}:cup_pose_b")
        bowl_pose = ObsTerm(func=f"{MDP}:bowl_pose_b")
        bead_fraction = ObsTerm(func=f"{MDP}:bead_fraction_obs")
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    # after reset_all: joints, cup, beads, bowl and masses of the saved start state
    restore_start = EventTerm(func=f"{MDP}:reset_to_start_state", mode="reset")


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class EmptyCfg:
    pass


@configclass
class PourEnvCfg(ManagerBasedRLEnvCfg):
    scene: PourSceneCfg = PourSceneCfg(num_envs=1, env_spacing=2.5, replicate_physics=False)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: EmptyCfg = EmptyCfg()
    rewards: EmptyCfg = EmptyCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    curriculum = None

    variant: str = pour_lab.DEFAULT_VARIANT
    """`pour_lab.VARIANTS` key. Change it with `apply_variant`, which rebuilds the scene."""
    success_bead_fraction: float = MISSING
    """REQUIRED, NO DEFAULT: the fraction of beads that must be inside the bowl volume. An open
    preregistration field (PLAN.md 9.3). A scene check passes a labelled fixture value."""
    start_state_id: str | None = None
    """The saved start state to restore at every reset (needs `start_state_dir`). None: the
    state is made from `seed` at the first reset (and saved when a directory is set)."""
    start_state_dir: str | None = None
    start_split: str = pour_lab.CHECK_SPLIT
    """`none` (scene check) or `test_compound` (locked until the preregistration is approved)."""

    def __post_init__(self):
        self.decimation = DECIMATION
        self.sim.dt = PHYSICS_DT
        self.sim.render_interval = self.decimation
        self.episode_length_s = _DEFAULT.episode_s
        self.sim.physics = PhysxCfg(  # the stock lift env's
            bounce_threshold_velocity=0.01,
            gpu_found_lost_aggregate_pairs_capacity=1024 * 1024 * 4,
            gpu_total_aggregate_pairs_capacity=16 * 1024,
            friction_correlation_distance=0.00625,
        )


def apply_variant(cfg: PourEnvCfg, name: str) -> PourEnvCfg:
    """Rebuild the scene of `cfg` for the variant `name` (in place; returns `cfg`)."""
    p = pour_lab.variant(name)
    cfg.variant = name
    cfg.scene.robot = robot_cfg(p)
    cfg.scene.cup = cup_cfg(p)
    cfg.scene.bowl = bowl_cfg(p)
    cfg.scene.beads = beads_cfg(p)
    cfg.episode_length_s = p.episode_s
    return cfg


def make_env_cfg(
    *,
    success_bead_fraction,
    seed: int,
    variant: str = pour_lab.DEFAULT_VARIANT,
    start_state_id: str | None = None,
    start_state_dir: str | None = None,
    start_split: str = pour_lab.CHECK_SPLIT,
    num_envs: int = 1,
) -> PourEnvCfg:
    """The pour env config. `success_bead_fraction` and `seed` have no default on purpose."""
    cfg = apply_variant(PourEnvCfg(), variant)
    cfg.success_bead_fraction = pour_lab.require_bead_fraction(success_bead_fraction)
    pour_lab.check_split(start_split, seed)
    cfg.seed = int(seed)
    cfg.start_state_id = start_state_id
    cfg.start_state_dir = start_state_dir
    cfg.start_split = start_split
    cfg.scene.num_envs = int(num_envs)
    return cfg


def register() -> None:
    import gymnasium as gym

    if pour_lab.TASK not in gym.registry:
        gym.register(
            id=pour_lab.TASK,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            # no RL agent entry point: nothing is trained on the held-out pair
            kwargs={"env_cfg_entry_point": f"{__name__}:PourEnvCfg"},
        )


register()
