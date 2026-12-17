"""T7 scene: a Franka holding a stamp over a sensored surface, task-space action.

Config classes only (importable WITHOUT a Kit app, like `wipe_env.py`); the terms live in
`stamp_mdp.py` and are named by string. Gym id `Isaac-Synergy-Stamp-Franka-v0`.

  * robot    the contact-force check's (`force_env.robot_cfg`), fingers around the handle
  * action   the (7,) task-space action of the Pilot A envs, unchanged
  * surface  a KINEMATIC rigid slab on the table, the press env's size and place
  * object   the stamp: ONE rigid body of several colliders, held from the reset on
  * sensors  `contact_stamp`: the stamp filtered against the surface = THE press force of T7
             (`force.HELD_STAMP_FORCE`). `contact_left` / `contact_right`: the fingers against
             the surface, what `force.normal_force` reads by default. `grip_*`: the fingers
             against the stamp. `contact_hand`: the hand against the surface
  * success  `stamp_mdp:track_success`, only with a passing known-load record
             (`cfg.use_committed_record`, `stamp_lab.require_force_check`)
  * reward   none: part 1 of T7 builds and checks the scene, nothing is trained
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
from isaaclab.envs import ManagerBasedRLEnvCfg  # noqa: E402
from isaaclab.managers import EventTermCfg as EventTerm  # noqa: E402
from isaaclab.managers import ObservationGroupCfg as ObsGroup  # noqa: E402
from isaaclab.managers import ObservationTermCfg as ObsTerm  # noqa: E402
from isaaclab.managers import TerminationTermCfg as DoneTerm  # noqa: E402
from isaaclab.scene import InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors.contact_sensor.contact_sensor_cfg import ContactSensorCfg  # noqa: E402
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import (  # noqa: E402
    FrameTransformerCfg,
)
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg, UsdFileCfg  # noqa: E402
from isaaclab.sim.spawners.shapes.shapes_cfg import ShapeCfg  # noqa: E402
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR  # noqa: E402
from isaaclab.utils.configclass import configclass  # noqa: E402

from isaaclab_physx.physics import PhysxCfg  # noqa: E402
from isaaclab_tasks.manager_based.manipulation.lift import mdp  # noqa: E402

import force  # noqa: E402
import force_env  # noqa: E402
import primitive_envs  # noqa: E402
import primitive_lab as lab  # noqa: E402
import stamp_lab  # noqa: E402

MDP = "stamp_mdp"
SURFACE_PRIM = "Surface"
STAMP_PRIM = "Stamp"
GRIP_CONTACTS = 16  # contact points kept per finger for the friction part of the grip


@configclass
class StampSpawnCfg(ShapeCfg):
    """The stamp of `stamp_lab.VARIANTS[variant]`: cuboids (and a ball) under ONE rigid body."""

    func: type | str = f"{MDP}:spawn_stamp"
    variant: str = MISSING


def _material(friction: float) -> sim_utils.RigidBodyMaterialCfg:
    return sim_utils.RigidBodyMaterialCfg(static_friction=friction, dynamic_friction=friction)


def robot_cfg(p: stamp_lab.StampParams) -> ArticulationCfg:
    cfg = force_env.robot_cfg()
    cfg.init_state.joint_pos["panda_finger_joint.*"] = p.width / 2 + p.finger_clearance
    return cfg


def surface_cfg(p: stamp_lab.StampParams) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/" + SURFACE_PRIM,
        init_state=RigidObjectCfg.InitialStateCfg(pos=list(p.surface_pos)),
        spawn=sim_utils.CuboidCfg(
            size=p.surface_size,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=_material(p.surface_friction),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.6, 0.6, 0.65)),
            activate_contact_sensors=True,
        ),
    )


def stamp_cfg(p: stamp_lab.StampParams) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/" + STAMP_PRIM,
        init_state=RigidObjectCfg.InitialStateCfg(pos=[0.5, 0.0, 0.5]),  # the reset writes it
        spawn=StampSpawnCfg(
            variant=p.name,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(  # the stock lift object's settings
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=1,
                max_angular_velocity=1000.0,
                max_linear_velocity=1000.0,
                max_depenetration_velocity=5.0,
                disable_gravity=False,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=sum(p.mass_range) / 2),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=_material(p.friction),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.3, 0.2)),
            activate_contact_sensors=True,
        ),
    )


def sensor_cfg(prim: str, other: str, friction: bool = False) -> ContactSensorCfg:
    cfg = force.contact_sensor_cfg(
        prim, (other,), force_env.HISTORY_LENGTH, force_env.UPDATE_PERIOD, friction
    )
    if friction:
        cfg.max_contact_data_count_per_prim = GRIP_CONTACTS
    return cfg


_DEFAULT = stamp_lab.variant()


@configclass
class StampSceneCfg(InteractiveSceneCfg):
    robot: ArticulationCfg = robot_cfg(_DEFAULT)
    ee_frame: FrameTransformerCfg = force_env.ee_frame_cfg()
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
    surface: RigidObjectCfg = surface_cfg(_DEFAULT)
    object: RigidObjectCfg = stamp_cfg(_DEFAULT)

    contact_stamp: ContactSensorCfg = sensor_cfg(STAMP_PRIM, SURFACE_PRIM)
    contact_left: ContactSensorCfg = sensor_cfg(f"Robot/{force.LEFT_FINGER}", SURFACE_PRIM)
    contact_right: ContactSensorCfg = sensor_cfg(f"Robot/{force.RIGHT_FINGER}", SURFACE_PRIM)
    contact_hand: ContactSensorCfg = sensor_cfg(f"Robot/{lab.HAND_BODY}", SURFACE_PRIM)
    grip_left: ContactSensorCfg = sensor_cfg(f"Robot/{force.LEFT_FINGER}", STAMP_PRIM, True)
    grip_right: ContactSensorCfg = sensor_cfg(f"Robot/{force.RIGHT_FINGER}", STAMP_PRIM, True)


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
        object_pose = ObsTerm(func="primitive_mdp:object_pose_b")
        normal_force = ObsTerm(func=f"{MDP}:press_force_obs")
        task = ObsTerm(func=f"{MDP}:task_obs")
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    # after reset_all: the arm, the held stamp and its mass from the episode's seed
    restore_start = EventTerm(func=f"{MDP}:reset_to_episode", mode="reset")


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # NEVER ends an episode: runs once per control step, after the physics, before any reset
    success_tracker = DoneTerm(func=f"{MDP}:track_success")


@configclass
class EmptyCfg:
    pass


@configclass
class StampEnvCfg(ManagerBasedRLEnvCfg):
    scene: StampSceneCfg = StampSceneCfg(num_envs=16, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: EmptyCfg = EmptyCfg()
    rewards: EmptyCfg = EmptyCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    curriculum = None

    variant: str = stamp_lab.DEFAULT_VARIANT
    """`stamp_lab.VARIANTS` key. Change it with `make_env_cfg`, which rebuilds the scene."""
    first_seed: int = 0
    """Env i restores the episode of seed `first_seed + i` (train or val block) at every reset."""
    use_committed_record: bool = True
    """Enable force-based success from the committed known-load record (building the env fails
    without a passing one). False: success stays off until `stamp_mdp.enable_success`."""

    def __post_init__(self):
        self.decimation = force_env.DECIMATION
        self.sim.dt = force_env.PHYSICS_DT
        self.sim.render_interval = self.decimation
        self.episode_length_s = _DEFAULT.episode_s
        self.scene.lazy_sensor_update = False  # the sensor history holds physics steps (D23(c))
        self.sim.physics = PhysxCfg(  # the stock lift env's
            bounce_threshold_velocity=0.01,
            gpu_found_lost_aggregate_pairs_capacity=1024 * 1024 * 4,
            gpu_total_aggregate_pairs_capacity=16 * 1024,
            friction_correlation_distance=0.00625,
        )


def make_env_cfg(
    *,
    first_seed: int,
    num_envs: int = 16,
    variant: str = stamp_lab.DEFAULT_VARIANT,
    use_committed_record: bool = True,
) -> StampEnvCfg:
    p = stamp_lab.variant(variant)
    for s in (first_seed, first_seed + num_envs - 1):
        stamp_lab.check_seed(s)
    if use_committed_record:
        stamp_lab.require_force_check(stamp_lab.committed_record(p), p)
    cfg = StampEnvCfg()
    cfg.variant = variant
    cfg.scene.robot = robot_cfg(p)
    cfg.scene.surface = surface_cfg(p)
    cfg.scene.object = stamp_cfg(p)
    cfg.episode_length_s = p.episode_s
    cfg.scene.num_envs = int(num_envs)
    cfg.first_seed = cfg.seed = int(first_seed)
    cfg.use_committed_record = use_committed_record
    return cfg


def register() -> None:
    import gymnasium as gym

    if stamp_lab.TASK not in gym.registry:
        gym.register(
            id=stamp_lab.TASK,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": f"{__name__}:StampEnvCfg"},
        )


register()
