"""Pilot B wipe scene: a Franka with closed fingers over a sensored surface, task-space action.

Config classes only (importable WITHOUT a Kit app, like `primitive_envs.py`); the terms live in
`wipe_mdp.py` and are named by string. Gym id `Isaac-Synergy-Wipe-Franka-v0`.

  * robot    the robot of the contact-force check (`force_env.robot_cfg`): contact reporting
             on, hold pose of `primitive_lab.py`, fingers closed
  * action   the (7,) task-space action of the Pilot A envs, unchanged: TCP delta pose through
             differential IK + one gripper command (`primitive_envs.arm_action_cfg`, PLAN.md 4.2)
  * surface  a KINEMATIC rigid slab on the table: the wiped surface, the sensors' filter target
  * object   an unheld box on the path, swept ahead of the fingertips (push's object)
  * sensors  one ContactSensor per finger, each filtered against the surface, under the names
             `force.PRESS_SENSORS`, so `force.normal_force(env, surface_normal)` reads them;
             `history_length = decimation`, eager updates (isaaclab/README.md "Contact force")
  * reset    `wipe_mdp:reset_to_start_state`: the env restores ONE explicit, saved start state
             (`cfg.seed` + `cfg.start_state_id`), never a draw of the reset RNG
  * success  the normal force inside `cfg.success_force_band` over >= 80 % of the path, kept
             per step by `wipe_mdp:track_progress`. The band is REQUIRED and has NO default
             (an open preregistration field): building the env without it raises
  * reward   none. Wipe is a held-out pair (DECISIONS.md D18): nothing is trained here

Every scene number comes from one `wipe_lab.WipeSceneParams` variant (`cfg.variant`); use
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
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR  # noqa: E402
from isaaclab.utils.configclass import configclass  # noqa: E402

from isaaclab_physx.physics import PhysxCfg  # noqa: E402
from isaaclab_tasks.manager_based.manipulation.lift import mdp  # noqa: E402

import force  # noqa: E402
import force_env  # noqa: E402
import primitive_envs  # noqa: E402
import wipe_lab  # noqa: E402

MDP = "wipe_mdp"
DECIMATION = force_env.DECIMATION
PHYSICS_DT = force_env.PHYSICS_DT
SURFACE_PRIM = "Surface"
OBJECT_PRIM = "Object"
FINGER_BODIES = (force.LEFT_FINGER, force.RIGHT_FINGER)  # in the order of force.PRESS_SENSORS


def _material(friction: float) -> sim_utils.RigidBodyMaterialCfg:
    return sim_utils.RigidBodyMaterialCfg(static_friction=friction, dynamic_friction=friction)


def surface_cfg(p: wipe_lab.WipeSceneParams) -> RigidObjectCfg:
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


def object_cfg(p: wipe_lab.WipeSceneParams) -> RigidObjectCfg:
    z = p.surface_top + p.object_size[2] / 2 + p.object_clearance
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/" + OBJECT_PRIM,
        init_state=RigidObjectCfg.InitialStateCfg(pos=[p.path_start_x[0] + p.object_ahead, 0.0, z]),
        spawn=sim_utils.CuboidCfg(
            size=p.object_size,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(  # the stock lift object's settings
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=1,
                max_angular_velocity=1000.0,
                max_linear_velocity=1000.0,
                max_depenetration_velocity=5.0,
                disable_gravity=False,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=sum(p.object_mass_range) / 2),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=_material(p.object_friction),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.3, 0.2)),
        ),
    )


def sensor_cfg(finger: str) -> ContactSensorCfg:
    """One finger body, filtered against the surface: the layout the force check validated,
    plus the friction force (the normal force alone says nothing about the drag of a wipe)."""
    return force.contact_sensor_cfg(
        f"Robot/{finger}",
        (SURFACE_PRIM,),
        force_env.HISTORY_LENGTH,
        force_env.UPDATE_PERIOD,
        track_friction_forces=True,
    )


_DEFAULT = wipe_lab.variant()


@configclass
class WipeSceneCfg(InteractiveSceneCfg):
    robot: ArticulationCfg = force_env.robot_cfg()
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
    object: RigidObjectCfg = object_cfg(_DEFAULT)
    # the names `force.normal_force` reads by default (force.PRESS_SENSORS)
    contact_left: ContactSensorCfg = sensor_cfg(FINGER_BODIES[0])
    contact_right: ContactSensorCfg = sensor_cfg(FINGER_BODIES[1])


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
        object_pose = ObsTerm(func=f"{MDP}:object_pose_b")
        # 0 for an env that was reset and has not stepped since (force.just_reset)
        normal_force = ObsTerm(func=f"{MDP}:normal_force_obs")
        path = ObsTerm(func=f"{MDP}:path_obs")
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    # after reset_all: joints, object, surface and mass of the saved start state
    restore_start = EventTerm(func=f"{MDP}:reset_to_start_state", mode="reset")


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # NEVER ends an episode: the one place the env runs once per control step after the
    # physics and before any reset, which is where the path coverage must be updated
    wipe_progress = DoneTerm(func=f"{MDP}:track_progress")


@configclass
class EmptyCfg:
    pass


@configclass
class WipeEnvCfg(ManagerBasedRLEnvCfg):
    scene: WipeSceneCfg = WipeSceneCfg(num_envs=1, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: EmptyCfg = EmptyCfg()
    rewards: EmptyCfg = EmptyCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    curriculum = None

    variant: str = wipe_lab.DEFAULT_VARIANT
    """`wipe_lab.VARIANTS` key. Change it with `apply_variant`, which rebuilds the scene."""
    success_force_band: tuple = MISSING
    """REQUIRED, NO DEFAULT: (f_lo, f_hi) in newtons, the band the contact normal force must
    stay in. An open preregistration field. A scene check passes a labelled fixture value."""
    start_state_id: str | None = None
    """The saved start state to restore at every reset (needs `start_state_dir`). None: the
    state is made from `seed` at the first reset (and saved when a directory is set)."""
    start_state_dir: str | None = None
    start_split: str = wipe_lab.CHECK_SPLIT
    """`none` (scene check) or `test_compound` (locked until the preregistration is approved)."""

    def __post_init__(self):
        self.decimation = DECIMATION
        self.sim.dt = PHYSICS_DT
        self.sim.render_interval = self.decimation
        self.episode_length_s = _DEFAULT.episode_s
        # every physics step refreshes the sensors: the history holds physics steps
        self.scene.lazy_sensor_update = False
        self.sim.physics = PhysxCfg(  # the stock lift env's
            bounce_threshold_velocity=0.01,
            gpu_found_lost_aggregate_pairs_capacity=1024 * 1024 * 4,
            gpu_total_aggregate_pairs_capacity=16 * 1024,
            friction_correlation_distance=0.00625,
        )


def apply_variant(cfg: WipeEnvCfg, name: str) -> WipeEnvCfg:
    """Rebuild the scene of `cfg` for the variant `name` (in place; returns `cfg`)."""
    p = wipe_lab.variant(name)
    cfg.variant = name
    cfg.scene.surface = surface_cfg(p)
    cfg.scene.object = object_cfg(p)
    cfg.episode_length_s = p.episode_s
    return cfg


def make_env_cfg(
    *,
    success_force_band,
    seed: int,
    variant: str = wipe_lab.DEFAULT_VARIANT,
    start_state_id: str | None = None,
    start_state_dir: str | None = None,
    start_split: str = wipe_lab.CHECK_SPLIT,
    num_envs: int = 1,
) -> WipeEnvCfg:
    """The wipe env config. `success_force_band` and `seed` have no default on purpose."""
    cfg = apply_variant(WipeEnvCfg(), variant)
    cfg.success_force_band = wipe_lab.require_force_band(success_force_band)
    wipe_lab.check_split(start_split, seed)
    cfg.seed = int(seed)
    cfg.start_state_id = start_state_id
    cfg.start_state_dir = start_state_dir
    cfg.start_split = start_split
    cfg.scene.num_envs = int(num_envs)
    return cfg


def register() -> None:
    import gymnasium as gym

    if wipe_lab.TASK not in gym.registry:
        gym.register(
            id=wipe_lab.TASK,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            # no RL agent entry point: nothing is trained on the held-out pair
            kwargs={"env_cfg_entry_point": f"{__name__}:WipeEnvCfg"},
        )


register()
