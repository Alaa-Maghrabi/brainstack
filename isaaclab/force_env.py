"""Contact-force check scene: the Franka of the Synergy primitive envs over a sensored plate.

Config classes only (importable WITHOUT a Kit app, like `primitive_envs.py`). The scene that
`force_check.py` measures and that the press / wipe envs will take their sensors from:

  * robot    FRANKA_PANDA_HIGH_PD_CFG with `activate_contact_sensors=True` (without it no
             link carries the PhysX contact-report API and a ContactSensor finds no body),
             at the hold pose of `primitive_lab.py`, fingers closed
  * action   the (7,) task-space action of the primitive envs: TCP delta pose through
             differential IK + one gripper command (`primitive_envs.arm_action_cfg`)
  * plate    a KINEMATIC rigid body on the table: the pressed surface. A rigid body so that
             sensors can filter against it and one can sit on it
  * blocks   three cuboids of known mass resting on the plate (the static check)
  * sensors  `force.SENSOR_LAYOUT`: one filtered sensor per finger (the press signal), the
             unfiltered two-finger sensor, the wrong-link sensor, one per block, the plate
  * physics  the stock lift settings: 100 Hz physics, decimation 2 (50 Hz control);
             `history_length = decimation` and `lazy_sensor_update = False`, so each env
             step can read every physics step

No reward and no command: this is a measurement scene, not a task.
"""

from __future__ import annotations

import sys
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
    OffsetCfg,
)
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg, UsdFileCfg  # noqa: E402
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR  # noqa: E402
from isaaclab.utils.configclass import configclass  # noqa: E402

from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG  # noqa: E402
from isaaclab_physx.physics import PhysxCfg  # noqa: E402
from isaaclab_tasks.manager_based.manipulation.lift import mdp  # noqa: E402

import force  # noqa: E402
import primitive_envs  # noqa: E402
import primitive_lab as lab  # noqa: E402

DECIMATION = 2
PHYSICS_DT = 0.01
HISTORY_LENGTH = DECIMATION  # one env step = `decimation` physics steps, all kept
UPDATE_PERIOD = 0.0  # every physics step
EPISODE_S = 3600.0  # the check resets by hand; no time-out inside a phase


def robot_cfg() -> ArticulationCfg:
    cfg = FRANKA_PANDA_HIGH_PD_CFG.copy()
    cfg.prim_path = "{ENV_REGEX_NS}/Robot"
    cfg.spawn.activate_contact_sensors = True
    joint_pos = {f"panda_joint{i + 1}": q for i, q in enumerate(lab.HOLD_JOINT_POS)}
    joint_pos["panda_finger_joint.*"] = 0.0  # closed: the fingertips press together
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


def plate_cfg() -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Plate",
        init_state=RigidObjectCfg.InitialStateCfg(pos=list(force.PLATE_POS)),
        spawn=sim_utils.CuboidCfg(
            size=force.PLATE_SIZE,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=force.PLATE_FRICTION, dynamic_friction=force.PLATE_FRICTION
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.6, 0.6, 0.65)),
            activate_contact_sensors=True,
        ),
    )


def block_cfg(name: str) -> RigidObjectCfg:
    mass, (x, y) = force.BLOCKS[name]
    z = force.PLATE_TOP + force.BLOCK_EDGE / 2 + 0.001
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/" + force.BLOCK_PRIMS[name],
        init_state=RigidObjectCfg.InitialStateCfg(pos=[x, y, z]),
        spawn=sim_utils.CuboidCfg(
            size=(force.BLOCK_EDGE,) * 3,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=5.0),
            mass_props=sim_utils.MassPropertiesCfg(mass=mass),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.3, 0.2)),
            activate_contact_sensors=True,
        ),
    )


def sensor_cfg(name: str) -> ContactSensorCfg:
    prim, filters = force.SENSOR_LAYOUT[name]
    return force.contact_sensor_cfg(prim, filters, HISTORY_LENGTH, UPDATE_PERIOD)


@configclass
class ForceSceneCfg(InteractiveSceneCfg):
    robot: ArticulationCfg = robot_cfg()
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
    plate: RigidObjectCfg = plate_cfg()
    block_a: RigidObjectCfg = block_cfg("block_a")
    block_b: RigidObjectCfg = block_cfg("block_b")
    block_c: RigidObjectCfg = block_cfg("block_c")

    contact_left: ContactSensorCfg = sensor_cfg("contact_left")
    contact_right: ContactSensorCfg = sensor_cfg("contact_right")
    contact_fingers_net: ContactSensorCfg = sensor_cfg("contact_fingers_net")
    contact_hand: ContactSensorCfg = sensor_cfg("contact_hand")
    contact_block_a: ContactSensorCfg = sensor_cfg("contact_block_a")
    contact_block_b: ContactSensorCfg = sensor_cfg("contact_block_b")
    contact_block_c: ContactSensorCfg = sensor_cfg("contact_block_c")
    contact_plate: ContactSensorCfg = sensor_cfg("contact_plate")


@configclass
class ActionsCfg:
    arm_action = primitive_envs.arm_action_cfg()
    gripper_action = primitive_envs.gripper_action_cfg()


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        # the press signal as a policy / reward-visible term (what the press env will use)
        normal_force = ObsTerm(func="force:normal_force_obs")

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class EmptyCfg:
    pass


@configclass
class ForceCheckEnvCfg(ManagerBasedRLEnvCfg):
    scene: ForceSceneCfg = ForceSceneCfg(num_envs=16, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: EmptyCfg = EmptyCfg()
    rewards: EmptyCfg = EmptyCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    curriculum = None

    def __post_init__(self):
        self.decimation = DECIMATION
        self.episode_length_s = EPISODE_S
        self.sim.dt = PHYSICS_DT
        self.sim.render_interval = self.decimation
        # every physics step refreshes the sensors: the history then holds physics steps,
        # not only the steps on which a term happened to read `.data`
        self.scene.lazy_sensor_update = False
        self.sim.physics = PhysxCfg(  # the stock lift env's
            bounce_threshold_velocity=0.01,
            gpu_found_lost_aggregate_pairs_capacity=1024 * 1024 * 4,
            gpu_total_aggregate_pairs_capacity=16 * 1024,
            friction_correlation_distance=0.00625,
        )
