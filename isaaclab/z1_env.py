"""Unitree Z1 + gripper in Isaac Lab: articulation config + differential-IK task-space env.

The Isaac Lab half of the Z1 import (PLAN.md §4.2, §13 step 6; the pure half is
`z1_lab.py`). Importable WITHOUT a Kit app (config classes only), so the offline
test builds the real configs; simulating them needs Kit (`z1_reach_check.py`).

  * `prepare_z1_urdf()`      Unitree's z1.urdf + the gripper fragment through
                             `isaac/z1_urdf.prepare_urdf(gripper=True)` (link01/link05
                             collision patched, gripper STL collisions -> measured boxes,
                             no package:// meshes) into a local cache dir
  * `z1_articulation_cfg()`  ArticulationCfg spawned by Isaac Lab's URDF converter with
                             the SAME import settings as the harvest's USD
                             (`z1_urdf.USD_IMPORT_SETTINGS`: fixed base, merged fixed
                             joints, no self-collision, convex hull) and two implicit
                             actuator groups (arm, jaw)
  * `Z1ReachIkRelEnvCfg`     Isaac Lab's stock reach task (`ReachEnvCfg`) with the Z1:
                             action (7,) = TCP delta pose [dx dy dz rx ry rz] in the root
                             frame through `DifferentialInverseKinematicsAction` (relative
                             pose, DLS, scale 1) + gripper [0, 1] (0 open, 1 closed)
                             through a clipped affine `JointPositionAction` on jointGripper;
                             the pose command, its metrics and the rewards are all at the
                             TCP, not at link06's origin
  * gym id `Brainstack-Reach-Z1-IK-Rel-v0` (registered on import)

The single moving jaw: the Z1 gripper is NOT parallel — `gripperStator` (fixed jaw,
merged into link06) and `gripperMover` (hinged on joint 7). Grasp primitives must
be retrained per embodiment (PLAN.md §4.2); nothing here pretends otherwise.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# Config classes ONLY: nothing here may load pxr before Kit (z1_mdp.py docstring).
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import ArticulationCfg  # noqa: E402
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg  # noqa: E402
from isaaclab.envs.mdp.actions.actions_cfg import (  # noqa: E402
    DifferentialInverseKinematicsActionCfg,
    JointPositionActionCfg,
)
from isaaclab.envs.mdp.commands.commands_cfg import UniformPoseCommandCfg  # noqa: E402
from isaaclab.managers import EventTermCfg as EventTerm  # noqa: E402
from isaaclab.managers import RewardTermCfg as RewTerm  # noqa: E402
from isaaclab.managers import SceneEntityCfg  # noqa: E402
from isaaclab.utils.configclass import configclass  # noqa: E402

import isaaclab_tasks.manager_based.manipulation.reach.mdp as mdp  # noqa: E402
from isaaclab_tasks.manager_based.manipulation.reach.reach_env_cfg import ReachEnvCfg  # noqa: E402

import z1_lab  # noqa: E402
import z1_urdf  # noqa: E402  (z1_lab put isaac/ on sys.path)

TASK_ID = "Brainstack-Reach-Z1-IK-Rel-v0"
# Implementations live in z1_mdp.py (it imports pxr, so it must not load before Kit)
# and are named here as "z1_mdp:<name>" strings, which Isaac Lab resolves at env build.
MDP = "z1_mdp"
DEFAULT_CACHE = "/tmp/brainstack-z1-isaaclab"


def cache_dir() -> Path:
    return Path(os.environ.get("BRAINSTACK_Z1_CACHE", DEFAULT_CACHE))


def prepare_z1_urdf(dest: str | Path | None = None) -> tuple[Path, dict]:
    """`(urdf_path, gaps)`: the import-ready Z1 + gripper URDF. `gaps` names every
    substitution (`links_collision_added` = link01/link05, `links_collision_substituted`
    = the two gripper links, visuals replaced by collision primitives)."""
    return z1_urdf.prepare_urdf(Path(dest or cache_dir()) / "urdf-gripper", gripper=True)


def urdf_spawn_cfg(urdf_path: str | Path, usd_dir: str | Path) -> sim_utils.UrdfFileCfg:
    s = z1_urdf.USD_IMPORT_SETTINGS
    return sim_utils.UrdfFileCfg(
        # Stock spawn + gravity off on EVERY link (z1_mdp.spawn_z1_from_urdf: Isaac Lab
        # reaches only the outermost of the importer's nested link prims).
        func=f"{MDP}:spawn_z1_from_urdf",
        asset_path=str(urdf_path),
        usd_dir=str(usd_dir),
        fix_base=s["fix_base"],
        merge_fixed_joints=s["merge_fixed_joints"],
        self_collision=s["allow_self_collision"],
        collision_type=s["collision_type"],
        make_instanceable=True,
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            drive_type=s["joint_drive_type"],
            target_type=s["joint_target_type"],
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                stiffness=z1_urdf.USD_STIFFNESS, damping=z1_urdf.USD_DAMPING),
        ),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=z1_lab.DISABLE_GRAVITY, max_depenetration_velocity=5.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=s["allow_self_collision"],
            solver_position_iteration_count=8, solver_velocity_iteration_count=0),
        activate_contact_sensors=False,
    )


def z1_articulation_cfg(urdf_path: str | Path | None = None, usd_dir: str | Path | None = None,
                        prim_path: str = "{ENV_REGEX_NS}/Robot") -> ArticulationCfg:
    """The Z1 + gripper ArticulationCfg. Without `urdf_path` the URDF is prepared
    into `cache_dir()` (a file write, no Kit); the USD is converted at spawn."""
    if urdf_path is None:
        urdf_path, _ = prepare_z1_urdf()
    usd_dir = usd_dir or cache_dir() / "usd"
    open_, _ = z1_lab.gripper_limits()
    joint_pos = dict(zip(z1_lab.ARM_JOINTS, z1_lab.HOME_ARM))
    joint_pos[z1_lab.GRIPPER_JOINT] = open_
    effort = {j: float(e) for j, e in _urdf_efforts().items()}
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=urdf_spawn_cfg(urdf_path, usd_dir),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0),
            joint_pos=joint_pos, joint_vel={".*": 0.0}),
        soft_joint_pos_limit_factor=1.0,
        actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=["joint[1-6]"],
                effort_limit_sim={j: effort[j] for j in z1_lab.ARM_JOINTS},
                velocity_limit_sim=_urdf_velocity(),
                stiffness=z1_lab.ARM_STIFFNESS, damping=z1_lab.ARM_DAMPING),
            "gripper": ImplicitActuatorCfg(
                joint_names_expr=[z1_lab.GRIPPER_JOINT],
                effort_limit_sim=effort[z1_lab.GRIPPER_JOINT],
                velocity_limit_sim=_urdf_velocity(),
                stiffness=z1_lab.GRIPPER_STIFFNESS, damping=z1_lab.GRIPPER_DAMPING),
        },
    )


def _urdf_joint_attr(attr: str) -> dict[str, float]:
    import xml.etree.ElementTree as ET

    joints = ET.parse(z1_urdf.VENDORED_URDF).getroot().findall("joint")
    joints += ET.fromstring(f"<f>{z1_urdf.GRIPPER_FRAGMENT.read_text()}</f>").findall("joint")
    return {j.get("name"): float(j.find("limit").get(attr)) for j in joints
            if j.get("type") == "revolute" and j.find("limit") is not None}


def _urdf_efforts() -> dict[str, float]:
    return _urdf_joint_attr("effort")


def _urdf_velocity() -> float:
    """All 7 Z1 joints share one URDF velocity limit (3.1415 rad/s)."""
    vel = set(_urdf_joint_attr("velocity").values())
    if len(vel) != 1:
        raise ValueError(f"expected one shared joint velocity limit, got {sorted(vel)}")
    return vel.pop()


# ------------------------------------------------------------ TCP-frame MDP terms
# Implementations (spawn, IK action, command, rewards) live in z1_mdp.py — see MDP above.


@configclass
class TcpPoseCommandCfg(UniformPoseCommandCfg):
    class_type: type | str = f"{MDP}:TcpPoseCommand"


# ------------------------------------------------------------------- the env
def arm_action_cfg() -> DifferentialInverseKinematicsActionCfg:
    # class_type: the stock term with a corrected body-offset Jacobian (z1_mdp.py
    # TcpDifferentialIKAction — beta2's leaves the TCP offset in the body frame).
    return DifferentialInverseKinematicsActionCfg(
        class_type=f"{MDP}:TcpDifferentialIKAction",
        asset_name="robot",
        joint_names=["joint[1-6]"],
        body_name=z1_lab.EE_BODY,
        controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True,
                                               ik_method=z1_lab.IK_METHOD),
        scale=z1_lab.ARM_ACTION_SCALE,
        body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=z1_lab.TCP_OFFSET,
                                                                     rot=z1_lab.TCP_ROT_XYZW),
    )


def gripper_action_cfg() -> JointPositionActionCfg:
    scale, offset = z1_lab.gripper_affine()
    open_, closed = z1_lab.gripper_limits()
    return JointPositionActionCfg(
        asset_name="robot", joint_names=[z1_lab.GRIPPER_JOINT],
        scale=scale, offset=offset, use_default_offset=False,
        clip={z1_lab.GRIPPER_JOINT: (open_, closed)},
    )


@configclass
class Z1ReachIkRelEnvCfg(ReachEnvCfg):
    """Stock Isaac Lab reach, Z1 + gripper, TCP delta-pose + [0, 1] gripper actions."""

    def __post_init__(self):
        super().__post_init__()
        self.sim.dt = z1_lab.SIM_DT
        self.decimation = z1_lab.DECIMATION
        self.sim.render_interval = self.decimation
        self.scene.robot = z1_articulation_cfg()

        self.actions.arm_action = arm_action_cfg()
        self.actions.gripper_action = gripper_action_cfg()

        r = z1_lab.TARGET_RANGES
        self.commands.ee_pose = TcpPoseCommandCfg(
            asset_name="robot", body_name=z1_lab.EE_BODY,
            resampling_time_range=(4.0, 4.0), debug_vis=False,
            position_success_threshold=z1_lab.REACH_POS_TOL_M,
            ranges=UniformPoseCommandCfg.Ranges(**r),
        )

        ee = SceneEntityCfg("robot", body_names=[z1_lab.EE_BODY])
        self.rewards.end_effector_position_tracking = RewTerm(
            func=f"{MDP}:tcp_position_error", weight=-0.2, params={"asset_cfg": ee, "command_name": "ee_pose"})
        self.rewards.end_effector_position_tracking_fine_grained = RewTerm(
            func=f"{MDP}:tcp_position_error_tanh", weight=0.1,
            params={"asset_cfg": ee, "std": 0.1, "command_name": "ee_pose"})
        self.rewards.end_effector_orientation_tracking = RewTerm(
            func=f"{MDP}:tcp_orientation_error", weight=-0.1, params={"asset_cfg": ee, "command_name": "ee_pose"})

        # Stock reset scales every joint by 0.5..1.5 (the jaw too); the Z1 starts
        # near home instead, arm only, clamped to the soft limits by the event.
        self.events.reset_robot_joints = EventTerm(
            func=mdp.reset_joints_by_offset, mode="reset",
            params={"position_range": (-0.1, 0.1), "velocity_range": (0.0, 0.0),
                    "asset_cfg": SceneEntityCfg("robot", joint_names=["joint[1-6]"])})


@configclass
class Z1ReachIkRelEnvCfg_PLAY(Z1ReachIkRelEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.observations.policy.enable_corruption = False


def register() -> None:
    import gymnasium as gym

    if TASK_ID not in gym.registry:
        gym.register(id=TASK_ID, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
                     kwargs={"env_cfg_entry_point": f"{__name__}:Z1ReachIkRelEnvCfg"})


register()
