"""Synergy primitive RL envs: Franka TRANSPORT and TILT of a held object, task-space action.

Pilot A (PLAN.md 9.2) teachers' envs, built on Isaac Lab's stock Franka lift scene
(`ik_rel_env_cfg.FrankaCubeLiftEnvCfg`: Franka with the high-PD drive, the DexCube, the
Seattle lab table). Importable WITHOUT a Kit app (config classes only); the terms live in
`primitive_mdp.py` and are named by string. What differs from the stock lift, and why, is
DECISIONS.md D20:

  * action (7,)   TCP delta pose [dx dy dz | rx ry rz] in the root frame through differential
                  IK + a gripper command in [0, 1] (PLAN.md 4.2). NOT the stock joint-position
                  action, and with the corrected TCP Jacobian of `z1_mdp.py`
  * reset         the object is HELD above the table (`primitive_mdp.reset_held_object`)
  * command       the primitive's parameters, new every episode, in the observation:
                  transport = target xyz; tilt = horizontal axis (x, y) + angle
  * randomised    object size and shape (per-axis scale, per env), friction (per env), mass
                  and start pose (per episode), all inside the ID partition of
                  `synergy/splits.py`
  * reward        a short hand-written REFERENCE, tagged `reward=handwritten` (D19)
  * success       `primitive_eval.py`: `synergy/primitives.py` Transport / Tilt, vectorised

Gym ids (registered on import): `Isaac-Synergy-Transport-Franka-v0`,
`Isaac-Synergy-Tilt-Franka-v0`, each with an RSL-RL PPO config (`rsl_rl_cfg_entry_point`)
that is the stock `LiftCubePPORunnerCfg` with the log-parameterised action std of D13.

API for the tasks that follow (Eureka registration, tracked PPO runs):

  * `primitive_mdp.sim_state(env)` + `primitive_eval.{held,error,success,rollout,summarise}`
  * replace `env_cfg.rewards` to train on another reward; set `env_cfg.reward_tag` with it
  * `select_reward("handwritten-v2")` before the config is built: the v2 hand-written reward
    (`{Transport,Tilt}RewardsV2Cfg`, terms in `primitive_reward_v2.py`); the default is v1
  * `make isaaclab.prim.{check,train,eval}` (scripts/primitive.sh)

Transport and tilt are never co-activated here: transport+tilt (pour) is a held-out pair.

PUSH and PRESS (DECISIONS.md D41, `Isaac-Synergy-{Push,Press}-Franka-v0`): the same scene,
action, randomisation partition and scorer module, with the object RESTING on the surface,
unheld, and the fingers closed on nothing (`primitive_mdp.reset_object_on_surface`). Their
policy observation is the executor's shared `priv-v1` vector (56,) + the command (push 3,
press 5) (+ the press clock, 1). Press adds a kinematic slab (the pressed surface) and one
filtered contact sensor per finger (D23). Press and push are never co-activated here either
(press+push = the held-out wipe pair), and neither env uses the wipe scene.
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
from isaaclab.assets import RigidObjectCfg  # noqa: E402
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg  # noqa: E402
from isaaclab.envs.mdp.actions.actions_cfg import (  # noqa: E402
    DifferentialInverseKinematicsActionCfg,
    JointPositionActionCfg,
)
from isaaclab.managers import CommandTermCfg  # noqa: E402
from isaaclab.managers import EventTermCfg as EventTerm  # noqa: E402
from isaaclab.managers import ObservationGroupCfg as ObsGroup  # noqa: E402
from isaaclab.managers import ObservationTermCfg as ObsTerm  # noqa: E402
from isaaclab.managers import RewardTermCfg as RewTerm  # noqa: E402
from isaaclab.managers import SceneEntityCfg  # noqa: E402
from isaaclab.managers import TerminationTermCfg as DoneTerm  # noqa: E402
from isaaclab.sensors.contact_sensor.contact_sensor_cfg import ContactSensorCfg  # noqa: E402
from isaaclab.utils.configclass import configclass  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg  # noqa: E402

from isaaclab_tasks.manager_based.manipulation.lift import mdp  # noqa: E402
from isaaclab_tasks.manager_based.manipulation.lift.config.franka import ik_rel_env_cfg  # noqa: E402
from isaaclab_tasks.manager_based.manipulation.lift.config.franka.agents.rsl_rl_ppo_cfg import (  # noqa: E402
    LiftCubePPORunnerCfg,
)
from isaaclab_tasks.manager_based.manipulation.lift.lift_env_cfg import ObjectTableSceneCfg  # noqa: E402

import force  # noqa: E402  (Kit-free)
import primitive_lab as lab  # noqa: E402

MDP = "primitive_mdp"
MDP_V2 = "primitive_reward_v2"  # the v2 reward's own terms (no Isaac Lab import)
COMMAND = "primitive"  # = primitive_eval.COMMAND_NAME
NEVER_RESAMPLE = (1.0e6, 1.0e6)  # s: the parameters change at a reset only


# ------------------------------------------------------------------ actions
@configclass
class TcpDeltaPoseActionCfg(DifferentialInverseKinematicsActionCfg):
    class_type: type | str = f"{MDP}:TcpDeltaPoseAction"
    max_delta: tuple[float, ...] = lab.ARM_MAX_DELTA
    """Bound on the scaled delta pose per control step (m, m, m, rad, rad, rad)."""


@configclass
class GripperCommandActionCfg(JointPositionActionCfg):
    class_type: type | str = f"{MDP}:GripperCommandAction"


def arm_action_cfg() -> TcpDeltaPoseActionCfg:
    return TcpDeltaPoseActionCfg(
        asset_name="robot",
        joint_names=[lab.ARM_JOINTS],
        body_name=lab.HAND_BODY,
        controller=DifferentialIKControllerCfg(
            command_type="pose", use_relative_mode=True, ik_method=lab.IK_METHOD
        ),
        scale=lab.ARM_ACTION_SCALE,
        body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=lab.TCP_OFFSET),
    )


def gripper_action_cfg() -> GripperCommandActionCfg:
    """ONE command for both fingers: 0 -> open (0.04 m each), 1 -> closed (0), linear; the
    term clips the command to [0, 1] itself."""
    return GripperCommandActionCfg(
        asset_name="robot",
        joint_names=[lab.FINGER_JOINTS],
        scale=-lab.FINGER_OPEN,
        offset=lab.FINGER_OPEN,
        use_default_offset=False,
    )


# ----------------------------------------------------------------- commands
@configclass
class TransportCommandCfg(CommandTermCfg):
    class_type: type | str = f"{MDP}:TransportCommand"
    asset_name: str = "robot"
    object_name: str = "object"
    ranges: tuple = lab.TRANSPORT_RANGES
    """((x_lo, x_hi), (y_lo, y_hi), (z_lo, z_hi)) of the target, robot root frame, metres."""
    min_distance: float = lab.TRANSPORT_MIN_DISTANCE


@configclass
class TiltCommandCfg(CommandTermCfg):
    class_type: type | str = f"{MDP}:TiltCommand"
    asset_name: str = "robot"
    object_name: str = "object"
    angle_range: tuple[float, float] = lab.TILT_ANGLE_RANGE


@configclass
class TransportCommandsCfg:
    primitive = TransportCommandCfg(resampling_time_range=NEVER_RESAMPLE)


@configclass
class TiltCommandsCfg:
    primitive = TiltCommandCfg(resampling_time_range=NEVER_RESAMPLE)


# ------------------------------------------------------------- observations
@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """Privileged state (PLAN.md 4.4), poses in the robot root frame."""

        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        tcp_pose = ObsTerm(func=f"{MDP}:tcp_pose_b")
        object_pose = ObsTerm(func=f"{MDP}:object_pose_b")
        object_size = ObsTerm(func=f"{MDP}:object_size_obs")
        command = ObsTerm(func=mdp.generated_commands, params={"command_name": COMMAND})
        progress = ObsTerm(func=f"{MDP}:primitive_progress", params={"command_name": COMMAND})
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


# ------------------------------------------------------------------- events
@configclass
class EventsCfg:
    # size AND shape, once per env, before the simulation starts (a USD scale)
    object_scale = EventTerm(
        func=mdp.randomize_rigid_body_scale,
        mode="prestartup",
        params={
            "scale_range": {
                "x": lab.OBJECT_SCALE_RANGE,
                "y": lab.OBJECT_SCALE_RANGE,
                "z": lab.OBJECT_SCALE_RANGE,
            },
            "asset_cfg": SceneEntityCfg("object"),
        },
    )
    # friction, once per env (PhysX material buckets are assigned on the CPU)
    object_friction = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("object"),
            "static_friction_range": lab.OBJECT_FRICTION_RANGE,
            "dynamic_friction_range": lab.OBJECT_FRICTION_RANGE,
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    object_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("object"),
            "mass_distribution_params": lab.OBJECT_MASS_RANGE,
            "operation": "abs",
        },
    )
    # after reset_all: the arm at the hold pose, the object between the closed fingers
    reset_held_object = EventTerm(
        func=f"{MDP}:reset_held_object",
        mode="reset",
        params={"joint_noise": lab.JOINT_NOISE, "inhand_noise": lab.INHAND_NOISE},
    )


# ------------------------------------------------------------- terminations
@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    object_released = DoneTerm(
        func=f"{MDP}:object_released", params={"max_distance": lab.RELEASE_DISTANCE}
    )


# ------------------------------------------------------------------ rewards
@configclass
class TransportRewardsCfg:
    """Hand-written REFERENCE reward, `reward=handwritten` (DECISIONS.md D19): a reference and
    a backup teacher, never Eureka or H3 evidence. Keep hold, bring the object to the target."""

    holding = RewTerm(func=f"{MDP}:holding", weight=1.0)
    target_tracking = RewTerm(
        func=f"{MDP}:held_tracking", weight=4.0, params={"std": 0.20, "command_name": COMMAND}
    )
    target_tracking_fine = RewTerm(
        func=f"{MDP}:held_tracking", weight=4.0, params={"std": 0.03, "command_name": COMMAND}
    )
    post_condition = RewTerm(
        func=f"{MDP}:post_condition", weight=2.0, params={"command_name": COMMAND}
    )
    action_rate = RewTerm(func=f"{MDP}:arm_action_rate_l2", weight=-1.0e-3)
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2, weight=-1.0e-4, params={"asset_cfg": SceneEntityCfg("robot")}
    )


@configclass
class TiltRewardsCfg:
    """Hand-written REFERENCE reward, `reward=handwritten` (DECISIONS.md D19): a reference and
    a backup teacher, never Eureka or H3 evidence. Keep hold, tilt by the angle about the
    axis, in place."""

    holding = RewTerm(func=f"{MDP}:holding", weight=1.0)
    angle_tracking = RewTerm(
        func=f"{MDP}:held_tracking", weight=4.0, params={"std": 0.50, "command_name": COMMAND}
    )
    angle_tracking_fine = RewTerm(
        func=f"{MDP}:held_tracking", weight=4.0, params={"std": 0.10, "command_name": COMMAND}
    )
    post_condition = RewTerm(
        func=f"{MDP}:post_condition", weight=2.0, params={"command_name": COMMAND}
    )
    off_axis = RewTerm(
        func=f"{MDP}:off_axis_rotation", weight=-0.5, params={"std": 0.5, "command_name": COMMAND}
    )
    drift = RewTerm(
        func=f"{MDP}:position_drift", weight=-0.5, params={"std": 0.10, "command_name": COMMAND}
    )
    action_rate = RewTerm(func=f"{MDP}:arm_action_rate_l2", weight=-1.0e-3)
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2, weight=-1.0e-4, params={"asset_cfg": SceneEntityCfg("robot")}
    )


def _v2_term(primitive: str, func: str, tag: str = lab.REWARD_TAG_V2) -> RewTerm:
    spec = lab.REWARD_V2_SPECS[tag][primitive]
    return RewTerm(
        func=f"{MDP_V2}:{func}",
        weight=spec["weight"],
        params={"std": spec["std"], "command_name": COMMAND},
    )


@configclass
class TransportRewardsV2Cfg(TransportRewardsCfg):
    """Hand-written reward v2, `reward=handwritten-v2` (DECISIONS.md D19: a reference and a
    backup teacher, never Eureka or H3 evidence). The reference reward plus a penalty on the
    object's rotation since the episode start: a transport is not a tilt."""

    orientation_hold = _v2_term("transport", "orientation_hold")


@configclass
class TiltRewardsV2Cfg(TiltRewardsCfg):
    """Hand-written reward v2, `reward=handwritten-v2` (DECISIONS.md D19: a reference and a
    backup teacher, never Eureka or H3 evidence). The reference reward (its `off_axis` and
    `drift` terms unchanged) plus a second, finer penalty on the object's displacement since
    the episode start: a tilt is not a transport."""

    drift_fine = _v2_term("tilt", "position_hold")


@configclass
class TransportRewardsV2bCfg(TransportRewardsCfg):
    """Hand-written reward v2, variant 2, `reward=handwritten-v2b` (DECISIONS.md D19: a
    reference and a backup teacher, never Eureka or H3 evidence): the orientation-hold term of
    `handwritten-v2` with the weight and std of `lab.REWARD_V2B` (D35)."""

    orientation_hold = _v2_term("transport", "orientation_hold", lab.REWARD_TAG_V2B)


@configclass
class TiltRewardsV2bCfg(TiltRewardsCfg):
    """Hand-written reward v2, variant 2, `reward=handwritten-v2b` (DECISIONS.md D19: a
    reference and a backup teacher, never Eureka or H3 evidence): the fine position-hold term
    of `handwritten-v2` with the weight and std of `lab.REWARD_V2B` (D35)."""

    drift_fine = _v2_term("tilt", "position_hold", lab.REWARD_TAG_V2B)


def _v2c_tilt_term(name: str) -> RewTerm:
    spec = lab.REWARD_V2C["tilt"]
    term = spec[name]
    params = {"ramp_steps": spec["ramp_steps"], "command_name": COMMAND}
    if "std" in term:
        return RewTerm(
            func=f"{MDP_V2}:position_hold_ramped",
            weight=term["weight"],
            params={"std": term["std"], **params},
        )
    return RewTerm(func=f"{MDP_V2}:displacement_ramped", weight=term["weight"], params=params)


@configclass
class TiltRewardsV2cCfg(TiltRewardsCfg):
    """Hand-written reward v2, variant 3, tilt only, `reward=handwritten-v2c` (DECISIONS.md
    D19: a reference and a backup teacher, never Eureka or H3 evidence; D37): the reference's
    `drift` and variant 2's `drift_fine` ramped in from 0 over training, plus a ramped linear
    displacement term (`lab.REWARD_V2C`)."""

    drift = _v2c_tilt_term("drift")
    drift_fine = _v2c_tilt_term("drift_fine")
    drift_linear = _v2c_tilt_term("drift_linear")


REWARD_CFGS = {
    "transport": {
        lab.REWARD_TAG: TransportRewardsCfg,
        lab.REWARD_TAG_V2: TransportRewardsV2Cfg,
        lab.REWARD_TAG_V2B: TransportRewardsV2bCfg,
    },
    "tilt": {
        lab.REWARD_TAG: TiltRewardsCfg,
        lab.REWARD_TAG_V2: TiltRewardsV2Cfg,
        lab.REWARD_TAG_V2B: TiltRewardsV2bCfg,
        lab.REWARD_TAG_V2C: TiltRewardsV2cCfg,
    },
}
_reward_tag = lab.REWARD_TAG


def select_reward(tag: str) -> None:
    """Which hand-written reward the env configs built AFTER this call carry. The default is
    the reference (`handwritten`); `primitive_train.py --reward handwritten-v2` calls this
    before upstream resolves the task. Scoring does not depend on it."""
    global _reward_tag
    if tag not in lab.REWARD_TAGS:
        raise KeyError(f"no hand-written reward {tag!r}; one of {lab.REWARD_TAGS}")
    _reward_tag = tag


def selected_reward() -> str:
    return _reward_tag


# --------------------------------------------------------------------- envs
@configclass
class HeldObjectEnvCfg(ik_rel_env_cfg.FrankaCubeLiftEnvCfg):
    """The stock Franka lift scene with a held object and the task-space action. Abstract:
    a subclass sets `primitive`, `commands` and `rewards`."""

    primitive: str = MISSING
    reward_tag: str = lab.REWARD_TAG
    """What `rewards` is: "handwritten" for the reference below. Whoever replaces
    `rewards` (Eureka) sets this too; it is saved with every run's env config."""

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = lab.EPISODE_S
        self.scene.replicate_physics = False  # per-env object scale
        self.scene.ee_frame.target_frames[0].offset.pos = list(lab.TCP_OFFSET)
        self.actions.arm_action = arm_action_cfg()
        self.actions.gripper_action = gripper_action_cfg()
        self.observations = ObservationsCfg()
        self.events = EventsCfg()
        self.terminations = TerminationsCfg()
        self.curriculum = None  # the stock one re-weights stock reward terms


@configclass
class TransportEnvCfg(HeldObjectEnvCfg):
    primitive: str = "transport"

    def __post_init__(self):
        super().__post_init__()
        self.commands = TransportCommandsCfg()
        self.reward_tag = _reward_tag
        self.rewards = REWARD_CFGS["transport"][_reward_tag]()


@configclass
class TiltEnvCfg(HeldObjectEnvCfg):
    primitive: str = "tilt"

    def __post_init__(self):
        super().__post_init__()
        self.commands = TiltCommandsCfg()
        self.reward_tag = _reward_tag
        self.rewards = REWARD_CFGS["tilt"][_reward_tag]()


ENV_CFGS = {"transport": TransportEnvCfg, "tilt": TiltEnvCfg}


# =============================================================================
# PUSH and PRESS (DECISIONS.md D41): one primitive per env, the object resting, unheld.
# =============================================================================
@configclass
class PushCommandCfg(CommandTermCfg):
    class_type: type | str = f"{MDP}:PushCommand"
    asset_name: str = "robot"
    object_name: str = "object"
    centre: tuple[float, float] = lab.PUSH_CENTRE
    direction_spread: float = lab.PUSH_DIR_SPREAD
    distance_range: tuple[float, float] = lab.PUSH_DISTANCE_RANGE


@configclass
class PressCommandCfg(CommandTermCfg):
    class_type: type | str = f"{MDP}:PressCommand"
    asset_name: str = "robot"
    object_name: str = "object"
    point_ranges: tuple = lab.PRESS_POINT_RANGES
    surface_top: float = lab.PRESS_SURFACE_TOP
    object_clearance: float = lab.PRESS_OBJECT_CLEARANCE
    force_min_range: tuple[float, float] = lab.PRESS_FORCE_MIN_RANGE
    band_width_range: tuple[float, float] = lab.PRESS_BAND_WIDTH_RANGE


@configclass
class PushCommandsCfg:
    primitive = PushCommandCfg(resampling_time_range=NEVER_RESAMPLE)


@configclass
class PressCommandsCfg:
    primitive = PressCommandCfg(resampling_time_range=NEVER_RESAMPLE)


@configclass
class PushObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """The executor's shared observation `priv-v1` (56, robot root frame; no contact
        sensor here, so `force_valid` = 0) + the command (dir_x, dir_y, distance)."""

        shared = ObsTerm(func=f"{MDP}:shared_observation", params={"command_name": COMMAND})
        command = ObsTerm(func=mdp.generated_commands, params={"command_name": COMMAND})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class PressObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """`priv-v1` (56; the contact force is measured here, `force_valid` = 1) + the command
        (point xyz in the root frame, force_min, force_max) + the press clock (s)."""

        shared = ObsTerm(func=f"{MDP}:shared_observation", params={"command_name": COMMAND})
        command = ObsTerm(func=mdp.generated_commands, params={"command_name": COMMAND})
        press_clock = ObsTerm(func=f"{MDP}:press_clock_obs", params={"command_name": COMMAND})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


def _object_scale_event() -> EventTerm:
    return EventTerm(
        func=mdp.randomize_rigid_body_scale,
        mode="prestartup",
        params={
            "scale_range": {
                "x": lab.OBJECT_SCALE_RANGE,
                "y": lab.OBJECT_SCALE_RANGE,
                "z": lab.OBJECT_SCALE_RANGE,
            },
            "asset_cfg": SceneEntityCfg("object"),
        },
    )


def _friction_event(asset: str, friction_range: tuple[float, float]) -> EventTerm:
    return EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(asset),
            "static_friction_range": friction_range,
            "dynamic_friction_range": friction_range,
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )


def _object_mass_event() -> EventTerm:
    return EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("object"),
            "mass_distribution_params": lab.OBJECT_MASS_RANGE,
            "operation": "abs",
        },
    )


def _resting_object_reset(surface_top: float) -> EventTerm:
    return EventTerm(
        func=f"{MDP}:reset_object_on_surface",
        mode="reset",
        params={"joint_noise": lab.JOINT_NOISE, "surface_top": surface_top},
    )


@configclass
class PushEventsCfg:
    """Object size / shape and friction per env, mass per episode (the held envs' ranges, the
    ID partition), then the arm at the hold pose and the object resting on the table."""

    object_scale = _object_scale_event()
    object_friction = _friction_event("object", lab.OBJECT_FRICTION_RANGE)
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    object_mass = _object_mass_event()
    reset_object = _resting_object_reset(lab.TABLE_TOP)


@configclass
class PressEventsCfg:
    """As push, the object resting on the slab, plus the slab's friction per env (D41)."""

    object_scale = _object_scale_event()
    object_friction = _friction_event("object", lab.OBJECT_FRICTION_RANGE)
    surface_friction = _friction_event("plate", lab.PRESS_SURFACE_FRICTION_RANGE)
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    object_mass = _object_mass_event()
    reset_object = _resting_object_reset(lab.PRESS_SURFACE_TOP)


@configclass
class PushTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    object_off_surface = DoneTerm(
        func=f"{MDP}:object_off_surface", params={"surface_top": lab.TABLE_TOP}
    )


@configclass
class PressTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    object_off_surface = DoneTerm(
        func=f"{MDP}:object_off_surface", params={"surface_top": lab.PRESS_SURFACE_TOP}
    )
    # never terminates: one press-clock sample per env step, after physics, before the resets
    press_clock = DoneTerm(func=f"{MDP}:press_clock", params={"command_name": COMMAND})


def _rew(func: str, weight: float, **params) -> RewTerm:
    return RewTerm(func=f"{MDP}:{func}", weight=weight, params={**params, "command_name": COMMAND})


@configclass
class PushRewardsCfg:
    """Hand-written REFERENCE reward, `reward=handwritten` (DECISIONS.md D19): a reference and
    a backup teacher, never Eureka or H3 evidence; untrained (D41). Reach behind the object,
    push it by the distance along the direction, stay on the line."""

    approach = _rew("push_approach", 1.0, std=0.10)
    progress = _rew("push_progress", 4.0, std=0.05)
    progress_fine = _rew("push_progress", 4.0, std=0.01)
    lateral = _rew("push_lateral", -1.0, std=0.02)
    post_condition = _rew("post_condition", 2.0)
    action_rate = RewTerm(func=f"{MDP}:arm_action_rate_l2", weight=-1.0e-3)
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2, weight=-1.0e-4, params={"asset_cfg": SceneEntityCfg("robot")}
    )


@configclass
class PushRewardsV2Cfg(PushRewardsCfg):
    """Hand-written push reward v2, `reward=handwritten-push-v2` (DECISIONS.md D19: a reference
    and a backup teacher, never Eureka or H3 evidence; D51): the reference with a longer-reaching
    `approach` term (`lab.REWARD_PUSH_V2`), felt from the start pose."""

    approach = _rew(
        "push_approach",
        lab.REWARD_PUSH_V2["push"]["weight"],
        std=lab.REWARD_PUSH_V2["push"]["std"],
    )


@configclass
class PressRewardsCfg:
    """Hand-written REFERENCE reward, `reward=handwritten` (DECISIONS.md D19): a reference and
    a backup teacher, never Eureka or H3 evidence; untrained (D41). Reach the point, press
    inside the band, keep it there."""

    approach = _rew("press_approach", 1.0, std=0.10)
    band = _rew("press_band", 4.0, std=5.0)
    band_fine = _rew("press_band", 4.0, std=1.0)
    post_condition = _rew("post_condition", 2.0)
    action_rate = RewTerm(func=f"{MDP}:arm_action_rate_l2", weight=-1.0e-3)
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2, weight=-1.0e-4, params={"asset_cfg": SceneEntityCfg("robot")}
    )


CONTACT_REWARD_CFGS = {
    "push": {lab.REWARD_TAG: PushRewardsCfg, lab.REWARD_TAG_PUSH_V2: PushRewardsV2Cfg},
    "press": {lab.REWARD_TAG: PressRewardsCfg},
}

PRESS_HISTORY_LENGTH = 2  # = the decimation: every physics step of an env step kept (D23(c))


def press_surface_cfg() -> RigidObjectCfg:
    """The pressed surface: a KINEMATIC rigid slab on the table (D23(b)), prim `Plate` (the
    filter target of `force.SENSOR_LAYOUT`). Its friction is randomised per env by an event;
    the spawn value is the range's middle."""
    mid = sum(lab.PRESS_SURFACE_FRICTION_RANGE) / 2
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Plate",
        init_state=RigidObjectCfg.InitialStateCfg(pos=list(lab.PRESS_SURFACE_POS)),
        spawn=sim_utils.CuboidCfg(
            size=lab.PRESS_SURFACE_SIZE,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=mid, dynamic_friction=mid
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.6, 0.6, 0.65)),
            activate_contact_sensors=True,
        ),
    )


def press_sensor_cfg(name: str) -> ContactSensorCfg:
    prim, filters = force.SENSOR_LAYOUT[name]
    return force.contact_sensor_cfg(prim, filters, PRESS_HISTORY_LENGTH, 0.0)


@configclass
class PressSceneCfg(ObjectTableSceneCfg):
    """The stock lift scene + the pressed slab + one filtered sensor per finger (D23(a))."""

    plate: RigidObjectCfg = press_surface_cfg()
    contact_left: ContactSensorCfg = press_sensor_cfg("contact_left")
    contact_right: ContactSensorCfg = press_sensor_cfg("contact_right")


@configclass
class ContactPrimitiveEnvCfg(HeldObjectEnvCfg):
    """Push / press: the held envs' scene, action and DR, the object RESTING, unheld. Their
    hand-written rewards are `CONTACT_REWARD_CFGS`."""

    def __post_init__(self):
        super().__post_init__()
        tags = CONTACT_REWARD_CFGS[self.primitive]
        if _reward_tag not in tags:
            raise KeyError(
                f"{self.primitive} has the hand-written rewards {sorted(tags)}; "
                f"{_reward_tag!r} is selected"
            )
        self.reward_tag = _reward_tag
        self.rewards = tags[_reward_tag]()


@configclass
class PushEnvCfg(ContactPrimitiveEnvCfg):
    primitive: str = "push"

    def __post_init__(self):
        super().__post_init__()
        self.commands = PushCommandsCfg()
        self.observations = PushObservationsCfg()
        self.events = PushEventsCfg()
        self.terminations = PushTerminationsCfg()


@configclass
class PressEnvCfg(ContactPrimitiveEnvCfg):
    primitive: str = "press"
    scene: PressSceneCfg = PressSceneCfg(num_envs=4096, env_spacing=2.5)

    def __post_init__(self):
        super().__post_init__()
        if self.decimation != PRESS_HISTORY_LENGTH:
            raise ValueError(
                f"decimation {self.decimation} != sensor history {PRESS_HISTORY_LENGTH} (D23(c))"
            )
        robot = self.scene.robot
        self.scene.robot = robot.replace(spawn=robot.spawn.replace(activate_contact_sensors=True))
        # every physics step refreshes the sensors: the history holds physics steps (D23(c))
        self.scene.lazy_sensor_update = False
        self.commands = PressCommandsCfg()
        self.observations = PressObservationsCfg()
        self.events = PressEventsCfg()
        self.terminations = PressTerminationsCfg()


CONTACT_ENV_CFGS = {"push": PushEnvCfg, "press": PressEnvCfg}


# --------------------------------------------------------------------- PPO
@configclass
class TransportPPORunnerCfg(LiftCubePPORunnerCfg):
    """Stock lift PPO; the ONLY change is the action std parameterisation (D13, D20)."""

    experiment_name = "synergy_transport_franka"

    def __post_init__(self):
        self.actor.distribution_cfg.std_type = lab.PPO_STD_TYPE


@configclass
class TiltPPORunnerCfg(LiftCubePPORunnerCfg):
    """Stock lift PPO; the ONLY change is the action std parameterisation (D13, D20)."""

    experiment_name = "synergy_tilt_franka"

    def __post_init__(self):
        self.actor.distribution_cfg.std_type = lab.PPO_STD_TYPE


AGENT_CFGS = {"transport": TransportPPORunnerCfg, "tilt": TiltPPORunnerCfg}


@configclass
class CappedGaussianCfg(RslRlMLPModelCfg.GaussianDistributionCfg):
    """`primitive_ppo.CappedGaussianDistribution`: log std, never above `max_std` (D51)."""

    class_name: str = "primitive_ppo:CappedGaussianDistribution"
    std_type: str = lab.PPO_STD_TYPE
    max_std: float = lab.PPO_CONTACT_MAX_STD


def capped_gaussian_cfg(stock) -> CappedGaussianCfg:
    """The push / press action distribution: the stock one's initial std, log and capped. Both
    trainers (`primitive_train.py` and Eureka's) read it from the task's agent config."""
    return CappedGaussianCfg(init_std=stock.init_std)


@configclass
class PushPPORunnerCfg(LiftCubePPORunnerCfg):
    """Stock lift PPO; the ONLY change is the action std: log (D13, D20, D41), capped (D51)."""

    experiment_name = "synergy_push_franka"

    def __post_init__(self):
        self.actor.distribution_cfg = capped_gaussian_cfg(self.actor.distribution_cfg)


@configclass
class PressPPORunnerCfg(LiftCubePPORunnerCfg):
    """Stock lift PPO; the ONLY change is the action std: log (D13, D20, D41), capped (D51)."""

    experiment_name = "synergy_press_franka"

    def __post_init__(self):
        self.actor.distribution_cfg = capped_gaussian_cfg(self.actor.distribution_cfg)


CONTACT_AGENT_CFGS = {"push": PushPPORunnerCfg, "press": PressPPORunnerCfg}


def register() -> None:
    import gymnasium as gym

    envs = {**ENV_CFGS, **CONTACT_ENV_CFGS}
    agents = {**AGENT_CFGS, **CONTACT_AGENT_CFGS}
    for primitive, task in lab.ALL_TASKS.items():
        if task not in gym.registry:
            gym.register(
                id=task,
                entry_point="isaaclab.envs:ManagerBasedRLEnv",
                disable_env_checker=True,
                kwargs={
                    "env_cfg_entry_point": f"{__name__}:{envs[primitive].__name__}",
                    "rsl_rl_cfg_entry_point": f"{__name__}:{agents[primitive].__name__}",
                },
            )


register()
