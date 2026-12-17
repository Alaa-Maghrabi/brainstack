"""Press alone and tilt alone on the held stamp (DECISIONS.md D49): T7's scene, ONE primitive.

Config classes only (importable WITHOUT a Kit app); the terms live in `stamp_prim_mdp.py` and are
named by string. Gym ids `Isaac-Synergy-StampPress-Franka-v0`, `Isaac-Synergy-StampTilt-Franka-v0`,
each with the stock lift PPO config + log std (D13).

  * scene, action, physics, arm start, stamp, mass, task draws   `stamp_env.py`, unchanged. Only
    `contact_stamp` is kept of its sensors (the others are read by its checks, not by a policy)
  * command      one term, one primitive (`cfg.primitive`; `mixed` = half the envs each, only for
                 the executor's data, `select_mode`)
  * episodes     `bank_size` train seeds drawn at random (training), or with `bank_size = 0`
                 env i = seed `first_seed + i` (scoring, `score_cfg`)
  * reward       hand-written (D19): `select_reward`
"""

from __future__ import annotations

import sys
from dataclasses import MISSING
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# Config classes ONLY: nothing here may load pxr before Kit (z1_mdp.py docstring).
from isaaclab.managers import CommandTermCfg  # noqa: E402
from isaaclab.managers import EventTermCfg as EventTerm  # noqa: E402
from isaaclab.managers import ObservationGroupCfg as ObsGroup  # noqa: E402
from isaaclab.managers import ObservationTermCfg as ObsTerm  # noqa: E402
from isaaclab.managers import RewardTermCfg as RewTerm  # noqa: E402
from isaaclab.managers import SceneEntityCfg  # noqa: E402
from isaaclab.managers import TerminationTermCfg as DoneTerm  # noqa: E402
from isaaclab.utils.configclass import configclass  # noqa: E402

from isaaclab_tasks.manager_based.manipulation.lift import mdp  # noqa: E402
from isaaclab_tasks.manager_based.manipulation.lift.config.franka.agents.rsl_rl_ppo_cfg import (  # noqa: E402
    LiftCubePPORunnerCfg,
)

import primitive_envs  # noqa: E402
import primitive_lab as lab  # noqa: E402
import stamp_env  # noqa: E402
import stamp_lab  # noqa: E402
import stamp_prim_lab as plab  # noqa: E402

MDP = "stamp_prim_mdp"
UNUSED_SENSORS = ("contact_left", "contact_right", "contact_hand", "grip_left", "grip_right")


@configclass
class StampCommandCfg(CommandTermCfg):
    class_type: type | str = f"{MDP}:StampCommand"
    asset_name: str = "robot"
    object_name: str = "object"


@configclass
class CommandsCfg:
    primitive = StampCommandCfg(resampling_time_range=primitive_envs.NEVER_RESAMPLE)


@configclass
class PressObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """62 values, the press env's (`primitive_envs.PressObservationsCfg`)."""

        values = ObsTerm(func=f"{MDP}:press_input")

    policy: PolicyCfg = PolicyCfg()


@configclass
class TiltObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """48 values, the tilt env's (`primitive_envs.ObservationsCfg`)."""

        values = ObsTerm(func=f"{MDP}:tilt_input")

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    restore_start = EventTerm(func=f"{MDP}:reset_episode", mode="reset")


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    object_released = DoneTerm(
        func="primitive_mdp:object_released", params={"max_distance": lab.RELEASE_DISTANCE}
    )
    # never terminates: one press-clock sample per env step, after physics, before the resets
    press_clock = DoneTerm(func=f"{MDP}:press_clock")


def _rew(func: str, weight: float, **params) -> RewTerm:
    return RewTerm(func=f"{MDP}:{func}", weight=weight, params=params)


@configclass
class PressRewardsCfg:
    """Hand-written, `reward=handwritten-stamp-v1` (D19: never Eureka or H3 evidence). Keep hold,
    bring the foot to the point, press inside the band, do not turn the stamp."""

    holding = _rew("holding", 1.0)
    approach = _rew("foot_approach", 1.0, std=0.10)
    approach_fine = _rew("foot_approach", 1.0, std=0.02)
    band = _rew("press_band", 4.0, std=5.0)
    band_fine = _rew("press_band", 4.0, std=1.0)
    post_condition = _rew("post_condition", 2.0)
    rotation = _rew("stamp_rotation", -0.5, std=0.25)
    action_rate = RewTerm(func="primitive_mdp:arm_action_rate_l2", weight=-1.0e-3)
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2, weight=-1.0e-4, params={"asset_cfg": SceneEntityCfg("robot")}
    )


@configclass
class PressRewardsV2Cfg:
    """Hand-written, `reward=handwritten-stamp-v2` (D49, D19). `stamp-v1` let the policy lay the
    stamp on its side and chatter at the band's edges. Every task term is now scaled by how upright
    the stamp still is, and the force is also drawn to the middle of the band. No term is negative
    but the two small motion costs, so letting go of the stamp never pays."""

    holding = _rew("holding", 1.0)
    upright = _rew("upright", 2.0)
    approach = _rew("upright_approach", 1.0, std=0.10)
    approach_fine = _rew("upright_approach", 1.0, std=0.02)
    band = _rew("upright_band", 4.0, std=5.0)
    band_fine = _rew("upright_band", 4.0, std=1.0)
    band_centre = _rew("upright_band_centre", 2.0, std=2.0)
    post_condition = _rew("upright_post_condition", 4.0)
    action_rate = RewTerm(func="primitive_mdp:arm_action_rate_l2", weight=-1.0e-3)
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2, weight=-1.0e-4, params={"asset_cfg": SceneEntityCfg("robot")}
    )


# Tilt: the terms and weights of the kept tilt teacher (`handwritten-v2b`, D35), unchanged.
REWARD_CFGS = {
    "press": {"handwritten-stamp-v1": PressRewardsCfg, "handwritten-stamp-v2": PressRewardsV2Cfg},
    "tilt": {"handwritten-stamp-v1": primitive_envs.TiltRewardsV2bCfg},
}
_reward_tag = {p: tags[0] for p, tags in plab.REWARD_TAGS.items()}


def select_reward(primitive: str, tag: str) -> None:
    """The hand-written reward of the primitive's env configs built AFTER this call."""
    if tag not in plab.REWARD_TAGS[primitive]:
        raise KeyError(f"no {primitive} reward {tag!r}; one of {plab.REWARD_TAGS[primitive]}")
    _reward_tag[primitive] = tag


@configclass
class StampPrimEnvCfg(stamp_env.StampEnvCfg):
    """Abstract: a subclass sets `primitive`, the observation and the reward."""

    primitive: str = MISSING
    reward_tag: str = MISSING
    bank_size: int = plab.TRAIN_BANK
    """0: env i is the episode of seed `first_seed + i`; else a random one of this many seeds."""

    def __post_init__(self):
        super().__post_init__()
        p = stamp_lab.variant(self.variant)
        # the press reads the stamp's force: only with its passing known-load record (D46(c)).
        # T7's own evaluator (press AND tilt) stays off: nothing here runs the compound.
        stamp_lab.require_force_check(stamp_lab.committed_record(p), p)
        self.use_committed_record = False
        self.scene.num_envs = 4096
        for name in UNUSED_SENSORS:
            setattr(self.scene, name, None)
        self.episode_length_s = lab.EPISODE_S
        # a buffer size, not physics: 4096 envs overflowed the scene's 16 * 1024 by 1 to 6 pairs
        self.sim.physics.gpu_total_aggregate_pairs_capacity = 64 * 1024
        self.commands = CommandsCfg()
        self.events = EventsCfg()
        self.terminations = TerminationsCfg()


@configclass
class StampPressEnvCfg(StampPrimEnvCfg):
    primitive: str = "press"
    reward_tag: str = plab.REWARD_TAGS["press"][0]

    def __post_init__(self):
        super().__post_init__()
        self.observations = PressObservationsCfg()
        self.reward_tag = _reward_tag["press"]
        self.rewards = REWARD_CFGS["press"][self.reward_tag]()


@configclass
class StampTiltEnvCfg(StampPrimEnvCfg):
    primitive: str = "tilt"
    reward_tag: str = plab.REWARD_TAGS["tilt"][0]

    def __post_init__(self):
        super().__post_init__()
        self.observations = TiltObservationsCfg()
        self.reward_tag = _reward_tag["tilt"]
        self.rewards = REWARD_CFGS["tilt"][self.reward_tag]()


def score_cfg(env_cfg, first_seed: int, episodes: int):
    """Env i = the episode of seed `first_seed + i`, the same for every policy."""
    for s in (first_seed, first_seed + episodes - 1):
        stamp_lab.check_seed(s)
    env_cfg.bank_size = 0
    env_cfg.first_seed = env_cfg.seed = int(first_seed)
    env_cfg.scene.num_envs = int(episodes)
    return env_cfg


def collect_cfg(env_cfg, num_envs: int, seed: int):
    """The executor's data: half the envs press, half tilt, no release termination (an env that
    resets by itself would start another episode in the middle of a chunk) and no reward."""
    env_cfg.primitive = plab.MIXED
    env_cfg.terminations.object_released = None
    env_cfg.rewards = stamp_env.EmptyCfg()
    env_cfg.scene.num_envs = int(num_envs)
    env_cfg.seed = int(seed)
    return env_cfg


# --------------------------------------------------------------------- PPO
@configclass
class StampPressPPORunnerCfg(LiftCubePPORunnerCfg):
    """Stock lift PPO; the ONLY change is the action std parameterisation (D13, D20)."""

    experiment_name = "synergy_stamp_press_franka"

    def __post_init__(self):
        self.actor.distribution_cfg.std_type = lab.PPO_STD_TYPE


@configclass
class StampTiltPPORunnerCfg(LiftCubePPORunnerCfg):
    """Stock lift PPO; the ONLY change is the action std parameterisation (D13, D20)."""

    experiment_name = "synergy_stamp_tilt_franka"

    def __post_init__(self):
        self.actor.distribution_cfg.std_type = lab.PPO_STD_TYPE


ENV_CFGS = {"press": StampPressEnvCfg, "tilt": StampTiltEnvCfg}
AGENT_CFGS = {"press": StampPressPPORunnerCfg, "tilt": StampTiltPPORunnerCfg}


def register() -> None:
    import gymnasium as gym

    for primitive, task in plab.TASKS.items():
        if task not in gym.registry:
            gym.register(
                id=task,
                entry_point="isaaclab.envs:ManagerBasedRLEnv",
                disable_env_checker=True,
                kwargs={
                    "env_cfg_entry_point": f"{__name__}:{ENV_CFGS[primitive].__name__}",
                    "rsl_rl_cfg_entry_point": f"{__name__}:{AGENT_CFGS[primitive].__name__}",
                },
            )


register()
