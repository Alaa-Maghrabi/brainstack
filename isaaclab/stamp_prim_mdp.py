"""Terms of the single-primitive stamp envs (`stamp_prim_env.py`, D49): import ONLY after Kit has
booted.

  * `StampCommand`     ONE primitive per env (press, or tilt, or `mixed` = half the envs each, for
                       data collection), its parameters from the episode's task, the press clock
  * `reset_episode`    the episode of a seed: env i = seed `first_seed + i`, or, with a bank, a
                       random one of `bank_size` train seeds (`stamp_prim_lab.episodes`)
  * `prim_state`       `stamp_mdp.sim_state`, the press force counted only while the stamp is held
  * `press_input`, `tilt_input`   the 62 / 48 values the press and tilt teachers read (D41, D20)
  * `shared_observation`          the executor's `priv-v1` with the stamp's surface force
  * the hand-written reward terms of the press (tilt uses `primitive_envs`' own)

`primitive_mdp`'s force terms read the FINGERTIPS and are not used here.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch  # noqa: E402

from isaaclab.utils.math import quat_apply  # noqa: E402
from isaaclab_tasks.manager_based.manipulation.lift import mdp  # noqa: E402

import force  # noqa: E402
import primitive_eval  # noqa: E402
import primitive_mdp  # noqa: E402
import stamp_lab  # noqa: E402
import stamp_mdp  # noqa: E402
import stamp_prim_lab as plab  # noqa: E402
from primitive_mdp import _t  # noqa: E402
from synergy import primitives  # noqa: E402
from synergy.executor import observation as shared_obs  # noqa: E402

COMMAND = primitive_eval.COMMAND_NAME


# ------------------------------------------------------------------ state
def prim_state(env) -> dict:
    """`stamp_mdp.sim_state`; a stamp that is not held passes no tool force (D49(a))."""
    state = stamp_mdp.sim_state(env)
    state["normal_force"] = state["normal_force"] * primitive_eval.held(state)
    return state


def surface_force(env) -> torch.Tensor:
    """(N, 3) the surface's force on the stamp (N, world)."""
    return force.contact_force(env, stamp_lab.FORCE_SOURCE.sensor_names, True)


def foot_w(env) -> torch.Tensor:
    """(N, 3) lowest point of the round foot, world."""
    p = stamp_mdp.params_of(env)
    obj = env.scene["object"].data
    down = torch.zeros(env.num_envs, 3, device=env.device)
    down[:, 2] = p.ball_depth
    out = _t(obj.root_pos_w)[:, :3] + quat_apply(_t(obj.root_quat_w), down)
    out[:, 2] -= p.foot_radius
    return out


# ------------------------------------------------------------------ reset
def _bank(env) -> dict:
    bank = getattr(env, "_stamp_prim_bank", None)
    if bank is None:
        n = int(env.cfg.bank_size) or env.num_envs
        rows = plab.episodes(int(env.cfg.first_seed), n, stamp_mdp.params_of(env))
        bank = env._stamp_prim_bank = {
            k: torch.as_tensor(
                v, device=env.device, dtype=torch.float32 if v.dtype.kind == "f" else None
            )
            for k, v in rows.items()
        }
        env.stamp_start = {
            "joint_pos": torch.zeros(env.num_envs, 7, device=env.device),
            "inhand_xz": torch.zeros(env.num_envs, 2, device=env.device),
            "mass": torch.zeros(env.num_envs, device=env.device),
        }
        env.stamp_task = torch.zeros(env.num_envs, 5, device=env.device)
        env.stamp_saved = None
        env.stamp_seed = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        env.stamp_surface = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return bank


def reset_episode(env, env_ids) -> None:
    """Reset event: write the episode's start and task of `env_ids`, then T7's own reset."""
    bank = _bank(env)
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    if int(env.cfg.bank_size):
        rows = torch.randint(int(env.cfg.bank_size), (len(ids),), device=env.device)
    else:
        rows = ids
    tilts = is_tilt(env)[ids]
    env.stamp_start["joint_pos"][ids] = torch.where(
        tilts[:, None], bank["tilt_joint_pos"][rows], bank["joint_pos"][rows]
    )
    for k in ("inhand_xz", "mass"):
        env.stamp_start[k][ids] = bank[k][rows]
    env.stamp_task[ids] = bank["task"][rows]
    env.stamp_seed[ids] = bank["seed"][rows]
    env.stamp_surface[ids] = bank["surface"][rows] & tilts
    stamp_mdp.reset_to_episode(env, ids)


def is_tilt(env) -> torch.Tensor:
    """(N,) bool: the envs that tilt; the others press."""
    out = getattr(env, "_stamp_is_tilt", None)
    if out is None:
        out = env._stamp_is_tilt = torch.as_tensor(
            plab.tilt_envs(env.cfg.primitive, env.num_envs), device=env.device
        )
    return out


# ------------------------------------------------------------------ the command
class StampCommand(primitive_mdp.PrimitiveCommand):
    """One primitive per env for the whole episode. `command`: press (N, 5) point in the root
    frame + band; tilt (N, 3) axis + angle; mixed: both, the inactive one zero."""

    def __init__(self, cfg, env):
        self.primitive = env.cfg.primitive
        self.dim = {"press": 5, "tilt": 3, plab.MIXED: 8}[self.primitive]
        size = plab.object_size(stamp_lab.variant(env.cfg.variant))
        env._synergy_object_size = torch.tensor(size, device=env.device).repeat(env.num_envs, 1)
        self.is_tilt = is_tilt(env)
        self.press_cmd = torch.zeros(env.num_envs, 5, device=env.device)
        self.tilt_cmd = torch.zeros(env.num_envs, 3, device=env.device)
        self.rows = 0  # parameter rows commanded so far, and how many named both
        self.coactive = 0
        super().__init__(cfg, env)
        self.timer = primitive_eval.PressTimer(self.num_envs, env.step_dt, like=self._command)
        for name in ("in_band_s", "coactive"):
            self.metrics[name] = torch.zeros(self.num_envs, device=self.device)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        self.timer.reset(env_ids)

    def _sample(self, env_ids):
        p = stamp_mdp.params_of(self._env)
        task = self._env.stamp_task[env_ids]
        tilts = self.is_tilt[env_ids][:, None]
        point = torch.tensor([*p.press_xy, p.surface_top], device=self.device).expand(len(task), 3)
        self.press_cmd[env_ids] = torch.cat([point, task[:, 3:]], -1) * ~tilts
        self.tilt_cmd[env_ids] = task[:, :3] * tilts
        self._command[env_ids] = {
            "press": self.press_cmd,
            "tilt": self.tilt_cmd,
            plab.MIXED: torch.cat([self.press_cmd, self.tilt_cmd], -1),
        }[self.primitive][env_ids]
        self.rows += len(task)
        self.coactive += plab.check_alone(self.theta()[env_ids])

    def theta(self) -> torch.Tensor:
        """(N, PARAM_DIM) packed parameters (`primitives.pack_params` slots), the env's own only."""
        out = torch.zeros(self.num_envs, primitives.PARAM_DIM, device=self.device)
        out[:, plab._slots("press")] = self.press_cmd
        out[:, plab._slots("tilt")] = self.tilt_cmd
        return out

    def params(self) -> torch.Tensor:
        """`primitive_eval`'s params: press has its point in the world frame."""
        if self.primitive != "press":
            return self._command
        point = self._command[:, :3] + _t(self.robot.data.root_pos_w)[:, :3]
        return torch.cat([point, self._command[:, 3:]], -1)

    @property
    def in_band_s(self) -> torch.Tensor:
        return self.timer.in_band_s

    def _pick(self, what, state: dict, **press_kw) -> torch.Tensor:
        if self.primitive == "tilt":
            return what("tilt", state, self.tilt_cmd, self.ref_obj_quat_w)
        press = what("press", state, self.press_cmd, **press_kw)
        if self.primitive == "press":
            return press
        return torch.where(
            self.is_tilt, what("tilt", state, self.tilt_cmd, self.ref_obj_quat_w), press
        )

    def success_now(self, state: dict) -> torch.Tensor:
        return self._pick(primitive_eval.success, state, in_band_s=self.in_band_s)

    def error_now(self, state: dict) -> torch.Tensor:
        return self._pick(primitive_eval.error, state)

    def _update_metrics(self):
        state = prim_state(self._env)
        self.metrics["error"][:] = self.error_now(state)
        self.metrics["held"][:] = primitive_eval.held(state).float()
        self.metrics["success"][:] = self.success_now(state).float()
        self.metrics["in_band_s"][:] = self.in_band_s.float()
        self.metrics["coactive"][:] = float(self.coactive)


def term_of(env) -> StampCommand:
    return env.command_manager.get_term(COMMAND)


def press_clock(env) -> torch.Tensor:
    """Termination term that never terminates: one press-clock sample per env step, after the
    physics and before the resets (as `primitive_mdp.press_clock`)."""
    term = term_of(env)
    term.timer.update(prim_state(env)["normal_force"], term.press_cmd[:, 3], term.press_cmd[:, 4])
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


# ------------------------------------------------------------------ observations
def shared_observation(env) -> torch.Tensor:
    """(N, 56) `priv-v1`: the contact force is the surface's on the stamp, `force_valid` = 1."""
    state = primitive_mdp.shared_state(env, COMMAND)
    state["contact_force"] = surface_force(env)
    return shared_obs.build(state)


def press_input(env) -> torch.Tensor:
    """(N, 62) the press teacher's input (`primitive_envs.PressObservationsCfg`)."""
    term = term_of(env)
    return torch.cat([shared_observation(env), term.press_cmd, term.in_band_s.float()[:, None]], -1)


def tilt_input(env) -> torch.Tensor:
    """(N, 48) the tilt teacher's input (`primitive_envs.ObservationsCfg`, same order)."""
    term = term_of(env)
    return torch.cat(
        [
            mdp.joint_pos_rel(env),
            mdp.joint_vel_rel(env),
            primitive_mdp.tcp_pose_b(env),
            primitive_mdp.object_pose_b(env),
            primitive_mdp.object_size(env),
            term.tilt_cmd,
            primitive_eval.tilt_rotvec(stamp_mdp.sim_state(env), term.ref_obj_quat_w),
            mdp.last_action(env),
        ],
        -1,
    )


# ------------------------------------------------------------------ the press reward (D49(e))
def holding(env) -> torch.Tensor:
    return primitive_eval.held(prim_state(env)).float()


def foot_approach(env, std: float) -> torch.Tensor:
    """While held: 1 - tanh(|foot - press point| / std)."""
    gap = torch.linalg.norm(foot_w(env) - term_of(env).params()[:, :3], dim=-1)
    return holding(env) * (1 - torch.tanh(gap / std))


def press_band(env, std: float) -> torch.Tensor:
    """While the held stamp touches: 1 - tanh(N outside the band / std)."""
    state = prim_state(env)
    touching = (state["normal_force"] > force.CONTACT_THRESHOLD).float()
    return touching * (1 - torch.tanh(term_of(env).error_now(state) / std))


def post_condition(env) -> torch.Tensor:
    return term_of(env).success_now(prim_state(env)).float()


def stamp_rotation(env, std: float) -> torch.Tensor:
    """tanh(|stamp rotation since the start| / std): a press is not a tilt."""
    rv = primitive_eval.tilt_rotvec(stamp_mdp.sim_state(env), term_of(env).ref_obj_quat_w)
    return torch.tanh(torch.linalg.norm(rv, dim=-1) / std)


# `stamp-v2` (D49): the same terms, worth less the more the stamp has turned since the start
def upright(env) -> torch.Tensor:
    """While held: 1 for a stamp that has not turned, falling on a wide (1 rad, so that a stamp
    lying on its side still has a slope back) and a fine scale (0.25 rad)."""
    rv = primitive_eval.tilt_rotvec(stamp_mdp.sim_state(env), term_of(env).ref_obj_quat_w)
    turn = torch.linalg.norm(rv, dim=-1)
    return holding(env) * (1 - 0.5 * torch.tanh(turn) - 0.5 * torch.tanh(turn / 0.25))


def upright_approach(env, std: float) -> torch.Tensor:
    return upright(env) * foot_approach(env, std)


def upright_band(env, std: float) -> torch.Tensor:
    return upright(env) * press_band(env, std)


def upright_band_centre(env, std: float) -> torch.Tensor:
    """While the held stamp touches: 1 - tanh(|force - middle of the band| / std)."""
    f, cmd = prim_state(env)["normal_force"], term_of(env).press_cmd
    off = torch.abs(f - 0.5 * (cmd[:, 3] + cmd[:, 4]))
    return upright(env) * (f > force.CONTACT_THRESHOLD).float() * (1 - torch.tanh(off / std))


def upright_post_condition(env) -> torch.Tensor:
    return upright(env) * post_condition(env)


# ------------------------------------------------------------------ the scripted press (D55)
class ScriptedPress:
    """`stamp_press_script.PressScript` on the env, as an rsl_rl-style policy: `__call__(obs)` ->
    RAW action (N, 7), `reset(dones)`. Hand tool-down, gripper closed. In a mixed env the tilt
    envs get an action too; the caller does not use it."""

    def __init__(self, env, reference: str = "free"):
        import stamp_press_script as script

        if reference not in script.REFERENCES:
            raise ValueError(f"reference must be one of {script.REFERENCES}, got {reference!r}")
        self.env, self.script, self.reference = env, script, reference
        p = stamp_mdp.params_of(env)
        self.depth = p.ball_depth
        self.law = script.PressScript(env.num_envs, env.step_dt, p.foot_radius, env.device)
        self.foot_in_hand = torch.zeros(env.num_envs, 3, device=env.device)
        self.down = torch.tensor(stamp_lab.TOOL_DOWN, device=env.device).repeat(env.num_envs, 1)

    def reset(self, dones=None) -> None:
        self.law.reset(None if dones is None else dones.bool().to(self.env.device))

    def _rebase(self, mask) -> None:
        """For the envs in `mask` the law goes on from the height the arm's HELD target (D34,
        root frame) commands now. An arm that has no held target yet (right after a reset) is
        left alone: the law reads its start from the measured foot."""
        arm = self.env.action_manager.get_term("arm_action").hold_state()
        lever_z = quat_apply(self.down, self.foot_in_hand)[:, 2]
        height = arm["pos"][:, 2] + lever_z - term_of(self.env).press_cmd[:, 2] - self.law.radius
        self.law.rebase(height, mask & ~arm["anchor"])

    def takeover(self, mask) -> None:
        """The law is about to drive the envs in `mask` (N,) bool, after another controller may
        have. `held` (D64): it goes on from the command as it is; with the law itself driving
        before, that is the height it already has. `free` (D55): nothing."""
        if self.reference == "held":
            self._rebase(mask.bool().to(self.env.device) & ~self.law.fresh)

    def __call__(self, _obs=None, active=None) -> torch.Tensor:
        """`active` (N,) bool: the law is stepped for those envs only (`PressScript.target`)."""
        from isaaclab.utils.math import quat_apply_inverse

        env, term = self.env, term_of(self.env)
        origins = _t(env.scene.env_origins)
        ee = env.scene["ee_frame"].data
        ee_pos, ee_quat = _t(ee.target_pos_w)[:, 0, :], _t(ee.target_quat_w)[:, 0, :]
        centre = foot_w(env)
        centre[:, 2] += self.law.radius
        fresh = self.law.fresh.clone()
        if active is not None:
            fresh &= active.bool().to(env.device)
        self.foot_in_hand[fresh] = quat_apply_inverse(ee_quat, centre - ee_pos)[fresh]
        if self.reference == "held":  # a first step after another controller has driven
            self._rebase(fresh)
        point = term.press_cmd[:, :3] + _t(term.robot.data.root_pos_w)[:, :3]
        goal = self.law.target(
            centre,
            point,
            prim_state(env)["normal_force"],
            term.press_cmd[:, 3],
            term.press_cmd[:, 4],
            active=active,
        )
        tcp = goal - quat_apply(self.down, self.foot_in_hand) - origins
        return stamp_mdp.tcp_action(env, tcp, self.down, self.script.MAX_DPOS, self.script.MAX_DROT)
