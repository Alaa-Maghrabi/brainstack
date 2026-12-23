"""Isaac Lab Franka adapter for ``generator.run_episode`` — Kit python only (GPU).

Scene: the stock ``Isaac-Lift-Cube-Franka-IK-Rel-v0`` (Isaac Lab v3.0.0-beta2.patch1,
D8): task-space relative-pose actions through differential IK (PLAN.md §4.2), the
DexCube on the Seattle lab table. ``configure(env_cfg, ...)`` changes only what the
generator needs and says so:

* one env; no time-out / drop termination inside an episode (the generator ends
  episodes; an env auto-reset mid-episode would silently splice two episodes);
* contact sensors on the two fingers (``activate_contact_sensors`` on the robot
  spawn) — the press post-condition reads their net +z force;
* the cube's uniform scale = the run's object instance (split DR partition);
* the command's debug marker off;
* the arm term = ``ik_actions.TcpDifferentialIKAction`` (``isaaclab/ik_actions.py``), the
  stock differential-IK term with a correct body-offset Jacobian. The stock term's linear
  rows are 36 to 51 % off for this TCP (measured, t_b04ddf36, DECISIONS.md D29): a commanded
  pure rotation also moved the TCP about 19 cm per radian. Offset (0.107 m), scale, DLS and
  relative mode are the stock scene's, so what an action MEANS is unchanged.
  ``ik_term="stock"`` keeps the stock term, for paired comparisons only.
* DEFAULT since D39 (t_b178938a): ``ik_term="held"`` = ``primitive_mdp.TcpDeltaPoseAction``,
  the same corrected term holding its commanded target (D34): a zero action keeps the last
  commanded TCP pose. The stock scene's offset, scale, DLS and controller are kept; the D20
  per-step bound (``primitive_lab.ARM_MAX_DELTA``) comes with the term. The experts still
  compute an offset from the MEASURED pose (closed loop); ``contract_action`` turns it into
  the delta from the held target that reaches the same goal (``lead_compensated_delta``, as
  D34 did for the env check's scripted controller), and that is the action the generator
  sends AND records. ``ik_term="corrected"`` = the pre-D39 term (relative to the measured
  pose: a zero action re-targets wherever the arm has sagged, D33 / t_b178938a).

Conventions (match ``synergy.primitives``): env-local positions (env origin
subtracted), quaternions ``(x, y, z, w)`` (Isaac Lab 3.0's order), the schema
action ``[dpos (m), drot (rad), gripper 0 open / 1 closed]`` mapped onto the IK-Rel
action ``[dpos / 0.5, drot / 0.5, -1 close / +1 open]`` (``DifferentialInverseKinematicsActionCfg``
scale 0.5, ``BinaryJointPositionAction``: negative = close).

:class:`FrankaStampAdapter` is the same protocol on T7's scene (``isaaclab/stamp_env.py``,
DECISIONS.md D46, D47): a stamp held from the start, restored from a saved
``start_states.HeldStartState``.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from synergy import primitives, start_states
from synergy.primitives import SimState

TASK = "Isaac-Lift-Cube-Franka-IK-Rel-v0"
IK_SCALE = 0.5
DEXCUBE_EDGE = 2 * start_states.DEXCUBE_HALF
SETTLE_STEPS = 15          # zero-action steps after a restore, before step 0 (not logged)
# The arm action term per `ik_term`: (class_type to set or None = leave the stock scene's, the
# class the built env must then hold). "held" is the default (D39); "corrected" was (D29).
IK_TERMS = {
    "held": ("primitive_mdp:TcpDeltaPoseAction", "primitive_mdp.TcpDeltaPoseAction"),
    "corrected": ("ik_actions:TcpDifferentialIKAction", "ik_actions.TcpDifferentialIKAction"),
    "stock": (None, "isaaclab.envs.mdp.actions.task_space_actions.DifferentialInverseKinematicsAction"),
}
HELD_TERMS = ("held",)     # terms that hold a commanded target (D34): actions go through contract_action
DEFAULT_IK_TERM = "held"   # D39 (t_b178938a); "corrected" before
IK_ACTIONS_DIR = Path(__file__).resolve().parents[1] / "isaaclab"   # holds ik_actions.py, primitive_mdp.py


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def select_ik_term(env_cfg, ik_term: str = DEFAULT_IK_TERM) -> None:
    """Point the scene's arm action at the term named by `ik_term`; nothing else changes."""
    if ik_term not in IK_TERMS:
        raise ValueError(f"ik_term must be one of {sorted(IK_TERMS)}, got {ik_term!r}")
    class_type, _ = IK_TERMS[ik_term]
    if class_type is None:
        return
    module = class_type.split(":")[0] + ".py"
    if not (IK_ACTIONS_DIR / module).is_file():
        raise RuntimeError(f"{IK_ACTIONS_DIR}/{module} is missing (mount isaaclab/ beside synergy/)")
    if str(IK_ACTIONS_DIR) not in sys.path:
        sys.path.insert(0, str(IK_ACTIONS_DIR))   # the managers resolve "ik_actions:..." by import
    # a plain str set on a built config is not callable; beta2 wraps its defaults the same way
    from isaaclab.utils.string import ResolvableString

    if ik_term in HELD_TERMS:
        # the held term's config carries the D20 bound; every other field is the stock scene's
        import primitive_envs
        import primitive_lab

        old = env_cfg.actions.arm_action
        env_cfg.actions.arm_action = primitive_envs.TcpDeltaPoseActionCfg(
            asset_name=old.asset_name, joint_names=old.joint_names, body_name=old.body_name,
            controller=old.controller, scale=old.scale, body_offset=old.body_offset,
            max_delta=primitive_lab.ARM_MAX_DELTA)
    env_cfg.actions.arm_action.class_type = ResolvableString(class_type)


def configure(env_cfg, object_scale: float, episode_s: float, ik_term: str = DEFAULT_IK_TERM) -> None:
    from isaaclab.sensors import ContactSensorCfg

    select_ik_term(env_cfg, ik_term)
    env_cfg.scene.num_envs = 1
    env_cfg.episode_length_s = float(episode_s)
    env_cfg.terminations.object_dropping = None
    env_cfg.commands.object_pose.debug_vis = False
    env_cfg.scene.robot.spawn.activate_contact_sensors = True
    env_cfg.scene.contact_fingers = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_.*finger", history_length=0)
    s = float(object_scale)
    env_cfg.scene.object.spawn.scale = (s, s, s)


class FrankaLiftAdapter:
    def __init__(self, env, object_scale: float, ik_term: str = DEFAULT_IK_TERM):
        import torch

        self.torch = torch
        self.env = env
        self.u = env.unwrapped
        self.robot = self.u.scene["robot"]
        self.obj = self.u.scene["object"]
        self.ee = self.u.scene["ee_frame"]
        self.contact = self.u.scene["contact_fingers"]
        self.dev = self.u.device
        self.dt = float(self.u.step_dt)
        self.origin = _t(self.u.scene.env_origins)[0].detach().cpu().numpy().astype(float)
        names = list(self.robot.joint_names)
        self.finger_ids = [i for i, n in enumerate(names) if "finger" in n]
        if len(names) != 9 or len(self.finger_ids) != 2:
            raise RuntimeError(f"unexpected Franka joints {names}")
        self.object_width = DEXCUBE_EDGE * float(object_scale)
        self.closed = False
        self.t = 0.0
        self.env_ids = torch.tensor([0], device=self.dev, dtype=torch.long)
        cls = type(self.u.action_manager.get_term("arm_action"))
        self.ik_term = ik_term
        self.ik_term_class = f"{cls.__module__}.{cls.__qualname__}"
        if self.ik_term_class != IK_TERMS[ik_term][1]:   # exact class: a subclass is another term
            raise RuntimeError(f"ik_term={ik_term!r} but the env's arm term is {self.ik_term_class} "
                               "(was the env config built by franka_adapter.configure?)")

    # ------------------------------------------------------------- helpers
    def default_joint_pos(self) -> np.ndarray:
        return _t(self.robot.data.default_joint_pos)[0].detach().cpu().numpy().astype(float)

    def _np(self, x):
        return _t(x)[0].detach().cpu().numpy().astype(float)

    def _write_object(self, pos_local, quat):
        torch = self.torch
        pose = torch.tensor([list(np.asarray(pos_local, float) + self.origin) + list(quat)],
                            device=self.dev, dtype=torch.float32)
        self.obj.write_root_pose_to_sim_index(root_pose=pose, env_ids=self.env_ids)
        self.obj.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros((1, 6), device=self.dev), env_ids=self.env_ids)

    def _apply_dr(self, dr: dict):
        """Mass and friction of THIS episode (scale is fixed per run, see configure)."""
        import warp as wp

        torch = self.torch
        masses = _t(self.obj.data.body_mass).clone() if hasattr(self.obj.data, "body_mass") else None
        if masses is None:
            raise RuntimeError("object data has no body_mass; cannot apply the DR mass")
        masses[:] = float(dr["object_mass"])
        self.obj.set_masses_index(masses=masses[[0]], env_ids=self.env_ids)
        view = self.obj.root_view
        mats = wp.to_torch(view.get_material_properties()).clone()
        mats[..., 0] = float(dr["object_friction"])   # static
        mats[..., 1] = float(dr["object_friction"])   # dynamic
        ids = torch.tensor([0], dtype=torch.int32)
        view.set_material_properties(wp.from_torch(mats.cpu().contiguous(), dtype=wp.float32),
                                     wp.from_torch(ids, dtype=wp.int32))

    # ------------------------------------------------------------- protocol
    def observe(self) -> SimState:
        jp = self._np(self.robot.data.joint_pos)
        jv = self._np(self.robot.data.joint_vel)
        ee_pos = _t(self.ee.data.target_pos_w)[0, 0].detach().cpu().numpy().astype(float) - self.origin
        ee_quat = _t(self.ee.data.target_quat_w)[0, 0].detach().cpu().numpy().astype(float)
        forces = _t(self.contact.data.net_forces_w)[0].detach().cpu().numpy().astype(float)  # (bodies, 3)
        return SimState(
            t=self.t, ee_pos=ee_pos, ee_quat=ee_quat,
            gripper_width=float(jp[self.finger_ids].sum()), gripper_closed=self.closed,
            obj_pos=self._np(self.obj.data.root_pos_w) - self.origin,
            obj_quat=self._np(self.obj.data.root_quat_w),
            obj_lin_vel=self._np(self.obj.data.root_lin_vel_w),
            contact_force=forces.reshape(-1, 3).sum(axis=0),
            joint_pos=jp, joint_vel=jv, table_z=start_states.TABLE_Z, object_width=self.object_width)

    def restore(self, s: start_states.StartState):
        torch = self.torch
        self.env.reset()
        q = torch.tensor([s.joint_pos], device=self.dev, dtype=torch.float32)
        self.robot.write_joint_position_to_sim_index(position=q, env_ids=self.env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), env_ids=self.env_ids)
        self.robot.set_joint_position_target_index(target=q, env_ids=self.env_ids)
        self._write_object(s.object_pos, s.object_quat)
        self._apply_dr(s.dr)
        self.u.scene.write_data_to_sim()
        st = self.observe_raw_start()
        errs = start_states.assert_restored(s, st["joint_pos"], st["object_pos"], st["object_quat"])
        self.closed = False
        for _ in range(SETTLE_STEPS):   # drop the cube the 2 mm onto the table, arm holds
            self._step_env(np.zeros(7, dtype=np.float32))
        self.t = 0.0
        out = self.observe()
        errs["settled_obj_xy_drift"] = float(np.linalg.norm(out.obj_pos[:2] - np.asarray(s.object_pos[:2])))
        return out, errs

    def observe_raw_start(self) -> dict:
        return {"joint_pos": self._np(self.robot.data.joint_pos),
                "object_pos": self._np(self.obj.data.root_pos_w) - self.origin,
                "object_quat": self._np(self.obj.data.root_quat_w)}

    def apply_failure(self, event) -> None:
        if event.kind != "object_offset":
            raise ValueError(f"adapter applies object_offset events only, got {event.kind}")
        cur = self.observe()
        self._write_object(cur.obj_pos + np.asarray(event.delta, float), cur.obj_quat)
        self.u.scene.write_data_to_sim()

    def _step_env(self, action: np.ndarray):
        torch = self.torch
        a = np.asarray(action, dtype=np.float32)
        self.closed = bool(a[6] > 0.5)
        env_a = np.concatenate([a[:3] / IK_SCALE, a[3:6] / IK_SCALE, [-1.0 if self.closed else 1.0]])
        # no inference_mode: the restore / failure writes later touch the same buffers,
        # and an inference tensor cannot be updated in place outside that mode
        with torch.no_grad():
            _, _, term, trunc, _ = self.env.step(torch.tensor(env_a[None], device=self.dev, dtype=torch.float32))
        if bool(_t(term).any()) or bool(_t(trunc).any()):
            raise EpisodeAborted("the env terminated / timed out mid-episode (auto-reset would splice episodes)")

    def contract_action(self, action) -> np.ndarray:
        """The action in the arm term's own contract, for an expert action whose arm part is
        an offset from the MEASURED TCP pose (``generator``'s experts, failure overrides).

        Held term (D39): the delta from the held target that puts the target at measured (+)
        offset (``primitive_mdp.lead_compensated_delta``, position added, rotation
        pre-multiplied, root frame), bounded like the term bounds it, so the returned row is
        what the term applies. On the first step after a restore the term re-anchors on the
        measured pose and the offset is returned unchanged. Other terms: unchanged."""
        a = np.asarray(action, dtype=np.float32).copy()
        if self.ik_term not in HELD_TERMS:
            return a
        import primitive_lab
        import primitive_mdp

        torch = self.torch
        arm = self.u.action_manager.get_term("arm_action")
        meas_pos, meas_quat = arm._compute_frame_pose()
        delta = torch.tensor(a[None, :6], device=self.dev, dtype=torch.float32)
        out = primitive_mdp.lead_compensated_delta(
            delta, arm._target_pos, arm._target_quat, meas_pos, meas_quat, arm._anchor)
        bound = np.asarray(primitive_lab.ARM_MAX_DELTA, dtype=np.float32)
        a[:6] = np.clip(out[0].detach().cpu().numpy().astype(np.float32), -bound, bound)
        return a

    def step(self, action) -> SimState:
        self._step_env(action)
        self.t += self.dt
        return self.observe()


class FrankaStampAdapter(FrankaLiftAdapter):
    """T7's scene, one env. The action, its held target and ``contract_action`` are the cube
    scene's; only the raw scale and the gripper's coding are the stamp env's (``z1`` style: one
    command in [0, 1], 1 = closed)."""

    def __init__(self, env):
        import torch

        for module in ("stamp_mdp", "primitive_lab"):   # Kit has booted: the terms can load
            if not (IK_ACTIONS_DIR / f"{module}.py").is_file():
                raise RuntimeError(f"{IK_ACTIONS_DIR}/{module}.py is missing (mount isaaclab/ beside synergy/)")
        if str(IK_ACTIONS_DIR) not in sys.path:
            sys.path.insert(0, str(IK_ACTIONS_DIR))
        import primitive_lab
        import stamp_lab
        import stamp_mdp

        self.torch, self.env, self.u = torch, env, env.unwrapped
        self.mdp, self.lab = stamp_mdp, stamp_lab
        if self.u.num_envs != 1:
            raise RuntimeError("the stamp adapter drives one env")
        self.robot, self.obj = self.u.scene["robot"], self.u.scene["object"]
        self.dev, self.dt = self.u.device, float(self.u.step_dt)
        self.origin = _t(self.u.scene.env_origins)[0].detach().cpu().numpy().astype(float)
        self.ik_term = "held"
        cls = type(self.u.action_manager.get_term("arm_action"))
        self.ik_term_class = f"{cls.__module__}.{cls.__qualname__}"
        if self.ik_term_class != IK_TERMS["held"][1]:
            raise RuntimeError(f"the stamp env's arm term is {self.ik_term_class}, not the held one")
        self.scale = np.asarray(primitive_lab.ARM_ACTION_SCALE, dtype=np.float32)
        self.closed, self.t = True, 0.0
        self.restore_log: list[dict] = []

    def make_start_state(self, seed: int) -> start_states.HeldStartState:
        """The seed's held start with the pose it settles in (from a first restore)."""
        s = self.mdp.make_start_state(self.u, seed)
        self.restore(s)
        return replace(s, settled=self.restore_log.pop()["settled"])

    def observe(self) -> SimState:
        s = {k: (v[0].detach().cpu().numpy().astype(float) if hasattr(v, "detach") else v)
             for k, v in self.mdp.sim_state(self.u).items()}
        import force

        # the surface's force on the stamp (normal part): what presses, without the grip
        contact = force.contact_force(self.u, self.lab.FORCE_SOURCE.sensor_names, True)
        return SimState(
            t=self.t, ee_pos=s["ee_pos"] - self.origin, ee_quat=s["ee_quat"],
            gripper_width=float(s["gripper_width"]), gripper_closed=bool(s["gripper_closed"]),
            obj_pos=s["obj_pos"] - self.origin, obj_quat=s["obj_quat"],
            obj_lin_vel=self._np(self.obj.data.root_lin_vel_w), contact_force=self._np(contact),
            joint_pos=self._np(self.robot.data.joint_pos), joint_vel=self._np(self.robot.data.joint_vel),
            table_z=start_states.TABLE_Z, object_width=float(s["object_width"]),
            press_force=float(s["normal_force"]))

    def restore(self, s: start_states.HeldStartState):
        """Clean reset to the saved start, every quantity read back from PhysX and checked, then
        the un-logged hold steps that close the fingers. A stamp that is not held after them is
        not a valid held start.

        One that settles elsewhere than when it was saved is reset again with the next offset
        of ``RESTORE_FIRST_FINGER`` (``stamp_mdp.clean_reset``), before any arm has acted;
        ``tries`` and the offset that worked are logged, and after the last one the restore
        raises (D58: the tolerance is never widened)."""
        self.mdp.set_start_states(self.u, [s])
        offsets = self.lab.RESTORE_FIRST_FINGER
        for k, first in enumerate(offsets):
            out, errs, settled = self._restore_once(s, first)
            try:
                start_states.assert_held_settled(s, settled)
                break
            except start_states.SettledElsewhere:
                if k + 1 == len(offsets):
                    raise
        self.restore_log.append({"start_state_id": s.id, "errors": errs, "tries": k + 1,
                                 "first_finger": first,
                                 "in_hand_drift_m": errs["in_hand_drift_m"], "settled": settled})
        return out, errs

    def _restore_once(self, s: start_states.HeldStartState, first_finger: float):
        self.mdp.clean_reset(self.u, first_finger)
        readback = self.mdp.read_back(self.u)
        errs = start_states.assert_held_restored(s, readback)
        self.t = 0.0
        before = self._in_hand(readback["object_pos"])
        for _ in range(self.lab.SETTLE_STEPS):
            self._step_env(np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32))
        out = self.observe()
        drift = float(np.linalg.norm(self._in_hand(out.obj_pos) - before))
        if not (primitives.held(out) and drift <= self.lab.HELD_DRIFT_MAX and out.press_force == 0.0):
            raise start_states.InvalidHeldStart(
                f"start state {s.id} is not a valid held start: held {primitives.held(out)}, "
                f"moved {drift * 1000:.2f} mm in the hand, {out.press_force} N on the surface")
        settled = {"object_pos": out.obj_pos.tolist(), "object_quat": out.obj_quat.tolist(),
                   "gripper_width": out.gripper_width}
        return out, {**errs, "in_hand_drift_m": drift}, settled

    def _in_hand(self, obj_pos) -> np.ndarray:
        """The stamp's position in the TCP frame, from the joints as they are now."""
        pos, quat = self.u.action_manager.get_term("arm_action")._fresh_frame_pose()
        return primitives.quat_apply(primitives.quat_conj(self._np(quat)), np.asarray(obj_pos) - self._np(pos))

    def apply_failure(self, event) -> None:
        raise ValueError("T7 hosts the contact-loss failure only (an action override)")

    def _step_env(self, action: np.ndarray):
        torch = self.torch
        a = np.asarray(action, dtype=np.float32)
        self.closed = bool(a[6] > 0.5)
        raw = np.concatenate([a[:6] / self.scale, [1.0 if self.closed else 0.0]])
        with torch.no_grad():
            _, _, term, trunc, _ = self.env.step(torch.tensor(raw[None], device=self.dev, dtype=torch.float32))
        if bool(_t(term).any()) or bool(_t(trunc).any()):
            raise EpisodeAborted("the env terminated / timed out mid-episode (auto-reset would splice episodes)")


class EpisodeAborted(RuntimeError):
    pass
