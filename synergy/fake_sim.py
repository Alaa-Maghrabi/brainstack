"""A kinematic stand-in for the Franka cube scene — OFFLINE TESTS ONLY.

It implements the adapter protocol ``run_episode`` drives (``dt``, ``restore``,
``observe``, ``step``, ``apply_failure``) with toy physics: the TCP moves exactly by
the commanded delta, a closing gripper attaches a cube it surrounds, an attached
cube follows the hand rigidly, a released or teleported cube drops to the table,
the closed fingers push a cube they run into, and pressing the table produces a
spring normal force. Good enough to exercise the expert, every checker, the
failure hooks and the schema end to end; it says nothing about Isaac Lab physics.
"""

from __future__ import annotations

import numpy as np

from synergy import primitives, start_states
from synergy.primitives import SimState, quat_apply, quat_conj, quat_from_rotvec, quat_mul

OPEN_WIDTH = 0.08
FINGER_SPEED = 0.01            # m of opening per step
TABLE_K = 2000.0               # N/m, force per metre of commanded penetration below the table
TRACKING = 0.15                # fraction of the commanded offset the TCP covers per step
PUSH_RADIUS_PAD = 0.012        # m beyond the cube half-size where the fingers touch it


class FakeFrankaScene:
    dt = 0.02

    def __init__(self, default_joint_pos=None):
        self.default_joint_pos = np.zeros(9) if default_joint_pos is None else np.asarray(default_joint_pos)
        self.attached = False
        self.rel_pos = np.zeros(3)
        self.rel_quat = np.array([0.0, 0.0, 0.0, 1.0])
        self.t = 0.0

    # -- protocol ----------------------------------------------------------
    def restore(self, s: start_states.StartState):
        self.t = 0.0
        self.joint_pos = np.asarray(s.joint_pos, dtype=float)
        self.ee_pos = np.array([0.45, 0.0, 0.35])
        self.ee_quat = np.array([1.0, 0.0, 0.0, 0.0])   # hand pointing down
        self.width = OPEN_WIDTH
        self.closed = False
        self.half = start_states.DEXCUBE_HALF * s.dr["object_scale"]
        self.obj_pos = np.asarray(s.object_pos, dtype=float).copy()
        self.obj_quat = np.asarray(s.object_quat, dtype=float).copy()
        self.prev_obj = self.obj_pos.copy()
        self.attached = False
        self.force = np.zeros(3)
        errs = start_states.assert_restored(s, self.joint_pos, self.obj_pos, self.obj_quat)
        self._settle()
        return self.observe(), errs

    def observe(self) -> SimState:
        return SimState(t=self.t, ee_pos=self.ee_pos.copy(), ee_quat=self.ee_quat.copy(),
                        gripper_width=float(self.width), gripper_closed=self.closed,
                        obj_pos=self.obj_pos.copy(), obj_quat=self.obj_quat.copy(),
                        obj_lin_vel=(self.obj_pos - self.prev_obj) / self.dt,
                        contact_force=self.force.copy(), joint_pos=self.joint_pos.copy(),
                        joint_vel=np.zeros(9), table_z=start_states.TABLE_Z,
                        object_width=2 * self.half)

    def apply_failure(self, event):
        if event.kind != "object_offset":
            raise ValueError(event.kind)
        self.attached = False
        self.obj_pos = self.obj_pos + np.asarray(event.delta, dtype=float)
        self._settle()

    def step(self, action) -> SimState:
        a = np.asarray(action, dtype=float)
        self.prev_obj = self.obj_pos.copy()
        self.t += self.dt
        # IK-Rel semantics: the action is a target offset from the current pose; the
        # arm covers TRACKING of it per step (lag, like the Franka's joint PD)
        target_z = self.ee_pos[2] + a[2]
        self.ee_pos = self.ee_pos + TRACKING * a[:3]
        self.ee_quat = quat_mul(quat_from_rotvec(TRACKING * a[3:6]), self.ee_quat)
        self.ee_quat /= np.linalg.norm(self.ee_quat)
        # rigid table: the fingertips (TCP) stop at it; the PD pushing towards a target
        # below the surface makes the normal force (spring on the commanded penetration)
        self.ee_pos[2] = max(self.ee_pos[2], start_states.TABLE_Z)
        depth = start_states.TABLE_Z - target_z if self.ee_pos[2] <= start_states.TABLE_Z + 1e-4 else 0.0
        self.force = np.array([0.0, 0.0, TABLE_K * depth if depth > 0 else 0.0])
        self._gripper(a[6] > 0.5)
        if self.attached:
            self.obj_pos = self.ee_pos + quat_apply(self.ee_quat, self.rel_pos)
            self.obj_quat = quat_mul(self.ee_quat, self.rel_quat)
        else:
            self._push()
            self._settle()
        return self.observe()

    # -- toy physics -------------------------------------------------------
    def _surrounds(self) -> bool:
        d = self.obj_pos - self.ee_pos
        return float(np.linalg.norm(d[:2])) < 0.015 and abs(d[2]) < 0.02

    def _gripper(self, close: bool):
        self.closed = bool(close)
        if not close:
            self.width = min(OPEN_WIDTH, self.width + FINGER_SPEED)
            if self.attached:
                self.attached = False
            return
        if self.attached:
            return
        stop = 2 * self.half if (self._surrounds() and self.width >= 2 * self.half) else 0.0
        self.width = max(stop, self.width - FINGER_SPEED)
        if stop > 0 and self.width <= stop + 1e-9:
            self.attached = True
            self.rel_pos = quat_apply(quat_conj(self.ee_quat), self.obj_pos - self.ee_pos)
            self.rel_quat = quat_mul(quat_conj(self.ee_quat), self.obj_quat)

    def _push(self):
        if not self.closed or self.width > 0.01:
            return
        d = (self.obj_pos - self.ee_pos)[:2]
        r = float(np.linalg.norm(d))
        reach = self.half + PUSH_RADIUS_PAD
        if r < reach and self.ee_pos[2] < self.obj_pos[2] + self.half and r > 1e-9:
            self.obj_pos[:2] = self.ee_pos[:2] + d / r * reach

    def _settle(self):
        """An unheld cube rests on the table, upright about z (keeps its yaw)."""
        self.obj_pos[2] = start_states.TABLE_Z + self.half
        yaw = primitives.rotvec_from_quat(self.obj_quat)[2]
        self.obj_quat = quat_from_rotvec(np.array([0.0, 0.0, yaw]))


class RecordingScene(FakeFrankaScene):
    """The fake, keeping every :class:`SimState` it hands out, so a caller can re-read
    privileged state (``primitives.held``, a checker's ``error``) along an episode that
    ``generator.run_episode`` drove. ``states[0]`` is the restored start state;
    ``states[i + 1]`` is the state after control step ``i`` (the one the runner scores
    ``postcond`` row ``i`` on). ``failure_states`` holds, per injected object offset,
    ``(step, state)``: the perturbed scene row ``step`` observes."""

    def restore(self, s: start_states.StartState):
        out, errs = super().restore(s)
        self.states: list[SimState] = [out]
        self.failure_states: list[tuple[int, SimState]] = []
        return out, errs

    def step(self, action) -> SimState:
        out = super().step(action)
        self.states.append(out)
        return out

    def apply_failure(self, event):
        super().apply_failure(event)
        self.failure_states.append((len(self.states) - 1, self.observe()))
