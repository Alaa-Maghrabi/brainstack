"""Teacher adapter of the Pilot B executor: the PPO teachers behind DAgger's four callables.

`synergy/executor/dagger.py` sees a teacher and its env only through

    sample_task(n, generator) -> (k, theta)     reset(n, generator) -> obs
    step(action) -> obs                          teacher(obs, k, theta) -> chunk (n, 16, 7)

`TeacherAdapter` provides them for the transport and tilt teachers (reward=handwritten or
handwritten-v2: D19 backups, never Eureka or H3 evidence). ONE primitive per env and
episode; a compound is never rolled out here (pour and wipe are held-out pairs, D18).

    adapter = TeacherAdapter(port, {"transport": policy_t, "tilt": policy_r}, split="train")
    dagger.run_dagger(net, adapter.teacher, adapter.reset, adapter.step, adapter.sample_task, cfg)

THE PORT. The adapter talks to the simulator through a small object (`PORT_ATTRS`):

    num_envs, device, episode_steps, default_joint_pos (N, 9)
    reset(seed)          start an episode in every env (the held-object reset, D20)
    apply(raw) -> done   ONE control step with the env's RAW action (N, 7); (N,) bool
    state() -> dict      `PORT_STATE_KEYS`, world frame, one row per env
    snapshot() / restore(snapshot)
    refresh()            OPTIONAL: recompute kinematics from the joints, no physics step

`IsaacHeldObjectPort` is that object for the Isaac Lab held-object scene (the transport
env's scene = the tilt env's: same robot, object, reset and randomisation). It has NOT
been run in Kit; `executor_restore_check.py` is its first GPU run and gates everything.
The offline tests use a fake port with the same interface.

OBSERVATIONS. Two different vectors, never mixed up:

* the executor reads `synergy.executor.observation` (`priv-v1`, 56 values, no command);
* each PPO teacher reads the 48 values it was trained on, UNCHANGED. `teacher_input`
  rebuilds them from simulator state (joints relative to the default pose, TCP and object
  pose in the root frame, object size, the primitive's command, its progress, the last RAW
  action), because the env's own observation holds only that env's command, and here every
  env carries its own primitive. `executor_restore_check.py` compares the rebuilt vector
  with the env's own on the GPU (`TEACHER_INPUT_TOL`).

COMMANDS AND RAW ACTIONS. A chunk is in COMMAND units (PLAN.md 4.2): delta translation (m),
delta rotation vector (rad), both in the robot root frame, and the gripper in [0, 1]
(0 open, 1 closed, > 0.5 = closed). The env takes RAW actions: command = clamp(raw x
(5 cm, 0.2 rad), +-(15 cm, 0.6 rad)), gripper = clamp(raw, 0, 1). `to_command` is that map
(what the env really applies, so a teacher's raw 3.7 on the gripper is the command 1), and
`to_raw` its inverse for a student command.

THE 16-STEP CHUNK. A PPO teacher acts one step at a time, so `teacher()` rolls the
teachers 16 control steps IN THE SAME ENVS from the current state and then restores the
state it started from. A second env set cannot be used: object size and friction are fixed
per env when the scene is built (D20 d), so env i has no twin. The chunk holds the actor's
MEAN action (checked: the policy must return the same action twice for the same input).
After the restore the adapter reads the state back and raises when it is not the one it
saved (`RESTORE_STATIC_TOL`).

SPLITS. train and val only: `calib` and every `test_*` split raise `splits.SplitLeakError`
when the adapter is built, and every episode seed is checked against its split.

Kit-free, torch. The tolerances below were committed before any GPU run (t_b38f47d7).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent):  # isaaclab/ siblings, and the tree root for `synergy`
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import primitive_eval  # noqa: E402  (numpy OR torch, no Isaac Lab)
import primitive_lab as lab  # noqa: E402
from synergy import primitives, splits  # noqa: E402
from synergy.executor import observation  # noqa: E402

PRIMITIVES = primitive_eval.PRIMITIVES  # ("transport", "tilt"): the teachers that exist
ALLOWED_SPLITS = ("train", "val")
HORIZON = 16  # steps per chunk (PLAN.md 4.2, ExecutorConfig.horizon)
TEACHER_OBS_DIM = 48
ARM_DIMS = 6
GRIPPER_DIM = observation.GRIPPER_DIM

# The teacher's 48 values, in the env's order (primitive_envs.ObservationsCfg.PolicyCfg).
TEACHER_TERMS = (
    ("joint_pos", 9),
    ("joint_vel", 9),
    ("tcp_pose", 7),
    ("object_pose", 7),
    ("object_size", 3),
    ("command", 3),
    ("progress", 3),
    ("actions", 7),
)
assert sum(d for _, d in TEACHER_TERMS) == TEACHER_OBS_DIM

PORT_ATTRS = ("num_envs", "device", "episode_steps", "default_joint_pos")
PORT_STATE_KEYS = (
    "joint_pos",  # (N, 9) arm 1-7 then fingers, absolute
    "joint_vel",  # (N, 9)
    "root_pos",  # (N, 3) robot root, world
    "root_quat",  # (N, 4) x, y, z, w
    "ee_pos",  # (N, 3) TCP, world
    "ee_quat",  # (N, 4)
    "obj_pos",  # (N, 3) world
    "obj_quat",  # (N, 4)
    "obj_lin_vel",  # (N, 3) world
    "obj_ang_vel",  # (N, 3) world
    "obj_size",  # (N, 3) along the object's own axes
    "gripper_width",  # (N,) m, both fingers
    "gripper_closed",  # (N,) bool: the last gripper command was "close"
    "contact_force",  # (N, 3) world, or None (no sensor)
)
# Optional: the env's OWN root-frame poses (N, 7), so the teacher is fed the simulator's
# quaternion sign and not one recomputed here.
PORT_TEACHER_KEYS = ("tcp_pose_b", "obj_pose_b")

# --------------------------------------------------------------------------- #
# Tolerances, committed before any GPU run. `evaluate_fidelity` applies them.
# --------------------------------------------------------------------------- #
# (1) STATIC: the state read back right after a restore against the state that was saved.
# Largest value over envs. 1e-5 is the acceptance of a restored pour / wipe start state
# (pour_lab.RESTORE_TOL, D24 d); velocities are written as given, their limits are wider
# only because a read-back velocity is a float32 difference quotient in some views.
RESTORE_STATIC_TOL = {
    "obj_pos": 1.0e-5,  # m
    "obj_rot": 1.0e-5,  # rad, angle between the two orientations
    "tcp_pos": 1.0e-5,  # m (forward kinematics of the restored joints)
    "tcp_rot": 1.0e-5,  # rad
    "arm_joint_pos": 1.0e-5,  # rad
    "finger_joint_pos": 1.0e-5,  # m
    "joint_vel": 1.0e-4,  # rad/s, m/s
    "obj_lin_vel": 1.0e-4,  # m/s
    "obj_ang_vel": 1.0e-3,  # rad/s
}
# (2) REPLAY: from a snapshot, run 16 steps of fixed actions; restore; run the SAME actions
# again; compare the two end states. This is what a restore cannot write (contact and solver
# state, drive state) and so the real test that the student continues as if the teacher
# had never run. Limits on the 99th percentile over envs: 1 mm is 1/30 of the transport
# tolerance (3 cm) and a quarter of the in-hand placement noise (4 mm); 0.5 deg is 1/20 of
# the tilt tolerance (10 deg). No env may exceed REPLAY_MAX_FACTOR times a limit, and the
# two runs may disagree about "held" in at most REPLAY_HELD_MISMATCH of the envs.
RESTORE_REPLAY_TOL = {
    "obj_pos": 1.0e-3,  # m
    "obj_rot": math.radians(0.5),  # rad
    "tcp_pos": 1.0e-3,  # m
    "tcp_rot": math.radians(0.5),  # rad
}
REPLAY_STEPS = HORIZON
REPLAY_MAX_FACTOR = 5.0
REPLAY_HELD_MISMATCH = 0.001
# (3) The teacher's input rebuilt here against the env's own observation, largest absolute
# difference over envs and the 48 values (float32, two code paths for the same numbers).
TEACHER_INPUT_TOL = 1.0e-4
MIN_FIDELITY_ENVS = 256  # a verdict needs at least this many envs
FIDELITY_METRICS = tuple(RESTORE_STATIC_TOL)


def _torch():
    import torch

    return torch


def _const(values, like):
    torch = _torch()
    return torch.tensor(values, dtype=torch.float32, device=like.device)


# --------------------------------------------------------------------------- #
# Command units <-> the env's raw action
# --------------------------------------------------------------------------- #
def to_command(raw):
    """RAW env action (N, 7) -> the command the env applies: arm = clamp(raw x scale, bound)
    in m / rad, gripper = clamp(raw, 0, 1)."""
    torch = _torch()
    if raw.shape[-1] != lab.ACTION_DIM:
        raise ValueError(f"action has {raw.shape[-1]} values, expected {lab.ACTION_DIM}")
    bound = _const(lab.ARM_MAX_DELTA, raw)
    arm = torch.clamp(raw[..., :ARM_DIMS] * _const(lab.ARM_ACTION_SCALE, raw), -bound, bound)
    return torch.cat([arm, torch.clamp(raw[..., ARM_DIMS:], 0.0, 1.0)], dim=-1)


def to_raw(command):
    """A command (m, rad, gripper in [0, 1]) -> the RAW action that asks the env for it.
    Outside the env's bound or [0, 1] the env clamps: `to_command(to_raw(c))` is `c`
    clamped. Non-finite commands are refused."""
    torch = _torch()
    if command.shape[-1] != lab.ACTION_DIM:
        raise ValueError(f"command has {command.shape[-1]} values, expected {lab.ACTION_DIM}")
    if not bool(torch.isfinite(command).all()):
        raise ValueError("non-finite command")
    arm = command[..., :ARM_DIMS] / _const(lab.ARM_ACTION_SCALE, command)
    return torch.cat([arm, command[..., ARM_DIMS:]], dim=-1)


# --------------------------------------------------------------------------- #
# Primitive parameters: the env's 3-number command <-> theta (primitives.pack_params)
# --------------------------------------------------------------------------- #
def check_primitive(name: str) -> str:
    if name not in PRIMITIVES:
        raise KeyError(
            f"no teacher for {name!r}: the adapter distils {PRIMITIVES} one at a time "
            "(compounds are never rolled out here)"
        )
    return name


def _slots(primitive: str) -> slice:
    off = primitives.PARAM_OFFSETS[check_primitive(primitive)]
    return slice(off, off + 3)


def pack_theta(k_names, command):
    """(N,) primitive names + (N, 3) env commands -> theta (N, PARAM_DIM), every slot of
    another primitive zero. transport: target x, y, z (m, robot root frame = the env-local
    world frame, the root sits at its env origin unrotated); tilt: unit horizontal axis x, y
    and the angle (rad)."""
    torch = _torch()
    theta = torch.zeros(len(k_names), primitives.PARAM_DIM, dtype=torch.float32)
    for i, name in enumerate(k_names):
        theta[i, _slots(name)] = command[i].to(torch.float32).cpu()
    return theta


def unpack_theta(k_names, theta):
    """The inverse of `pack_theta`; raises when a row carries another primitive's slots."""
    torch = _torch()
    out = torch.zeros(len(k_names), 3, dtype=torch.float32, device=theta.device)
    for i, name in enumerate(k_names):
        s = _slots(name)
        rest = theta[i].clone()
        rest[s] = 0.0
        if bool((rest != 0).any()):
            raise ValueError(f"row {i}: theta has values outside the slots of {name!r}")
        out[i] = theta[i, s]
    return out


def sample_command(primitive: str, start_b, generator):
    """(M, 3) commands with the distribution the teacher was trained on
    (`primitive_mdp.TransportCommand` / `TiltCommand`): transport = a target uniform in
    `lab.TRANSPORT_RANGES`, redrawn (up to 16 times) while closer than
    `lab.TRANSPORT_MIN_DISTANCE` to the object's start `start_b` (M, 3, root frame);
    tilt = a horizontal axis of uniform heading and an angle uniform in
    `lab.TILT_ANGLE_RANGE`."""
    torch = _torch()
    check_primitive(primitive)
    m = int(start_b.shape[0])
    start_b = start_b.detach().cpu().to(torch.float32)
    if primitive == "transport":
        lo = torch.tensor([r[0] for r in lab.TRANSPORT_RANGES])
        hi = torch.tensor([r[1] for r in lab.TRANSPORT_RANGES])

        def draw(count):
            return lo + (hi - lo) * torch.rand(count, 3, generator=generator)

        target = draw(m)
        for _ in range(16):
            near = torch.linalg.norm(target - start_b, dim=-1) < lab.TRANSPORT_MIN_DISTANCE
            if not bool(near.any()):
                break
            target[near] = draw(int(near.sum()))
        return target
    heading = 2 * math.pi * torch.rand(m, generator=generator)
    lo, hi = lab.TILT_ANGLE_RANGE
    angle = lo + (hi - lo) * torch.rand(m, generator=generator)
    return torch.stack([torch.cos(heading), torch.sin(heading), angle], dim=-1)


# --------------------------------------------------------------------------- #
# The two observations
# --------------------------------------------------------------------------- #
def _pose_b(state: dict, pos_key: str, quat_key: str):
    torch = _torch()
    inv = observation.quat_conj(observation.quat_unit(state["root_quat"]))
    pos = observation.quat_apply(inv, state[pos_key] - state["root_pos"])
    return torch.cat([pos, observation.quat_mul(inv, state[quat_key])], dim=-1)


def teacher_input(primitive: str, state: dict, command, ref_obj_quat, last_raw, default_joint_pos):
    """The 48 values of the `primitive` teacher for every row of `state`
    (`TEACHER_TERMS`, the env's own order and definitions):

      joint_pos - default (9) | joint_vel (9) | TCP pose, root frame (7) | object pose,
      root frame (7) | object size (3) | command (3) | progress (3) | last RAW action (7)

    progress: transport = target (world) - object (world); tilt = the object's rotation
    vector since `ref_obj_quat` (world axes). `command` is the env's (N, 3)."""
    torch = _torch()
    check_primitive(primitive)
    f = torch.float32
    tcp = state.get("tcp_pose_b")
    obj = state.get("obj_pose_b")
    if tcp is None:
        tcp = _pose_b(state, "ee_pos", "ee_quat")
    if obj is None:
        obj = _pose_b(state, "obj_pos", "obj_quat")
    if primitive == "transport":
        progress = (state["root_pos"] + command) - state["obj_pos"]
    else:
        progress = primitive_eval.tilt_rotvec(state, ref_obj_quat)
    out = torch.cat(
        [
            (state["joint_pos"] - default_joint_pos).to(f),
            state["joint_vel"].to(f),
            tcp.to(f),
            obj.to(f),
            state["obj_size"].to(f),
            command.to(f),
            progress.to(f),
            last_raw.to(f),
        ],
        dim=-1,
    )
    if out.shape[-1] != TEACHER_OBS_DIM:
        raise AssertionError(f"teacher input has {out.shape[-1]} values, not {TEACHER_OBS_DIM}")
    return out


def priv_state(state: dict, ref_obj_pos, ref_obj_quat, last_command) -> dict:
    """A port state + what the adapter keeps -> `observation.STATE_KEYS`."""
    out = {k: state[k] for k in observation.STATE_KEYS if k in state}
    out.setdefault("contact_force", None)
    out.update(ref_obj_pos=ref_obj_pos, ref_obj_quat=ref_obj_quat, last_command=last_command)
    return out


def held_state(state: dict) -> dict:
    """The keys `primitive_eval.held` reads, from a port state."""
    return {
        "ee_pos": state["ee_pos"],
        "obj_pos": state["obj_pos"],
        "gripper_width": state["gripper_width"],
        "gripper_closed": state["gripper_closed"],
        "object_width": state["obj_size"][:, lab.WIDTH_AXIS],
    }


def pour_state(start, params=None) -> dict:
    """`observation.STATE_KEYS` (numpy, one row) of a saved pour start state
    (`pour_lab.PourStartState`): the CUP is the object, its size is (width, width, height)
    along the cup's own axes (its z is its axis; the spout is not counted), the reference is
    the start pose, the pour scene has no contact sensor (force None), and the robot root is
    the env origin. A mapping only: the pour scene is never rolled out here (D18)."""
    import numpy as np

    import pour_lab

    p = params if params is not None else pour_lab.variant(start.variant)
    joints = np.asarray(start.joint_pos, dtype=np.float64)
    if joints.shape != (observation.N_JOINTS,):
        raise ValueError(f"pour start state has {joints.shape} joints, expected 9")

    def row(x):
        return np.asarray(x, dtype=np.float64)[None]

    return {
        "joint_pos": joints[None],
        "joint_vel": np.zeros((1, observation.N_JOINTS)),
        "root_pos": np.zeros((1, 3)),
        "root_quat": row((0.0, 0.0, 0.0, 1.0)),
        "ee_pos": row(start.tcp_pos),
        "ee_quat": row(start.tcp_quat),
        "obj_pos": row(start.cup_pos),
        "obj_quat": row(start.cup_quat),
        "obj_size": row((p.cup_width, p.cup_width, p.cup_height)),
        "ref_obj_pos": row(start.cup_pos),
        "ref_obj_quat": row(start.cup_quat),
        "contact_force": None,
        "last_command": row(observation.RESET_COMMAND),
    }


# --------------------------------------------------------------------------- #
# The adapter
# --------------------------------------------------------------------------- #
class RestoreError(RuntimeError):
    """The state read back after a restore is not the state that was saved."""


def check_split(split: str) -> str:
    if split not in ALLOWED_SPLITS:
        raise splits.SplitLeakError(
            f"the teacher adapter runs on {ALLOWED_SPLITS} only, got {split!r}: calib is for "
            "conformal calibration, and no test split is used before PREREGISTRATION.md is "
            "approved (PLAN.md 3 rule 4, DECISIONS.md D11)"
        )
    return split


def static_errors(a: dict, b: dict) -> dict:
    """Per-env differences between two port states, one (N,) tensor per `FIDELITY_METRICS`
    name: positions and velocities as norms / largest components, orientations as the angle
    of the rotation between them."""

    def rot(key):
        q = observation.quat_mul(
            observation.quat_unit(a[key]), observation.quat_conj(observation.quat_unit(b[key]))
        )
        return observation.norm(observation.rotvec_from_quat(q))

    def gap(key, cols=slice(None)):
        return (a[key][:, cols] - b[key][:, cols]).abs().max(dim=-1).values

    return {
        "obj_pos": observation.norm(a["obj_pos"] - b["obj_pos"]),
        "obj_rot": rot("obj_quat"),
        "tcp_pos": observation.norm(a["ee_pos"] - b["ee_pos"]),
        "tcp_rot": rot("ee_quat"),
        "arm_joint_pos": gap("joint_pos", slice(0, 7)),
        "finger_joint_pos": gap("joint_pos", slice(7, 9)),
        "joint_vel": gap("joint_vel"),
        "obj_lin_vel": observation.norm(a["obj_lin_vel"] - b["obj_lin_vel"]),
        "obj_ang_vel": observation.norm(a["obj_ang_vel"] - b["obj_ang_vel"]),
    }


def static_problems(errors: dict, tol: dict = RESTORE_STATIC_TOL) -> list[str]:
    out = []
    for name, limit in tol.items():
        worst = float(errors[name].max())
        if not worst <= limit:  # a NaN fails
            out.append(f"{name} {worst:.3g} > {limit:g}")
    return out


class TeacherAdapter:
    """DAgger's `sample_task` / `reset` / `step` / `teacher` over one port and one
    deterministic policy per primitive (`policy(input (M, 48)) -> raw action (M, 7)`).

    Call order per episode: `sample_task`, `reset`, then `teacher` / `step`. `sample_task`
    is what starts the episode in the simulator: a transport target must be at least 10 cm
    from where the object starts, so the start has to exist before the parameters are
    drawn; `reset` then returns that start's observation.

    `k` indexes `vocab` (default `primitives.VOCAB`, = `ExecutorConfig.primitives`).
    `first_episode` is the first episode number of the split's seed block that is used."""

    def __init__(
        self,
        port,
        policies: dict,
        *,
        split: str,
        first_episode: int = 0,
        vocab: tuple = primitives.VOCAB,
        horizon: int = HORIZON,
        clip_actions: float | None = None,
        static_tol: dict | None = None,
    ):
        self.split = check_split(split)
        missing = [a for a in PORT_ATTRS if not hasattr(port, a)]
        if missing:
            raise TypeError(f"the port lacks {missing}; it needs {PORT_ATTRS}")
        self.names = tuple(policies)
        if not self.names:
            raise ValueError("no teacher policy given")
        for name in self.names:
            check_primitive(name)
            if name not in vocab:
                raise KeyError(f"{name!r} is not in the executor's vocabulary {vocab}")
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        splits.seed_for(self.split, first_episode)  # raises outside the split's block
        self.port = port
        self.policies = dict(policies)
        self.vocab = tuple(vocab)
        self.horizon = int(horizon)
        self.clip_actions = clip_actions
        self.static_tol = dict(RESTORE_STATIC_TOL if static_tol is None else static_tol)
        self.first_episode = int(first_episode)
        self.n = int(port.num_envs)
        self.stats = {
            "episodes": 0,
            "student_steps": 0,
            "teacher_calls": 0,
            "labelled_rows": 0,
            "not_held_rows": 0,  # rows labelled while the object was not held
            "restore_static_max": {name: 0.0 for name in FIDELITY_METRICS},
        }
        self.seeds: list[int] = []
        self._checked_mean: set[str] = set()
        self._pending = False
        self._obs = None
        self._k_names: tuple = ()

    # ------------------------------------------------------------ episodes
    def sample_task(self, n: int, generator):
        torch = _torch()
        self._need_n(n)
        seed = splits.seed_for(self.split, self.first_episode + self.stats["episodes"])
        splits.check_seed(self.split, seed)
        self.port.reset(seed)
        self.seeds.append(seed)
        self.stats["episodes"] += 1
        state = self.port.state()
        dev = state["obj_pos"].device
        pick = torch.randint(len(self.names), (self.n,), generator=generator)
        self._k_names = tuple(self.names[int(i)] for i in pick)
        start_b = (state["obj_pos"] - state["root_pos"]).cpu()
        command = torch.zeros(self.n, 3)
        for j, name in enumerate(self.names):
            rows = pick == j
            if bool(rows.any()):
                command[rows] = sample_command(name, start_b[rows], generator)
        self._rows = {name: (pick == j).to(dev) for j, name in enumerate(self.names)}
        self._command = command.to(dev)
        self._k = torch.tensor([self.vocab.index(name) for name in self._k_names])
        self._theta = pack_theta(self._k_names, command)
        self._ref_pos = state["obj_pos"].clone()
        self._ref_quat = state["obj_quat"].clone()
        self._last_raw = torch.zeros(self.n, lab.ACTION_DIM, device=dev)
        self._last_command = _const(observation.RESET_COMMAND, state["obj_pos"]).repeat(self.n, 1)
        self._steps = 0
        self._pending = True
        self._obs = None
        return self._k.clone(), self._theta.clone()

    def reset(self, n: int, generator=None):
        self._need_n(n)
        if not self._pending:
            raise RuntimeError(
                "reset() without a sample_task() before it: sample_task starts the episode "
                "(the parameters depend on the object's start pose)"
            )
        self._pending = False
        self._obs = self._observe(self.port.state())
        return self._obs.clone()

    def step(self, action):
        """ONE control step with a command (n, 7) in command units; the new observation."""
        torch = _torch()
        self._need_episode()
        if tuple(action.shape) != (self.n, lab.ACTION_DIM):
            raise ValueError(f"action has shape {tuple(action.shape)}, expected {(self.n, 7)}")
        if self._steps + 1 + self.horizon >= self.port.episode_steps:
            raise RuntimeError(
                f"step {self._steps + 1} of an episode of {self.port.episode_steps}: a teacher "
                f"chunk of {self.horizon} steps from here would reach the env's time-out and "
                "its automatic reset (shorten chunks_per_episode x execute_steps)"
            )
        raw = self._clip(to_raw(action.to(self._last_raw.device, torch.float32)))
        self._apply(raw)
        self._last_raw, self._last_command = raw, to_command(raw)
        self._steps += 1
        self.stats["student_steps"] += self.n
        self._obs = self._observe(self.port.state())
        return self._obs.clone()

    # ------------------------------------------------------------- teacher
    def teacher(self, obs, k, theta):
        """The teachers' next `horizon` commands from the CURRENT state, (n, horizon, 7) in
        command units, each row from its own primitive's teacher. The envs are left in the
        state they were in."""
        torch = _torch()
        self._need_episode()
        if not torch.equal(obs.detach().cpu(), self._obs.detach().cpu()):
            raise ValueError(
                "teacher() labels the CURRENT state of the envs: `obs` is not the "
                "observation the adapter returned last"
            )
        if not torch.equal(torch.as_tensor(k).cpu().long(), self._k) or not torch.equal(
            torch.as_tensor(theta).cpu().float(), self._theta
        ):
            raise ValueError("k / theta are not the ones sample_task() gave for this episode")
        with torch.no_grad():
            # Read the state the restore will reproduce: after a physics step the TCP comes from
            # the solver's link poses, after a restore from forward kinematics of the same joints,
            # and in float32 WORLD coordinates (envs up to ~80 m from the origin) the two differ
            # by 1-2 ulp (7.6e-6 / 1.5e-5 m) with every joint bit-identical. `refresh` (when the
            # port has one) recomputes the kinematics first, so both reads are the same function
            # of the same state; the teacher then rolls from exactly the state the student
            # continues from. The tolerances are unchanged.
            refresh = getattr(self.port, "refresh", None)
            if refresh is not None:
                refresh()
            before = self.port.state()
            snapshot = self.port.snapshot()
            held = primitive_eval.held(held_state(before))
            last_raw = self._last_raw.clone()
            chunk = torch.zeros(self.n, self.horizon, lab.ACTION_DIM, device=last_raw.device)
            state = before
            for h in range(self.horizon):
                raw = self._clip(self._teacher_raw(state, last_raw))
                chunk[:, h] = to_command(raw)
                self._apply(raw)
                last_raw = raw
                state = self.port.state()
            self.port.restore(snapshot)
            errors = static_errors(self.port.state(), before)
        for name in FIDELITY_METRICS:
            worst = float(errors[name].max())
            self.stats["restore_static_max"][name] = max(
                self.stats["restore_static_max"][name], worst
            )
        problems = static_problems(errors, self.static_tol)
        if problems:
            raise RestoreError(
                "the envs are not in the state they were in before the teacher chunk: "
                + "; ".join(problems)
            )
        self.stats["teacher_calls"] += 1
        self.stats["labelled_rows"] += self.n
        self.stats["not_held_rows"] += int((~held).sum())
        return chunk

    def _teacher_raw(self, state: dict, last_raw):
        torch = _torch()
        raw = torch.zeros_like(last_raw)
        for name in self.names:
            rows = self._rows[name]
            if not bool(rows.any()):
                continue
            inp = teacher_input(
                name, state, self._command, self._ref_quat, last_raw, self.port.default_joint_pos
            )[rows]
            out = self.policies[name](inp)
            if name not in self._checked_mean:
                if not torch.equal(out, self.policies[name](inp)):
                    raise ValueError(
                        f"the {name} policy returned two different actions for the same "
                        "input: a chunk must hold the actor's MEAN action, not a sample"
                    )
                self._checked_mean.add(name)
            if tuple(out.shape) != (int(rows.sum()), lab.ACTION_DIM):
                raise ValueError(f"the {name} policy returned {tuple(out.shape)}")
            if not bool(torch.isfinite(out).all()):
                raise ValueError(f"the {name} policy returned a non-finite action")
            raw[rows] = out.to(raw.dtype)
        return raw

    # ------------------------------------------------------------- helpers
    def _clip(self, raw):
        if self.clip_actions is None:
            return raw
        return _torch().clamp(raw, -self.clip_actions, self.clip_actions)

    def _apply(self, raw) -> None:
        done = self.port.apply(raw)
        if bool(done.any()):
            raise RuntimeError(
                f"{int(done.sum())} env(s) ended an episode by themselves: the adapter's envs "
                "must have no termination but the time-out (`dagger_env_cfg`), or the "
                "episode's primitive and parameters no longer describe them"
            )

    def _observe(self, state: dict):
        return observation.build(
            priv_state(state, self._ref_pos, self._ref_quat, self._last_command)
        )

    def _need_n(self, n: int) -> None:
        if int(n) != self.n:
            raise ValueError(f"the port has {self.n} envs, {n} were asked for (set n_envs)")

    def _need_episode(self) -> None:
        if self._obs is None:
            raise RuntimeError("no episode running: call sample_task() then reset()")


# --------------------------------------------------------------------------- #
# The restore-fidelity check (run on the GPU by executor_restore_check.py)
# --------------------------------------------------------------------------- #
def check_actions(steps: int, n: int, seed: int, amplitude: float = 1.0):
    """(steps, n, 7) RAW actions for the replay check: every arm channel uniform in
    +-amplitude (1 = a 5 cm / 0.2 rad offset per step), gripper closed. From the seed alone."""
    torch = _torch()
    g = torch.Generator().manual_seed(int(seed))
    raw = (2 * torch.rand(steps, n, lab.ACTION_DIM, generator=g) - 1) * float(amplitude)
    raw[..., GRIPPER_DIM] = 1.0
    return raw


def restore_fidelity(port, actions) -> dict:
    """Run the check from the port's CURRENT state and return per-env columns.

    `actions` (H, N, 7) raw. Snapshot; run them (A); restore and read back (`static_*`);
    run them again (B); restore and read back once more (`static2_*`). `replay_*` compares
    the end states of A and B, `replay_held_mismatch` where A and B disagree about "held"."""
    torch = _torch()
    dev = port.device

    def run():
        ended = torch.zeros(port.num_envs, dtype=torch.bool, device=dev)
        for raw in actions:
            ended |= port.apply(raw.to(dev)).bool()
        return port.state(), ended

    with torch.no_grad():
        before = port.state()
        snapshot = port.snapshot()
        end_a, ended_a = run()
        port.restore(snapshot)
        static = static_errors(port.state(), before)
        end_b, ended_b = run()
        port.restore(snapshot)
        static2 = static_errors(port.state(), before)
        replay = static_errors(end_a, end_b)
        held_a = primitive_eval.held(held_state(end_a))
        held_b = primitive_eval.held(held_state(end_b))
    cols = {f"static_{k}": v for k, v in static.items()}
    cols.update({f"static2_{k}": v for k, v in static2.items()})
    cols.update({f"replay_{k}": replay[k] for k in RESTORE_REPLAY_TOL})
    cols["replay_held_mismatch"] = held_a != held_b
    cols["ended"] = ended_a | ended_b
    return {k: v.detach().cpu() for k, v in cols.items()}


def fidelity_summary(cols: dict, steps: int) -> dict:
    """Largest value and 99th percentile per column, counts for the flags."""
    torch = _torch()
    n = int(cols["ended"].shape[0])
    out = {"num_envs": n, "steps": int(steps), "ended": int(cols["ended"].sum())}
    out["replay_held_mismatch"] = int(cols["replay_held_mismatch"].sum())
    for name, values in cols.items():
        if values.dtype == torch.bool:
            continue
        v = values.double()
        finite = bool(torch.isfinite(v).all())
        out[name] = {
            "max": float(v.max()) if finite else float("nan"),
            "p99": float(torch.quantile(v, 0.99)) if finite else float("nan"),
        }
    return out


def evaluate_fidelity(summary: dict, teacher_input_err: float | None = None) -> list[str]:
    """Failed criteria of one `fidelity_summary` (empty = pass), against the tolerances
    committed above. `teacher_input_err`: the largest difference between `teacher_input` and
    the env's own observation, when the caller measured it."""
    problems = []
    n = int(summary.get("num_envs") or 0)
    if n < MIN_FIDELITY_ENVS:
        problems.append(f"{n} envs: a verdict needs at least {MIN_FIDELITY_ENVS}")
    if summary.get("steps") != REPLAY_STEPS:
        problems.append(f"replay of {summary.get('steps')} steps, the check is {REPLAY_STEPS}")
    if summary.get("ended", 1) != 0:
        problems.append(f"{summary.get('ended')} env(s) ended an episode during the check")
    for prefix in ("static", "static2"):
        for name, limit in RESTORE_STATIC_TOL.items():
            worst = (summary.get(f"{prefix}_{name}") or {}).get("max", float("nan"))
            if not worst <= limit:
                problems.append(f"{prefix} {name}: max {worst:.3g} > {limit:g}")
    for name, limit in RESTORE_REPLAY_TOL.items():
        entry = summary.get(f"replay_{name}") or {}
        p99, worst = entry.get("p99", float("nan")), entry.get("max", float("nan"))
        if not p99 <= limit:
            problems.append(f"replay {name}: p99 {p99:.3g} > {limit:.3g}")
        if not worst <= REPLAY_MAX_FACTOR * limit:
            problems.append(f"replay {name}: max {worst:.3g} > {REPLAY_MAX_FACTOR * limit:.3g}")
    mismatch = summary.get("replay_held_mismatch")
    if mismatch is None or n == 0 or mismatch / max(n, 1) > REPLAY_HELD_MISMATCH:
        problems.append(
            f"replay: held differs in {mismatch}/{n} envs (limit {REPLAY_HELD_MISMATCH:g})"
        )
    if teacher_input_err is not None and not teacher_input_err <= TEACHER_INPUT_TOL:
        problems.append(
            f"teacher input: {teacher_input_err:.3g} from the env's own observation "
            f"(limit {TEACHER_INPUT_TOL:g})"
        )
    return problems


def tolerances() -> dict:
    """Everything `evaluate_fidelity` applies, for a run's record."""
    return {
        "static": dict(RESTORE_STATIC_TOL),
        "replay_p99": dict(RESTORE_REPLAY_TOL),
        "replay_steps": REPLAY_STEPS,
        "replay_max_factor": REPLAY_MAX_FACTOR,
        "replay_held_mismatch": REPLAY_HELD_MISMATCH,
        "teacher_input": TEACHER_INPUT_TOL,
        "min_envs": MIN_FIDELITY_ENVS,
    }


# --------------------------------------------------------------------------- #
# The Isaac Lab port. NOT run in Kit yet: executor_restore_check.py is its first run.
# --------------------------------------------------------------------------- #
def dagger_env_cfg(env_cfg):
    """A held-object env config for the adapter: the env's own `object_released` termination
    is removed (an env that resets by itself would start an episode whose primitive and
    parameters the adapter does not know). The time-out stays; the adapter never reaches it.
    Scene, reset, randomisation, action and physics are untouched."""
    env_cfg.terminations.object_released = None
    return env_cfg


def _t(x):
    return x.torch if hasattr(x, "torch") else x


class IsaacHeldObjectPort:
    """The port over an (unwrapped) Isaac Lab held-object env and `primitive_mdp`."""

    def __init__(self, env, mdp, object_name: str = "object"):
        self.env, self.mdp = env, mdp
        self.robot, self.obj = env.scene["robot"], env.scene[object_name]
        arm, _ = self.robot.find_joints(lab.ARM_JOINTS)
        fingers, _ = self.robot.find_joints(lab.FINGER_JOINTS)
        self.joint_ids = [int(i) for i in arm] + [int(i) for i in fingers]
        if len(self.joint_ids) != observation.N_JOINTS:
            raise RuntimeError(f"found {len(self.joint_ids)} joints, expected 9")
        self.num_envs, self.device = int(env.num_envs), env.device
        self.episode_steps = int(env.max_episode_length)
        self.default_joint_pos = _t(self.robot.data.default_joint_pos)[:, self.joint_ids].clone()

    def reset(self, seed: int) -> None:
        self.env.reset(seed=int(seed))

    def apply(self, raw):
        _obs, _rew, terminated, truncated, _info = self.env.step(raw)
        return terminated | truncated

    def state(self) -> dict:
        robot, obj, env = self.robot, self.obj, self.env
        sim = self.mdp.sim_state(env)
        return {
            "joint_pos": _t(robot.data.joint_pos)[:, self.joint_ids].clone(),
            "joint_vel": _t(robot.data.joint_vel)[:, self.joint_ids].clone(),
            "root_pos": _t(robot.data.root_pos_w)[:, :3].clone(),
            "root_quat": _t(robot.data.root_quat_w).clone(),
            "ee_pos": sim["ee_pos"].clone(),
            "ee_quat": sim["ee_quat"].clone(),
            "obj_pos": sim["obj_pos"].clone(),
            "obj_quat": sim["obj_quat"].clone(),
            "obj_lin_vel": _t(obj.data.root_lin_vel_w).clone(),
            "obj_ang_vel": _t(obj.data.root_ang_vel_w).clone(),
            "obj_size": self.mdp.object_size(env),
            "gripper_width": sim["gripper_width"].clone(),
            "gripper_closed": sim["gripper_closed"].clone(),
            "contact_force": None,
            "tcp_pose_b": self.mdp.tcp_pose_b(env).clone(),
            "obj_pose_b": self.mdp.object_pose_b(env).clone(),
        }

    def snapshot(self) -> dict:
        robot, obj, env = self.robot, self.obj, self.env
        am = env.action_manager
        return {
            "joint_pos": _t(robot.data.joint_pos).clone(),
            "joint_vel": _t(robot.data.joint_vel).clone(),
            "joint_target": _t(robot.data.joint_pos_target).clone(),
            "obj_pose": torch_cat(_t(obj.data.root_pos_w)[:, :3], _t(obj.data.root_quat_w)),
            "obj_vel": torch_cat(_t(obj.data.root_lin_vel_w), _t(obj.data.root_ang_vel_w)),
            "action": am.action.clone(),
            "prev_action": am.prev_action.clone(),
            "term_raw": {name: am.get_term(name).raw_actions.clone() for name in am.active_terms},
            # the arm term's held commanded target (D34): restored with the joints, or the
            # replay would move towards the target commanded at the END of the last rollout
            "term_hold": {
                name: am.get_term(name).hold_state()
                for name in am.active_terms
                if hasattr(am.get_term(name), "hold_state")
            },
            "episode_length": env.episode_length_buf.clone(),
        }

    def restore(self, snap: dict) -> None:
        torch = _torch()
        robot, obj, env = self.robot, self.obj, self.env
        ids = torch.arange(self.num_envs, device=self.device)
        robot.write_joint_position_to_sim_index(position=snap["joint_pos"], env_ids=ids)
        robot.write_joint_velocity_to_sim_index(velocity=snap["joint_vel"], env_ids=ids)
        robot.set_joint_position_target_index(target=snap["joint_target"], env_ids=ids)
        obj.write_root_pose_to_sim_index(root_pose=snap["obj_pose"], env_ids=ids)
        obj.write_root_velocity_to_sim_index(root_velocity=snap["obj_vel"], env_ids=ids)
        am = env.action_manager
        am._action[:] = snap["action"]
        am._prev_action[:] = snap["prev_action"]
        for name, raw in snap["term_raw"].items():
            am.get_term(name)._raw_actions[:] = raw
        for name, hold in snap["term_hold"].items():
            am.get_term(name).set_hold_state(hold)
        env.episode_length_buf[:] = snap["episode_length"]
        self._refresh()

    def refresh(self) -> None:
        """Recompute kinematics and sensor reads from the current joint state, no physics
        step (`TeacherAdapter.teacher` calls it before reading the state it will restore)."""
        self._refresh()

    def _refresh(self) -> None:
        """Make the buffers `state()` reads show what was just written, without a physics
        step (what `ManagerBasedEnv.reset` does after its reset events). If the static check
        fails on `tcp_*` only, this is the place: the `ee_frame` sensor is read here."""
        env = self.env
        env.scene.write_data_to_sim()
        env.sim.forward()
        env.scene.update(dt=0.0)


def torch_cat(*xs):
    return _torch().cat([x.clone() for x in xs], dim=-1)
