"""Synergy primitive envs — the Isaac-Lab-FREE half (stdlib + `synergy/`, numpy only).

Everything about the transport / tilt envs that can be decided and tested without Kit:
ids, the action contract, the hold pose, the randomisation ranges and the GPU check's
verdict. `primitive_envs.py` builds the Isaac Lab configs from these; `primitive_mdp.py`
implements the terms; `primitive_eval.py` scores. Reasons are in DECISIONS.md D20.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from synergy import primitives, splits, start_states  # noqa: E402

TRANSPORT_TASK = "Isaac-Synergy-Transport-Franka-v0"
TILT_TASK = "Isaac-Synergy-Tilt-Franka-v0"
TASKS = {"transport": TRANSPORT_TASK, "tilt": TILT_TASK}

# reward=handwritten (DECISIONS.md D19): the envs' own reward is a hand-written REFERENCE and
# backup teacher. It is never Eureka or H3 evidence; every run on it carries this tag.
REWARD_TAG = "handwritten"
PPO_STD_TYPE = "log"  # DECISIONS.md D13 (rsl-rl-lib 5 GaussianDistribution)
# Push and press only (D51): no action std above its initial value. Their gripper command
# matters to nothing, so the entropy bonus alone drove its std to 2.4e6 (primitive_ppo.py).
PPO_CONTACT_MAX_STD = 1.0  # = the stock LiftCubePPORunnerCfg's init_std

# reward=handwritten-v2 (t_c1c4c41e; D19 still holds: reference / backup teachers, never
# Eureka or H3 evidence). The reference reward plus ONE penalty per primitive on the motion
# its post-condition does not ask for (isaaclab/primitive_reward_v2.py): transport holds the
# object's orientation, tilt holds its position on a finer scale than the reference's
# `drift` term (weight -0.5, std 0.10 m, kept). Env, observation, action, randomisation and
# PPO are the reference's. The default stays `handwritten`; v2 is chosen per training run.
REWARD_TAG_V2 = "handwritten-v2"
REWARD_V2 = {
    # weight per step (negative = penalty), std in the term's unit (rad / m)
    "transport": {"term": "orientation_hold", "weight": -1.0, "std": 0.25},
    "tilt": {"term": "drift_fine", "weight": -2.0, "std": 0.02},
}
# Variant 2 of the v2 reward (the task's budget: at most 2 variants per primitive), written
# after variant 1's runs and before its own (DECISIONS.md D35): the same term, other weight
# and std. Rule: the term's largest penalty stays below what a held policy earns per step at
# the episode start (variant 1's tilt term, -2.0, exceeded it and PPO learned to drop the
# object at once).
REWARD_TAG_V2B = "handwritten-v2b"
REWARD_V2B = {
    "transport": {"term": "orientation_hold", "weight": -2.0, "std": 0.15},
    "tilt": {"term": "drift_fine", "weight": -0.5, "std": 0.02},
}
# Variant 3, TILT ONLY (DECISIONS.md D37, Alaa's answer of 2026-12-16), written after the
# per-step diagnostic of the kept tilt variant 2 and before its own run. Cause found: every
# episode swings the object ~0.2 m in its first steps; for tilt axes near -y the policy stays
# in a lifted arm configuration ~0.32 m from the start, where both tanh drift terms are
# saturated (no gradient back), while the angle-tracking terms pay ~10x more per step.
# Change: (a) the displacement penalties are RAMPED from 0 to full weight over the first
# `ramp_steps` env steps (`common_step_counter`; 12,000 = PPO iterations 0-500 of 1,500 at 24
# steps each), so PPO learns to hold and tilt before it is penalised for moving; (b) a LINEAR
# displacement term (weight per metre, no saturation) keeps a gradient at any distance.
# `drift` is the reference's term (-0.5, std 0.10 m), `drift_fine` is variant 2's (-0.5,
# std 0.02 m); both are ramped here. No transport entry: transport keeps variant 1 (D36).
REWARD_TAG_V2C = "handwritten-v2c"
REWARD_V2C = {
    "tilt": {
        "ramp_steps": 12_000,
        "drift": {"weight": -0.5, "std": 0.10},
        "drift_fine": {"weight": -0.5, "std": 0.02},
        "drift_linear": {"weight": -10.0},
    },
}
# Push variant, PUSH ONLY (DECISIONS.md D51, t_829755e9): the reference's `approach` term with a
# longer reach, every other term unchanged. The episode starts with the TCP 0.24 to 0.40 m from
# the push contact point, where the reference's term (weight 1, std 0.10 m) is flat: 5 cm closer
# paid 0.007 per second. Same slope at the contact point as the reference (3 / 0.30 = 1 / 0.10).
REWARD_TAG_PUSH_V2 = "handwritten-push-v2"
REWARD_PUSH_V2 = {"push": {"term": "approach", "replaces": "approach", "weight": 3.0, "std": 0.30}}
REWARD_TAGS = (REWARD_TAG, REWARD_TAG_V2, REWARD_TAG_V2B, REWARD_TAG_V2C, REWARD_TAG_PUSH_V2)
REWARD_V2_SPECS = {
    REWARD_TAG_V2: REWARD_V2,
    REWARD_TAG_V2B: REWARD_V2B,
    REWARD_TAG_V2C: REWARD_V2C,
    REWARD_TAG_PUSH_V2: REWARD_PUSH_V2,
}

# ---------------------------------------------------------------- the action
# PLAN.md 4.2: [dx dy dz (m) | rx ry rz (rotation vector, rad) | gripper in [0, 1]], the delta
# pose in the robot ROOT frame, applied by Isaac Lab as p + dpos, R(rotvec) @ R, through
# differential IK (DLS) at the TCP. Same layout and frame as the Z1 env (z1_lab.py).
ACTION_DIM = 7
# A raw action of 1 = a 5 cm / 0.2 rad step of the HELD commanded target (DECISIONS D34: the
# target is anchored at the reset and only the action moves it; a zero action holds it). Up
# to D33 the step was taken from the measured pose, of which the Franka's high-PD drive
# realised about 10 % per 50 Hz step (synergy memory, t_e37df680).
ARM_ACTION_SCALE = (0.05, 0.05, 0.05, 0.2, 0.2, 0.2)
# Per-step bound on the offset after scaling: |raw| <= 3 is all a policy can use.
ARM_MAX_DELTA = (0.15, 0.15, 0.15, 0.6, 0.6, 0.6)
IK_METHOD = "dls"
GRIPPER_CLOSED_ABOVE = 0.5  # command > 0.5 = "close" (synergy/franka_adapter.py)
FINGER_OPEN = 0.04  # m per finger, panda_finger_joint upper limit

ARM_JOINTS = "panda_joint.*"
FINGER_JOINTS = "panda_finger_joint.*"
HAND_BODY = "panda_hand"
# ONE tool centre point for the IK action, the ee_frame sensor and the object placement
# (z1 lesson: every term at the TCP). 0.1034 m is the stock lift ee_frame offset; the stock
# IK-Rel action used 0.107.
TCP_OFFSET = (0.0, 0.0, 0.1034)

# ------------------------------------------------------------------ the reset
# Hold pose: tool pointing down over the table, wrist mid-range. The stock default pose has
# joint 6 at 3.037 of 3.7525 rad, 41 deg from its limit, which a 60 deg tilt runs into
# (synergy memory: "joint 6 hit 3.75 rad limit while tilting"); here it is 2.3775.
HOLD_JOINT_POS = (0.0444, -0.1894, -0.1107, -2.5148, 0.0044, 2.3775, 0.6952)
JOINT_NOISE = 0.10  # rad, uniform per arm joint: the start pose varies
INHAND_NOISE = 0.004  # m, object offset from the TCP along the hand's x and z
FINGER_CLEARANCE = 0.0005  # m per finger off the object's face at the reset
EPISODE_S = 5.0  # the stock lift's; 250 control steps at 50 Hz

# --------------------------------------------------------- domain randomisation
# The ID partition of synergy/splits.py, never test_shift's (its object instances, masses
# and frictions are held out). Size AND shape: each axis of the DexCube is scaled
# independently inside the ID instances' interval, so the object is a box of 4.5 to 4.8 cm
# per edge. A wider shape set would cross test_shift's instances (0.70, 0.85): Alaa's call.
OBJECT_BASE_EDGE = 2 * start_states.DEXCUBE_HALF  # m, DexCube edge at scale 1
OBJECT_SCALE_RANGE = (min(splits.DR_ID["object_scale"]), max(splits.DR_ID["object_scale"]))
OBJECT_MASS_RANGE = tuple(splits.DR_ID["object_mass"])  # kg
OBJECT_FRICTION_RANGE = tuple(splits.DR_ID["object_friction"])
WIDTH_AXIS = 1  # the object's y is across the fingers (hand y) at the reset

# ------------------------------------------------------- primitive parameters
# transport: target xyz in the robot root frame; xy = the table box the generator uses,
# z above the table (table top at z = 0).
TRANSPORT_RANGES = (start_states.OBJECT_X, start_states.OBJECT_Y, (0.10, 0.30))
TRANSPORT_MIN_DISTANCE = 0.10  # m from the object's start: no trivially solved episode
# tilt: any horizontal axis, 30 to 60 deg (the generator's range, synergy/generator.py)
TILT_ANGLE_RANGE = (math.radians(30.0), math.radians(60.0))
RELEASE_DISTANCE = 2 * primitives.HELD_TOL  # m from the TCP: the episode ends, a failure

# ------------------------------------------- push and press (D41, t_e71d3bf6)
# Two more single-primitive envs on the same scene, action, observation contract and scorer
# module. They are NOT in `TASKS` (the held-object pair the Eureka harness, the executor and
# the transport / tilt wrappers read); `ALL_TASKS` has all four. Push and press are never
# co-active here (press+push = the held-out wipe pair), and neither env uses the wipe scene
# or takes a band, friction or path setting from it.
PUSH_TASK = "Isaac-Synergy-Push-Franka-v0"
PRESS_TASK = "Isaac-Synergy-Press-Franka-v0"
CONTACT_TASKS = {"push": PUSH_TASK, "press": PRESS_TASK}
ALL_TASKS = {**TASKS, **CONTACT_TASKS}

# Both start with the arm at the hold pose (+ JOINT_NOISE), the fingers CLOSED on nothing
# (width 0: a pusher / presser, and `primitives.held` is false by construction) and the
# gripper commanded closed; the object rests on the surface, unheld.
FINGERS_CLOSED = 0.0  # m per finger at the reset
TABLE_TOP = start_states.TABLE_Z  # m, the stock lift table's top face, env frame
SPAWN_CLEARANCE = start_states.SPAWN_CLEARANCE  # m: the object is dropped from just above
OBJECT_XY_RANGES = (start_states.OBJECT_X, start_states.OBJECT_Y)  # m, root frame
OBJECT_YAW_RANGE = (-math.pi, math.pi)  # rad about the vertical
# m in the table plane between the object's centre and the TCP at the reset: the hand never
# starts on (or in) the object.
START_TCP_CLEARANCE = 0.08
START_REDRAWS = 16  # rejection redraws of the object's xy (then the last draw is kept)

# push (PLAN.md 4.3 #7): direction = towards the workspace centre +- 60 deg and distance
# 5-12 cm, the Synergy task generator's ranges (synergy/generator.py make_plan), so a pushed
# object stays on the table. Direction (unit, world xy) and distance are the command.
PUSH_CENTRE = (0.5, 0.0)  # m, root frame
PUSH_DIR_SPREAD = math.pi / 3  # rad either side of the direction to the centre
PUSH_DISTANCE_RANGE = (0.05, 0.12)  # m
OFF_TABLE_DROP = 0.05  # m below the surface top: the object fell off, the episode ends

# press (PLAN.md 4.3 #11): a kinematic slab on the table is the pressed surface (a rigid body,
# so the finger sensors can filter against it: D23(b)); the press point is any point of the
# workspace box on its top face, at least PRESS_OBJECT_CLEARANCE from the object (the
# generator's rule). The slab is wider than the box so a press near a box edge stays on it.
PRESS_SURFACE_SIZE = (0.40, 0.70, 0.02)  # m (x, y, thickness)
PRESS_SURFACE_POS = (0.50, 0.0, TABLE_TOP + PRESS_SURFACE_SIZE[2] / 2)  # m, env frame
PRESS_SURFACE_TOP = PRESS_SURFACE_POS[2] + PRESS_SURFACE_SIZE[2] / 2
PRESS_SURFACE_NORMAL = (0.0, 0.0, 1.0)  # outward normal of the top face, world
PRESS_POINT_RANGES = (start_states.OBJECT_X, start_states.OBJECT_Y)  # m, root frame xy
PRESS_OBJECT_CLEARANCE = 0.12  # m, press point to the object's centre (generator.make_plan)
# Surface friction, per env (PhysX materials are per env, D20(d)). A NEW range (DECISIONS
# D41): the object ID interval, which holds the contact-force check's measured 1.0 (D23);
# NOT the wipe's 0.4 (D25(b)): a press does not slide.
PRESS_SURFACE_FRICTION_RANGE = (0.8, 1.2)
# The force the fingertips can HOLD on this arm and action, measured (t_4c690eba / t_99625caa,
# DECISIONS D23): every env settled from 5.4 N (1.5 mm) to 19 N (5 mm); lower depths settled in
# only 12/16 and 14/16 envs, deeper ones never. Every training band lies inside it.
PRESS_FORCE_MEASURED = (5.4, 19.0)  # N
# Training band per episode: force_min ~ U(5.4, 11), width ~ U(4, 8), force_max = min + width
# (<= 19 N). Primitive-TRAINING parameters (D41): not fitted to the wipe, not the open
# prereg wipe band, not the generator's 10 N-wide band (its upper end, 20 N, is past 19).
# 4 N is 70x the measured noise (0.03-0.06 N).
PRESS_FORCE_MIN_RANGE = (5.4, 11.0)  # N
PRESS_BAND_WIDTH_RANGE = (4.0, 8.0)  # N
# The per-step force sample the press clock reads: `force.normal_force(reduce="last",
# require_filtered=True)` of the two finger sensors against the slab (the wipe's per-step
# press post-condition reads the same sample, D25(d)/(h)).
PRESS_FORCE_REDUCE = "last"

# ------------------------------------------------- scripted reference controller
SCRIPT_MAX_DPOS = 0.05  # m, cap on the commanded offset (generator.MAX_STEP_POS)
SCRIPT_MAX_DROT = 0.30  # rad (generator.MAX_STEP_ROT)

# -------------------------------------------------------------- the GPU check
MIN_HELD_RATE = 0.95  # acceptance: held at the reset AND after the hold steps
MIN_SCRIPTED_RATE = 0.90  # the scripted controller must reach the sampled parameters
MAX_RELEASE_RATE = 0.02  # an opened gripper must NOT score
REF_POS_TOL = 1.0e-4  # m: the reference pose the command keeps = the reset pose
REF_ROT_TOL = 1.0e-3  # rad


def dr_ranges_are_id_only() -> list[str]:
    """Empty when no randomisation range reaches test_shift's partition."""
    problems = []
    for scale in splits.DR_SHIFT["object_scale"]:
        if OBJECT_SCALE_RANGE[0] <= scale <= OBJECT_SCALE_RANGE[1]:
            problems.append(
                f"object scale range {OBJECT_SCALE_RANGE} contains test_shift instance {scale}"
            )
    for name, mine in (
        ("object_mass", OBJECT_MASS_RANGE),
        ("object_friction", OBJECT_FRICTION_RANGE),
        # the press surface's friction is a contact friction like the object's: kept off
        # test_shift's friction interval too
        ("object_friction", PRESS_SURFACE_FRICTION_RANGE),
    ):
        lo, hi = splits.DR_SHIFT[name]
        if mine[0] <= hi and lo <= mine[1]:
            problems.append(f"{name} range {mine} overlaps test_shift's {(lo, hi)}")
    return problems


def press_band_problems() -> list[str]:
    """Empty when every training band the ranges can draw lies inside the measured holdable
    force range, is ordered (0 < min < max) and wider than zero."""
    lo = PRESS_FORCE_MIN_RANGE[0]
    hi = PRESS_FORCE_MIN_RANGE[1] + PRESS_BAND_WIDTH_RANGE[1]
    problems = []
    if not 0 < PRESS_FORCE_MIN_RANGE[0] <= PRESS_FORCE_MIN_RANGE[1]:
        problems.append(f"force_min range {PRESS_FORCE_MIN_RANGE} is not an ordered positive range")
    if not 0 < PRESS_BAND_WIDTH_RANGE[0] <= PRESS_BAND_WIDTH_RANGE[1]:
        problems.append(
            f"band width range {PRESS_BAND_WIDTH_RANGE} is not an ordered positive range"
        )
    if lo < PRESS_FORCE_MEASURED[0] - 1e-9 or hi > PRESS_FORCE_MEASURED[1] + 1e-9:
        problems.append(
            f"bands span {lo}-{hi} N, outside the measured holdable range {PRESS_FORCE_MEASURED} N"
        )
    return problems


# ------------------------------------------- the push / press GPU check (t_b10c0e5c)
# `primitive_check.py` on a contact env: reset at the training env count, settle with zero
# action, a do-nothing episode. A reset is INVALID when it breaks the env's own start rules:
# the object held or the post-condition already true at the reset, the object within
# START_TCP_CLEARANCE of the TCP (xy) or outside its xy box, a press point within
# PRESS_OBJECT_CLEARANCE of the object, a press force read right after the reset, or the
# object not resting after the settle steps (ended early, more than REST_Z_TOL off its
# surface height or moved more than REST_XY_TOL in the table plane under a zero action).
REST_Z_TOL = 0.01  # m, |object z - (surface top + its half height)| after the settle steps
REST_XY_TOL = 0.01  # m, object xy movement during the settle steps
MAX_INVALID_RESET_RATE = 0.02  # the release check's tolerance, applied to invalid resets
# command components that are constant by design (press: the point's z = the slab's top)
CONSTANT_PARAMS = {"push": (), "press": (2,)}
CONTACT_CHECK_INVALID = (
    "held_at_reset",
    "success_at_reset",
    "tcp_too_close",
    "object_outside_box",
    "point_too_close",
    "force_at_reset",
    "early_during_settle",
    "not_resting",
    "moved_during_settle",
)


def contact_param_ranges(primitive: str) -> dict:
    """The configured range of each command component of a push / press env (name -> (lo, hi)),
    the bounds `evaluate_contact_check` holds the measured min / max to."""
    if primitive == "push":
        return {
            "dir_x": (-1.0, 1.0),
            "dir_y": (-1.0, 1.0),
            "distance": PUSH_DISTANCE_RANGE,
        }
    if primitive == "press":
        f_lo = PRESS_FORCE_MIN_RANGE
        return {
            "point_x": PRESS_POINT_RANGES[0],
            "point_y": PRESS_POINT_RANGES[1],
            "point_z": (PRESS_SURFACE_TOP, PRESS_SURFACE_TOP),
            "force_min": f_lo,
            "force_max": (f_lo[0] + PRESS_BAND_WIDTH_RANGE[0], f_lo[1] + PRESS_BAND_WIDTH_RANGE[1]),
        }
    raise KeyError(f"{primitive!r} is not a contact primitive {sorted(CONTACT_TASKS)}")


def evaluate_contact_check(
    stats: dict,
    max_invalid: float = MAX_INVALID_RESET_RATE,
    max_do_nothing: float = MAX_RELEASE_RATE,
    range_tol: float = 1e-4,
) -> list[str]:
    """Failed criteria of a push / press `primitive_check.py` run (empty = pass). Keys: device,
    num_envs, primitive, action_dim, arm_action, ik_relative, gripper_action, reward_tag,
    finite, param_names, param_std, param_min, param_max, param_unique, size_std, start_std,
    mass_std, friction_std (+ surface_friction_std for press), invalid (name -> count),
    invalid_any, do_nothing_successes, steps (env steps taken)."""
    problems = []
    n = int(stats.get("num_envs") or 0)
    primitive = stats.get("primitive")
    if primitive not in CONTACT_TASKS:
        return [f"primitive {primitive!r} is not push or press"]
    if not str(stats.get("device", "")).startswith("cuda"):
        problems.append(f"env device {stats.get('device')!r} is not a GPU")
    if n <= 0:
        return problems + ["no envs"]
    if stats.get("action_dim") != ACTION_DIM:
        problems.append(f"action dim {stats.get('action_dim')}, expected {ACTION_DIM}")
    if "DeltaPose" not in str(stats.get("arm_action")):
        problems.append(f"arm action {stats.get('arm_action')!r} is not the held-target delta pose")
    if stats.get("ik_relative") is not True:
        problems.append("the IK controller is not in relative (delta-pose) mode")
    if "Gripper" not in str(stats.get("gripper_action")):
        problems.append(f"gripper action {stats.get('gripper_action')!r} is not the [0, 1] command")
    if stats.get("reward_tag") != REWARD_TAG:
        problems.append(f"reward tag {stats.get('reward_tag')!r}, expected {REWARD_TAG!r}")
    if not stats.get("finite", False):
        problems.append("non-finite observation or reward")
    if not stats.get("steps"):
        problems.append("no env step was taken")
    names = list(stats.get("param_names") or [])
    ranges = contact_param_ranges(primitive)
    if names != list(ranges):
        problems.append(f"command components {names}, expected {list(ranges)}")
    else:
        std, lo, hi = (stats.get(k) or [] for k in ("param_std", "param_min", "param_max"))
        if not (len(std) == len(lo) == len(hi) == len(names)):
            problems.append("param_std / param_min / param_max do not match the command components")
        else:
            for i, name in enumerate(names):
                r_lo, r_hi = ranges[name]
                if i not in CONSTANT_PARAMS[primitive] and std[i] <= 1e-4:
                    problems.append(f"command {name} does not vary across envs (std {std[i]})")
                if lo[i] < r_lo - range_tol or hi[i] > r_hi + range_tol:
                    problems.append(
                        f"command {name} spans {lo[i]}..{hi[i]}, outside {r_lo}..{r_hi}"
                    )
    for key in ("size_std", "start_std"):
        v = stats.get(key)
        if not v or min(v) <= 1e-4:
            problems.append(f"{key} {v}: a component does not vary across envs")
    friction = ("mass_std", "friction_std") + (
        ("surface_friction_std",) if primitive == "press" else ()
    )
    for key in friction:
        v = stats.get(key)
        if v is None or v <= 1e-4:
            problems.append(f"{key} {v}: does not vary across envs")
    if n >= 16 and (stats.get("param_unique") or 0) < n // 2:
        problems.append(f"only {stats.get('param_unique')} distinct parameter draws in {n} envs")
    invalid = stats.get("invalid") or {}
    missing = [k for k in CONTACT_CHECK_INVALID if k not in invalid]
    if missing:
        problems.append(f"invalid-reset counts missing: {missing}")
    for key in ("held_at_reset", "success_at_reset"):
        if invalid.get(key):
            problems.append(f"{key} {invalid[key]}/{n}: must be 0")
    v = stats.get("invalid_any")
    if v is None or v / n > max_invalid:
        problems.append(f"invalid resets {v}/{n} > {max_invalid}")
    v = stats.get("do_nothing_successes")
    if v is None or v / n > max_do_nothing:
        problems.append(f"a do-nothing episode scored {v}/{n} > {max_do_nothing}")
    return problems


def evaluate_check(
    stats: dict,
    min_held: float = MIN_HELD_RATE,
    min_scripted: float = MIN_SCRIPTED_RATE,
    max_release: float = MAX_RELEASE_RATE,
) -> list[str]:
    """Failed criteria of a `primitive_check.py` run (empty = pass). Keys: device, num_envs,
    action_dim, arm_action, gripper_action, held_at_reset, held_after_hold, param_std,
    param_unique, size_std, mass_std, friction_std, start_std, ref_pos_err_max,
    ref_rot_err_max, success_at_reset, finite, scripted_successes, release_successes,
    reward_tag."""
    problems = []
    n = int(stats.get("num_envs") or 0)
    if not str(stats.get("device", "")).startswith("cuda"):
        problems.append(f"env device {stats.get('device')!r} is not a GPU")
    if n <= 0:
        return problems + ["no envs"]
    if stats.get("action_dim") != ACTION_DIM:
        problems.append(f"action dim {stats.get('action_dim')}, expected {ACTION_DIM}")
    if "DifferentialIK" not in str(stats.get("arm_action")) and "DeltaPose" not in str(
        stats.get("arm_action")
    ):
        problems.append(
            f"arm action {stats.get('arm_action')!r} is not the differential-IK delta pose"
        )
    if stats.get("ik_relative") is not True:
        problems.append("the IK controller is not in relative (delta-pose) mode")
    if "Gripper" not in str(stats.get("gripper_action")):
        problems.append(
            f"gripper action {stats.get('gripper_action')!r} is not the [0, 1] gripper command"
        )
    if stats.get("reward_tag") != REWARD_TAG:
        problems.append(f"reward tag {stats.get('reward_tag')!r}, expected {REWARD_TAG!r}")
    if not stats.get("finite", False):
        problems.append("non-finite observation or reward")
    for key in ("held_at_reset", "held_after_hold"):
        v = stats.get(key)
        if v is None or v / n < min_held:
            problems.append(f"{key} {v}/{n} < {min_held}")
    for key in ("param_std", "size_std", "start_std"):
        v = stats.get(key)
        if not v or min(v) <= 1e-4:
            problems.append(f"{key} {v}: a component does not vary across envs")
    for key in ("mass_std", "friction_std"):
        v = stats.get(key)
        if v is None or v <= 1e-4:
            problems.append(f"{key} {v}: does not vary across envs")
    for key, tol in (("ref_pos_err_max", REF_POS_TOL), ("ref_rot_err_max", REF_ROT_TOL)):
        v = stats.get(key)
        if v is None or v > tol:
            problems.append(
                f"{key} {v} > {tol}: the command's reference is not this episode's start pose"
            )
    if stats.get("success_at_reset") != 0:
        problems.append(
            f"{stats.get('success_at_reset')} episode(s) start with the post-condition already true"
        )
    if n >= 16 and (stats.get("param_unique") or 0) < n // 2:
        problems.append(f"only {stats.get('param_unique')} distinct parameter draws in {n} envs")
    v = stats.get("scripted_successes")
    if v is None or v / n < min_scripted:
        problems.append(
            f"scripted controller {v}/{n} < {min_scripted}: sampled parameters not reachable"
        )
    v = stats.get("release_successes")
    if v is None or v / n > max_release:
        problems.append(
            f"released object scored {v}/{n} > {max_release}: the scorer passes a dropped object"
        )
    return problems
