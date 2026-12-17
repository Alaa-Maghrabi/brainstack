"""Contact force for the press and wipe primitives: the `normal_force` helper + trace analysis.

Importable WITHOUT Kit and without Isaac Lab; every formula runs on numpy arrays (the offline
tests, the trace analysis of `force_check.py`) and on torch tensors (the sim).

    normal_force(env, surface_normal)            (N,)   the press / wipe post-condition input
    normal_force_history(env, surface_normal)    (N, T) the same at every stored physics step
    normal_force_obs(env, ...)                   (N, 1) the same as an observation term

What the number is. An Isaac Lab `ContactSensor` sits on rigid BODIES (`cfg.prim_path`) and
reports, per body, `net_forces_w` (the sum of the contact forces from EVERYTHING that body
touches, world frame) and, only when `cfg.filter_prim_paths_expr` is set, `force_matrix_w`
(the force from each filter body separately). `normal_force` sums, over the named sensors,
the force the pressed surface puts on the sensor bodies and projects it on the surface's
outward normal: positive = the tool is pushed back by the surface = it presses.

Limits of the sensor that decide where it must sit (isaaclab/README.md "Contact force"):

  * filtering is MANY-TO-ONE: one sensor body per env against many filter bodies. A sensor
    whose prim_path matches two bodies (both Franka fingers) cannot be filtered. One sensor
    per finger, each filtered against the surface, is the supported layout (`PRESS_SENSORS`).
  * the scope is the body: a sensor on `panda_hand` reads nothing when the fingers touch.
  * an UNFILTERED sensor has `force_matrix_w = None`; `normal_force` then falls back to
    `net_forces_w`, which also holds contacts with the robot's own links and with any other
    object. Pass `require_filtered=True` where that must not happen silently.
  * the buffers refresh when `.data` is read (lazy), so a history at the physics rate needs
    `scene.lazy_sensor_update = False` and `history_length = decimation`.
  * a RESET does not empty the per-partner HISTORY. `ContactSensor.reset` of Isaac Lab
    v3.0.0-beta2.patch1 zeroes `net_forces_w`, `net_forces_w_history` and `force_matrix_w`,
    but not `force_matrix_w_history` (it is not among the reset kernel's arrays), and the
    sensor does not read PhysX again until the env has stepped (PhysX still holds the old
    contacts). A filtered sensor's history is what `normal_force` reads, so after
    `env.reset()` and after the auto-reset inside `env.step()` a just-reset env returned the
    PREVIOUS episode's force for one observation (found by t_99625caa: 10.7 N with the TCP
    23 cm above the plate). `just_reset` finds those envs by the sensors' own clock and
    `contact_force` / `friction_force` / `normal_force_history` / `normal_force` /
    `normal_force_obs` return 0 for them; the other envs are untouched (t_33d4a51c).
"""

from __future__ import annotations

from dataclasses import dataclass

GRAVITY = 9.81  # m/s^2, Isaac Lab's default; the check reads the sim's own value

# ---------------------------------------------------------------- the check scene
# Table top at z = 0 (the stock lift scene). A kinematic plate lies on it: the pressed
# surface. A kinematic RIGID BODY, not a static collider, so that a sensor can sit on it and
# filter against it by prim path.
PLATE_SIZE = (0.40, 0.40, 0.02)  # m
PLATE_POS = (0.50, 0.0, 0.01)  # m, env frame: top face at z = 0.02
PLATE_TOP = PLATE_POS[2] + PLATE_SIZE[2] / 2
PLATE_FRICTION = 1.0
SURFACE_NORMAL = (0.0, 0.0, 1.0)  # outward normal of the plate's top face
PRESS_XY = (PLATE_POS[0], PLATE_POS[1])  # where the fingertips press: the plate centre

BLOCK_EDGE = 0.04  # m
# name -> (mass kg, (x, y) on the plate). Clear of the press point and of the arm.
BLOCKS = {
    "block_a": (0.10, (0.36, -0.14)),
    "block_b": (0.50, (0.36, 0.14)),
    "block_c": (1.00, (0.64, 0.14)),
}
BLOCK_PRIMS = {"block_a": "BlockA", "block_b": "BlockB", "block_c": "BlockC"}

LEFT_FINGER = "panda_leftfinger"
RIGHT_FINGER = "panda_rightfinger"
# sensor name -> (prim under the env namespace, filter prims under the env namespace)
SENSOR_LAYOUT = {
    # THE press sensors: one body each, filtered against the pressed surface
    "contact_left": (f"Robot/{LEFT_FINGER}", ("Plate",)),
    "contact_right": (f"Robot/{RIGHT_FINGER}", ("Plate",)),
    # edge case: both fingers in one sensor -> cannot be filtered, force_matrix_w is None
    "contact_fingers_net": ("Robot/panda_.*finger", ()),
    # edge case: the wrong link. The hand never touches the plate: reads zero
    "contact_hand": ("Robot/panda_hand", ("Plate",)),
    # static check: each block against the plate, and the plate against everything on it
    "contact_block_a": ("BlockA", ("Plate",)),
    "contact_block_b": ("BlockB", ("Plate",)),
    "contact_block_c": ("BlockC", ("Plate",)),
    "contact_plate": (
        "Plate",
        ("BlockA", "BlockB", "BlockC", f"Robot/{LEFT_FINGER}", f"Robot/{RIGHT_FINGER}"),
    ),
}
PRESS_SENSORS = ("contact_left", "contact_right")
PLATE_FILTER_ORDER = SENSOR_LAYOUT["contact_plate"][1]

# -------------------------------------------------------------- the measurement
STATIC_TOL = 0.05  # acceptance: |F / (m g) - 1| <= 5 % (never loosened; a miss is a result)
WINDOW_S = 0.5  # s: the std window, and PLAN.md 4.3 #11's hold time
CONTACT_THRESHOLD = 0.2  # N: "in contact" for the scripted press
SETTLE_REL = 0.05  # settled = within 5 % of the final mean ...
SETTLE_ABS = 0.05  # ... or within 0.05 N of it, whichever is larger
# m, commanded below the touch height. The first run (t_4c690eba) settled at 2 and 5 mm and
# chattered at 10 and 20 mm, so the default covers the low end and keeps 10 mm as the limit.
DEPTHS = (0.0005, 0.001, 0.002, 0.005, 0.010)
MIN_DEPTHS = 3
MIN_MASSES = 2
WRONG_LINK_MAX = 1.0e-3  # N: a sensor on a body that touches nothing must read this or less
RESET_FORCE_TOL = 1.0e-6  # N: what the helper may read for an env that was just reset
PRESSING_MIN = 1.0  # N: "the fingers were pressing" when a reset path is probed
MULTI_BODY_CHARS = ".*[]()|+?"


# --------------------------------------------------------------------------- #
# numpy / torch backend
# --------------------------------------------------------------------------- #
def _is_torch(x) -> bool:
    return type(x).__module__.split(".")[0] == "torch"


def _t(x):
    """Isaac Lab 3 sensor buffers are ProxyArrays (warp); `.torch` is the tensor view."""
    return x.torch if hasattr(x, "torch") else x


def _unit(normal, like):
    """`normal` ((3,) or (N, 3), any sequence) as a unit array of `like`'s backend."""
    if _is_torch(like):
        import torch

        n = torch.as_tensor(normal, dtype=like.dtype, device=like.device)
        length = torch.linalg.norm(n, dim=-1, keepdim=True)
        if bool((length < 1e-9).any()):
            raise ValueError(f"surface_normal has zero length: {normal!r}")
    else:
        import numpy as np

        n = np.asarray(normal, dtype=like.dtype)
        length = np.linalg.norm(n, axis=-1, keepdims=True)
        if (length < 1e-9).any():
            raise ValueError(f"surface_normal has zero length: {normal!r}")
    if n.shape[-1] != 3 or n.ndim > 2:
        raise ValueError(f"surface_normal must be (3,) or (N, 3), got {tuple(n.shape)}")
    return n / length


# --------------------------------------------------------------------------- #
# the helper
# --------------------------------------------------------------------------- #
def is_filtered(sensor_data) -> bool:
    """True when the sensor reports per-partner forces (`filter_prim_paths_expr` was set)."""
    return getattr(sensor_data, "force_matrix_w", None) is not None


def contact_force_w(sensor_data, history: bool = False):
    """Force on ALL the sensor's bodies together, world frame: (N, 3), or (N, T, 3) with
    `history` (index 0 = the newest sample, Isaac Lab's order).

    Filtered sensor: the sum of `force_matrix_w` over bodies and filter bodies, i.e. only the
    force from the filter bodies. Unfiltered sensor (`force_matrix_w` is None): the sum of
    `net_forces_w` over bodies, i.e. every contact of those bodies."""
    if is_filtered(sensor_data):
        if history:
            return _t(sensor_data.force_matrix_w_history).sum(-2).sum(-2)  # (N, T, B, M, 3)
        return _t(sensor_data.force_matrix_w).sum(-2).sum(-2)  # (N, B, M, 3)
    if history:
        return _t(sensor_data.net_forces_w_history).sum(-2)  # (N, T, B, 3)
    return _t(sensor_data.net_forces_w).sum(-2)  # (N, B, 3)


def _sensor_data(env, name: str, require_filtered: bool):
    sensors = env.scene.sensors
    if name not in sensors:
        raise KeyError(f"no sensor {name!r} in the scene (has: {sorted(sensors)})")
    data = sensors[name].data
    if require_filtered and not is_filtered(data):
        raise ValueError(
            f"sensor {name!r} is not filtered (force_matrix_w is None): its net force holds "
            "every contact of its bodies. Give it one body per env and filter_prim_paths_expr"
        )
    return data


def _plain(x):
    """A warp array / ProxyArray as a torch tensor; numpy and torch pass through."""
    x = _t(x)
    if type(x).__module__.split(".")[0] == "warp":
        import warp as wp

        return wp.to_torch(x)
    return x


def just_reset(env, sensor_names=PRESS_SENSORS):
    """(N,) bool: envs that have taken NO physics step since their last reset, or None when
    neither signal below exists (a bare mock).

    The signal is the sensors' own clock: `SensorBase.reset` sets `_timestamp` to 0 for the
    reset envs and every physics step adds dt to it, so 0 = "reset, not stepped yet" (also
    true before the very first step). Where a sensor has no such clock the env's
    `episode_length_buf == 0` is used: the same envs at the points where a term can read
    (after `env.reset()`, and in the observation that follows an auto-reset)."""
    mask = None
    for name in sensor_names:
        stamp = getattr(env.scene.sensors[name], "_timestamp", None)
        if stamp is None:
            continue
        fresh = _plain(stamp) <= 0
        mask = fresh if mask is None else mask | fresh
    if mask is None:
        steps = getattr(env, "episode_length_buf", None)
        if steps is not None:
            mask = _plain(steps) == 0
    return mask


def _zero_rows(x, mask):
    """`x` (N, ...) with the rows of `mask` (N,) set to 0."""
    if mask is None:
        return x
    if _is_torch(x):
        import torch

        mask = torch.as_tensor(mask, device=x.device, dtype=torch.bool)
        return torch.where(mask.reshape(-1, *[1] * (x.ndim - 1)), torch.zeros_like(x), x)
    import numpy as np

    mask = mask.cpu().numpy() if _is_torch(mask) else np.asarray(mask)
    return np.where(mask.astype(bool).reshape(-1, *[1] * (x.ndim - 1)), 0, x).astype(x.dtype)


def _summed_force(env, sensor_names, require_filtered: bool, history: bool):
    """Force on all named sensors' bodies together, world frame, 0 for just-reset envs."""
    total = None
    for name in sensor_names:
        force = contact_force_w(_sensor_data(env, name, require_filtered), history=history)
        total = force if total is None else total + force
    if total is None:
        raise ValueError("no sensor named")
    return _zero_rows(total, just_reset(env, sensor_names))


def contact_force(env, sensor_names=PRESS_SENSORS, require_filtered: bool = False):
    """(N, 3) contact force (N, world frame) the surface puts on the named sensors' bodies at
    the newest physics step. PhysX reports the NORMAL part of a contact here: while the
    fingertips slide this vector stays along the surface normal (measured, t_33d4a51c). The
    friction part is `friction_force`. 0 for just-reset envs."""
    return _summed_force(env, sensor_names, require_filtered, history=False)


def friction_force(env, sensor_names=PRESS_SENSORS):
    """(N, 3) friction force (N, world frame) the filter bodies put on the named sensors'
    bodies at the newest physics step. Needs sensors built with `track_friction_forces=True`
    (`contact_sensor_cfg`); raises otherwise. 0 for just-reset envs."""
    total = None
    for name in sensor_names:
        data = _sensor_data(env, name, require_filtered=True)
        friction = getattr(data, "friction_forces_w", None)
        if friction is None:
            raise ValueError(
                f"sensor {name!r} does not track friction forces: build it with "
                "contact_sensor_cfg(..., track_friction_forces=True)"
            )
        friction = _t(friction).sum(-2).sum(-2)  # (N, B, M, 3)
        total = friction if total is None else total + friction
    if total is None:
        raise ValueError("no sensor named")
    return _zero_rows(total, just_reset(env, sensor_names))


def normal_force_history(
    env,
    surface_normal=SURFACE_NORMAL,
    sensor_names=PRESS_SENSORS,
    require_filtered: bool = False,
):
    """(N, T) normal force (N) at each stored physics step, index 0 = the newest. T is the
    sensors' `history_length` (1 when it is 0). All named sensors need the same T. An env
    that was reset and has not stepped since reads 0 at every index (module docstring)."""
    total = _summed_force(env, sensor_names, require_filtered, history=True)
    normal = _unit(surface_normal, total)
    if normal.ndim == 2:
        normal = normal[:, None, :]
    return (total * normal).sum(-1)


def normal_force(
    env,
    surface_normal=SURFACE_NORMAL,
    sensor_names=PRESS_SENSORS,
    reduce: str = "last",
    require_filtered: bool = False,
):
    """(N,) force (N) the pressed surface puts on the sensor bodies, along `surface_normal`.

    `surface_normal`: the surface's OUTWARD normal in the world frame, (3,) or (N, 3); it is
    normalised here. Positive = the bodies are pushed away from the surface = they press.
    (For a sensor that sits on the surface itself, pass the normal of the body pressing on
    it, i.e. the negated one.) `sensor_names`: the sensors summed; the default is the two
    finger sensors of `SENSOR_LAYOUT`. `reduce`: "last" = the newest physics step; "mean" /
    "min" / "max" = over the sensor's stored history (the physics steps of one env step when
    `history_length = decimation` and `scene.lazy_sensor_update = False`). "min" is what a
    "force stayed above x" check wants, "max" what a spike guard wants.

    Not clamped: a value below zero cannot come from a contact with the surface, so with a
    filtered sensor it does not occur; with an unfiltered one it means another body pushes.
    0 for an env that was reset and has not taken a physics step since (`just_reset`)."""
    history = normal_force_history(env, surface_normal, sensor_names, require_filtered)
    if reduce == "last":
        return history[:, 0]
    if reduce == "mean":
        return history.mean(-1)
    if reduce == "min":
        return history.min(-1).values if _is_torch(history) else history.min(-1)
    if reduce == "max":
        return history.max(-1).values if _is_torch(history) else history.max(-1)
    raise ValueError(f"reduce must be last, mean, min or max (got {reduce!r})")


def normal_force_obs(
    env, surface_normal=SURFACE_NORMAL, sensor_names=PRESS_SENSORS, reduce: str = "last"
):
    """(N, 1): `normal_force` as an Isaac Lab observation / reward-state term."""
    return normal_force(env, surface_normal, sensor_names, reduce)[:, None]


# --------------------------------------------------------------------------- #
# the press force of a task: ONE interface for every press post-condition (DECISIONS D46)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PressForceSource:
    """Where a task's press force comes from. The press post-condition (`postcond` "press",
    `primitive_eval.press_success`) reads `state["normal_force"]`, (N,) newtons along the
    surface's outward normal, and does not know which body carries the load. A task whose
    press goes through a held tool names that tool's sensor here and calls `fill`:

        state = force.HELD_STAMP_FORCE.fill(state, env)     # normal_force + force_source

    Rules: the sensor sits on the body that TOUCHES the surface and is filtered against the
    surface (`require_filtered` is always on), so what the fingers do to the tool is never
    counted; a new source needs a known-load check before a success reads it. The host-side
    twin is `synergy.primitives.SimState.press_force`."""

    name: str
    sensor_names: tuple[str, ...]
    surface_normal: tuple[float, float, float] = SURFACE_NORMAL
    reduce: str = "last"

    def read(self, env):
        """(N,) newtons; 0 for an env reset and not stepped since (`just_reset`)."""
        return normal_force(
            env, self.surface_normal, self.sensor_names, self.reduce, require_filtered=True
        )

    def fill(self, state: dict, env) -> dict:
        """`state` with `normal_force` read from this source and `force_source` = its name."""
        return {**state, "normal_force": self.read(env), "force_source": self.name}


FINGERTIP_FORCE = PressForceSource("fingertips", PRESS_SENSORS)  # press env, wipe (D23)
HELD_STAMP_FORCE = PressForceSource("held_stamp", ("contact_stamp",))  # T7 (stamp_*.py)


# --------------------------------------------------------------------------- #
# sensor configs (Isaac Lab config classes only; imported lazily)
# --------------------------------------------------------------------------- #
def is_multi_body(prim: str) -> bool:
    """A prim expression whose LEAF can match several bodies of one env."""
    return any(c in prim.rsplit("/", 1)[-1] for c in MULTI_BODY_CHARS)


FRICTION_CONTACTS_PER_BODY = 8  # contact patches kept per sensor body when friction is tracked


def contact_sensor_cfg(
    prim: str,
    filters=(),
    history_length: int = 2,
    update_period: float = 0.0,
    track_friction_forces: bool = False,
):
    """`ContactSensorCfg` on `{ENV_REGEX_NS}/<prim>` filtered against `{ENV_REGEX_NS}/<f>`.
    Refuses a filtered multi-body sensor: PhysX filters one sensor body per env only.
    `track_friction_forces` adds `data.friction_forces_w` (per filter body; needs filters):
    the tangential force the wipe's push works against (`friction_force`)."""
    if track_friction_forces and not filters:
        raise ValueError(f"{prim!r}: friction forces are reported per filter body; give filters")
    if filters and is_multi_body(prim):
        raise ValueError(
            f"{prim!r} can match several bodies per env and has filters {tuple(filters)}: "
            "filtered contact reporting is many-to-one. Use one sensor per body"
        )
    from isaaclab.sensors.contact_sensor.contact_sensor_cfg import ContactSensorCfg

    cfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/" + prim,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/" + f for f in filters],
        history_length=history_length,
        update_period=update_period,
    )
    if track_friction_forces:
        cfg.track_friction_forces = True
        cfg.max_contact_data_count_per_prim = FRICTION_CONTACTS_PER_BODY
    return cfg


# --------------------------------------------------------------------------- #
# trace analysis (numpy; traces are (T, N): time, env)
# --------------------------------------------------------------------------- #
def window_stats(trace, window: int) -> dict:
    """Per-env mean / std / min / max over the last `window` samples of a (T, N) trace."""
    import numpy as np

    tail = np.asarray(trace, dtype=np.float64)[-window:]
    return {
        "mean": tail.mean(0),
        "std": tail.std(0),
        "min": tail.min(0),
        "max": tail.max(0),
    }


def first_contact(trace, threshold: float = CONTACT_THRESHOLD):
    """(N,) index of the first sample above `threshold`, -1 where there is none."""
    import numpy as np

    above = np.asarray(trace) > threshold
    return np.where(above.any(0), above.argmax(0), -1)


def settle_index(trace, window: int, rel: float = SETTLE_REL, abs_tol: float = SETTLE_ABS):
    """(N,) first index from which the trace STAYS within max(rel * |final|, abs_tol) of its
    final value (the mean of the last `window` samples); -1 where it is still outside the
    band inside that window (never settled)."""
    import numpy as np

    trace = np.asarray(trace, dtype=np.float64)
    final = trace[-window:].mean(0)
    outside = np.abs(trace - final) > np.maximum(rel * np.abs(final), abs_tol)
    steps = trace.shape[0]
    last_outside = np.where(outside.any(0), steps - 1 - outside[::-1].argmax(0), -1)
    settled = last_outside + 1
    return np.where(settled > steps - window, -1, settled)


def static_result(mean_force, std_force, mass: float, gravity: float, tol: float = STATIC_TOL):
    """One block of the static check. `mean_force` / `std_force`: per-env mean and std over
    the window of the normal force (N)."""
    import numpy as np

    mean_force = np.asarray(mean_force, dtype=np.float64)
    weight = mass * gravity
    rel = mean_force / weight - 1.0
    return {
        "mass_kg": round(float(mass), 6),
        "weight_n": round(float(weight), 6),
        "force_mean_n": round(float(mean_force.mean()), 6),
        "force_min_n": round(float(mean_force.min()), 6),
        "force_max_n": round(float(mean_force.max()), 6),
        "rel_error_mean": round(float(rel.mean()), 6),
        "rel_error_max_abs": round(float(np.abs(rel).max()), 6),
        "std_n_max": round(float(np.asarray(std_force).max()), 6),
        "std_n_mean": round(float(np.asarray(std_force).mean()), 6),
        "within_tol": bool(np.abs(rel).max() <= tol),
    }


def evaluate_check(stats: dict) -> list[str]:
    """Failed criteria of a `force_check.py` run (empty = pass). Keys: device, finite,
    static {name: static_result}, press [{depth_m, envs_in_contact, num_envs, settled_envs}],
    wrong_link_max_n, multi_body_filtered, reset {explicit, auto}."""
    problems = []
    if not str(stats.get("device", "")).startswith("cuda"):
        problems.append(f"env device {stats.get('device')!r} is not a GPU")
    if not stats.get("finite", False):
        problems.append("non-finite force")
    static = stats.get("static") or {}
    ok = sorted(k for k, v in static.items() if v.get("within_tol"))
    if len(ok) < MIN_MASSES:
        got = {k: v.get("rel_error_max_abs") for k, v in sorted(static.items())}
        problems.append(
            f"static: {len(ok)} mass(es) within {STATIC_TOL:.0%} of m*g, need {MIN_MASSES} "
            f"(max |relative error| per block: {got})"
        )
    press = [p for p in stats.get("press") or [] if p.get("mode") == "press"]
    touched = [p for p in press if p.get("envs_in_contact") == p.get("num_envs")]
    if len(touched) < MIN_DEPTHS:
        problems.append(
            f"press: contact in every env at {len(touched)} depth(s), need {MIN_DEPTHS}"
        )
    wrong = stats.get("wrong_link_max_n")
    if wrong is None or wrong > WRONG_LINK_MAX:
        problems.append(f"the sensor on the hand reads {wrong} N: the hand touches the plate")
    if stats.get("multi_body_filtered") is not False:
        problems.append("the multi-body finger sensor reports a force matrix (expected None)")
    problems += reset_problems(stats.get("reset") or {})
    return problems


def reset_problems(reset: dict) -> list[str]:
    """Failed criteria of the reset phase: after `env.reset()` (`explicit`) and after the
    auto-reset inside `env.step()` (`auto`), while pressing, the helper, its history and the
    policy observation read 0 in the reset envs, and the other envs read their sensors."""
    problems = []
    for path in ("explicit", "auto"):
        r = reset.get(path) or {}
        before = r.get("force_before_n_min")
        if before is None or not before >= PRESSING_MIN:
            problems.append(f"reset ({path}): the fingers were not pressing before it ({before} N)")
        for key in ("helper_abs_max_n", "history_abs_max_n", "obs_abs_max_n"):
            v = r.get(key)
            if v is None or not v <= RESET_FORCE_TOL:
                problems.append(
                    f"reset ({path}): {key} = {v} right after the reset, expected 0 "
                    "(the last episode's force)"
                )
    auto = reset.get("auto") or {}
    if auto.get("truncated_matches") is not True:
        problems.append("reset (auto): the envs that timed out are not the ones chosen")
    others = auto.get("others_force_n_min")
    if others is None or not others >= PRESSING_MIN:
        problems.append(f"reset (auto): the envs that were NOT reset read {others} N, not pressing")
    for key in ("others_helper_minus_raw_abs_max_n", "others_obs_minus_helper_abs_max_n"):
        v = auto.get(key)
        if v is None or not v <= RESET_FORCE_TOL:
            problems.append(f"reset (auto): {key} = {v}: an env that was not reset changed")
    return problems
