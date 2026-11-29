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
"""

from __future__ import annotations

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


def normal_force_history(
    env,
    surface_normal=SURFACE_NORMAL,
    sensor_names=PRESS_SENSORS,
    require_filtered: bool = False,
):
    """(N, T) normal force (N) at each stored physics step, index 0 = the newest. T is the
    sensors' `history_length` (1 when it is 0). All named sensors need the same T."""
    total = None
    for name in sensor_names:
        force = contact_force_w(_sensor_data(env, name, require_filtered), history=True)
        total = force if total is None else total + force
    if total is None:
        raise ValueError("no sensor named")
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
    filtered sensor it does not occur; with an unfiltered one it means another body pushes."""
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
# sensor configs (Isaac Lab config classes only; imported lazily)
# --------------------------------------------------------------------------- #
def is_multi_body(prim: str) -> bool:
    """A prim expression whose LEAF can match several bodies of one env."""
    return any(c in prim.rsplit("/", 1)[-1] for c in MULTI_BODY_CHARS)


def contact_sensor_cfg(prim: str, filters=(), history_length: int = 2, update_period: float = 0.0):
    """`ContactSensorCfg` on `{ENV_REGEX_NS}/<prim>` filtered against `{ENV_REGEX_NS}/<f>`.
    Refuses a filtered multi-body sensor: PhysX filters one sensor body per env only."""
    if filters and is_multi_body(prim):
        raise ValueError(
            f"{prim!r} can match several bodies per env and has filters {tuple(filters)}: "
            "filtered contact reporting is many-to-one. Use one sensor per body"
        )
    from isaaclab.sensors.contact_sensor.contact_sensor_cfg import ContactSensorCfg

    return ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/" + prim,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/" + f for f in filters],
        history_length=history_length,
        update_period=update_period,
    )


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
    wrong_link_max_n, multi_body_filtered."""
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
    return problems
