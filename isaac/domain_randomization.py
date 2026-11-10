#!/usr/bin/env python3
"""Domain randomization for the Z1 harvest — seeded, and Isaac-free on purpose.

Sampling lives here rather than in the scene so the axes can be tested without a
GPU: `test_harvest_offline.py` draws several episodes' worth and asserts they
actually differ, which is the acceptance criterion ("varies demonstrably across
>= 3 runs"). Every value is written into the run's `domain_randomization.jsonl`
sidecar and printed, so a harvest can be audited after the fact instead of taken
on trust.

Seeding is per-episode and derived from one run seed, so a whole batch is
reproducible from a single number while no two episodes are alike.

The same module defines the two EVAL splits (`sample_eval`): `id` inside the
training ranges, `shift` outside them in lighting, friction and cube placement,
both seeded from a namespace no harvest seed can reach. See "eval splits" below.

**The run seed defaults to OS entropy, not to 0.** It used to default to 0, which
made every run of the documented command byte-identical — the randomization
varied across *episodes* and not at all across *runs*, which is not what domain
randomization is for (found by cc-tester in `t_6be1ad38`). The seed actually used
is printed on every run, so setting `Z1_HARVEST_SEED` to it replays that harvest
exactly. Reproducibility is thus something you ask for, rather than something you
get by accident and mistake for variety.
"""

from __future__ import annotations

import os
import secrets

import numpy as np

import push_task

SEED_ENV = "Z1_HARVEST_SEED"

# Each axis is (low, high), sampled uniformly. Chosen to be visibly different
# run to run without making the scene unphysical.
LIGHT_INTENSITY_LUX = (300.0, 3000.0)   # distant light; ~10x range
TABLE_FRICTION = (0.2, 1.1)             # static == dynamic here, PhysX material
CUBE_MASS_KG = (0.02, 0.20)
CUBE_SIZE_M = (0.04, 0.07)
# Spawn region on the table, in the Z1's base frame. Kept inside the arm's
# ~0.7 m reach so a scripted sweep can plausibly interact with the cubes.
CUBE_X_M = (0.25, 0.50)
CUBE_Y_M = (-0.20, 0.20)
# The goal for cube_0 (push task only) is the 5th axis: `push_task.GOAL_DX_M`
# along +x from the spawn, capped inside the reach. See `sample(task=...)`.
# `pick_place` adds its own axes on top (instruction variant, pad position,
# graspable cube size): `pick_place_task.randomize`.
TASKS = ("push", "sweep", "pick_place")

# ---------------------------------------------------------------- eval splits
# `make isaac.eval` scores a policy on two splits. `id` draws every axis from
# the training ranges above. `shift` draws lighting, friction and cube placement
# from the bands below, each of which lies OUTSIDE the matching training range
# (it may touch its bound, never overlap it); size, mass, colour, yaw and the
# goal offset keep their training ranges, so the shift is in those three axes
# and nothing else. An axis is a tuple of (low, high) bands, sampled uniformly
# over their union.
#
# The placement bands are the near, lateral corners of the table: closer in x
# and wider in y than any harvested cube. Farther or wider than this and
# `push_task.sample_goal` cannot keep both its 0.10 m push and its 0.62 m reach
# cap, so the split would test an unreachable goal instead of a new placement
# (`test_shift_split_stays_a_solvable_push` pins that).
EVAL_SPLITS = ("id", "shift")
TRAIN_RANGES = {
    "light_intensity_lux": (LIGHT_INTENSITY_LUX,),
    "table_friction": (TABLE_FRICTION,),
    "cube_x_m": (CUBE_X_M,),
    "cube_y_m": (CUBE_Y_M,),
}
SHIFT_RANGES = {
    "light_intensity_lux": ((150.0, 300.0), (3000.0, 6000.0)),   # dimmer / brighter
    "table_friction": ((0.10, 0.20), (1.1, 1.5)),                # slicker / grippier
    "cube_x_m": ((0.20, 0.25),),                                 # nearer the base
    "cube_y_m": ((-0.30, -0.20), (0.20, 0.30)),                  # wider, both sides
}
SPLIT_RANGES = {"id": TRAIN_RANGES, "shift": SHIFT_RANGES}

# Eval seeds live in their own namespace, disjoint from every harvest seed:
#
#   harvest run seed      in [0, 2**32)   entropy is `secrets.randbits(32)`, and
#                                          `resolve_run_seed` refuses an explicit
#                                          seed at or above EVAL_SEED_BASE
#   eval run seed         = EVAL_SEED_BASE + index, index in [0, 2**32)
#   harvest episode seed  in [0, 2**32)   one uint32 word of a SeedSequence
#   eval episode seed     = EVAL_SEED_BASE + that word  -> [2**32, 2**33)
#
# So no eval run seed equals a harvest run seed and no eval episode's generator
# is seeded with the integer a harvest episode's was — by range, not by luck.
# (A negative harvest seed cannot exist either: SeedSequence rejects it.)
EVAL_SEED_ENV = "Z1_EVAL_SEED"
EVAL_SEED_BASE = 1 << 32
EVAL_SEED_SPAN = 1 << 32
# Unlike the harvest, an eval defaults to a FIXED index: two policies are only
# comparable when they are scored on the same scenes, so the documented command
# must replay them. Vary `Z1_EVAL_SEED` to draw another set.
DEFAULT_EVAL_SEED_INDEX = 0


def resolve_run_seed(environ: dict | None = None) -> tuple[int, str]:
    """`(seed, source)` for one harvest run.

    An explicit `Z1_HARVEST_SEED` always wins — that is how a run is replayed.
    With nothing set, the seed comes from OS entropy so two runs of the same
    documented command really do randomize differently.

    Lives here rather than in `z1_harvest.py` so it can be tested without Isaac:
    that module constructs a `SimulationApp` at import time.
    """
    environ = os.environ if environ is None else environ
    raw = (environ.get(SEED_ENV) or "").strip()
    if raw:
        try:
            seed = int(raw)
        except ValueError as exc:
            # Silently falling back to entropy here would turn a typo into an
            # unreproducible run that still claims to be seeded.
            raise ValueError(f"{SEED_ENV}={raw!r} is not an integer") from exc
        if seed >= EVAL_SEED_BASE:
            # What makes "eval scenes were never harvested" a fact about the
            # code rather than a convention about which numbers people type.
            raise ValueError(
                f"{SEED_ENV}={seed} is in the eval seed namespace "
                f"(>= {EVAL_SEED_BASE}, reserved for `make isaac.eval`); "
                f"use a harvest seed below {EVAL_SEED_BASE}")
        return seed, "env"
    return secrets.randbits(32), "entropy"


def episode_seed(run_seed: int, episode_index: int) -> int:
    """A distinct, reproducible seed per episode of a run."""
    return int(np.random.SeedSequence([run_seed, episode_index]).generate_state(1)[0])


def is_eval_seed(seed: int) -> bool:
    """True for a run seed in the eval namespace (never a harvest seed)."""
    return EVAL_SEED_BASE <= int(seed) < EVAL_SEED_BASE + EVAL_SEED_SPAN


def eval_run_seed(index: int = DEFAULT_EVAL_SEED_INDEX) -> int:
    """The eval run seed for a small human-typed `index` (0, 1, 2, ...)."""
    index = int(index)
    if not 0 <= index < EVAL_SEED_SPAN:
        raise ValueError(f"eval seed index {index} is outside [0, {EVAL_SEED_SPAN})")
    return EVAL_SEED_BASE + index


def resolve_eval_seed(environ: dict | None = None) -> tuple[int, str]:
    """`(run seed, source)` for one eval run; `Z1_EVAL_SEED` is the INDEX.

    The returned seed is always in the eval namespace, whatever was typed —
    `Z1_EVAL_SEED=1` and `Z1_HARVEST_SEED=1` are different scenes.
    """
    environ = os.environ if environ is None else environ
    raw = (environ.get(EVAL_SEED_ENV) or "").strip()
    if not raw:
        return eval_run_seed(), "default"
    try:
        index = int(raw)
    except ValueError as exc:
        raise ValueError(f"{EVAL_SEED_ENV}={raw!r} is not an integer") from exc
    return eval_run_seed(index), "env"


def eval_episode_seed(run_seed: int, episode_index: int) -> int:
    """Per-episode seed of an eval run: in [2**32, 2**33), where no harvest
    episode seed (one uint32) can be."""
    if not is_eval_seed(run_seed):
        raise ValueError(
            f"run seed {run_seed} is not an eval seed; build one with "
            f"eval_run_seed(index) (>= {EVAL_SEED_BASE})")
    return EVAL_SEED_BASE + episode_seed(run_seed, episode_index)


def sample(run_seed: int, episode_index: int, n_cubes: int = 2, task: str = "sweep") -> dict:
    """Draw one episode's randomization. Pure data — the scene applies it.

    `task="push"` adds the goal axis (`goal`, see `push_task.sample_goal`) and
    keeps cube_1 out of cube_0's push corridor. Both are drawn AFTER every
    sweep value from the same generator, so the light, friction and cube draws
    — and therefore a sweep harvest — are identical for a given seed whatever
    the task; `task="sweep"` returns exactly the dict it always did.
    """
    return _draw(episode_seed(run_seed, episode_index), run_seed, episode_index,
                 n_cubes, task, TRAIN_RANGES)


def sample_eval(split: str, run_seed: int, episode_index: int, n_cubes: int = 2,
                task: str = "push") -> dict:
    """One EVAL episode's randomization: `sample`'s dict plus `split`.

    `run_seed` must come from `eval_run_seed` / `resolve_eval_seed`; a harvest
    seed is refused. Both splits consume the generator identically (one draw
    per axis), so for one `(run_seed, episode_index)` the `id` and `shift`
    episodes share cube size, mass, colour and yaw — a paired comparison. The
    goal offset is the same draw scaled into whatever the reach cap leaves at
    that placement, so it can differ.
    """
    if split not in EVAL_SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {EVAL_SPLITS}")
    out = _draw(eval_episode_seed(run_seed, episode_index), run_seed, episode_index,
                n_cubes, task, SPLIT_RANGES[split])
    out["split"] = split
    return out


def _draw(seed: int, run_seed: int, episode_index: int, n_cubes: int, task: str,
          ranges: dict) -> dict:
    """The one sampling routine behind `sample` and `sample_eval`. With
    TRAIN_RANGES it makes exactly the draws the harvest always made."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; expected one of {TASKS}")
    rng = np.random.default_rng(seed)

    def uniform(bounds):
        return float(rng.uniform(*bounds))

    def banded(axis):
        # One generator draw whatever the band count: a point on the bands
        # laid end to end. A single band is plain `rng.uniform(low, high)`.
        bands = ranges[axis]
        if len(bands) == 1:
            return uniform(bands[0])
        u = float(rng.uniform(0.0, sum(hi - lo for lo, hi in bands)))
        for lo, hi in bands[:-1]:
            if u < hi - lo:
                return lo + u
            u -= hi - lo
        lo, hi = bands[-1]
        return min(lo + u, hi)

    cubes = []
    for i in range(n_cubes):
        cubes.append({
            "name": f"cube_{i}",
            "position_xy_m": [banded("cube_x_m"), banded("cube_y_m")],
            "yaw_rad": float(rng.uniform(-np.pi, np.pi)),
            "size_m": uniform(CUBE_SIZE_M),
            "mass_kg": uniform(CUBE_MASS_KG),
            "rgb": [float(c) for c in rng.uniform(0.1, 1.0, size=3)],
        })

    out = {
        "episode_index": episode_index,
        "run_seed": int(run_seed),
        "episode_seed": seed,
        "light_intensity_lux": banded("light_intensity_lux"),
        "table_friction": banded("table_friction"),
        "cubes": cubes,
    }
    if task == "push":
        out["task"] = "push"
        out["goal"] = push_task.sample_goal(rng, cubes[0]["position_xy_m"], cubes[0]["size_m"])
        for other in cubes[1:]:
            _clear_push_corridor(cubes[0], other, out["goal"])
    elif task == "pick_place":
        # Imported here: pick_place_task reads this module's size range.
        import pick_place_task

        out["task"] = "pick_place"
        out.update(pick_place_task.randomize(rng, cubes))
    return out


def _clear_push_corridor(pushed: dict, other: dict, goal: dict) -> None:
    """Move `other` sideways if it sits where the arm hovers, descends or
    pushes `pushed` — a collision there would make the expert's episode a
    two-cube shove rather than the task. Deterministic, and logged in the cube
    record (`moved_for_push_m`) so the sidecar says what was changed."""
    x0, y0 = pushed["position_xy_m"]
    x1, y1 = other["position_xy_m"]
    reach = (pushed["size_m"] + other["size_m"]) / 2.0 + push_task.CORRIDOR_HALF_WIDTH_M
    x_lo = x0 - pushed["size_m"] - push_task.CORRIDOR_BEHIND_M
    x_hi = goal["position_m"][0] + pushed["size_m"] + 0.03
    if x_lo <= x1 <= x_hi and abs(y1 - y0) < reach:
        side = -1.0 if y0 >= 0.0 else 1.0
        new_y = y0 + side * (reach + 0.02)
        other["moved_for_push_m"] = [0.0, float(new_y - y1)]
        other["position_xy_m"] = [float(x1), float(new_y)]


def spawn_pose(cube: dict) -> tuple[np.ndarray, np.ndarray]:
    """`(position, orientation)` of one sampled cube at rest on the table.

    Position is `[x, y, size/2]` (resting on z=0), orientation a scalar-first
    `(w, x, y, z)` quaternion for a pure yaw. Used both when the cube prims are
    first authored and when each later episode moves them in place, so the two
    paths cannot drift apart.
    """
    x, y = cube["position_xy_m"]
    yaw = float(cube["yaw_rad"])
    position = np.array([x, y, cube["size_m"] / 2.0], dtype=np.float64)
    orientation = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)], dtype=np.float64)
    return position, orientation


def summarize(dr: dict) -> str:
    """One line for the run log — the values, not just that they were drawn."""
    cubes = " ".join(
        f"{c['name']}@({c['position_xy_m'][0]:.3f},{c['position_xy_m'][1]:.3f})"
        f"/{c['size_m'] * 100:.1f}cm/{c['mass_kg'] * 1000:.0f}g"
        for c in dr["cubes"]
    )
    line = (f"DR ep{dr['episode_index']:03d} seed={dr['episode_seed']} "
            f"light={dr['light_intensity_lux']:.1f}lux "
            f"friction={dr['table_friction']:.3f} {cubes}")
    if "goal" in dr:
        gx, gy, _ = dr["goal"]["position_m"]
        if "dx_m" in dr["goal"]:
            line += f" goal@({gx:.3f},{gy:.3f})/+{dr['goal']['dx_m'] * 100:.1f}cm"
        else:  # pick_place: the pad, and which instruction variant was drawn
            line += f" pad@({gx:.3f},{gy:.3f}) variant={dr['variant']}"
    if "split" in dr:
        line += f" split={dr['split']}"
    return line
