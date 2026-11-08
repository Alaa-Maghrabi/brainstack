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
            return int(raw), "env"
        except ValueError as exc:
            # Silently falling back to entropy here would turn a typo into an
            # unreproducible run that still claims to be seeded.
            raise ValueError(f"{SEED_ENV}={raw!r} is not an integer") from exc
    return secrets.randbits(32), "entropy"


def episode_seed(run_seed: int, episode_index: int) -> int:
    """A distinct, reproducible seed per episode of a run."""
    return int(np.random.SeedSequence([run_seed, episode_index]).generate_state(1)[0])


def sample(run_seed: int, episode_index: int, n_cubes: int = 2) -> dict:
    """Draw one episode's randomization. Pure data — the scene applies it."""
    seed = episode_seed(run_seed, episode_index)
    rng = np.random.default_rng(seed)

    def uniform(bounds):
        return float(rng.uniform(*bounds))

    cubes = []
    for i in range(n_cubes):
        cubes.append({
            "name": f"cube_{i}",
            "position_xy_m": [uniform(CUBE_X_M), uniform(CUBE_Y_M)],
            "yaw_rad": float(rng.uniform(-np.pi, np.pi)),
            "size_m": uniform(CUBE_SIZE_M),
            "mass_kg": uniform(CUBE_MASS_KG),
            "rgb": [float(c) for c in rng.uniform(0.1, 1.0, size=3)],
        })

    return {
        "episode_index": episode_index,
        "run_seed": int(run_seed),
        "episode_seed": seed,
        "light_intensity_lux": uniform(LIGHT_INTENSITY_LUX),
        "table_friction": uniform(TABLE_FRICTION),
        "cubes": cubes,
    }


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
    return (f"DR ep{dr['episode_index']:03d} seed={dr['episode_seed']} "
            f"light={dr['light_intensity_lux']:.1f}lux "
            f"friction={dr['table_friction']:.3f} {cubes}")
