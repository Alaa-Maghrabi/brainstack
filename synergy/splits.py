"""The six splits (PLAN.md §4.9), assigned from seeds, never mixed.

SEEDS. Each split owns a disjoint block of episode seeds::

    train         [0,         1_000_000)
    val           [1_000_000, 2_000_000)     model selection
    calib         [2_000_000, 3_000_000)     conformal calibration only
    test_id       [3_000_000, 4_000_000)
    test_shift    [4_000_000, 5_000_000)     held-out object instances / physical params
    test_compound [5_000_000, 6_000_000)     held-out co-active primitive pairs

so ``split_of(seed)`` is a pure function of the seed: an episode cannot be drawn for
one split and filed under another, and two splits never share a seed (therefore never
share a start state or a DR draw, which are functions of the seed).

DR. ``test_shift`` draws from a domain-randomisation partition DISJOINT from the
one every other split draws from (object instance, mass, friction). Phase 0 is
privileged state, so lighting / textures / camera pose are reserved names in the
draw (recorded as ``None``) until cameras arrive.

HELD-OUT PAIRS. ``test_compound`` is defined by primitive PAIRS that are never
co-active in any non-test split (§6.1). Which pairs is Alaa's call in
PREREGISTRATION.md; this module only enforces the rule for whatever set
``compound_split.json`` lists (``approved: false`` until then):

* an episode of ``train`` / ``val`` / ``calib`` / ``test_id`` / ``test_shift`` that
  co-activates a held-out pair at ANY step raises :class:`SplitLeakError`;
* a ``test_compound`` episode that co-activates NO held-out pair raises too.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

SPLITS: tuple[str, ...] = ("train", "val", "calib", "test_id", "test_shift", "test_compound")
TEST_SPLITS = frozenset({"test_id", "test_shift", "test_compound"})
NON_TEST_SPLITS = frozenset(SPLITS) - TEST_SPLITS
SEED_BLOCK = 1_000_000

COMPOUND_SPLIT_FILE = Path(__file__).with_name("compound_split.json")


class SplitLeakError(ValueError):
    """An episode would break the never-mixed / held-out-pair rule."""


def seed_for(split: str, k: int) -> int:
    """The k-th episode seed of ``split``."""
    if split not in SPLITS:
        raise KeyError(f"unknown split {split!r}; one of {SPLITS}")
    if not 0 <= k < SEED_BLOCK:
        raise ValueError(f"episode number {k} outside [0, {SEED_BLOCK})")
    return SPLITS.index(split) * SEED_BLOCK + int(k)


def split_of(seed: int) -> str:
    seed = int(seed)
    if not 0 <= seed < len(SPLITS) * SEED_BLOCK:
        raise ValueError(f"seed {seed} belongs to no split (valid: [0, {len(SPLITS) * SEED_BLOCK}))")
    return SPLITS[seed // SEED_BLOCK]


def check_generation_allowed(split: str, prereg_version: str) -> None:
    """PLAN.md §3 rule 3 / DECISIONS.md D11: no data at all on a test split before
    PREREGISTRATION.md is approved and committed — not even scripted-expert samples.
    A real-simulator run on ``test_*`` needs an approved prereg version; until then the
    test-split code paths are exercised offline on the fake only (which never calls this)."""
    if split not in SPLITS:
        raise KeyError(f"unknown split {split!r}; one of {SPLITS}")
    if split in TEST_SPLITS and (not prereg_version or prereg_version == "none"
                                 or "draft" in prereg_version.lower()):
        raise SplitLeakError(f"refusing to generate {split}: PREREGISTRATION.md is not approved "
                             f"(prereg={prereg_version!r}; PLAN.md §3 rule 3, DECISIONS.md D11)")


def check_seed(split: str, seed: int) -> None:
    if split_of(seed) != split:
        raise SplitLeakError(f"seed {seed} belongs to {split_of(seed)!r}, not {split!r}")


# --------------------------------------------------------------------------- #
# Domain randomisation partitions (Franka cube scene, Phase 0).
# Object instances are the stock DexCube at different uniform scales (the Franka
# opening is 8 cm; DexCube is 6 cm at scale 1.0). ID and SHIFT sets are disjoint;
# so are the mass and friction intervals. Changing these is a W1 decision logged
# in DECISIONS.md, and test_shift's contents go into PREREGISTRATION.md.
# --------------------------------------------------------------------------- #
DR_ID = {
    "object_scale": (0.75, 0.80),       # instance set (discrete)
    "object_mass": (0.08, 0.20),        # kg, uniform
    "object_friction": (0.8, 1.2),      # static = dynamic, uniform
}
DR_SHIFT = {
    "object_scale": (0.70, 0.85),
    "object_mass": (0.25, 0.35),
    "object_friction": (0.45, 0.65),
}
RESERVED_VISUAL = ("light_intensity", "texture_id", "camera_pose_offset")


def dr_partition(split: str) -> dict:
    return DR_SHIFT if split == "test_shift" else DR_ID


def rng_for(seed: int, stream: str) -> np.random.Generator:
    """An independent, reproducible stream per (seed, purpose): start state, DR,
    plan parameters and failure timing never share draws, so adding a draw to one
    does not shift the others."""
    h = hashlib.sha256(f"{int(seed)}:{stream}".encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def sample_dr(split: str, seed: int, instance_index: int | None = None) -> dict:
    """The DR draw of one episode. ``instance_index`` pins the object instance (the
    Isaac runner builds one scene per instance; the draw records which). A sharded
    dataset passes ``instance_index_for(split, seed)``; without an index the instance
    is the first draw of the "dr" stream (sample code and tests only: it is not
    balanced, and mass / friction then come from later draws than with an index)."""
    check_seed(split, seed)
    part = dr_partition(split)
    rng = rng_for(seed, "dr")
    scales = part["object_scale"]
    idx = int(rng.integers(len(scales))) if instance_index is None else int(instance_index)
    if not 0 <= idx < len(scales):
        raise ValueError(f"instance_index {idx} outside the {split} instance set {scales}")
    out = {
        "partition": "shift" if part is DR_SHIFT else "id",
        "object_instance": f"dex_cube@{scales[idx]:.2f}",
        "object_scale": float(scales[idx]),
        "object_mass": float(rng.uniform(*part["object_mass"])),
        "object_friction": float(rng.uniform(*part["object_friction"])),
    }
    out.update({k: None for k in RESERVED_VISUAL})
    return out


# Which object instance an episode gets when a dataset mixes them (dataset_manifest).
# Seeds are taken in blocks of n = number of instances of the partition, by episode
# number (block = k // n); inside a block every instance appears exactly once, in an
# order drawn from the block's first seed (stream "instance"). So the instance is a
# function of the seed alone (same rule for every split, test_id and test_shift
# included), it does not look at the family or the failure, and any run of whole
# blocks holds every instance equally often.
INSTANCE_RULE = "balanced-blocks-v1"


def instance_index_for(split: str, seed: int) -> int:
    """The object instance (index into the split's DR partition) of ``seed`` under
    ``INSTANCE_RULE``."""
    check_seed(split, seed)
    n = len(dr_partition(split)["object_scale"])
    pos = (int(seed) % SEED_BLOCK) % n
    order = rng_for(int(seed) - pos, "instance").permutation(n)
    return int(order[pos])


def in_partition(dr: dict, part: dict) -> bool:
    return (dr["object_scale"] in part["object_scale"]
            and part["object_mass"][0] <= dr["object_mass"] <= part["object_mass"][1]
            and part["object_friction"][0] <= dr["object_friction"] <= part["object_friction"][1])


# --------------------------------------------------------------------------- #
# Held-out pairs.
# --------------------------------------------------------------------------- #
def load_compound_split(path: str | Path | None = None) -> dict:
    data = json.loads(Path(path or COMPOUND_SPLIT_FILE).read_text())
    pairs = [tuple(sorted(p)) for p in data["held_out_pairs"]]
    if any(len(p) != 2 or p[0] == p[1] for p in pairs):
        raise ValueError(f"held_out_pairs must be pairs of two distinct primitives, got {pairs}")
    return {**data, "held_out_pairs": frozenset(pairs)}


def coactive_pairs(active_sets) -> set[tuple[str, str]]:
    """Every unordered pair of primitives active at the same step, over an episode."""
    pairs: set[tuple[str, str]] = set()
    for active in active_sets:
        for a, b in itertools.combinations(sorted(set(active)), 2):
            pairs.add((a, b))
    return pairs


def check_episode_split(split: str, active_sets, held_out_pairs) -> set[tuple[str, str]]:
    """Enforce the held-out-pair rule; returns the held-out pairs the episode uses."""
    if split not in SPLITS:
        raise KeyError(f"unknown split {split!r}")
    used = coactive_pairs(active_sets) & set(held_out_pairs)
    if split != "test_compound" and used:
        raise SplitLeakError(f"{split} episode co-activates held-out pair(s) {sorted(used)}: "
                             "they may appear only in test_compound")
    if split == "test_compound" and not used:
        raise SplitLeakError("test_compound episode co-activates no held-out pair")
    return used
