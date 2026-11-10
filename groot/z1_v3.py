#!/usr/bin/env python3
"""Read the Z1 pick-and-place harvest (`z1_sim_pickplace_v0`, LeRobot **v3.0**) through GR00T's episode loader.

The Isaac harvest (isaac/, `make isaac.harvest ARGS="--task pick_place"`) writes
LeRobot v3.0 by hand: one aggregated data parquet, `meta/episodes/*/*.parquet`,
`meta/tasks.parquet`, and — unlike `lerobot/libero` — NO mp4: the camera is a
LeRobot `image` feature, a `{bytes: PNG, path: None}` struct column INSIDE the
data parquet. GR00T's loader reads the v2 layout with one mp4 per episode, so
this module is the Z1 counterpart of `libero_v3.py` and is built on its shared
pieces (`write_view`, `make_base_loader_class`):

1. `ensure_view()` writes the metadata-only view (v2 metadata + the v3 locator
   per episode, `data/` symlinked at the read-only source; no `videos/`).
2. `Z1V3EpisodeLoader` reads the low-dimensional columns by global index (never
   the PNG column with them) and decodes the episode's frames out of the image
   column of the same file.

## The Z1 embodiment (new to GR00T: tag `new_embodiment`)

The Z1 is not one of GR00T N1.7's embodiments, so it trains under upstream's
custom-robot tag `NEW_EMBODIMENT` (projector slot 10) with the modality config
below, registered in-process by `register_modality_config()` — the equivalent
of upstream's `--modality-config-path file.py`. A fine-tuned checkpoint carries
the config and the statistics in its processor, so SERVING needs only
`--embodiment NEW_EMBODIMENT`, no registration.

    video     front              <- observation.images.harvest_camera (256x256, the one harvest camera)
    state     arm (6)            <- observation.state[0:6]   joint1..joint6 positions, rad
              gripper (1)        <- observation.state[6:7]   jointGripper position, rad (0 closed, about -0.9 open)
    action    arm (6)            <- action[0:6]   commanded joint positions, RELATIVE to state.arm
              gripper (1)        <- action[6:7]   commanded jaw position, ABSOLUTE
    language  annotation.human.action.task_description  <- task_index -> the episode's instruction
    horizon   16 steps at 30 fps (0.53 s)

`observation.velocity` and `observation.environment_state` (cube and pad poses —
privileged) are deliberately NOT inputs: a policy must find the cube in the image.

The dataset's action is the expert's commanded ABSOLUTE joint position target
per frame. The arm is trained as upstream trains every joint-space arm: as the
chunk's offset from the current measured joints (`ActionRepresentation.RELATIVE`,
statistics in `meta/relative_stats.json`, written into the view by upstream's
`generate_rel_stats` on first use). The policy converts back before answering,
so a served chunk is absolute joint targets in harvest order — what
isaac/brain_loop.py assumes. The gripper stays absolute, as in upstream's own
arm configs. No sign or scale is changed anywhere: the columns are the harvest's.

Nothing is dropped either: the first ~10 frames of every episode still show the
previous episode's pad fading out (RTX accumulation across the reset, t_f2464b52).
"""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import libero_v3 as v3  # noqa: E402  (the shared v3 view writer + base loader)

# Upstream's tag for a robot outside the pretraining set (EmbodimentTag.NEW_EMBODIMENT).
EMBODIMENT_TAG_NAME = "NEW_EMBODIMENT"
EMBODIMENT_TAG_VALUE = "new_embodiment"

IMAGE_COLUMN = "observation.images.harvest_camera"
VIDEO_KEY = "front"
LANGUAGE_KEY = "annotation.human.action.task_description"
ARM_DOF = 6
STATE_DIM = ACTION_DIM = ARM_DOF + 1
ACTION_HORIZON = 16
VIEW_LINKS = ("data",)

MODALITY_JSON = {
    "state": {
        "arm": {"start": 0, "end": ARM_DOF},
        "gripper": {"start": ARM_DOF, "end": STATE_DIM},
    },
    "action": {
        "arm": {"start": 0, "end": ARM_DOF},
        "gripper": {"start": ARM_DOF, "end": ACTION_DIM},
    },
    "video": {
        VIDEO_KEY: {"original_key": IMAGE_COLUMN},
    },
    "annotation": {
        "human.action.task_description": {"original_key": "task_index"},
    },
}

# Plain data, so the host tests can pin it without gr00t; `modality_config()` turns it
# into upstream's dataclasses. One action config per action key, in key order.
MODALITY_SPEC = {
    "video": {"delta_indices": [0], "modality_keys": [VIDEO_KEY]},
    "state": {"delta_indices": [0], "modality_keys": ["arm", "gripper"]},
    "action": {
        "delta_indices": list(range(ACTION_HORIZON)),
        "modality_keys": ["arm", "gripper"],
        "action_configs": [
            {"rep": "RELATIVE", "type": "NON_EEF", "format": "DEFAULT", "state_key": "arm"},
            {"rep": "ABSOLUTE", "type": "NON_EEF", "format": "DEFAULT", "state_key": None},
        ],
    },
    "language": {"delta_indices": [0], "modality_keys": [LANGUAGE_KEY]},
}


def modality_config() -> dict:
    """MODALITY_SPEC as upstream `ModalityConfig`s (needs gr00t)."""
    from gr00t.data.types import (
        ActionConfig,
        ActionFormat,
        ActionRepresentation,
        ActionType,
        ModalityConfig,
    )

    out = {}
    for modality, spec in MODALITY_SPEC.items():
        action_configs = None
        if "action_configs" in spec:
            action_configs = [
                ActionConfig(rep=ActionRepresentation[c["rep"]], type=ActionType[c["type"]],
                             format=ActionFormat[c["format"]], state_key=c["state_key"])
                for c in spec["action_configs"]
            ]
        out[modality] = ModalityConfig(delta_indices=list(spec["delta_indices"]),
                                       modality_keys=list(spec["modality_keys"]),
                                       action_configs=action_configs)
    return out


def _same_config(a: dict, b: dict) -> bool:
    def flat(cfg):
        return {
            m: (list(c.delta_indices), list(c.modality_keys),
                [(x.rep, x.type, x.format, x.state_key) for x in (c.action_configs or [])])
            for m, c in cfg.items()
        }

    return flat(a) == flat(b)


def register_modality_config() -> dict:
    """Register the Z1 config under `new_embodiment`; safe to call twice, refuses a DIFFERENT one.

    Upstream's `register_modality_config` asserts the tag is free, and both the
    training config and `gr00t.data.stats` read the module-level table, so this
    must run before `get_default_config()` / the dataset factory.
    """
    from gr00t.configs.data import embodiment_configs as ec
    from gr00t.data.embodiment_tags import EmbodimentTag

    config = modality_config()
    existing = ec.MODALITY_CONFIGS.get(EMBODIMENT_TAG_VALUE)
    if existing is not None:
        if not _same_config(existing, config):
            raise RuntimeError(
                f"embodiment tag {EMBODIMENT_TAG_VALUE!r} is already registered with a different modality "
                "config in this process — one custom embodiment per process"
            )
        return existing
    ec.register_modality_config(config, EmbodimentTag.NEW_EMBODIMENT)
    return config


def build_view(source: Path | str, view: Path | str) -> dict:
    """Write the metadata-only view of the Z1 pick-and-place dataset. Returns the marker dict."""
    return v3.write_view(
        source, view,
        modality_json=MODALITY_JSON,
        embodiment=EMBODIMENT_TAG_VALUE,
        state_shape=(STATE_DIM,),
        action_shape=(ACTION_DIM,),
        video_files=False,
        marker_extra={
            "bridge": "z1_v3",
            "image_column": IMAGE_COLUMN,
            "action_representation": {"arm": "relative to state.arm", "gripper": "absolute"},
        },
    )


def ensure_view(source: Path | str, view: Path | str, force: bool = False) -> dict:
    return v3.ensure_view(source, view, force, builder=build_view, links=VIEW_LINKS)


def is_z1_view(view: Path | str) -> bool:
    """True when `view` was written by this module (the marker says so)."""
    import json

    marker = Path(view) / "meta" / v3.VIEW_MARKER
    try:
        return json.loads(marker.read_text()).get("bridge") == "z1_v3"
    except (OSError, ValueError):
        return False


def decode_png(data: bytes) -> np.ndarray:
    """One inline frame -> (H, W, 3) uint8 RGB."""
    from PIL import Image

    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def read_frames(parquet: Path | str, column: str, start: int, count: int, table=None) -> np.ndarray:
    """Decode `count` frames of an image column starting at ROW `start` of the file -> (count, H, W, 3) uint8.

    `table` is the already-read image column (the loader caches it); without it
    the column is read here. The harvest writes ONE row group per file, so there
    is nothing smaller than the whole column to read: about 1.7 GB for the
    210-episode set, once per process.
    """
    import pyarrow.parquet as pq

    if table is None:
        table = pq.read_table(parquet, columns=[column])
    col = table.column(column).slice(start, count)
    if len(col) != count:
        raise ValueError(f"{parquet}: {len(col)} rows of {column!r} at [{start}, {start + count})")
    frames = []
    for chunk in col.chunks:
        for data in chunk.field("bytes").to_pylist():
            if data is None:
                raise ValueError(f"{parquet}: {column!r} has a row without inline bytes "
                                 "(path-only images are not supported)")
            frames.append(decode_png(data))
    return np.stack(frames)


def make_loader_class():
    """The Z1 loader: the shared v3 row reader + frames decoded out of the data parquet's image column."""
    import pyarrow.parquet as pq

    base = v3.make_base_loader_class()

    class Z1V3EpisodeLoader(base):
        """Upstream loader over the Z1 view."""

        # The PNG column stays out of the row read: `generate_rel_stats` walks every
        # episode for state/action only and must not pull 1.7 GB of images to do it.
        ROW_COLUMNS = ["index", "episode_index", "task_index", "observation.state", "action"]

        def _load_metadata(self) -> None:
            super()._load_metadata()
            self._image_cache: tuple[tuple | None, object] = (None, None)

        def _image_table(self, path: Path, column: str):
            key = (path, column)
            if self._image_cache[0] != key:
                self._image_cache = (key, pq.read_table(path, columns=[column]))
            return self._image_cache[1]

        def _load_video_data(self, episode_index: int, indices: np.ndarray) -> dict[str, np.ndarray]:
            video_data: dict[str, np.ndarray] = {}
            if "video" not in self.modality_configs:
                return video_data
            loc = self._v3[episode_index]
            path = self._data_file(episode_index)
            index = self._file_rows(path)["index"].to_numpy()
            rows = np.flatnonzero((index >= loc["from_index"]) & (index < loc["to_index"]))
            expected = loc["to_index"] - loc["from_index"]
            if len(rows) != expected or (expected and rows[-1] - rows[0] + 1 != expected):
                raise ValueError(
                    f"episode {episode_index}: index range [{loc['from_index']}, {loc['to_index']}) is "
                    f"{len(rows)} non-contiguous rows of {path}"
                )
            indices = np.asarray(indices)
            for image_key in self.modality_configs["video"].modality_keys:
                column = self._video_original_key(image_key)
                frames = read_frames(path, column, int(rows[0]), expected, self._image_table(path, column))
                video_data[image_key] = frames[indices]
            return video_data

    return Z1V3EpisodeLoader


def install_loader() -> type:
    """Point upstream's dataset + statistics modules at the Z1 loader."""
    return v3.install_loader(make_loader_class())
