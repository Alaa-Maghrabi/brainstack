"""Frame checks for the Z1 harvest — pure numpy, no Isaac/Kit import.

Kept out of `z1_harvest.py` because that module builds a `SimulationApp` at
import time, so nothing that has to run without a GPU (the offline suite) may
import it.
"""

from __future__ import annotations

import numpy as np


def _blank(rgb) -> bool:
    """True if the annotator gave back nothing, or a single flat colour.

    An all-black 512x512x4 buffer is not None and its `.size` is not 0, so the
    old emptiness test passed it straight through to disk. A frame with one
    distinct pixel value carries no scene either way, so treat both as "not
    rendered yet".
    """
    if rgb is None or getattr(rgb, "size", 0) == 0:
        return True
    array = np.asarray(rgb)
    return bool(array.min() == array.max())


is_blank = _blank


def parse_res(text: str) -> tuple[int, int]:
    """`"WxH"` (or `"N"` for a square) -> `(width, height)`, both > 0."""
    parts = [p.strip() for p in str(text).lower().split("x")]
    if len(parts) == 1:
        parts = parts * 2
    if len(parts) != 2 or not all(p.isdigit() and int(p) > 0 for p in parts):
        raise ValueError(f"resolution must be WxH with positive integers, got {text!r}")
    return int(parts[0]), int(parts[1])


def to_rgb_uint8(rgb) -> np.ndarray:
    """Annotator output -> `(H, W, 3)` uint8. Accepts numpy, a torch tensor on
    any device, RGBA, or float in [0, 1]."""
    if hasattr(rgb, "detach"):
        rgb = rgb.detach().cpu().numpy()
    array = np.asarray(rgb)
    if array.ndim != 3 or array.shape[-1] not in (3, 4):
        raise ValueError(f"expected an (H, W, 3|4) frame, got {array.shape}")
    if array.dtype != np.uint8:
        array = (np.clip(array, 0.0, 1.0) * 255).astype(np.uint8)
    return np.ascontiguousarray(array[..., :3])


def resize_rgb(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """`(H, W, 3)` uint8 -> `(height, width, 3)` uint8; a no-op at the same size.
    Area-averaging (PIL BOX) when shrinking, so a 512 frame keeps its detail at 256."""
    if frame.shape[0] == height and frame.shape[1] == width:
        return frame
    from PIL import Image

    shrinking = width <= frame.shape[1] and height <= frame.shape[0]
    method = Image.Resampling.BOX if shrinking else Image.Resampling.BILINEAR
    return np.asarray(Image.fromarray(frame).resize((width, height), method), dtype=np.uint8)


class FrameStream:
    """Collects one camera frame per recorded step for an episode.

    The camera was proven to render by the run's probe, but a single readback
    can still come back empty or flat mid-episode. Such a step repeats the last
    good frame (counted in `repeated`) instead of writing a black one; only an
    episode with NO good frame at all is an error, because then there is
    nothing honest to repeat.
    """

    def __init__(self, frames: int, width: int, height: int, fallback: np.ndarray | None = None):
        self.width, self.height = int(width), int(height)
        self.pixels = np.empty((frames, self.height, self.width, 3), dtype=np.uint8)
        # `fallback` (the episode's rest-pose frame) stands in for leading bad
        # steps; without one they take the first good frame that follows.
        self.last = None if fallback is None else resize_rgb(to_rgb_uint8(fallback),
                                                             self.width, self.height)
        self.pending: list[int] = []
        self.repeated = 0

    def add(self, i: int, rgb) -> None:
        try:
            good = None if _blank(rgb) else resize_rgb(to_rgb_uint8(rgb), self.width, self.height)
        except ValueError:
            good = None
        if good is None:
            self.repeated += 1
            if self.last is not None:
                self.pixels[i] = self.last
            else:
                self.pending.append(i)
            return
        self.last = good
        self.pixels[i] = good
        for j in self.pending:
            self.pixels[j] = good
        self.pending.clear()

    def result(self) -> np.ndarray:
        if self.pending:
            raise RuntimeError("the camera returned no usable frame for the whole episode")
        return self.pixels
