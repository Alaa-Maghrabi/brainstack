#!/usr/bin/env python3
"""Offline regression test for the Cosmos artifact-saving frame handling.

The GPU smoke costs a model load plus a denoising rollout, so the bug it hit —
`result.frames[0]` against a pipeline whose output field is `video` — is pinned
down here instead, with a stand-in that reproduces `diffusers.utils.BaseOutput`
exactly: an OrderedDict subclass whose integer indexing goes through
`to_tuple()` and which drops `None` fields. That is what made the old expression
silently yield the output object itself rather than raising.

Needs only numpy and pillow, both already in the worldmodels image:

    python worldmodels/test_frame_unwrap.py     # or: pytest worldmodels/
"""

from __future__ import annotations

import os
import sys
import tempfile
from collections import OrderedDict

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from smoke_cosmos import _is_frame, save_png, unwrap_frames  # noqa: E402

N_FRAMES = 17
SIZE = 64


class FakeBaseOutput(OrderedDict):
    """`diffusers.utils.BaseOutput` semantics, minus the torch pytree hooks."""

    def __init__(self, **fields):
        super().__init__()
        for key, value in fields.items():
            if value is not None:
                super().__setitem__(key, value)
                super().__setattr__(key, value)

    def to_tuple(self):
        return tuple(self[k] for k in self.keys())

    def __getitem__(self, k):
        if isinstance(k, str):
            return dict(self.items())[k]
        return self.to_tuple()[k]


def _pil_frames(n=N_FRAMES):
    """Seeded noise, not a flat fill: a flat frame compresses to under the
    `min_bytes` floor the smoke checks its PNG against, so it would prove the
    save worked while being exactly the artifact that floor rejects."""
    return [Image.fromarray(
        np.random.default_rng(i).integers(0, 256, (SIZE, SIZE, 3), dtype=np.uint8))
        for i in range(n)]


def _cosmos3_output(frames):
    """What Cosmos3OmniPipeline returns: `video`, already unbatched, no `frames`."""
    return FakeBaseOutput(video=frames, sound=None, action=None)


def test_old_expression_really_was_broken():
    """Guard the diagnosis: without the fix this shape produces the two reported
    failures, so a green test here can never mean the test lost its teeth."""
    result = _cosmos3_output(_pil_frames())
    old = result.frames[0] if hasattr(result, "frames") else result

    assert len(old) == 1, "the bug reported '1 frames'"
    assert isinstance(old[0], list), "and handed a list to .save()"
    assert list(iter(old)) == ["video"], "and fed the key string to append_data()"


def test_unwraps_cosmos3_output():
    frames = _pil_frames()
    got = unwrap_frames(_cosmos3_output(frames))

    assert len(got) == N_FRAMES
    assert all(_is_frame(f) for f in got)
    assert got[0] is frames[0]


def test_unwraps_the_other_shapes():
    frames = _pil_frames()
    cases = {
        "diffusers video pipelines ([batch][frame] under `frames`)":
            FakeBaseOutput(frames=[frames]),
        "return_dict=False ((video, sound))":
            (frames, None),
        "a bare list of frames":
            frames,
        "np [T, H, W, C]":
            np.stack([np.asarray(f) for f in frames]),
        "np [B, T, H, W, C]":
            np.stack([np.stack([np.asarray(f) for f in frames])]),
    }
    for label, result in cases.items():
        got = unwrap_frames(result)
        assert len(got) == N_FRAMES, label
        assert _is_frame(got[0]), label


def test_saves_a_readable_png_from_every_frame_type():
    pil = _pil_frames(1)[0]
    hwc_float = np.asarray(pil).astype(np.float32) / 255.0        # output_type="np"
    chw_float = hwc_float.transpose(2, 0, 1)                      # output_type="pt" layout

    with tempfile.TemporaryDirectory() as tmp:
        for name, frame in (("pil", pil), ("np", hwc_float), ("chw", chw_float)):
            path = os.path.join(tmp, f"{name}.png")
            save_png(frame, path)
            assert os.path.getsize(path) > 256, name
            with Image.open(path) as reopened:
                reopened.load()
                assert reopened.size == (SIZE, SIZE), name
                assert np.abs(np.asarray(reopened).astype(int)
                              - np.asarray(pil).astype(int)).max() <= 1, name


def test_encodes_to_video_when_a_backend_is_present():
    """The real `export_to_video` contract, exercised for real when imageio is
    installed (it is in the image) and skipped rather than faked when it is not."""
    try:
        import imageio
        import imageio_ffmpeg  # noqa: F401
    except ImportError:
        print("  skip  export: imageio/imageio-ffmpeg not installed here")
        return

    frames = unwrap_frames(_cosmos3_output(_pil_frames()))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "rollout.mp4")
        # What diffusers' export_to_video does with a PIL list, minus the import.
        with imageio.get_writer(path, fps=8) as writer:
            for frame in frames:
                writer.append_data(np.array(frame))
        assert os.path.getsize(path) > 1024


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  FAIL  {fn.__name__}: {type(exc).__name__}: {exc}")
        else:
            print(f"  ok    {fn.__name__}")
    print(f"\nframe unwrap: {failed} failed, {len(tests) - failed} passed")
    sys.exit(1 if failed else 0)
