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
