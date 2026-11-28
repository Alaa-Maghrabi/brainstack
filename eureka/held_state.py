"""Shared by transport_state.py and tilt_state.py, below their end markers: NOT sent to the LLM.

The training-time success curve of a held-object primitive is the val scorer's own
post-condition (isaaclab/primitive_eval.py = synergy/primitives.py held / Transport / Tilt,
vectorised), evaluated on the reward's state dict. No tolerance is retyped here.
"""

from __future__ import annotations

import sys
from pathlib import Path

WIDTH_AXIS = 1  # the box's y is across the fingers (isaaclab/primitive_lab.WIDTH_AXIS)


def scorer():
    """isaaclab/primitive_eval.py from the tree (numpy or torch; no Kit needed)."""
    d = str(Path(__file__).resolve().parents[1] / "isaaclab")
    if d not in sys.path:
        sys.path.insert(0, d)
    import primitive_eval

    return primitive_eval


def held(s: dict):
    """(N,) bool: ``primitive_eval.held`` on the reward state dict (positions in one frame)."""
    return scorer().held(
        {
            "obj_pos": s["object_pos"],
            "ee_pos": s["ee_pos"],
            "gripper_width": s["gripper_width"],
            "gripper_closed": s["gripper_closed"],
            "object_width": s["object_size"][:, WIDTH_AXIS],
        }
    )
