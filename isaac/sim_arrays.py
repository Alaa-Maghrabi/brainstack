"""Physics-device plumbing for the Isaac scripts — no Isaac/Kit/torch import.

With PhysX GPU dynamics (`World(backend="torch", device="cuda:0")`) every
`isaacsim.core.api` getter (`get_joint_positions`, `get_world_pose`, ...) returns
a CUDA `torch.Tensor`, and `np.asarray(cuda_tensor)` raises. The LeRobot writer
wants float32 numpy, so everything read back from the sim goes through
`as_float32`. Duck-typed on purpose so the offline suite can test it without torch.
"""

from __future__ import annotations

import numpy as np

DEFAULT_DEVICE = "cuda:0"


def physics_backend(device: str) -> tuple[str, str]:
    """(backend, device) for `World(...)`.

    A CUDA device means the GPU pipeline (GPU broadphase + GPU dynamics, set by
    `PhysicsContext` when the device is cuda), whose tensors are torch; `cpu`
    keeps the numpy backend the harvest used before GPU dynamics.
    """
    device = (device or DEFAULT_DEVICE).strip().lower()
    if device == "cpu":
        return "numpy", "cpu"
    if device == "cuda":
        device = DEFAULT_DEVICE
    if not device.startswith("cuda:"):
        raise ValueError(f"physics device must be 'cpu' or 'cuda[:N]', got {device!r}")
    return "torch", device


def as_float32(value) -> np.ndarray:
    """A float32 numpy copy of a numpy array, list, torch tensor (any device) or warp array."""
    if hasattr(value, "detach"):          # torch.Tensor, possibly on CUDA
        value = value.detach().cpu().numpy()
    elif hasattr(value, "numpy") and not isinstance(value, np.ndarray):  # warp.array
        value = value.numpy()
    return np.asarray(value, dtype=np.float32)
