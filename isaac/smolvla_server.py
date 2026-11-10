#!/usr/bin/env python3
"""Serve a LeRobot checkpoint (SmolVLA) to the Z1 eval — runs in the LEROBOT image.

`make isaac.eval ARGS="--policy <checkpoint>"` starts this beside the Isaac
container: the Isaac image is Kit's python 3.12 and cannot import lerobot, so
the policy lives here and answers one `act` per frame over `policy_wire`
(loopback TCP, stdlib framing — see that module).

The checkpoint is loaded through LeRobot's own policy API, the calls
`lerobot_eval` makes: `PreTrainedConfig.from_pretrained` -> `get_policy_class`
-> `<Policy>.from_pretrained` -> `make_pre_post_processors`, then per frame
`preprocessor -> policy.select_action -> postprocessor`. torch and lerobot are
imported inside `load_lerobot_policy`, never at module level: the offline suite
drives this server with a stub policy and needs neither.

The observation arrives in the harvest's keys (`observation.state`,
`observation.environment_state`, `observation.images.harvest_camera` as
(H, W, 3) uint8, `observation.velocity` with the gripper) plus the task text;
the reply is `action` (A,) float32 — commanded joint positions, the dataset's
`action`. Only the keys the checkpoint's `input_features` name are passed on.

    python smolvla_server.py --policy /checkpoints/.../pretrained_model [--port 8606]
                             [--host 127.0.0.1] [--policy-device cuda]
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import policy_wire  # noqa: E402

IMAGE_PREFIX = "observation.images."
STATE_KEY = "observation.state"


class LoadedPolicy:
    """What the handler needs from a policy, whatever built it."""

    def __init__(self, info: dict, act, reset) -> None:
        self.info, self.act, self.reset = info, act, reset


def describe_features(policy_type: str, checkpoint: str, input_shapes: dict,
                      action_shape, device: str) -> dict:
    """The `info` reply. `state_dim` is what the eval reads to pick the scene:
    12 = the 6-DoF arm, 7 = the arm with the gripper."""
    state = input_shapes.get(STATE_KEY)
    return {
        "policy_type": policy_type,
        "checkpoint": checkpoint,
        "device": device,
        "input_features": {k: list(v) for k, v in input_shapes.items()},
        "image_keys": sorted(k for k in input_shapes if k.startswith(IMAGE_PREFIX)),
        "state_dim": int(state[0]) if state else None,
        "action_dim": int(action_shape[0]) if action_shape else None,
    }


def select_inputs(observation: dict, input_shapes: dict) -> dict:
    """The observation arrays the checkpoint was trained on, checked by name and
    shape — a missing camera or a 7-vs-12 state is a wiring error to report,
    not something to pad around. Image shapes are (C, H, W) in the config and
    (H, W, C) on the wire."""
    out = {}
    for key, shape in input_shapes.items():
        if key not in observation:
            raise KeyError(f"the checkpoint expects {key!r}; the eval sent {sorted(observation)}")
        array = np.asarray(observation[key])
        if key.startswith(IMAGE_PREFIX):
            if array.ndim != 3 or array.shape[-1] != 3 or array.dtype != np.uint8:
                raise ValueError(f"{key}: expected (H, W, 3) uint8, got {array.shape} {array.dtype}")
        elif tuple(array.shape) != tuple(shape):
            raise ValueError(f"{key}: the checkpoint expects {tuple(shape)}, got {tuple(array.shape)}")
        out[key] = array
    return out


def load_lerobot_policy(checkpoint: str, device: str) -> LoadedPolicy:
    """Load `checkpoint` through the LeRobot policy API. The only function here
    that imports torch or lerobot."""
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("--policy-device cuda, but torch sees no CUDA device in this container")
    config = PreTrainedConfig.from_pretrained(checkpoint)
    config.pretrained_path = checkpoint
    config.device = device
    policy = get_policy_class(config.type).from_pretrained(checkpoint, config=config)
    policy.to(device)
    policy.eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=config, pretrained_path=checkpoint,
        preprocessor_overrides={"device_processor": {"device": device}})
    input_shapes = {k: tuple(f.shape) for k, f in config.input_features.items()}
    action_shape = tuple(config.output_features["action"].shape)

    def act(observation: dict, task: str) -> np.ndarray:
        batch = {}
        for key, array in select_inputs(observation, input_shapes).items():
            tensor = torch.from_numpy(np.ascontiguousarray(array))
            if key.startswith(IMAGE_PREFIX):   # (H, W, 3) uint8 -> (3, H, W) float in [0, 1]
                tensor = tensor.permute(2, 0, 1).float() / 255.0
            batch[key] = tensor.float().unsqueeze(0)
        batch["task"] = [task]
        with torch.inference_mode():
            action = postprocessor(policy.select_action(preprocessor(batch)))
        return action.squeeze(0).to("cpu").numpy().astype(np.float32)

    info = describe_features(config.type, checkpoint, input_shapes, action_shape, device)
    return LoadedPolicy(info, act, policy.reset)


class PolicyHandler:
    """`policy_wire` operations over a policy that is still loading, loaded or
    failed. `loader()` runs once on a background thread so the socket answers
    `ping` (ready: false) from the first second, and a load failure reaches the
    client as an error instead of a timeout."""

    def __init__(self, loader, background: bool = True) -> None:
        self.policy: LoadedPolicy | None = None
        self.error: str | None = None
        self.actions = 0
        self._loader = loader
        if background:
            threading.Thread(target=self._load, daemon=True).start()
        else:
            self._load()

    def _load(self) -> None:
        t0 = time.perf_counter()
        try:
            self.policy = self._loader()
            if not getattr(self, "_quiet", False):
                print(f"policy server: loaded in {time.perf_counter() - t0:.1f} s — "
                      f"{self.policy.info}", flush=True)
        except Exception as exc:  # noqa: BLE001 — reported through ping/info
            self.error = f"{type(exc).__name__}: {exc}"
            print(f"POLICY_SERVER_FAIL: {self.error}", flush=True)

    def _ready(self) -> LoadedPolicy:
        if self.error:
            raise RuntimeError(f"the policy failed to load — {self.error}")
        if self.policy is None:
            raise RuntimeError("the policy is still loading")
        return self.policy

    def __call__(self, op: str, data: dict, arrays: dict):
        if op == "ping":
            if self.error:
                raise RuntimeError(f"the policy failed to load — {self.error}")
            return {"ready": self.policy is not None}, {}
        if op == "info":
            return self._ready().info, {}
        if op == "reset":
            self._ready().reset()
            return {}, {}
        if op == "act":
            task = data.get("task")
            if not isinstance(task, str) or not task:
                raise ValueError("act needs data['task'], the instruction text")
            action = np.asarray(self._ready().act(arrays, task), dtype=np.float32).reshape(-1)
            self.actions += 1
            return {}, {"action": action}
        raise ValueError(f"unknown op {op!r}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="LeRobot checkpoint dir (pretrained_model)")
    ap.add_argument("--host", default=policy_wire.DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=policy_wire.DEFAULT_PORT)
    # Not `--device`: the lab's docker shim refuses that token anywhere in a command.
    ap.add_argument("--policy-device", default=os.environ.get("Z1_EVAL_POLICY_DEVICE", "cuda"))
    args = ap.parse_args(argv)

    handler = PolicyHandler(lambda: load_lerobot_policy(args.policy, args.policy_device))
    print(f"policy server: {args.policy} on {args.host}:{args.port} (loading)", flush=True)
    policy_wire.serve(handler, args.host, args.port)
    print(f"policy server: closed after {handler.actions} actions", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
