#!/usr/bin/env python3
"""Client for the GR00T policy server (groot/serve_policy.py, port 8604). No torch, no gr00t.

Wire protocol: the server is upstream Isaac-GR00T's `PolicyServer` (pinned commit
9fbe86ad, gr00t/policy/server_client.py) — ZeroMQ REQ/REP, one msgpack message
per request, numpy arrays encoded by msgpack_numpy, object-dtype arrays refused
on both sides (they would carry pickle). This module re-implements exactly that
framing from `pyzmq + msgpack + msgpack-numpy + numpy`, so a caller — the
System 2 reasoner, a sim loop, a notebook — does not need the 3B model's image
to drive it. groot/test_policy_client_offline.py pins byte-for-byte equality
with upstream's `MsgSerializer`.

Request  {"endpoint": "<name>"[, "data": {...}]}
Reply    endpoint result, or {"error": "<message>"}  -> PolicyServerError

Endpoints (served by serve_policy.py):
  ping                 -> {"status": "ok", ...}
  info                 -> checkpoint, embodiment, modality keys, action_horizon, vram, ...
  get_modality_config  -> {"video"|"state"|"action"|"language": {"delta_indices", "modality_keys"}}
  get_action           data {"observation": OBS, "options": null}  -> [ACTION, INFO]
  reset                data {"options": null}
  kill                 stops the server loop

OBS is GR00T's batched observation (B = 1):
  {"video":    {cam: uint8 (1, T, H, W, 3)},
   "state":    {key: float32 (1, T, D)},
   "language": {key: [[instruction]]}}
ACTION is {key: float32 (1, horizon, D)}; `stack_action` joins the keys into one
(1, horizon, sum D) chunk in the order the server's modality config lists them.

Library:
    from policy_client import PolicyClient, make_observation, stack_action
    with PolicyClient("127.0.0.1", 8604) as c:
        info = c.info()
        obs = make_observation({"image": rgb, "wrist_image": wrist},
                               {"x": [..], ..., "gripper": [a, b]}, "put the bowl on the plate",
                               language_key=info["modality"]["language"][0])
        action, meta = c.get_action(obs)
        chunk = stack_action(action, info["modality"]["action"])   # (1, horizon, 7)

CLI (prints JSON):
    python policy_client.py [--host 127.0.0.1] [--port 8604] [--timeout-ms N] ping|info|modality|kill
"""

from __future__ import annotations

import argparse
import functools
import io
import json
import sys
import time
from typing import Any

import msgpack
import msgpack_numpy as mnp
import numpy as np

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8604
DEFAULT_TIMEOUT_MS = 15000
# Marker upstream's MsgSerializer uses for ModalityConfig values (get_modality_config).
_MODALITY_MARKERS = ("__ModalityConfig__", b"__ModalityConfig__",
                     "__ModalityConfig_class__", b"__ModalityConfig_class__")


class PolicyServerError(RuntimeError):
    """The server answered {"error": ...} (bad observation, unknown endpoint, model failure)."""


class PolicyClientError(RuntimeError):
    """Local failure: timeout, no server, malformed reply."""


# --------------------------------------------------------------------------- #
# framing — byte-compatible with gr00t.policy.server_client.MsgSerializer
# --------------------------------------------------------------------------- #
def _safe_encode(obj: Any, chain=None):
    if isinstance(obj, np.ndarray) and obj.dtype.kind == "O":
        raise TypeError(
            f"Refusing to encode object-dtype ndarray (shape={obj.shape}); "
            "msgpack_numpy would invoke pickle. Convert to a concrete numeric dtype before sending."
        )
    return mnp.encode(obj, chain=chain)


def _encode_custom(obj: Any):
    return obj


def _safe_decode(obj: Any, chain=None):
    if isinstance(obj, dict):
        marker = obj.get("__ndarray_class__", obj.get(b"__ndarray_class__"))
        if marker:
            payload = obj.get("as_npy", obj.get(b"as_npy"))
            if payload is None:
                raise ValueError("Malformed ndarray payload: marker present but 'as_npy' missing")
            return np.load(io.BytesIO(payload), allow_pickle=False)
        nd_val = obj.get(b"nd", obj.get("nd"))
        kind_val = obj.get(b"kind", obj.get("kind"))
        if nd_val and kind_val in (b"O", "O"):
            raise ValueError("Refusing to decode object-dtype ndarray payload (pickle-bearing)")
    return mnp.decode(obj, chain=chain)


def _decode_custom(obj: Any):
    """A ModalityConfig reply becomes a plain dict: no gr00t import on the client."""
    if isinstance(obj, dict) and any(m in obj for m in _MODALITY_MARKERS):
        key = next((k for k in ("as_json", b"as_json") if k in obj), None)
        if key is None:
            raise ValueError("Malformed ModalityConfig payload: marker present but 'as_json' missing")
        payload = obj[key]
        if isinstance(payload, bytes):
            payload = payload.decode()
        if isinstance(payload, str):
            payload = json.loads(payload)
        return payload
    return obj


def to_bytes(data: Any) -> bytes:
    """msgpack one message the way the server packs and unpacks it."""
    return msgpack.packb(data, default=functools.partial(_safe_encode, chain=_encode_custom))


def from_bytes(data: bytes) -> Any:
    return msgpack.unpackb(data, object_hook=functools.partial(_safe_decode, chain=_decode_custom), raw=False)


def encode_request(endpoint: str, data: dict | None = None, *, requires_input: bool = True) -> bytes:
    request: dict[str, Any] = {"endpoint": endpoint}
    if requires_input:
        request["data"] = data
    return to_bytes(request)


def decode_response(message: bytes) -> Any:
    if message == b"ERROR":
        raise PolicyServerError("Server error. Make sure we are running the correct policy server.")
    response = from_bytes(message)
    if isinstance(response, dict) and "error" in response:
        raise PolicyServerError(f"Server error: {response['error']}")
    return response


# --------------------------------------------------------------------------- #
# observation / action helpers
# --------------------------------------------------------------------------- #
def make_observation(images: dict[str, np.ndarray], state: dict[str, Any], instruction: str,
                     *, language_key: str = "annotation.human.action.task_description") -> dict:
    """Build GR00T's batched observation (B = 1) from per-camera frames and per-key state.

    images: {cam: uint8 (H, W, 3) or (T, H, W, 3)} -> (1, T, H, W, 3)
    state:  {key: (D,) or (T, D) array-like}       -> float32 (1, T, D)
    The server validates against the checkpoint's modality config (keys, T, D); this
    only fixes dtype and rank so a mistake fails here with a readable message.
    """
    video = {}
    for cam, arr in images.items():
        a = np.asarray(arr)
        if a.dtype != np.uint8:
            raise ValueError(f"video {cam!r}: dtype must be uint8 (0..255), got {a.dtype}")
        if a.ndim == 3:
            a = a[None]
        if a.ndim != 4 or a.shape[-1] != 3:
            raise ValueError(f"video {cam!r}: expected (H, W, 3) or (T, H, W, 3), got {a.shape}")
        video[cam] = np.ascontiguousarray(a[None])
    states = {}
    for key, vec in state.items():
        v = np.asarray(vec, dtype=np.float32)
        if v.ndim == 1:
            v = v[None]
        if v.ndim != 2:
            raise ValueError(f"state {key!r}: expected (D,) or (T, D), got {v.shape}")
        states[key] = np.ascontiguousarray(v[None])
    if not isinstance(instruction, str) or not instruction:
        raise ValueError("instruction must be a non-empty string")
    return {"video": video, "state": states, "language": {language_key: [[instruction]]}}


def stack_action(action: dict[str, np.ndarray], keys: list[str] | None = None) -> np.ndarray:
    """Join {key: (B, T, D_k)} into one (B, T, sum D_k) float32 chunk, in `keys` order."""
    keys = list(keys) if keys is not None else list(action.keys())
    missing = [k for k in keys if k not in action]
    if missing:
        raise KeyError(f"action reply lacks keys {missing}; has {sorted(action)}")
    parts = []
    for k in keys:
        a = np.asarray(action[k], dtype=np.float32)
        if a.ndim != 3:
            raise ValueError(f"action {k!r}: expected (B, T, D), got {a.shape}")
        parts.append(a)
    horizons = {p.shape[:2] for p in parts}
    if len(horizons) != 1:
        raise ValueError(f"action keys disagree on (B, T): {sorted(horizons)}")
    return np.concatenate(parts, axis=-1)


# --------------------------------------------------------------------------- #
# the client
# --------------------------------------------------------------------------- #
class PolicyClient:
    """REQ socket to one policy server. Re-creates the socket after a timeout (REQ state machine)."""

    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
                 timeout_ms: int = DEFAULT_TIMEOUT_MS) -> None:
        import zmq  # lazy: `import policy_client` works without pyzmq (helpers, tests of framing)

        self._zmq = zmq
        self.host, self.port, self.timeout_ms = host, int(port), int(timeout_ms)
        self.context = zmq.Context()
        self.socket = None
        self._closed = False
        self._init_socket()

    def _init_socket(self) -> None:
        if self.socket is not None:
            self.socket.close(linger=0)
        self.socket = self.context.socket(self._zmq.REQ)
        self.socket.setsockopt(self._zmq.RCVTIMEO, self.timeout_ms)
        self.socket.setsockopt(self._zmq.SNDTIMEO, self.timeout_ms)
        self.socket.setsockopt(self._zmq.LINGER, 0)
        self.socket.connect(f"tcp://{self.host}:{self.port}")

    def call(self, endpoint: str, data: dict | None = None, *, requires_input: bool = True) -> Any:
        try:
            self.socket.send(encode_request(endpoint, data, requires_input=requires_input))
            message = self.socket.recv()
        except self._zmq.error.Again as exc:
            self._init_socket()
            raise PolicyClientError(
                f"no reply from tcp://{self.host}:{self.port} within {self.timeout_ms} ms "
                f"(endpoint {endpoint!r}) — server down, still loading, or busy") from exc
        return decode_response(message)

    def ping(self) -> bool:
        try:
            self.call("ping", requires_input=False)
            return True
        except PolicyClientError:
            return False

    def wait_ready(self, timeout_s: float, poll_s: float = 2.0, probe_ms: int = 2000) -> float:
        """Poll ping until it answers; returns the seconds waited, raises PolicyClientError on timeout."""
        t0 = time.monotonic()
        saved = self.timeout_ms
        self.timeout_ms = int(probe_ms)
        self._init_socket()
        try:
            while True:
                if self.ping():
                    return time.monotonic() - t0
                if time.monotonic() - t0 > timeout_s:
                    raise PolicyClientError(
                        f"tcp://{self.host}:{self.port} did not answer ping within {timeout_s:.0f} s")
                time.sleep(poll_s)
        finally:
            self.timeout_ms = saved
            self._init_socket()

    def info(self) -> dict:
        return self.call("info", requires_input=False)

    def get_modality_config(self) -> dict:
        return self.call("get_modality_config", requires_input=False)

    def get_action(self, observation: dict, options: dict | None = None) -> tuple[dict, dict]:
        response = self.call("get_action", {"observation": observation, "options": options})
        if not isinstance(response, (list, tuple)) or len(response) != 2:
            raise PolicyClientError(f"get_action reply is not [action, info]: {type(response).__name__}")
        return response[0], response[1]

    def reset(self, options: dict | None = None) -> dict:
        return self.call("reset", {"options": options})

    def kill_server(self) -> None:
        self.call("kill", requires_input=False)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.socket is not None:
            self.socket.close(linger=0)
        self.context.term()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _json_default(o):
    if isinstance(o, np.ndarray):
        return {"shape": list(o.shape), "dtype": str(o.dtype)}
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["ping", "info", "modality", "kill"])
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--timeout-ms", type=int, default=DEFAULT_TIMEOUT_MS)
    args = ap.parse_args(argv)
    try:
        with PolicyClient(args.host, args.port, args.timeout_ms) as c:
            if args.command == "ping":
                ok = c.ping()
                print(json.dumps({"host": args.host, "port": args.port, "ping": ok}))
                return 0 if ok else 1
            if args.command == "info":
                out = c.info()
            elif args.command == "modality":
                out = c.get_modality_config()
            else:
                c.kill_server()
                out = {"killed": True}
        print(json.dumps(out, indent=2, default=_json_default))
        return 0
    except (PolicyClientError, PolicyServerError) as exc:
        print(f"policy_client: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
