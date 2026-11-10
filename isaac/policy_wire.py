"""Wire protocol between the Z1 eval (Isaac image) and a policy server — stdlib + numpy.

Why a socket at all: a LeRobot checkpoint needs `lerobot` + torch on CPython
3.11, and the Isaac image is Kit's CPython 3.12, where `import lerobot` is
impossible (see isaac/README.md). So the policy runs in the lerobot image
(`smolvla_server.py`) and `z1_eval.py` asks it for one action per frame.

Why not the GR00T server's ZeroMQ + msgpack framing: neither `pyzmq` nor
`msgpack` exists in Kit's python, and this exchange is one request, one reply,
on loopback. So it is a plain TCP stream of framed messages, no pickle:

    frame   = uint32 BE header length | header (UTF-8 JSON) | array payloads
    header  = {"op": str, "data": {...}, "arrays": [{"key", "dtype", "shape"}, ...]}

`data` is JSON; every numpy array travels as raw bytes after the header, in
`arrays` order, and is put back under its `key`. Object dtypes are refused on
both ends. A reply is the same frame with op "ok", or op "error" and
`data["message"]` (raised client-side as `PolicyServerError`).

Operations (`smolvla_server.py` serves them):
    ping   -> {"ready": bool}
    info   -> {"policy_type", "checkpoint", "state_dim", "action_dim", "image_keys", ...}
    reset  -> {}                       start of an episode
    act    data {"task": str}, arrays = the observation   -> array "action" (A,)
    close  -> {}                       the server exits its loop
"""

from __future__ import annotations

import json
import socket
import socketserver
import struct
import time

import numpy as np

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8606
DEFAULT_TIMEOUT_S = 60.0
MAX_HEADER_BYTES = 1 << 20
MAX_ARRAY_BYTES = 1 << 28      # 256 MiB: far above one camera frame, far below a mistake
_ALLOWED_KINDS = "biuf"        # bool, int, uint, float — never object


class PolicyServerError(RuntimeError):
    """The server answered op "error": bad observation, model failure."""


class PolicyClientError(RuntimeError):
    """Local/transport failure: no server, timeout, malformed frame."""


def pack(op: str, data: dict | None = None, arrays: dict | None = None) -> bytes:
    """One frame."""
    specs, payloads = [], []
    for key, value in (arrays or {}).items():
        array = np.ascontiguousarray(value)
        if array.dtype.kind not in _ALLOWED_KINDS:
            raise TypeError(f"array {key!r}: dtype {array.dtype} cannot travel (numeric only)")
        specs.append({"key": key, "dtype": array.dtype.str, "shape": list(array.shape)})
        payloads.append(array.tobytes())
    header = json.dumps({"op": op, "data": data or {}, "arrays": specs}).encode()
    return struct.pack(">I", len(header)) + header + b"".join(payloads)


def _read_exact(read, n: int) -> bytes:
    chunks, got = [], 0
    while got < n:
        chunk = read(n - got)
        if not chunk:
            raise PolicyClientError(f"connection closed after {got} of {n} bytes")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def unpack(read) -> tuple[str, dict, dict]:
    """Read one frame through `read(n) -> bytes`; returns `(op, data, arrays)`."""
    (size,) = struct.unpack(">I", _read_exact(read, 4))
    if not 0 < size <= MAX_HEADER_BYTES:
        raise PolicyClientError(f"frame header of {size} bytes is not a policy_wire frame")
    try:
        header = json.loads(_read_exact(read, size))
        op, data, specs = header["op"], header.get("data") or {}, header.get("arrays") or []
    except (ValueError, KeyError, TypeError) as exc:
        raise PolicyClientError(f"malformed frame header: {exc}") from exc
    arrays = {}
    for spec in specs:
        dtype = np.dtype(spec["dtype"])
        if dtype.kind not in _ALLOWED_KINDS:
            raise PolicyClientError(f"array {spec['key']!r}: refused dtype {dtype}")
        shape = tuple(int(s) for s in spec["shape"])
        nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        if not 0 <= nbytes <= MAX_ARRAY_BYTES:
            raise PolicyClientError(f"array {spec['key']!r}: {nbytes} bytes is out of bounds")
        arrays[spec["key"]] = np.frombuffer(_read_exact(read, nbytes), dtype=dtype).reshape(shape).copy()
    return op, data, arrays


class PolicyClient:
    """One TCP connection to a policy server; one request, one reply at a time."""

    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
                 timeout_s: float = DEFAULT_TIMEOUT_S) -> None:
        self.host, self.port, self.timeout_s = host, int(port), float(timeout_s)
        self._sock: socket.socket | None = None

    def _connect(self) -> socket.socket:
        if self._sock is None:
            try:
                self._sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
            except OSError as exc:
                raise PolicyClientError(
                    f"no policy server at {self.host}:{self.port} ({exc})") from exc
        return self._sock

    def call(self, op: str, data: dict | None = None, arrays: dict | None = None) -> tuple[dict, dict]:
        sock = self._connect()
        try:
            sock.sendall(pack(op, data, arrays))
            reply, out, out_arrays = unpack(sock.recv)
        except (OSError, PolicyClientError) as exc:
            # The stream is in an unknown state: drop it, the next call reconnects.
            self.close()
            if isinstance(exc, PolicyClientError):
                raise
            raise PolicyClientError(
                f"policy server {self.host}:{self.port} did not answer {op!r} "
                f"within {self.timeout_s:.0f} s ({type(exc).__name__}: {exc})") from exc
        if reply == "error":
            raise PolicyServerError(str(out.get("message", "unspecified server error")))
        return out, out_arrays

    def wait_ready(self, timeout_s: float, poll_s: float = 2.0) -> float:
        """Poll `ping` until the server says it has its policy loaded; returns
        the seconds waited. A server that is up but still loading answers
        `ready: false`; one that failed to load answers an error, which ends
        the wait at once instead of at the timeout."""
        t0 = time.monotonic()
        while True:
            try:
                if self.call("ping")[0].get("ready"):
                    return time.monotonic() - t0
            except PolicyClientError:
                pass
            if time.monotonic() - t0 > timeout_s:
                raise PolicyClientError(
                    f"policy server {self.host}:{self.port} was not ready within {timeout_s:.0f} s")
            time.sleep(poll_s)

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def serve(handler, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, ready=None) -> None:
    """Serve `handler(op, data, arrays) -> (data, arrays)` until an op "close".

    One client at a time (the eval is one loop). An exception in the handler
    becomes an "error" reply, never a dead server: the eval decides what a
    failed action means. `ready(server)` is called once the socket is bound.
    """
    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            while True:
                try:
                    op, data, arrays = unpack(self.request.recv)
                except PolicyClientError:
                    return                       # client went away
                if op == "close":
                    self.request.sendall(pack("ok"))
                    self.server.stop = True
                    return
                try:
                    out, out_arrays = handler(op, data, arrays)
                    reply = pack("ok", out, out_arrays)
                except Exception as exc:  # noqa: BLE001 — reported to the client
                    reply = pack("error", {"message": f"{type(exc).__name__}: {exc}"})
                self.request.sendall(reply)

    class Server(socketserver.TCPServer):
        allow_reuse_address = True
        stop = False

    with Server((host, port), Handler) as server:
        if ready is not None:
            ready(server)
        while not server.stop:
            server.handle_request()
