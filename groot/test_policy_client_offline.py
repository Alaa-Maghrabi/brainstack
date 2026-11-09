#!/usr/bin/env python3
"""Offline test of the GR00T policy server protocol: client framing, server loop, check driver.

    python /opt/brainstack/test_policy_client_offline.py   (inside brainstack-groot; `make groot.test`,
                                                            also run at image build)

No GPU, no model, no NFS. Pins:
  - policy_client's msgpack/msgpack_numpy framing is BYTE-IDENTICAL to upstream
    gr00t.policy.server_client.MsgSerializer, both directions, and both refuse
    object-dtype (pickle-bearing) arrays;
  - make_observation / stack_action shape the batched observation and the chunk;
  - serve_policy.serve() over upstream's PolicyServer with a STUB policy on an
    ephemeral loopback port: ping, info, get_modality_config (decoded to plain
    dicts), get_action -> (1, horizon, D) float32 per key with the server-side
    latency in the info, a bad observation -> {"error"} reply that leaves the
    server up, reset, kill;
  - serve_check.run_check against that stub: chunk shape, horizon assertion,
    latency fields, MAE against demonstrator actions; a wrong-horizon stub fails;
  - libero_observation.load_observation over the synthetic v3 dataset from
    test_libero_v3_offline.py: the right frame colour, the state slices, the
    remapped ground-truth gripper, the episode-end truncation.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import libero_observation  # noqa: E402
import libero_v3  # noqa: E402
import policy_client as pc  # noqa: E402
import serve_check  # noqa: E402
import serve_policy  # noqa: E402
import test_libero_v3_offline as v3test  # noqa: E402

HORIZON = 16
ACTION_KEYS = ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]
STATE_DIMS = {"x": 1, "y": 1, "z": 1, "roll": 1, "pitch": 1, "yaw": 1, "gripper": 2}


def sample_observation(h: int = 16, w: int = 16) -> dict:
    rng = np.random.default_rng(0)
    images = {"image": rng.integers(0, 255, (h, w, 3), dtype=np.uint8),
              "wrist_image": rng.integers(0, 255, (h, w, 3), dtype=np.uint8)}
    state = {k: np.linspace(0.1, 0.2, d).astype(np.float32) for k, d in STATE_DIMS.items()}
    return pc.make_observation(images, state, "put the bowl on the plate")


class StubPolicy:
    """Deterministic stand-in for Gr00tPolicy: validates keys, returns a constant chunk."""

    def __init__(self, horizon: int = HORIZON, fill: float = 0.25):
        from gr00t.data.types import ModalityConfig

        self.horizon = horizon
        self.fill = fill
        self.modality_configs = {
            "video": ModalityConfig(delta_indices=[0], modality_keys=["image", "wrist_image"]),
            "state": ModalityConfig(delta_indices=[0], modality_keys=list(STATE_DIMS)),
            "action": ModalityConfig(delta_indices=list(range(horizon)), modality_keys=ACTION_KEYS),
            "language": ModalityConfig(delta_indices=[0], modality_keys=[libero_observation.LANGUAGE_KEY]),
        }
        self.resets = 0

    def get_action(self, observation, options=None):
        for m in ("video", "state", "language"):
            assert m in observation, f"Observation must contain a '{m}' key"
        for k in ("image", "wrist_image"):
            v = observation["video"][k]
            assert isinstance(v, np.ndarray) and v.dtype == np.uint8 and v.ndim == 5, k
        for k, d in STATE_DIMS.items():
            v = observation["state"][k]
            assert v.dtype == np.float32 and v.shape == (1, 1, d), (k, v.shape, v.dtype)
        text = observation["language"][libero_observation.LANGUAGE_KEY][0][0]
        assert isinstance(text, str) and text
        action = {k: np.full((1, self.horizon, 1), self.fill, np.float32) for k in ACTION_KEYS}
        action["gripper"][0, :, 0] = 1.0  # "open" in the GR00T/OpenVLA convention
        return action, {"stub": True}

    def reset(self, options=None):
        self.resets += 1
        return {"reset": self.resets}

    def get_modality_config(self):
        return self.modality_configs


class StubServer:
    """serve_policy.serve() in a thread on an ephemeral loopback port; stopped through `kill`."""

    def __init__(self, policy):
        import zmq

        self.policy = policy
        self.served = serve_policy.ServedPolicy(
            policy, description={"policy": "/stub", "embodiment_tag": "LIBERO_PANDA",
                                 "embodiment_value": "libero_sim", "load_seconds": 0.1,
                                 "gr00t_commit": "test", **serve_policy.describe_modality(policy.modality_configs)},
            vram_fn=lambda: {"measured": True, "peak_allocated_gib": 1.5, "peak_reserved_gib": 2.0})
        ready = threading.Event()
        self.port = None

        def on_ready(server):
            self.port = int(server.socket.getsockopt_string(zmq.LAST_ENDPOINT).rsplit(":", 1)[1])
            ready.set()

        self.thread = threading.Thread(
            target=serve_policy.serve, args=(self.served, "127.0.0.1", "*"), kwargs={"on_ready": on_ready},
            daemon=True)
        self.thread.start()
        if not ready.wait(20):
            raise RuntimeError("stub server did not bind")

    def client(self, timeout_ms=5000):
        return pc.PolicyClient("127.0.0.1", self.port, timeout_ms)

    def stop(self):
        try:
            with self.client() as c:
                c.kill_server()
        except pc.PolicyClientError:
            pass
        self.thread.join(10)


class FramingTest(unittest.TestCase):
    def test_bytes_identical_to_upstream_both_ways(self):
        from gr00t.policy.server_client import MsgSerializer

        obs = sample_observation()
        request = {"endpoint": "get_action", "data": {"observation": obs, "options": None}}
        ours, theirs = pc.to_bytes(request), MsgSerializer.to_bytes(request)
        self.assertEqual(ours, theirs)
        self.assertEqual(pc.encode_request("get_action", {"observation": obs, "options": None}), theirs)
        self.assertEqual(pc.encode_request("ping", requires_input=False), MsgSerializer.to_bytes({"endpoint": "ping"}))
        back = MsgSerializer.from_bytes(ours)["data"]["observation"]
        np.testing.assert_array_equal(back["video"]["image"], obs["video"]["image"])
        self.assertEqual(back["video"]["image"].dtype, np.uint8)
        self.assertEqual(back["state"]["gripper"].dtype, np.float32)
        self.assertEqual(back["language"], obs["language"])
        reply = [{"x": np.zeros((1, 16, 1), np.float32)}, {"server_latency_ms": 12.5}]
        decoded = pc.decode_response(MsgSerializer.to_bytes(reply))
        self.assertEqual(decoded[0]["x"].shape, (1, 16, 1))
        self.assertEqual(decoded[0]["x"].dtype, np.float32)
        self.assertEqual(decoded[1]["server_latency_ms"], 12.5)

    def test_modality_config_reply_decodes_to_plain_dicts(self):
        from gr00t.data.types import ModalityConfig
        from gr00t.policy.server_client import MsgSerializer

        reply = {"action": ModalityConfig(delta_indices=list(range(16)), modality_keys=["x", "gripper"])}
        decoded = pc.decode_response(MsgSerializer.to_bytes(reply))
        self.assertEqual(decoded["action"]["modality_keys"], ["x", "gripper"])
        self.assertEqual(len(decoded["action"]["delta_indices"]), 16)

    def test_object_dtype_refused_both_ways(self):
        from gr00t.policy.server_client import MsgSerializer

        bad = np.array([{"a": 1}, None], dtype=object)
        with self.assertRaises(TypeError):
            pc.to_bytes({"x": bad})
        with self.assertRaises(TypeError):
            MsgSerializer.to_bytes({"x": bad})
        import msgpack

        forged = msgpack.packb({b"nd": True, b"kind": b"O", b"type": b"|O", b"shape": [1], b"data": b"\x80\x04N."})
        with self.assertRaises(ValueError):
            pc.from_bytes(forged)
        with self.assertRaises(ValueError):
            MsgSerializer.from_bytes(forged)

    def test_error_replies_raise(self):
        with self.assertRaises(pc.PolicyServerError):
            pc.decode_response(pc.to_bytes({"error": "Unknown endpoint: nope"}))
        with self.assertRaises(pc.PolicyServerError):
            pc.decode_response(b"ERROR")


class HelpersTest(unittest.TestCase):
    def test_make_observation_shapes(self):
        obs = sample_observation(8, 12)
        self.assertEqual(obs["video"]["image"].shape, (1, 1, 8, 12, 3))
        self.assertEqual(obs["video"]["image"].dtype, np.uint8)
        self.assertEqual(obs["state"]["gripper"].shape, (1, 1, 2))
        self.assertEqual(obs["state"]["x"].dtype, np.float32)
        self.assertEqual(obs["language"], {libero_observation.LANGUAGE_KEY: [["put the bowl on the plate"]]})
        two = pc.make_observation({"image": np.zeros((2, 4, 4, 3), np.uint8)}, {"x": np.zeros((2, 1))}, "go")
        self.assertEqual(two["video"]["image"].shape, (1, 2, 4, 4, 3))
        self.assertEqual(two["state"]["x"].shape, (1, 2, 1))
        with self.assertRaises(ValueError):
            pc.make_observation({"image": np.zeros((4, 4, 3), np.float32)}, {}, "go")
        with self.assertRaises(ValueError):
            pc.make_observation({"image": np.zeros((4, 4, 4), np.uint8)}, {}, "go")
        with self.assertRaises(ValueError):
            pc.make_observation({"image": np.zeros((4, 4, 3), np.uint8)}, {"x": [0.0]}, "")

    def test_stack_action(self):
        action = {k: np.full((1, 16, 1), i, np.float32) for i, k in enumerate(ACTION_KEYS)}
        chunk = pc.stack_action(action, ACTION_KEYS)
        self.assertEqual(chunk.shape, (1, 16, 7))
        self.assertEqual(chunk[0, 0].tolist(), list(map(float, range(7))))
        with self.assertRaises(KeyError):
            pc.stack_action(action, ACTION_KEYS + ["pad"])
        action["gripper"] = np.zeros((1, 8, 1), np.float32)
        with self.assertRaises(ValueError):
            pc.stack_action(action, ACTION_KEYS)

    def test_describe_modality_of_the_real_libero_sim_config(self):
        from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS

        d = serve_policy.describe_modality(MODALITY_CONFIGS["libero_sim"])
        self.assertEqual(d["action_horizon"], 16)
        self.assertEqual(d["modality"]["action"], ACTION_KEYS)
        self.assertEqual(d["modality"]["video"], ["image", "wrist_image"])
        self.assertEqual(d["modality"]["language"], [libero_observation.LANGUAGE_KEY])
        self.assertEqual(d["horizon"]["video"], 1)

    def test_server_defaults_are_loopback_8604(self):
        args = serve_policy.parse_args(["--policy", "/x"])
        self.assertEqual((args.host, args.port, args.embodiment), ("127.0.0.1", 8604, "LIBERO_PANDA"))
        self.assertEqual(pc.DEFAULT_PORT, 8604)


class StubServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy = StubPolicy()
        cls.server = StubServer(cls.policy)

    @classmethod
    def tearDownClass(cls):
        cls.server.stop()

    def test_ping_info_modality(self):
        with self.server.client() as c:
            self.assertTrue(c.ping())
            self.assertLess(c.wait_ready(5), 5)
            info = c.info()
            self.assertEqual(info["action_horizon"], HORIZON)
            self.assertEqual(info["modality"]["action"], ACTION_KEYS)
            self.assertEqual(info["vram"]["peak_allocated_gib"], 1.5)
            self.assertIn("requests_served", info)
            mc = c.get_modality_config()
            self.assertEqual(mc["action"]["modality_keys"], ACTION_KEYS)
            self.assertEqual(len(mc["action"]["delta_indices"]), HORIZON)

    def test_get_action_round_trip_and_server_latency(self):
        with self.server.client() as c:
            before = c.info()["requests_served"]
            action, meta = c.get_action(sample_observation())
            self.assertEqual(sorted(action), sorted(ACTION_KEYS))
            for k in ACTION_KEYS:
                self.assertEqual(action[k].shape, (1, HORIZON, 1), k)
                self.assertEqual(action[k].dtype, np.float32, k)
            self.assertEqual(action["gripper"][0, 0, 0], 1.0)
            self.assertTrue(meta["stub"])
            self.assertGreaterEqual(meta["server_latency_ms"], 0.0)
            self.assertEqual(meta["request_index"], before + 1)
            chunk = pc.stack_action(action, ACTION_KEYS)
            self.assertEqual(chunk.shape, (1, HORIZON, 7))
            self.assertEqual(c.info()["requests_served"], before + 1)

    def test_bad_observation_is_an_error_reply_and_the_server_stays_up(self):
        with self.server.client() as c:
            errors_before = c.info()["errors"]
            obs = sample_observation()
            del obs["state"]["gripper"]
            with self.assertRaises(pc.PolicyServerError) as ctx:
                c.get_action(obs)
            self.assertIn("gripper", str(ctx.exception))
            with self.assertRaises(pc.PolicyServerError):
                c.call("no_such_endpoint", requires_input=False)
            self.assertTrue(c.ping())
            self.assertEqual(c.info()["errors"], errors_before + 1)
            self.assertEqual(c.reset()["reset"], self.policy.resets)

    def test_run_check_against_the_stub(self):
        gt = np.zeros((20, 7), np.float32)
        gt[:, 6] = 1.0
        with self.server.client() as c:
            result = serve_check.run_check(c, sample_observation(), gt, warmup=1, iters=3)
        self.assertEqual(result["chunk_shape"], [1, HORIZON, 7])
        self.assertEqual(result["action_horizon"], HORIZON)
        self.assertEqual(result["requests"], 3)
        self.assertGreater(result["latency_ms"], 0.0)
        self.assertIsNotNone(result["server_latency_ms"])
        self.assertEqual(result["gt_steps_compared"], HORIZON)
        self.assertAlmostEqual(result["gt_action_mae"], 0.25 * 6 / 7, places=5)
        self.assertEqual(result["gripper_last_step"], 1.0)
        self.assertEqual(result["info"]["embodiment_value"], "libero_sim")

    def test_validate_action_rejects_the_wrong_horizon_or_dtype(self):
        modality = {"action": ACTION_KEYS}
        good = {k: np.zeros((1, HORIZON, 1), np.float32) for k in ACTION_KEYS}
        self.assertEqual(serve_check.validate_action(good, modality, HORIZON).shape, (1, HORIZON, 7))
        with self.assertRaises(AssertionError):
            serve_check.validate_action(good, modality, 40)
        bad = dict(good, x=np.zeros((1, HORIZON, 1), np.float64))
        with self.assertRaises(AssertionError):
            serve_check.validate_action(bad, modality, HORIZON)
        bad = dict(good, x=np.full((1, HORIZON, 1), np.nan, np.float32))
        with self.assertRaises(AssertionError):
            serve_check.validate_action(bad, modality, HORIZON)
        with self.assertRaises(AssertionError):
            serve_check.validate_action({k: v for k, v in good.items() if k != "yaw"}, modality, HORIZON)

    def test_client_timeout_is_a_client_error(self):
        with pc.PolicyClient("127.0.0.1", 1, timeout_ms=200) as c:  # nothing listens on port 1
            self.assertFalse(c.ping())
            with self.assertRaises(pc.PolicyClientError):
                c.info()
            with self.assertRaises(pc.PolicyClientError):
                c.wait_ready(0.5, poll_s=0.1, probe_ms=100)


class LiberoObservationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="serve_obs_"))
        cls.source, cls.view = cls.tmp / "libero", cls.tmp / "view"
        v3test.make_v3_dataset(cls.source)
        libero_v3.ensure_view(cls.source, cls.view)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_episode_1_frame_3_is_the_right_frame_state_and_task(self):
        obs, gt, meta = libero_observation.load_observation(self.view, episode=1, frame=3, horizon=16)
        self.assertEqual(obs["video"]["image"].shape, (1, 1, v3test.H, v3test.W, 3))
        self.assertEqual(obs["video"]["image"].dtype, np.uint8)
        got = obs["video"]["image"][0, 0].reshape(-1, 3).mean(0)
        want = v3test._frame_color(1, 3).astype(float)
        self.assertTrue(np.all(np.abs(got - want) < 12), f"{got} vs {want}")
        wrist = obs["video"]["wrist_image"][0, 0].reshape(-1, 3).mean(0)
        self.assertTrue(np.all(np.abs(wrist - (want + 30)) < 12), f"{wrist} vs {want + 30}")
        self.assertEqual(obs["state"]["gripper"].shape, (1, 1, 2))
        self.assertEqual(obs["state"]["x"].dtype, np.float32)
        self.assertAlmostEqual(float(obs["state"]["x"][0, 0, 0]), 0.1, places=5)
        self.assertAlmostEqual(float(obs["state"]["roll"][0, 0, 0]), 3.1, places=5)
        self.assertEqual(obs["language"], {libero_observation.LANGUAGE_KEY: [[v3test.TASKS[1]]]})
        self.assertEqual(gt.shape, (16, 7))
        self.assertEqual(gt.dtype, np.float32)
        self.assertEqual(gt[:, 6].tolist(), [1.0] * 12 + [0.0] * 4)  # frames 3..14 open (-1 -> 1), 15.. close
        self.assertAlmostEqual(float(gt[0, 0]), 0.03, places=5)
        self.assertEqual((meta["episode"], meta["frame"], meta["task"]), (1, 3, v3test.TASKS[1]))
        # the observation passes the stub's (Gr00tPolicy-shaped) validation
        StubPolicy().get_action(obs)

    def test_truncates_at_the_episode_end_and_rejects_bad_indices(self):
        _, gt, meta = libero_observation.load_observation(self.view, episode=0, frame=v3test.LENGTHS[0] - 5)
        self.assertEqual(len(gt), 5)
        self.assertEqual(meta["gt_actions"], 5)
        with self.assertRaises(IndexError):
            libero_observation.load_observation(self.view, episode=0, frame=v3test.LENGTHS[0])
        with self.assertRaises(IndexError):
            libero_observation.load_observation(self.view, episode=7)


if __name__ == "__main__":
    unittest.main(verbosity=2)
