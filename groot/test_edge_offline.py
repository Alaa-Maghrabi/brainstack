#!/usr/bin/env python3
"""Offline test of the edge-measurement harness (make edge.test). Host python3, stdlib only.

    python3 groot/test_edge_offline.py

No GPU, no torch, no docker, no zmq: torch.cuda is a fake that enforces the cap
it is given, nvidia-smi is a canned runner, tegrastats is two fixture logs.

Pins, in the order of ENVIRONMENT.md's "Edge measurement protocol":
  * the cap — `set_per_process_memory_fraction(12.5/32)` exactly once, BEFORE the
    load; an OOM under it becomes `fits_jetson_budget: false`, the loader is
    called once and the cap is never raised; batch 1; one request at a time
  * the recorder maths — p50/p99 (linear interpolation), warm-up drop, control Hz
  * the labels — a 5090 number is `device=rtx5090`, measured, NOT an edge latency;
    `predicted` is refused without a calibration error
  * power — nvidia-smi parsing + the sampler; the tegrastats parser on fixtures
  * the bind refusal — 0.0.0.0 / * / :: need --allow-any-interface
  * the consumers — serve_policy.ServedPolicy, eval_libero's remote/timing shims,
    the reasoner's load_planner and the loop's edge summary
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import threading
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "reasoner"))

import edge_budget as eb  # noqa: E402
import edge_recorder as er  # noqa: E402
import eval_libero  # noqa: E402
import serve_policy  # noqa: E402

FIXTURES = HERE / "fixtures"
GIB = 2**30


# --------------------------------------------------------------------------- #
# fakes
# --------------------------------------------------------------------------- #
class OutOfMemoryError(RuntimeError):
    """Named like torch.OutOfMemoryError; edge_budget recognises it by name."""


class FakeCuda:
    """torch.cuda with a 32 GiB card that enforces whatever fraction it was given."""

    def __init__(self, total_gib: float = 32.0, available: bool = True) -> None:
        self.total = total_gib * GIB
        self.available = available
        self.cap = None
        self.allocated = 0.0
        self.events: list[tuple] = []

    def is_available(self) -> bool:
        return self.available

    def set_per_process_memory_fraction(self, fraction: float, device: int = 0) -> None:
        self.events.append(("cap", fraction, device))
        self.cap = fraction * self.total

    def mem_get_info(self, device: int = 0):
        return self.total - self.allocated, self.total

    def get_device_name(self, device: int = 0) -> str:
        return "NVIDIA GeForce RTX 5090"

    def allocate(self, gib: float, what: str = "load") -> None:
        self.events.append(("alloc", what, gib))
        limit = self.cap if self.cap is not None else self.total
        if self.allocated + gib * GIB > limit:
            raise OutOfMemoryError(f"CUDA out of memory. Tried to allocate {gib:.2f} GiB.")
        self.allocated += gib * GIB


class FakeTorch:
    def __init__(self, **kw) -> None:
        self.cuda = FakeCuda(**kw)


class Arr:
    """Just enough ndarray for batch_of(): a shape."""

    def __init__(self, *shape: int) -> None:
        self.shape = shape


def observation(batch: int = 1) -> dict:
    return {"video": {"image": Arr(batch, 1, 8, 8, 3)}, "state": {"x": Arr(batch, 1, 1)},
            "language": {"task": [["do it"]] * batch}}


class StubPolicy:
    def __init__(self, raises: Exception | None = None) -> None:
        self.raises = raises
        self.calls = 0

    def get_action(self, observation, options=None):
        self.calls += 1
        if self.raises is not None:
            raise self.raises
        return {"x": "chunk"}, {"stub": True}

    def reset(self, options=None):
        return {}


# --------------------------------------------------------------------------- #
# 1. the cap and the OOM path
# --------------------------------------------------------------------------- #
class BudgetTest(unittest.TestCase):
    def test_fraction_is_exactly_12_5_over_32(self):
        self.assertEqual(eb.FRACTION, 12.5 / 32)
        self.assertEqual(eb.FRACTION, 0.390625)

    def test_apply_sets_the_cap_once_and_describes_it(self):
        torch = FakeTorch()
        budget = eb.apply(torch)
        self.assertEqual(torch.cuda.events, [("cap", 0.390625, 0)])
        self.assertTrue(budget["enabled"])
        self.assertEqual(budget["cap_gib"], 12.5)          # 12.5/32 of a 32 GiB card
        self.assertEqual(budget["device_total_gib"], 32.0)
        self.assertEqual((budget["batch_size"], budget["max_concurrent_requests"]), (1, 1))
        self.assertIsNone(budget["fits_jetson_budget"])    # not known before the run
        self.assertFalse(budget["retried_with_larger_cap"])

    def test_cap_is_a_fraction_of_the_real_total(self):
        budget = eb.apply(FakeTorch(total_gib=31.84))      # what the 5090 actually reports
        self.assertAlmostEqual(budget["cap_gib"], 12.438, places=3)

    def test_no_cuda_is_refused_not_ignored(self):
        with self.assertRaises(eb.EdgeBudgetError):
            eb.apply(FakeTorch(available=False))

    def test_a_model_that_fits_is_loaded_under_the_cap_set_first(self):
        torch = FakeTorch()
        budget = eb.apply(torch)
        eb.run(budget, "load", lambda: torch.cuda.allocate(6.0))
        self.assertEqual([e[0] for e in torch.cuda.events], ["cap", "alloc"])  # the cap came BEFORE the load
        self.assertTrue(eb.fits(budget)["fits_jetson_budget"])

    def test_oom_under_the_cap_is_does_not_fit_and_is_never_retried(self):
        torch = FakeTorch()
        budget = eb.apply(torch)
        loads = []

        def load():
            loads.append(1)
            torch.cuda.allocate(18.9)  # GR00T AdamW training fits the 5090, not 12.5 GiB

        with self.assertRaises(eb.DoesNotFit) as ctx:
            eb.run(budget, "load", load)
        record = ctx.exception.record
        self.assertIs(record["fits_jetson_budget"], False)
        self.assertFalse(record["retried_with_larger_cap"])
        self.assertEqual(record["oom"]["stage"], "load")
        self.assertEqual(record["oom"]["type"], "OutOfMemoryError")
        self.assertEqual(len(loads), 1)                                        # called once
        self.assertEqual([e for e in torch.cuda.events if e[0] == "cap"], [("cap", 0.390625, 0)])  # cap untouched
        self.assertEqual(record["cap_gib"], 12.5)

    def test_the_same_load_without_the_budget_is_a_plain_error(self):
        torch = FakeTorch(total_gib=8.0)
        with self.assertRaises(OutOfMemoryError):
            eb.run(None, "load", lambda: torch.cuda.allocate(18.9))
        with self.assertRaises(OutOfMemoryError):
            eb.run(eb.disabled(), "load", lambda: torch.cuda.allocate(18.9))

    def test_other_errors_pass_through_untouched(self):
        budget = eb.apply(FakeTorch())
        with self.assertRaises(KeyError):
            eb.run(budget, "load", lambda: {}["missing"])

    def test_is_oom_by_class_name_and_by_message(self):
        self.assertTrue(eb.is_oom(OutOfMemoryError("x")))
        self.assertTrue(eb.is_oom(RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")))
        self.assertFalse(eb.is_oom(RuntimeError("shape mismatch")))
        self.assertFalse(eb.is_oom(ValueError("out of memory")))  # not a runtime/OOM error type
        self.assertTrue(eb.says_oom("Server error: CUDA out of memory."))
        self.assertFalse(eb.says_oom("Server error: bad key"))

    def test_batch_one_and_single_flight(self):
        eb.require_batch_one(observation(1))
        with self.assertRaises(eb.BatchNotOne):
            eb.require_batch_one(observation(4))
        self.assertIsNone(eb.batch_of({"language": {"task": [["x"]]}}))
        log = []
        self.assertEqual(eb.force_one("--n-envs", 4, log.append), 1)
        self.assertEqual(eb.force_one("--n-envs", 1, log.append), 1)
        self.assertEqual(len(log), 1)
        flight = eb.SingleFlight()
        with flight:
            with self.assertRaises(eb.Busy):
                with flight:
                    pass
        with flight:  # released again
            pass

    def test_env_switch_and_flag(self):
        self.assertTrue(eb.env_enabled({"BRAINSTACK_EDGE_BUDGET": "1"}))
        self.assertTrue(eb.env_enabled({"BRAINSTACK_EDGE_BUDGET": "true"}))
        self.assertFalse(eb.env_enabled({"BRAINSTACK_EDGE_BUDGET": "0"}))
        self.assertFalse(eb.env_enabled({}))
        import argparse

        ap = argparse.ArgumentParser()
        eb.add_argument(ap)
        self.assertTrue(ap.parse_args(["--edge-budget"]).edge_budget)

    def test_fp8_and_fp4_are_refused(self):
        for bad in ("fp8", "FP4"):
            with self.assertRaises(eb.EdgeBudgetError):
                eb.check_precision(bad)
        for good in ("fp16", "bf16", "int8", "w4a16"):
            self.assertEqual(eb.check_precision(good), good)

    def test_record_round_trip_and_stale_records_are_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "a", "edge_budget.json")
            rec = eb.does_not_fit(eb.apply(FakeTorch()), OutOfMemoryError("CUDA out of memory"), "load")
            eb.write_record(path, rec)
            back = eb.read_record(path)
            self.assertIs(back["fits_jetson_budget"], False)
            self.assertIn("written_at", back)
            self.assertIsNone(eb.read_record(path, newer_than=os.path.getmtime(path) + 60))
            self.assertIsNone(eb.read_record(os.path.join(tmp, "missing.json")))
            self.assertIsNone(eb.read_record(None))


# --------------------------------------------------------------------------- #
# 2. recorder maths
# --------------------------------------------------------------------------- #
class RecorderMathsTest(unittest.TestCase):
    def test_percentiles_of_1_to_100(self):
        xs = list(range(1, 101))
        self.assertAlmostEqual(er.percentile(xs, 50), 50.5)
        self.assertAlmostEqual(er.percentile(xs, 99), 99.01)
        self.assertEqual(er.percentile(xs, 0), 1)
        self.assertEqual(er.percentile(xs, 100), 100)

    def test_percentiles_of_small_and_unsorted_series(self):
        self.assertEqual(er.percentile([7.0], 99), 7.0)
        self.assertAlmostEqual(er.percentile([30, 10, 20, 40], 50), 25.0)
        self.assertAlmostEqual(er.percentile([30, 10, 20, 40], 99), 39.7)
        with self.assertRaises(ValueError):
            er.percentile([], 50)
        with self.assertRaises(ValueError):
            er.percentile([1], 101)

    def test_one_slow_chunk_moves_p99_not_p50(self):
        rec = er.LatencyRecorder()
        rec.extend([100.0] * 99 + [1000.0])
        s = rec.summary()
        self.assertEqual(s["p50_ms"], 100.0)
        self.assertAlmostEqual(s["p99_ms"], 109.0)   # 100 + 0.01 * (1000 - 100)
        self.assertEqual((s["count"], s["max_ms"], s["min_ms"]), (100, 1000.0, 100.0))
        self.assertAlmostEqual(s["mean_ms"], 109.0)

    def test_warmup_chunks_are_dropped(self):
        rec = er.LatencyRecorder(warmup=2)
        rec.extend([5000.0, 900.0, 150.0, 150.0, 150.0])   # compile + cache, then steady state
        s = rec.summary()
        self.assertEqual((s["count"], s["warmup_dropped"]), (3, 2))
        self.assertEqual((s["p50_ms"], s["p99_ms"], s["max_ms"]), (150.0, 150.0, 150.0))

    def test_control_hz_is_actions_over_wall_seconds(self):
        rec = er.LatencyRecorder()
        rec.span(300, 20.0)     # one episode: 300 env steps in 20 s
        rec.span(120, 10.0)     # an early success
        s = rec.summary()
        self.assertEqual(s["control_hz"], 14.0)             # 420 / 30
        self.assertEqual((s["actions"], s["span_s"]), (420, 30.0))

    def test_no_spans_no_hz_and_no_chunks_no_percentiles(self):
        s = er.LatencyRecorder().summary()
        self.assertIsNone(s["control_hz"])
        self.assertIsNone(s["p50_ms"])
        self.assertEqual(s["count"], 0)
        with self.assertRaises(ValueError):
            er.LatencyRecorder().span(1, -1.0)

    def test_chunk_rate_from_a_fixture_latency_trace(self):
        # 8 actions per chunk, a chunk every 160 ms of loop time -> 50 Hz of control.
        rec = er.LatencyRecorder(warmup=1)
        trace = [410.0, 151.2, 148.9, 150.3, 149.6, 152.8, 147.7, 150.1, 149.9, 163.4, 150.0]
        rec.extend(trace)
        rec.span(8 * len(trace), 0.160 * len(trace))
        s = rec.summary()
        self.assertEqual(s["count"], 10)
        self.assertAlmostEqual(s["p50_ms"], 150.05, places=3)
        self.assertAlmostEqual(s["p99_ms"], 162.446, places=3)
        self.assertEqual(s["control_hz"], 50.0)


# --------------------------------------------------------------------------- #
# 3. labels and the edge block
# --------------------------------------------------------------------------- #
class EdgeBlockTest(unittest.TestCase):
    def block(self, **kw):
        rec = er.LatencyRecorder()
        rec.extend([100.0, 110.0, 120.0])
        rec.span(24, 2.0)
        kw.setdefault("device", "rtx5090")
        kw.setdefault("client", rec.summary())
        return er.edge_block(**kw)

    def test_metric_names_match_the_milestones_table(self):
        srv = er.LatencyRecorder()
        srv.extend([90.0, 95.0, 100.0])
        b = self.block(server=srv.summary(), vram_peak_gib=5.951,
                       power={"measured": True, "source": "nvidia-smi", "mean_w": 310.5, "max_w": 420.0},
                       budget=eb.fits(eb.apply(FakeTorch())))
        m = b["tracking"]["metrics"]
        self.assertEqual(m["action_latency_ms_p50"], 110.0)
        self.assertAlmostEqual(m["action_latency_ms_p99"], 119.8)
        self.assertEqual(m["server_action_latency_ms_p50"], 95.0)
        self.assertEqual(m["control_hz"], 12.0)
        self.assertEqual(m["vram_peak_gib"], 5.951)
        self.assertEqual((m["power_w"], m["power_w_max"]), (310.5, 420.0))
        self.assertEqual(m["fits_jetson_budget"], 1.0)
        milestones = HERE.parent / "MILESTONES.md"
        if not milestones.is_file():   # a copy with no repo around it
            return
        names = milestones.read_text()
        for name in ("action_latency_ms_p50", "control_hz", "vram_peak_gib", "power_w", "fits_jetson_budget"):
            self.assertIn(f"`{name}`", names, name)

    def test_every_metric_is_tagged_device_and_latency_kind(self):
        b = self.block(vram_peak_gib=6.0)
        self.assertTrue(b["metrics"])
        for name, m in b["metrics"].items():
            self.assertEqual((m["device"], m["latency_kind"]), ("rtx5090", "measured"), name)
        self.assertEqual(b["tracking"]["tags"]["device"], "rtx5090")
        self.assertEqual(b["tracking"]["tags"]["latency_kind"], "measured")

    def test_a_5090_latency_is_never_an_edge_latency_even_under_the_cap(self):
        for budget in (None, eb.fits(eb.apply(FakeTorch()))):
            b = self.block(budget=budget)
            self.assertIs(b["is_edge_latency"], False)
            self.assertEqual(b["tracking"]["tags"]["is_edge_latency"], "false")
            self.assertIn("never to be reported as edge latency", b["note"])
        self.assertIs(self.block(device="jetson-orin-nx-16gb")["is_edge_latency"], True)

    def test_predicted_needs_its_calibration_error(self):
        with self.assertRaises(ValueError):
            self.block(latency_kind="predicted")
        b = self.block(latency_kind="predicted", calibration_error=0.12)
        self.assertEqual(b["tracking"]["tags"]["latency_kind"], "predicted")
        self.assertEqual(b["tracking"]["tags"]["calibration_error"], "0.12")
        with self.assertRaises(ValueError):
            self.block(latency_kind="estimated")
        with self.assertRaises(ValueError):
            self.block(device="")

    def test_fits_is_only_tracked_under_the_budget(self):
        self.assertNotIn("fits_jetson_budget", self.block()["tracking"]["metrics"])
        self.assertIsNone(self.block()["fits_jetson_budget"])
        self.assertEqual(self.block()["tracking"]["tags"]["edge_budget"], "false")
        no = eb.does_not_fit(eb.apply(FakeTorch()), OutOfMemoryError("CUDA out of memory"), "load")
        b = er.edge_block(device="rtx5090", budget=no)
        self.assertEqual(b["tracking"]["metrics"], {"fits_jetson_budget": 0.0})
        self.assertIs(b["fits_jetson_budget"], False)
        self.assertEqual(b["tracking"]["tags"]["edge_budget"], "true")

    def test_unmeasured_power_is_not_tracked(self):
        b = self.block(power={"measured": False, "source": "nvidia-smi", "samples": 0})
        self.assertNotIn("power_w", b["tracking"]["metrics"])
        self.assertNotIn("power_source", b["tracking"]["tags"])

    def test_track_args_from_a_summary_or_a_bare_block(self):
        b = self.block(vram_peak_gib=6.0)
        args = er.track_args({"edge": b, "other": 1})
        self.assertEqual(args, er.track_args(b))
        self.assertIn("--metric=action_latency_ms_p50=110.0", args)
        self.assertIn("--tag=device=rtx5090", args)
        self.assertIn("--tag=latency_kind=measured", args)
        self.assertEqual(er.track_args({}), [])

    def test_cli_prints_track_args(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "summary.json")
            with open(path, "w") as fh:
                json.dump({"edge": self.block()}, fh)
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(er.main(["track-args", path]), 0)
            self.assertIn("--tag=device=rtx5090", out.getvalue().splitlines())
            with redirect_stderr(io.StringIO()):
                self.assertEqual(er.main(["track-args", os.path.join(tmp, "nope.json")]), 1)
                self.assertEqual(er.main(["bogus"]), 2)

    def test_device_label(self):
        none = "/nonexistent/nv_tegra_release"
        self.assertEqual(er.detect_device("NVIDIA GeForce RTX 5090", {}, none), "rtx5090")
        self.assertEqual(er.detect_device(None, {}, none), "cpu")
        self.assertEqual(er.detect_device("NVIDIA RTX A6000", {}, none), "nvidia-rtx-a6000")
        self.assertEqual(er.detect_device("x", {"BRAINSTACK_EDGE_DEVICE": "jetson-orin-nx-16gb"}, none),
                         "jetson-orin-nx-16gb")
        with tempfile.NamedTemporaryFile() as tegra:
            self.assertEqual(er.detect_device("Orin (nvgpu)", {}, tegra.name), "jetson")


# --------------------------------------------------------------------------- #
# 4. power: nvidia-smi sampler, tegrastats parser
# --------------------------------------------------------------------------- #
class PowerTest(unittest.TestCase):
    def test_nvidia_smi_output_parsing(self):
        self.assertEqual(er.parse_nvidia_smi_power("312.45\n"), [312.45])
        self.assertEqual(er.parse_nvidia_smi_power("312.45 W\n88.10 W\n"), [312.45, 88.10])
        self.assertEqual(er.parse_nvidia_smi_power("[N/A]\n\n[Not Supported]\n"), [])

    def test_sampler_mean_max_from_a_canned_runner(self):
        readings = iter(["100.0\n", "300.0\n", "[N/A]\n", "200.0\n"])
        sampler = er.NvidiaSmiPowerSampler(runner=lambda index: next(readings))
        for _ in range(4):
            sampler.sample_once()
        s = sampler.summary()
        self.assertTrue(s["measured"])
        self.assertEqual((s["samples"], s["errors"]), (3, 1))
        self.assertEqual((s["mean_w"], s["max_w"], s["min_w"]), (200.0, 300.0, 100.0))
        self.assertEqual(s["source"], "nvidia-smi")
        self.assertIn("whole GPU", s["scope"])

    def test_sampler_without_nvidia_smi_is_unmeasured_not_invented(self):
        def missing(index):
            raise FileNotFoundError("nvidia-smi")

        sampler = er.NvidiaSmiPowerSampler(runner=missing)
        sampler.sample_once()
        s = sampler.summary()
        self.assertFalse(s["measured"])
        self.assertEqual(s["errors"], 1)
        self.assertNotIn("mean_w", s)

    def test_sampler_thread_starts_and_stops(self):
        seen = threading.Event()

        def runner(index):
            seen.set()
            return "250.0\n"

        sampler = er.NvidiaSmiPowerSampler(interval_s=0.01, runner=runner).start()
        self.assertTrue(seen.wait(5))
        s = sampler.stop()
        self.assertTrue(s["measured"])
        self.assertEqual(s["mean_w"], 250.0)

    def test_tegrastats_orin_line(self):
        line = (FIXTURES / "tegrastats_orin_nx.log").read_text().splitlines()[1]
        row = er.parse_tegrastats_line(line)
        self.assertEqual((row["ram_used_mb"], row["ram_total_mb"]), (6543, 15656))
        self.assertEqual(row["gr3d_percent"], 45)
        self.assertEqual(row["timestamp"], "11-12-2026 10:15:01")
        self.assertEqual(row["power_rail"], "VDD_IN")
        self.assertAlmostEqual(row["power_w"], 9.512)
        self.assertEqual(row["rails_mw"]["VDD_CPU_GPU_CV"], {"current_mw": 3200, "average_mw": 1901})
        self.assertEqual(sorted(row["rails_mw"]), ["VDD_CPU_GPU_CV", "VDD_IN", "VDD_SOC"])  # RAM/SWAP are not rails
        self.assertEqual(row["temperatures_c"]["gpu"], 45.8)
        self.assertEqual(row["swap_used_mb"], 0)

    def test_tegrastats_orin_log_summary(self):
        s = er.summarize_tegrastats((FIXTURES / "tegrastats_orin_nx.log").read_text().splitlines())
        self.assertTrue(s["measured"])
        self.assertEqual((s["samples"], s["power_samples"]), (5, 5))   # the junk line is skipped
        self.assertEqual(s["mean_w"], 11.9)                           # (5104+9512+14893+15120+14871)/5 mW
        self.assertEqual((s["max_w"], s["min_w"]), (15.12, 5.104))
        self.assertEqual((s["ram_peak_mb"], s["ram_peak_gib"], s["ram_total_mb"]), (10240, 10.0, 15656))
        self.assertEqual(s["gr3d_mean_percent"], 67.8)
        self.assertEqual((s["power_rail"], s["source"]), ("VDD_IN", "tegrastats"))
        self.assertEqual((s["first_timestamp"], s["last_timestamp"]),
                         ("11-12-2026 10:15:00", "11-12-2026 10:15:04"))

    def test_tegrastats_legacy_rails_without_units(self):
        lines = (FIXTURES / "tegrastats_legacy_nano.log").read_text().splitlines()
        row = er.parse_tegrastats_line(lines[1])
        self.assertEqual(row["power_rail"], "POM_5V_IN")
        self.assertAlmostEqual(row["power_w"], 5.12)
        self.assertIsNone(row["timestamp"])
        self.assertEqual(row["gr3d_percent"], 76)
        s = er.summarize_tegrastats(lines)
        self.assertEqual((s["mean_w"], s["max_w"], s["ram_peak_mb"]), (4.584, 6.1, 2700))

    def test_tegrastats_non_samples(self):
        self.assertIsNone(er.parse_tegrastats_line("tegrastats: not a sample"))
        self.assertIsNone(er.parse_tegrastats_line(""))
        self.assertEqual(er.summarize_tegrastats(["junk", ""]),
                         {"measured": False, "source": "tegrastats", "samples": 0})
        no_rail = er.parse_tegrastats_line("RAM 100/200MB CPU [1%@1]")
        self.assertIsNone(no_rail["power_w"])
        self.assertFalse(er.summarize_tegrastats(["RAM 100/200MB CPU [1%@1]"])["measured"])

    def test_power_feeds_the_edge_block(self):
        s = er.summarize_tegrastats((FIXTURES / "tegrastats_orin_nx.log").read_text().splitlines())
        b = er.edge_block(device="jetson-orin-nx-16gb", power=s, vram_peak_gib=s["ram_peak_gib"])
        self.assertEqual(b["tracking"]["metrics"]["power_w"], 11.9)
        self.assertEqual(b["tracking"]["tags"]["power_source"], "tegrastats")
        self.assertIs(b["is_edge_latency"], True)


# --------------------------------------------------------------------------- #
# 5. the bind refusal
# --------------------------------------------------------------------------- #
class BindTest(unittest.TestCase):
    def test_default_is_loopback(self):
        args = serve_policy.parse_args(["--policy", "/x"])
        self.assertEqual(args.host, "127.0.0.1")
        self.assertFalse(args.allow_any_interface)
        self.assertEqual(serve_policy.resolve_bind(args.host), "127.0.0.1")

    def test_bind_and_its_old_name(self):
        self.assertEqual(serve_policy.parse_args(["--policy", "/x", "--bind", "192.168.8.20"]).host, "192.168.8.20")
        self.assertEqual(serve_policy.parse_args(["--policy", "/x", "--host", "100.64.0.7"]).host, "100.64.0.7")

    def test_lan_and_tailnet_addresses_are_allowed(self):
        for addr in ("127.0.0.1", "192.168.8.20", "100.101.102.103", "10.10.10.2"):
            self.assertEqual(serve_policy.resolve_bind(addr), addr)

    def test_every_interface_is_refused_without_the_explicit_flag(self):
        for addr in ("0.0.0.0", "*", "::", "[::]", "", " 0.0.0.0 "):
            with self.assertRaises(serve_policy.BindRefused, msg=repr(addr)) as ctx:
                serve_policy.resolve_bind(addr)
            self.assertIn("--allow-any-interface", str(ctx.exception))
            self.assertIn("Funnel", str(ctx.exception))

    def test_the_explicit_flag_allows_it(self):
        self.assertEqual(serve_policy.resolve_bind("0.0.0.0", allow_any=True), "0.0.0.0")
        args = serve_policy.parse_args(["--policy", "/x", "--bind", "0.0.0.0", "--allow-any-interface"])
        self.assertEqual(serve_policy.resolve_bind(args.host, args.allow_any_interface), "0.0.0.0")

    def test_main_refuses_before_any_model_or_torch_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            for d in ("policy", "backbone"):
                os.makedirs(os.path.join(tmp, d))
                Path(tmp, d, "config.json").write_text("{}")
            err = io.StringIO()
            had_torch = "torch" in sys.modules
            with redirect_stderr(err), redirect_stdout(io.StringIO()):
                rc = serve_policy.main(["--policy", os.path.join(tmp, "policy"),
                                        "--backbone", os.path.join(tmp, "backbone"), "--bind", "0.0.0.0"])
            self.assertEqual(rc, 2)
            self.assertIn("REFUSED", err.getvalue())
            self.assertEqual("torch" in sys.modules, had_torch)


# --------------------------------------------------------------------------- #
# 6. the server's request path under the budget
# --------------------------------------------------------------------------- #
class ServedPolicyTest(unittest.TestCase):
    def served(self, policy, budget=True, **kw):
        b = eb.apply(FakeTorch()) if budget else None
        return serve_policy.ServedPolicy(policy, description={"policy": "/stub"}, budget=b, **kw)

    def test_info_reports_the_budget_and_fits_after_a_good_request(self):
        served = self.served(StubPolicy())
        action, meta = served.get_action(observation())
        self.assertEqual(action, {"x": "chunk"})
        self.assertIn("server_latency_ms", meta)
        info = served.info()
        self.assertTrue(info["edge_budget"]["enabled"])
        self.assertIs(info["edge_budget"]["fits_jetson_budget"], True)
        self.assertEqual(info["edge_budget"]["cap_gib"], 12.5)

    def test_without_the_flag_nothing_is_capped_or_claimed(self):
        served = self.served(StubPolicy(), budget=False)
        served.get_action(observation(4))   # a batch is fine outside the budget
        self.assertEqual(served.info()["edge_budget"], {"enabled": False, "fits_jetson_budget": None})

    def test_a_batch_is_refused_under_the_budget(self):
        policy = StubPolicy()
        served = self.served(policy)
        with self.assertRaises(eb.BatchNotOne):
            served.get_action(observation(2))
        self.assertEqual(policy.calls, 0)
        self.assertEqual(served.errors, 1)
        self.assertIs(served.info()["edge_budget"]["fits_jetson_budget"], True)  # a refusal is not an OOM

    def test_an_oom_on_a_request_flips_fits_for_good_and_is_not_retried(self):
        policy = StubPolicy(raises=OutOfMemoryError("CUDA out of memory. Tried to allocate 1.2 GiB"))
        seen = []
        served = self.served(policy, on_does_not_fit=seen.append)
        with redirect_stdout(io.StringIO()) as out, self.assertRaises(OutOfMemoryError):
            served.get_action(observation())
        self.assertEqual(policy.calls, 1)                       # one attempt
        budget = served.info()["edge_budget"]
        self.assertIs(budget["fits_jetson_budget"], False)
        self.assertEqual(budget["oom"]["stage"], "get_action")
        self.assertFalse(budget["retried_with_larger_cap"])
        self.assertEqual(seen, [budget])
        self.assertIn("EDGE_BUDGET_DOES_NOT_FIT", out.getvalue())
        policy.raises = None
        served.get_action(observation())                        # a later success does not un-record it
        self.assertIs(served.info()["edge_budget"]["fits_jetson_budget"], False)

    def test_one_request_at_a_time(self):
        gate, inside = threading.Event(), threading.Event()

        class Slow(StubPolicy):
            def get_action(self, observation, options=None):
                inside.set()
                gate.wait(10)
                return super().get_action(observation, options)

        served = self.served(Slow())
        first = threading.Thread(target=served.get_action, args=(observation(),))
        first.start()
        self.assertTrue(inside.wait(5))
        with self.assertRaises(eb.Busy):
            served.get_action(observation())
        gate.set()
        first.join(10)
        self.assertEqual(served.requests_served, 1)

    def test_power_summary_is_exposed(self):
        sampler = er.NvidiaSmiPowerSampler(runner=lambda i: "305.0\n")
        sampler.sample_once()
        info = self.served(StubPolicy(), power=sampler).info()
        self.assertEqual(info["power"]["mean_w"], 305.0)


# --------------------------------------------------------------------------- #
# 7. eval_libero: remote-server mode and chunk timing
# --------------------------------------------------------------------------- #
class FakeClient:
    def __init__(self):
        self.sent = []
        self.resets = 0

    def info(self):
        return {"modality": {"video": ["image", "wrist_image"], "state": ["x", "gripper"],
                             "action": ["x", "gripper"], "language": ["annotation.human.action.task_description"]},
                "action_horizon": 16, "device_label": "rtx5090"}

    def get_modality_config(self):
        return {"action": {"delta_indices": list(range(16)), "modality_keys": ["x", "gripper"]},
                "video": {"delta_indices": [0], "modality_keys": ["image", "wrist_image"]},
                "state": {"delta_indices": [0], "modality_keys": ["x", "gripper"]}}

    def get_action(self, observation, options=None):
        self.sent.append(observation)
        return {"x": "X", "gripper": "G"}, {"server_latency_ms": 120.0 + len(self.sent)}

    def reset(self, options=None):
        self.resets += 1
        return {"reset": self.resets}


class EvalRemoteTest(unittest.TestCase):
    def test_default_is_the_in_process_policy(self):
        args = eval_libero.parse_args(["--policy", "/x"])
        self.assertIsNone(eval_libero.remote_endpoint(args))
        self.assertEqual((args.host, args.port), (None, None))

    def test_host_defaults_to_loopback_and_port_to_8604(self):
        self.assertEqual(eval_libero.remote_endpoint(eval_libero.parse_args(["--port", "8605"])),
                         ("127.0.0.1", 8605))
        self.assertEqual(eval_libero.remote_endpoint(eval_libero.parse_args(["--host", "192.168.8.77"])),
                         ("192.168.8.77", 8604))
        self.assertEqual(eval_libero.remote_endpoint(
            eval_libero.parse_args(["--host", "100.64.0.9", "--port", "9000", "--edge-budget"])),
            ("100.64.0.9", 9000))

    def test_remote_sim_policy_translates_like_upstreams_sim_wrapper(self):
        client = FakeClient()
        srv = er.LatencyRecorder()
        policy = eval_libero.RemoteSimPolicy(client, server_recorder=srv)
        flat = {"video.image": "IMG", "video.wrist_image": "WRIST", "state.x": "SX", "state.gripper": "SG",
                "annotation.human.action.task_description": ("put the bowl on the plate",)}
        action, meta = policy.get_action(flat)
        self.assertEqual(client.sent[0], {
            "video": {"image": "IMG", "wrist_image": "WRIST"},
            "state": {"x": "SX", "gripper": "SG"},
            "language": {"annotation.human.action.task_description": [["put the bowl on the plate"]]}})
        self.assertEqual(action, {"action.x": "X", "action.gripper": "G"})
        self.assertEqual(srv.values, [121.0])
        mc = policy.get_modality_config()
        self.assertEqual(len(mc["action"].delta_indices), 16)       # what PolicyHorizonSpec reads
        self.assertEqual(list(mc["video"].delta_indices), [0])
        self.assertEqual(policy.reset(), {"reset": 1})

    def test_language_batches(self):
        self.assertEqual(eval_libero._language_batch("one"), ["one"])
        self.assertEqual(eval_libero._language_batch(("a", "b")), ["a", "b"])

        class NdLike:
            def reshape(self, *_):
                return self

            def tolist(self):
                return ["from array"]

        self.assertEqual(eval_libero._language_batch(NdLike()), ["from array"])

    def test_timed_policy_records_every_chunk_and_the_closed_loop_span(self):
        ticks = iter([0.0, 0.150, 1.0, 1.160, 4.0])   # get_action 150 ms, later 160 ms, span closed at t=4
        rec = er.LatencyRecorder()
        timed = eval_libero.TimedPolicy(StubPolicy(), rec, clock=lambda: next(ticks))
        timed.mark()
        timed.get_action({})
        timed.get_action({})
        timed.close_span(16)
        s = rec.summary()
        self.assertEqual(s["count"], 2)
        self.assertAlmostEqual(s["p50_ms"], 155.0)
        self.assertEqual(s["control_hz"], 4.0)        # 16 actions over the 4 s since the first chunk
        self.assertEqual(timed.reset(), {})
        self.assertEqual(timed.calls, 2)              # attributes fall through to the wrapped policy

    def test_timed_policy_passes_ooms_through_for_the_budget_to_judge(self):
        timed = eval_libero.TimedPolicy(StubPolicy(raises=OutOfMemoryError("CUDA out of memory")),
                                        er.LatencyRecorder())
        with self.assertRaises(OutOfMemoryError) as ctx:
            timed.get_action({})
        self.assertTrue(eb.is_oom(ctx.exception))


# --------------------------------------------------------------------------- #
# 8. the reasoner: load under the cap, the loop's edge summary
# --------------------------------------------------------------------------- #
class ReasonerBudgetTest(unittest.TestCase):
    def setUp(self):
        import subgoal_plan as sp

        self.sp = sp
        self.tmp = tempfile.mkdtemp(prefix="edge_reasoner_")
        self.addCleanup(__import__("shutil").rmtree, self.tmp, True)
        self.model = os.path.join(self.tmp, "model")
        os.makedirs(self.model)
        Path(self.model, "config.json").write_text("{}")
        self.torch = types.ModuleType("torch")
        self.torch.cuda = FakeCuda()
        self._saved = (sys.modules.get("torch"), sp.Planner, os.environ.get("BRAINSTACK_GROOT_DIR"))
        sys.modules["torch"] = self.torch
        os.environ["BRAINSTACK_GROOT_DIR"] = str(HERE)
        self.addCleanup(self.restore)

    def restore(self):
        torch, planner, groot_dir = self._saved
        if torch is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = torch
        self.sp.Planner = planner
        if groot_dir is None:
            os.environ.pop("BRAINSTACK_GROOT_DIR", None)
        else:
            os.environ["BRAINSTACK_GROOT_DIR"] = groot_dir

    def fake_planner(self, gib: float):
        cuda = self.torch.cuda

        class FakePlanner:
            revision = None
            parameters_b, load_seconds, transformers = 2.0, 1.0, "test"

            def __init__(self, model_dir, device, max_new_tokens):
                cuda.allocate(gib)
                self.edge_budget = {"enabled": False, "fits_jetson_budget": None}

        self.sp.Planner = FakePlanner

    def load(self, **kw):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
            try:
                return self.sp.load_planner(self.model, "cuda", 64, **kw), err
            except SystemExit as exc:
                return exc, err

    def test_the_cap_is_set_before_the_reasoner_loads(self):
        self.fake_planner(4.06)                                   # the measured smoke footprint
        planner, _ = self.load(edge_budget=True)
        self.assertEqual([e[0] for e in self.torch.cuda.events], ["cap", "alloc"])
        self.assertEqual(self.torch.cuda.events[0], ("cap", 0.390625, 0))
        self.assertTrue(planner.edge_budget["enabled"])
        self.assertIs(planner.edge_budget["fits_jetson_budget"], True)
        self.assertEqual(planner.edge_budget["device_label"], "rtx5090")

    def test_without_the_flag_no_cap_is_set(self):
        self.fake_planner(4.06)
        planner, _ = self.load()
        self.assertEqual([e[0] for e in self.torch.cuda.events], ["alloc"])
        self.assertFalse(planner.edge_budget["enabled"])

    def test_a_load_oom_under_the_cap_is_recorded_and_exits_3(self):
        self.fake_planner(14.0)
        record_path = os.path.join(self.tmp, "out", "edge_budget_reasoner.json")
        exc, err = self.load(edge_budget=True, edge_record=record_path)
        self.assertIsInstance(exc, SystemExit)
        self.assertEqual(exc.code, eb.EXIT_DOES_NOT_FIT)
        self.assertIn("EDGE_BUDGET_DOES_NOT_FIT", err.getvalue())
        record = json.loads(Path(record_path).read_text())
        self.assertIs(record["fits_jetson_budget"], False)
        self.assertEqual(record["oom"]["stage"], "load")
        self.assertEqual(record["edge"]["tracking"]["metrics"], {"fits_jetson_budget": 0.0})
        self.assertEqual(record["edge"]["device"], "rtx5090")
        self.assertEqual(len([e for e in self.torch.cuda.events if e[0] == "cap"]), 1)    # never raised
        self.assertEqual(len([e for e in self.torch.cuda.events if e[0] == "alloc"]), 1)  # never retried

    def test_the_same_oom_without_the_flag_is_a_plain_error(self):
        self.torch.cuda.total = 8 * GIB
        self.fake_planner(14.0)
        with redirect_stdout(io.StringIO()), self.assertRaises(OutOfMemoryError):
            self.sp.load_planner(self.model, "cuda", 64)

    def test_the_budget_needs_cuda(self):
        self.torch.cuda.available = False
        self.fake_planner(1.0)
        exc, err = self.load(edge_budget=True)
        self.assertEqual(exc.code, 1)
        self.assertIn("--edge-budget needs the reasoner on a CUDA device", err.getvalue())

    def test_an_oom_while_generating_is_does_not_fit_only_under_the_budget(self):
        self.fake_planner(4.0)
        planner, _ = self.load(edge_budget=True)
        record = self.sp.planner_oom(planner, OutOfMemoryError("CUDA out of memory"))
        self.assertIs(record["fits_jetson_budget"], False)
        self.assertEqual(record["oom"]["stage"], "generate")
        self.assertIsNone(self.sp.planner_oom(planner, ValueError("bad json")))
        plain, _ = self.load()
        self.assertIsNone(self.sp.planner_oom(plain, OutOfMemoryError("CUDA out of memory")))


class LoopEdgeSummaryTest(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault("BRAINSTACK_GROOT_DIR", str(HERE))
        import loop_libero as ll

        self.ll = ll
        self.records = [
            {"policy_latencies_ms": [400.0, 150.0, 152.0], "server_latencies_ms": [380.0, 130.0, 131.0],
             "steps": 24, "loop_s": 2.0},
            {"policy_latencies_ms": [151.0, 149.0], "server_latencies_ms": [129.0, 128.0], "steps": 16, "loop_s": 2.0},
        ]
        self.budget = eb.fits(eb.apply(FakeTorch()))
        self.info = {"device_label": "rtx5090", "vram": {"measured": True, "peak_allocated_gib": 5.951},
                     "edge_budget": self.budget,
                     "power": {"measured": True, "source": "nvidia-smi", "mean_w": 280.0, "max_w": 390.0}}

    def test_pooled_percentiles_hz_vram_power_and_tags(self):
        edge = self.ll.edge_summary(self.records, self.info, self.info,
                                    {"reasoner": {"edge_budget": self.budget}}, warmup=1)
        m = edge["tracking"]["metrics"]
        self.assertEqual(m["action_latency_ms_p50"], 150.5)       # [150, 152, 151, 149] after the warm-up chunk
        self.assertEqual(m["server_action_latency_ms_p50"], 129.5)
        self.assertEqual(m["control_hz"], 10.0)                   # 40 steps / 4 s
        self.assertEqual(m["vram_peak_gib"], 5.951)
        self.assertEqual(m["power_w"], 280.0)
        self.assertEqual(m["fits_jetson_budget"], 1.0)
        self.assertEqual(edge["tracking"]["tags"]["device"], "rtx5090")
        self.assertIs(edge["is_edge_latency"], False)
        self.assertEqual(edge["latency_chunks"], 4)

    def test_a_reasoner_that_did_not_fit_fails_the_row(self):
        bad = eb.does_not_fit(eb.apply(FakeTorch()), OutOfMemoryError("CUDA out of memory"), "load")
        edge = self.ll.edge_summary(self.records, self.info, self.info, {"reasoner": {"edge_budget": bad}})
        self.assertIs(edge["fits_jetson_budget"], False)
        self.assertEqual(edge["tracking"]["metrics"]["fits_jetson_budget"], 0.0)

    def test_no_budget_no_fits_claim(self):
        info = {**self.info, "edge_budget": eb.disabled()}
        edge = self.ll.edge_summary(self.records, info, info, {"reasoner": {}})
        self.assertIsNone(edge["fits_jetson_budget"])
        self.assertNotIn("fits_jetson_budget", edge["tracking"]["metrics"])

    def test_the_flag_reaches_the_parser_and_the_dry_run(self):
        args = self.ll.parse_args(["--output", "/tmp/x", "--edge-budget", "--edge-warmup", "3"])
        self.assertTrue(args.edge_budget)
        cfg = self.ll.resolved_config(args)
        self.assertEqual(cfg["edge_budget"]["enabled"], True)
        self.assertEqual(cfg["edge_budget"]["latency_warmup_chunks"], 3)
        self.assertFalse(self.ll.parse_args(["--output", "/tmp/x"]).edge_budget
                         and not eb.env_enabled())


if __name__ == "__main__":
    unittest.main(verbosity=1)
