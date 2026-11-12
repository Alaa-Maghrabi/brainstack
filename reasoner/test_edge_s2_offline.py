#!/usr/bin/env python3
"""Offline tests of reasoner/edge_s2.py (E0(b')): which frame a judge call maps to, the
re-plan / co-resident selections, the confusion matrix, latency and token-rate maths, the
cap probe on a fake torch, the nvidia-smi log parser, the co-residency report and the
tracked-run arguments. Host python3, stdlib only, no GPU.

    python3 reasoner/test_edge_s2_offline.py
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "groot"))

import edge_budget as eb  # noqa: E402
import edge_recorder as er  # noqa: E402
import edge_s2 as s2  # noqa: E402


def episode(stem, arm, calls, replans=(), success=False):
    return {"_stem": stem, "arm": arm, "task_id": 3, "instruction": "put the bowl on the plate",
            "video": f"videos/{stem}.mp4", "success": success,
            "judge": {"enabled": True, "calls": [
                {"step": s, "reasons": ["episode_end"] if end else ["every_k_chunks"], "valid": True,
                 "achieved": False, "info_success": ok, "after_injection": False, "latency_ms": 540.0}
                for s, ok, end in calls]},
            "replans": [{"step": s, "latency_ms": 1100.0} for s in replans]}


def call(key, achieved, truth, valid=True, v1=False, **kw):
    return {"key": key, "valid": valid, "achieved": achieved if valid else None, "info_success": truth,
            "v1": {"valid": True, "achieved": v1}, "task_id": 0, "final": truth, **kw}


class FramesTest(unittest.TestCase):
    def setUp(self):
        self.rows = s2.collect_calls([
            episode("task03_seed7_judge_control", "judge_control", [(32, False, False), (187, True, True)],
                    success=True),
            episode("task03_seed7_judge_replan", "judge_replan",
                    [(32, False, False), (96, False, False), (300, False, True)], replans=[96]),
            {"_stem": "task03_seed7_flat_failure", "arm": "flat_failure", "judge": {"enabled": False}},
        ])

    def test_frame_index_is_step_minus_one(self):
        by = {r["key"]: r for r in self.rows}
        self.assertEqual(len(self.rows), 5)
        r = by["task03_seed7_judge_control_step187"]
        self.assertEqual((r["frame_index"], r["final"], r["info_success"]), (186, True, True))
        self.assertEqual(by["task03_seed7_judge_replan_step300"]["frame_index"], 299)

    def test_replan_frame_is_marked(self):
        marked = [r["key"] for r in self.rows if r["v1_replan"]]
        self.assertEqual(marked, ["task03_seed7_judge_replan_step096"])
        self.assertEqual(self.rows[[r["key"] for r in self.rows].index(marked[0])]["v1_replan_latency_ms"], 1100.0)

    def test_step_zero_call_is_dropped(self):
        rows = s2.collect_calls([episode("e", "judge_control", [(0, False, False), (8, False, True)])])
        self.assertEqual([r["step"] for r in rows], [8])

    def test_select_replan_keeps_source_replans_and_never_a_success_frame(self):
        sel = s2.select_replan(self.rows, 3)
        self.assertEqual(sel[0]["key"], "task03_seed7_judge_replan_step096")
        self.assertEqual(len(sel), 3)
        self.assertFalse(any(r["info_success"] for r in sel))
        self.assertEqual(len({r["key"] for r in sel}), 3)

    def test_select_coresident_keeps_every_success_frame(self):
        sel = s2.select_coresident(self.rows, 2)
        self.assertEqual(len(sel), 2)
        self.assertEqual(sum(1 for r in sel if r["info_success"]), 1)
        self.assertEqual(len(s2.select_coresident(self.rows, 100)), 5)

    def test_spread(self):
        rows = [{"i": i} for i in range(10)]
        self.assertEqual([r["i"] for r in s2.spread(rows, 5)], [0, 2, 4, 6, 8])
        self.assertEqual(s2.spread(rows, 0), [])
        self.assertEqual(len(s2.spread(rows, 50)), 10)


class StatsTest(unittest.TestCase):
    def test_confusion_counts_and_rates(self):
        calls = ([call(f"tp{i}", True, True) for i in range(2)] + [call(f"fn{i}", False, True) for i in range(3)]
                 + [call("fp", True, False)] + [call(f"tn{i}", False, False) for i in range(13)]
                 + [call("bad", None, True, valid=False)])
        cm = s2.confusion(calls)
        self.assertEqual((cm["tp"], cm["fp"], cm["tn"], cm["fn"], cm["invalid"]), (2, 1, 13, 3, 1))
        self.assertEqual((cm["calls"], cm["valid"], cm["positives"], cm["negatives"]), (20, 19, 5, 14))
        self.assertAlmostEqual(cm["recall"], 0.4)
        self.assertAlmostEqual(cm["precision"], round(2 / 3, 4))
        self.assertAlmostEqual(cm["accuracy"], round(15 / 19, 4))
        self.assertAlmostEqual(cm["always_no_accuracy"], round(14 / 19, 4))

    def test_confusion_of_a_judge_that_never_says_yes(self):
        cm = s2.confusion([call("a", False, True), call("b", False, False)])
        self.assertEqual((cm["tp"], cm["fn"], cm["recall"], cm["precision"]), (0, 1, 0.0, None))
        self.assertEqual(cm["accuracy"], cm["always_no_accuracy"])

    def test_confusion_empty(self):
        cm = s2.confusion([])
        self.assertEqual((cm["valid"], cm["accuracy"], cm["recall"]), (0, None, None))

    def test_v1_agreement(self):
        a = s2.v1_agreement([call("same", False, False), call("diff", True, True), call("bad", None, True, valid=False)])
        self.assertEqual((a["compared"], a["same"], a["differ"], a["differ_keys"]), (2, 1, 1, ["diff"]))

    def test_percentile_matches_the_edge_recorder(self):
        xs = [512.3, 498.0, 601.7, 530.1, 2040.9, 520.0, 515.5]
        for q in (0, 50, 90, 99, 100):
            self.assertAlmostEqual(s2.percentile(xs, q), er.percentile(xs, q))
        st = s2.latency_stats(xs)
        self.assertEqual((st["count"], st["p50_ms"], st["max_ms"]), (7, 520.0, 2040.9))
        self.assertIsNone(s2.latency_stats([])["p50_ms"])

    def test_tokens_per_s_is_total_tokens_over_total_generate_time(self):
        calls = [{"generate_ms": 500.0, "new_tokens": 30}, {"generate_ms": 1500.0, "new_tokens": 90}]
        self.assertEqual(s2.tokens_per_s(calls), 60.0)
        self.assertIsNone(s2.tokens_per_s([]))

    def test_merge_power(self):
        p = s2.merge_power({"samples_w": [100.0, 200.0]}, {"samples_w": [300.0]}, {})
        self.assertEqual((p["samples"], p["mean_w"], p["max_w"], p["measured"]), (3, 200.0, 300.0, True))
        self.assertFalse(s2.merge_power({}, None)["measured"])


class _OOM(RuntimeError):
    pass


_OOM.__name__ = "OutOfMemoryError"


class FakeTorch:
    """torch.cuda with a 32 GiB device, `allocated` bytes held and an optional per-process cap."""

    uint8 = "uint8"

    def __init__(self, allocated_gib=4.0, other_gib=0.0, capped=True):
        self.total = 32 * 2**30
        self.allocated = int(allocated_gib * 2**30)
        self.other = int(other_gib * 2**30)
        self.cap = int(eb.FRACTION * self.total) if capped else None
        self.cuda = self

    def synchronize(self):
        pass

    def empty_cache(self):
        pass

    def mem_get_info(self):
        return self.total - self.allocated - self.other, self.total

    def memory_allocated(self):
        return self.allocated

    def empty(self, n, dtype=None, device=None):
        if self.cap is not None and self.allocated + n > self.cap:
            raise _OOM("CUDA out of memory. Tried to allocate")
        if n > self.total - self.allocated - self.other:
            raise _OOM("CUDA out of memory (device)")
        return object()


class CapProbeTest(unittest.TestCase):
    def test_cap_binds_when_the_block_is_refused_with_room_on_the_device(self):
        p = s2.cap_probe(FakeTorch(), {"enabled": True}, eb)
        self.assertTrue(p["oom"] and p["device_had_room"] and p["cap_binds"])
        self.assertAlmostEqual(p["cap_gib"], 12.5)
        self.assertAlmostEqual(p["would_reach_gib"], 13.5)

    def test_no_cap_means_the_probe_allocates(self):
        p = s2.cap_probe(FakeTorch(capped=False), {"enabled": False}, eb)
        self.assertFalse(p["oom"] or p["cap_binds"])

    def test_an_oom_on_a_full_device_does_not_prove_the_cap(self):
        p = s2.cap_probe(FakeTorch(other_gib=25.0), {"enabled": True}, eb)
        self.assertTrue(p["oom"])
        self.assertFalse(p["device_had_room"] or p["cap_binds"])


SMI_LOG = """\
100 baseline gpu 620, 32607
100 baseline app 900, /usr/bin/other, 300
160 server_only gpu 8300, 32607
160 server_only app 900, /usr/bin/other, 300
160 server_only app 4242, python, 7400
200 coresident gpu 12900, 32607
200 coresident app 900, /usr/bin/other, 300
200 coresident app 4242, python, 7400
200 coresident app 5151, python, 4500
202 coresident gpu 13100, 32607
202 coresident app 4242, python, 7600
202 coresident app 5151, python, 4700
garbage line
"""


class CoresidencyTest(unittest.TestCase):
    def setUp(self):
        self.smi = s2.parse_smi_log(SMI_LOG)
        self.serve = {"vram": {"peak_allocated_gib": 5.951}, "edge": {"client_latency": {"p50_ms": 120.0}}}
        self.judge = {"vram": {"peak_allocated_gib": 4.023}, "latency": {"p50_ms": 700.0}, "calls": 300}

    def test_parse_takes_the_max_per_label_and_pid(self):
        co = self.smi["coresident"]
        self.assertEqual((co["gpu_used_mib_max"], co["gpu_total_mib"], co["samples"]), (13100.0, 32607.0, 2))
        self.assertEqual(co["apps"]["4242"]["used_mib_max"], 7600.0)
        self.assertEqual(self.smi["baseline"]["apps"]["900"]["name"], "/usr/bin/other")

    def test_roles_come_from_when_a_pid_first_appears(self):
        rep = s2.coresidency_report(self.smi, self.serve, self.judge)
        self.assertEqual({p["role"] for p in rep["processes"].values()}, {"other", "policy_server", "judge"})
        self.assertEqual(rep["processes"]["5151"]["role"], "judge")
        self.assertAlmostEqual(rep["pair_process_gib"], round(7600 / 1024, 3) + round(4700 / 1024, 3), places=3)
        self.assertAlmostEqual(rep["pair_torch_peak_gib"], 9.974)
        self.assertTrue(rep["informative_only"])

    def test_fits_is_decided_on_the_process_footprint(self):
        rep = s2.coresidency_report(self.smi, self.serve, self.judge)
        self.assertTrue(rep["fits_budget"] and rep["fits_budget_torch"] and rep["fits_budget_process"])
        self.assertIn("per-process", rep["fits_budget_basis"])
        tight = s2.coresidency_report(self.smi, self.serve, self.judge, budget_gib=11.0)
        self.assertTrue(tight["fits_budget_torch"])
        self.assertFalse(tight["fits_budget_process"] or tight["fits_budget"])

    def test_without_per_process_rows_the_whole_gpu_delta_decides(self):
        text = "\n".join(line for line in SMI_LOG.splitlines() if " app " not in line)
        rep = s2.coresidency_report(s2.parse_smi_log(text), self.serve, self.judge)
        self.assertIsNone(rep["pair_process_gib"])
        self.assertAlmostEqual(rep["pair_gpu_used_delta_gib"], round(13100 / 1024, 3) - round(620 / 1024, 3), places=3)
        self.assertTrue(rep["fits_budget"])
        self.assertIn("whole-GPU", rep["fits_budget_basis"])

    def test_no_log_gives_no_process_verdict(self):
        rep = s2.coresidency_report({}, self.serve, self.judge)
        self.assertIsNone(rep["fits_budget"])
        self.assertTrue(rep["fits_budget_torch"])


def summary_doc():
    budget = eb.fits({"enabled": True, "cap_gib": 12.24, "fits_jetson_budget": None})
    power = {"measured": True, "source": "nvidia-smi", "mean_w": 150.0, "max_w": 200.0, "samples": 700}
    lat = {"count": 10, "p50_ms": 560.0, "p99_ms": 640.0}
    block = {"calls": 10, "latency": lat, "generate_latency": {"p50_ms": 545.0, "p99_ms": 620.0},
             "tokens_per_s": 62.0, "new_tokens_mean": 34.0, "invalid": 0, "vram_peak_gib": 4.02, "power": power}
    return {"gate": "E0", "row": "teacher-s2", "precision": "bf16", "source": "/checkpoints/x",
            "judge_max_new_tokens": 96, "fits_jetson_budget": True,
            "reasoner": {"model": "Cosmos-Reason2-2B", "revision": "9ce19a195e42", "max_new_tokens": 512},
            "judge": {**block, "confusion": s2.confusion([call("a", False, True), call("b", False, False)])},
            "replan": dict(block), "cap_probe": {"cap_binds": True},
            "edge": er.edge_block(device="rtx5090", vram_peak_gib=4.02, power=power, budget=budget)}


class TrackingTest(unittest.TestCase):
    def test_tags_and_metrics_of_the_tracked_run(self):
        t = s2.tracking(summary_doc())
        for k, v in {"device": "rtx5090", "latency_kind": "measured", "gate": "E0", "row": "teacher-s2",
                     "is_edge_latency": "false", "edge_budget": "true", "precision": "bf16"}.items():
            self.assertEqual(t["tags"][k], v)
        m = t["metrics"]
        self.assertEqual((m["fits_jetson_budget"], m["judge_latency_ms_p50"], m["replan_latency_ms_p99"]),
                         (1.0, 560.0, 640.0))
        self.assertEqual((m["judge_tp"], m["judge_fn"], m["judge_recall"], m["edge_cap_binds"]), (0, 1, 0.0, 1.0))
        self.assertNotIn("action_latency_ms_p50", m)  # a judge call is not an action chunk
        self.assertNotIn("coresident_fits_budget", m)

    def test_coresidency_metrics_join_when_reported(self):
        doc = summary_doc()
        doc["coresidency"] = {"pair_torch_peak_gib": 9.974, "pair_process_gib": 12.0, "gpu_used_max_gib": 12.8,
                              "fits_budget": True}
        m = s2.tracking(doc)["metrics"]
        self.assertEqual((m["coresident_pair_process_gib"], m["coresident_fits_budget"]), (12.0, 1.0))

    def test_track_args_cli(self):
        doc = summary_doc()
        doc["tracking"] = s2.tracking(doc)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "summary.json")
            with open(path, "w") as fh:
                json.dump(doc, fh)
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(s2.main(["track-args", path]), 0)
        lines = out.getvalue().splitlines()
        self.assertIn("--tag=row=teacher-s2", lines)
        self.assertIn("--tag=device=rtx5090", lines)
        self.assertIn("--metric=judge_latency_ms_p50=560.0", lines)
        self.assertTrue(any(line.startswith("--param=model=") for line in lines))

    def test_missing_frames_json_is_a_precondition(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(s2.main(["measure", "--output", d]), 2)
            self.assertEqual(s2.main(["frames", "--source", d, "--output", d]), 2)


if __name__ == "__main__":
    unittest.main(verbosity=1)
