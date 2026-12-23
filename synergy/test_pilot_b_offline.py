"""Offline (host, numpy, no GPU) checks of Pilot B's table and choice rule (synergy/pilot_b.py, D61).

    python3 synergy/test_pilot_b_offline.py

The run directories are fixtures written here: they say nothing about the simulator.
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from synergy import compound_eval as ce  # noqa: E402
from synergy import compound_policy_run as cpr  # noqa: E402
from synergy import pilot_b as pb  # noqa: E402
from synergy import splits, stats  # noqa: E402

N = 40
SEED0 = splits.seed_for("val", 0)
IDS = [f"s{k:03d}" for k in range(N)]
COMMIT = "abc123abc123"


def policy_of(run: str) -> str:
    return "scripted" if run == "scripted" else f"executor null={run} sha256={pb.CHECKPOINTS[run]}"


def edit_rows(run_dir, change) -> None:
    """Rewrite one run's rows.jsonl with ``change(rows)``."""
    f = Path(run_dir) / "rows.jsonl"
    rows = change([json.loads(x) for x in f.read_text().splitlines()])
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))


def row(k: int, arm: str, success: int, **edit) -> dict:
    out = {
        "start_state_id": IDS[k], "seed": SEED0 + k, "split": "val", "family": ce.FAMILY, "arm": arm,
        "policy_kind": "scripted" if arm == "scripted" else "executor", "success": success,
        "ever": success, "approach_done": 1, "press_at_end": success, "tilt_at_end": success,
        "held_at_end": 1, "steps": 200, "phase_steps": ce.PHASE_STEPS, "tilt_error_deg": 1.0,
        "press_force_n": 10.0, "git_commit": COMMIT, "device": "cuda:0", "policy": "scripted",
    }  # fmt: skip
    return {**out, **edit}


def trace_of(kept, arms=pb.OPERATORS, chunks: int = 2) -> dict:
    """A trace in which the fused chunk is the weighted sum of the single ones."""
    cols = {k: [] for k in ("start_state_id", "arm", "chunk", "executed", "network_calls",
                            "rows_per_call", "weights", "fused", "press", "tilt")}  # fmt: skip
    rng = np.random.default_rng(0)
    for sid in kept:
        for arm in arms:
            for c in range(chunks):
                w = [pb.WEIGHTS[arm][p] for p in pb.PRIMITIVES]
                press, tilt = rng.normal(size=(2, 16, 7)).astype(np.float32)
                cols["start_state_id"].append(sid)
                cols["arm"].append(arm)
                cols["chunk"].append(c)
                cols["executed"].append(16 if c + 1 < chunks else 6)
                cols["network_calls"].append(pb.EULER_STEPS)
                cols["rows_per_call"].append(pb.PASSES[arm] // pb.EULER_STEPS)
                cols["weights"].append(w)
                cols["press"].append(press)
                cols["tilt"].append(tilt)
                cols["fused"].append(w[0] * press + w[1] * tilt)
    return {k: np.array(v) for k, v in cols.items()}


def write_run(root: Path, run: str, wins: dict, dropped=(), **edit) -> Path:
    """One run directory. ``wins``: {arm: set of start numbers that succeed}."""
    d = root / run
    d.mkdir(parents=True)
    arms = ("scripted",) if run == "scripted" else pb.EXECUTOR_ARMS
    kept = [k for k in range(N) if k not in dropped]
    rows = [row(k, a, int(k in wins.get(a, ())), policy=policy_of(run)) for k in kept for a in arms]
    summary = {
        "git_commit": COMMIT, "device": "cuda:0", "split": "val",
        "policy": policy_of(run),
        "start_state_ids": [IDS[k] for k in kept], "arms": list(arms), "rows": len(rows),
        "dropped": [{"start_state_id": IDS[k], "seed": SEED0 + k, "arm": arms[0]} for k in dropped],
    }  # fmt: skip
    if run != "scripted":
        summary["weights"] = pb.WEIGHTS
        np.savez_compressed(d / "fusion.npz", **trace_of([IDS[k] for k in kept]))
    summary.update(edit.pop("summary", {}))
    for r in rows:
        r.update(edit)
    ce.write_rows(d / "rows.jsonl", rows)
    (d / "summary.json").write_text(json.dumps(summary))
    return d


def runs(root, wins=None, dropped=None, **edit) -> dict:
    wins, dropped = wins or {}, dropped or {}
    return {
        r: str(write_run(Path(root), r, wins.get(r, {}), dropped.get(r, ()), **edit.get(r, {})))
        for r in pb.RUNS
    }


def outcomes(**wins) -> dict:
    """{label: outcomes}: the named arms succeed on the first ``wins[label]`` starts of 200."""
    out = {name: np.zeros(200) for name in pb.ARMS}
    for name, k in wins.items():
        out[name.replace("_", "@", 1) if "@" not in name else name][:k] = 1.0
    return out


class Design(unittest.TestCase):
    def test_arms_candidates_and_weights(self):
        self.assertEqual(len(pb.ARMS), 13)
        self.assertEqual(
            pb.CANDIDATES,
            ("F1@dropout", "F1@idle", "F2@dropout", "F2@idle", "F3@dropout", "F3@idle"),
        )
        self.assertEqual(pb.SEQUENCING, ("sequencing@dropout", "sequencing@idle"))
        self.assertEqual(pb.ARMS["F2@idle"], ("idle", "F2"))
        self.assertEqual(pb.ARMS["scripted"], ("scripted", "scripted"))
        self.assertEqual(pb.WEIGHTS["F1"], {"press": 0.5, "tilt": 0.5})  # D62: B1
        self.assertEqual(set(pb.WEIGHTS), set(pb.OPERATORS))
        # with weights that sum to 1, F2 is F1: its weights must not
        self.assertEqual(pb.WEIGHTS["F2"], {"press": 1.0, "tilt": 1.0})
        self.assertEqual(pb.WEIGHTS["F3"], {"press": 1.0, "tilt": 1.0})
        self.assertEqual(pb.PASSES, {"F1": 16, "F2": 24, "F3": 256})
        self.assertEqual((pb.N_BOOT, pb.BOOT_SEED, pb.ALPHA), (10_000, 0, 0.05))

    def test_preference_is_cost_then_the_dropout_null(self):
        self.assertEqual(
            sorted(pb.CANDIDATES[::-1], key=pb.preference),
            ["F1@dropout", "F1@idle", "F2@dropout", "F2@idle", "F3@dropout", "F3@idle"],
        )
        self.assertEqual([pb.passes(a) for a in ("F3@idle", "sequencing@idle", "scripted")],
                         [256, 8, None])  # fmt: skip


class Rule(unittest.TestCase):
    def test_a_clear_winner_that_beats_sequencing_is_chosen(self):
        c = pb.choose(outcomes(**{"F2@idle": 150, "F1@dropout": 20, "sequencing@idle": 30}))
        self.assertEqual((c["best"], c["tied"], c["chosen"]), ("F2@idle", ["F2@idle"], "F2@idle"))
        self.assertTrue(c["chosen_beats_sequencing"])
        self.assertEqual([k for k, v in c["beats_sequencing"].items() if v], ["F2@idle"])
        e = c["against_sequencing"]["F2@idle"]["sequencing@idle"]
        self.assertAlmostEqual(e["risk_difference"], 0.6)
        self.assertEqual((e["b"], e["c"], e["n"]), (120, 0, 200))

    def test_inside_the_interval_the_cheaper_arm_is_preferred(self):
        out = outcomes(**{"F3@idle": 150, "F2@idle": 148, "F2@dropout": 147, "F1@idle": 60})
        out["F2@dropout"] = np.roll(out["F2@dropout"], 3)  # not nested: a real paired spread
        c = pb.choose(out)
        self.assertEqual(c["best"], "F3@idle")
        self.assertEqual(c["tied"], ["F2@dropout", "F2@idle", "F3@idle"])
        self.assertEqual((c["preferred"], c["chosen"]), ("F2@dropout", "F2@dropout"))

    def test_outside_the_interval_the_cheaper_arm_does_not_win(self):
        c = pb.choose(outcomes(**{"F3@dropout": 150, "F1@dropout": 100}))
        self.assertEqual((c["tied"], c["chosen"]), (["F3@dropout"], "F3@dropout"))
        self.assertGreater(c["against_best"]["F1@dropout"]["lo"], 0.0)

    def test_equal_counts_go_to_the_preferred_arm(self):
        c = pb.choose(outcomes(**{"F3@dropout": 90, "F2@idle": 90, "F2@dropout": 90}))
        self.assertEqual((c["best"], c["chosen"]), ("F2@dropout", "F2@dropout"))

    def test_no_fusion_arm_above_sequencing_means_none(self):
        out = outcomes(**{"F2@idle": 60, "sequencing@idle": 55})
        out["sequencing@idle"] = np.roll(out["sequencing@idle"], 30)
        c = pb.choose(out)
        self.assertEqual((c["best"], c["preferred"]), ("F2@idle", "F2@idle"))
        self.assertIsNone(c["chosen"])
        self.assertFalse(any(c["beats_sequencing"].values()))
        zero = pb.choose(outcomes())  # nothing succeeds anywhere: a valid, negative result
        self.assertEqual((zero["best"], zero["chosen"]), ("F1@dropout", None))
        self.assertEqual(len(zero["tied"]), 6)

    def test_sequencing_of_the_other_executor_counts_too(self):
        wins = {"F2@dropout": 100, "sequencing@dropout": 10}
        self.assertEqual(pb.choose(outcomes(**wins))["chosen"], "F2@dropout")
        out = outcomes(**wins, **{"sequencing@idle": 95})
        out["sequencing@idle"] = np.roll(out["sequencing@idle"], 50)
        c = pb.choose(out)
        self.assertFalse(c["beats_sequencing"]["F2@dropout"])
        self.assertIsNone(c["chosen"])

    def test_a_cheaper_tied_arm_is_reported_when_it_does_not_beat_sequencing_itself(self):
        out = outcomes(**{"F3@idle": 40, "F1@dropout": 30, "sequencing@dropout": 22})
        out["F1@dropout"] = np.roll(out["F1@dropout"], 25)
        c = pb.choose(out)
        self.assertEqual((c["best"], c["chosen"]), ("F3@idle", "F1@dropout"))
        self.assertTrue(c["beats_sequencing"]["F3@idle"])
        self.assertFalse(c["chosen_beats_sequencing"])

    def test_the_interval_is_the_one_of_stats(self):
        out = outcomes(**{"F2@idle": 120, "F1@idle": 90})
        want = stats.effect_size(out["F2@idle"], out["F1@idle"], n_boot=10_000, seed=0)
        self.assertEqual(pb.choose(out)["against_best"]["F1@idle"], want._asdict())

    def test_bad_input(self):
        out = outcomes()
        with self.assertRaises(ValueError):
            pb.choose({k: v for k, v in out.items() if k != "sequencing@idle"})
        with self.assertRaises(ValueError):
            pb.choose({**out, "F1@idle": np.zeros(199)})


class Runs(unittest.TestCase):
    WINS = {
        "dropout": {"F2": range(10), "sequencing": range(4), "F1": {0}},
        "idle": {"F2": range(30), "sequencing": range(5)},
        "scripted": {"scripted": range(38)},
    }

    def test_table_choice_and_text(self):
        with tempfile.TemporaryDirectory() as d:
            rep = pb.report(runs(d, self.WINS), "val")
        by = {r["arm"]: r for r in rep["table"]}
        self.assertEqual(list(by), list(pb.ARMS))
        self.assertEqual((rep["starts_asked"], rep["starts_used"]), (N, N))
        self.assertEqual([by[a]["successes"] for a in ("F2@idle", "F2@dropout", "scripted")],
                         [30, 10, 38])  # fmt: skip
        self.assertEqual(by["F2@idle"]["wilson95"], list(stats.wilson_ci(30, N)))
        self.assertEqual(by["F2@idle"]["modes"]["both_missed"], 10)
        self.assertEqual(by["F2@idle"]["vs_sequencing"]["b"], 25)
        self.assertIsNone(by["sequencing@idle"]["vs_sequencing"])
        self.assertIsNone(by["scripted"]["vs_sequencing"])
        self.assertEqual((by["scripted"]["executor"], by["F1@idle"]["executor"]), (None, "idle"))
        self.assertEqual(rep["choice"]["chosen"], "F2@idle")
        self.assertIn("PROVISIONAL", rep["status"])
        self.assertEqual(rep["traced_chunks"]["F3@idle"], 2 * N)
        text = pb.markdown(rep)
        for part in (*pb.ARMS, "CHOSEN: F2@idle (PROVISIONAL", "30/40 (75.0)", "| 256 |"):
            self.assertIn(part, text)
        json.dumps(rep)  # the report is plain data

    def test_a_start_one_run_dropped_is_dropped_for_every_arm(self):
        with tempfile.TemporaryDirectory() as d:
            dirs = runs(d, self.WINS, {"idle": (0,), "scripted": (39,)})
            data = pb.load(dirs, "val")
            rep = pb.report(dirs, "val")
        self.assertEqual(data["ids"], IDS[1:39])
        self.assertEqual(rep["dropped"], {"dropout": [], "idle": ["s000"], "scripted": ["s039"]})
        self.assertEqual({r["episodes"] for r in rep["table"]}, {38})
        by = {r["arm"]: r for r in rep["table"]}
        self.assertEqual((by["F2@dropout"]["successes"], by["F1@dropout"]["successes"]), (9, 0))
        self.assertEqual(rep["overlap"]["F2@dropout"]["chunks"], 2 * 38)
        for name in pb.ARMS:
            self.assertEqual([r["start_state_id"] for r in pb.arm_rows(data, name)], IDS[1:39])

    def test_more_dropped_than_the_cap_is_no_result(self):
        self.assertEqual(ce.max_dropped(N), 2)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ce.TooManyDropped):
                pb.load(runs(d, {}, {"idle": (0, 1), "dropout": (2,)}), "val")

    def test_runs_that_do_not_belong_together_are_refused(self):
        other = f"executor null=dropout sha256={pb.CHECKPOINTS['idle']}"  # only the null is wrong
        other_file = "executor null=idle sha256=" + "0" * 64
        short = policy_of("dropout")[:-1]
        cases = {
            "another commit": {"idle": {"git_commit": "fff", "summary": {"git_commit": "fff"}}},
            "the other null": {"idle": {"policy": other, "summary": {"policy": other}}},
            "another checkpoint": {
                "idle": {"policy": other_file, "summary": {"policy": other_file}}
            },
            "another checkpoint, dropout": {
                "dropout": {"policy": short, "summary": {"policy": short}}
            },
            "rows of another commit": {"idle": {"git_commit": "fff"}},
            "a summary of another commit": {"scripted": {"summary": {"git_commit": "fff"}}},
            "rows of another device": {"dropout": {"device": "cpu"}},
            "rows of another policy": {"idle": {"policy": policy_of("dropout")}},
            "a summary of another policy": {"scripted": {"summary": {"policy": "other"}}},
            "other weights": {"idle": {"summary": {"weights": {"F1": {}}}}},
            "other arms": {"dropout": {"summary": {"arms": ["F1"]}}},
        }
        for why, edit in cases.items():
            with tempfile.TemporaryDirectory() as d, self.assertRaises(ValueError, msg=why):
                pb.load(runs(d, **edit), "val")
        with tempfile.TemporaryDirectory() as d:  # ONE row of another commit / policy is enough
            for key in ("git_commit", "device", "policy"):
                dirs = runs(Path(d) / key)
                pb.load(dirs, "val")
                edit_rows(dirs["idle"], lambda rows, key=key: [{**rows[0], key: "x"}, *rows[1:]])
                with self.assertRaises(ValueError, msg=key):
                    pb.load(dirs, "val")
        dirty = {r: {"git_commit": "abc-dirty", "summary": {"git_commit": "abc-dirty"}}
                 for r in pb.RUNS}  # fmt: skip
        with tempfile.TemporaryDirectory() as d, self.assertRaises(ValueError):
            pb.load(runs(d, **dirty), "val")
        with tempfile.TemporaryDirectory() as d:
            dirs = runs(d)
            with self.assertRaises(ValueError):
                pb.load(dirs, "train")
            with self.assertRaises(splits.SplitLeakError):
                pb.load(dirs, "test_compound")
            with self.assertRaises(ValueError):
                pb.load({**dirs, "scripted": dirs["idle"]}, "val")
            with self.assertRaises(ValueError):
                pb.load({k: dirs[k] for k in pb.EXECUTORS}, "val")
            (Path(dirs["idle"]) / "fusion.npz").unlink()
            with self.assertRaises(ValueError):
                pb.load(dirs, "val")
        with tempfile.TemporaryDirectory() as d:  # other starts in one run
            dirs = runs(d)
            for name in ("rows.jsonl", "summary.json"):
                f = Path(dirs["idle"]) / name
                f.write_text(f.read_text().replace('"s000"', '"zzz"'))
            pb.load_run(dirs["idle"], "val", pb.EXECUTOR_ARMS)  # a valid run by itself
            with self.assertRaises(ValueError):
                pb.load(dirs, "val")

    def test_the_executors_are_the_ones_of_d61(self):
        self.assertEqual(pb.CHECKPOINTS, {
            "dropout": "5eb40dcf8cbeb1472cf11f9af0387249f8a10937ded76a6a89344126c87ca641",
            "idle": "352107b7f66763dfe766b7d63282de0f080c3e90e40bb4d80d8755ec1def8fee",
        })  # fmt: skip
        with tempfile.TemporaryDirectory() as d:
            rep = pb.report(runs(d), "val")
        self.assertEqual(rep["policies"], {r: policy_of(r) for r in pb.RUNS})

    def test_success_and_ever_are_different_columns(self):  # D62: D1, E4
        with tempfile.TemporaryDirectory() as d:
            dirs = runs(d, {"idle": {"F2": range(5)}})
            edit_rows(
                dirs["idle"],
                lambda rows: [{**r, "ever": 1} if r["arm"] == "F2" else r for r in rows],
            )
            rep = pb.report(dirs, "val")
        line = next(r for r in rep["table"] if r["arm"] == "F2@idle")
        self.assertEqual((line["successes"], line["ever"]), (5, N))

    def test_rows_are_paired_by_start_not_by_file_order(self):  # D62: D2
        with tempfile.TemporaryDirectory() as d:
            dirs = runs(d, {"idle": {"F2": range(5)}, "dropout": {"F2": range(5)}})
            edit_rows(dirs["idle"], lambda rows: rows[::-1])
            data = pb.load(dirs, "val")
            for name in pb.ARMS:
                self.assertEqual(
                    [r["start_state_id"] for r in pb.arm_rows(data, name)], data["ids"]
                )
            out = pb.outcomes(data)
        np.testing.assert_array_equal(out["F2@idle"], out["F2@dropout"])
        self.assertEqual(out["F2@idle"].tolist(), [1.0] * 5 + [0.0] * (N - 5))

    def test_the_interval_is_of_the_starts_used(self):  # D62: E1
        with tempfile.TemporaryDirectory() as d:
            rep = pb.report(runs(d, {"idle": {"F2": range(10)}}, {"scripted": (39,)}), "val")
        line = next(r for r in rep["table"] if r["arm"] == "F2@idle")
        self.assertEqual(
            (rep["starts_asked"], rep["starts_used"], line["episodes"]), (N, N - 1, N - 1)
        )
        self.assertEqual(line["wilson95"], list(stats.wilson_ci(10, N - 1)))
        self.assertNotEqual(line["wilson95"], list(stats.wilson_ci(10, N)))

    def test_the_file_keeps_press_and_tilt_apart(self):  # D62: T7
        full = lambda x: np.full((16, 7), x, np.float32)  # noqa: E731
        chunk = {"executed": 3, "network_calls": 8, "rows_per_call": 3, "fused": full(3.0),
                 "weights": {"tilt": 0.75, "press": 0.25}, "alone": {"tilt": full(2.0), "press": full(1.0)}}  # fmt: skip
        got = cpr.pack_traces({("a", "F2"): [chunk]}, ["a"])
        self.assertEqual(
            [float(got[k][0, 0, 0]) for k in ("press", "tilt", "fused")], [1.0, 2.0, 3.0]
        )
        self.assertEqual(got["weights"].tolist(), [[0.25, 0.75]])

    def test_a_chunk_that_cost_something_else_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            dirs = runs(d)
            path = Path(dirs["dropout"]) / "fusion.npz"
            good = dict(np.load(path))
            for key, value in (("rows_per_call", 2), ("weights", [0.5, 0.5])):
                bad = {k: v.copy() for k, v in good.items()}
                bad[key][good["arm"] == "F3"] = value
                np.savez_compressed(path, **bad)
                with self.assertRaises(ValueError, msg=key):
                    pb.report(dirs, "val")

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            dirs = runs(d, self.WINS)
            argv = [x for r in pb.RUNS for x in (f"--{r}", dirs[r])] + ["--split", "val"]
            out = Path(d) / "report.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(pb.main([*argv, "--out", str(out)]), 0)
                with self.assertRaises(FileExistsError):
                    pb.main([*argv, "--out", str(out)])
                (Path(dirs["idle"]) / "rows.jsonl").unlink()
                self.assertEqual(pb.main(argv), 1)
            self.assertEqual(json.loads(out.read_text())["choice"]["chosen"], "F2@idle")
            self.assertIn("PILOTB_OK", buf.getvalue())
            self.assertIn("PILOTB_FAIL", buf.getvalue())
            with self.assertRaises(SystemExit), redirect_stdout(io.StringIO()):
                import contextlib

                with contextlib.redirect_stderr(io.StringIO()):
                    pb.main([*argv[:-1], "test_compound"])


class Modes(unittest.TestCase):
    def test_every_row_has_one_mode(self):
        cases = {
            "success": dict(success=1),
            "no_approach": dict(success=0, approach_done=0, held_at_end=0),
            "dropped": dict(success=0, held_at_end=0, tilt_at_end=1),
            "press_lost": dict(success=0, press_at_end=0, tilt_at_end=1),
            "tilt_missed": dict(success=0, press_at_end=1, tilt_at_end=0),
            "both_missed": dict(success=0, press_at_end=0, tilt_at_end=0),
        }
        self.assertEqual(tuple(cases), pb.MODES)
        for want, edit in cases.items():
            self.assertEqual(pb.mode(row(0, "F2", **edit)), want)


class Overlap(unittest.TestCase):
    def trace(self):
        z = np.zeros((2, 16, 7), np.float32)
        press, tilt = z.copy(), z.copy()
        press[..., 2], press[..., 3] = -0.02, 0.01  # z, and a little rx
        tilt[..., 3], tilt[..., 2] = 0.04, 0.005  # rx, and a little z against the press
        press[1], tilt[1] = 9.0, -9.0  # chunk 1: only its first 2 steps were executed
        press[1, :2], tilt[1, :2] = press[0, :2], tilt[0, :2]
        fused = press + tilt
        fused[..., 2] += 0.003
        return {
            "start_state_id": np.array(["a", "a"]), "arm": np.array(["F2", "F2"]),
            "chunk": np.array([0, 1]), "executed": np.array([16, 2]),
            "network_calls": np.array([8, 8]), "rows_per_call": np.array([3, 3]),
            "weights": np.ones((2, 2)), "fused": fused, "press": press, "tilt": tilt,
        }  # fmt: skip

    def test_numbers(self):
        o = pb.overlap(self.trace(), "F2", ["a"])
        self.assertEqual((o["chunks"], o["steps"]), (2, 18))
        self.assertAlmostEqual(o["press_abs"]["z"], 0.02, places=6)
        self.assertAlmostEqual(o["tilt_abs"]["rx"], 0.04, places=6)
        self.assertAlmostEqual(o["overlap"]["z"], 0.25, places=5)
        self.assertAlmostEqual(o["overlap"]["rx"], 0.25, places=5)
        self.assertEqual(
            (o["overlap"]["x"], o["opposed"]["z"], o["opposed"]["rx"]), (0.0, 1.0, 0.0)
        )
        self.assertAlmostEqual(o["gap_sum"]["z"], 0.003, places=6)
        self.assertAlmostEqual(o["gap_weighted"]["z"], 0.003, places=6)
        self.assertAlmostEqual(o["gap_sum"]["rx"], 0.0, places=7)
        self.assertAlmostEqual(o["rel_gap_sum"]["translation"], 0.003 / 0.015, places=4)
        self.assertAlmostEqual(o["rel_gap_sum"]["rotation"], 0.0, places=6)

    def test_only_the_named_arm_and_starts(self):
        t = self.trace()
        self.assertIsNone(pb.overlap(t, "F1", ["a"]))
        self.assertIsNone(pb.overlap(t, "F2", ["b"]))
        t["weights"] = np.full((2, 2), 0.5)
        o = pb.overlap(t, "F2", ["a", "b"])
        self.assertAlmostEqual(o["gap_weighted"]["z"], abs(-0.015 + 0.003 + 0.0075), places=6)


if __name__ == "__main__":
    result = unittest.main(verbosity=0, exit=False).result
    failed = len(result.failures) + len(result.errors)
    for case, _ in result.failures + result.errors:
        print(f"  FAIL {case.id()}")
    skipped = len(result.skipped)
    print(
        f"\npilot b offline: {failed} failed, {result.testsRun - failed - skipped} passed, {skipped} skipped"
    )
    sys.exit(1 if failed else 0)
