"""ONE MLflow run for the Pilot B executor (step 2): the DAgger distillation and its
single-primitive val score next to each teacher on the same val start states.

    python3 isaaclab/executor_track.py --distill /checkpoints/isaaclab/executor/distill/<l>/distill.json
        --student-transport <json> --student-tilt <json>
        --teacher-transport <json> --teacher-tilt <json>
        --wall-s <seconds of every container> --store <host path of /checkpoints>
        [--task-id t_x] [--dry-run]

Every path is a CONTAINER path (/checkpoints/...), mapped onto `--store` to read it. The
student files are `executor_distill.py --mode eval` summaries, the teacher files
`primitive_eval.py --off-axis` summaries of the D36 / D37 checkpoints; each has its
per-episode `.npz` beside it. `executor_distill_lib.paired` refuses a pair whose episodes
are not the same (parameters differ).

Refuses: a dirty or unknown commit, a commit that differs between the files, a teacher hash
that is not its README row, a teacher file of another reward, a split other than val for a
score, an executor checkpoint whose hash is not the one the distillation wrote.

Writes `<distill dir>/val_paired.json` and runs `scripts/track.sh log` (experiment
`synergy/w3/franka-executor`), tags reward=handwritten (D19: the teachers' rewards are
hand-written, never Eureka or H3 evidence), device=rtx5090, split=val. Host, numpy.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for _p in (HERE, REPO):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import executor_distill_lib as dl  # noqa: E402
import primitive_eval  # noqa: E402
from synergy.executor import track  # noqa: E402

PRIMS = ("transport", "tilt")


class TrackRefused(ValueError):
    pass


def host_path(container: str, store: Path) -> Path:
    if not str(container).startswith("/checkpoints/"):
        raise TrackRefused(f"{container} is not under /checkpoints/")
    return store / str(container)[len("/checkpoints/") :]


def load(container: str, store: Path) -> dict:
    with open(host_path(container, store)) as f:
        return json.load(f)


def check(distill: dict, students: dict, teachers: dict) -> str:
    """The commit all files share; raises `TrackRefused` on any mismatch."""
    commit = distill.get("git_commit", "unknown")
    if commit == "unknown" or commit.endswith("-dirty"):
        raise TrackRefused(f"the distillation ran at commit {commit!r}: not tracked")
    for prim in PRIMS:
        s, t = students[prim], teachers[prim]
        for name, d in (("student", s), ("teacher", t)):
            if d.get("split") != "val":
                raise TrackRefused(f"{prim} {name} split {d.get('split')!r}, not val")
            if d.get("git_commit") != commit:
                raise TrackRefused(f"{prim} {name} commit {d.get('git_commit')} != {commit}")
            if d.get("primitive") != prim:
                raise TrackRefused(f"{prim} {name} file is for {d.get('primitive')!r}")
        if s.get("seed") != t.get("seed") or s.get("episodes") != t.get("episodes"):
            raise TrackRefused(f"{prim}: student and teacher seeds / episode counts differ")
        if s.get("checkpoint_sha256") != distill.get("checkpoint_sha256"):
            raise TrackRefused(f"{prim}: the student file scored another executor checkpoint")
        want = dl.teacher_sha256(prim)
        if t.get("checkpoint_sha256") != want or distill["teachers"][prim]["sha256"] != want:
            raise TrackRefused(f"{prim}: teacher sha256 is not the README row {want[:12]}...")
        if t.get("reward") != dl.TEACHER_REWARDS[prim]:
            raise TrackRefused(f"{prim}: teacher file reward {t.get('reward')!r}")
    return commit


def paired_all(students: dict, teachers: dict, store: Path) -> dict:
    out = {}
    for prim in PRIMS:
        cols = {}
        for name, d in (("student", students[prim]), ("teacher", teachers[prim])):
            npz = host_path(d["off_axis_run"]["per_episode_file"], store)
            cols[name] = primitive_eval.load_per_episode(npz)
        out[prim] = dl.paired(prim, cols["student"], cols["teacher"])
    return out


def metrics(distill: dict, pairs: dict, wall_s: float) -> dict:
    m = {
        "gpu_hours": round(wall_s / 3600.0, 4),
        "dagger_rows": distill["rows"][-1],
        "dagger_loss_final": distill["losses"][-1],
        "dagger_s": distill["dagger_s"],
        "not_held_rows": distill["adapter"]["not_held_rows"],
        "params": distill["size"]["alone"]["params"],
        "fp16_weight_bytes": distill["size"]["alone"]["fp16_weight_bytes"],
        "network_calls_per_chunk": distill["size"]["alone"]["network_calls_per_chunk"],
    }
    for prim, p in pairs.items():
        for who in ("student", "teacher"):
            r = p[who]
            m[f"{prim}_{who}_success_rate"] = r["rate"]
            m[f"{prim}_{who}_successes"] = r["successes"]
            m[f"{prim}_{who}_wilson95_lo"] = r["wilson95"][0]
            m[f"{prim}_{who}_wilson95_hi"] = r["wilson95"][1]
            m[f"{prim}_{who}_early_done"] = r["early_done"]
            for stat in ("median", "p95", "max"):
                if r["error"][stat] is not None:
                    m[f"{prim}_{who}_error_{stat}"] = r["error"][stat]
        m[f"{prim}_student_only"] = p["table"]["student_only"]
        m[f"{prim}_teacher_only"] = p["table"]["teacher_only"]
        m[f"{prim}_mcnemar_p"] = p["mcnemar_exact_p"]
    return m


def build(args) -> tuple[list[str], dict]:
    store = Path(args.store)
    distill = load(args.distill, store)
    students = {p: load(getattr(args, f"student_{p}"), store) for p in PRIMS}
    teachers = {p: load(getattr(args, f"teacher_{p}"), store) for p in PRIMS}
    commit = check(distill, students, teachers)
    pairs = paired_all(students, teachers, store)
    params = {str(k): v for k, v in distill["params"].items()}
    params.update({
        "dagger.split": distill["split"],
        "dagger.episode_seeds": f"{distill['seeds'][0]}..{distill['seeds'][-1]}",
        "dagger.env_seed": distill["env_seed"],
        "dagger.task_scene": distill["task"],
        "dagger.clip_actions": distill["clip_actions"],
        "obs_version": distill["obs_version"],
        "eval.seed": students["transport"]["seed"],
        "eval.episodes": students["transport"]["episodes"],
        "eval.execute_steps": students["transport"]["executor"]["execute_steps"],
        "eval.scored_at_step": students["transport"]["scored_at_step"],
        "fusion": "none (single primitive alone)",
        "null_choice": "default dropout (D26); idle not trained (D26, Alaa)",
    })  # fmt: skip
    for prim in PRIMS:
        params[f"teacher.{prim}.reward"] = dl.TEACHER_REWARDS[prim]
        params[f"teacher.{prim}.sha256"] = distill["teachers"][prim]["sha256"]
    tags = {
        "reward": "handwritten",
        "teacher_sha256_transport": distill["teachers"]["transport"]["sha256"],
        "teacher_sha256_tilt": distill["teachers"]["tilt"]["sha256"],
        "executor_sha256": distill["checkpoint_sha256"],
        "eval_seed": str(students["transport"]["seed"]),
        "dagger_split": distill["split"],
        "evidence": "not Eureka / H3 evidence (D19)",
    }
    run_name = Path(args.distill).parent.name
    argv = track.track_argv(
        dl.EXPERIMENT, run_name, params, metrics(distill, pairs, args.wall_s),
        git_commit=commit, split="val", seed=int(distill["dagger"]["seed"]), device="rtx5090",
        task_id=args.task_id, extra_tags=tags,
        artifacts=(args.distill, str(Path(args.distill).parent / "val_paired.json")),
    )  # fmt: skip
    return argv, pairs


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--distill", required=True)
    for prim in PRIMS:
        p.add_argument(f"--student-{prim}", required=True)
        p.add_argument(f"--teacher-{prim}", required=True)
    p.add_argument(
        "--wall-s", type=float, required=True, help="seconds of every container of the run"
    )
    p.add_argument("--store", default="/mnt/nas/checkpoints/brainstack")
    p.add_argument("--task-id", default=None)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    try:
        cmd, pairs = build(args)
    except (TrackRefused, ValueError, OSError, KeyError) as exc:
        print(f"EXECUTOR_TRACK_REFUSED: {exc}", flush=True)
        return 2
    out = host_path(str(Path(args.distill).parent / "val_paired.json"), Path(args.store))
    try:
        out.write_text(json.dumps(pairs, indent=2, sort_keys=True) + "\n")
    except OSError as exc:  # a run directory made by the container (uid 1234) and not 777
        print(f"EXECUTOR_TRACK_REFUSED: cannot write {out}: {exc}", flush=True)
        return 2
    print("EXECUTOR_VAL_PAIRED: " + json.dumps(pairs, sort_keys=True), flush=True)
    if args.dry_run:
        print("dry run: " + " ".join(cmd))
        return 0
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
