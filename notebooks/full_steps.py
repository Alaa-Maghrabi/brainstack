"""The GPU step behind a notebook's FULL mode (Isaac Lab notebooks 03-05, baselines 12), in one place.

A FULL notebook never boots Isaac Sim / Kit in its kernel. Its GPU work is ONE existing
make target, run as the lab's one detached GPU job on the gpu-worker host; the notebook
then reads what the job wrote to the NAS. The notebook (``nb.gpu_step(**step.kwargs())``)
and the host CLI below use the same definition, so the command a notebook prints is the
command that was run.

    python3 notebooks/full_steps.py list
    python3 notebooks/full_steps.py run 03 [--wait 7200] [--dry-run]
    python3 notebooks/full_steps.py run nb12-act-short     (a step by its job name: 12 has two)

``run`` refuses while any GPU job is running; with ``--wait`` it queues behind it (a pilot
job has priority and is never preempted), starts the step and waits for it to finish.
Then execute the notebook itself, also as the GPU job (README, "FAST and FULL"):

    robolab-job start nb03-full --gpu --dir "$PWD" -- \
        make notebooks.run NB=notebooks/03_isaaclab_franka_lift.ipynb NB_FULL=1

Stdlib only. Paths in ``cmd`` are container paths (/checkpoints = the NAS share); ``result``
is relative to that share, so ``nb.nas_root() / step.result`` works on the host and in a
container.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _common as nb  # noqa: E402

STOCK_RUN = "isaaclab/runs/logs/rsl_rl/franka_lift/2026-11-16_16-29-37_stock-t_f9cbc7ce"
STOCK_CHECKPOINT = f"/checkpoints/{STOCK_RUN}/model_1499.pt"
EUREKA_RUN = "lift-r2"
# The winner of lift-r2 (round 3, candidate 4, reward sha256 a4914d17b3e5...) after its full
# run at the stock env-step budget: eureka/runs/lift-r2/full.json -> train.checkpoint.
EUREKA_WINNER_CHECKPOINT = "/checkpoints/eureka/ppo/lift-r2/full_20261117-182916/model_1499.pt"
EVAL_SEED = 1000          # the stock arm's evaluation protocol (isaaclab/README.md): 50 episodes
EVAL_EPISODES = 50
Z1_SEED = 3               # the tracked synergy/w1/z1-reach-ik run's seed
Z1_LABEL = "nb05-full"
# 12: a SHORT paired LIBERO-spatial eval of the two recorded baselines (desktop references).
NB12 = "12_baselines_groot_act"
NB12_OUT = f"notebooks/full/{NB12}"
GROOT_POLICY = "/checkpoints/groot/finetune/groot-n1.7-libero-20k/checkpoint-20000"
GROOT_TEACHER_RUN = "edge/e0/groot-teacher-5090"          # the recorded 0.802 row and its start states
ACT_POLICY = "/checkpoints/phase0-lerobot/act-libero/checkpoints/100000/pretrained_model"
NB12_TASKS = (0, 5)       # GR00T short eval: an easy and the hardest task of the recorded row
NB12_EPISODES = 5         # per task, both arms: LIBERO benchmark init states 0-4


@dataclass(frozen=True)
class Step:
    notebook: str            # file stem under notebooks/
    job: str                 # robolab-job name
    cmd: tuple[str, ...]     # an existing make target
    result: str              # summary JSON the job writes, relative to the NAS checkpoints share
    what: str
    timeout_s: int = 2400
    key: str = ""            # STEPS key when a notebook has more than one step (default: the notebook)

    def video(self) -> str:
        return self.result[:-5] + ".mp4"

    def trace(self) -> str:
        return self.result[:-5] + ".trace.json"

    def kwargs(self, **over) -> dict:
        """Arguments for ``nb.gpu_step``."""
        return {"name": self.job, "cmd": list(self.cmd), "result": nb.nas_root() / self.result,
                "timeout_s": self.timeout_s, **over}

    def host_command(self) -> str:
        return f"python3 notebooks/full_steps.py run {self.job if self.key else self.notebook[:2]} --wait 7200"


def _eval(notebook: str, job: str, checkpoint: str, out: str, what: str) -> Step:
    args = (f"--checkpoint {checkpoint} --episodes {EVAL_EPISODES} --seed {EVAL_SEED} "
            f"--out /checkpoints/{out} --video")
    return Step(notebook, job, ("make", "isaaclab.eval", f"ARGS={args}"), out, what)


STEPS = {s.key or s.notebook: s for s in (
    _eval("03_isaaclab_franka_lift", "nb03-lift-eval", STOCK_CHECKPOINT,
          "notebooks/full/03_isaaclab_franka_lift/eval_seed1000_n50.json",
          "re-evaluate the stock-reward lift checkpoint (50 episodes, seed 1000) and record env 0"),
    _eval("04_eureka_loop", "nb04-eureka-rescore", EUREKA_WINNER_CHECKPOINT,
          "notebooks/full/04_eureka_loop/rescore_winner_seed1000_n50.json",
          "re-score the cached Eureka winner's full-budget checkpoint with the stock arm's protocol "
          "and record env 0"),
    Step("05_z1_isaaclab_ik", "nb05-z1-reach",
         ("make", "isaaclab.z1.reach",
          f"ARGS=--num-envs 32 --rounds 2 --seed {Z1_SEED} --label {Z1_LABEL} --video"),
         f"isaaclab/z1/reach/{Z1_LABEL}_seed{Z1_SEED}.json",
         "Z1 + gripper differential-IK reach check (64 targets, seed 3) and record env 0"),
    Step(NB12, "nb12-groot-short",
         ("make", "groot.eval.paired",
          f"ARGS=--policy {GROOT_POLICY} --output /checkpoints/{NB12_OUT}/groot_short "
          f"--start-states /checkpoints/{GROOT_TEACHER_RUN} --tasks {','.join(map(str, NB12_TASKS))} "
          f"--episodes {NB12_EPISODES} --edge-budget --overwrite --no-failure-videos --run-name nb12-groot-short"),
         f"{NB12_OUT}/groot_short/summary.json",
         f"GR00T N1.7 behind the policy server (:8604), tasks {NB12_TASKS} x {NB12_EPISODES} episodes, "
         "restoring the recorded teacher row's start states", timeout_s=3600),
    Step(NB12, "nb12-act-short",
         ("make", "lerobot.eval",
          f"ARGS=--policy {ACT_POLICY} --rename-map '' --task libero_spatial --episodes {NB12_EPISODES} "
          f"--batch-size {NB12_EPISODES} --run-name nb12-act-short --output /checkpoints/{NB12_OUT}/act_short"),
         f"{NB12_OUT}/act_short/eval_info.json",
         f"ACT on LIBERO-spatial, 10 tasks x {NB12_EPISODES} episodes (lerobot builds every task's env)",
         timeout_s=3600, key=f"{NB12}.act"),
)}


def find(key: str) -> Step:
    """A step by notebook stem or by its number ("03")."""
    for name, step in STEPS.items():
        if key in (name, name[:2], name + ".ipynb", step.job):
            return step
    raise KeyError(f"no FULL GPU step for {key!r} (have {sorted(STEPS)})")


def _main(argv: list[str]) -> int:
    if argv[:1] == ["list"]:
        for s in STEPS.values():
            print(f"{s.notebook}: {s.what}\n    job {s.job}: {' '.join(s.cmd)}\n    result: <nas>/{s.result}")
        return 0
    if argv[:1] == ["run"] and len(argv) >= 2:
        try:
            step = find(argv[1])
        except KeyError as exc:
            print(exc.args[0], file=sys.stderr)
            return 2
        rest = argv[2:]
        wait = ["--wait", rest[rest.index("--wait") + 1]] if "--wait" in rest and \
            rest.index("--wait") + 1 < len(rest) else ["--wait", "0"]
        dry = ["--dry-run"] if "--dry-run" in rest else []
        return nb._main(["gpu-job", step.job, *dry, *wait, "--", *step.cmd])
    print(__doc__.strip().split("\n\n")[2], file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
