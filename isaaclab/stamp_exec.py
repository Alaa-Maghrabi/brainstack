"""The two executors of D49(g)-(h): `--mode cube`, then `--mode stamp`, then `--mode fit`.

    isaaclab.sh -p stamp_exec.py --headless --mode cube  --dir D --teacher transport=P --teacher tilt=P
    isaaclab.sh -p stamp_exec.py --headless --mode stamp --dir D --teacher press=P:SHA --teacher tilt=P:SHA
                                                          (press=scripted: T7's scripted press law, D55)
                                                          [--press-reference held]   (D64)
    isaaclab.sh -p stamp_exec.py --mode fit --dir D [--fit d64b]                      (no simulator)

cube    D38's DAgger run (transport + tilt, hash-checked against isaaclab/README.md) -> D/cube.pt
stamp   press + tilt on the held stamp, half the envs each, teacher and student taking turns
        (`stamp_exec_lib.run_takeover`) -> D/stamp.pt. The teachers are the ones D49(c) kept;
        their full sha256 is on the command line
fit     both rows files -> D/<null>/executor.pt for both nulls, D/distill.json

Split train only. Press and tilt are never co-active: counted in every file, 0 or the run fails.
Prints `STAMP_EXEC_OK`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))

import executor_distill_lib as dl  # noqa: E402  (Kit-free)
import primitive_eval  # noqa: E402
import primitive_lab as lab  # noqa: E402
import stamp_prim_lab as plab  # noqa: E402

MARK = "STAMP_EXEC"
SCRIPTED = "scripted"  # `stamp_press_script.LABEL`: a press teacher without a file (D55)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mode", required=True, choices=("cube", "stamp", "fit"))
    p.add_argument("--dir", required=True, help="container path of the run")
    p.add_argument("--teacher", action="append", default=[], help="PRIM=PATH[:SHA256]")
    p.add_argument("--num_envs", type=int, default=4096)
    p.add_argument("--iterations", type=int, default=10)
    p.add_argument("--train-steps", type=int, default=4000, help="per iteration (cube, stamp)")
    p.add_argument("--fit-steps", type=int, default=None, help="default: the recipe's")
    p.add_argument(
        "--fit", default="d49", choices=("d49", "d64b"), help="`stamp_exec_lib.FITS` (fit)"
    )
    p.add_argument(
        "--press-reference",
        default="free",
        choices=("free", "held"),
        help="the scripted press while the student drives: `stamp_press_script.REFERENCES` (stamp)",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--commit", default="unknown")
    return p


def teachers(specs: list[str], mode: str) -> dict:
    """{primitive: (path, sha256)}; every file's hash is checked before anything is loaded."""
    want = ("transport", "tilt") if mode == "cube" else plab.PRIMITIVES
    out = {}
    for spec in specs:
        prim, _, rest = spec.partition("=")
        path, _, sha = rest.partition(":")
        if mode == "stamp" and (prim, rest) == ("press", SCRIPTED):
            out[prim] = (SCRIPTED, None)
            continue
        if prim not in want or not path or (mode == "stamp") != bool(sha):
            raise ValueError(f"--teacher for {mode}: got {spec!r}")
        out[prim] = (path, primitive_eval.verify_checkpoint(path, sha or dl.teacher_sha256(prim)))
    if set(out) != set(want):
        raise ValueError(f"--mode {mode} needs the teachers {want}, got {sorted(out)}")
    return out


def main() -> int:
    if "--mode" in sys.argv and sys.argv[sys.argv.index("--mode") + 1] == "fit":
        return _fit(parser().parse_args())
    from isaaclab_tasks.utils import add_launcher_args, setup_preset_cli

    p = parser()
    add_launcher_args(p)
    args, hydra_args = setup_preset_cli(p)
    sys.argv = [sys.argv[0]] + hydra_args
    try:
        args.teachers = teachers(args.teacher, args.mode)
        primitive_eval.check_seed(args.seed)
    except (ValueError, OSError) as exc:
        print(f"{MARK}_FAIL: {exc}", flush=True)
        return 2
    import primitive_envs  # noqa: F401  (registers the gym ids)
    from isaaclab_tasks.utils import launch_simulation, resolve_task_config

    import stamp_prim_env

    agents = {}
    for prim in args.teachers:
        task = (lab.TASKS if args.mode == "cube" else plab.TASKS)[prim]
        env_cfg, agents[prim] = resolve_task_config(task, "rsl_rl_cfg_entry_point")
    if args.mode == "cube":
        import executor_teacher

        env_cfg = executor_teacher.dagger_env_cfg(
            resolve_task_config(lab.TASKS["transport"], "rsl_rl_cfg_entry_point")[0]
        )
        env_cfg.scene.num_envs, env_cfg.seed = args.num_envs, args.seed
    else:
        env_cfg = stamp_prim_env.collect_cfg(env_cfg, args.num_envs, args.seed)
    if args.device is not None:
        env_cfg.sim.device = args.device
    rc = 1
    with launch_simulation(env_cfg, args):
        try:
            rc = (_cube if args.mode == "cube" else _stamp)(env_cfg, agents, args)
        except Exception as exc:
            import traceback

            traceback.print_exc()
            print(f"{MARK}_FAIL: {type(exc).__name__}: {exc}", flush=True)
        sys.stdout.flush()
    return rc


def _log(m):
    print(f"{MARK}_LOG: {m}", flush=True)


def load_actor(path, device):
    """An rsl_rl teacher's deterministic actor from its checkpoint alone, `policy(x) -> raw`. The
    mixed env observes for two teachers with different inputs, so no runner can be built on it."""
    import torch

    state = torch.load(path, map_location="cpu", weights_only=False)["actor_state_dict"]
    layers = sorted(
        {int(k.split(".")[1]) for k in state if k.startswith("mlp.") and k.endswith("weight")}
    )
    known = {f"mlp.{i}.{part}" for i in layers for part in ("weight", "bias")}
    odd = [k for k in state if k not in known and not k.startswith("distribution.")]
    if not layers or odd:
        raise RuntimeError(f"{path}: not a plain MLP actor without normaliser (has {odd})")
    parts = []
    for i in layers:
        w = state[f"mlp.{i}.weight"]
        linear = torch.nn.Linear(w.shape[1], w.shape[0])
        linear.load_state_dict({"weight": w, "bias": state[f"mlp.{i}.bias"]})
        parts += [linear, torch.nn.ELU()]  # LiftCubePPORunnerCfg: elu between the layers
    return torch.nn.Sequential(*parts[:-1]).to(device).eval().requires_grad_(False)


def scripted_press(env, reference: str = "free"):
    import stamp_prim_mdp

    return stamp_prim_mdp.ScriptedPress(env, reference)


def _finish(args, dataset, record, t0, vocab) -> int:
    import stamp_exec_lib as sl

    meta = {
        "scene": args.mode,
        "split": dl.DISTILL_SPLIT,
        "seed": args.seed,
        "git_commit": args.commit,
        "teachers": {p: {"path": str(a), "sha256": b} for p, (a, b) in args.teachers.items()},
        "press_reference": args.press_reference if args.mode == "stamp" else None,
        "counts": sl.counts(dataset, vocab),
        "record": record,
        "wall_s": round(time.time() - t0, 1),
    }
    os.makedirs(args.dir, exist_ok=True)
    sl.save_rows(os.path.join(args.dir, f"{args.mode}.pt"), dataset, json.loads(json.dumps(meta)))
    with open(os.path.join(args.dir, f"{args.mode}.json"), "w") as f:
        f.write(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(f"{MARK}_OK: {args.mode} {json.dumps(meta['counts'])} {meta['wall_s']} s", flush=True)
    return 0


def _cube(env_cfg, agents, args) -> int:
    import gymnasium as gym

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    import executor_distill
    import executor_teacher
    import primitive_mdp
    import stamp_exec_lib as sl
    from synergy.executor import dagger

    t0 = time.time()
    clip = agents["transport"].clip_actions
    env = RslRlVecEnvWrapper(gym.make(lab.TASKS["transport"], cfg=env_cfg), clip_actions=clip)
    policies = {
        p: dl.actor_policy(
            executor_distill._runner_policy(env, agents[p], path, env.unwrapped.device)[0]
        )
        for p, (path, _) in args.teachers.items()
    }
    port = executor_teacher.IsaacHeldObjectPort(env.unwrapped, primitive_mdp)
    dcfg = dagger.DaggerConfig(
        **{**dl.DISTILL_DAGGER, "n_envs": args.num_envs, "iterations": args.iterations,
           "train_steps": args.train_steps, "seed": args.seed}
    )  # fmt: skip
    data, record = sl.distil_cube(port, policies, dcfg, clip_actions=clip, log=_log)
    return _finish(args, data, record, t0, dagger_vocab())


def dagger_vocab() -> tuple:
    from synergy import primitives

    return primitives.VOCAB


class StampSceneEnv:
    """What `stamp_exec_lib.collect_takeover` needs of the mixed press / tilt env."""

    def __init__(self, env, policies: dict):
        import torch

        import stamp_mdp
        import stamp_prim_mdp

        self.env, self.mdp, self.stamp = env, stamp_prim_mdp, stamp_mdp
        self.policies, self.device, self.torch = policies, env.device, torch
        self.tilts = stamp_prim_mdp.is_tilt(env)
        self.teach = None  # (N,) bool: the envs whose teacher drives the present chunk
        vocab = dagger_vocab()
        self._k = torch.where(self.tilts, vocab.index("tilt"), vocab.index("press"))

    def reset(self):
        self.stamp.clean_reset(self.env)
        for policy in self.policies.values():
            if hasattr(policy, "reset"):  # the scripted press starts its episode again
                policy.reset()

    def observe(self):
        return self.mdp.shared_observation(self.env)

    def k(self):
        return self._k

    def theta(self):
        return self.mdp.term_of(self.env).theta()

    def held(self):
        return primitive_eval.held(self.stamp.sim_state(self.env))

    def begin_chunk(self, teach):
        """A scripted press with the `held` reference goes on from the arm's command where it
        takes over, and is stepped only where it drives (D64). A learned teacher has no state."""
        self.teach = teach.bool().to(self.device)
        if hasattr(self.policies["press"], "takeover"):
            self.policies["press"].takeover(self.teach & ~self.tilts)

    def teacher_raw(self):
        press = self.policies["press"]
        if getattr(press, "reference", None) == "held":
            press = press(self.mdp.press_input(self.env), active=self.teach & ~self.tilts)
        else:
            press = press(self.mdp.press_input(self.env))
        tilt = self.policies["tilt"](self.mdp.tilt_input(self.env))
        return self.torch.where(self.tilts[:, None], tilt, press)

    def step(self, raw):
        _, _, terminated, truncated, _ = self.env.step(raw)
        if bool((terminated | truncated).any()):
            raise RuntimeError("an env ended an episode by itself during data collection")


def _stamp(env_cfg, agents, args) -> int:
    import gymnasium as gym

    import stamp_exec_lib as sl
    from synergy.executor import dagger

    t0 = time.time()
    env = gym.make(plab.TASKS["tilt"], cfg=env_cfg).unwrapped
    if any(a.clip_actions is not None for a in agents.values()):
        raise RuntimeError("the stamp teachers clip their actions: not handled here")
    policies = {
        p: scripted_press(env, args.press_reference)
        if path == SCRIPTED
        else load_actor(path, env.device)
        for p, (path, _) in args.teachers.items()
    }
    scene = StampSceneEnv(env, policies)
    prior, _ = sl.load_rows(os.path.join(args.dir, "cube.pt"))
    cfg = dagger.DaggerConfig(
        **{**sl.TAKEOVER, "n_envs": args.num_envs, "iterations": args.iterations,
           "train_steps": args.train_steps, "seed": args.seed}
    )  # fmt: skip
    if cfg.chunks_per_episode * 16 >= int(env.max_episode_length):
        raise RuntimeError("the chunks do not fit before the time-out")
    data, record = sl.run_takeover(_NoGrad(scene), prior, cfg, log=_log, device=env.device)
    term = scene.mdp.term_of(env)
    record = {"iterations": record, "parameter_rows": term.rows, "coactive_rows": term.coactive}
    return _finish(args, data, record, t0, dagger_vocab())


class _NoGrad:
    """The scene's calls without autograd; the student's training between them needs it."""

    def __init__(self, scene):
        self._scene = scene

    def __getattr__(self, name):
        import torch

        value = getattr(self._scene, name)
        return torch.no_grad()(value) if callable(value) else value


def _fit(args) -> int:
    import torch

    import stamp_exec_lib as sl
    from synergy.executor import model

    t0 = time.time()
    rows, metas = {}, {}
    for scene in ("cube", "stamp"):
        rows[scene], metas[scene] = sl.load_rows(os.path.join(args.dir, f"{scene}.pt"))
    data = sl.merge(rows["cube"], rows["stamp"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    recipe = dict(sl.FITS[args.fit])
    if args.fit_steps is not None:
        recipe["steps"] = args.fit_steps
    out = {
        "git_commit": args.commit,
        "seed": args.seed,
        "fit": args.fit,
        "fit_steps": recipe["steps"],
        "fit_schedule": recipe["schedule"],
        "touch_weight": recipe["touch_weight"],
        "touching_press_rows": len(sl.touching_press_rows(data, dagger_vocab())),
        "split": dl.DISTILL_SPLIT,
        "counts": sl.counts(data, dagger_vocab()),
        "scenes": metas,
        "device": device,
        "executors": {},
    }
    for null in sl.NULLS:
        t = time.time()
        net, loss = sl.fit(
            data,
            null,
            recipe["steps"],
            args.seed,
            device,
            schedule=recipe["schedule"],
            touch_weight=recipe["touch_weight"],
            vocab=dagger_vocab(),
        )
        path = os.path.join(args.dir, null, "executor.pt")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        meta = {
            "split": dl.DISTILL_SPLIT,
            "seed": args.seed,
            "git_commit": args.commit,
            "null_target": null,
            "fit": {"recipe": args.fit, **recipe},
            "press_reference": metas["stamp"].get("press_reference"),
            "teachers": {s: m["teachers"] for s, m in metas.items()},
            "device": "rtx5090" if device == "cuda" else "cpu",
        }
        model.save_checkpoint(path, net.to("cpu"), meta=meta)
        out["executors"][null] = {
            "checkpoint": path,
            "checkpoint_sha256": primitive_eval.file_sha256(path),
            "loss": loss,
            "size": dl.size_report(net),
            "params": dict(net.cfg.as_params()),
            "fit_s": round(time.time() - t, 1),
        }
        print(
            f"{MARK}_CKPT: {null} {path} {out['executors'][null]['checkpoint_sha256']}", flush=True
        )
    out["wall_s"] = round(time.time() - t0, 1)
    with open(os.path.join(args.dir, "distill.json"), "w") as f:
        f.write(json.dumps(out, indent=2, sort_keys=True, default=str) + "\n")
    print(f"{MARK}_OK: fit {json.dumps(out['counts'])} {out['wall_s']} s", flush=True)
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except Exception as exc:
        import traceback

        traceback.print_exc()
        print(f"{MARK}_FAIL: {type(exc).__name__}: {exc}", flush=True)
        code = 1
    sys.stdout.flush()
    os._exit(code)
