#!/usr/bin/env python3
"""Isaac readiness check — report what is installed, and prove it can boot.

**This script never modifies anything.** The Isaac install on this desktop belongs
to a different project (RoboLab, board `robolab`, Unitree G1 humanoid) and is
pinned to a version that project depends on. Everything here is read-only: it
inspects environments, reports versions, and optionally launches a trivial
headless scene inside whichever environment it was pointed at.

It answers four questions:

  1. Which Isaac Sim / Isaac Lab is actually installed, and in which env?
  2. How does that compare to this project's target 6.0 / 3.0 line?
  3. Can Isaac boot at all right now (trivial headless scene)?
  4. Does the physics backend we intend to use cover the Unitree Z1?

Usage:
    python3 isaac_readiness.py                    # report only
    python3 isaac_readiness.py --launch-scene     # also boot a headless scene
    python3 isaac_readiness.py --python PATH      # inspect a different env
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

# RoboLab's environment. Inspected, never written to.
DEFAULT_PYTHON = os.path.expanduser("~/miniforge3/envs/unitree_sim_env/bin/python")
# This project's target line, per the brief.
TARGET_ISAACSIM = (6, 0)
TARGET_ISAACLAB = (3, 0)

_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _COLOR else text


class Report:
    def __init__(self, title: str) -> None:
        self.failed: list[str] = []
        self.passed: list[str] = []
        print(c("1", title))

    def ok(self, name: str, detail: str = "") -> None:
        self.passed.append(name)
        print(f"  {c('32', 'ok')}    {name}{': ' + detail if detail else ''}")

    def fail(self, name: str, detail: str) -> None:
        self.failed.append(name)
        print(f"  {c('31', 'FAIL')}  {name}: {detail}")

    def warn(self, detail: str) -> None:
        print(f"  {c('33', 'warn')}  {detail}")

    def info(self, detail: str) -> None:
        print(f"  {c('36', 'info')}  {detail}")

    def section(self, title: str) -> None:
        print(f"\n{c('1', title)}")

    def finish(self) -> int:
        print()
        if self.failed:
            print(c("31", f"isaac readiness: {len(self.failed)} failed, "
                          f"{len(self.passed)} passed"))
            for n in self.failed:
                print(f"  - {n}")
            return 1
        print(c("32", f"isaac readiness: all {len(self.passed)} checks passed"))
        return 0


def run(cmd: list[str], timeout: int = 300, env: dict[str, str] | None = None) -> tuple[int, str]:
    """Bounded so a wedged Isaac boot reports instead of hanging the check."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout + p.stderr).strip()
    except FileNotFoundError:
        return 127, f"{cmd[0]}: not found"
    except subprocess.TimeoutExpired:
        return 124, f"timed out after {timeout}s"


def parse_version(v: str) -> tuple[int, ...]:
    parts = []
    for tok in v.split("."):
        digits = "".join(ch for ch in tok if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


# --------------------------------------------------------------------------- #


def inspect_env(R: Report, python: str) -> dict:
    R.section("installed Isaac (read-only inspection)")
    if not os.path.exists(python):
        R.fail("interpreter", f"{python} does not exist")
        return {}
    R.ok("interpreter", python)
    rc, out = run([python, "-c", "import sys; print(sys.version.split()[0])"])
    py_ver = out.strip() if rc == 0 else "?"
    R.ok("python", py_ver)

    rc, out = run([python, "-m", "pip", "list", "--format=json"], timeout=300)
    if rc != 0:
        R.fail("pip list", out[:200])
        return {"python_version": py_ver}
    try:
        pkgs = {p["name"].lower(): p["version"] for p in json.loads(out)}
    except json.JSONDecodeError:
        R.fail("pip list", "could not parse JSON")
        return {"python_version": py_ver}

    sim = pkgs.get("isaacsim")
    lab = pkgs.get("isaaclab")
    if sim:
        R.ok("isaacsim", sim)
    else:
        R.fail("isaacsim", "not installed in this environment")
    if lab:
        R.ok("isaaclab", f"{lab} (python package version; see the product mapping below)")
    else:
        R.warn("isaaclab not installed in this environment")

    for extra in ("warp-lang", "newton", "usd-core", "torch"):
        if extra in pkgs:
            R.ok(extra, pkgs[extra])

    return {"python_version": py_ver, "isaacsim": sim, "isaaclab": lab, "packages": pkgs}


def check_target_line(R: Report, info: dict) -> None:
    R.section(f"target line: Isaac Sim {TARGET_ISAACSIM[0]}.{TARGET_ISAACSIM[1]} / "
              f"Isaac Lab {TARGET_ISAACLAB[0]}.{TARGET_ISAACLAB[1]}")
    sim = info.get("isaacsim")
    if not sim:
        R.fail("isaacsim version", "nothing installed to compare")
        return

    cur = parse_version(sim)[:2]
    if cur >= TARGET_ISAACSIM:
        R.ok("isaacsim is on the target line", sim)
    else:
        R.warn(f"isaacsim {sim} is below the {TARGET_ISAACSIM[0]}."
               f"{TARGET_ISAACSIM[1]} target")

    # The blocker that decides the whole upgrade question.
    py = info.get("python_version", "0.0")
    py_major_minor = parse_version(py)[:2]
    if cur < TARGET_ISAACSIM:
        if py_major_minor < (3, 12):
            R.fail("in-place upgrade is NOT possible",
                   f"isaacsim {TARGET_ISAACSIM[0]}.{TARGET_ISAACSIM[1]} requires "
                   f"python==3.12.*, this environment is {py}. Upgrading in place "
                   "would mean rebuilding the interpreter of an environment another "
                   "project depends on. THIS PROJECT MUST USE ITS OWN ISOLATED "
                   "ENVIRONMENT — see isaac/README.md.")
        else:
            R.info(f"python {py} could host isaacsim "
                   f"{TARGET_ISAACSIM[0]}.{TARGET_ISAACSIM[1]}, but upgrading a shared "
                   "environment still risks the other project — prefer isolation.")

    R.info("Isaac Lab 3.0 is still BETA upstream (latest tag v3.0.0-beta2.patch1, "
           "2026-07-02; newest stable is v2.3.2). Treat it as study-only.")


def check_backend_policy(R: Report) -> None:
    """Record the PhysX-default decision and the Z1-coverage evidence behind it."""
    R.section("physics backend policy for Z1 / manipulation")
    R.ok("default backend", "PhysX — for all Z1 and manipulation work")
    R.ok("Newton backend", "EXPERIMENTAL / study-only, never the default")

    R.info("Z1 coverage, verified 2026-07-27:")
    R.info("  Newton's validated robot examples are allegro_hand, anymal_c, anymal_d,")
    R.info("  cartpole, g1, h1, panda_hydro, ur10 — i.e. Unitree coverage is the G1/H1")
    R.info("  HUMANOIDS only, and the arms are Franka Panda and UR10.")
    R.info("  Isaac Lab's isaaclab_assets/robots/unitree.py defines G1*, H1*, A1, Go1,")
    R.info("  Go2 — quadrupeds and humanoids.")
    R.info("  NEITHER ships a Unitree Z1. The Z1 needs its own USD/URDF import")
    R.info("  regardless of backend, and Newton gives it no validated coverage.")
    R.info("Isaac Lab 3.0-beta2's own notes: \"Newton remains under active")
    R.info("  development. Some features, task presets, and surface gripper workflows")
    R.info("  remain backend-specific or unsupported.\" Surface grippers are exactly")
    R.info("  what a Z1 manipulation task needs.")


def launch_scene(R: Report, python: str, timeout: int) -> None:
    """Boot a TRIVIAL headless scene: ground plane + one cube, step, exit.

    No robot, no controller, no arm — the brief asks for evidence that Isaac
    starts, not for a scenario.
    """
    R.section("trivial headless scene")
    scene = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trivial_scene.py")
    if not os.path.exists(scene):
        R.fail("scene script", f"{scene} missing")
        return

    env = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES")
    rc, out = run([python, scene], timeout=timeout, env=env)
    tail = "\n".join(out.splitlines()[-25:])
    print("\n".join(f"        {l}" for l in tail.splitlines()))

    if rc == 0 and "SCENE_OK" in out:
        R.ok("headless scene", "booted, stepped and shut down cleanly")
        return
    if rc == 124:
        R.fail("headless scene", f"timed out after {timeout}s")
        return
    # Distinguish "Isaac is broken" from "this host has no usable GPU right now".
    # The exact signatures a driver/library mismatch produces inside Kit:
    #   omni.physx.plugin: CUDA libs are present, but no suitable CUDA GPU was found!
    #   carb.cudainterop.plugin: CUDA error 804: cudaErrorCompatNotSupportedOnDevice
    low = out.lower()
    if any(k in low for k in ("no suitable cuda gpu", "cudaerrorcompatnotsupported",
                              "failed to query cuda device count", "cuda error 804",
                              "no cuda", "cuda driver", "version mismatch",
                              "failed to initialize nvml", "no compatible gpu",
                              "/dev/nvidia")):
        R.fail("headless scene", "Isaac could not get a GPU. Isaac Sim is an RTX "
                                 "application and cannot run headless without one. "
                                 "This is the host driver state, not an Isaac problem "
                                 "— run `make verify` in the repo root.")
    else:
        R.fail("headless scene", f"exited {rc} — see the tail above")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--python", default=os.environ.get("ISAAC_PYTHON", DEFAULT_PYTHON),
                    help="interpreter of the environment to INSPECT (never modified)")
    ap.add_argument("--launch-scene", action="store_true",
                    help="also boot a trivial headless scene as evidence")
    ap.add_argument("--scene-timeout", type=int, default=600)
    args = ap.parse_args()

    R = Report("brainstack — Isaac readiness check")
    print("  read-only: this script never modifies any Isaac environment")

    info = inspect_env(R, args.python)
    check_target_line(R, info)
    check_backend_policy(R)

    if args.launch_scene:
        launch_scene(R, args.python, args.scene_timeout)
    else:
        R.info("scene launch skipped — pass --launch-scene for boot evidence")

    return R.finish()


if __name__ == "__main__":
    sys.exit(main())
