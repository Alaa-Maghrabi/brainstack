#!/usr/bin/env python3
"""Closed-loop eval of a policy on the Z1 push task, in the harvest's own scene.

SIM ONLY. Nothing here can reach hardware: there is no Unitree SDK, no DDS and
no `z1_controller` in this image or this file. The only actuation is
`SingleArticulation.apply_action` against a PhysX articulation on a USD stage;
the only socket is the loopback connection to the policy server.

What one run does: build ONE World, stage and camera (`z1_scene`, the same
functions the harvest uses), then per episode:
  1. draw an eval randomization (`domain_randomization.sample_eval`, split `id`
     or `shift`, from the eval seed namespace) and log every value,
  2. apply it IN PLACE and reset the arm to home,
  3. close the loop for Z1_EVAL_FRAMES frames: observation (camera frame +
     measured state, the harvest's keys) -> policy -> commanded joint positions
     -> PhysX steps -> next observation,
  4. score `next.success` at the last frame (`push_task.SUCCESS_TOL_M`),
  5. write the episode's mp4 and JSON.
It ends with `summary.json` and `sim_push_success_rate`. The loop, the scoring,
the blank-frame rule and the summary are `eval_loop.py` (tested offline).

Policies (Z1_EVAL_POLICY):

* `expert` — the scripted `push_task.PushExpert`, in-process: the harness check.
* a checkpoint path — a LeRobot policy served by `smolvla_server.py` in the
  lerobot image (this image's python 3.12 cannot import lerobot). The scene has
  the gripper when the checkpoint's `observation.state` is (7,), not otherwise.

Configuration is by ENVIRONMENT VARIABLE, not CLI flags, because Kit parses
`sys.argv` itself:

    Z1_EVAL_POLICY       expert | checkpoint path        (default expert)
    Z1_EVAL_POLICY_LABEL short name for run/tag/output   (default from the path)
    Z1_EVAL_EPISODES     episodes                        (default 10)
    Z1_EVAL_SPLIT        id | shift                      (default id)
    Z1_EVAL_SEED         eval seed INDEX                 (default 0, fixed on purpose:
                                                          two policies are compared on
                                                          the same scenes)
    Z1_EVAL_FRAMES       frames per episode              (default 180, the harvest's)
    Z1_EVAL_FPS          control + video rate            (default 30)
    Z1_EVAL_OUTPUT       run directory                   (default /checkpoints/isaac/eval/
                                                          <label>_<split>_seed<index>)
    Z1_EVAL_OVERWRITE    1 = replace an existing summary.json there
    Z1_EVAL_VIDEO        0 = no mp4s                     (default 1)
    Z1_EVAL_POLICY_HOST / _PORT / _TIMEOUT / _WAIT   the policy server (127.0.0.1:8606,
                         60 s per action, 600 s to load)
    Z1_EVAL_WARMUP_BUDGET   rendered frames a reset may spend waiting for an image (188)
    Z1_EVAL_RENDER_RETRIES  re-renders of one sim instant before a blank frame
                            aborts the episode (2)
    Z1_EVAL_INJECT_BLANK    "EPISODE:FRAME,..." — replace that readback with a black
                            frame, to exercise the harness-failure path (-1 = the reset)
    Z1_EVAL_CAMERA_RES      render + mp4 size, WxH (default 512x512)
    Z1_EVAL_IMAGE_RES       policy image size, WxH (default 256x256, the harvest's)
    Z1_EVAL_PHYSICS_DEVICE  cuda:0 (default) | cpu
    Z1_GRIPPER           1 = the arm with the gripper (default 0; a 7-dim checkpoint
                         turns it on by itself)
    Z1_ASSET_CACHE, Z1_MESH_ROOT   as in the harvest
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import eval_loop as loop  # noqa: E402  (Isaac-free)

# Resolved BEFORE Kit boots: a typo fails in a second, not after a cold start.
try:
    CFG = loop.resolve_config()
except ValueError as exc:
    print(f"EVAL_FAIL: {exc}")
    sys.exit(2)
if (Path(CFG.output) / "summary.json").exists() and not CFG.overwrite:
    print(f"EVAL_FAIL: {CFG.output}/summary.json exists — an earlier eval's result. Pass "
          "--overwrite (Z1_EVAL_OVERWRITE=1) to replace it, or --output for another directory")
    sys.exit(2)

# SimulationApp MUST be constructed before any other omni/isaacsim import.
from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": True})

import numpy as np  # noqa: E402

import domain_randomization as dr  # noqa: E402
from frames import _blank  # noqa: E402
import policy_wire  # noqa: E402
import push_task as pt  # noqa: E402
from sim_arrays import as_float32, physics_backend  # noqa: E402
import z1_scene as scene  # noqa: E402
import z1_urdf  # noqa: E402

ASSET_CACHE = os.environ.get("Z1_ASSET_CACHE", "/checkpoints/isaac/assets/z1")
MESH_ROOT = os.environ.get("Z1_MESH_ROOT") or None
PHYSICS_BACKEND, PHYSICS_DEVICE = physics_backend(os.environ.get("Z1_EVAL_PHYSICS_DEVICE", ""))
RESET_WARMUP = 8   # rendered frames after every reset, as the harvest's rest frame


class Z1PushEnv:
    """The scene behind `eval_loop.run_episode`: reset = the harvest's
    randomize-in-place + home, step = one recorded frame of PhysX with the last
    substep rendered, so the frame and the state describe the same instant."""

    def __init__(self, world, z1, cubes, ground_material, light, marker, camera,
                 home, joints, gripper: bool, steps_per_frame: int) -> None:
        self.world, self.z1, self.cubes = world, z1, cubes
        self.ground_material, self.light, self.marker = ground_material, light, marker
        self.camera, self._home, self.joints, self.gripper = camera, home, joints, gripper
        self.steps_per_frame = steps_per_frame
        self.home = as_float32(home)
        self.to_device = scene.device_mover(PHYSICS_BACKEND, PHYSICS_DEVICE)

    def measure(self) -> dict:
        n = len(self.joints)
        return {"joint_positions": as_float32(self.z1.get_joint_positions())[:n],
                "joint_velocities": as_float32(self.z1.get_joint_velocities())[:n],
                "cube_0": scene.pose7(self.cubes[0]),
                "cube_1": scene.pose7(self.cubes[1])}

    def reset(self, randomization: dict, warmup_budget: int):
        scene.apply_randomization(self.world, randomization, self.cubes,
                                  self.ground_material, self.light, self.marker)
        self.world.reset()
        if self.gripper:  # the reset re-parsed the USD's importer gains
            scene.set_gripper_drive(self.z1, self.joints, PHYSICS_BACKEND, PHYSICS_DEVICE)
        scene.home_arm(self.z1, self._home)
        for _ in range(RESET_WARMUP):
            self.world.step(render=True)
        rgb, extra = self.camera.get_rgb(), 0
        while _blank(rgb) and extra < warmup_budget:
            self.world.step(render=True)
            rgb, extra = self.camera.get_rgb(), extra + 1
        if extra and not _blank(rgb):
            print(f"  (camera needed {RESET_WARMUP + extra} rendered frames after the reset)")
        return rgb, self.measure()

    def step(self, positions, velocities):
        from isaacsim.core.utils.types import ArticulationAction

        self.z1.apply_action(ArticulationAction(
            joint_positions=self.to_device(np.asarray(positions, dtype=np.float32)),
            joint_velocities=(None if velocities is None else
                              self.to_device(np.asarray(velocities, dtype=np.float32)))))
        for step in range(self.steps_per_frame):
            self.world.step(render=step == self.steps_per_frame - 1)
        return self.camera.get_rgb(), self.measure()

    def rerender(self):
        self.world.render()
        return self.camera.get_rgb()


def make_policy(cfg: loop.EvalConfig):
    """`(policy, info)`. A checkpoint's server is waited for here, before the
    scene is built: its state dim decides whether the scene has the gripper."""
    if cfg.policy_kind == loop.EXPERT:
        return None, {}
    client = policy_wire.PolicyClient(cfg.policy_host, cfg.policy_port, cfg.policy_timeout_s)
    print(f"policy server: waiting for {cfg.policy_host}:{cfg.policy_port} "
          f"(up to {cfg.policy_wait_s:.0f} s while it loads the checkpoint)")
    waited = client.wait_ready(cfg.policy_wait_s)
    policy = loop.RemotePolicy(client)
    info = policy.info()
    print(f"policy server: ready after {waited:.1f} s — {json.dumps(info, sort_keys=True)}")
    return policy, info


def main() -> int:
    from isaacsim.core.api import World
    from isaacsim.core.utils.stage import create_new_stage

    cfg = CFG
    print(f"python: {sys.version.split()[0]}")
    isaac_version = None
    try:
        from isaacsim.core.version import get_version
        isaac_version = get_version()[0]
        print(f"isaac sim: {isaac_version}")
    except Exception as exc:  # noqa: BLE001
        print(f"isaac sim: version unavailable ({type(exc).__name__})")
    loop.describe(cfg)

    policy, info = make_policy(cfg)
    gripper = loop.resolve_gripper(cfg, info)
    joints = z1_urdf.joint_names(gripper)
    if policy is None:
        policy = loop.ExpertPolicy(gripper, cfg.frames, cfg.fps)
    print(f"arm: {len(joints)} joints {joints} (gripper {'ON' if gripper else 'off'})")
    print(f"task: {pt.TASK_PUSH!r} (success = cube_0 within {pt.SUCCESS_TOL_M:.2f} m of the "
          "goal at the last frame)")

    z1_usd, gaps = z1_urdf.ensure_z1_usd(
        ASSET_CACHE, mesh_root=Path(MESH_ROOT) if MESH_ROOT else None, gripper=gripper)
    print(f"z1 usd: {z1_usd} (cached={gaps['cached']})")

    # ONE World, stage and camera for the whole run; randomization is applied by
    # mutating these prims (rebuilding per episode leaves the RTX product black).
    create_new_stage()
    world = World(stage_units_in_meters=1.0, physics_dt=1.0 / scene.PHYSICS_HZ,
                  rendering_dt=1.0 / scene.PHYSICS_HZ,
                  backend=PHYSICS_BACKEND, device=PHYSICS_DEVICE)
    z1, cubes, ground_material, light, marker = scene.build_scene(
        world, dr.sample_eval(cfg.split, cfg.run_seed, 0, n_cubes=2, task=loop.TASK), z1_usd)
    camera = scene.add_camera(cfg.camera_res)
    world.reset()
    camera.initialize()

    physics = world.get_physics_context()
    print(f"physics: PhysX | device={physics.device} "
          f"| gpu_dynamics={physics.is_gpu_dynamics_enabled()} "
          f"| broadphase={physics.get_broadphase_type()} "
          f"| solver={physics.get_solver_type()} | backend={PHYSICS_BACKEND}")
    print(f"articulation: {z1.num_dof} dof {list(z1.dof_names)}")
    if list(z1.dof_names)[:len(joints)] != joints or z1.num_dof != len(joints):
        print(f"EVAL_FAIL: the eval drives the dofs {joints}, the imported articulation "
              f"has {list(z1.dof_names)}")
        return 1
    if gripper:
        stiffness, damping = scene.set_gripper_drive(z1, joints, PHYSICS_BACKEND, PHYSICS_DEVICE)
        print(f"gripper drive: stiffness {stiffness:g} N·m/rad, damping {damping:g} N·m·s/rad")
    # The rest pose PhysX parsed from the USD; every episode starts from it.
    home = z1.get_joint_positions()
    home = home.clone() if hasattr(home, "clone") else np.array(home, copy=True)

    # Pays the process's first RTX render (minutes on gpu-worker) before episode
    # 0 instead of inside its reset. A camera that never renders is not fatal
    # here: each episode then records its own blank-frame harness failure.
    probe_ok = scene.probe_camera(world, camera, cfg.warmup_budget)
    if not probe_ok:
        print("warn: the camera probe found no image — expect blank-frame harness failures")

    env = Z1PushEnv(world, z1, cubes, ground_material, light, marker, camera, home, joints,
                    gripper, max(scene.PHYSICS_HZ // cfg.fps, 1))
    try:
        summary = loop.run_eval(env, policy, cfg, gripper, extra={
            "isaac_sim": isaac_version, "physics_device": PHYSICS_DEVICE,
            "camera_probe_ok": bool(probe_ok), "policy_info": info,
            "z1_fidelity_gaps": {k: v for k, v in gaps.items() if k != "source"}})
    finally:
        policy.close()
    if not loop.report(summary):
        print("EVAL_FAIL: no episode was scored, so there is no success rate to report")
        return 1
    print("EVAL_OK: closed-loop eval completed, success rate recorded")
    return 0


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except Exception as exc:  # noqa: BLE001
        import traceback
        print(f"EVAL_FAIL: {type(exc).__name__}: {exc}")
        traceback.print_exc()
    finally:
        simulation_app.close()
    sys.exit(code)
