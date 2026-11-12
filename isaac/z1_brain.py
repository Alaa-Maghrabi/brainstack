#!/usr/bin/env python3
"""The brain's closed loop on the Z1 pick-and-place task, in the harvest's own scene:
GR00T given the flat instruction against GR00T given reasoner-planned subgoals.

SIM ONLY. Nothing here can reach hardware: there is no Unitree SDK, no DDS and
no `z1_controller` in this image or this file. The only actuation is
`SingleArticulation.apply_action` against a PhysX articulation on a USD stage;
the only socket is the loopback connection to the policy server.

One run is two Kit processes with the planner between them, so the reasoner is
loaded, measured and freed before the policy server is up (scripts/isaac_brain.sh
drives all four steps):

  1. frames  (this file, Z1_BRAIN_PHASE=frames)  every episode's scene is reset
             once and its first viewer-camera frame saved -> frames.json
  2. plan    (reasoner/plan_frames.py, groot image)  Cosmos-Reason2-2B: frame +
             instruction -> subgoals -> plans.json
  3. serve   (scripts/groot_serve.sh)  the GR00T policy server on 127.0.0.1:8604
  4. run     (this file, Z1_BRAIN_PHASE=run)  per episode, BOTH arms from the same
             randomization: camera frame + joints + instruction -> action chunk ->
             joint commands (gripper included) -> PhysX; success from the scene's
             detector (cube_0 on the pad and resting at the last frame); one mp4 and
             one JSON per episode and arm; summary.json

The loop, the scoring, the blank-frame rule and the summary are `brain_loop.py`
(tested offline); the planning and switching rule is reasoner/subgoal_plan.py,
shared with the LIBERO loop and bind-mounted at /opt/brainstack-reasoner.

Policies (Z1_BRAIN_POLICY):

* `expert` — the scripted `PickPlaceExpert` as an in-process stub: the harness
  check, no server (step 3 is skipped). It ignores the instruction.
* a checkpoint path — the GR00T checkpoint the server at
  Z1_BRAIN_POLICY_HOST:PORT has loaded; driven through groot/policy_client.py
  (bind-mounted at /opt/brainstack-groot).
* `replay:<dataset root>` — a pick-and-place harvest's own recorded actions
  (replay_policy.py): each of the first Z1_BRAIN_EPISODES expert-successful
  episodes is reset to the randomization the harvest stored for it and its
  `action` rows are stepped in chunks, as a checkpoint's are (Z1_BRAIN_FEEDFORWARD).
  Flat arm only, no server, no plan. Reports success and the per-joint tracking
  error against the recorded `observation.state`.

Configuration is by ENVIRONMENT VARIABLE, not CLI flags, because Kit parses
`sys.argv` itself:

    Z1_BRAIN_PHASE        frames | run                    (default run)
    Z1_BRAIN_POLICY       expert | checkpoint path | replay:<dataset root>  (default expert)
    Z1_BRAIN_POLICY_LABEL short name for run/tag/output   (default from the path)
    Z1_BRAIN_ARMS         flat,subgoal or one of them     (default both)
    Z1_BRAIN_EPISODES     episodes, each run in every arm (default 5; replay 10)
    Z1_BRAIN_SPLIT        id | shift                      (default id)
    Z1_BRAIN_SEED         eval seed INDEX                 (default 0; the eval's
                                                           namespace, never a harvest seed)
    Z1_BRAIN_FRAMES       frames per episode              (default 300, the harvest's)
    Z1_BRAIN_FPS          control + video rate            (default 30)
    Z1_BRAIN_N_ACTION_STEPS    actions executed per chunk (default 8)
    Z1_BRAIN_STEPS_PER_SUBGOAL override the fixed switching budget
    Z1_BRAIN_OUTPUT       run directory                   (default /checkpoints/isaac/brain/
                                                           <label>_<split>_seed<index>)
    Z1_BRAIN_PLANS        plans.json                      (default <output>/plans.json)
    Z1_BRAIN_OVERWRITE    1 = replace this phase's earlier result there
    Z1_BRAIN_VIDEO        0 = no mp4s                     (default 1)
    Z1_BRAIN_POLICY_HOST / _PORT / _TIMEOUT / _WAIT   the policy server (127.0.0.1:8604,
                          60 s per chunk, 900 s to load)
    Z1_BRAIN_STATE_LAYOUT "key:dim,..." when the checkpoint's state keys are not
                          one key (7), two (6 + 1) or seven (1 each)
    Z1_BRAIN_START_FRAME_TOL  mean |pixel| a start frame may differ from the planned one (10)
    Z1_BRAIN_WARMUP_BUDGET / _RENDER_RETRIES / _INJECT_BLANK   as the eval's
    Z1_BRAIN_FEEDFORWARD  difference | none: the drives' velocity target for a chunk that
                          brings none (default difference = consecutive rows x fps, as the
                          harvest sent the expert's rate; none = position-only)
    Z1_BRAIN_CAMERA_RES   viewer render + mp4 size, WxH   (default 512x512)
    Z1_BRAIN_IMAGE_RES    policy image size, WxH          (default 256x256, the harvest's)
    Z1_BRAIN_PHYSICS_DEVICE   cuda:0 (default) | cpu
    Z1_ASSET_CACHE, Z1_MESH_ROOT   as in the harvest
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import brain_loop as loop  # noqa: E402  (Isaac-free)

# Resolved BEFORE Kit boots: a typo fails in a second, not after a cold start.
try:
    CFG = loop.resolve_config()
    if CFG.phase == "frames":
        if Path(CFG.frames_path).exists() and not CFG.overwrite:
            raise FileExistsError(f"{CFG.frames_path} exists — an earlier run's start frames. Pass "
                                  "--overwrite (Z1_BRAIN_OVERWRITE=1) or --output for another directory")
        PLANS = None
    else:
        if (Path(CFG.output) / "summary.json").exists() and not CFG.overwrite:
            raise FileExistsError(f"{CFG.output}/summary.json exists — an earlier run's result. Pass "
                                  "--overwrite (Z1_BRAIN_OVERWRITE=1) or --output for another directory")
        PLANS = loop.load_plans(CFG)
    # A replay's dataset is read here too: a wrong root or too few episodes is a
    # precondition, not something to find out after Kit's cold start.
    REPLAY = loop.load_replay(CFG)
except (ValueError, OSError) as exc:
    print(f"BRAIN_FAIL: {exc}")
    sys.exit(2)

# SimulationApp MUST be constructed before any other omni/isaacsim import.
from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": True})

import numpy as np  # noqa: E402

import pick_place_task as ppt  # noqa: E402
from sim_arrays import physics_backend  # noqa: E402
import z1_scene as scene  # noqa: E402
import z1_urdf  # noqa: E402

ASSET_CACHE = os.environ.get("Z1_ASSET_CACHE", "/checkpoints/isaac/assets/z1")
MESH_ROOT = os.environ.get("Z1_MESH_ROOT") or None
PHYSICS_BACKEND, PHYSICS_DEVICE = physics_backend(os.environ.get("Z1_BRAIN_PHYSICS_DEVICE", ""))


def make_client(cfg: loop.BrainConfig, env):
    """The policy behind the client interface. A checkpoint's server is waited
    for here; the expert stub needs the scene, so it is built after it."""
    if cfg.policy_kind == loop.EXPERT:
        return loop.ExpertClient(env, cfg)
    if cfg.policy_kind == loop.REPLAY:
        return loop.replay_client(cfg, REPLAY)
    sys.path.insert(0, loop.GROOT_DIR)
    try:
        import policy_client as pc
    except ImportError as exc:
        raise RuntimeError(f"cannot import groot/policy_client.py from {loop.GROOT_DIR} ({exc}) — "
                           "mount the checkout's groot/ at /opt/brainstack-groot; the image needs "
                           "pyzmq + msgpack + msgpack-numpy (make isaac.build)") from exc
    client = pc.PolicyClient(cfg.policy_host, cfg.policy_port, int(cfg.policy_timeout_s * 1000))
    print(f"policy server: waiting for tcp://{cfg.policy_host}:{cfg.policy_port} "
          f"(up to {cfg.policy_wait_s:.0f} s while it loads the checkpoint)")
    waited = client.wait_ready(cfg.policy_wait_s)
    print(f"policy server: ready after {waited:.1f} s")
    return client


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
    print(f"phase: {cfg.phase}")
    loop.describe(cfg, replay=REPLAY)

    joints = z1_urdf.joint_names(True)   # pick-and-place always has the gripper
    print(f"arm: {len(joints)} joints {joints}")
    print(f"task: {ppt.TASK_KIND} (success = cube_0 within {ppt.PLACE_TOL_M:.2f} m of the pad centre "
          "and resting at the last frame)")

    z1_usd, gaps = z1_urdf.ensure_z1_usd(
        ASSET_CACHE, mesh_root=Path(MESH_ROOT) if MESH_ROOT else None, gripper=True)
    print(f"z1 usd: {z1_usd} (cached={gaps['cached']})")

    # ONE World, stage and camera for the whole run; randomization is applied by
    # mutating these prims (rebuilding per episode leaves the RTX product black).
    create_new_stage()
    world = World(stage_units_in_meters=1.0, physics_dt=1.0 / scene.PHYSICS_HZ,
                  rendering_dt=1.0 / scene.PHYSICS_HZ,
                  backend=PHYSICS_BACKEND, device=PHYSICS_DEVICE)
    z1, cubes, ground_material, light, marker = scene.build_scene(world, loop.sample(cfg, 0), z1_usd)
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
        print(f"BRAIN_FAIL: the runner drives the dofs {joints}, the imported articulation "
              f"has {list(z1.dof_names)}")
        return 1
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

    env = scene.SceneEnv(world, z1, cubes, ground_material, light, marker, camera, home, joints,
                         True, max(scene.PHYSICS_HZ // cfg.fps, 1), PHYSICS_BACKEND, PHYSICS_DEVICE)
    extra = {"isaac_sim": isaac_version, "physics_device": PHYSICS_DEVICE,
             "camera_probe_ok": bool(probe_ok),
             "z1_fidelity_gaps": {k: v for k, v in gaps.items() if k != "source"}}

    if cfg.phase == "frames":
        doc = loop.capture_frames(env, cfg, extra=extra)
        print(f"frames: {doc['n_frames']}/{doc['episodes']} start frames, {doc['n_blank']} blank "
              f"-> {cfg.frames_path}")
        if not doc["n_frames"]:
            print("BRAIN_FAIL: no start frame was rendered, so there is nothing to plan from")
            return 1
        print("BRAIN_FRAMES_OK: start frames written for the plan phase")
        return 0

    client = make_client(cfg, env)
    try:
        summary = loop.run_brain(env, client, cfg, PLANS, extra=extra)
    finally:
        client.close()
    if not loop.report(summary):
        print("BRAIN_FAIL: an arm scored no episode, so there is no flat-vs-subgoal result to report")
        return 1
    print("BRAIN_OK: closed-loop run completed, flat and subgoal success rates recorded"
          if len(cfg.arms) == 2 else f"BRAIN_OK: closed-loop run completed ({cfg.arms[0]} arm only)")
    return 0


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except loop.ModalityError as exc:
        print(f"BRAIN_FAIL: {exc}")
        code = 2
    except Exception as exc:  # noqa: BLE001
        import traceback
        print(f"BRAIN_FAIL: {type(exc).__name__}: {exc}")
        traceback.print_exc()
    finally:
        simulation_app.close()
    sys.exit(code)
