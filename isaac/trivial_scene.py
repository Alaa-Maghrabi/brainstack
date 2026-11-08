#!/usr/bin/env python3
"""The most trivial headless Isaac Sim scene that still proves the stack boots.

A ground plane and one dynamic cube, stepped for a few frames, then a clean
shutdown. Deliberately NOT a scenario: no robot, no controller, no arm, nothing
that touches the Z1. The brief asks for evidence that Isaac starts on this box,
and a falling cube is the smallest honest evidence of that — physics actually
ticked, so the simulation really ran rather than merely importing.

Prints `SCENE_OK` on success; isaac_readiness.py and scripts/isaac_scene.sh grep
for that rather than trusting the exit code alone, because Kit has a habit of
exiting 0 after complaining.

Runs unchanged in both environments this repo talks to:
  * RoboLab's Isaac Sim 5.1 env — `python3 isaac_readiness.py --launch-scene`
  * brainstack's own Isaac Sim 6.0.1 container — `make isaac.check.own`
`isaacsim.core.api` is the deprecated-but-present API in 6.0.1 (it ships under
`extsDeprecated/`, superseded by `isaacsim.core.experimental`). Deliberate: one
script that boots both versions is worth more here than 6.0-only idiom, and this
scene is the last place that should be chasing an API migration.

Configuration is by ENVIRONMENT VARIABLE, not CLI flags, because Kit parses
`sys.argv` itself and unknown flags become its problem rather than ours:
  ISAAC_SCENE_GROUND=local|asset   default `local`
  ISAAC_SCENE_STEPS=<n>            default 60
  ISAAC_SCENE_PHYSICS_DEVICE=cuda:0|cpu  default cuda:0 (GPU dynamics + GPU broadphase)
"""

import os
import sys

# SimulationApp MUST be constructed before any other omni/isaacsim import — the
# app bootstraps the extension system those modules need.
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

GROUND = os.environ.get("ISAAC_SCENE_GROUND", "local").lower()
STEPS = int(os.environ.get("ISAAC_SCENE_STEPS", "60"))
DEVICE = os.environ.get("ISAAC_SCENE_PHYSICS_DEVICE", "cuda:0").strip().lower() or "cuda:0"
# torch tensors on the GPU pipeline, numpy on CPU. Inline rather than imported
# from sim_arrays.py: isaac_readiness.py --launch-scene runs this file alone in
# RoboLab's env, where the sibling modules are not on the path.
BACKEND = "numpy" if DEVICE == "cpu" else "torch"

exit_code = 1
try:
    import numpy as np
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import DynamicCuboid, GroundPlane

    print(f"python: {sys.version.split()[0]}")
    try:
        from isaacsim.core.version import get_version
        print(f"isaac sim: {get_version()[0]}")
    except Exception as exc:  # noqa: BLE001 — a version banner must never fail the run
        print(f"isaac sim: version unavailable ({type(exc).__name__})")

    # device=cuda:N makes PhysicsContext enable GPU dynamics + the GPU
    # broadphase before reset(); the physics banner below is the proof.
    world = World(stage_units_in_meters=1.0, backend=BACKEND, device=DEVICE)

    # `add_default_ground_plane()` references a USD off the Isaac assets root,
    # which is a NETWORK fetch — and when the root is unreachable it logs an
    # error and returns None rather than raising, so the cube would then fall
    # through nothing and the scene would still "pass". A GroundPlane prim is
    # authored locally (PhysicsSchemaTools.addGroundPlane), so the default here
    # is hermetic: no network, no asset server, same physics.
    if GROUND == "asset":
        plane = world.scene.add_default_ground_plane()
        if plane is None:
            print("SCENE_FAIL: the Isaac assets root is unreachable, so the default "
                  "ground plane could not be referenced (ISAAC_SCENE_GROUND=asset)")
            raise SystemExit
        print("ground plane: default asset from the Isaac assets root")
    else:
        world.scene.add(GroundPlane(prim_path="/World/groundPlane", name="ground_plane"))
        print("ground plane: authored locally (no asset server needed)")

    cube = world.scene.add(
        DynamicCuboid(
            prim_path="/World/readiness_cube",
            name="readiness_cube",
            position=np.array([0.0, 0.0, 1.0]),
            scale=np.array([0.2, 0.2, 0.2]),
        )
    )

    world.reset()

    # Which backend actually got the work — the project's policy is PhysX only,
    # and this is where that stops being a claim in a README. Best-effort: an
    # API rename upstream must not turn a good boot into a failure.
    try:
        physics = world.get_physics_context()
        print(f"physics: PhysX | device={physics.device} "
              f"| gpu_dynamics={physics.is_gpu_dynamics_enabled()} "
              f"| broadphase={physics.get_broadphase_type()} "
              f"| solver={physics.get_solver_type()} | backend={BACKEND}")
    except Exception as exc:  # noqa: BLE001
        print(f"physics: PhysX | context detail unavailable ({type(exc).__name__})")

    start_z = float(cube.get_world_pose()[0][2])
    for _ in range(STEPS):
        world.step(render=False)
    end_z = float(cube.get_world_pose()[0][2])

    print(f"cube z: {start_z:.4f} -> {end_z:.4f} after {STEPS} steps")
    # Gravity must actually have done something; a frozen cube means physics
    # never ticked and the "successful" boot would be meaningless.
    if end_z < -0.2:
        # Below the plane means the collider never caught it. That is a broken
        # scene, not a successful boot — gravity alone would "pass" the fall
        # check with no ground at all. Loose bound, not an equality: the default
        # ground material has restitution 0.8, so the cube is still bouncing.
        print(f"SCENE_FAIL: the cube ended at z={end_z:.4f}, below the ground plane — "
              "it tunnelled through instead of colliding, so the scene has no "
              "working collision")
    elif end_z < start_z - 0.01:
        print("SCENE_OK: physics stepped and the cube fell under gravity")
        exit_code = 0
    else:
        print(f"SCENE_FAIL: the cube did not fall ({start_z:.4f} -> {end_z:.4f}); "
              "physics did not step")
except SystemExit:
    pass
except Exception as exc:  # noqa: BLE001
    import traceback
    print(f"SCENE_FAIL: {type(exc).__name__}: {exc}")
    traceback.print_exc()
finally:
    simulation_app.close()

sys.exit(exit_code)
