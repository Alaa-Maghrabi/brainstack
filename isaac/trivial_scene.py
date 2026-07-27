#!/usr/bin/env python3
"""The most trivial headless Isaac Sim scene that still proves the stack boots.

A ground plane and one dynamic cube, stepped for a few frames, then a clean
shutdown. Deliberately NOT a scenario: no robot, no controller, no arm, nothing
that touches the Z1. The brief asks for evidence that Isaac starts on this box,
and a falling cube is the smallest honest evidence of that — physics actually
ticked, so the simulation really ran rather than merely importing.

Prints `SCENE_OK` on success; isaac_readiness.py greps for that rather than
trusting the exit code alone, because Kit has a habit of exiting 0 after
complaining.

Run through isaac_readiness.py --launch-scene, or directly with the Isaac env's
interpreter.
"""

import sys

# SimulationApp MUST be constructed before any other omni/isaacsim import — the
# app bootstraps the extension system those modules need.
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

exit_code = 1
try:
    import numpy as np
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import DynamicCuboid

    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()

    cube = world.scene.add(
        DynamicCuboid(
            prim_path="/World/readiness_cube",
            name="readiness_cube",
            position=np.array([0.0, 0.0, 1.0]),
            scale=np.array([0.2, 0.2, 0.2]),
        )
    )

    world.reset()
    start_z = float(cube.get_world_pose()[0][2])
    for _ in range(60):
        world.step(render=False)
    end_z = float(cube.get_world_pose()[0][2])

    print(f"cube z: {start_z:.4f} -> {end_z:.4f} after 60 steps")
    # Gravity must actually have done something; a frozen cube means physics
    # never ticked and the "successful" boot would be meaningless.
    if end_z < start_z - 0.01:
        print("SCENE_OK: physics stepped and the cube fell under gravity")
        exit_code = 0
    else:
        print(f"SCENE_FAIL: the cube did not fall ({start_z:.4f} -> {end_z:.4f}); "
              "physics did not step")
except Exception as exc:  # noqa: BLE001
    import traceback
    print(f"SCENE_FAIL: {type(exc).__name__}: {exc}")
    traceback.print_exc()
finally:
    simulation_app.close()

sys.exit(exit_code)
