#!/usr/bin/env python3
"""Unitree Z1 manipulation scene, randomized, harvested to NFS in LeRobot v3.0.

SIM ONLY. Nothing here can reach hardware: there is no Unitree SDK, no DDS, no
socket and no `z1_controller` in this image or this file. The only actuation is
`SingleArticulation.apply_action` against a PhysX articulation on a USD stage.

What one run does, per episode:
  1. draw a randomization (`domain_randomization.sample`) and log every value,
  2. build ground + Z1 + two cubes with those values applied,
  3. drive the arm through scripted joint-space waypoints on the PhysX backend,
  4. record commanded action, measured joint state and cube pose per frame,
  5. write the whole batch as one LeRobot v3.0 dataset (`lerobot_writer`).

The policy is deliberately scripted, not learned — the deliverable is the
harvest pipeline and its schema, not task success. Episodes are labelled
"sweep the workspace with the Z1 arm", which is what actually happens; calling
them a pick would be a lie in the metadata.

Configuration is by ENVIRONMENT VARIABLE, not CLI flags, because Kit parses
`sys.argv` itself:

    Z1_HARVEST_ROOT      dataset root          (default /data/lerobot/brainstack/z1_sim_sweep_v0)
    Z1_HARVEST_EPISODES  episodes to record    (default 5)
    Z1_HARVEST_FRAMES    frames per episode    (default 120)
    Z1_HARVEST_FPS       recorded frame rate   (default 30)
    Z1_HARVEST_SEED      run seed              (default 0)
    Z1_ASSET_CACHE       URDF->USD cache       (default /checkpoints/isaac/assets/z1)
    Z1_MESH_ROOT         optional real meshes  (default unset -> primitive visuals)
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# SimulationApp MUST be constructed before any other omni/isaacsim import.
from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": True})

import numpy as np  # noqa: E402

import domain_randomization as dr  # noqa: E402
import z1_urdf  # noqa: E402
from lerobot_writer import LeRobotV3Writer  # noqa: E402

ROOT = os.environ.get("Z1_HARVEST_ROOT", "/data/lerobot/brainstack/z1_sim_sweep_v0")
EPISODES = int(os.environ.get("Z1_HARVEST_EPISODES", "5"))
FRAMES = int(os.environ.get("Z1_HARVEST_FRAMES", "120"))
FPS = int(os.environ.get("Z1_HARVEST_FPS", "30"))
SEED = int(os.environ.get("Z1_HARVEST_SEED", "0"))
ASSET_CACHE = os.environ.get("Z1_ASSET_CACHE", "/checkpoints/isaac/assets/z1")
MESH_ROOT = os.environ.get("Z1_MESH_ROOT") or None

PHYSICS_HZ = 120
TASK = "sweep the workspace with the Z1 arm"
ROBOT_TYPE = "unitree_z1_sim"


def waypoint_policy(limits: dict[str, tuple[float, float]], seed: int,
                    frames: int, n_waypoints: int = 3) -> np.ndarray:
    """`(frames, 6)` of commanded joint positions: smooth sweeps between
    randomly drawn in-limit waypoints.

    Waypoints are pulled to 60 % of each joint's range around its midpoint so
    the arm never parks on a limit stop, where a position drive would grind and
    the recorded action would stop matching the achievable state. Cosine easing
    keeps velocity continuous at the waypoints.
    """
    rng = np.random.default_rng(seed)
    names = z1_urdf.JOINT_NAMES
    lo = np.array([limits[n][0] for n in names])
    hi = np.array([limits[n][1] for n in names])
    mid, half = (lo + hi) / 2.0, (hi - lo) / 2.0 * 0.6
    knots = np.stack([mid] + [mid + rng.uniform(-1, 1, size=len(names)) * half
                              for _ in range(n_waypoints)])

    out = np.empty((frames, len(names)), dtype=np.float32)
    seg = max(frames // (len(knots) - 1), 1)
    for i in range(frames):
        k = min(i // seg, len(knots) - 2)
        t = (i - k * seg) / seg
        ease = 0.5 - 0.5 * np.cos(np.pi * min(max(t, 0.0), 1.0))
        out[i] = knots[k] * (1 - ease) + knots[k + 1] * ease
    return out


def build_scene(world, randomization: dict, z1_usd: str):
    """Ground + light + Z1 + cubes, with this episode's randomization applied."""
    from isaacsim.core.api.materials import PhysicsMaterial
    from isaacsim.core.api.objects import DynamicCuboid, GroundPlane
    from isaacsim.core.api.robots import Robot
    from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage
    from pxr import Gf, UsdGeom, UsdLux

    # DR axis 2: ground friction. Same material for static and dynamic — one
    # knob is enough to change how the cubes slide when the arm brushes them.
    friction = randomization["table_friction"]
    ground_material = PhysicsMaterial(
        prim_path="/World/physics_materials/ground",
        static_friction=friction, dynamic_friction=friction, restitution=0.1,
    )
    world.scene.add(GroundPlane(prim_path="/World/groundPlane", name="ground_plane",
                                physics_material=ground_material))

    # DR axis 1: light intensity. Authored through plain UsdLux so it does not
    # depend on any Isaac-version-specific light wrapper.
    stage = get_current_stage()
    light = UsdLux.DistantLight.Define(stage, "/World/dr_light")
    light.CreateIntensityAttr(randomization["light_intensity_lux"])
    light.CreateAngleAttr(0.53)
    UsdGeom.Xformable(light.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-45.0, 0.0, 0.0))

    add_reference_to_stage(usd_path=z1_usd, prim_path="/World/z1")
    z1 = world.scene.add(Robot(prim_path="/World/z1", name="z1"))

    # DR axis 3: per-cube spawn pose, size, mass and colour.
    cubes = []
    for spec in randomization["cubes"]:
        x, y = spec["position_xy_m"]
        size = spec["size_m"]
        yaw = spec["yaw_rad"]
        cubes.append(world.scene.add(DynamicCuboid(
            prim_path=f"/World/{spec['name']}",
            name=spec["name"],
            position=np.array([x, y, size / 2.0]),
            orientation=np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]),
            size=size,
            color=np.array(spec["rgb"]),
            mass=spec["mass_kg"],
        )))
    return z1, cubes


def record_episode(world, z1, cube, targets: np.ndarray, frames: int,
                   steps_per_frame: int) -> dict[str, np.ndarray]:
    """Drive the arm and sample the scene at the recorded frame rate."""
    from isaacsim.core.utils.types import ArticulationAction

    action = np.empty((frames, 6), dtype=np.float32)
    state = np.empty((frames, 12), dtype=np.float32)
    env_state = np.empty((frames, 7), dtype=np.float32)

    for i in range(frames):
        target = targets[i]
        z1.apply_action(ArticulationAction(joint_positions=target))
        for _ in range(steps_per_frame):
            world.step(render=False)

        positions = np.asarray(z1.get_joint_positions(), dtype=np.float32)[:6]
        velocities = np.asarray(z1.get_joint_velocities(), dtype=np.float32)[:6]
        cube_pos, cube_rot = cube.get_world_pose()
        action[i] = target
        state[i] = np.concatenate([positions, velocities])
        env_state[i] = np.concatenate([np.asarray(cube_pos, dtype=np.float32),
                                       np.asarray(cube_rot, dtype=np.float32)])
    return {"action": action, "observation.state": state,
            "observation.environment_state": env_state}


def main() -> int:
    from isaacsim.core.api import World
    from isaacsim.core.utils.stage import create_new_stage

    print(f"python: {sys.version.split()[0]}")
    try:
        from isaacsim.core.version import get_version
        print(f"isaac sim: {get_version()[0]}")
    except Exception as exc:  # noqa: BLE001
        print(f"isaac sim: version unavailable ({type(exc).__name__})")
    print(f"config: root={ROOT} episodes={EPISODES} frames={FRAMES} fps={FPS} seed={SEED}")

    limits = z1_urdf.joint_limits()
    z1_usd, gaps = z1_urdf.ensure_z1_usd(ASSET_CACHE, mesh_root=Path(MESH_ROOT) if MESH_ROOT else None)
    print(f"z1 usd: {z1_usd} (cached={gaps['cached']})")
    print(f"z1 fidelity gaps: {json.dumps({k: v for k, v in gaps.items() if k != 'source'})}")

    joint_names = z1_urdf.JOINT_NAMES
    features = {
        "action": {"dtype": "float32", "shape": (6,), "names": joint_names},
        "observation.state": {"dtype": "float32", "shape": (12,),
                              "names": [f"{n}.pos" for n in joint_names]
                                       + [f"{n}.vel" for n in joint_names]},
        "observation.environment_state": {"dtype": "float32", "shape": (7,),
                                          "names": ["cube_0.x", "cube_0.y", "cube_0.z",
                                                    "cube_0.qw", "cube_0.qx",
                                                    "cube_0.qy", "cube_0.qz"]},
    }
    writer = LeRobotV3Writer(root=ROOT, fps=FPS, robot_type=ROBOT_TYPE,
                             features=features, task=TASK)
    steps_per_frame = max(PHYSICS_HZ // FPS, 1)
    randomizations = []

    for episode in range(EPISODES):
        randomization = dr.sample(SEED, episode, n_cubes=2)
        randomizations.append(randomization)
        print(dr.summarize(randomization))

        # A fresh stage and World per episode: randomizing spawn poses, masses
        # and materials is cleaner as a rebuild than as a mutation, and it also
        # proves the scene builds repeatedly rather than once. Both halves are
        # required — a new World on the old stage would stack episode 2's prims
        # on top of episode 1's.
        World.clear_instance()
        create_new_stage()
        world = World(stage_units_in_meters=1.0, physics_dt=1.0 / PHYSICS_HZ,
                      rendering_dt=1.0 / PHYSICS_HZ)
        z1, cubes = build_scene(world, randomization, z1_usd)
        world.reset()

        if episode == 0:
            physics = world.get_physics_context()
            print(f"physics: PhysX | device={physics.device} "
                  f"| gpu_dynamics={physics.is_gpu_dynamics_enabled()} "
                  f"| solver={physics.get_solver_type()}")
            print(f"articulation: {z1.num_dof} dof {list(z1.dof_names)}")
            if z1.num_dof < 6:
                print(f"HARVEST_FAIL: the Z1 articulation has {z1.num_dof} dof, expected >= 6 "
                      "— the URDF import did not produce a driveable arm")
                return 1

        t0 = time.perf_counter()
        targets = waypoint_policy(limits, dr.episode_seed(SEED, episode), FRAMES)
        data = record_episode(world, z1, cubes[0], targets, FRAMES, steps_per_frame)
        moved = float(np.abs(data["observation.state"][-1, :6]
                             - data["observation.state"][0, :6]).max())
        print(f"  episode {episode}: {FRAMES} frames in {time.perf_counter() - t0:.1f}s, "
              f"max joint travel {moved:.3f} rad")
        if moved < 1e-3:
            print("HARVEST_FAIL: the arm did not move — the drives are not tracking the "
                  "commanded positions, so these episodes would record nothing")
            return 1
        writer.add_episode(data)

    info = writer.finalize()

    # The randomization log lives beside the dataset rather than inside its
    # schema: LeRobot owns `meta/`, and an extra column in its episode parquet
    # is a compatibility risk for a value no LeRobot consumer reads.
    sidecar = Path(ROOT) / "meta" / "brainstack_domain_randomization.jsonl"
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    with open(sidecar, "w") as fh:
        for randomization in randomizations:
            fh.write(json.dumps({**randomization, "z1_fidelity_gaps": gaps}) + "\n")

    print(f"dataset: {ROOT}")
    print(f"  {info['total_episodes']} episodes, {info['total_frames']} frames, "
          f"codebase_version={info['codebase_version']}, fps={info['fps']}")
    print(f"  randomization log: {sidecar}")
    print("HARVEST_OK: episodes written in LeRobot v3.0 format")
    return 0


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except Exception as exc:  # noqa: BLE001
        import traceback
        print(f"HARVEST_FAIL: {type(exc).__name__}: {exc}")
        traceback.print_exc()
    finally:
        simulation_app.close()
    sys.exit(code)
