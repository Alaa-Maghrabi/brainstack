#!/usr/bin/env python3
"""Unitree Z1 manipulation scene, randomized, harvested to NFS in LeRobot v3.0.

SIM ONLY. Nothing here can reach hardware: there is no Unitree SDK, no DDS, no
socket and no `z1_controller` in this image or this file. The only actuation is
`SingleArticulation.apply_action` against a PhysX articulation on a USD stage.

What one run does: build ONE World, stage and camera (ground + light + Z1 +
two cubes, + a goal marker for the push task), then per episode:
  1. draw a randomization (`domain_randomization.sample`) and log every value,
  2. apply it IN PLACE to the existing prims and reset the arm to home,
  3. drive the arm with a scripted expert on the PhysX backend,
  4. record commanded action, measured joint state, cube (and goal) pose, the
     task labels and (when the camera works) an RGB image per frame,
  5. write the whole batch as one LeRobot v3.0 dataset (`lerobot_writer`).

Two scripted experts, chosen by Z1_HARVEST_TASK:

* `push` (default) — the task: push cube_0 onto a per-episode goal drawn
  +0.10..+0.20 m along +x from its spawn (`push_task.PushExpert`: URDF
  kinematics + damped-least-squares IK on link06, closed loop on the measured
  cube). Adds `next.reward` (-cube_0-to-goal distance), `next.success`
  (within `push_task.SUCCESS_TOL_M`) and `next.done`, and widens
  `observation.environment_state` to both cubes + the goal (17). An episode
  succeeds when its LAST frame does; the run prints `task success: N/EPISODES`.
* `sweep` — the original joint-space waypoint sweep, no task and no labels;
  byte-identical to earlier harvests for the same seed.

Whether the dataset carries `observation.images.harvest_camera` is decided ONCE,
before episode 0, by probing the camera: LeRobot features are fixed for the whole
dataset, so a run is either image+state for every episode or state-only for every
episode, never a mix.

Configuration is by ENVIRONMENT VARIABLE, not CLI flags, because Kit parses
`sys.argv` itself:

    Z1_HARVEST_TASK      push | sweep          (default push)
    Z1_HARVEST_ROOT      dataset root          (default follows the task:
                                                /data/lerobot/brainstack/z1_sim_push_v0
                                                or .../z1_sim_sweep_v0)
    Z1_HARVEST_EPISODES  episodes to record    (default 5)
    Z1_HARVEST_FRAMES    frames per episode    (default 180 push, 120 sweep)
    Z1_HARVEST_FPS       recorded frame rate   (default 30)
    Z1_HARVEST_SEED      run seed              (default: drawn from OS entropy
                                                and printed; set it to replay a run)
    Z1_ASSET_CACHE       URDF->USD cache       (default /checkpoints/isaac/assets/z1)
    Z1_MESH_ROOT         optional real meshes  (default unset -> primitive visuals)
    Z1_HARVEST_CAMERA    RGB camera on (default 1): a per-frame image feature
                         in the dataset + one sidecar PNG per episode
    Z1_HARVEST_CAMERA_RES  render + sidecar PNG size, WxH (default 512x512)
    Z1_HARVEST_IMAGE_RES   in-dataset image size, WxH (default 256x256; frames
                           are area-downsampled from the render)
    Z1_HARVEST_PROBE_BUDGET  rendered frames the pre-run camera probe may spend
                             before declaring the run state-only (default 188;
                             0 forces the state-only path, for testing it)
    Z1_HARVEST_PHYSICS_DEVICE  PhysX device: cuda:0 (GPU dynamics + GPU
                               broadphase, default) or cpu (the old path)
    Z1_GRIPPER           1 = build the arm WITH Unitree's gripper (default 0:
                         the bare 6-DoF arm, schema unchanged). Then the
                         articulation has 7 joints (`jointGripper` = index 6,
                         with its own position drive), `action` and
                         `observation.state` are (7,) (state = measured
                         positions; velocities move to `observation.velocity`),
                         the expert opens and re-closes the jaws during the
                         approach, and the default root is
                         .../z1_sim_<task>_gripper_v0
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
from frames import FrameStream, _blank, parse_res, to_rgb_uint8  # noqa: E402
import push_task as pt  # noqa: E402
from sim_arrays import as_float32, physics_backend  # noqa: E402
import z1_urdf  # noqa: E402
from lerobot_writer import LeRobotV3Writer, image_feature  # noqa: E402

# Z1_HARVEST_TASK picks the expert; the default root follows it (Z1_HARVEST_ROOT wins).
TASK_KIND, ROOT = pt.resolve_task(os.environ)
# Off by default: the 6-DoF schema stays what every earlier harvest wrote.
GRIPPER = pt.resolve_gripper(os.environ)
# The actuated joints, in the order `action` and `observation.state` record them.
JOINTS = z1_urdf.joint_names(GRIPPER)
EPISODES = int(os.environ.get("Z1_HARVEST_EPISODES", "5"))
# Default follows the task: 180 for push (room for a re-approach), 120 for sweep.
FRAMES = int(os.environ.get("Z1_HARVEST_FRAMES") or pt.DEFAULT_FRAMES[TASK_KIND])
FPS = int(os.environ.get("Z1_HARVEST_FPS", "30"))
SEED, SEED_SOURCE = dr.resolve_run_seed()
ASSET_CACHE = os.environ.get("Z1_ASSET_CACHE", "/checkpoints/isaac/assets/z1")
MESH_ROOT = os.environ.get("Z1_MESH_ROOT") or None
CAMERA = os.environ.get("Z1_HARVEST_CAMERA", "1") not in ("0", "false", "no")
CAMERA_RES = parse_res(os.environ.get("Z1_HARVEST_CAMERA_RES", "512x512"))
IMAGE_RES = parse_res(os.environ.get("Z1_HARVEST_IMAGE_RES", "256x256"))
PROBE_BUDGET = int(os.environ.get("Z1_HARVEST_PROBE_BUDGET", "188"))
IMAGE_KEY = "observation.images.harvest_camera"
# GPU PhysX by default; "cpu" is kept for A/B timing and as a fallback.
PHYSICS_BACKEND, PHYSICS_DEVICE = physics_backend(os.environ.get("Z1_HARVEST_PHYSICS_DEVICE", ""))

PHYSICS_HZ = 120
# The task string in meta/tasks.parquet says what the episodes actually do.
TASK = pt.TASK_TEXT[TASK_KIND]
ROBOT_TYPE = "unitree_z1_sim"
GOAL_MARKER_M = (2 * pt.SUCCESS_TOL_M, 2 * pt.SUCCESS_TOL_M, 0.002)  # the tolerance square


def waypoint_policy(limits: dict[str, tuple[float, float]], seed: int,
                    frames: int, n_waypoints: int = 3) -> np.ndarray:
    """`(frames, 6)` of commanded joint positions: smooth sweeps between
    randomly drawn in-limit waypoints — `(frames, 7)` with the gripper, whose
    joint is swept between waypoints like the others.

    Waypoints are pulled to 60 % of each joint's range around its midpoint so
    the arm never parks on a limit stop, where a position drive would grind and
    the recorded action would stop matching the achievable state. Cosine easing
    keeps velocity continuous at the waypoints.
    """
    rng = np.random.default_rng(seed)
    names = JOINTS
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
    """Ground + light + Z1 + cubes, authored ONCE per run.

    Built with episode 0's randomization; every episode (0 included) then goes
    through `apply_randomization`, which mutates these same prims.
    """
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
        size = spec["size_m"]
        cubes.append(world.scene.add(DynamicCuboid(
            prim_path=f"/World/{spec['name']}",
            name=spec["name"],
            position=dr.spawn_pose(spec)[0],
            orientation=dr.spawn_pose(spec)[1],
            size=size,
            color=np.array(spec["rgb"]),
            mass=spec["mass_kg"],
        )))
    # Push task: a flat, collision-free square on the table at the goal, the
    # size of the success tolerance, so an image-conditioned policy can SEE
    # where the cube has to go (the goal is also in environment_state).
    marker = None
    if "goal" in randomization:
        from isaacsim.core.api.objects import VisualCuboid

        marker = world.scene.add(VisualCuboid(
            prim_path="/World/goal_marker", name="goal_marker",
            position=_goal_marker_position(randomization), size=1.0,
            scale=np.array(GOAL_MARKER_M), color=np.array([0.1, 0.8, 0.2]),
        ))
    return z1, cubes, ground_material, light, marker


def _goal_marker_position(randomization: dict) -> np.ndarray:
    gx, gy, _ = randomization["goal"]["position_m"]
    return np.array([gx, gy, GOAL_MARKER_M[2] / 2.0])


def apply_randomization(world, randomization: dict, cubes, ground_material, light,
                        marker=None) -> None:
    """Write one episode's randomization onto the EXISTING scene, in place.

    This replaces the old per-episode `World.clear_instance()` +
    `create_new_stage()` rebuild, after which the RTX render product never
    produced pixels again (only episode 0 ever got a frame). The stage, the
    camera and its render product now live for the whole run.

    The timeline is stopped first: every write below is a plain USD attribute,
    and PhysX re-parses the stage on the `play()` inside `world.reset()`, so a
    new cube size, mass or friction is what the next episode simulates. The
    spawn pose goes through `set_default_state`, which `world.reset()` imposes.
    """
    from pxr import UsdPhysics

    world.stop()
    light.GetIntensityAttr().Set(float(randomization["light_intensity_lux"]))
    friction = float(randomization["table_friction"])
    ground_material.set_static_friction(friction)
    ground_material.set_dynamic_friction(friction)
    for cube, spec in zip(cubes, randomization["cubes"]):
        position, orientation = dr.spawn_pose(spec)
        cube.set_size(float(spec["size_m"]))
        # Extent drives bounds/culling; DynamicCuboid only authors it at creation.
        half = float(spec["size_m"]) / 2.0
        cube.geom.CreateExtentAttr().Set([(-half, -half, -half), (half, half, half)])
        UsdPhysics.MassAPI.Apply(cube.prim).CreateMassAttr().Set(float(spec["mass_kg"]))
        material = cube.get_applied_visual_material()
        if material is not None:
            material.set_color(np.array(spec["rgb"], dtype=np.float32))
        cube.set_default_state(position=position, orientation=orientation,
                               linear_velocity=np.zeros(3), angular_velocity=np.zeros(3))
    if marker is not None:
        position = _goal_marker_position(randomization)
        marker.set_world_pose(position=position)
        marker.set_default_state(position=position)


def home_arm(z1, home) -> None:
    """Put the arm back at its rest pose with zero velocity and a matching
    drive target, so an episode never starts where the previous sweep ended."""
    from isaacsim.core.utils.types import ArticulationAction

    z1.set_joint_positions(home)
    z1.set_joint_velocities(home * 0)
    z1.apply_action(ArticulationAction(joint_positions=home))


def set_gripper_drive(z1) -> tuple[float, float]:
    """Give `jointGripper` its own position-drive gains and return what PhysX
    then reports for it `(stiffness, damping)`.

    The importer hands every joint the arm's gains (`z1_urdf.USD_STIFFNESS` /
    `USD_DAMPING`); the jaw is a far lighter body, so it gets
    `pt.GRIPPER_STIFFNESS` / `pt.GRIPPER_DAMPING` instead (chosen, not
    identified). Written through the physics view, in N·m/rad, and therefore
    called after EVERY `world.reset()`: the stop/play in between re-parses the
    USD, which still holds the importer's values.
    """
    view = z1._articulation_view
    gains = np.array([[pt.GRIPPER_STIFFNESS, pt.GRIPPER_DAMPING]], dtype=np.float32)
    if PHYSICS_BACKEND == "torch":
        import torch

        gains = torch.as_tensor(gains, device=PHYSICS_DEVICE)
    view.set_gains(kps=gains[:, :1], kds=gains[:, 1:],
                   joint_names=[z1_urdf.GRIPPER_JOINT_NAME])
    index = JOINTS.index(z1_urdf.GRIPPER_JOINT_NAME)
    kps, kds = view.get_gains()
    return float(as_float32(kps)[0, index]), float(as_float32(kds)[0, index])


def add_camera(world):
    """One fixed RGB camera looking back at the arm, or None if disabled.

    This is what makes the sim data usable by the world models — a V-JEPA 2 or
    Cosmos rollout conditions on an IMAGE, and a state-only harvest gives them
    nothing to look at. It feeds two things: the per-frame
    `observation.images.harvest_camera` feature (PNG bytes in the data parquet,
    downsampled to IMAGE_RES — no video encoder needed) and one full-size sidecar
    PNG per episode, which `make wm.rollout.sim` conditions on.

    Isaac's `Camera` wrapper uses `camera_axes="world"` (+Z up, +X forward), so
    an identity orientation looks along +X. Hence yaw 180 to face back at the
    origin and a pitch down onto the workspace.
    """
    if not CAMERA:
        return None
    from isaacsim.core.utils.rotations import euler_angles_to_quat
    from isaacsim.sensors.camera import Camera

    camera = Camera(prim_path="/World/harvest_camera", name="harvest_camera",
                    resolution=CAMERA_RES)
    camera.set_world_pose(np.array([1.30, 0.0, 0.75]),
                          euler_angles_to_quat(np.array([0.0, 32.0, 180.0]), degrees=True),
                          camera_axes="world")
    return camera


def probe_camera(world, camera, budget: int) -> bool:
    """Does the camera produce a real image within `budget` rendered frames?

    Run once, before episode 0, because it decides the dataset's features for
    the whole run (LeRobot features cannot change between episodes). Stepping
    here costs nothing in the data: every episode starts with
    `apply_randomization` + `world.reset()`. The first RTX render of the process
    is the slow one (minutes on gpu-worker), so it is paid here.
    """
    if camera is None:
        return False
    try:
        rgb = camera.get_rgb()
        steps = 0
        while _blank(rgb) and steps < budget:
            world.step(render=True)
            rgb = camera.get_rgb()
            steps += 1
        if _blank(rgb):
            print(f"camera probe: still blank after {steps} rendered frames")
            return False
        frame = to_rgb_uint8(rgb)
        print(f"camera probe: rendered after {steps} frames "
              f"({frame.shape[1]}x{frame.shape[0]}, pixel range {frame.min()}-{frame.max()})")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"camera probe: failed ({type(exc).__name__}: {exc})")
        return False


def capture_frame(world, camera, path: Path, warmup: int = 8,
                  max_extra_steps: int = 180) -> np.ndarray | None:
    """Render until the camera returns an actual image, then save it. Never fatal.

    Rendering is the one part of this harvest that needs the RTX path rather
    than just PhysX, so a failure here must not lose the episodes: it degrades
    to a state-only dataset and says so.

    A FIXED warmup is not enough: the first RTX render of the process takes many
    frames to produce pixels, and with `warmup=8` an old harvest wrote pure-black
    PNGs and reported "sim frames: 5", because black is neither None nor size 0.
    So step until the frame is non-blank instead of assuming a step count, and
    treat exhausting the budget as the documented state-only degradation rather
    than a saved black rectangle. (Episodes 1+ used to stay black for good
    because each one rebuilt the stage; the run now keeps one stage, so the
    same render product serves every episode.)

    Returns the saved `(H, W, 3)` uint8 frame, or None if nothing was saved.
    """
    from PIL import Image

    try:
        for _ in range(warmup):
            world.step(render=True)
        rgb = camera.get_rgb()
        extra = 0
        while _blank(rgb) and extra < max_extra_steps:
            world.step(render=True)
            rgb = camera.get_rgb()
            extra += 1
        if _blank(rgb):
            print(f"  warn: camera still blank after {warmup + extra} rendered "
                  "frames; no sidecar frame for this episode")
            return None
        if extra:
            print(f"  (camera needed {warmup + extra} rendered frames)")
        array = to_rgb_uint8(rgb)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(array).save(path)
        return array
    except Exception as exc:  # noqa: BLE001
        print(f"  warn: RGB capture failed ({type(exc).__name__}: {exc}); "
              "no sidecar frame for this episode")
        return None


def _pose7(prim) -> np.ndarray:
    position, orientation = prim.get_world_pose()
    return np.concatenate([as_float32(position), as_float32(orientation)])


def record_episode(world, z1, cubes, targets: np.ndarray | None, frames: int,
                   steps_per_frame: int, camera=None,
                   rest_frame: np.ndarray | None = None,
                   expert: pt.PushExpert | None = None,
                   goal=None) -> dict[str, np.ndarray]:
    """Drive the arm and sample the scene at the recorded frame rate.

    Sweep: `targets` is the whole `(frames, 6)` joint plan, fixed up front, and
    environment_state is cube_0's pose (7). Push: `expert` computes each
    frame's command from cube_0's pose as measured at the end of the previous
    frame (closed loop), and environment_state is cube_0 + cube_1 + goal (17).
    Either way `action` is the commanded joint positions.

    Bare arm: `action` (6,), `observation.state` (12,) = positions then
    velocities. With the gripper (`GRIPPER`): `action` (7,) with `jointGripper`
    last — the sweep plan already carries it, the push appends
    `pt.gripper_gesture` to the expert's six arm joints — and the measurement
    is split into `observation.state` (7,) positions and `observation.velocity`
    (7,).

    With a camera, the LAST physics step of each recorded frame renders
    (`render=True`) and that image becomes the frame's
    `observation.images.harvest_camera`, so image and state describe the same
    instant. Physics is identical either way — only rendering is added. A
    single blank readback repeats the previous image (`FrameStream`); the count
    is printed, never hidden.
    """
    from isaacsim.core.utils.types import ArticulationAction

    cube = cubes[0]
    stream = (FrameStream(frames, IMAGE_RES[0], IMAGE_RES[1], fallback=rest_frame)
              if camera is not None else None)

    n = len(JOINTS)
    action = np.empty((frames, n), dtype=np.float32)
    state = np.empty((frames, 2 * n), dtype=np.float32)  # positions, then velocities
    env_state = np.empty((frames, 7 if expert is None else 17), dtype=np.float32)

    # The torch backend (GPU PhysX) moves actions with `.to(device)`, so a numpy
    # target would raise; the numpy backend takes them as-is.
    if PHYSICS_BACKEND == "torch":
        import torch

        def to_device(a):
            return torch.as_tensor(a, dtype=torch.float32, device=PHYSICS_DEVICE)
    else:
        def to_device(a):
            return a
    commanded = to_device(targets) if expert is None else None
    cube_xy = _pose7(cube)[:2] if expert is not None else None
    q_measured = None  # joints at the end of the previous frame (push only)

    for i in range(frames):
        if expert is None:
            z1.apply_action(ArticulationAction(joint_positions=commanded[i]))
            action[i] = targets[i]
        else:
            arm = expert.step(i, cube_xy, q_measured)
            velocity = expert.velocity
            if GRIPPER:
                jaw, jaw_rate = pt.gripper_gesture(i, FPS)
                arm, velocity = np.append(arm, jaw), np.append(velocity, jaw_rate)
            action[i] = arm
            # Velocity feedforward so the drives track the moving target
            # (see PushExpert.velocity); the recorded action is the position.
            z1.apply_action(ArticulationAction(
                joint_positions=to_device(action[i]),
                joint_velocities=to_device(velocity.astype(np.float32))))
        for step in range(steps_per_frame):
            world.step(render=stream is not None and step == steps_per_frame - 1)
        if stream is not None:
            stream.add(i, camera.get_rgb())

        # On the GPU pipeline every getter returns a CUDA torch tensor;
        # as_float32 brings it back to the float32 numpy the writer expects.
        positions = as_float32(z1.get_joint_positions())[:n]
        velocities = as_float32(z1.get_joint_velocities())[:n]
        state[i] = np.concatenate([positions, velocities])
        if expert is None:
            cube_pos, cube_rot = cube.get_world_pose()
            env_state[i] = np.concatenate([as_float32(cube_pos), as_float32(cube_rot)])
        else:
            pose0 = _pose7(cube)
            cube_xy, q_measured = pose0[:2], positions
            env_state[i] = np.concatenate([pose0, _pose7(cubes[1]),
                                           np.asarray(goal, dtype=np.float32)])
    data = {"action": action, "observation.state": state,
            "observation.environment_state": env_state}
    if GRIPPER:
        data["observation.state"] = state[:, :n]
        data["observation.velocity"] = state[:, n:]
    if expert is not None:
        data.update(pt.episode_labels(env_state, goal))
    if stream is not None:
        data[IMAGE_KEY] = stream.result()
        if stream.repeated:
            print(f"  warn: {stream.repeated}/{frames} camera readbacks were blank; "
                  "each repeated the previous image")
    return data


def _check_tool_kinematics(z1, kinematics: pt.Z1Kinematics, q) -> None:
    """Print where PhysX has link06 against where the expert's URDF FK puts it,
    at the same measured joints — the expert is open about trusting the URDF,
    so a disagreement must be visible in the log. Diagnostic only, never fatal."""
    try:
        view = z1._articulation_view._physics_view
        names = list(view.shared_metatype.link_names)
        transforms = as_float32(view.get_link_transforms()).reshape(-1, len(names), 7)
        physx = transforms[0, names.index("link06"), :3].astype(np.float64)
        urdf = kinematics.link06_position(q)
        print(f"  link06 check: PhysX {np.round(physx, 4).tolist()} vs URDF FK "
              f"{np.round(urdf, 4).tolist()} -> {np.linalg.norm(physx - urdf) * 1000:.1f} mm apart")
    except Exception as exc:  # noqa: BLE001
        print(f"  link06 check: unavailable ({type(exc).__name__}: {exc})")


def main() -> int:
    from isaacsim.core.api import World
    from isaacsim.core.utils.stage import create_new_stage

    print(f"python: {sys.version.split()[0]}")
    try:
        from isaacsim.core.version import get_version
        print(f"isaac sim: {get_version()[0]}")
    except Exception as exc:  # noqa: BLE001
        print(f"isaac sim: version unavailable ({type(exc).__name__})")
    print(f"config: task={TASK_KIND} root={ROOT} episodes={EPISODES} frames={FRAMES} fps={FPS}")
    if GRIPPER:
        print(f"gripper: ON (Z1_GRIPPER) — {len(JOINTS)} joints {JOINTS}; action and "
              f"observation.state are ({len(JOINTS)},), velocities in observation.velocity")
    print(f"task: {TASK!r}" + (f" (success = cube_0 within {pt.SUCCESS_TOL_M:.2f} m of the goal "
                               "at the last frame)" if TASK_KIND == "push" else " (no task labels)"))
    if SEED_SOURCE == "entropy":
        print(f"run seed: {SEED} (drawn from OS entropy — two runs of this command "
              f"randomize differently)")
        print(f"          replay this exact harvest with Z1_HARVEST_SEED={SEED}")
    else:
        print(f"run seed: {SEED} (from Z1_HARVEST_SEED — this run is a deliberate replay)")

    limits = z1_urdf.joint_limits(gripper=GRIPPER)
    z1_usd, gaps = z1_urdf.ensure_z1_usd(ASSET_CACHE, mesh_root=Path(MESH_ROOT) if MESH_ROOT else None,
                                         gripper=GRIPPER)
    print(f"z1 usd: {z1_usd} (cached={gaps['cached']})")
    print(f"z1 fidelity gaps: {json.dumps({k: v for k, v in gaps.items() if k != 'source'})}")

    # Sweep = the schema every earlier harvest wrote; push = a strict superset
    # (environment_state 7 -> 17, plus next.reward / next.success / next.done).
    # The gripper flag swaps in the 7-joint layout; off, nothing changes.
    features = pt.harvest_features(TASK_KIND, JOINTS, gripper=GRIPPER)
    kinematics = pt.Z1Kinematics(gripper=GRIPPER) if TASK_KIND == "push" else None
    successes, final_distances = 0, []
    steps_per_frame = max(PHYSICS_HZ // FPS, 1)
    randomizations = []
    captured_frames: list[Path] = []

    # ONE World, stage and camera for the whole run. Rebuilding them per episode
    # (`World.clear_instance()` + `create_new_stage()`) left the RTX render
    # product black for every episode after the first, so randomization is now
    # applied by mutating these prims (`apply_randomization`).
    # device=cuda:N makes PhysicsContext switch on GPU dynamics, the GPU
    # broadphase and fabric before world.reset() — the banner below proves it.
    create_new_stage()
    world = World(stage_units_in_meters=1.0, physics_dt=1.0 / PHYSICS_HZ,
                  rendering_dt=1.0 / PHYSICS_HZ,
                  backend=PHYSICS_BACKEND, device=PHYSICS_DEVICE)
    z1, cubes, ground_material, light, marker = build_scene(
        world, dr.sample(SEED, 0, n_cubes=2, task=TASK_KIND), z1_usd)
    camera = add_camera(world)
    world.reset()
    if camera is not None:
        camera.initialize()

    physics = world.get_physics_context()
    print(f"physics: PhysX | device={physics.device} "
          f"| gpu_dynamics={physics.is_gpu_dynamics_enabled()} "
          f"| broadphase={physics.get_broadphase_type()} "
          f"| solver={physics.get_solver_type()} | backend={PHYSICS_BACKEND}")
    print(f"articulation: {z1.num_dof} dof {list(z1.dof_names)}")
    if z1.num_dof < 6:
        print(f"HARVEST_FAIL: the Z1 articulation has {z1.num_dof} dof, expected >= 6 "
              "— the URDF import did not produce a driveable arm")
        return 1
    if GRIPPER:
        # Every command and readback below is indexed by JOINTS, so the import
        # must have produced exactly those dofs in that order.
        if list(z1.dof_names) != JOINTS:
            print(f"HARVEST_FAIL: Z1_GRIPPER=1 expects the dofs {JOINTS}, the imported "
                  f"articulation has {list(z1.dof_names)}")
            return 1
        try:  # where the fixed gripperStator ended up (merge_fixed_joints) — diagnostic
            links = list(z1._articulation_view._physics_view.shared_metatype.link_names)
            print(f"articulation links: {links}")
        except Exception as exc:  # noqa: BLE001
            print(f"articulation links: unavailable ({type(exc).__name__}: {exc})")
        stiffness, damping = set_gripper_drive(z1)
        print(f"gripper drive: {z1_urdf.GRIPPER_JOINT_NAME} position drive, stiffness "
              f"{stiffness:g} N·m/rad, damping {damping:g} N·m·s/rad as PhysX reports them "
              f"(set {pt.GRIPPER_STIFFNESS:g} / {pt.GRIPPER_DAMPING:g}; arm joints keep "
              f"{z1_urdf.USD_STIFFNESS:g} / {z1_urdf.USD_DAMPING:g})")
        if abs(stiffness - pt.GRIPPER_STIFFNESS) > 1e-3 or abs(damping - pt.GRIPPER_DAMPING) > 1e-3:
            print("HARVEST_FAIL: the gripper drive gains did not take — the jaw would run "
                  "on the arm's gains while the dataset claims its own drive")
            return 1
    # The rest pose PhysX parsed from the USD; every episode starts from it.
    home = z1.get_joint_positions()
    home = home.clone() if hasattr(home, "clone") else np.array(home, copy=True)

    # Decided ONCE, after `home` is read (the probe steps physics): LeRobot
    # features are fixed at writer construction, so a camera that cannot render
    # now makes the whole run state-only rather than some episodes image-less.
    record_camera = camera if probe_camera(world, camera, PROBE_BUDGET) else None
    if record_camera is not None:
        features[IMAGE_KEY] = image_feature(height=IMAGE_RES[1], width=IMAGE_RES[0])
        print(f"image feature: {IMAGE_KEY} {IMAGE_RES[0]}x{IMAGE_RES[1]} "
              f"(rendered at {CAMERA_RES[0]}x{CAMERA_RES[1]}), every frame of every episode")
    elif camera is None:
        print("image feature: dropped — camera disabled (Z1_HARVEST_CAMERA=0); "
              "the dataset is state-only")
    else:
        print(f"image feature: dropped — the camera probe found no image within "
              f"{PROBE_BUDGET} rendered frames; the dataset is state-only for every episode")
    writer = LeRobotV3Writer(root=ROOT, fps=FPS, robot_type=ROBOT_TYPE,
                             features=features, task=TASK)

    for episode in range(EPISODES):
        randomization = dr.sample(SEED, episode, n_cubes=2, task=TASK_KIND)
        randomizations.append(randomization)
        print(dr.summarize(randomization))

        episode_t0 = time.perf_counter()
        apply_randomization(world, randomization, cubes, ground_material, light, marker)
        world.reset()
        if GRIPPER:
            set_gripper_drive(z1)  # the reset re-parsed the USD's importer gains
        home_arm(z1, home)

        # Captured BEFORE the sweep, so the frame shows the randomized scene at
        # rest — that is the conditioning image a world model should imagine
        # forward from, not a blurred mid-motion pose.
        frame_path = Path(ROOT) / "sim_frames" / f"episode_{episode:06d}.png"
        rest_frame = capture_frame(world, camera, frame_path) if camera is not None else None
        if rest_frame is not None:
            randomization["sim_frame"] = str(frame_path)
            captured_frames.append(frame_path)
            print(f"  sim frame: {frame_path} ({CAMERA_RES[0]}x{CAMERA_RES[1]})")
        elif frame_path.exists():
            # A frame from an EARLIER harvest at this root. Leaving it would let
            # `make wm.rollout.sim --episode N` silently condition on a previous
            # run's scene, which is worse than having no frame at all.
            frame_path.unlink()
            print(f"  removed a stale frame from an earlier run: {frame_path}")

        t0 = time.perf_counter()
        if TASK_KIND == "push":
            goal = randomization["goal"]["position_m"]
            expert = pt.PushExpert(kinematics, as_float32(home), dr.spawn_pose(
                randomization["cubes"][0])[0][:2], randomization["cubes"][0]["size_m"],
                goal, FRAMES, FPS)
            data = record_episode(world, z1, cubes, None, FRAMES, steps_per_frame,
                                  camera=record_camera, rest_frame=rest_frame,
                                  expert=expert, goal=goal)
        else:
            targets = waypoint_policy(limits, dr.episode_seed(SEED, episode), FRAMES)
            data = record_episode(world, z1, cubes, targets, FRAMES, steps_per_frame,
                                  camera=record_camera, rest_frame=rest_frame)
        moved = float(np.abs(data["observation.state"][-1, :6]
                             - data["observation.state"][0, :6]).max())
        now = time.perf_counter()
        print(f"  episode {episode}: {FRAMES} frames in {now - t0:.2f}s, "
              f"max joint travel {moved:.3f} rad "
              f"(episode wall-clock {now - episode_t0:.2f}s incl. randomize + reset + frame)")
        if moved < 1e-3:
            print("HARVEST_FAIL: the arm did not move — the drives are not tracking the "
                  "commanded positions, so these episodes would record nothing")
            return 1
        if GRIPPER:
            jaw = data["observation.state"][:, JOINTS.index(z1_urdf.GRIPPER_JOINT_NAME)]
            jaw_range = float(jaw.max() - jaw.min())
            print(f"  gripper ep{episode}: measured {z1_urdf.GRIPPER_JOINT_NAME} "
                  f"{jaw.min():.3f}..{jaw.max():.3f} rad (range {jaw_range:.3f}), commanded "
                  f"{data['action'][:, -1].min():.3f}..{data['action'][:, -1].max():.3f}")
            if jaw_range < 1e-2:
                print("HARVEST_FAIL: the gripper joint did not move — its drive is not "
                      "tracking the commanded jaw positions")
                return 1
        if TASK_KIND == "push":
            line, ok, final = pt.summarize_episode(episode, data["observation.environment_state"], goal)
            print(line)
            track = np.abs(data["action"][:, :6] - data["observation.state"][:, :6]).max(axis=0)
            print(f"  push ep{episode}: hover IK error {expert.hover_err * 1000:.1f} mm, "
                  f"re-approaches {expert.reapproaches}, "
                  f"final phase {expert.phase}, max |command - measured| per joint "
                  f"{np.round(track, 3).tolist()} rad")
            if episode == 0:
                _check_tool_kinematics(z1, kinematics, data["observation.state"][-1, :6])
            randomization["final_goal_distance_m"] = final
            randomization["success"] = ok
            randomization["reapproaches"] = expert.reapproaches
            successes += ok
            final_distances.append(final)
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
    if IMAGE_KEY in info["features"]:
        print(f"  image feature: {IMAGE_KEY} shape {info['features'][IMAGE_KEY]['shape']} "
              f"on all {info['total_frames']} frames")
    else:
        print("  image feature: none (state-only dataset)")
    # What THIS run captured, not what is on disk: globbing the directory counted
    # a previous run's files, so a harvest whose camera produced one usable frame
    # still reported five.
    if captured_frames:
        episodes_with_frames = [int(p.stem.rsplit("_", 1)[1]) for p in captured_frames]
        print(f"  sim frames: {len(captured_frames)}/{EPISODES} in "
              f"{Path(ROOT) / 'sim_frames'} — episodes {episodes_with_frames} "
              f"(condition a world model on one with `make wm.rollout.sim "
              f"ARGS=\"--episode {episodes_with_frames[0]}\"`)")
    else:
        print("  sim frames: none — dataset is state-only, so the world-model "
              "rollouts have no sim image to condition on")
    if TASK_KIND == "push":
        print(f"  final cube_0-to-goal distances (m): {[round(d, 4) for d in final_distances]}")
        print(f"task success: {successes}/{EPISODES} (cube_0 within {pt.SUCCESS_TOL_M:.2f} m "
              "of the goal at the last frame)")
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
