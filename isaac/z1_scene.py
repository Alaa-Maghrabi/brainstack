"""The Z1 push scene, shared by the harvest and the eval — no Kit boot at import.

`z1_harvest.py`, `z1_eval.py` and `z1_brain.py` each construct a `SimulationApp` at import and
then need the same stage: ground + light + Z1 + two cubes + goal marker, built
ONCE per run and randomized in place. Those pieces live here so the eval rolls a
policy out in exactly the scene the training data came from, not in a copy that
can drift. Every `isaacsim` / `pxr` import is inside a function: the module is
importable without Isaac (the offline suites read it), and callable only after
the caller has built its `SimulationApp`.

Nothing here reads the environment. The callers own their knobs (`Z1_HARVEST_*`,
`Z1_EVAL_*`) and pass values in.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import domain_randomization as dr
from frames import _blank, to_rgb_uint8
import pick_place_task as ppt
import push_task as pt
from sim_arrays import as_float32
import z1_urdf

PHYSICS_HZ = 120
ROBOT_TYPE = "unitree_z1_sim"
GOAL_MARKER_M = (2 * pt.SUCCESS_TOL_M, 2 * pt.SUCCESS_TOL_M, 0.002)  # the tolerance square
# Where the one fixed RGB camera sits and looks (world axes, degrees).
CAMERA_POSITION_M = (1.30, 0.0, 0.75)
CAMERA_EULER_DEG = (0.0, 32.0, 180.0)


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
    if randomization.get("task") == ppt.TASK_KIND:
        # Pick-and-place only: the jaws hold the cube by friction, so the cubes
        # get a grippier material than DynamicCuboid's default (static 0.2).
        # The push and sweep scenes keep that default, untouched.
        for cube in cubes:
            grip_cube(cube)
    # Push task: a flat, collision-free square on the table at the goal, the
    # size of the success tolerance, so an image-conditioned policy can SEE
    # where the cube has to go (the goal is also in environment_state).
    # Pick-and-place: the same prim is the green pad, `pad_size_m` on a side.
    marker = None
    if "goal" in randomization:
        from isaacsim.core.api.objects import VisualCuboid

        marker = world.scene.add(VisualCuboid(
            prim_path="/World/goal_marker", name="goal_marker",
            position=goal_marker_position(randomization), size=1.0,
            scale=np.array(goal_marker_scale(randomization)), color=np.array([0.1, 0.8, 0.2]),
        ))
    return z1, cubes, ground_material, light, marker


def goal_marker_scale(randomization: dict) -> tuple[float, float, float]:
    """The marker's footprint: the push's tolerance square, or the pad."""
    side = randomization["goal"].get("pad_size_m")
    return GOAL_MARKER_M if side is None else (float(side), float(side), GOAL_MARKER_M[2])


def grip_cube(cube) -> None:
    """Set the cube's own physics material to `pick_place_task.CUBE_FRICTION`
    (static and dynamic). DynamicCuboid authors one material per cube at
    creation; it is edited in place so the collision offsets it set stay."""
    from isaacsim.core.api.materials import PhysicsMaterial

    material = cube.get_applied_physics_material()
    if material is None:
        material = PhysicsMaterial(prim_path=f"{cube.prim_path}_grip_material",
                                   static_friction=ppt.CUBE_FRICTION,
                                   dynamic_friction=ppt.CUBE_FRICTION, restitution=0.0)
        cube.apply_physics_material(material)
    material.set_static_friction(ppt.CUBE_FRICTION)
    material.set_dynamic_friction(ppt.CUBE_FRICTION)


def goal_marker_position(randomization: dict) -> np.ndarray:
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
        position = goal_marker_position(randomization)
        marker.set_world_pose(position=position)
        marker.set_default_state(position=position)


def home_arm(z1, home) -> None:
    """Put the arm back at its rest pose with zero velocity and a matching
    drive target, so an episode never starts where the previous sweep ended."""
    from isaacsim.core.utils.types import ArticulationAction

    z1.set_joint_positions(home)
    z1.set_joint_velocities(home * 0)
    z1.apply_action(ArticulationAction(joint_positions=home))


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


def pose7(prim) -> np.ndarray:
    position, orientation = prim.get_world_pose()
    return np.concatenate([as_float32(position), as_float32(orientation)])


def check_tool_kinematics(z1, kinematics: pt.Z1Kinematics, q) -> None:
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


def set_gripper_drive(z1, joints, backend: str, device: str) -> tuple[float, float]:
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
    if backend == "torch":
        import torch

        gains = torch.as_tensor(gains, device=device)
    view.set_gains(kps=gains[:, :1], kds=gains[:, 1:],
                   joint_names=[z1_urdf.GRIPPER_JOINT_NAME])
    index = list(joints).index(z1_urdf.GRIPPER_JOINT_NAME)
    kps, kds = view.get_gains()
    return float(as_float32(kps)[0, index]), float(as_float32(kds)[0, index])


def add_camera(resolution: tuple[int, int]):
    """One fixed RGB camera looking back at the arm.

    Isaac's `Camera` wrapper uses `camera_axes="world"` (+Z up, +X forward), so
    an identity orientation looks along +X. Hence yaw 180 to face back at the
    origin and a pitch down onto the workspace.
    """
    from isaacsim.core.utils.rotations import euler_angles_to_quat
    from isaacsim.sensors.camera import Camera

    camera = Camera(prim_path="/World/harvest_camera", name="harvest_camera",
                    resolution=resolution)
    camera.set_world_pose(np.array(CAMERA_POSITION_M),
                          euler_angles_to_quat(np.array(CAMERA_EULER_DEG), degrees=True),
                          camera_axes="world")
    return camera


def device_mover(backend: str, device: str):
    """`f(array)` that puts a command where `apply_action` wants it: the torch
    backend (GPU PhysX) moves actions with `.to(device)`, so a numpy target
    would raise; the numpy backend takes them as-is."""
    if backend == "torch":
        import torch

        return lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    return lambda a: a


RESET_WARMUP = 8   # rendered frames after every reset, as the harvest's rest frame


class SceneEnv:
    """The scene behind a closed loop (`eval_loop.run_episode`, `brain_loop.run_episode`):
    reset = the harvest's randomize-in-place + home, step = one recorded frame
    of PhysX with the last substep rendered, so the frame and the state describe
    the same instant. Built once per run around the prims `build_scene` made."""

    def __init__(self, world, z1, cubes, ground_material, light, marker, camera,
                 home, joints, gripper: bool, steps_per_frame: int,
                 backend: str, device: str) -> None:
        self.world, self.z1, self.cubes = world, z1, cubes
        self.ground_material, self.light, self.marker = ground_material, light, marker
        self.camera, self._home, self.joints, self.gripper = camera, home, joints, gripper
        self.steps_per_frame = steps_per_frame
        self.backend, self.device = backend, device
        self.home = as_float32(home)
        self.to_device = device_mover(backend, device)

    def measure(self) -> dict:
        n = len(self.joints)
        return {"joint_positions": as_float32(self.z1.get_joint_positions())[:n],
                "joint_velocities": as_float32(self.z1.get_joint_velocities())[:n],
                "cube_0": pose7(self.cubes[0]),
                "cube_1": pose7(self.cubes[1])}

    def reset(self, randomization: dict, warmup_budget: int):
        apply_randomization(self.world, randomization, self.cubes,
                            self.ground_material, self.light, self.marker)
        self.world.reset()
        if self.gripper:  # the reset re-parsed the USD's importer gains
            set_gripper_drive(self.z1, self.joints, self.backend, self.device)
        home_arm(self.z1, self._home)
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
