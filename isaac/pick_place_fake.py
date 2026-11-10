#!/usr/bin/env python3
"""A kinematic stand-in for the Z1 pick-and-place scene — no Isaac, Kit or GPU.

`FakeSim` is what the offline suites drive in place of PhysX:
`test_pick_place_offline.py` runs the scripted expert against it, and
`FakeSceneEnv` wraps it as the scene behind the closed-loop runner's
(`brain_loop.py`) `--dry-run` and tests. One fake, so the two cannot drift apart.

THIS IS NOT A PHYSICS RESULT: see the class docstring for what it models.
"""

from __future__ import annotations

import math

import numpy as np

import domain_randomization as dr
import pick_place_task as ppt
import push_task as pt

KIN = pt.Z1Kinematics(gripper=True)
GEOMETRY = ppt.GraspGeometry.load()


class FakeSim:
    """A kinematic stand-in for the PhysX scene, for the expert's logic only.

    Models: joints that lag their targets (first order, `lag` per frame) and
    sit a constant `sag` off them (what the importer's drives do, per
    isaac-sim.md); a cube resting on the table; the closing jaw pushing the
    cube onto the fixed pad; a grasp once both pads touch it (the cube then
    rides with link06); a release when the jaw reopens (the cube drops straight
    down). `slips` makes that many grasps fail: the cube is knocked sideways
    out of the jaws and turned, as a bad closure would.

    Records as `violations` anything a real scene would punish: the jaws
    arriving over the cube not open wide enough, off-centre, tilted or not
    square to its faces; the fixed pad inside the cube; the tips in the table.

    Does NOT model: contact forces, friction, whether the angled pads actually
    hold the cube, inertia, or collisions with cube_1. Those are the GPU run's.
    """

    def __init__(self, cube_xy, yaw: float, size: float, lag: float = 0.6,
                 sag=(0.03, -0.04, 0.02, 0.0, 0.0, 0.0), slips: int = 0) -> None:
        self.q = np.zeros(7)
        self.size = float(size)
        self.cube = np.array([cube_xy[0], cube_xy[1], self.size / 2.0], dtype=np.float64)
        self.yaw = float(yaw)
        self.lag, self.sag = float(lag), np.asarray(sag, dtype=np.float64)
        self.slips = int(slips)
        self.held: np.ndarray | None = None
        self.held_angle = 0.0
        self.engaged = False          # the jaws are down around the cube
        self.grasps = 0
        self.drop_heights: list[float] = []
        self.violations: list[str] = []

    def cube_pose(self) -> np.ndarray:
        return np.array([*self.cube, math.cos(self.yaw / 2), 0.0, 0.0, math.sin(self.yaw / 2)])

    def step(self, command) -> None:
        target = np.asarray(command, dtype=np.float64).copy()
        target[:6] += self.sag
        self.q += self.lag * (target - self.q)
        T = KIN.frames(self.q[:6])[-1]
        R, t = T[:3, :3], T[:3, 3]
        tip = R @ KIN.tool_tip_local + t
        angle = -self.q[6]
        if tip[2] < 0.004:
            self.violations.append(f"jaw tips {tip[2] * 1000:.1f} mm above the table")
        if self.held is not None:
            if angle > self.held_angle + 0.02:      # released: straight down
                self.drop_heights.append(float(self.cube[2] - self.size / 2.0))
                self.cube[2] = self.size / 2.0
                self.held = None
            else:
                self.cube = R @ self.held + t
            return

        local = R.T @ (self.cube - t)
        axis, opening = R @ KIN.tool_axis_local, R @ ppt.OPEN_AXIS_LOCAL
        around = (tip[2] < self.size - 0.002 and abs(local[2]) < 0.09
                  and abs(local[1]) < (GEOMETRY.width_y + self.size) / 2.0)
        if not around:
            self.engaged = False
            return
        back = self.size - tip[2]                   # cube's top edge, back from the tips
        face_gap = local[2] - self.size / 2.0 - GEOMETRY.stator_pad_z
        gap = GEOMETRY.gap(angle, back)
        if not self.engaged:                        # the moment the jaws come down around it
            self.engaged = True
            square = max(abs(float(np.dot(opening[:2], f[:2])))
                         for f in ppt.PickPlaceExpert._faces(self.yaw))
            if axis[2] > -0.995:
                self.violations.append("tool not vertical over the cube")
            if square < math.cos(math.radians(3.0)):
                self.violations.append("jaws not square to the cube's faces")
            if abs(local[1]) > 0.012:
                self.violations.append(f"cube {local[1] * 1000:.1f} mm off the jaws' centre line")
            if face_gap < 0.0 or gap < self.size + face_gap + 0.004:
                self.violations.append(
                    f"jaws came down on the cube (fixed pad gap {face_gap * 1000:.1f} mm, "
                    f"opening {gap * 1000:.1f} mm for a {self.size * 1000:.0f} mm cube)")
        if face_gap < -0.0015:
            self.violations.append(f"fixed pad {-face_gap * 1000:.1f} mm inside the cube")
        if gap < self.size + face_gap:              # the moving jaw pushes the cube over
            shift = min(self.size + face_gap - gap, max(face_gap, 0.0))
            self.cube[:2] -= opening[:2] * shift
            face_gap -= shift
        if gap <= self.size + 5e-4 and face_gap <= 5e-4:
            if self.slips > 0:                      # a failed closure: knocked out, turned
                self.slips -= 1
                side = R @ np.cross(ppt.OPEN_AXIS_LOCAL, KIN.tool_axis_local)
                self.cube[:2] += side[:2] * 0.07
                self.yaw += 0.4
                return
            self.grasps += 1
            self.held = R.T @ (self.cube - t)
            self.held_angle = angle


class FakeSceneEnv:
    """`FakeSim` behind the env interface the closed loops drive
    (`z1_scene.SceneEnv`'s: `home`, `reset`, `step`, `rerender`, `measure`).

    The camera is a drawn top view (x 0..0.7 m down the picture, y -0.4..0.4 m
    across it): the pad green, the cubes in their randomized colours, the jaw
    tips white. It is a function of the scene state only, so two resets with
    the same randomization give the same picture — what the runner's
    start-frame check relies on.

    `blanks` scripts the camera: `{(reset_number, frame): n}` makes the next
    `n` readbacks of that instant black (frame -1 = the frame after the reset;
    reset_number counts resets from 0).
    """

    X_M, Y_M = (0.0, 0.7), (-0.4, 0.4)

    def __init__(self, res: tuple[int, int] = (128, 96), blanks: dict | None = None,
                 lag: float = 0.6, sag=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), slips: int = 0) -> None:
        self.res = (int(res[0]), int(res[1]))
        self.home = np.zeros(7, dtype=np.float32)
        self.blanks = dict(blanks or {})
        self.fake = {"lag": lag, "sag": sag, "slips": slips}
        self.sim: FakeSim | None = None
        self.randomization: dict | None = None
        self.resets, self.t, self.steps, self.rerenders = -1, -1, 0, 0
        self.commands: list[np.ndarray] = []

    # -- camera ---------------------------------------------------------------
    def _pixel(self, xy) -> tuple[int, int]:
        w, h = self.res
        u = (float(xy[1]) - self.Y_M[0]) / (self.Y_M[1] - self.Y_M[0]) * (w - 1)
        v = (float(xy[0]) - self.X_M[0]) / (self.X_M[1] - self.X_M[0]) * (h - 1)
        return int(np.clip(round(u), 0, w - 1)), int(np.clip(round(v), 0, h - 1))

    def _square(self, image, xy, side_m: float, rgb) -> None:
        w, h = self.res
        u, v = self._pixel(xy)
        ru = max(int(round(side_m / (self.Y_M[1] - self.Y_M[0]) * w / 2.0)), 1)
        rv = max(int(round(side_m / (self.X_M[1] - self.X_M[0]) * h / 2.0)), 1)
        image[max(v - rv, 0):v + rv + 1, max(u - ru, 0):u + ru + 1] = rgb

    def _frame(self) -> np.ndarray:
        w, h = self.res
        left = self.blanks.get((self.resets, self.t), 0)
        if left:
            self.blanks[(self.resets, self.t)] = left - 1
            return np.zeros((h, w, 4), dtype=np.uint8)
        image = np.full((h, w, 3), 60, dtype=np.uint8)
        image[::8, :, :] = 75                       # a table grid: never one flat colour
        image[:, ::8, :] = 75
        r = self.randomization
        self._square(image, r["goal"]["position_m"][:2], r["goal"]["pad_size_m"], (25, 200, 50))
        lift = max(float(self.sim.cube[2]) - self.sim.size / 2.0, 0.0)
        shades = (1.0 + 0.6 * min(lift / 0.08, 1.0), 1.0)   # a lifted cube_0 is drawn brighter
        spots = (self.sim.cube[:2], r["cubes"][1]["position_xy_m"])
        for spec, xy, shade in zip(r["cubes"], spots, shades):
            self._square(image, xy, spec["size_m"],
                         tuple(int(min(c * 255 * shade, 255)) for c in spec["rgb"]))
        tip = KIN.tool(self.sim.q[:6])[0]
        self._square(image, tip[:2], 0.012, (255, 255, 255))
        return np.concatenate([image, np.full((h, w, 1), 255, dtype=np.uint8)], axis=2)

    # -- the env interface ------------------------------------------------------
    def measure(self) -> dict:
        other = np.concatenate(dr.spawn_pose(self.randomization["cubes"][1]))
        return {"joint_positions": self.sim.q.astype(np.float32),
                "joint_velocities": np.zeros(7, dtype=np.float32),
                "cube_0": self.sim.cube_pose().astype(np.float32),
                "cube_1": other.astype(np.float32)}

    def reset(self, randomization: dict, warmup_budget: int):
        cube = randomization["cubes"][0]
        self.randomization = randomization
        self.sim = FakeSim(cube["position_xy_m"], cube["yaw_rad"], cube["size_m"], **self.fake)
        self.resets, self.t = self.resets + 1, -1
        return self._frame(), self.measure()

    def step(self, positions, velocities):
        self.t, self.steps = self.t + 1, self.steps + 1
        command = np.asarray(positions, dtype=np.float64)
        self.commands.append(command.copy())
        self.sim.step(command)
        return self._frame(), self.measure()

    def rerender(self):
        self.rerenders += 1
        return self._frame()
