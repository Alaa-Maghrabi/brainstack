#!/usr/bin/env python3
"""Derive primitive collision boxes for the Z1 gripper from Unitree's STLs.

Unitree's gripper links collide with meshes
(`package://z1_description/meshes/collision/z1_Gripper{Stator,Mover}.STL`),
which this repo does not vendor (3.3 MB, and `package://` resolves only inside
a ROS workspace). This tool MEASURES those meshes and writes the boxes that
`isaac/z1_urdf.py` substitutes for them — so the numbers in
`isaac/assets/z1/z1_gripper_collision.json` are read off Unitree's geometry,
not typed by hand.

Method: cut each mesh along the link's X axis (the axis the jaws extend along)
at the cuts in `X_CUTS`, clip the triangles to each slab, and take the slab's
axis-aligned bounding box, rounded to 0.1 mm. One box per slab.

Maintainer tool, host-side (numpy only). `scripts/z1_gripper_vendor.sh` runs
it against a fresh download of the pinned commit.

    python3 scripts/z1_gripper_collision.py --mesh-dir DIR            # print JSON
    python3 scripts/z1_gripper_collision.py --mesh-dir DIR --profile  # slab table
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

COMMIT = "f10d1c6add85785542fed20fc5e3b4e66a13f64b"
RAW = ("https://raw.githubusercontent.com/unitreerobotics/unitree_ros/"
       f"{COMMIT}/robots/z1_description/meshes/collision/")

# link -> (mesh file, x cuts in the link frame, metres). The cuts sit where the
# mesh's z-profile steps (see --profile):
#   gripperStator: body | jaw arm | pad. At x = 0.083 the top of the mesh drops
#     from +15 mm to -19 mm: everything beyond is the fixed lower jaw, and from
#     x = 0.119 its top is the flat pad at z = -9 mm.
#   gripperMover: hub | jaw arm | pad. The hub (around the joint axis) ends near
#     x = 0.02; from x = 0.07 (= the stator's 0.119, the joint sits at 0.049)
#     the underside is the flat pad at z = -9 mm that meets the stator's pad
#     when the joint is at 0 (closed).
X_CUTS = {
    "gripperStator": ("z1_GripperStator.STL", [0.083, 0.119]),
    "gripperMover": ("z1_GripperMover.STL", [0.02, 0.07]),
}


def load_binary_stl(path: Path) -> np.ndarray:
    """(n, 3, 3) float64 triangle vertices of a binary STL."""
    data = path.read_bytes()
    (count,) = struct.unpack_from("<I", data, 80)
    if len(data) != 84 + 50 * count:
        raise ValueError(f"{path} is not a binary STL ({len(data)} bytes, {count} triangles)")
    record = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    return np.frombuffer(data, dtype=record, count=count, offset=84)["v"].astype(np.float64)


def slab_points(tris: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Every point that bounds the part of the mesh with lo <= x <= hi: the
    vertices inside the slab plus where triangle edges cross either cut plane."""
    verts = tris.reshape(-1, 3)
    points = [verts[(verts[:, 0] >= lo) & (verts[:, 0] <= hi)]]
    a = tris.reshape(-1, 3)
    b = np.roll(tris, -1, axis=1).reshape(-1, 3)
    for plane in (lo, hi):
        da, db = a[:, 0] - plane, b[:, 0] - plane
        crossing = (da * db) < 0
        t = da[crossing] / (da[crossing] - db[crossing])
        points.append(a[crossing] + t[:, None] * (b[crossing] - a[crossing]))
    return np.concatenate(points)


def _round(value: float) -> float:
    return round(float(value), 4) + 0.0  # + 0.0 turns -0.0 into 0.0


def derive(mesh_dir: Path) -> dict:
    links, files = {}, {}
    for link, (mesh, cuts) in X_CUTS.items():
        path = mesh_dir / mesh
        tris = load_binary_stl(path)
        files[mesh] = {"url": RAW + mesh,
                       "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                       "triangles": int(len(tris))}
        xs = tris[:, :, 0]
        edges = [float(xs.min())] + list(cuts) + [float(xs.max())]
        boxes = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            pts = slab_points(tris, lo, hi)
            mins = [_round(v) for v in pts.min(axis=0)]
            maxs = [_round(v) for v in pts.max(axis=0)]
            boxes.append({"xyz": [_round((a + b) / 2.0) for a, b in zip(mins, maxs)],
                          "size": [_round(b - a) for a, b in zip(mins, maxs)]})
        links[link] = {"mesh": mesh, "x_cuts": list(cuts), "boxes": boxes}
    return {
        "generated_by": "scripts/z1_gripper_collision.py",
        "commit": COMMIT,
        "method": ("mesh cut along link X at x_cuts, triangles clipped to each slab, "
                   "one axis-aligned bounding box per slab, rounded to 0.1 mm; "
                   "xyz = box centre, size = full extents, metres, link frame"),
        "meshes": files,
        "links": links,
    }


def profile(mesh_dir: Path, step: float) -> None:
    for link, (mesh, cuts) in X_CUTS.items():
        tris = load_binary_stl(mesh_dir / mesh)
        xs = tris[:, :, 0]
        print(f"{link} ({mesh}, {len(tris)} triangles, cuts {cuts})")
        lo = float(xs.min())
        while lo < float(xs.max()) - 1e-9:
            hi = min(lo + step, float(xs.max()))
            pts = slab_points(tris, lo, hi)
            print(f"  x [{lo:+.4f}, {hi:+.4f}]  y [{pts[:, 1].min():+.4f}, {pts[:, 1].max():+.4f}]"
                  f"  z [{pts[:, 2].min():+.4f}, {pts[:, 2].max():+.4f}]")
            lo = hi


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh-dir", type=Path, required=True,
                        help="directory holding the two collision STLs")
    parser.add_argument("--profile", action="store_true",
                        help="print the per-slab extents the cuts were chosen from")
    parser.add_argument("--step", type=float, default=0.01, help="--profile slab width (m)")
    args = parser.parse_args()
    if args.profile:
        profile(args.mesh_dir, args.step)
        return 0
    sys.stdout.write(json.dumps(derive(args.mesh_dir), indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
