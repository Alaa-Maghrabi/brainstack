#!/usr/bin/env python3
"""Make Unitree's Z1 URDF importable offline, and convert it to USD.

Two halves, deliberately separated:

* `prepare_urdf()` is pure XML and imports nothing from Isaac, so
  `test_harvest_offline.py` can prove the rewrite is sound without a GPU.
* `urdf_to_usd()` runs Isaac's 6.0 `URDFImporter` and is only reachable inside
  the container.

THE PROBLEM IT SOLVES. Unitree's `z1.urdf` points its visuals at
`package://z1_description/meshes/visual/*.dae`, which resolves only inside a
built ROS workspace. This stack has no ROS and vendors no meshes (see
`assets/z1/PROVENANCE.md`). The saving grace, checked in the file rather than
assumed: **every collision shape in that URDF is a primitive cylinder**, so the
physics is complete without meshes and only appearance is at stake. The rewrite
replaces each unresolvable mesh visual with that link's own collision
primitives, and reports exactly what it substituted so the gap is recorded
rather than silently absorbed.
"""

from __future__ import annotations

import copy
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENDORED_URDF = HERE / "assets" / "z1" / "z1.urdf"
JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]


def joint_limits(urdf_path: str | Path = VENDORED_URDF) -> dict[str, tuple[float, float]]:
    """`{joint: (lower, upper)}` read from the URDF — never hardcoded here, so a
    different Z1 revision cannot silently disagree with the harvest's policy."""
    root = ET.parse(urdf_path).getroot()
    limits = {}
    for joint in root.findall("joint"):
        if joint.get("type") != "revolute":
            continue
        limit = joint.find("limit")
        if limit is not None:
            limits[joint.get("name")] = (float(limit.get("lower")), float(limit.get("upper")))
    return limits


def _mesh_is_resolvable(filename: str, mesh_root: Path | None) -> bool:
    if not filename.startswith("package://"):
        return True  # a relative or absolute path — leave it to the importer
    if mesh_root is None:
        return False
    rel = filename[len("package://"):].split("/", 1)
    return len(rel) == 2 and (mesh_root / rel[1]).exists()


def prepare_urdf(dest_dir: str | Path, src: str | Path = VENDORED_URDF,
                 mesh_root: Path | None = None) -> tuple[Path, dict]:
    """Write an import-ready copy of the URDF into `dest_dir`.

    Returns `(path, gaps)` where `gaps` records what had to be substituted:
    `{"links_visuals_substituted": [...], "links_without_collision": [...]}`.
    Both belong in the run log — a "coarse import" that does not say where it is
    coarse is just an undocumented one.
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    tree = ET.parse(src)
    root = tree.getroot()

    substituted, dropped, no_collision = [], [], []
    for link in root.findall("link"):
        name = link.get("name")
        collisions = link.findall("collision")
        if link.find("inertial") is not None and not collisions:
            # Pre-existing in Unitree's file, not caused by this rewrite — but a
            # dynamic link the solver cannot collide with is worth naming.
            no_collision.append(name)

        mesh_visuals = [v for v in link.findall("visual")
                        if v.find("geometry/mesh") is not None
                        and not _mesh_is_resolvable(v.find("geometry/mesh").get("filename"), mesh_root)]
        if not mesh_visuals:
            continue
        for visual in mesh_visuals:
            link.remove(visual)
        if collisions:
            # Same shape the solver already uses for contact, so the arm looks
            # like what it physically is rather than like nothing at all.
            for collision in collisions:
                visual = ET.SubElement(link, "visual")
                origin = collision.find("origin")
                if origin is not None:
                    visual.append(copy.deepcopy(origin))
                visual.append(copy.deepcopy(collision.find("geometry")))
            substituted.append(name)
        else:
            dropped.append(name)

    out = dest_dir / Path(src).name
    tree.write(out, encoding="utf-8", xml_declaration=True)
    gaps = {
        "source": str(src),
        "mesh_root": str(mesh_root) if mesh_root else None,
        "links_visuals_substituted": substituted,
        "links_left_invisible": dropped,
        "links_without_collision": no_collision,
    }
    return out, gaps


def urdf_to_usd(urdf_path: str | Path, out_dir: str | Path,
                stiffness: float = 400.0, damping: float = 40.0) -> str:
    """Convert with Isaac Sim 6.0's `URDFImporter`; returns the USD path.

    Isaac 6.0 replaced the old `_urdf.acquire_urdf_interface()` C-binding with
    `URDFImporter` / `URDFImporterConfig` — this is the 6.0 API, read off the
    6.0.1 `isaacsim-asset` wheel.

    The drive settings matter for a harvest: the joints are imported as
    POSITION-target force drives, because the scripted policy commands joint
    positions and an untargeted drive would leave the arm limp under gravity.
    """
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = URDFImporterConfig(
        urdf_path=str(urdf_path),
        usd_path=str(out_dir),
        merge_fixed_joints=True,
        fix_base=True,                    # the arm is bolted to the table
        collision_type="Convex Hull",
        allow_self_collision=False,
        joint_drive_type="force",
        joint_target_type="position",
        override_joint_stiffness=stiffness,
        override_joint_damping=damping,
    )
    return URDFImporter(config).import_urdf()


def ensure_z1_usd(cache_dir: str | Path, mesh_root: Path | None = None,
                  force: bool = False) -> tuple[str, dict]:
    """Prepared URDF -> USD, cached on NFS so only the first harvest pays for it."""
    cache_dir = Path(cache_dir)
    urdf, gaps = prepare_urdf(cache_dir / "urdf", mesh_root=mesh_root)
    usd_dir = cache_dir / "usd"
    existing = sorted(usd_dir.glob("*.usd")) + sorted(usd_dir.glob("*.usda"))
    if existing and not force:
        return str(existing[0]), {**gaps, "cached": True}
    if force and usd_dir.exists():
        shutil.rmtree(usd_dir)
    return urdf_to_usd(urdf, usd_dir), {**gaps, "cached": False}
