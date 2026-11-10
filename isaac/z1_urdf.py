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
primitives, and reports exactly what it substituted or added so the gap is
recorded rather than silently absorbed.

One pre-existing physics hole besides: link01 and link05 ship with an inertial
block but no collision shape at all, so the arm would pass straight through
anything they should stop on. `prepare_urdf()` patches each with a primitive
cylinder spanning the joint origins the link connects — length and centre from
that span, radius from the neighbouring links' cylinders — and reports the
addition under `links_collision_added`.

THE GRIPPER (`prepare_urdf(gripper=True)`, off by default). Unitree's z1.urdf
is the arm alone; the gripper lives behind `UnitreeGripper:=true` in the xacro
it was expanded from. `assets/z1/z1_gripper.urdf.fragment` is exactly what that
switch adds to xacro's output (two links, a fixed mount and the revolute
`jointGripper`), and it is grafted after the last arm link — where xacro puts
it. Its collision geometry is mesh-only, so each mesh is replaced by boxes
measured off Unitree's STLs (`assets/z1/z1_gripper_collision.json`) and the
swap is reported under `links_collision_substituted`.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENDORED_URDF = HERE / "assets" / "z1" / "z1.urdf"
GRIPPER_FRAGMENT = HERE / "assets" / "z1" / "z1_gripper.urdf.fragment"
GRIPPER_COLLISION = HERE / "assets" / "z1" / "z1_gripper_collision.json"
JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
GRIPPER_JOINT_NAME = "jointGripper"   # joint 7: 0 = closed, lower limit = open
GRIPPER_LINK_NAMES = ["gripperStator", "gripperMover"]


def joint_names(gripper: bool = False) -> list[str]:
    """The actuated joints in URDF order: the six arm joints, plus the gripper
    joint when the arm is built with one."""
    return JOINT_NAMES + [GRIPPER_JOINT_NAME] if gripper else list(JOINT_NAMES)


def joint_limits(urdf_path: str | Path = VENDORED_URDF,
                 gripper: bool = False) -> dict[str, tuple[float, float]]:
    """`{joint: (lower, upper)}` read from the URDF — never hardcoded here, so a
    different Z1 revision cannot silently disagree with the harvest's policy.
    `gripper=True` adds the gripper joint's limits, read from the fragment."""
    root = ET.parse(urdf_path).getroot()
    joints = root.findall("joint")
    if gripper:
        joints += ET.fromstring(
            f"<fragment>{GRIPPER_FRAGMENT.read_text()}</fragment>").findall("joint")
    limits = {}
    for joint in joints:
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


def _child_joint_origin(root, link_name):
    """The xyz of the first joint that leaves `link_name`, in the link's own
    frame — the vector from the link frame to where the next link begins.
    None if the link has no child joint, so there is no span to measure."""
    for joint in root.findall("joint"):
        parent = joint.find("parent")
        if parent is not None and parent.get("link") == link_name:
            origin = joint.find("origin")
            if origin is None:
                return (0.0, 0.0, 0.0)
            return tuple(float(v) for v in origin.get("xyz", "0 0 0").split())
    return None


def _adjacent_links(root, link_name):
    """The links joined to `link_name` on either side — a patched link should
    carry the same radius its neighbours do."""
    names = []
    for joint in root.findall("joint"):
        parent, child = joint.find("parent"), joint.find("child")
        if parent is None or child is None:
            continue
        if child.get("link") == link_name:
            names.append(parent.get("link"))
        if parent.get("link") == link_name:
            names.append(child.get("link"))
    return names


def _mode(values):
    """Most common value, ties broken by first occurrence — deterministic."""
    counts, order = {}, []
    for v in values:
        if v not in counts:
            counts[v] = 0
            order.append(v)
        counts[v] += 1
    best = order[0]
    for v in order[1:]:
        if counts[v] > counts[best]:
            best = v
    return best


def _collision_radius(root, link_name):
    """Radius for a link that ships none: the most common cylinder radius among
    its adjacent links, falling back to the most common in the whole file.
    Read from the file, so a different Z1 revision gets a size that matches it."""
    radii = [float(c.get("radius"))
             for link in root.findall("link")
             if link.get("name") in _adjacent_links(root, link_name)
             for c in link.iter("cylinder")]
    if not radii:
        radii = [float(c.get("radius")) for c in root.iter("cylinder")]
    if not radii:
        return None
    return _mode(radii)


# A URDF cylinder's axis is +Z; these rotate +Z onto the axis a link spans.
_AXIS_RPY = {
    (0, 0, 1): (0.0, 0.0, 0.0),
    (0, 0, -1): (math.pi, 0.0, 0.0),
    (1, 0, 0): (0.0, math.pi / 2, 0.0),
    (-1, 0, 0): (0.0, -math.pi / 2, 0.0),
    (0, 1, 0): (math.pi / 2, 0.0, 0.0),
    (0, -1, 0): (-math.pi / 2, 0.0, 0.0),
}


def _fmt_num(value):
    """repr() minus a trailing '.0', matching how the file writes '0' vs '0.045'."""
    text = repr(value)
    return text[:-2] if text.endswith(".0") else text


def _derive_collision_cylinder(root, link_name, radius):
    """A collision cylinder spanning the joint origin the link connects to —
    length and centre from the span, axis and rpy from its dominant direction,
    radius from the neighbours. None when the span or the radius cannot be
    read from the file; a missing shape is reported, never invented."""
    vec = _child_joint_origin(root, link_name)
    if radius is None or vec is None:
        return None
    length = math.sqrt(sum(v * v for v in vec))
    if length == 0.0:
        return None
    axis_index = max(range(3), key=lambda i: abs(vec[i]))
    axis = [0, 0, 0]
    axis[axis_index] = 1 if vec[axis_index] >= 0 else -1
    collision = ET.Element("collision")
    origin = ET.SubElement(collision, "origin")
    origin.set("rpy", " ".join(_fmt_num(v) for v in _AXIS_RPY[tuple(axis)]))
    origin.set("xyz", " ".join(_fmt_num(v / 2.0) for v in vec))
    geometry = ET.SubElement(collision, "geometry")
    cylinder = ET.SubElement(geometry, "cylinder")
    cylinder.set("radius", _fmt_num(radius))
    cylinder.set("length", _fmt_num(length))
    return collision


def _insert_collision(link, collision):
    # The URDF schema wants <collision> before <inertial>; append when absent.
    inertial = link.find("inertial")
    if inertial is not None:
        link.insert(list(link).index(inertial), collision)
    else:
        link.append(collision)


def _graft_gripper(root, fragment: Path) -> list[str]:
    """Insert Unitree's gripper fragment after the last arm link, in the order
    xacro emits it. Returns the names of the links it added.

    The fragment is a slice of xacro output (several top-level elements), so it
    is wrapped in a throwaway root to parse. Its mount joint names its parent;
    that must be the link the last arm joint drives, or the fragment belongs to
    a different arm and grafting it would build a robot Unitree never shipped."""
    elements = list(ET.fromstring(f"<fragment>{Path(fragment).read_text()}</fragment>"))
    new_links = [e.get("name") for e in elements if e.tag == "link"]
    existing = {link.get("name"): link for link in root.findall("link")}
    clash = sorted(set(new_links) & set(existing))
    if clash:
        raise ValueError(f"URDF already has the gripper links {clash}")
    parents = [j.find("parent").get("link") for j in elements
               if j.tag == "joint" and j.find("parent").get("link") not in new_links]
    last_arm_link = None
    for joint in root.findall("joint"):
        if joint.get("name") == JOINT_NAMES[-1]:
            last_arm_link = joint.find("child").get("link")
    if last_arm_link is None or parents != [last_arm_link]:
        raise ValueError(f"gripper fragment mounts on {parents}, but the last arm "
                         f"link is {last_arm_link!r}")
    anchor = existing[last_arm_link]
    index = list(root).index(anchor) + 1
    elements[-1].tail = anchor.tail  # keep the file's indentation
    for offset, element in enumerate(elements):
        root.insert(index + offset, element)
    return new_links


def _box_collisions(boxes):
    """`<collision>` elements for measured boxes ({"xyz": centre, "size": extents})."""
    out = []
    for box in boxes:
        collision = ET.Element("collision")
        origin = ET.SubElement(collision, "origin")
        origin.set("rpy", "0 0 0")
        origin.set("xyz", " ".join(_fmt_num(float(v)) for v in box["xyz"]))
        geometry = ET.SubElement(collision, "geometry")
        ET.SubElement(geometry, "box").set(
            "size", " ".join(_fmt_num(float(v)) for v in box["size"]))
        out.append(collision)
    return out


def prepare_urdf(dest_dir: str | Path, src: str | Path = VENDORED_URDF,
                 mesh_root: Path | None = None, gripper: bool = False) -> tuple[Path, dict]:
    """Write an import-ready copy of the URDF into `dest_dir`.

    Returns `(path, gaps)` where `gaps` records what had to be substituted or
    added: `{"links_visuals_substituted": [...], "links_collision_added":
    [...], "links_without_collision": [...]}`. All of it belongs in the run
    log — a "coarse import" that does not say where it is coarse is just an
    undocumented one.

    `gripper=True` grafts Unitree's gripper (joint 7, `jointGripper`) onto the
    last arm link and adds `"gripper": True`, `"gripper_links"` and
    `"links_collision_substituted"` (links whose mesh collision became measured
    boxes) to `gaps`. `gripper=False` writes the same bytes and the same gaps
    it always has.
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    tree = ET.parse(src)
    root = tree.getroot()

    gripper_links, primitives = [], {}
    if gripper:
        gripper_links = _graft_gripper(root, GRIPPER_FRAGMENT)
        primitives = json.loads(GRIPPER_COLLISION.read_text())["links"]

    substituted, dropped, added, no_collision, collision_substituted = [], [], [], [], []
    for link in root.findall("link"):
        name = link.get("name")
        mesh_collisions = [c for c in link.findall("collision")
                           if c.find("geometry/mesh") is not None
                           and not _mesh_is_resolvable(c.find("geometry/mesh").get("filename"), mesh_root)]
        if mesh_collisions:
            # A collision mesh that cannot be loaded would import as no shape at
            # all. Swap it for the boxes measured off that mesh; with none on
            # record the link falls through to the derived-cylinder patch below.
            position = list(link).index(mesh_collisions[0])
            tail = mesh_collisions[0].tail
            for collision in mesh_collisions:
                link.remove(collision)
            boxes = primitives.get(name, {}).get("boxes", [])
            for offset, collision in enumerate(_box_collisions(boxes)):
                collision.tail = tail
                link.insert(position + offset, collision)
            if boxes:
                collision_substituted.append(name)
        collisions = link.findall("collision")
        if link.find("inertial") is not None and not collisions:
            # Pre-existing in Unitree's file, not caused by this rewrite — but a
            # dynamic link the solver cannot collide with is a hole in the
            # physics, so patch it with a cylinder spanning its joint origins.
            # If that cannot be derived, name the gap instead of inventing one.
            cylinder = _derive_collision_cylinder(root, name, _collision_radius(root, name))
            if cylinder is None:
                no_collision.append(name)
            else:
                _insert_collision(link, cylinder)
                added.append(name)
                collisions = link.findall("collision")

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
        "links_collision_added": added,
        "links_without_collision": no_collision,
    }
    if gripper:
        gaps.update({
            "gripper": True,
            "gripper_links": gripper_links,
            "links_collision_substituted": collision_substituted,
        })
    return out, gaps


# Import settings shared by `urdf_to_usd` and the USD cache key, so changing one
# can never leave a stale cached USD behind.
USD_STIFFNESS = 400.0
USD_DAMPING = 40.0
USD_IMPORT_SETTINGS = {
    "merge_fixed_joints": True,
    "fix_base": True,                    # the arm is bolted to the table
    "collision_type": "Convex Hull",
    "allow_self_collision": False,
    "joint_drive_type": "force",
    "joint_target_type": "position",
}


def urdf_to_usd(urdf_path: str | Path, out_dir: str | Path,
                stiffness: float = USD_STIFFNESS,
                damping: float = USD_DAMPING) -> str:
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
        override_joint_stiffness=stiffness,
        override_joint_damping=damping,
        **USD_IMPORT_SETTINGS,
    )
    return URDFImporter(config).import_urdf()


def usd_cache_key(urdf: str | Path, mesh_root: Path | None = None,
                  stiffness: float = USD_STIFFNESS,
                  damping: float = USD_DAMPING) -> str:
    """sha256 over the prepared URDF bytes, the import settings and mesh_root."""
    h = hashlib.sha256()
    h.update(Path(urdf).read_bytes())
    h.update(json.dumps({**USD_IMPORT_SETTINGS, "stiffness": stiffness,
                         "damping": damping, "mesh_root": str(mesh_root)},
                        sort_keys=True).encode())
    return h.hexdigest()


def _read_saved_usd(key_dir: Path) -> Path | None:
    """The root stage `ensure_z1_usd` recorded in cache.json at import time —
    exactly the path the importer returned, so a payload layer can never shadow
    it. None when the dir predates that field or the file has moved."""
    cache = key_dir / "cache.json"
    if not cache.is_file():
        return None
    try:
        rel = json.loads(cache.read_text()).get("usd")
    except (OSError, json.JSONDecodeError):
        return None
    if not rel:
        return None
    stage = key_dir / rel
    return stage if stage.is_file() else None


def _find_usd(key_dir: Path) -> Path | None:
    """Fallback for key dirs written before cache.json recorded the stage: the
    shallowest .usd/.usda not under a `payloads/` directory, tie-break by name.
    The importer's payload layers (e.g. `z1/payloads/Physics/mujoco.usda`) sort
    before the root `z1/z1.usda` alphabetically, so a first-hit lookup returns a
    layer with no articulation and the harvest dies on an empty physics view."""
    hits = [p for p in list(key_dir.glob("**/*.usd")) + list(key_dir.glob("**/*.usda"))
            if "payloads" not in p.relative_to(key_dir).parts]
    if not hits:
        return None
    return sorted(hits, key=lambda p: (len(p.relative_to(key_dir).parts), p.name))[0]


def ensure_z1_usd(cache_dir: str | Path, mesh_root: Path | None = None,
                  force: bool = False, gripper: bool = False) -> tuple[str, dict]:
    """Prepared URDF -> USD, cached on NFS under usd/<key[:12]>/.

    The key covers the prepared URDF and import settings, so a changed input
    re-imports instead of reusing a stale USD. `force` removes only that key
    dir; legacy usd/z1_N dirs are never touched. `gripper` builds the arm with
    its gripper: a different prepared URDF (kept in its own `urdf-gripper/`
    so the two never overwrite each other), hence a different key dir.
    """
    cache_dir = Path(cache_dir)
    urdf, gaps = prepare_urdf(cache_dir / ("urdf-gripper" if gripper else "urdf"),
                              mesh_root=mesh_root, gripper=gripper)
    key = usd_cache_key(urdf, mesh_root)
    key_dir = cache_dir / "usd" / key[:12]
    if force and key_dir.exists():
        shutil.rmtree(key_dir)
    if key_dir.exists():
        existing = _read_saved_usd(key_dir) or _find_usd(key_dir)
        if existing:
            return str(existing), {**gaps, "cached": True, "cache_key": key}
    path = urdf_to_usd(urdf, key_dir)
    gaps = {**gaps, "cached": False, "cache_key": key}
    root = Path(path)
    try:
        rel = root.relative_to(key_dir)
    except ValueError:
        rel = Path(root.name)  # importer wrote outside the key dir; name-only is safe
    (key_dir / "cache.json").write_text(json.dumps(
        {"key": key, "usd": rel.as_posix(), "gaps": gaps}, indent=2))
    return str(path), gaps
