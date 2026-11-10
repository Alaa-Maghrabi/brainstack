#!/usr/bin/env python3
"""Offline tests for the Z1 USD cache (`z1_urdf.ensure_z1_usd`) — no Kit/Isaac.

`urdf_to_usd` is monkeypatched with a fake that writes `<out>/z1_1/z1.usda`
(like the real importer's numbered subfolder) and counts calls.

    python isaac/test_z1_cache_offline.py      # or: pytest isaac/
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import z1_urdf  # noqa: E402


class FakeImporter:
    def __init__(self):
        self.calls = 0

    def __call__(self, urdf_path, out_dir, stiffness=z1_urdf.USD_STIFFNESS,
                 damping=z1_urdf.USD_DAMPING):
        self.calls += 1
        d = Path(out_dir) / "z1_1"
        d.mkdir(parents=True, exist_ok=True)
        (d / "z1.usda").write_text("#usda 1.0\n")
        return str(d / "z1.usda")


class MultiFileFakeImporter:
    """Mimics the real importer's layout: a root stage `z1/z1.usda` plus the
    payload layers the old alphabetical lookup picked first (they sort before
    the root). The importer's returned path is the root stage."""

    def __init__(self):
        self.calls = 0

    def __call__(self, urdf_path, out_dir, stiffness=z1_urdf.USD_STIFFNESS,
                 damping=z1_urdf.USD_DAMPING):
        self.calls += 1
        d = Path(out_dir) / "z1"
        (d / "payloads" / "Physics").mkdir(parents=True, exist_ok=True)
        (d / "z1.usda").write_text("#usda 1.0\n")
        (d / "payloads" / "Physics" / "mujoco.usda").write_text("m")
        (d / "payloads" / "Physics" / "a.usda").write_text("a")
        return str(d / "z1.usda")


def _patched(fake=None):
    fake = fake if fake is not None else FakeImporter()
    orig = z1_urdf.urdf_to_usd
    z1_urdf.urdf_to_usd = fake
    return fake, orig


def test_identical_inputs_hit_cache():
    fake, orig = _patched()
    try:
        with tempfile.TemporaryDirectory() as t:
            p1, g1 = z1_urdf.ensure_z1_usd(t)
            p2, g2 = z1_urdf.ensure_z1_usd(t)
            assert g1["cached"] is False and g2["cached"] is True
            assert p1 == p2 and fake.calls == 1
            assert g1["cache_key"] == g2["cache_key"]
            assert (Path(t) / "usd" / g1["cache_key"][:12] / "cache.json").is_file()
    finally:
        z1_urdf.urdf_to_usd = orig


def test_changed_inputs_miss_cache():
    fake, orig = _patched()
    try:
        with tempfile.TemporaryDirectory() as t, tempfile.TemporaryDirectory() as m:
            _, g1 = z1_urdf.ensure_z1_usd(t)
            _, g2 = z1_urdf.ensure_z1_usd(t, mesh_root=Path(m))
            assert g2["cached"] is False and g2["cache_key"] != g1["cache_key"]
            assert fake.calls == 2
            urdf = Path(t) / "urdf" / "z1.urdf"
            assert (z1_urdf.usd_cache_key(urdf, None)
                    != z1_urdf.usd_cache_key(urdf, None, stiffness=1.0))
    finally:
        z1_urdf.urdf_to_usd = orig


def test_gripper_gets_its_own_key_dir_and_leaves_the_arm_cache_alone():
    fake, orig = _patched()
    try:
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            arm_path, arm = z1_urdf.ensure_z1_usd(t)
            arm_urdf = (t / "urdf" / "z1.urdf").read_bytes()
            _, grip = z1_urdf.ensure_z1_usd(t, gripper=True)
            assert grip["cache_key"] != arm["cache_key"] and fake.calls == 2
            assert grip["gripper"] is True and "gripper" not in arm
            # the gripper URDF is prepared beside, not over, the arm-only one
            assert (t / "urdf" / "z1.urdf").read_bytes() == arm_urdf
            assert b"jointGripper" in (t / "urdf-gripper" / "z1.urdf").read_bytes()
            again_path, again = z1_urdf.ensure_z1_usd(t)
            _, grip_again = z1_urdf.ensure_z1_usd(t, gripper=True)
            assert again["cached"] is True and grip_again["cached"] is True
            assert again_path == arm_path and fake.calls == 2
    finally:
        z1_urdf.urdf_to_usd = orig


def test_force_removes_only_its_key_dir():
    fake, orig = _patched()
    try:
        with tempfile.TemporaryDirectory() as t:
            legacy = Path(t) / "usd" / "z1_3"
            legacy.mkdir(parents=True)
            (legacy / "z1.usda").write_text("old")
            _, g1 = z1_urdf.ensure_z1_usd(t)
            marker = Path(t) / "usd" / g1["cache_key"][:12] / "marker"
            marker.write_text("x")
            _, g2 = z1_urdf.ensure_z1_usd(t, force=True)
            assert g2["cached"] is False and fake.calls == 2
            assert not marker.exists()
            assert (legacy / "z1.usda").read_text() == "old"
    finally:
        z1_urdf.urdf_to_usd = orig


def test_root_stage_not_payload_layer():
    """The importer writes a root stage plus payload layers that sort before it
    alphabetically; both a fresh import and a cache hit must return the root
    `z1/z1.usda`, never a payload layer."""
    fake, orig = _patched(MultiFileFakeImporter())
    try:
        with tempfile.TemporaryDirectory() as t:
            p1, g1 = z1_urdf.ensure_z1_usd(t)
            p2, g2 = z1_urdf.ensure_z1_usd(t)
            assert g1["cached"] is False and g2["cached"] is True
            assert fake.calls == 1
            expected = str(Path(t) / "usd" / g1["cache_key"][:12] / "z1" / "z1.usda")
            assert p1 == expected
            assert p2 == expected
    finally:
        z1_urdf.urdf_to_usd = orig


def test_missing_cache_json_falls_back_to_root_stage():
    """A key dir written before cache.json recorded the stage (e.g. the existing
    NAS usd/86c25f81f710) must still resolve to the root stage, not a payload
    layer — so the shallowest non-`payloads/` lookup is the fallback."""
    fake, orig = _patched(MultiFileFakeImporter())
    try:
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            urdf, _ = z1_urdf.prepare_urdf(t / "urdf")
            key_dir = t / "usd" / z1_urdf.usd_cache_key(urdf, None)[:12]
            (key_dir / "z1").mkdir(parents=True)
            (key_dir / "z1" / "z1.usda").write_text("#usda 1.0\n")
            (key_dir / "z1" / "payloads" / "Physics").mkdir(parents=True)
            (key_dir / "z1" / "payloads" / "Physics" / "a.usda").write_text("a")
            (key_dir / "z1" / "payloads" / "Physics" / "mujoco.usda").write_text("m")
            p, g = z1_urdf.ensure_z1_usd(t)
            assert g["cached"] is True and fake.calls == 0
            assert p == str(key_dir / "z1" / "z1.usda")
    finally:
        z1_urdf.urdf_to_usd = orig


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(tests)}/{len(tests)} passed")
