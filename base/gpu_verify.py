#!/usr/bin/env python3
"""In-container half of `make verify` — the checks that need the GPU stack.

Runs inside the brainstack base image (which is what makes it a *verification of
the image*, not of whatever happens to be on the host). Every check is
independent, bounded by a timeout, and reports its own PASS/FAIL line; one broken
check never masks or hangs the rest.

Exit code is 0 only if every required check passed. Checks that are informational
(the libnvptxcompiler probe) never affect the exit code.

Configuration, all optional:
    BRAINSTACK_MIN_DRIVER      driver major floor            (default 570)
    BRAINSTACK_EXPECT_CAP      compute capability, "12.0"    (default 12.0)
    BRAINSTACK_EXPECT_CAMERAS  RealSense count               (default 2)
    BRAINSTACK_NFS_PATHS       ':'-separated paths to r/w    (default none)
    BRAINSTACK_NFS_SERVER      server the host resolved      (informational)
    BRAINSTACK_SKIP            ':'-separated check names to skip
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import textwrap
import time
import traceback

MIN_DRIVER = int(os.environ.get("BRAINSTACK_MIN_DRIVER", "570"))
EXPECT_CAP = tuple(int(x) for x in os.environ.get("BRAINSTACK_EXPECT_CAP", "12.0").split("."))
EXPECT_CAMERAS = int(os.environ.get("BRAINSTACK_EXPECT_CAMERAS", "2"))
NFS_PATHS = [p for p in os.environ.get("BRAINSTACK_NFS_PATHS", "").split(":") if p]
NFS_SERVER = os.environ.get("BRAINSTACK_NFS_SERVER", "")
SKIP = {s for s in os.environ.get("BRAINSTACK_SKIP", "").split(":") if s}

_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _COLOR else text


class Report:
    """Collects results so the summary can name exactly what failed."""

    def __init__(self) -> None:
        self.failed: list[str] = []
        self.passed: list[str] = []

    def ok(self, name: str, detail: str = "") -> None:
        self.passed.append(name)
        print(f"  {_c('32', 'ok')}    {name}{': ' + detail if detail else ''}")

    def fail(self, name: str, detail: str) -> None:
        self.failed.append(name)
        print(f"  {_c('31', 'FAIL')}  {name}: {detail}")

    def info(self, detail: str) -> None:
        print(f"  {_c('36', 'info')}  {detail}")

    def block(self, text: str) -> None:
        print(textwrap.indent(text.rstrip(), "        "))


R = Report()


def check(name: str):
    """Decorator: run a check, turn any escaping exception into a clear FAIL."""

    def wrap(fn):
        def run():
            if name in SKIP:
                R.info(f"{name}: skipped via BRAINSTACK_SKIP")
                return
            print(f"\n{_c('1', name)}")
            try:
                fn()
            except Exception as exc:  # noqa: BLE001 — a crash here is a check failure
                R.fail(name, f"{type(exc).__name__}: {exc}")
                R.block(traceback.format_exc())

        run.check_name = name
        return run

    return wrap


def sh(cmd: list[str], timeout: int = 60) -> tuple[int, str]:
    """Run a command with a hard timeout so a wedged driver can't hang verify."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except FileNotFoundError:
        return 127, f"{cmd[0]}: not found"
    except subprocess.TimeoutExpired:
        return 124, f"{' '.join(cmd)}: timed out after {timeout}s"


# --------------------------------------------------------------------------- #
# checks
# --------------------------------------------------------------------------- #


@check("driver")
def check_driver() -> None:
    """Driver >= 570 and the *open* kernel module — both are Blackwell floors."""
    try:
        with open("/proc/driver/nvidia/version") as fh:
            raw = fh.read().strip()
    except OSError as exc:
        R.fail("driver", f"/proc/driver/nvidia/version unreadable ({exc}) — "
                         "the container was not started with --gpus all")
        return

    R.block(raw)
    version = ""
    for token in raw.split():
        if token.count(".") >= 1 and token.replace(".", "").isdigit():
            version = token
            break

    if not version:
        R.fail("driver", f"could not parse a version out of: {raw!r}")
        return

    major = int(version.split(".")[0])
    if major >= MIN_DRIVER:
        R.ok("driver version", f"{version} (>= {MIN_DRIVER})")
    else:
        R.fail("driver version", f"{version} is below the {MIN_DRIVER} floor for sm_120")

    if "Open Kernel Module" in raw:
        R.ok("open kernel module")
    else:
        R.fail("open kernel module",
               "this is the proprietary module; Blackwell requires the open one "
               "(install nvidia-driver-<ver>-open)")


@check("nvidia-smi")
def check_nvidia_smi() -> None:
    rc, out = sh(["nvidia-smi"], timeout=60)
    R.block(out)
    if rc != 0:
        hint = ""
        if "version mismatch" in out.lower():
            hint = (" — the loaded kernel module and the userspace libraries are "
                    "different driver builds; the host needs a reboot (or a "
                    "module reload) after its driver upgrade")
        R.fail("nvidia-smi", f"exited {rc}{hint}")
        return
    R.ok("nvidia-smi")

    rc, out = sh(["nvidia-smi", "--query-gpu=name,driver_version,compute_cap,memory.total",
                  "--format=csv,noheader"], timeout=60)
    if rc == 0:
        R.ok("gpu", out.replace("\n", " | "))
    else:
        R.fail("nvidia-smi query", out)


def _cubin_arches(torch) -> set[str] | None:
    """Arches actually compiled into libtorch_cuda.so, via cuobjdump.

    Driver-independent, unlike torch.cuda.get_arch_list(). Returns None when
    cuobjdump is not in the image (the `runtime` variants do not ship it).
    """
    lib = os.path.join(os.path.dirname(torch.__file__), "lib", "libtorch_cuda.so")
    if not os.path.exists(lib):
        return None
    rc, out = sh(["cuobjdump", "--list-elf", lib], timeout=180)
    if rc != 0:
        return None
    # Lines look like: "ELF file    1: libtorch_cuda.1.sm_120.cubin"
    return set(re.findall(r"sm_\d+", out))


@check("torch")
def check_torch() -> None:
    import torch

    tv, cv = torch.__version__, torch.version.cuda
    R.ok("torch.__version__", tv)
    R.ok("torch.version.cuda", str(cv))

    base = tuple(int(x) for x in tv.split("+")[0].split(".")[:2])
    if base >= (2, 7):
        R.ok("torch >= 2.7.0")
    else:
        R.fail("torch >= 2.7.0", f"{tv} predates sm_120 support")

    if cv and tuple(int(x) for x in cv.split(".")[:2]) >= (12, 8):
        R.ok("cuda >= 12.8")
    else:
        R.fail("cuda >= 12.8", f"torch.version.cuda={cv}")

    # The trap this whole image exists to avoid: a wheel without sm_120 imports
    # fine and only dies at the first kernel launch.
    archs = torch.cuda.get_arch_list()
    if archs:
        R.ok("arch list", ", ".join(archs))
        if any(a.startswith("sm_120") for a in archs):
            R.ok("sm_120 in arch list")
        else:
            R.fail("sm_120 in arch list",
                   "this torch build has no Blackwell kernel image — it will fail at "
                   "the first kernel launch. Reinstall from the cu128 index.")
    else:
        # get_arch_list() comes back empty when CUDA never initialised (no driver
        # in the container). Read the arches out of the compiled cubins instead —
        # that answers "was this wheel built for sm_120?" without a working GPU.
        R.info("torch.cuda.get_arch_list() is empty (CUDA did not initialise) — "
               "reading the compiled cubins instead")
        cubin_archs = _cubin_arches(torch)
        if cubin_archs is None:
            R.fail("sm_120 kernel image",
                   "could not determine the arch list: CUDA did not initialise and "
                   "cuobjdump is unavailable (runtime image?)")
        elif "sm_120" in cubin_archs:
            R.ok("sm_120 compiled into libtorch_cuda.so", ", ".join(sorted(cubin_archs)))
        else:
            R.fail("sm_120 kernel image",
                   f"libtorch_cuda.so carries {sorted(cubin_archs)} — no sm_120")

    if not torch.cuda.is_available():
        R.fail("torch.cuda.is_available()", "False — no usable CUDA device in the container")
        return
    R.ok("torch.cuda.is_available()", f"True ({torch.cuda.device_count()} device(s))")

    cap = torch.cuda.get_device_capability()
    if cap == EXPECT_CAP:
        R.ok("torch.cuda.get_device_capability()", str(cap))
    else:
        R.fail("torch.cuda.get_device_capability()",
               f"got {cap}, expected {EXPECT_CAP} — this is not the Blackwell box")


@check("gpu matmul")
def check_matmul() -> None:
    import torch

    if not torch.cuda.is_available():
        R.fail("gpu matmul", "skipped — no CUDA device (see the torch check above)")
        return

    n = 4096
    torch.manual_seed(0)
    a_cpu = torch.randn(n, n, dtype=torch.float32)
    b_cpu = torch.randn(n, n, dtype=torch.float32)

    a, b = a_cpu.cuda(), b_cpu.cuda()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    c = a @ b
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    # Correctness, not just "it didn't throw" — a wrong-arch kernel can return
    # garbage instead of raising.
    ref = a_cpu @ b_cpu
    err = (c.cpu() - ref).abs().max().item()
    tflops = (2 * n**3) / dt / 1e12

    if err < 1e-2:
        R.ok("gpu matmul", f"{n}x{n} fp32 in {dt * 1000:.1f} ms (~{tflops:.1f} TFLOP/s), "
                           f"max abs err {err:.2e}")
    else:
        R.fail("gpu matmul", f"result disagrees with CPU: max abs err {err:.2e}")

    free, total = torch.cuda.mem_get_info()
    R.ok("vram", f"{total / 2**30:.1f} GiB total, {free / 2**30:.1f} GiB free")


@check("pyrealsense2")
def check_realsense() -> None:
    import pyrealsense2 as rs

    R.ok("pyrealsense2", rs.__version__ if hasattr(rs, "__version__") else "imported")

    devices = list(rs.context().query_devices())
    for dev in devices:
        name = dev.get_info(rs.camera_info.name)
        serial = dev.get_info(rs.camera_info.serial_number)
        fw = dev.get_info(rs.camera_info.firmware_version)
        R.ok("camera", f"{name} (serial {serial}, fw {fw})")

    if len(devices) >= EXPECT_CAMERAS:
        R.ok("realsense count", f"{len(devices)} (expected {EXPECT_CAMERAS})")
    else:
        R.fail("realsense count",
               f"found {len(devices)}, expected {EXPECT_CAMERAS}. If the cameras are "
               "plugged in, the container is missing USB access — verify.sh passes "
               "-v /dev/bus/usb and the usb/video device-cgroup rules.")


@check("nfs")
def check_nfs() -> None:
    if not NFS_PATHS:
        R.fail("nfs", "no paths passed in BRAINSTACK_NFS_PATHS — nothing was checked")
        return

    if NFS_SERVER:
        R.ok("nfs server", f"{NFS_SERVER} (resolved from the host's /proc/mounts)")

    payload = f"brainstack verify {time.time()}\n".encode()
    for path in NFS_PATHS:
        probe = os.path.join(path, f".brainstack-verify-{os.getpid()}")
        try:
            with open(probe, "wb") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            with open(probe, "rb") as fh:
                got = fh.read()
            if got != payload:
                R.fail(f"nfs {path}", "read back different bytes than were written")
                continue
            os.unlink(probe)
            if os.path.exists(probe):
                R.fail(f"nfs {path}", "unlink did not remove the probe file")
                continue
            R.ok(f"nfs {path}", "write / read / delete round trip")
        except OSError as exc:
            R.fail(f"nfs {path}", f"{type(exc).__name__}: {exc}")
            try:
                os.unlink(probe)
            except OSError:
                pass


@check("blackwell jit gap (informational)")
def check_ptxcompiler() -> None:
    """CUDA 12.8/12.9 images ship without libnvptxcompiler.so, which breaks PTX
    JIT for flash-attn and torch.utils.cpp_extension.load(). Report, don't fail —
    the fix is to use AOT wheels, not to reject the image."""
    rc, out = sh(["bash", "-lc",
                  "ls /usr/local/cuda/lib64/libnvptxcompiler* "
                  "/usr/lib/x86_64-linux-gnu/libnvptxcompiler* 2>/dev/null"], timeout=30)
    found = [line for line in out.splitlines() if line.strip()]
    shared = [f for f in found if ".so" in f]

    if shared:
        R.info(f"libnvptxcompiler.so present: {', '.join(shared)} — PTX JIT should work")
    elif found:
        R.info("only the static libnvptxcompiler_static.a is present: "
               + ", ".join(found)
               + " — runtime PTX JIT (flash-attn, cpp_extension.load) will fail. "
                 "Use prebuilt/AOT wheels; see base/README.md.")
    else:
        R.info("no libnvptxcompiler in this image — the known CUDA 12.8/12.9 gap. "
               "Runtime PTX JIT is unavailable; use prebuilt/AOT wheels. "
               "See base/README.md.")

    rc, out = sh(["nvcc", "--version"], timeout=30)
    R.info(f"nvcc: {out.splitlines()[-1] if rc == 0 else 'not present (runtime image)'}")


CHECKS = [
    check_driver,
    check_nvidia_smi,
    check_torch,
    check_matmul,
    check_realsense,
    check_nfs,
    check_ptxcompiler,
]


def main() -> int:
    print(_c("1", "brainstack gpu verify (in container)"))
    print(f"  image checks: {', '.join(c.check_name for c in CHECKS)}")

    for c in CHECKS:
        c()

    print()
    if R.failed:
        print(_c("31", f"gpu verify: {len(R.failed)} failed, {len(R.passed)} passed"))
        for name in R.failed:
            print(f"  - {name}")
        return 1
    print(_c("32", f"gpu verify: all {len(R.passed)} checks passed"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
