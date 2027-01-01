"""Serialized access to the single local GPU.

All GPU work in this repo must run inside ``gpu_job``. It takes an OS advisory lock
(flock), so the kernel releases it even if the holder crashes or is killed. Nothing
here ever terminates another process.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .paths import REPO_ROOT, state_dir

ALLOWED_GPU_ENV = "ORIMIRU_ALLOWED_GPU"
ALLOWED_GPU_FILE = REPO_ROOT / "gpu.local"  # git-ignored (*.local): one line, part of the device name
VRAM_TARGET_MB = 14_000


class GpuUnavailable(RuntimeError):
    pass


def userspace_override() -> Path | None:
    """Driver user-space libraries matching the *loaded* kernel module, if staged.

    When the distro upgrades the NVIDIA driver without a reboot, the system libraries no
    longer match the running kernel module and CUDA/NVML fail ("Driver/library version
    mismatch"). scripts/nvidia-userspace.sh stages matching libraries under
    .tools/nvidia/<module version>/ without touching the system. After a reboot the
    versions agree again and this returns None. See docs/TROUBLESHOOTING.md.
    """
    try:
        loaded = Path("/sys/module/nvidia/version").read_text().strip()
    except OSError:
        return None
    d = REPO_ROOT / ".tools" / "nvidia" / loaded
    if not (d / "libcuda.so.1").exists():
        return None
    system = sorted(Path("/usr/lib/x86_64-linux-gnu").glob("libcuda.so.*.*"))
    if system and system[-1].name == f"libcuda.so.{loaded}":
        return None  # system libraries already match
    return d


def ensure_userspace(argv: list[str]) -> None:
    """Re-exec once with the override on LD_LIBRARY_PATH (it must be set before start-up)."""
    d = userspace_override()
    if d is None or os.environ.get("ORIMIRU_NVIDIA_USERSPACE") == str(d):
        return
    env = os.environ | {
        "ORIMIRU_NVIDIA_USERSPACE": str(d),
        "LD_LIBRARY_PATH": f"{d}:{os.environ.get('LD_LIBRARY_PATH', '')}".rstrip(":"),
        "PATH": f"{d}:{os.environ['PATH']}",
    }
    os.execve(sys.executable, [sys.executable, *argv], env)


@dataclass(frozen=True)
class GpuInfo:
    index: int
    uuid: str
    name: str
    total_mb: int
    used_mb: int

    @property
    def free_mb(self) -> int:
        return self.total_mb - self.used_mb


def query_gpus() -> list[GpuInfo]:
    """Ask the host driver (not torch) so memory used by other processes is counted."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        raise GpuUnavailable(f"nvidia-smi failed: {e}") from e
    if out.returncode != 0:
        raise GpuUnavailable((out.stdout + out.stderr).strip() or "nvidia-smi failed")
    gpus = []
    for line in out.stdout.strip().splitlines():
        idx, uuid, name, total, used = (x.strip() for x in line.split(","))
        gpus.append(GpuInfo(int(idx), uuid, name, int(total), int(used)))
    return gpus


def allowed_gpu_substring() -> str:
    """Part of the name of the one GPU this project may use.

    It is a local setting, not in the repository (AGENTS.md rule 11): the environment variable
    ORIMIRU_ALLOWED_GPU, else the git-ignored file `gpu.local` at the repo root. Without either,
    no GPU is used at all.
    """
    name = os.environ.get(ALLOWED_GPU_ENV, "").strip()
    if not name and ALLOWED_GPU_FILE.is_file():
        name = ALLOWED_GPU_FILE.read_text().strip()
    if not name:
        raise GpuUnavailable(f"the allowed GPU is not configured: write part of its name into {ALLOWED_GPU_FILE.name} or set {ALLOWED_GPU_ENV}")
    return name


def select_gpu(gpus: list[GpuInfo] | None = None) -> GpuInfo:
    """Only the configured project GPU may be used; any other detected GPU is ignored on purpose."""
    wanted = allowed_gpu_substring()
    gpus = query_gpus() if gpus is None else gpus
    allowed = [g for g in gpus if wanted in g.name]
    if not allowed:
        raise GpuUnavailable(f"the project GPU was not found (saw: {[g.name for g in gpus] or 'none'})")
    return allowed[0]


def _lock_path():
    return state_dir() / "gpu.lock"


def _info_path():
    return state_dir() / "gpu.lock.json"


def read_holder() -> dict | None:
    """Best-effort description of the current holder; None when the lock is free."""
    with open(_lock_path(), "a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            try:
                return json.loads(_info_path().read_text())
            except (OSError, ValueError):
                return {"pid": None, "task": "unknown"}
        fcntl.flock(f, fcntl.LOCK_UN)
    return None


@contextlib.contextmanager
def gpu_lock(task: str, *, poll_sec: float = 5.0, timeout_sec: float | None = None) -> Iterator[None]:
    """Hold the machine-wide GPU lock. Blocks (reporting who holds it) until available."""
    f = open(_lock_path(), "a+")  # noqa: SIM115 - closed in finally
    waited = 0.0
    try:
        while True:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                holder = read_holder() or {}
                print(
                    f"[gpu] waiting {waited:.0f}s — held by pid={holder.get('pid')} "
                    f"task={holder.get('task')} since {holder.get('started')}",
                    file=sys.stderr,
                    flush=True,
                )
                if timeout_sec is not None and waited >= timeout_sec:
                    raise TimeoutError(f"GPU lock not acquired within {timeout_sec}s") from None
                time.sleep(poll_sec)
                waited += poll_sec
        _info_path().write_text(
            json.dumps({"pid": os.getpid(), "task": task, "started": datetime.now(UTC).isoformat(timespec="seconds")})
        )
        yield
    finally:
        with contextlib.suppress(OSError):
            if json.loads(_info_path().read_text()).get("pid") == os.getpid():
                _info_path().unlink()
        f.close()  # closing the fd releases the flock


@contextlib.contextmanager
def gpu_job(task: str, *, need_free_mb: int = 4_000, timeout_sec: float | None = None) -> Iterator[GpuInfo]:
    """Lock the GPU, verify it is the allowed device with enough free VRAM, pin CUDA to it."""
    with gpu_lock(task, timeout_sec=timeout_sec):
        gpu = select_gpu()
        if gpu.free_mb < need_free_mb:
            raise GpuUnavailable(
                f"{gpu.name}: only {gpu.free_mb} MiB free, {need_free_mb} MiB needed. "
                "Another program is using VRAM; it will not be stopped automatically."
            )
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu.uuid
        os.environ[ALLOWED_GPU_ENV] = allowed_gpu_substring()  # worker processes re-check the device name
        yield gpu


def peak_vram_mb() -> float | None:
    """Peak memory allocated by torch in this process, if torch was used."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return None
    return round(torch.cuda.max_memory_allocated() / 2**20, 1)


def reset_peak_vram() -> None:
    """Start a fresh peak measurement (called by the runner before each sample)."""
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def status() -> dict:
    out: dict = {"lock": read_holder() or "free", "userspaceOverride": os.environ.get("ORIMIRU_NVIDIA_USERSPACE")}
    try:
        gpus = query_gpus()
        wanted = allowed_gpu_substring()
        out["gpus"] = [g.__dict__ | {"free_mb": g.free_mb, "allowed": wanted in g.name} for g in gpus]
    except GpuUnavailable as e:
        out["error"] = str(e)
    return out
