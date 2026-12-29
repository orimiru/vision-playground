"""Process environment for every Isaac Sim start of the robot-il demo. Import before `isaacsim`.

- Licence acceptance is set here only (never in dotfiles or the global environment).
- Telemetry is switched off by the documented settings (Carbonite "Omniverse Telemetry":
  /structuredLog/outputLevel = "none"; OMNI_TELEMETRY_DISABLE_ANONYMOUS_DATA).
- HOME is redirected so Kit's caches, logs and config (~/.cache/ov, ~/.local/share/ov,
  ~/.nvidia-omniverse) stay inside the repo's git-ignored .tools/isaac/home.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ISAAC_HOME = REPO_ROOT / ".tools" / "isaac" / "home"

KIT_ARGS = [
    "--/structuredLog/outputLevel=none",
    "--/structuredLog/enable=false",
    "--/privacy/usage=false",
    "--/privacy/performance=false",
    "--/privacy/personalization=false",
    "--/crashreporter/enabled=false",
    "--/app/extensions/registryEnabled=false",  # everything needed is in the extscache wheels
]


def apply() -> None:
    ISAAC_HOME.mkdir(parents=True, exist_ok=True)
    os.environ["HOME"] = str(ISAAC_HOME)
    for k in ("XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME"):
        os.environ.pop(k, None)
    os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"  # owner's decision of 2026-12-29, see docs/demos/robot-il.md
    os.environ["OMNI_TELEMETRY_DISABLE_ANONYMOUS_DATA"] = "1"


def driver_env() -> dict[str, str]:
    """Extra environment for the Kit process while the system NVIDIA user-space is newer than
    the loaded kernel module: matching CUDA + Vulkan libraries staged by
    stage_nvidia_userspace.sh. Empty when nothing is staged or the versions already agree."""
    try:
        loaded = Path("/sys/module/nvidia/version").read_text().strip()
    except OSError:
        return {}
    d = REPO_ROOT / ".tools" / "nvidia" / f"{loaded}-full"
    icd = d / "orimiru_nvidia_icd.json"
    if not icd.exists() or Path(f"/usr/lib/x86_64-linux-gnu/libcuda.so.{loaded}").exists():
        return {}
    return {
        "LD_LIBRARY_PATH": f"{d}:{os.environ.get('LD_LIBRARY_PATH', '')}".rstrip(":"),
        "VK_ICD_FILENAMES": str(icd),
        "VK_DRIVER_FILES": str(icd),
    }
