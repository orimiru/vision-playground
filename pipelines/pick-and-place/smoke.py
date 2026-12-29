"""Isaac Sim installation smoke test under the project's GPU lock.

uv run python pipelines/pick-and-place/smoke.py          (from the repo root)
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import isaac_env
from orimiru_common import gpu

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    gpu.ensure_userspace(sys.argv)
    with gpu.gpu_job("pick-and-place: Isaac Sim smoke test", need_free_mb=6000):
        env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"} | isaac_env.driver_env()
        script, *rest = sys.argv[1:] or [str(HERE / "isaac_boot.py")]
        cmd = ["uv", "run", "--frozen", "--project", str(HERE), "python", script, *rest]
        sys.exit(subprocess.run(cmd, env=env).returncode)
