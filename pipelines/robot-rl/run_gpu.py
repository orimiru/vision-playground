"""Start one of this folder's Isaac workers under the project's machine-wide GPU lock.

    uv run python pipelines/robot-rl/run_gpu.py probe            (from the repo root)
    uv run python pipelines/robot-rl/run_gpu.py train [--iterations N] [--envs N]
    uv run python pipelines/robot-rl/run_gpu.py evaluate
    uv run python pipelines/robot-rl/run_gpu.py stress

Runtime and device-memory use of each job go to the git-ignored logs/robot-rl-internal.jsonl
and are never published (docs/demos/robot-rl.md, "Numbers kept internal").
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import isaac_env
from orimiru_common import gpu

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
INTERNAL_LOG = REPO_ROOT / "logs" / "robot-rl-internal.jsonl"
MODES = ("probe", "train", "evaluate", "stress")


class VramWatch(threading.Thread):
    """Device memory in use while the worker runs — for the internal log only."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.peak, self._stop_event = 0, threading.Event()

    def run(self) -> None:
        while not self._stop_event.wait(1.0):
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
            )
            if r.returncode == 0 and r.stdout.strip():
                self.peak = max(self.peak, max(int(v) for v in r.stdout.split()))

    def stop(self) -> int:
        self._stop_event.set()
        return self.peak


def main(argv: list[str]) -> int:
    mode, *rest = argv or ["probe"]
    if mode not in MODES:
        raise SystemExit(f"unknown mode {mode!r}; one of {MODES}")
    with gpu.gpu_job(f"robot-rl: {mode}", need_free_mb=8000):
        env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"} | isaac_env.driver_env()
        cmd = ["uv", "run", "--frozen", "--project", str(HERE), "python", str(HERE / "sim_worker.py"), mode, *rest]
        watch = VramWatch()
        watch.start()
        t0 = time.perf_counter()
        try:
            code = subprocess.run(cmd, env=env).returncode
        finally:
            peak = watch.stop()
        INTERNAL_LOG.parent.mkdir(exist_ok=True)
        with open(INTERNAL_LOG, "a") as f:  # never published
            rec = {
                "job": mode,
                "args": rest,
                "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "exitCode": code,
                "wallSec": round(time.perf_counter() - t0, 1),
                "peakDeviceMemoryMb": peak,
            }
            f.write(json.dumps(rec) + "\n")
        return code


if __name__ == "__main__":
    gpu.ensure_userspace(sys.argv)
    sys.exit(main(sys.argv[1:]))
