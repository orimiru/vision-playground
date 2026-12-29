"""Heavy stages of the robot-il demo, each restartable, each under the project's GPU lock.

    uv run python pipelines/robot-il/job.py smoke            # 2 demonstrations, review frames
    uv run python pipelines/robot-il/job.py collect          # demonstrations (scripted expert + camera)
    uv run python pipelines/robot-il/job.py expert           # the expert on the test scenes
    uv run python pipelines/robot-il/job.py train [--sizes 10,50]
    uv run python pipelines/robot-il/job.py evaluate [--sizes 10,50]
    uv run python pipelines/robot-il/job.py all              # everything that is still missing

(from the repo root; the root env only holds the lock and starts workers in this folder's env.)
Simulator wall time and device memory go to the git-ignored logs/robot-il-internal.jsonl only.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import isaac_env
import layout

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
WORK = REPO_ROOT / "data" / "intermediate" / "robot-il" / "sort-cubes"
DEMOS, EVAL, CKPT = WORK / "demos", WORK / "eval", WORK / "checkpoints"
REVIEW = REPO_ROOT / "outputs" / "robot-il" / "review"
INTERNAL_LOG = REPO_ROOT / "logs" / "robot-il-internal.jsonl"

SIZES = [10, 25, 50, 100, 200]
DEMO_SEEDS = 230  # collected; failed demonstrations are discarded, the first 200 good ones are used
TEST_EPISODES = 50
WORKERS = 1  # several Kit processes at once stalled at start-up on this machine
TRAIN_STEPS = 6000


class _VramWatch(threading.Thread):
    """Device memory in use while a stage runs — for the internal log only."""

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


def _env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"} | isaac_env.driver_env()


def _cmd(script: str, *args: str) -> list[str]:
    return ["uv", "run", "--frozen", "--project", str(HERE), "python", str(HERE / script), *args]


def _log(stage: str, t0: float, peak: int, **extra) -> None:
    INTERNAL_LOG.parent.mkdir(exist_ok=True)
    with open(INTERNAL_LOG, "a") as f:  # never published
        rec = {"stage": stage, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "wallSec": round(time.perf_counter() - t0, 1)}
        f.write(json.dumps(rec | {"peakDeviceMemoryMb": peak} | extra) + "\n")


def sim(stage: str, mode: str, seeds: str, out_dir: Path, *extra: str, workers: int = WORKERS) -> None:
    """Run sim_worker.py in `workers` parallel Kit processes, each taking every n-th seed."""
    start, count = (int(v) for v in seeds.split(":"))
    if all((out_dir / f"ep_{s:06d}.npz").exists() for s in range(start, start + count)):
        return
    workers = min(workers, count)
    watch, t0 = _VramWatch(), time.perf_counter()
    watch.start()
    logs = WORK / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    procs = []
    try:
        for i in range(workers):
            tag = f"{stage}-w{i}"
            args = [
                "--mode",
                mode,
                "--seeds",
                seeds,
                "--stride",
                f"{i}/{workers}",
                "--out-dir",
                str(out_dir),
                "--tag",
                tag,
            ]
            log = open(logs / f"{tag}.log", "w")  # noqa: SIM115
            procs.append(
                (
                    subprocess.Popen(
                        _cmd("sim_worker.py", *args, *(extra if i == 0 else _no_review(extra))),
                        env=_env(),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    ),
                    log,
                    tag,
                )
            )
            time.sleep(8)  # stagger start-up
        failed = [tag for p, log, tag in procs if (p.wait(), log.close(), p.returncode)[2] != 0]
    finally:
        for p, _, _ in procs:
            if p.poll() is None:
                p.terminate()
        peak = watch.stop()
    _log(stage, t0, peak, workers=workers, episodes=count)
    if failed:
        tail = (logs / f"{failed[0]}.log").read_text()[-3000:]
        raise RuntimeError(f"robot-il {stage}: worker(s) {failed} failed:\n{tail}")


def _no_review(extra: tuple[str, ...]) -> list[str]:
    out, skip = [], False
    for a in extra:
        if skip:
            skip = False
        elif a in ("--review-dir", "--review-count"):
            skip = True
        else:
            out.append(a)
    return out


def outcomes(folder: Path, seeds: range) -> list[dict]:
    import numpy as np

    return [json.loads(str(np.load(folder / f"ep_{s:06d}.npz")["meta"])) for s in seeds]


def collect() -> None:
    sim("collect", "demo", f"0:{DEMO_SEEDS}", DEMOS, "--review-dir", str(REVIEW / "demo"), "--review-count", "2")


def expert() -> None:
    sim("expert", "expert", f"{layout.TEST_SEED0}:{TEST_EPISODES}", EVAL / "expert", "--no-images")


def train(sizes: list[int], steps: int = TRAIN_STEPS) -> None:
    CKPT.mkdir(parents=True, exist_ok=True)
    for n in sizes:
        out = CKPT / f"n{n}.pt"
        if out.exists():
            continue
        watch, t0 = _VramWatch(), time.perf_counter()
        watch.start()
        try:
            r = subprocess.run(
                _cmd("train.py", "--demos", str(DEMOS), "--count", str(n), "--steps", str(steps), "--out", str(out)),
                env=_env(),
            )
        finally:
            peak = watch.stop()
        _log(f"train-n{n}", t0, peak)
        if r.returncode != 0:
            raise RuntimeError(f"robot-il: training with {n} demonstrations failed")


def evaluate(sizes: list[int]) -> None:
    for n in sizes:
        sim(
            f"eval-n{n}", "policy", f"{layout.TEST_SEED0}:{TEST_EPISODES}", EVAL / f"n{n}", "--policy", str(CKPT / f"n{n}.pt"),
            "--review-dir", str(REVIEW / f"n{n}"), "--review-count", "3",
        )  # fmt: skip


def complete(sizes: list[int] = SIZES) -> bool:
    test = range(layout.TEST_SEED0, layout.TEST_SEED0 + TEST_EPISODES)
    folders = [EVAL / "expert", *(EVAL / f"n{n}" for n in sizes)]
    return all((f / f"ep_{s:06d}.npz").exists() for f in folders for s in test) and all(
        (DEMOS / f"ep_{s:06d}.npz").exists() for s in range(DEMO_SEEDS)
    )


def run_all(sizes: list[int] = SIZES) -> None:
    collect()
    expert()
    train(sizes)
    evaluate(sizes)


if __name__ == "__main__":
    from orimiru_common import gpu

    gpu.ensure_userspace(sys.argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["smoke", "probe", "collect", "expert", "train", "evaluate", "all"])
    ap.add_argument("--sizes", default=",".join(map(str, SIZES)))
    ap.add_argument("--steps", type=int, default=TRAIN_STEPS)
    a = ap.parse_args()
    sizes = [int(v) for v in a.sizes.split(",")]
    with gpu.gpu_job(f"robot-il: {a.stage}", need_free_mb=9000):
        if a.stage == "smoke":
            sim(
                "smoke",
                "demo",
                "900000:2",
                WORK / "smoke",
                "--review-dir",
                str(REVIEW / "smoke"),
                "--review-count",
                "2",
                workers=1,
            )
        elif a.stage == "probe":  # start-up check without the review camera
            sim("probe", "demo", "900010:2", WORK / "probe", workers=1)
        elif a.stage == "collect":
            collect()
        elif a.stage == "expert":
            expert()
        elif a.stage == "train":
            train(sizes, a.steps)
        elif a.stage == "evaluate":
            evaluate(sizes)
        else:
            run_all(sizes)
