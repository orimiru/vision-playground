"""Video in/out for Video to Manual: ffmpeg transcoding and frame reading (CPU only)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np


def ffmpeg_exe() -> str:
    """A static ffmpeg binary. Not installed system-wide here, so it comes from the
    `imageio-ffmpeg` PyPI package (fetched once into uv's cache; nothing is added to the
    project environment)."""
    if os.environ.get("ORIMIRU_FFMPEG"):
        return os.environ["ORIMIRU_FFMPEG"]
    if shutil.which("ffmpeg"):
        return shutil.which("ffmpeg")
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass
    out = subprocess.run(
        ["uv", "run", "--no-project", "--with", "imageio-ffmpeg", "python", "-c",
         "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return out.stdout.strip().splitlines()[-1]


def _run(args: list[str]) -> None:
    r = subprocess.run([ffmpeg_exe(), "-v", "error", "-y", *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {r.stderr.strip()[-800:]}")


def make_master(src: Path, dest: Path, *, start: float, end: float | None, width: int, fps: int) -> None:
    """Trim, scale to `width` (even height) and force a constant frame rate; near-lossless H.264.
    All analysis runs on this file, and the published video is encoded from it, so frame
    indices and times are identical in both."""
    trim = ["-ss", f"{start:.3f}"] + (["-t", f"{end - start:.3f}"] if end is not None else [])
    _run([*trim, "-i", str(src), "-an", "-vf", f"fps={fps},scale={width}:-2:flags=lanczos,format=yuv420p",
          "-c:v", "libx264", "-preset", "medium", "-crf", "12", str(dest)])  # fmt: skip


def encode_web(master: Path, dest: Path, *, fps: int, max_bytes: int, crf_start: int = 25, crf_max: int = 36) -> int:
    """H.264 (yuv420p, +faststart, no audio) for the browser; raises CRF until the size fits.
    A keyframe every second keeps seeking precise on phones. Returns the CRF used."""
    crf = crf_start
    while True:
        _run(["-i", str(master), "-an", "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p",
              "-preset", "slow", "-crf", str(crf), "-g", str(fps), "-keyint_min", str(fps), "-sc_threshold", "0",
              "-movflags", "+faststart", str(dest)])  # fmt: skip
        if dest.stat().st_size <= max_bytes or crf >= crf_max:
            return crf
        crf += 1


def read_frames(path: Path, stride: int) -> tuple[list[np.ndarray], int]:
    """Every `stride`-th frame as RGB uint8 arrays, plus the total number of frames decoded."""
    cap = cv2.VideoCapture(str(path))
    frames, n = [], 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if n % stride == 0:
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        n += 1
    cap.release()
    if n == 0:
        raise RuntimeError(f"could not decode {path}")
    return frames, n


def count_frames(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n
