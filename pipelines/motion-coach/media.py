"""Video in/out and face blurring for Motion Coach (CPU only, no model)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np


def ffmpeg_exe() -> str:
    """A static ffmpeg binary: $ORIMIRU_FFMPEG, PATH, or the imageio-ffmpeg wheel (fetched
    into uv's cache; nothing is added to the project environment)."""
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


def read_frames(path: Path) -> tuple[list[np.ndarray], float]:
    """All frames as RGB uint8, and the frame rate."""
    cap = cv2.VideoCapture(str(path))
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frames = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f"cannot decode {path}")
    return frames, fps


def blur_disc(frame: np.ndarray, cx: float, cy: float, r: float) -> np.ndarray:
    """Return a copy of `frame` with the disc (cx, cy, r) made unrecognisable.

    The region is pixelated to ~6 cells across and then blurred, so the original detail
    cannot be recovered by sharpening; the edge is feathered so it does not look like a sticker.
    """
    if r <= 0:
        return frame
    h, w = frame.shape[:2]
    x0, x1 = max(0, int(cx - r * 1.3)), min(w, int(cx + r * 1.3) + 1)
    y0, y1 = max(0, int(cy - r * 1.3)), min(h, int(cy + r * 1.3) + 1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return frame
    out = frame.copy()
    roi = out[y0:y1, x0:x1]
    cell = max(2, int(round(2 * r / 6)))
    small = cv2.resize(roi, (max(1, roi.shape[1] // cell), max(1, roi.shape[0] // cell)), interpolation=cv2.INTER_AREA)
    coarse = cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_LINEAR)
    k = max(3, int(r * 0.6) | 1)
    coarse = cv2.GaussianBlur(coarse, (k, k), 0)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.hypot(xx - cx, yy - cy)
    alpha = np.clip((r * 1.25 - d) / (r * 0.25), 0, 1)[..., None]  # 1 inside r, 0 beyond 1.25 r
    roi[:] = (coarse * alpha + roi * (1 - alpha)).astype(np.uint8)
    return out


def remove_yellow_marks(frame: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    """Paint out saturated yellow lettering (a wordmark printed on dark clothing) inside
    the given rectangle. Pixels are selected by colour, grown a little, and filled from
    their surroundings, so the garment simply looks plain. Skin is not selected: its hue
    is redder and far less saturated than the print."""
    h, w = frame.shape[:2]
    ax, ay, bx, by = max(0, int(x0)), max(0, int(y0)), min(w, int(x1) + 1), min(h, int(y1) + 1)
    if bx - ax < 4 or by - ay < 4:
        return frame
    roi = frame[ay:by, ax:bx]
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (18, 50, 60), (45, 255, 255))
    if not mask.any():
        return frame
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    out = frame.copy()
    out[ay:by, ax:bx] = cv2.inpaint(roi, mask, 4, cv2.INPAINT_TELEA)
    return out


def encode_h264(frames: list[np.ndarray], dest: Path, fps: float, crf: int = 21) -> None:
    """RGB frames → H.264 main / yuv420p / no audio / faststart, one keyframe per second
    (short keyframe distance keeps seeking from the timeline responsive on phones)."""
    h, w = frames[0].shape[:2]
    cmd = [
        ffmpeg_exe(), "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps:g}", "-i", "-",
        "-an", "-c:v", "libx264", "-profile:v", "main", "-pix_fmt", "yuv420p",
        "-preset", "slow", "-crf", str(crf), "-g", str(max(1, round(fps))), "-movflags", "+faststart",
        str(dest),
    ]  # fmt: skip
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)  # noqa: S603
    assert p.stdin is not None
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    err = p.stderr.read().decode(errors="replace") if p.stderr else ""
    if p.wait() != 0:
        raise RuntimeError(f"ffmpeg failed: {err[-800:]}")
