"""Mode B: one RGB-D frame (TUM RGB-D format) -> metric depth, preview and point cloud."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from ma_geometry import Intrinsics

# TUM RGB-D file format: 16-bit PNG, value 5000 = 1 m, 0 = no measurement; depth is already
# registered to the colour image (OpenNI driver). Freiburg 3 colour/IR images are already
# undistorted, so the pinhole model below applies directly.
# https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats
TUM_DEPTH_UNITS_PER_METRE = 5000
# "Freiburg 3 RGB" row of the calibration table (OpenCV convention: integer pixel centres).
TUM_FR3_INTRINSICS_CV = Intrinsics(fx=535.4, fy=539.2, cx=320.1, cy=247.6)


def load_frame(rgb_path: Path, depth_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """RGB uint8 (H, W, 3) and raw depth uint16 (H, W)."""
    bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if bgr is None or raw is None or raw.dtype != np.uint16 or raw.shape != bgr.shape[:2]:
        raise RuntimeError(f"unexpected RGB-D frame: {rgb_path} / {depth_path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), raw


def depth_to_mm(raw: np.ndarray, units_per_metre: int = TUM_DEPTH_UNITS_PER_METRE) -> np.ndarray:
    """Raw sensor units -> millimetres (uint16, rounded; 0 stays 0 = missing)."""
    mm = np.rint(raw.astype(np.float64) * (1000.0 / units_per_metre))
    if mm.max() > 65535:
        raise ValueError("depth exceeds uint16 millimetres")
    out = mm.astype(np.uint16)
    out[(raw > 0) & (out == 0)] = 1  # a real sub-0.5 mm reading must not turn into "missing"
    return out


def depth_range_mm(depth_mm: np.ndarray) -> tuple[int, int]:
    valid = depth_mm[depth_mm > 0]
    return int(np.percentile(valid, 1)), int(np.percentile(valid, 99))


def _turbo(t: np.ndarray) -> np.ndarray:
    """t in 0..1 (0 = near) -> RGB uint8; near is warm, far is cool."""
    idx = np.clip(np.rint((1 - t) * 255), 0, 255).astype(np.uint8)
    lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(256, 3)[:, ::-1]
    return lut[idx]


def colorize_depth(depth_mm: np.ndarray, near: int, far: int) -> np.ndarray:
    """Colour-mapped preview; pixels without a measurement are near-black."""
    t = np.clip((depth_mm.astype(np.float64) - near) / max(1, far - near), 0, 1)
    rgb = _turbo(t)
    rgb[depth_mm == 0] = (14, 14, 16)
    return rgb


def color_stops(n: int = 9) -> list[str]:
    """CSS colours from near to far, for the legend."""
    return ["#{:02x}{:02x}{:02x}".format(*c) for c in _turbo(np.linspace(0, 1, n))]


def point_cloud(depth_mm: np.ndarray, rgb: np.ndarray, k: Intrinsics, stride: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Back-project every `stride`-th valid pixel. `k` is in the continuous convention.

    Returns positions float32 (N, 3) in metres (camera frame: x right, y down, z forward)
    and colours uint8 (N, 3).
    """
    rows, cols = np.mgrid[stride // 2 : depth_mm.shape[0] : stride, stride // 2 : depth_mm.shape[1] : stride]
    z = depth_mm[rows, cols].astype(np.float64) / 1000.0
    ok = z > 0
    z, u, v = z[ok], cols[ok] + 0.5, rows[ok] + 0.5
    pts = np.stack([(u - k.cx) * z / k.fx, (v - k.cy) * z / k.fy, z], -1).astype(np.float32)
    return pts, rgb[rows[ok], cols[ok]].astype(np.uint8)
