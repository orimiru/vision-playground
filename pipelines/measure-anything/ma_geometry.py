"""Pure measurement geometry for Measure Anything. Mirrored 1:1 by
frontend/src/demos/measure-anything/geometry.ts (same functions, same test numbers).

Conventions
- Image coordinates are *continuous*, origin at the top-left corner of the image, x right,
  y down; the centre of pixel (col, row) is (col + 0.5, row + 0.5). OpenCV uses integer
  pixel centres, so OpenCV quantities are shifted by 0.5 px before publishing
  (`homography_cv_to_continuous`, `intrinsics_cv_to_continuous`).
- Homography H (3x3, row-major when flattened) maps an image point (x, y, 1) to plane
  coordinates in millimetres after dividing by the third component.
- Camera frame: x right, y down, z forward (metres for RGB-D).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float


def apply_homography(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Map (N, 2) points through a 3x3 homography. Points at infinity become NaN."""
    pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    q = np.c_[pts, np.ones(len(pts))] @ np.asarray(h, dtype=np.float64).reshape(3, 3).T
    w = q[:, 2:3]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(w) > 1e-12, q[:, :2] / w, np.nan)


def homography_cv_to_continuous(h_cv: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """H for integer-centre pixels of an image -> H for continuous coordinates of that image
    resized by `scale` (published = scale * original, in continuous coordinates)."""
    to_cv = np.array([[1 / scale, 0, -0.5], [0, 1 / scale, -0.5], [0, 0, 1]])
    return np.asarray(h_cv, dtype=np.float64).reshape(3, 3) @ to_cv


def distance(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)))


def polyline_length(pts) -> float:
    p = np.asarray(pts, dtype=np.float64)
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) >= 2 else 0.0


def polygon_area_signed(pts) -> float:
    """Shoelace formula. Positive when the vertices run counter-clockwise in a y-up frame
    (i.e. clockwise as drawn on a y-down image)."""
    p = np.asarray(pts, dtype=np.float64)
    if len(p) < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def polygon_area(pts) -> float:
    return abs(polygon_area_signed(pts))


def polygon3d_area(pts) -> tuple[float, float]:
    """Area of a 3-D polygon by Newell's method, and its non-planarity.

    Returns (area, max distance of any vertex from the plane through the centroid whose
    normal is the Newell normal). The area is only meaningful when the second value is
    small compared with the polygon; callers must check it (see `is_planar_enough`).
    """
    p = np.asarray(pts, dtype=np.float64)
    if len(p) < 3:
        return 0.0, 0.0
    n = 0.5 * np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0)
    area = float(np.linalg.norm(n))
    if area == 0.0:
        return 0.0, 0.0
    dev = np.abs((p - p.mean(axis=0)) @ (n / area))
    return area, float(dev.max())


PLANARITY_TOLERANCE = 0.05


def is_planar_enough(area: float, deviation: float) -> bool:
    """Vertices may leave their common plane by at most 5 % of sqrt(area)."""
    return area > 0 and deviation <= PLANARITY_TOLERANCE * np.sqrt(area)


def point_in_polygon(p, poly) -> bool:
    """Even-odd rule; points exactly on an edge may fall either way."""
    x, y = float(p[0]), float(p[1])
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def intrinsics_cv_to_continuous(k: Intrinsics) -> Intrinsics:
    return Intrinsics(k.fx, k.fy, k.cx + 0.5, k.cy + 0.5)


def scale_intrinsics(k: Intrinsics, sx: float, sy: float) -> Intrinsics:
    """Intrinsics (continuous convention) after resizing the image by (sx, sy)."""
    return Intrinsics(k.fx * sx, k.fy * sy, k.cx * sx, k.cy * sy)


def backproject(x: float, y: float, z: float, k: Intrinsics) -> tuple[float, float, float]:
    """Continuous image point + depth along the optical axis -> camera-frame point."""
    return ((x - k.cx) * z / k.fx, (y - k.cy) * z / k.fy, z)


DEPTH_WINDOW_RADIUS = 2  # 5x5
DEPTH_MIN_VALID_FRACTION = 0.5


def robust_depth(
    depth: np.ndarray,
    x: float,
    y: float,
    radius: int = DEPTH_WINDOW_RADIUS,
    min_valid_fraction: float = DEPTH_MIN_VALID_FRACTION,
) -> float | None:
    """Depth at a continuous image point, in the units of `depth` (0 = missing).

    Rejects (None) when the point is outside the map, when the pixel under the point has
    no measurement, or when fewer than `min_valid_fraction` of the (2r+1)^2 window (cells
    outside the map count as missing) are valid. Otherwise the median of the valid values
    in the window (lower-middle/upper-middle average for even counts). Missing pixels are
    never filled in or interpolated.
    """
    h, w = depth.shape
    col, row = int(np.floor(x)), int(np.floor(y))
    if not (0 <= col < w and 0 <= row < h) or depth[row, col] == 0:
        return None
    win = depth[max(0, row - radius) : row + radius + 1, max(0, col - radius) : col + radius + 1]
    valid = win[win > 0].astype(np.float64)
    if len(valid) < min_valid_fraction * (2 * radius + 1) ** 2:
        return None
    return float(np.median(valid))
