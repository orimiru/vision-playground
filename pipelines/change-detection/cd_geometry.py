"""Pure homography helpers for change-detection (no OpenCV, unit-tested without a GPU).

Coordinate convention used everywhere in this demo ("corner" convention, the manifest's):
origin at the top-left corner of the top-left pixel, x right, y down, pixel centres at
+0.5. OpenCV estimates and warps in "index" coordinates (pixel centres at integers);
``index_to_corner`` / ``corner_to_index`` convert a 3x3 matrix between the two.
All matrices are row-major 3x3, normalised so H[2][2] == 1, and map column vectors.
"""

from __future__ import annotations

import numpy as np


def normalize_h(h: np.ndarray) -> np.ndarray:
    h = np.asarray(h, dtype=np.float64).reshape(3, 3)
    if abs(h[2, 2]) < 1e-12:
        raise ValueError("degenerate homography (H[2][2] ≈ 0)")
    return h / h[2, 2]


def apply_h(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Map (N, 2) points through H. Points on the plane at infinity come back as inf/nan."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    p = np.c_[pts, np.ones(len(pts))] @ np.asarray(h, dtype=np.float64).T
    with np.errstate(divide="ignore", invalid="ignore"):
        return p[:, :2] / p[:, 2:3]


def invert_h(h: np.ndarray) -> np.ndarray:
    return normalize_h(np.linalg.inv(np.asarray(h, dtype=np.float64)))


def translation(tx: float, ty: float) -> np.ndarray:
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float64)


def index_to_corner(h_index: np.ndarray) -> np.ndarray:
    """Matrix estimated on OpenCV index coordinates → same mapping on corner coordinates."""
    return normalize_h(translation(0.5, 0.5) @ h_index @ translation(-0.5, -0.5))


def corner_to_index(h_corner: np.ndarray) -> np.ndarray:
    return normalize_h(translation(-0.5, -0.5) @ h_corner @ translation(0.5, 0.5))


def scale_h(h: np.ndarray, s_src: float, s_dst: float) -> np.ndarray:
    """H for images resized by s_src (source) and s_dst (destination), corner convention."""
    return normalize_h(np.diag([s_dst, s_dst, 1.0]) @ h @ np.diag([1 / s_src, 1 / s_src, 1.0]))


def valid_mask(
    h_src_to_dst: np.ndarray, src_wh: tuple[int, int], dst_wh: tuple[int, int], margin: float = 0.0
) -> np.ndarray:
    """Destination pixels whose centre maps back inside the source image.

    Returns a bool array (dst_h, dst_w). ``margin`` (source px) shrinks the usable source
    area, which keeps interpolation borders out of the comparison.
    """
    sw, sh = src_wh
    dw, dh = dst_wh
    inv = np.linalg.inv(np.asarray(h_src_to_dst, dtype=np.float64))
    ys, xs = np.mgrid[0:dh, 0:dw]
    p = np.stack([xs.ravel() + 0.5, ys.ravel() + 0.5, np.ones(dw * dh)], axis=0)
    q = inv @ p
    with np.errstate(divide="ignore", invalid="ignore"):
        x, y = q[0] / q[2], q[1] / q[2]
    # q[2] must keep the sign it has at the image centre, otherwise the point is behind the plane
    centre = inv @ np.array([dw / 2, dh / 2, 1.0])
    ok = (q[2] * centre[2] > 0) & (x >= margin) & (x <= sw - margin) & (y >= margin) & (y <= sh - margin)
    return ok.reshape(dh, dw)


def quad_in_dst(h_src_to_dst: np.ndarray, src_wh: tuple[int, int]) -> np.ndarray:
    """The source image outline (4 corners, clockwise from top-left) in destination coords."""
    w, h = src_wh
    return apply_h(h_src_to_dst, np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64))


def reprojection_error(
    h_est: np.ndarray, h_true: np.ndarray, src_wh: tuple[int, int], grid: int = 12
) -> dict[str, float]:
    """Distance (destination px) between two homographies over a grid of source points."""
    w, h = src_wh
    xs, ys = np.meshgrid(np.linspace(0, w, grid), np.linspace(0, h, grid))
    pts = np.c_[xs.ravel(), ys.ravel()]
    d = np.linalg.norm(apply_h(h_est, pts) - apply_h(h_true, pts), axis=1)
    return {"mean": float(d.mean()), "median": float(np.median(d)), "max": float(d.max())}


def bbox_of_points(pts: np.ndarray) -> list[float]:
    """[x, y, w, h] enclosing (N, 2) points."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    return [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]
