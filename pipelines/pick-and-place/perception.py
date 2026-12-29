"""Depth camera → objects → grasps. Classical geometry only (no learned model), pure numpy/scipy.

Frames and units: metres. The camera frame is the computer-vision one (x right, y down,
z forward = optical axis); `depth` is the distance along z ("distance to image plane").
`cam_to_world` is the 4×4 pose of that frame in the world frame (z up, table top ≈ z 0).
Pixels: origin top-left, u right, v down.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

GRIPPER_MAX_OPENING = 0.08  # Franka Hand
FINGER_DEPTH = 0.035  # how far below the object's top the fingertips may reach
FINGER_CLEARANCE = 0.012  # keep the fingertips this far above the table

COLORS = {
    "red": (0.80, 0.16, 0.14),
    "blue": (0.13, 0.35, 0.80),
    "yellow": (0.93, 0.74, 0.12),
    "green": (0.16, 0.62, 0.30),
}


def backproject(depth: np.ndarray, k: np.ndarray, cam_to_world: np.ndarray) -> np.ndarray:
    """Depth image [H, W] → world points [H, W, 3]. Invalid depth (≤ 0, inf, nan) → nan."""
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    z = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan).astype(np.float64)
    cam = np.stack([(u - k[0, 2]) / k[0, 0] * z, (v - k[1, 2]) / k[1, 1] * z, z], axis=-1)
    return cam @ cam_to_world[:3, :3].T + cam_to_world[:3, 3]


def project(points: np.ndarray, k: np.ndarray, cam_to_world: np.ndarray) -> np.ndarray:
    """World points [..., 3] → pixels [..., 2]."""
    world_to_cam = np.linalg.inv(cam_to_world)
    cam = points @ world_to_cam[:3, :3].T + world_to_cam[:3, 3]
    return np.stack(
        [k[0, 0] * cam[..., 0] / cam[..., 2] + k[0, 2], k[1, 1] * cam[..., 1] / cam[..., 2] + k[1, 2]], axis=-1
    )


def fit_plane_ransac(
    points: np.ndarray, *, threshold: float = 0.004, iterations: int = 200, seed: int = 0
) -> tuple[np.ndarray, float, np.ndarray]:
    """Dominant plane of an [N, 3] cloud. Returns (unit normal with n·z ≥ 0, d, inlier mask)
    for the plane n·p + d = 0, refined by least squares on the inliers."""
    rng = np.random.default_rng(seed)
    best = np.zeros(len(points), dtype=bool)
    for _ in range(iterations):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n /= norm
        inl = np.abs((points - a) @ n) < threshold
        if inl.sum() > best.sum():
            best = inl
    p = points[best]
    centre = p.mean(axis=0)
    n = np.linalg.svd(p - centre, full_matrices=False)[2][-1]
    if n[2] < 0:
        n = -n
    d = -float(n @ centre)
    return n, d, np.abs(points @ n + d) < threshold


def label_objects(
    height: np.ndarray,
    rgb: np.ndarray,
    mask: np.ndarray,
    *,
    height_jump: float = 0.012,
    color_jump: float = 0.20,
    min_pixels: int = 150,
) -> np.ndarray:
    """Group the pixels of `mask` into objects: neighbours (4-connected) join when both their
    height above the table and their colour are close, so touching objects of a different
    colour or height are still separated. Returns labels [H, W]: 0 = none, 1..n by pixel count.
    """
    h, w = mask.shape
    idx = np.arange(h * w).reshape(h, w)
    col = rgb.astype(np.float64) / 255.0
    rows, cols = [], []
    for dy, dx in ((0, 1), (1, 0)):
        a = (slice(0, h - dy), slice(0, w - dx))
        b = (slice(dy, h), slice(dx, w))
        ok = (
            mask[a]
            & mask[b]
            & (np.abs(height[a] - height[b]) < height_jump)
            & (np.linalg.norm(col[a] - col[b], axis=-1) < color_jump)
        )
        rows.append(idx[a][ok])
        cols.append(idx[b][ok])
    r, c = np.concatenate(rows), np.concatenate(cols)
    graph = sparse.coo_matrix((np.ones(len(r), dtype=np.uint8), (r, c)), shape=(h * w, h * w))
    _, comp = connected_components(graph, directed=False)
    comp = comp.reshape(h, w)
    ids, counts = np.unique(comp[mask], return_counts=True)
    keep = [(n, i) for i, n in zip(ids, counts, strict=True) if n >= min_pixels]
    labels = np.zeros((h, w), dtype=np.int32)
    for new, (_, i) in enumerate(sorted(keep, reverse=True), start=1):
        labels[(comp == i) & mask] = new
    return labels


def _cross2(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def convex_hull(xy: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain; counter-clockwise hull vertices [M, 2]."""
    pts = np.unique(xy, axis=0)
    if len(pts) < 3:
        return pts

    def half(points: np.ndarray) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for p in points:
            while len(out) >= 2 and _cross2(out[-1] - out[-2], p - out[-2]) <= 0:
                out.pop()
            out.append(p)
        return out

    lower, upper = half(pts), half(pts[::-1])
    return np.array(lower[:-1] + upper[:-1])


def polygon_area(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def min_area_rect(xy: np.ndarray) -> tuple[np.ndarray, float, float, float, float]:
    """Smallest enclosing rectangle of 2-D points (one side lies on a hull edge).

    Returns (centre [2], length, width, yaw, fill): length ≥ width, yaw = direction of the
    long side in (−π/2, π/2], fill = hull area / rectangle area (≈ 1 box, ≈ π/4 disc).
    """
    hull = convex_hull(xy)
    best: tuple[float, np.ndarray, float, float, float] | None = None
    for a, b in zip(hull, np.roll(hull, -1, axis=0), strict=True):
        e = b - a
        n = np.linalg.norm(e)
        if n < 1e-9:
            continue
        ang = np.arctan2(e[1], e[0])
        c, s = np.cos(ang), np.sin(ang)
        rot = hull @ np.array([[c, -s], [s, c]])  # hull in the edge-aligned frame
        lo, hi = rot.min(axis=0), rot.max(axis=0)
        size = hi - lo
        if best is None or size[0] * size[1] < best[0]:
            centre = np.array([[c, -s], [s, c]]) @ ((lo + hi) / 2)
            best = (size[0] * size[1], centre, size[0], size[1], ang)
    assert best is not None
    area, centre, sx, sy, ang = best
    if sy > sx:
        sx, sy, ang = sy, sx, ang + np.pi / 2
    yaw = (ang + np.pi / 2) % np.pi - np.pi / 2
    return centre, float(sx), float(sy), float(yaw), polygon_area(hull) / max(area, 1e-12)


def hue_deg(rgb01: np.ndarray) -> float:
    r, g, b = (float(v) for v in rgb01)
    mx, mn = max(r, g, b), min(r, g, b)
    if mx - mn < 1e-9:
        return 0.0
    if mx == r:
        h = ((g - b) / (mx - mn)) % 6
    elif mx == g:
        h = (b - r) / (mx - mn) + 2
    else:
        h = (r - g) / (mx - mn) + 4
    return 60.0 * h


def nearest_color(rgb01: np.ndarray) -> str:
    """Name of the palette colour with the closest hue — hue survives changes in exposure and
    shading that shift the raw RGB values."""
    h = hue_deg(rgb01)

    def dist(name: str) -> float:
        d = abs(hue_deg(np.array(COLORS[name])) - h) % 360
        return min(d, 360 - d)

    return min(COLORS, key=dist)


@dataclass
class Detection:
    id: int
    center: list[float]  # world x, y, z of the object's centre
    size: list[float]  # length, width (top face), height above the table
    yaw: float  # direction of the long side, radians from world x
    shape: str  # box | cylinder
    color: str
    rgb: list[int]
    pixels: int
    bbox: list[int]  # u0, v0, u1, v1 in the camera image
    corners: list[list[float]]  # the top rectangle's 4 corners, world xyz

    def to_json(self) -> dict:
        return asdict(self)


def detect_objects(
    depth: np.ndarray,
    rgb: np.ndarray,
    k: np.ndarray,
    cam_to_world: np.ndarray,
    *,
    workspace: tuple[float, float, float, float],
    min_height: float = 0.012,
    max_height: float = 0.20,
    top_band: float = 0.006,
    pixel_pad: float = 0.5,
) -> tuple[list[Detection], dict]:
    """Full perception step. `workspace` = (x0, x1, y0, y1) limits the search to the pick area.

    1. back-project depth to a world point cloud      2. RANSAC the table plane
    3. keep points above the plane inside the workspace  4. group them into objects
    5. per object: top-face points → smallest enclosing rectangle → centre, size, yaw, shape
    """
    points = backproject(depth, k, cam_to_world)
    valid = np.isfinite(points[..., 2])
    x0, x1, y0, y1 = workspace
    in_ws = valid & (points[..., 0] > x0) & (points[..., 0] < x1) & (points[..., 1] > y0) & (points[..., 1] < y1)
    normal, d, _ = fit_plane_ransac(points[in_ws][:: max(1, int(in_ws.sum() // 20000))])
    height = np.where(valid, points @ normal + d, 0.0)
    mask = in_ws & (height > min_height) & (height < max_height)  # the arm above the table is not an object
    labels = label_objects(height, rgb, mask)
    # size of one pixel's footprint on a surface at the object's top (for half-pixel edge padding)
    dets: list[Detection] = []
    for i in range(1, labels.max() + 1):
        m = labels == i
        hs = height[m]
        top_h = float(np.percentile(hs, 90))
        top = m & (height > top_h - top_band)
        if top.sum() < 40:
            continue
        p = points[top]
        centre, length, width, yaw, fill = min_area_rect(p[:, :2])
        z_cam = float(np.median(depth[top]))
        pad = pixel_pad * z_cam / k[0, 0]  # the outermost samples are pixel centres
        length, width = length + 2 * pad * 0.5, width + 2 * pad * 0.5
        shape = "cylinder" if fill < 0.88 and length / max(width, 1e-6) < 1.25 else "box"
        if shape == "cylinder":
            yaw = 0.0
        colour = np.median(rgb[top].astype(np.float64), axis=0)
        c, s = np.cos(yaw), np.sin(yaw)
        hl, hw = length / 2, width / 2
        # top plane point: lift the rectangle centre to the measured top surface
        top_z = float(np.median(p[:, 2]))
        corners = [
            [float(centre[0] + c * a - s * b), float(centre[1] + s * a + c * b), top_z]
            for a, b in ((hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw))
        ]
        vs, us = np.nonzero(m)
        dets.append(
            Detection(
                id=len(dets),
                center=[float(centre[0]), float(centre[1]), top_z - top_h / 2],
                size=[length, width, top_h],
                yaw=float(yaw),
                shape=shape,
                color=nearest_color(colour / 255.0),
                rgb=[int(round(v)) for v in colour],
                pixels=int(m.sum()),
                bbox=[int(us.min()), int(vs.min()), int(us.max()) + 1, int(vs.max()) + 1],
                corners=corners,
            )
        )
    info = {
        "plane": {"normal": [float(v) for v in normal], "d": d},
        "foregroundPixels": int(mask.sum()),
        "labels": labels,
        "height": height,
        "points": points,
    }
    return dets, info


@dataclass
class Grasp:
    position: list[float]  # tool-centre point (between the fingertips), world xyz
    yaw: float  # closing direction of the fingers, radians from world x
    opening: float  # object extent between the fingers (m)
    feasible: bool
    reason: str

    def to_json(self) -> dict:
        return asdict(self)


def plan_grasp(det: Detection, *, table_z: float = 0.0) -> Grasp:
    """Top-down parallel-jaw grasp: close across the narrow side, at the object's centre,
    fingertips FINGER_DEPTH below the top but never closer than FINGER_CLEARANCE to the table."""
    length, width, height = det.size
    closing = det.yaw + np.pi / 2  # fingers close along the short side
    closing = (closing + np.pi / 2) % np.pi - np.pi / 2
    top = det.center[2] + height / 2
    z = max(top - FINGER_DEPTH, table_z + FINGER_CLEARANCE)
    feasible, reason = True, "ok"
    if width > GRIPPER_MAX_OPENING - 0.012:
        feasible, reason = False, "wider than the gripper opening"
    elif top - z < 0.008:
        feasible, reason = False, "too flat to hold"
    return Grasp(
        position=[det.center[0], det.center[1], float(z)],
        yaw=float(closing),
        opening=float(width),
        feasible=feasible,
        reason=reason,
    )


def size_class(det: Detection, *, threshold: float) -> str:
    """'large' when the longest side of the top face exceeds `threshold` (m)."""
    return "large" if det.size[0] > threshold else "small"


def match_to_truth(dets: list[Detection], truth_xy: np.ndarray) -> list[int | None]:
    """Greedy nearest-centre matching (≤ 3 cm) of detections to ground-truth objects."""
    out: list[int | None] = []
    used: set[int] = set()
    for det in dets:
        dist = np.linalg.norm(truth_xy - np.array(det.center[:2]), axis=1)
        for j in np.argsort(dist):
            if int(j) not in used and dist[j] < 0.03:
                used.add(int(j))
                out.append(int(j))
                break
        else:
            out.append(None)
    return out
