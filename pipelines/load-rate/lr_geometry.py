"""Pure geometry for load-rate: depth image -> height map over a container floor -> fill rate.

No I/O, no model. Everything here is unit-tested without a GPU (tests/test_load_rate.py) and
mirrored for the browser in frontend/src/demos/load-rate/fill.ts (same numbers in both tests).

Frames
------
camera     x right, y down, z forward (metres); depth = z along the optical axis.
image      continuous pixel coordinates, origin at the top-left corner of the image, pixel
           (col, row) has its centre at (col + 0.5, row + 0.5).
container  origin at one floor corner, x along the length, y along the width, z up (metres);
           z = 0 is the load floor. p_container = R @ p_camera + t.
height map array [ny, nx]; cell (j, i) covers x in [i*c, (i+1)*c), y in [j*c, (j+1)*c).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def scaled(self, s: float) -> Intrinsics:
        """Intrinsics of the same view resampled by s (continuous pixel convention)."""
        return Intrinsics(
            self.fx * s, self.fy * s, self.cx * s, self.cy * s, round(self.width * s), round(self.height * s)
        )


def pixel_rays(k: Intrinsics) -> np.ndarray:
    """[H, W, 3] ray directions through the pixel centres with z = 1 (camera frame)."""
    u = np.arange(k.width, dtype=np.float64) + 0.5
    v = np.arange(k.height, dtype=np.float64) + 0.5
    uu, vv = np.meshgrid(u, v)
    return np.stack([(uu - k.cx) / k.fx, (vv - k.cy) / k.fy, np.ones_like(uu)], axis=-1)


def backproject(depth_m: np.ndarray, k: Intrinsics) -> np.ndarray:
    """[H, W, 3] camera-frame points; pixels with depth 0 give (0, 0, 0)."""
    return pixel_rays(k) * depth_m[..., None]


def project(points_cam: np.ndarray, k: Intrinsics) -> np.ndarray:
    """[..., 2] continuous pixel coordinates of camera-frame points (z > 0)."""
    p = np.asarray(points_cam, dtype=np.float64)
    return np.stack([k.fx * p[..., 0] / p[..., 2] + k.cx, k.fy * p[..., 1] / p[..., 2] + k.cy], axis=-1)


# ----------------------------------------------------------------------------- calibration


def fit_plane_ransac(
    points: np.ndarray, *, threshold: float = 0.02, iterations: int = 300, seed: int = 0
) -> tuple[np.ndarray, float, np.ndarray]:
    """Plane n·p + d = 0 (|n| = 1) through [N, 3] points by RANSAC, refined by least squares
    (SVD) on the inliers. Returns (n, d, inlier mask). The sign of n is not normalised here."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 3:
        raise ValueError("need at least 3 points")
    rng = np.random.default_rng(seed)
    best: np.ndarray | None = None
    best_count = -1
    for _ in range(iterations):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-12:
            continue
        n = n / norm
        inl = np.abs((pts - a) @ n) < threshold
        count = int(inl.sum())
        if count > best_count:
            best, best_count = inl, count
    if best is None or best_count < 3:
        raise ValueError("no plane found")
    for _ in range(5):  # least squares on the inliers, re-select, repeat
        sel = pts[best]
        centroid = sel.mean(0)
        n = np.linalg.svd(sel - centroid, full_matrices=False)[2][-1]
        d = -float(n @ centroid)
        best = np.abs(pts @ n + d) < threshold
    return n, d, best


def ray_plane(rays: np.ndarray, n: np.ndarray, d: float) -> np.ndarray:
    """Intersections of rays from the camera origin (direction `rays`, any scale) with n·p + d = 0."""
    r = np.asarray(rays, dtype=np.float64)
    s = -d / (r @ n)
    return r * s[..., None]


def pose_from_references(points: np.ndarray, pixels: np.ndarray, k: Intrinsics) -> tuple[np.ndarray, np.ndarray, float]:
    """Camera pose from >= 4 reference points with known container coordinates [N, 3] and their
    marked image positions [N, 2] (continuous pixels), by PnP. Returns (R, t, rms reprojection
    error in px) with p_container = R @ p_camera + t."""
    obj = np.asarray(points, dtype=np.float64)
    img = np.asarray(pixels, dtype=np.float64)
    if len(obj) < 4:
        raise ValueError("need at least 4 reference points")
    kmat = np.array([[k.fx, 0, k.cx], [0, k.fy, k.cy], [0, 0, 1]], dtype=np.float64)
    coplanar = np.linalg.matrix_rank(obj - obj.mean(0), tol=1e-6) < 3
    ok, rvec, tvec = cv2.solvePnP(obj, img, kmat, None, flags=cv2.SOLVEPNP_IPPE if coplanar else cv2.SOLVEPNP_SQPNP)
    if not ok:
        raise ValueError("PnP failed")
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, kmat, None, rvec, tvec)
    r_wc, _ = cv2.Rodrigues(rvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, kmat, None)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
    return r_wc.T, -r_wc.T @ tvec.ravel(), rms


def level_to_plane(r: np.ndarray, t: np.ndarray, n: np.ndarray, d: float) -> tuple[np.ndarray, np.ndarray]:
    """Correct a pose so that the plane n·p + d = 0 (container frame, measured floor) becomes
    exactly z = 0: the smallest rotation taking n to +z, then a shift along z."""
    n = np.asarray(n, dtype=np.float64)
    if n[2] < 0:
        n, d = -n, -d
    n = n / np.linalg.norm(n)
    v = np.cross(n, [0.0, 0.0, 1.0])
    c = float(n[2])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    rc = np.eye(3) + vx + vx @ vx / (1.0 + c)
    return rc @ r, rc @ t + np.array([0.0, 0.0, d])


def refine_in_plane(
    r: np.ndarray, t: np.ndarray, points: np.ndarray, pixels: np.ndarray, k: Intrinsics
) -> tuple[np.ndarray, np.ndarray, float]:
    """With the floor already levelled (z = 0 exact), fix the remaining 3 degrees of freedom —
    rotation about z and shift in x, y — from the reference points: each marked pixel's ray is
    intersected with the horizontal plane at its reference height, and the 2-D rigid motion
    (Kabsch) that best maps those intersections onto the known (x, y) is applied to the pose.
    Returns (R, t, rms residual in metres after the correction)."""
    obj = np.asarray(points, dtype=np.float64)
    px = np.asarray(pixels, dtype=np.float64)
    d_cam = np.stack([(px[:, 0] - k.cx) / k.fx, (px[:, 1] - k.cy) / k.fy, np.ones(len(px))], axis=1)
    d = d_cam @ np.asarray(r).T
    s = (obj[:, 2] - t[2]) / d[:, 2]
    seen = t[:2] + d[:, :2] * s[:, None]
    a, b = seen - seen.mean(0), obj[:, :2] - obj[:, :2].mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    rot2 = vt.T @ np.diag([1.0, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    shift = obj[:, :2].mean(0) - rot2 @ seen.mean(0)
    rz = np.eye(3)
    rz[:2, :2] = rot2
    resid = seen @ rot2.T + shift - obj[:, :2]
    return rz @ r, rz @ t + np.array([shift[0], shift[1], 0.0]), float(np.sqrt(np.mean(np.sum(resid**2, axis=1))))


def to_container(points_cam: np.ndarray, r: np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.asarray(points_cam, dtype=np.float64) @ np.asarray(r).T + np.asarray(t)


# ----------------------------------------------------------------------------- depth clean-up


def flying_pixel_mask(depth_m: np.ndarray, *, rel_jump: float = 0.02) -> np.ndarray:
    """True where a pixel is isolated in depth: it differs by more than rel_jump * depth from
    both horizontal neighbours or from both vertical neighbours (mixed-depth pixels at edges).
    Pixels on a slanted surface differ from their two neighbours in opposite directions and by
    little, so they are kept."""
    z = depth_m.astype(np.float64)
    thr = rel_jump * z
    pad = np.pad(z, 1, mode="edge")
    left, right = np.abs(z - pad[1:-1, :-2]), np.abs(z - pad[1:-1, 2:])
    up, down = np.abs(z - pad[:-2, 1:-1]), np.abs(z - pad[2:, 1:-1])
    return ((left > thr) & (right > thr)) | ((up > thr) & (down > thr))


# ----------------------------------------------------------------------------- height map


def grid_shape(length: float, width: float, cell: float) -> tuple[int, int]:
    """(ny, nx). The container dimensions are expected to be multiples of the cell size."""
    return max(1, round(width / cell)), max(1, round(length / cell))


def horizontal_area(depth_m: np.ndarray, k: Intrinsics, up_cam: np.ndarray) -> np.ndarray:
    """Area (m²) of horizontal surface that each depth pixel covers: z² / (fx fy |up·d|), with
    d = (u, v, 1) the pixel ray and `up_cam` the unit vertical (container z) in camera
    coordinates. A near surface is sampled more densely than a far one; weighting each point
    by this area makes "share of the points" equal "share of the floor area"."""
    d = pixel_rays(k)
    return depth_m.astype(np.float64) ** 2 / (k.fx * k.fy * np.abs(d @ np.asarray(up_cam, dtype=np.float64)))


def upward_normal(
    points: np.ndarray,
    valid: np.ndarray,
    depth_m: np.ndarray,
    *,
    radius: int = 2,
    baseline: int = 2,
    rel_tol: float = 0.02,
) -> np.ndarray:
    """|n_z| in [0, 1] of the local surface normal at each pixel of an organised point image
    [H, W, 3] (container frame): 1 = horizontal surface (floor, box top), 0 = vertical (box
    side, wall); 0 where it cannot be computed.

    Edge-preserving, so that the rim of a box top keeps a good normal: each point is first
    averaged with those neighbours in a (2 radius + 1)² window whose depth is within
    rel_tol * depth of its own (same surface), and each image-axis tangent is the forward or
    backward difference over `baseline` pixels, whichever changes depth less."""
    h, w = depth_m.shape
    z = np.where(valid, depth_m, np.nan)
    acc = np.zeros_like(points, dtype=np.float64)
    cnt = np.zeros((h, w))
    tol = rel_tol * depth_m
    padz = np.pad(z, radius, constant_values=np.nan)
    padp = np.pad(points, ((radius, radius), (radius, radius), (0, 0)))
    for dj in range(2 * radius + 1):
        for di in range(2 * radius + 1):
            zn = padz[dj : dj + h, di : di + w]
            with np.errstate(invalid="ignore"):
                same = np.abs(zn - z) < tol
            acc += np.where(same[..., None], padp[dj : dj + h, di : di + w], 0.0)
            cnt += same
    ok = valid & (cnt >= 3)
    sm = acc / np.maximum(cnt, 1)[..., None]
    zs = np.where(ok, depth_m, np.nan)

    def tangent(axis: int) -> tuple[np.ndarray, np.ndarray]:
        fwd = np.roll(sm, -baseline, axis=axis) - sm
        bwd = sm - np.roll(sm, baseline, axis=axis)
        with np.errstate(invalid="ignore"):
            dzf = np.abs(np.roll(zs, -baseline, axis=axis) - zs)
            dzb = np.abs(zs - np.roll(zs, baseline, axis=axis))
        # wrap-around neighbours are not neighbours
        idx = np.arange(sm.shape[axis])
        shape = [1, 1]
        shape[axis] = -1
        dzf = np.where((idx < sm.shape[axis] - baseline).reshape(shape), dzf, np.nan)
        dzb = np.where((idx >= baseline).reshape(shape), dzb, np.nan)
        use_f = np.nan_to_num(dzf, nan=np.inf) <= np.nan_to_num(dzb, nan=np.inf)
        t = np.where(use_f[..., None], fwd, bwd)
        good = np.isfinite(np.where(use_f, dzf, dzb))
        return t, good

    du, gu = tangent(1)
    dv, gv = tangent(0)
    n = np.cross(du, dv)
    norm = np.linalg.norm(n, axis=-1)
    nz = np.abs(n[..., 2]) / np.where(norm > 1e-12, norm, 1.0)
    return np.where(ok & gu & gv & (norm > 1e-12), nz, 0.0)


def height_map(
    points: np.ndarray, weights: np.ndarray, length: float, width: float, cell: float
) -> tuple[np.ndarray, np.ndarray]:
    """Area-weighted mean height (z) per floor cell from container-frame points [N, 3] with
    the horizontal area each stands for [N] (see horizontal_area).

    A cell half covered by a box top at height h and half by visible floor comes out at h / 2 —
    the cell's true mean height — so box edges are located more finely than the cell size.
    Returns (height [ny, nx] float32, NaN where no point fell; coverage [ny, nx] = summed point
    area / cell area, about 1 for a fully seen cell)."""
    ny, nx = grid_shape(length, width, cell)
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    ok = np.isfinite(p).all(1) & (w > 0)
    ok &= (p[:, 0] >= 0) & (p[:, 0] < length) & (p[:, 1] >= 0) & (p[:, 1] < width)
    p, w = p[ok], w[ok]
    i = np.minimum((p[:, 0] / cell).astype(np.int64), nx - 1)
    j = np.minimum((p[:, 1] / cell).astype(np.int64), ny - 1)
    flat = j * nx + i
    mass = np.bincount(flat, weights=w, minlength=ny * nx)
    zsum = np.bincount(flat, weights=w * p[:, 2], minlength=ny * nx)
    h = np.full(ny * nx, np.nan, dtype=np.float32)
    has = mass > 0
    h[has] = zsum[has] / mass[has]
    return h.reshape(ny, nx), (mass / (cell * cell)).reshape(ny, nx)


def merge_cameras(heights: list[np.ndarray], coverages: list[np.ndarray], min_coverage: float) -> np.ndarray:
    """One height map from several cameras: per cell, the camera that saw the largest share of
    the cell (a camera that sees only the box-top part of an edge cell would overstate it).
    NaN where no camera covered at least `min_coverage` of the cell."""
    cov = np.stack(coverages)
    hs = np.stack(heights)
    best = np.argmax(cov, axis=0)
    h = np.take_along_axis(hs, best[None], axis=0)[0]
    c = np.take_along_axis(cov, best[None], axis=0)[0]
    return np.where(c >= min_coverage, h, np.nan).astype(np.float32)


def _shadow_walk(h: np.ndarray, known: np.ndarray, cell: float, camera_xy: tuple[float, float]) -> np.ndarray:
    """For every unknown cell: height of the first known cell met when walking in the floor
    plane straight away from the camera (NaN if the walk leaves the grid first)."""
    ny, nx = h.shape
    jj, ii = np.nonzero(~known)
    x = (ii + 0.5) * cell
    y = (jj + 0.5) * cell
    dx, dy = x - camera_xy[0], y - camera_xy[1]
    norm = np.hypot(dx, dy)
    norm[norm < 1e-9] = 1.0
    dx, dy = dx / norm * cell, dy / norm * cell
    value = np.full(len(jj), np.nan, dtype=np.float32)
    active = np.ones(len(jj), dtype=bool)
    px, py = x.copy(), y.copy()
    for _ in range(int(np.hypot(nx, ny)) + 2):
        if not active.any():
            break
        px[active] += dx[active]
        py[active] += dy[active]
        ci = np.floor(px / cell).astype(np.int64)
        cj = np.floor(py / cell).astype(np.int64)
        active &= (ci >= 0) & (ci < nx) & (cj >= 0) & (cj < ny)
        idx = np.nonzero(active)[0]
        hit = known[cj[idx], ci[idx]]
        value[idx[hit]] = h[cj[idx[hit]], ci[idx[hit]]]
        active[idx[hit]] = False
    return value


def fill_unseen(
    height: np.ndarray, cell: float, cameras_xy: list[tuple[float, float]]
) -> tuple[np.ndarray, np.ndarray]:
    """Give every cell without data (NaN) a height. Returns (filled, seen mask).

    1. Speckle: a hole with at least 5 of its 8 neighbours seen takes their median.
    2. Occlusion shadow: a cell no camera sees lies, from each camera, behind whatever hides
       it. Walking in the floor plane straight away from a camera, the first seen cell is where
       that camera's shadow ends — the surface the shadow falls on, or something taller. The
       hidden cell takes the lowest such height over the cameras. (Assumes nothing lower or
       taller is hiding inside the shadow; a narrow gap between two stacks is filled level
       with the lower stack.)
    3. Anything left — every walk left the footprint, i.e. a blind strip at the edge of the
       container, beside cargo that does not touch the edge: floor (0). Cargo that does reach
       the edge shows its top there and is seen.
    """
    h = height.astype(np.float32).copy()
    seen = np.isfinite(h)
    if not seen.any():
        return np.zeros_like(h), seen
    ny, nx = h.shape
    pad = np.pad(h, 1, constant_values=np.nan)
    neigh = np.stack([pad[dj : dj + ny, di : di + nx] for dj in range(3) for di in range(3) if (dj, di) != (1, 1)])
    n_ok = np.isfinite(neigh).sum(0)
    speckle = ~seen & (n_ok >= 5)
    if speckle.any():
        h[speckle] = np.nanmedian(neigh[:, speckle], axis=0)
    known = np.isfinite(h)
    if not known.all():
        walks = np.stack([_shadow_walk(h, known, cell, cam) for cam in cameras_xy])
        any_hit = np.isfinite(walks).any(0)
        lowest = np.where(any_hit, np.nanmin(np.where(np.isfinite(walks), walks, np.inf), axis=0), np.nan)
        h[~known] = lowest
    h[~np.isfinite(h)] = 0.0
    return h, seen


def fixture_pixels(
    depth_m: np.ndarray,
    empty_depth_m: np.ndarray,
    empty_height: np.ndarray,
    *,
    floor_noise: float,
    rel_tol: float = 0.015,
    abs_tol: float = 0.01,
) -> np.ndarray:
    """Background subtraction per pixel. True where the loaded capture still shows a fixed
    part of the empty container that stands above the floor (wall, post, bar): the empty
    capture had a reading there higher than `floor_noise` above the floor, and the loaded depth
    equals the empty depth within abs_tol + rel_tol * depth. Floor pixels are never fixtures."""
    both = (depth_m > 0) & (empty_depth_m > 0)
    same = np.abs(depth_m - empty_depth_m) < abs_tol + rel_tol * empty_depth_m
    return both & same & (empty_height > floor_noise)


def clean_height(height: np.ndarray, *, floor_noise: float, max_height: float) -> np.ndarray:
    """Heights below `floor_noise` are floor (0); clamp to [0, max_height]."""
    h = np.where(height < floor_noise, 0.0, height)
    return np.clip(h, 0.0, max_height).astype(np.float32)


def surface_height_lookup(
    points: np.ndarray,
    valid: np.ndarray,
    height: np.ndarray,
    cell: float,
    *,
    radius: int = 2,
    slack: float = 0.08,
    below: float = 0.15,
) -> np.ndarray:
    """For each pixel of an (oblique, noisy) depth camera: the height-map value of the stack
    the pixel belongs to, NaN where the pixel is outside the footprint, invalid, or more than
    `below` under the floor (ground seen under a raised container).

    A pixel on a box top or on a box side at its own height z belongs to the lowest stack
    within `radius` cells that is at least z - slack tall: that excludes the floor next to a
    side face and the taller stack behind a top face, and it gives every pixel of one stack
    one value (the stack's measured height), which is what the picture overlay colours by."""
    ny, nx = height.shape
    p = np.asarray(points, dtype=np.float64)
    length, width = nx * cell, ny * cell
    ok = valid & (p[..., 0] >= 0) & (p[..., 0] < length) & (p[..., 1] >= 0) & (p[..., 1] < width) & (p[..., 2] > -below)
    i = np.clip((p[..., 0] / cell).astype(np.int64), 0, nx - 1)
    j = np.clip((p[..., 1] / cell).astype(np.int64), 0, ny - 1)
    pad = np.pad(height.astype(np.float64), radius, constant_values=np.nan)
    best = np.full(p.shape[:-1], np.inf)
    z = p[..., 2]
    for dj in range(2 * radius + 1):
        for di in range(2 * radius + 1):
            hn = pad[j + dj, i + di]
            with np.errstate(invalid="ignore"):
                take = hn >= z - slack
            best = np.where(take & (hn < best), hn, best)
    out = np.where(np.isfinite(best), best, np.clip(z, 0, None))
    return np.where(ok, out, np.nan)


# ----------------------------------------------------------------------------- fill rate


def occupied_volume(height: np.ndarray, cell: float, limit: float) -> float:
    """m³ under the height map, counting nothing above the height limit."""
    return float(np.minimum(np.asarray(height, dtype=np.float64), limit).clip(min=0).sum() * cell * cell)


def volume_fill(height: np.ndarray, cell: float, limit: float) -> float:
    """Occupied volume / (footprint area x height limit), 0..1."""
    return occupied_volume(height, cell, limit) / (height.size * cell * cell * limit)


def floor_fill(height: np.ndarray, threshold: float) -> float:
    """Fraction of the floor cells with something taller than `threshold` on them, 0..1."""
    return float((np.asarray(height) > threshold).mean())


# ----------------------------------------------------------------------------- ground truth


@dataclass(frozen=True)
class Box:
    """Axis-aligned-in-z box: centre (cx, cy) of the footprint, yaw about z (rad), size l x w
    (l along the box's own x), bottom z0 and top z1 — container frame, metres."""

    cx: float
    cy: float
    yaw: float
    l: float  # noqa: E741
    w: float
    z0: float
    z1: float

    @property
    def volume(self) -> float:
        return self.l * self.w * (self.z1 - self.z0)


def boxes_volume(boxes: list[Box], limit: float) -> float:
    """Exact volume of the boxes below the height limit (boxes must not intersect)."""
    return float(sum(b.l * b.w * max(0.0, min(b.z1, limit) - min(b.z0, limit)) for b in boxes))


def true_height_map(boxes: list[Box], length: float, width: float, cell: float, *, supersample: int = 10) -> np.ndarray:
    """Cell-mean of the true top-surface height (max z1 over the boxes above each point),
    by supersampling each cell supersample x supersample times."""
    ny, nx = grid_shape(length, width, cell)
    s = supersample
    xs = (np.arange(nx * s) + 0.5) * cell / s
    ys = (np.arange(ny * s) + 0.5) * cell / s
    xx, yy = np.meshgrid(xs, ys)
    h = np.zeros_like(xx)
    for b in boxes:
        c, sn = np.cos(b.yaw), np.sin(b.yaw)
        lx = (xx - b.cx) * c + (yy - b.cy) * sn
        ly = -(xx - b.cx) * sn + (yy - b.cy) * c
        inside = (np.abs(lx) <= b.l / 2) & (np.abs(ly) <= b.w / 2)
        h[inside] = np.maximum(h[inside], b.z1)
    return h.reshape(ny, s, nx, s).mean(axis=(1, 3)).astype(np.float32)


# ----------------------------------------------------------------------------- per-object size


def top_level(points: np.ndarray) -> float | None:
    """Height of the flat top of one segmented object from its container-frame points [N, 3]:
    the median of the highest 40 % (robust to a part of the region lying on a lower surface)."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    z = np.sort(p[np.isfinite(p).all(1), 2])
    if len(z) < 12:
        return None
    return float(np.median(z[int(len(z) * 0.6) :]))


def cells_rectangle(cells: np.ndarray, cell: float) -> dict | None:
    """Minimum-area rectangle around a set of floor cells (boolean [ny, nx]) that lie fully
    inside an object's top. The rectangle is fitted to the cell centres and grown by one cell:
    on each side the object's edge lies, on average, half a cell beyond the last full cell.
    Returns centre, size (l >= w), yaw of the long side in (-90, 90] degrees — as radians."""
    jj, ii = np.nonzero(cells)
    if len(jj) < 4:
        return None
    xy = np.stack([(ii + 0.5) * cell, (jj + 0.5) * cell], axis=1).astype(np.float32)
    (cx, cy), (a, b), angle = cv2.minAreaRect(xy)
    yaw = np.deg2rad(angle)
    if a < b:
        a, b, yaw = b, a, yaw + np.pi / 2
    yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2
    return {
        "cx": float(cx),
        "cy": float(cy),
        "l": float(a + cell),
        "w": float(b + cell),
        "yaw": float(yaw),
        "cells": int(len(jj)),
    }


def rectangle_corners(cx: float, cy: float, l: float, w: float, yaw: float) -> np.ndarray:  # noqa: E741
    """[4, 2] corners of a rotated rectangle, counter-clockwise in the x-y plane."""
    c, s = np.cos(yaw), np.sin(yaw)
    local = np.array([[-l / 2, -w / 2], [l / 2, -w / 2], [l / 2, w / 2], [-l / 2, w / 2]])
    return local @ np.array([[c, s], [-s, c]]) + np.array([cx, cy])
