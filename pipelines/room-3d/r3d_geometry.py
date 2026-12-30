"""Room 3D — pure numpy geometry (no GPU, no torch): unit-tested in tests/test_room_3d.py.

Conventions
- TUM RGB-D world frame: metres, z up (motion-capture frame). A pose is camera-to-world of
  the colour camera's optical frame (x right, y down, z forward — OpenCV).
- Viewer frame: metres, right-handed, y up (three.js): viewer = (x, z, -y) of the TUM
  world, then shifted so the floor estimate is y = 0 and the scene is centred in x/z.
- Quaternions are (x, y, z, w) in files and in the manifest; gsplat uses (w, x, y, z).
"""

from __future__ import annotations

import numpy as np

# TUM world (z up) -> viewer (y up): x' = x, y' = z, z' = -y. Proper rotation (det +1).
WORLD_TO_VIEWER = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
# OpenCV camera (x right, y down, z forward) -> three.js camera (x right, y up, z backward)
CV_TO_GL = np.diag([1.0, -1.0, -1.0])


# ------------------------------------------------------------------ TUM text formats
def read_index(text: str) -> list[tuple[float, str]]:
    """rgb.txt / depth.txt: '<timestamp> <relative path>' lines, '#' comments."""
    rows = []
    for line in text.splitlines():
        if line.strip() and not line.startswith("#"):
            ts, rel = line.split()[:2]
            rows.append((float(ts), rel))
    return rows


def read_trajectory(text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """groundtruth.txt: 'timestamp tx ty tz qx qy qz qw' -> (times [M], positions [M,3], quats xyzw [M,4])."""
    rows = [[float(v) for v in line.split()] for line in text.splitlines() if line.strip() and not line.startswith("#")]
    a = np.asarray(rows, dtype=np.float64).reshape(-1, 8)
    order = np.argsort(a[:, 0])
    a = a[order]
    q = a[:, 4:8] / np.linalg.norm(a[:, 4:8], axis=1, keepdims=True)
    return a[:, 0], a[:, 1:4], q


def associate(times_a: np.ndarray, times_b: np.ndarray, max_dt: float) -> list[tuple[int, int]]:
    """For each a, the nearest b within max_dt seconds (b sorted ascending). Unmatched a are dropped."""
    out = []
    j = np.searchsorted(times_b, times_a)
    for i, k in enumerate(j):
        cands = [c for c in (k - 1, k) if 0 <= c < len(times_b)]
        if not cands:
            continue
        best = min(cands, key=lambda c: abs(times_b[c] - times_a[i]))
        if abs(times_b[best] - times_a[i]) <= max_dt:
            out.append((i, int(best)))
    return out


# ------------------------------------------------------------------ rotations and poses
def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """Unit quaternion (x, y, z, w) -> 3x3 rotation matrix."""
    x, y, z, w = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_to_quat(m: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix -> unit quaternion (x, y, z, w) with w >= 0."""
    m = np.asarray(m, dtype=np.float64)
    k = np.array(
        [
            [m[0, 0] - m[1, 1] - m[2, 2], m[1, 0] + m[0, 1], m[2, 0] + m[0, 2], m[2, 1] - m[1, 2]],
            [m[1, 0] + m[0, 1], m[1, 1] - m[0, 0] - m[2, 2], m[2, 1] + m[1, 2], m[0, 2] - m[2, 0]],
            [m[2, 0] + m[0, 2], m[2, 1] + m[1, 2], m[2, 2] - m[0, 0] - m[1, 1], m[1, 0] - m[0, 1]],
            [m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], m[0, 0] + m[1, 1] + m[2, 2]],
        ]
    ) / 3.0
    vals, vecs = np.linalg.eigh(k)
    q = vecs[:, np.argmax(vals)]
    return q if q[3] >= 0 else -q


def slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    q0, q1 = np.asarray(q0, dtype=np.float64), np.asarray(q1, dtype=np.float64)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
    else:
        th = np.arccos(d)
        q = (np.sin((1 - t) * th) * q0 + np.sin(t * th) * q1) / np.sin(th)
    return q / np.linalg.norm(q)


def interpolate_pose(times: np.ndarray, positions: np.ndarray, quats: np.ndarray, t: float, max_gap: float = 0.05):
    """Pose at time t from a sampled trajectory (linear position, slerp rotation).

    Returns (position [3], quat xyzw [4]) or None when t is outside the trajectory or the
    two neighbouring samples are more than max_gap seconds apart (tracking drop-out).
    """
    k = int(np.searchsorted(times, t))
    if k <= 0 or k >= len(times):
        return None
    t0, t1 = times[k - 1], times[k]
    if t1 - t0 > max_gap:
        return None
    u = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
    return (1 - u) * positions[k - 1] + u * positions[k], slerp(quats[k - 1], quats[k], u)


def pose_matrix(position: np.ndarray, quat: np.ndarray) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = quat_to_matrix(quat)
    m[:3, 3] = position
    return m


# ------------------------------------------------------------------ keyframes
def select_keyframes(sharpness: np.ndarray, count: int) -> list[int]:
    """Split the sequence into `count` equal windows and keep the sharpest frame of each."""
    n = len(sharpness)
    count = max(1, min(count, n))
    edges = np.linspace(0, n, count + 1).round().astype(int)
    return [int(a + np.argmax(sharpness[a:b])) for a, b in zip(edges[:-1], edges[1:], strict=True) if b > a]


def kept_frames(n: int, drop_ranges: list[list[int]] | None) -> list[int]:
    """Indices 0..n-1 without the inclusive [first, last] ranges in drop_ranges."""
    drop = set()
    for first, last in drop_ranges or []:
        drop.update(range(first, last + 1))
    return [i for i in range(n) if i not in drop]


def in_cylinders(points: np.ndarray, cylinders: list[list[float]] | None) -> np.ndarray:
    """[N] bool: point lies in one of the vertical cylinders (x, y, radius), any height (world frame, z up)."""
    hit = np.zeros(len(points), dtype=bool)
    for x, y, r in cylinders or []:
        hit |= (points[:, 0] - x) ** 2 + (points[:, 1] - y) ** 2 <= r * r
    return hit


def split_train_test(n: int, every: int) -> tuple[list[int], list[int]]:
    """Hold out every `every`-th frame (offset every//2) for evaluation."""
    test = [i for i in range(n) if every > 0 and i % every == every // 2]
    held = set(test)
    return [i for i in range(n) if i not in held], test


def path_length(positions: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(np.asarray(positions), axis=0), axis=1).sum())


# ------------------------------------------------------------------ depth -> points
def backproject(depth_m: np.ndarray, k: tuple[float, float, float, float], c2w: np.ndarray, stride: int = 1):
    """Metric depth image -> world points. Returns (points [P,3], pixel index arrays (v, u)).

    k = (fx, fy, cx, cy) in OpenCV pixel-centre convention. depth 0 = no measurement.
    """
    fx, fy, cx, cy = k
    v, u = np.mgrid[0 : depth_m.shape[0] : stride, 0 : depth_m.shape[1] : stride]
    z = depth_m[v, u]
    ok = z > 0
    v, u, z = v[ok], u[ok], z[ok]
    cam = np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z], axis=1)
    return cam @ c2w[:3, :3].T + c2w[:3, 3], (v, u)


def voxel_downsample(points: np.ndarray, colors: np.ndarray, voxel: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average points and colours per voxel. Returns (points, colors, observation count per voxel)."""
    keys = np.floor(points / voxel).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    p = np.zeros((len(counts), 3))
    c = np.zeros((len(counts), 3))
    np.add.at(p, inv, points)
    np.add.at(c, inv, colors)
    return p / counts[:, None], c / counts[:, None], counts


def floor_height(z: np.ndarray, bin_m: float = 0.02) -> float:
    """Height of the floor: the most populated height bin in the lowest part of the scene."""
    lo, hi = np.percentile(z, [0.5, 35])
    hist, edges = np.histogram(z[(z >= lo) & (z <= hi)], bins=max(1, int(np.ceil((hi - lo) / bin_m))))
    i = int(np.argmax(hist))
    return float((edges[i] + edges[i + 1]) / 2)


# ------------------------------------------------------------------ well-observed region
def frame_voxels(points: np.ndarray, voxel: float) -> np.ndarray:
    """Distinct voxel indices [K,3] (int64) touched by one frame's points."""
    return np.unique(np.floor(points / voxel).astype(np.int64), axis=0)


def support_grid(per_frame_voxels: list[np.ndarray], min_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Dense occupancy of voxels seen by at least `min_frames` frames. Returns (bool grid, index of cell [0,0,0])."""
    keys = np.concatenate(per_frame_voxels)
    uniq, counts = np.unique(keys, axis=0, return_counts=True)
    kept = uniq[counts >= min_frames]
    if len(kept) == 0:
        return np.zeros((1, 1, 1), dtype=bool), np.zeros(3, dtype=np.int64)
    origin = kept.min(axis=0) - 4  # margin so that dilation never touches the border
    grid = np.zeros(tuple(kept.max(axis=0) - origin + 5), dtype=bool)
    grid[tuple((kept - origin).T)] = True
    return grid, origin


def largest_component(grid: np.ndarray) -> np.ndarray:
    """Keep the largest 26-connected blob of an occupancy grid."""
    from scipy import ndimage

    labels, n = ndimage.label(grid, structure=np.ones((3, 3, 3), dtype=bool))
    if n <= 1:
        return grid
    sizes = np.bincount(labels.ravel())[1:]
    return labels == (1 + int(np.argmax(sizes)))


def dilate(grid: np.ndarray, cells: int) -> np.ndarray:
    from scipy import ndimage

    return ndimage.binary_dilation(grid, structure=np.ones((3, 3, 3), dtype=bool), iterations=cells) if cells > 0 else grid


def grid_lookup(grid: np.ndarray, origin: np.ndarray, points: np.ndarray, voxel: float) -> np.ndarray:
    """True for points that fall in an occupied cell (points outside the grid are False)."""
    idx = np.floor(points / voxel).astype(np.int64) - origin
    inside = np.all((idx >= 0) & (idx < np.asarray(grid.shape)), axis=1)
    out = np.zeros(len(points), dtype=bool)
    out[inside] = grid[tuple(idx[inside].T)]
    return out


# ------------------------------------------------------------------ viewer frame
def viewer_transform(offset_world: np.ndarray) -> np.ndarray:
    """4x4 that maps TUM world points to the viewer frame: R (z-up -> y-up) after subtracting offset."""
    m = np.eye(4)
    m[:3, :3] = WORLD_TO_VIEWER
    m[:3, 3] = -WORLD_TO_VIEWER @ np.asarray(offset_world, dtype=np.float64)
    return m


def camera_to_viewer(c2w_cv: np.ndarray, world_to_viewer: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OpenCV camera-to-world pose -> (position, quaternion xyzw) of a three.js camera in the viewer frame."""
    m = world_to_viewer @ c2w_cv
    return m[:3, 3].copy(), matrix_to_quat(m[:3, :3] @ CV_TO_GL)


def rotate_gaussians(quats_wxyz: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Apply a world rotation to Gaussian orientations. In/out: unit quaternions (w, x, y, z) [N,4]."""
    r = matrix_to_quat(rotation)  # xyzw
    rw, rv = r[3], r[:3]
    w, v = quats_wxyz[:, 0:1], quats_wxyz[:, 1:4]
    out_w = rw * w - (v @ rv)[:, None]
    out_v = rw * v + w * rv + np.cross(np.broadcast_to(rv, v.shape), v)
    out = np.concatenate([out_w, out_v], axis=1)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


# ------------------------------------------------------------------ splat export
def quantize_splats(
    means: np.ndarray,  # [N,3] metres, viewer frame
    log_scales: np.ndarray,  # [N,3] natural log of the standard deviations in metres
    quats_wxyz: np.ndarray,  # [N,4]
    colors: np.ndarray,  # [N,3] 0..1 in the colour space of the photos (sRGB)
    opacities: np.ndarray,  # [N] 0..1
) -> tuple[dict[str, np.ndarray], dict]:
    """Pack Gaussians into 17 bytes each. Returns (arrays, meta needed to decode them)."""
    lo, hi = means.min(axis=0), means.max(axis=0)
    span = np.maximum(hi - lo, 1e-9)
    s_lo, s_hi = float(log_scales.min()), float(log_scales.max())
    s_span = max(s_hi - s_lo, 1e-9)
    q = quats_wxyz / np.linalg.norm(quats_wxyz, axis=1, keepdims=True)
    q = np.where(q[:, :1] < 0, -q, q)
    arrays = {
        "positions": np.round((means - lo) / span * 65535).astype(np.uint16),
        "scales": np.round((log_scales - s_lo) / s_span * 255).astype(np.uint8),
        "rotations": np.round(q * 127.5 + 127.5).clip(0, 255).astype(np.uint8),
        "colors": np.round(np.concatenate([colors, opacities[:, None]], axis=1).clip(0, 1) * 255).astype(np.uint8),
    }
    meta = {
        "boundsMin": [float(v) for v in lo],
        "boundsMax": [float(v) for v in hi],
        "logScaleMin": s_lo,
        "logScaleMax": s_hi,
    }
    return arrays, meta


def dequantize_splats(arrays: dict[str, np.ndarray], meta: dict):
    """Inverse of quantize_splats (what the browser does): means, log scales, quats wxyz, rgba 0..1."""
    lo, hi = np.asarray(meta["boundsMin"]), np.asarray(meta["boundsMax"])
    means = arrays["positions"].astype(np.float64) / 65535 * (hi - lo) + lo
    log_scales = arrays["scales"].astype(np.float64) / 255 * (meta["logScaleMax"] - meta["logScaleMin"]) + meta["logScaleMin"]
    q = (arrays["rotations"].astype(np.float64) - 127.5) / 127.5
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return means, log_scales, q, arrays["colors"].astype(np.float64) / 255


def importance_order(opacities: np.ndarray, log_scales: np.ndarray) -> np.ndarray:
    """Indices sorted by how much a Gaussian contributes (opacity x area of its two largest axes), largest first."""
    s = np.sort(log_scales, axis=1)
    return np.argsort(-(np.log(np.maximum(opacities, 1e-6)) + s[:, 1] + s[:, 2]), kind="stable")


# ------------------------------------------------------------------ metrics
def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """PSNR in dB for images in 0..1."""
    mse = float(np.mean((np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) ** 2))
    return float("inf") if mse == 0 else float(10 * np.log10(1.0 / mse))


def extent_on_floor(points_viewer: np.ndarray, lo_pct: float = 1.0, hi_pct: float = 99.0) -> tuple[float, float, float]:
    """Robust size of the reconstructed area in the viewer frame: (width x, depth z, height y) in metres."""
    lo = np.percentile(points_viewer, lo_pct, axis=0)
    hi = np.percentile(points_viewer, hi_pct, axis=0)
    d = hi - lo
    return float(d[0]), float(d[2]), float(d[1])
