"""Depth image -> fill rate, using only what an installed system would have: the depth image
of the loaded container from each camera, one depth image per camera of the same container
empty, the camera intrinsics, a few reference points marked once in each image, and the
container's nominal size.
Ground truth is never read here."""

from __future__ import annotations

import lr_geometry as g
import numpy as np

# Cameras whose depth goes into the fill rate: B and C, above the container. Camera A looks
# from the side so that people can read the picture; at its distance and angle the depth noise
# is too large to tell box tops from box sides reliably (it lowered the estimate by 2-3 points
# in tests), so its depth is used for the picture overlay and for picking boxes only.
MEASURE_CAMERAS = (1, 2)

PARAMS = {
    "planeThreshold": 0.10,  # RANSAC inlier distance for the empty floor (m), about 3 sigma of the depth noise
    "roiShrink": 0.12,  # the plane fit ignores this share of the footprint along each edge
    "flyingRelJump": 0.02,
    "normalRadius": 2,  # same-surface averaging window (2r+1 px) before estimating surface normals
    "minUpNormal": 0.7,  # keep points on surfaces within ~45 deg of horizontal (drop box sides, walls)
    "minCoverage": 0.3,  # a cell is "seen" when the points of one camera cover this share of it
    "floorNoise": 0.05,  # heights below this are floor (m)
    "maxHeightFactor": 1.2,  # heights are clamped to this multiple of the load limit
}


def calibrate(empty_mm: np.ndarray, k: g.Intrinsics, references: list[dict], length: float, width: float) -> dict:
    """Camera pose in the container frame.

    1. PnP on the reference points the installer marked in this camera's image.
    2. Levelling with the depth camera itself: the empty capture's floor points (inside the
       footprint, within 25 cm of the PnP floor, flying pixels dropped) give the floor plane by RANSAC; the pose is
       corrected so that this plane is exactly z = 0.
    3. In-plane refinement: with the floor fixed, the reference rays are intersected with the
       planes at their known heights and the pose is rotated about z / shifted in x, y to fit.
    """
    obj = np.array([ref["point"] for ref in references])
    img = np.array([ref["pixel"] for ref in references])
    r, t, rms_px = g.pose_from_references(obj, img, k)
    z = empty_mm.astype(np.float64) / 1000.0
    pts = g.to_container(g.backproject(z, k), r, t)
    m = PARAMS["roiShrink"]
    floor = (z > 0) & (np.abs(pts[..., 2]) < 0.25) & ~g.flying_pixel_mask(z, rel_jump=PARAMS["flyingRelJump"])
    floor &= (pts[..., 0] > m * length) & (pts[..., 0] < (1 - m) * length)
    floor &= (pts[..., 1] > m * width) & (pts[..., 1] < (1 - m) * width)
    sel = pts[floor]
    if len(sel) > 20000:
        sel = sel[np.random.default_rng(0).choice(len(sel), 20000, replace=False)]
    n, d, inl = g.fit_plane_ransac(sel, threshold=PARAMS["planeThreshold"])
    r2, t2 = g.level_to_plane(r, t, n, d)
    r2, t2, ref_rms = g.refine_in_plane(r2, t2, obj, img, k)
    resid = sel[inl] @ (n if n[2] > 0 else -n) + (d if n[2] > 0 else -d)
    return {
        "R": r2,
        "t": t2,
        "references": len(obj),
        "reprojectionRmsPx": rms_px,
        "referenceRmsMm": ref_rms * 1000,
        "floorPoints": int(len(sel)),
        "planeInlierFraction": float(inl.mean()),
        "planeRmsMm": float(np.sqrt(np.mean(resid**2)) * 1000),
        "levelTiltDeg": float(np.degrees(np.arccos(min(1.0, abs(n[2]) / np.linalg.norm(n))))),
        "levelOffsetMm": float(abs(d) * 1000),
    }


def _points(depth_mm: np.ndarray, k: g.Intrinsics, cal: dict) -> tuple[np.ndarray, np.ndarray]:
    z = depth_mm.astype(np.float64) / 1000.0
    valid = (z > 0) & ~g.flying_pixel_mask(z, rel_jump=PARAMS["flyingRelJump"])
    return g.to_container(g.backproject(z, k), cal["R"], cal["t"]), valid


def estimate(
    depths_mm: list[np.ndarray],
    empties_mm: list[np.ndarray],
    ks: list[g.Intrinsics],
    cals: list[dict],
    length: float,
    width: float,
    limit: float,
    cell: float,
) -> dict:
    """Height map of the load from one or more calibrated depth cameras: per camera, drop
    flying pixels, pixels that still show the empty container's walls and pixels on steep
    surfaces (box sides), move the rest into the container frame and take the area-weighted
    mean height per floor cell; per cell keep the camera that saw most of it; fill what no
    camera saw."""
    points, valids, maps, covs, areas = [], [], [], [], []
    for depth_mm, empty_mm, k, cal in zip(depths_mm, empties_mm, ks, cals, strict=True):
        pts, valid = _points(depth_mm, k, cal)
        empty_pts, _ = _points(empty_mm, k, cal)
        fixture = g.fixture_pixels(
            depth_mm / 1000.0, empty_mm / 1000.0, empty_pts[..., 2], floor_noise=PARAMS["floorNoise"]
        )
        valid &= ~fixture  # thin bars in front of the load must not disturb the normals either
        flat = g.upward_normal(pts, valid, depth_mm / 1000.0, radius=PARAMS["normalRadius"]) > PARAMS["minUpNormal"]
        use = valid & flat
        area = g.horizontal_area(depth_mm / 1000.0, k, cal["R"][2])
        hm, cov = g.height_map(pts[use], area[use], length, width, cell)
        maps.append(hm)
        covs.append(cov)
        points.append(pts)
        valids.append(use)
        areas.append(area)
    raw = g.merge_cameras(maps, covs, PARAMS["minCoverage"])
    cams_xy = [(float(cal["t"][0]), float(cal["t"][1])) for cal in cals]
    filled, seen = g.fill_unseen(raw, cell, cams_xy)
    height = g.clean_height(filled, floor_noise=PARAMS["floorNoise"], max_height=limit * PARAMS["maxHeightFactor"])
    return {
        "height": height,
        "raw": raw,
        "seen": seen,
        "area": areas,
        "coverage": np.max(np.stack(covs), axis=0),
        "points": points,
        "valid": valids,
        "volumeFill": g.volume_fill(height, cell, limit),
    }
