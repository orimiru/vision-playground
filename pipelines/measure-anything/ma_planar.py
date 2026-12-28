"""Mode A: camera calibration, ArUco detection and the image -> plane homography."""

from __future__ import annotations

from pathlib import Path

import cv2
import ma_geometry as g
import numpy as np
from ma_render import ARUCO_DICT

TOP_VIEW_MAX_PX = 1024


def calibrate(paths: list[Path], cols: int, rows: int, square: float) -> dict:
    """Estimate K and (k1, k2, p1, p2) from chessboard photos (Zhang's method, OpenCV)."""
    obj = np.zeros((cols * rows, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    obj_pts, img_pts, size = [], [], None
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-3)
    for p in paths:
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        size = gray.shape[::-1]
        ok, corners = cv2.findChessboardCorners(
            gray, (cols, rows), flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        if not ok:
            continue
        img_pts.append(cv2.cornerSubPix(gray, corners, (7, 7), (-1, -1), crit))
        obj_pts.append(obj)
    if len(img_pts) < 6:
        raise RuntimeError(f"chessboard found in only {len(img_pts)} of {len(paths)} calibration photos")
    rms, k, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None, flags=cv2.CALIB_FIX_K3)
    return {"rms": float(rms), "K": k, "dist": dist.ravel(), "views": len(img_pts), "size": size}


def detect_markers(gray: np.ndarray) -> dict[int, np.ndarray]:
    """ArUco corners per id, (4, 2) float, order: top-left, top-right, bottom-right,
    bottom-left of the printed marker. OpenCV pixel convention."""
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 5
    params.cornerRefinementMaxIterations = 50
    params.cornerRefinementMinAccuracy = 0.01
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(ARUCO_DICT), params)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2).astype(np.float64) for i, c in zip(ids.ravel(), corners, strict=True)}


def marker_plane_corners(layout: dict[int, tuple[float, float]], size: float) -> dict[int, np.ndarray]:
    """Known print layout -> plane coordinates (mm, sheet frame: origin top-left of the sheet,
    x right, y down) of each marker's four corners, same order as `detect_markers`."""
    sq = np.array([[0, 0], [size, 0], [size, size], [0, size]], dtype=np.float64)
    return {i: sq + np.asarray(tl, dtype=np.float64) for i, tl in layout.items()}


def plane_homography(
    detected: dict[int, np.ndarray], plane: dict[int, np.ndarray], ids: list[int] | None = None
) -> tuple[np.ndarray, list[int]]:
    """Least-squares homography image px -> plane mm from all (or the given) detected markers."""
    use = [i for i in sorted(detected) if i in plane and (ids is None or i in ids)]
    if not use:
        raise RuntimeError("no known ArUco marker detected")
    src = np.concatenate([detected[i] for i in use])
    dst = np.concatenate([plane[i] for i in use])
    h, _ = cv2.findHomography(src, dst, 0)
    if h is None:
        raise RuntimeError("homography estimation failed")
    return h / h[2, 2], use


def mm_per_px(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Largest plane distance (mm) covered by a one-pixel step at each image point:
    the top singular value of the Jacobian of the homography."""
    pts = np.asarray(pts, dtype=np.float64)
    q = np.c_[pts, np.ones(len(pts))] @ h.T
    w = q[:, 2]
    X, Y = q[:, 0] / w, q[:, 1] / w  # noqa: N806
    j = np.empty((len(pts), 2, 2))
    j[:, 0, 0] = (h[0, 0] - X * h[2, 0]) / w
    j[:, 0, 1] = (h[0, 1] - X * h[2, 1]) / w
    j[:, 1, 0] = (h[1, 0] - Y * h[2, 0]) / w
    j[:, 1, 1] = (h[1, 1] - Y * h[2, 1]) / w
    fro = (j**2).sum(axis=(1, 2))
    det = j[:, 0, 0] * j[:, 1, 1] - j[:, 0, 1] * j[:, 1, 0]
    s = np.sqrt((fro + np.sqrt(np.maximum(fro**2 - 4 * det**2, 0))) / 2)  # top singular value of a 2x2
    return np.where(w * np.sign(h[2, 2]) > 0, s, np.inf)  # behind the horizon -> invalid


def _round(a, nd: int = 2) -> list:
    return np.round(np.asarray(a, dtype=np.float64), nd).tolist()


def measure_reference(h: np.ndarray, kind: str, pts) -> float:
    m = g.apply_homography(h, pts)
    return g.polygon_area(m) if kind == "area" else g.polyline_length(m)


def solve_planar(
    photo_bgr: np.ndarray,
    gt: dict,
    cal: dict,
    publish_width: int,
    max_mm_per_px: float,
    marker_ids: list[int] | None = None,
) -> dict:
    """Everything Mode A computes, as plain arrays (also used by the tests and the docs).

    Published-image coordinates are continuous (see geometry.py). Only `photo_bgr` and the
    calibration are used to estimate the homography; `gt` supplies the print layout of the
    reference sheet, the known lengths to evaluate against, and the outline of a bounded plane.
    """
    k, dist = cal["K"], cal["dist"]
    und = cv2.undistort(photo_bgr, k, dist, None, k)
    detected = detect_markers(cv2.cvtColor(und, cv2.COLOR_BGR2GRAY))
    size_mm = float(gt["aruco"]["markerSizeMm"])
    layout = marker_plane_corners({int(i): tuple(v) for i, v in gt["aruco"]["sheetLayoutMm"].items()}, size_mm)
    h_cv, used = plane_homography(detected, layout, marker_ids)
    scale = publish_width / und.shape[1]
    pw, ph = publish_width, int(round(und.shape[0] * scale))
    h_pub = g.homography_cv_to_continuous(h_cv, scale)
    h_pub = h_pub / np.abs(h_pub).max()

    def to_pub(px_cv: np.ndarray) -> np.ndarray:
        return (np.asarray(px_cv, dtype=np.float64) + 0.5) * scale

    cam = gt["camera"]
    rvec = cv2.Rodrigues(np.array(cam["R"]))[0]
    crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 60, 1e-10)

    def world_to_pub(world_xy) -> np.ndarray:
        """Where a ground-truth plane point appears in the published image: true camera
        projection, then the same (estimated) undistortion the photo went through."""
        w = np.c_[np.asarray(world_xy, dtype=np.float64), np.zeros(len(world_xy))]
        px, _ = cv2.projectPoints(
            w.reshape(-1, 1, 3), rvec, np.array(cam["t"]), np.array(cam["K"]), np.array(cam["dist"])
        )
        return to_pub(cv2.undistortPoints(px, k, dist, None, None, k, crit).reshape(-1, 2))

    references = []
    for r in gt["references"]:
        pts = world_to_pub(r["world"])
        measured = measure_reference(h_pub, r["kind"], pts)
        references.append(
            {
                "id": r["id"],
                "kind": r["kind"],
                "label": r["label"],
                "points": _round(pts),
                "trueValue": r["true"],
                "measuredValue": round(measured, 2),
                "errorPct": round(100 * (measured - r["true"]) / r["true"], 3),
            }
        )

    # Validity: inside the photographed (undistorted) area, on the reference plane, and where
    # one published pixel covers at most `max_mm_per_px` on the plane.
    cols, rows = np.meshgrid(np.arange(pw) + 0.5, np.arange(ph) + 0.5)
    res = mm_per_px(h_pub, np.c_[cols.ravel(), rows.ravel()]).reshape(ph, pw)
    covered = cv2.undistort(np.full(photo_bgr.shape[:2], 255, np.uint8), k, dist, None, k)
    mask = (res <= max_mm_per_px) & (cv2.resize(covered, (pw, ph), interpolation=cv2.INTER_AREA) == 255)
    if gt.get("planeExtentMm"):
        x0, y0, x1, y1 = gt["planeExtentMm"]
        outline = world_to_pub([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        on_plane = np.zeros((ph, pw), np.uint8)
        cv2.fillPoly(on_plane, [np.rint(outline - 0.5).astype(np.int32)], 255)
        mask &= cv2.erode(on_plane, np.ones((7, 7), np.uint8)) > 0  # stay 3 px inside the edge
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    polygon = cv2.approxPolyDP(contour, 1.5, True).reshape(-1, 2).astype(np.float64) + 0.5

    published = cv2.resize(und, (pw, ph), interpolation=cv2.INTER_AREA)

    # Rectified top view (plane mm -> pixels), covering the valid region.
    plane_pts = g.apply_homography(h_pub, polygon)
    lo, hi = plane_pts.min(axis=0), plane_pts.max(axis=0)
    ppm = TOP_VIEW_MAX_PX / float((hi - lo).max())
    tw, th = int(np.ceil((hi[0] - lo[0]) * ppm)), int(np.ceil((hi[1] - lo[1]) * ppm))
    shift = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1.0]])  # OpenCV px -> continuous
    to_top = np.array([[ppm, 0, -lo[0] * ppm], [0, ppm, -lo[1] * ppm], [0, 0, 1.0]])
    m_cv = np.linalg.inv(shift) @ to_top @ h_pub @ shift
    top = cv2.warpPerspective(published, m_cv, (tw, th), flags=cv2.INTER_LINEAR)
    poly_mask = np.zeros((ph, pw), np.uint8)
    cv2.fillPoly(poly_mask, [np.rint(polygon - 0.5).astype(np.int32)], 255)
    top_mask = cv2.warpPerspective(poly_mask, m_cv, (tw, th), flags=cv2.INTER_NEAREST)
    top[top_mask == 0] = (top[top_mask == 0] * 0.25).astype(np.uint8)

    return {
        "published": published,
        "top": top,
        "h": h_pub,
        "markers": {i: to_pub(detected[i]) for i in used},
        "markerSizeMm": size_mm,
        "polygon": polygon,
        "references": references,
        "topView": {"pxPerMm": ppm, "originMm": lo.tolist(), "width": tw, "height": th},
        "size": (pw, ph),
    }
