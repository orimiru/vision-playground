"""Classical registration: SIFT keypoints → ratio-test matching → RANSAC homography."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from cd_geometry import corner_to_index, index_to_corner, valid_mask


@dataclass
class Registration:
    h_after_to_before: np.ndarray  # corner convention, row-major 3x3
    pts_after: np.ndarray  # (N, 2) matched keypoints, corner convention
    pts_before: np.ndarray
    inlier: np.ndarray  # (N,) bool
    n_kp_before: int
    n_kp_after: int


def register_sift(
    before_bgr: np.ndarray, after_bgr: np.ndarray, *, ratio: float = 0.75, ransac_px: float = 3.0
) -> Registration:
    sift = cv2.SIFT_create(nfeatures=8000)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))  # evens out exposure differences
    gb = clahe.apply(cv2.cvtColor(before_bgr, cv2.COLOR_BGR2GRAY))
    ga = clahe.apply(cv2.cvtColor(after_bgr, cv2.COLOR_BGR2GRAY))
    kb, db = sift.detectAndCompute(gb, None)
    ka, da = sift.detectAndCompute(ga, None)
    if db is None or da is None or len(kb) < 4 or len(ka) < 4:
        raise RuntimeError("not enough keypoints to register the pair")
    bf = cv2.BFMatcher(cv2.NORM_L2)
    fwd = [m for m, n in bf.knnMatch(da, db, k=2) if m.distance < ratio * n.distance]
    back = {m.queryIdx: m.trainIdx for m, n in bf.knnMatch(db, da, k=2) if m.distance < ratio * n.distance}
    good = [m for m in fwd if back.get(m.trainIdx) == m.queryIdx]  # mutual matches only
    if len(good) < 8:
        raise RuntimeError(f"only {len(good)} mutual matches — cannot register")
    pa = np.float64([ka[m.queryIdx].pt for m in good])
    pb = np.float64([kb[m.trainIdx].pt for m in good])
    h_idx, mask = cv2.findHomography(pa, pb, cv2.USAC_MAGSAC, ransac_px, maxIters=10000, confidence=0.9999)
    if h_idx is None:
        raise RuntimeError("homography estimation failed")
    return Registration(index_to_corner(h_idx), pa + 0.5, pb + 0.5, mask.ravel().astype(bool), len(kb), len(ka))


def warp_to_before(
    after_bgr: np.ndarray, h_corner: np.ndarray, before_wh: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """After photo resampled into the before frame, and the mask of pixels it covers."""
    h, w = after_bgr.shape[:2]
    warped = cv2.warpPerspective(
        after_bgr, corner_to_index(h_corner), before_wh, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )
    return warped, valid_mask(h_corner, (w, h), before_wh, margin=2.0)
