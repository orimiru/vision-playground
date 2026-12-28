"""Pure post-processing for Count Anything (no torch) — unit-tested in tests/test_count_anything.py."""

from __future__ import annotations

import cv2
import numpy as np


def filter_masks(masks: np.ndarray, scores: np.ndarray, *, min_area_frac: float, max_area_frac: float) -> np.ndarray:
    """Indices of masks whose area is within [min, max] fraction of the image, best score first."""
    area = masks.reshape(len(masks), -1).sum(1) / masks[0].size
    keep = np.flatnonzero((area >= min_area_frac) & (area <= max_area_frac))
    return keep[np.argsort(-scores[keep], kind="stable")]


def dedupe_masks(masks: np.ndarray, order: np.ndarray, *, iou_thresh: float) -> list[int]:
    """Greedy NMS on mask IoU. `order` is best-first; near-duplicates of a kept mask are dropped."""
    flat = masks.reshape(len(masks), -1)
    kept: list[int] = []
    for i in order:
        a = flat[i]
        dup = False
        for j in kept:
            inter = np.logical_and(a, flat[j]).sum()
            if inter and inter / (a.sum() + flat[j].sum() - inter) > iou_thresh:
                dup = True
                break
        if not dup:
            kept.append(int(i))
    return kept


def overlap_pairs(masks: np.ndarray, *, min_containment: float) -> list[list[int]]:
    """Pairs [i, j] (i < j) where one mask covers >= min_containment of the other.

    The browser uses these to avoid counting an object together with its own part or
    with a group that contains it.
    """
    flat = masks.reshape(len(masks), -1).astype(np.float32)
    inter = flat @ flat.T
    area = np.diag(inter)
    cont = inter / np.minimum(area[:, None], area[None, :]).clip(min=1)
    ii, jj = np.nonzero(np.triu(cont >= min_containment, k=1))
    return [[int(i), int(j)] for i, j in zip(ii, jj, strict=True)]


def mask_to_polygons(mask: np.ndarray, *, epsilon: float = 1.0, min_points: int = 3) -> list[list[float]]:
    """Outer contours as flat [x0, y0, x1, y1, ...] in pixel coordinates (origin top-left).

    Holes are dropped (acceptable for display and hit-testing). Coordinates refer to pixel
    corners/edges as returned by OpenCV contour tracing on the binary mask.
    """
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in contours:
        c = cv2.approxPolyDP(c, epsilon, True)
        if len(c) >= min_points and cv2.contourArea(c) >= 4:
            polys.append([float(v) for v in c.reshape(-1)])
    return polys


def bbox_of(mask: np.ndarray) -> list[int]:
    """[x, y, w, h] in pixels."""
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]


def masked_average_pool(feat: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Average patch features under each mask, then L2-normalise.

    feat:  [gh, gw, C] patch features.
    masks: [N, H, W] boolean masks at image resolution.
    Each mask is area-resampled to the patch grid, so a patch half-covered by the object
    contributes with weight 0.5 — small objects still get a meaningful vector.
    """
    gh, gw, c = feat.shape
    out = np.zeros((len(masks), c), dtype=np.float32)
    f = feat.reshape(-1, c).astype(np.float32)
    for i, m in enumerate(masks):
        w = cv2.resize(m.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA).reshape(-1)
        if w.sum() <= 0:
            continue
        v = (w[:, None] * f).sum(0) / w.sum()
        out[i] = v / max(float(np.linalg.norm(v)), 1e-12)
    return out


def center_and_normalize(vectors: np.ndarray) -> np.ndarray:
    """Subtract the mean candidate vector of the image, then L2-normalise each row.

    Raw pooled DINOv2 features of regions from one photo share a large common component
    (scene, lighting), so every pair looks ~0.5+ similar. Removing the per-image mean makes
    cosine similarity contrast objects *within* the image, which is what counting needs.
    """
    v = vectors - vectors.mean(0, keepdims=True)
    return v / np.linalg.norm(v, axis=1, keepdims=True).clip(min=1e-12)
