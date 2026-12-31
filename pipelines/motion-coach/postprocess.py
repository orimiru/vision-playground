"""Pure post-processing for Motion Coach pose tracks (no model, no GPU, unit-tested).

Conventions: keypoints are COCO-17 order, pixel coordinates with the origin top-left,
arrays shaped [T, 17, 3] = (x, y, score). Boxes are (x0, y0, x1, y1).
"""

from __future__ import annotations

import numpy as np

COCO_KEYPOINTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
]  # fmt: skip
FACE = [0, 1, 2, 3, 4]
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 5, 6, 11, 12

# Published track: int16, x and y in 1/COORD_SCALE px, score in 1/SCORE_SCALE.
COORD_SCALE = 8
SCORE_SCALE = 1000


def pick_person(boxes: np.ndarray, scores: np.ndarray, previous: np.ndarray | None) -> int | None:
    """Index of the person to follow in one frame: the one overlapping the previous box
    most, else the largest confident detection. None when nobody was detected."""
    if len(boxes) == 0:
        return None
    area = np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)
    if previous is not None:
        ious = np.array([iou(b, previous) for b in boxes])
        if ious.max() >= 0.3:
            return int(ious.argmax())
    return int((area * scores).argmax())


def iou(a: np.ndarray, b: np.ndarray) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def expand_box(box: np.ndarray, width: int, height: int, margin: float = 0.12) -> np.ndarray:
    """Grow a box by `margin` of its size on every side, clipped to the frame."""
    w, h = box[2] - box[0], box[3] - box[1]
    out = np.array([box[0] - w * margin, box[1] - h * margin, box[2] + w * margin, box[3] + h * margin], dtype=np.float64)
    out[[0, 2]] = np.clip(out[[0, 2]], 0, width)
    out[[1, 3]] = np.clip(out[[1, 3]], 0, height)
    return out


def fill_missing_boxes(boxes: list[np.ndarray | None]) -> np.ndarray:
    """Replace frames without a detection by the nearest frame that has one."""
    known = [i for i, b in enumerate(boxes) if b is not None]
    if not known:
        raise ValueError("no person detected in any frame")
    out = np.zeros((len(boxes), 4), dtype=np.float64)
    for i in range(len(boxes)):
        j = min(known, key=lambda k: abs(k - i))
        out[i] = boxes[j]
    return out


def smooth_track(kpts: np.ndarray, kernel: tuple[float, ...] = (1, 2, 3, 2, 1), min_score: float = 0.3) -> np.ndarray:
    """Light temporal smoothing of x/y, weighted by score so that an uncertain frame does
    not drag its neighbours. Scores are left untouched. The ends use the taps available."""
    t = kpts.shape[0]
    half = len(kernel) // 2
    out = kpts.astype(np.float64).copy()
    w = np.where(kpts[..., 2] >= min_score, kpts[..., 2], 0.0)
    for i in range(t):
        lo, hi = max(0, i - half), min(t, i + half + 1)
        k = np.asarray(kernel[lo - i + half : hi - i + half], dtype=np.float64)[:, None]
        ww = w[lo:hi] * k  # [n, 17]
        total = ww.sum(axis=0)
        ok = total > 1e-9
        num = (kpts[lo:hi, :, :2] * ww[..., None]).sum(axis=0)
        out[i, ok, :2] = num[ok] / total[ok, None]
    return out


def face_circles(kpts: np.ndarray, min_score: float = 0.3, pad: float = 1.45, smooth: int = 7) -> np.ndarray:
    """Per-frame (cx, cy, r) of a disc that covers the face, from the head keypoints.

    Centre: mean of the confident face points. Radius: the farthest face point from that
    centre, but never less than a fraction of the torso length (a head seen from the side
    has its points bunched together). Frames without a confident face point reuse the
    nearest frame that has one; r = 0 only if no frame has any.
    """
    t = kpts.shape[0]
    out = np.zeros((t, 3), dtype=np.float64)
    valid = np.zeros(t, dtype=bool)
    for i in range(t):
        f = kpts[i, FACE]
        ok = f[:, 2] >= min_score
        if not ok.any():
            continue
        c = f[ok, :2].mean(axis=0)
        r = float(np.linalg.norm(f[ok, :2] - c, axis=1).max())
        body = kpts[i, [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]]
        if (body[:, 2] >= min_score).all():
            torso = float(np.linalg.norm(body[:2, :2].mean(axis=0) - body[2:, :2].mean(axis=0)))
            shoulders = float(np.linalg.norm(body[0, :2] - body[1, :2]))
            r = max(r, 0.2 * torso, 0.3 * shoulders)
        out[i] = (c[0], c[1], r * pad)
        valid[i] = True
    if not valid.any():
        return out
    known = np.flatnonzero(valid)
    for i in np.flatnonzero(~valid):
        out[i] = out[known[np.abs(known - i).argmin()]]
    # Centre: moving average. Radius: moving maximum, so the disc never undershoots.
    half = smooth // 2
    sm = out.copy()
    for i in range(t):
        lo, hi = max(0, i - half), min(t, i + half + 1)
        sm[i, :2] = out[lo:hi, :2].mean(axis=0)
        sm[i, 2] = out[lo:hi, 2].max()
    return sm


def clothing_boxes(kpts: np.ndarray, boxes: np.ndarray, min_score: float = 0.3) -> np.ndarray:
    """Per-frame rectangle (x0, y0, x1, y1) covering shirt and shorts: the person box
    horizontally, shoulders to knees vertically (with a margin). Falls back to the whole
    person box when those joints are not confidently seen."""
    out = boxes.astype(np.float64).copy()
    for i in range(kpts.shape[0]):
        sh, kn = kpts[i, [5, 6]], kpts[i, [13, 14]]
        height = out[i, 3] - out[i, 1]
        if (sh[:, 2] >= min_score).any():
            out[i, 1] = max(out[i, 1], sh[sh[:, 2] >= min_score, 1].min() - 0.08 * height)
        if (kn[:, 2] >= min_score).any():
            out[i, 3] = min(out[i, 3], kn[kn[:, 2] >= min_score, 1].max() + 0.03 * height)
    return out


def quantize(kpts: np.ndarray) -> np.ndarray:
    """[T, 17, 3] float → int16 (x, y in 1/8 px; score in 1/1000)."""
    q = np.empty(kpts.shape, dtype=np.int16)
    q[..., :2] = np.clip(np.rint(kpts[..., :2] * COORD_SCALE), -32768, 32767)
    q[..., 2] = np.clip(np.rint(kpts[..., 2] * SCORE_SCALE), 0, SCORE_SCALE)
    return q


def angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Interior angle at b in degrees (2-D), nan when degenerate. Used for the review sheet."""
    u, v = a - b, c - b
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-9 or nv < 1e-9:
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / (nu * nv), -1, 1))))
