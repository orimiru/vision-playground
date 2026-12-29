"""Pure scoring, calibration and metric functions for anomaly-inspect (no torch, no GPU).

Vocabulary: a *distance map* is [gh, gw] float — for every image patch, the cosine distance
to its nearest neighbour among the patches of good training products. Larger = less like
anything seen in a good product.
"""

from __future__ import annotations

import numpy as np


def image_score(dist_map: np.ndarray, top_frac: float = 0.01) -> float:
    """Image-level anomaly score: mean of the highest `top_frac` of patch distances (≥ 1 patch)."""
    flat = np.sort(np.asarray(dist_map, dtype=np.float64).ravel())
    k = max(1, round(flat.size * top_frac))
    return float(flat[-k:].mean())


def calibrate_threshold(good_scores: np.ndarray, n_sigma: float = 3.0) -> float:
    """Decision threshold from good products only: mean + n_sigma · standard deviation."""
    s = np.asarray(good_scores, dtype=np.float64)
    if s.size < 2:
        raise ValueError("need at least two calibration scores")
    return float(s.mean() + n_sigma * s.std(ddof=1))


def to_display(raw: np.ndarray | float, threshold_raw: float, at: float = 50.0) -> np.ndarray:
    """Linear rescale so that the calibrated threshold reads `at` on the page."""
    return np.asarray(raw, dtype=np.float64) / threshold_raw * at


def quantize_maps(display_maps: np.ndarray) -> np.ndarray:
    """uint8 = round(2 · display value), clipped — so the default threshold (50) is level 100."""
    return np.clip(np.rint(np.asarray(display_maps, dtype=np.float64) * 2.0), 0, 255).astype(np.uint8)


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve via the rank-sum statistic; ties count half."""
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels).ravel().astype(bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC needs both classes")
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    # average ranks for ties
    boundaries = np.flatnonzero(np.diff(sorted_scores)) + 1
    starts = np.concatenate([[0], boundaries])
    ends = np.concatenate([boundaries, [scores.size]])
    avg = (starts + ends + 1) / 2.0  # 1-based mean rank of each tie group
    ranks = np.empty(scores.size, dtype=np.float64)
    ranks[order] = np.repeat(avg, ends - starts)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def confusion(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, int]:
    """Counts at `score >= threshold → flagged`. labels: True = really defective."""
    flagged = np.asarray(scores) >= threshold
    labels = np.asarray(labels).astype(bool)
    return {
        "caught": int((flagged & labels).sum()),
        "missed": int((~flagged & labels).sum()),
        "falseAlarm": int((flagged & ~labels).sum()),
        "passed": int((~flagged & ~labels).sum()),
    }


def best_balanced_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, int]:
    """Threshold with the fewest total errors on this set (an oracle — needs the answers).

    Reported only as a reference next to the calibrated threshold. Returns (threshold, errors).
    """
    scores = np.asarray(scores, dtype=np.float64)
    cands = np.unique(scores)
    best_t, best_e = float(cands[0]), scores.size + 1
    for t in cands:
        c = confusion(scores, labels, float(t))
        e = c["missed"] + c["falseAlarm"]
        if e < best_e:
            best_t, best_e = float(t), e
    return best_t, best_e


def pick_spread(scores: np.ndarray, n: int) -> list[int]:
    """Indices of `n` items evenly spaced by score rank, always including lowest and highest.

    Used to choose which test images to publish: the hardest and the easiest of each class
    are always in, the rest sample the whole range — not a hand-picked best-of.
    """
    order = np.argsort(np.asarray(scores), kind="stable")
    if n >= order.size:
        return [int(i) for i in order]
    if n == 1:
        return [int(order[-1])]
    pos = np.rint(np.linspace(0, order.size - 1, n)).astype(int)
    return [int(order[p]) for p in pos]


def holdout_split(n: int, every: int = 10) -> tuple[list[int], list[int]]:
    """Deterministic split of n sorted training images: every `every`-th is held out for calibration."""
    hold = [i for i in range(n) if i % every == every - 1]
    keep = [i for i in range(n) if i % every != every - 1]
    return keep, hold


def gaussian_kernel1d(sigma: float) -> np.ndarray:
    r = max(1, int(np.ceil(3 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-(x**2) / (2 * sigma**2))
    return k / k.sum()


def smooth(m: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur with edge replication."""
    if sigma <= 0:
        return np.asarray(m, dtype=np.float64)
    k = gaussian_kernel1d(sigma)
    r = len(k) // 2
    a = np.pad(np.asarray(m, dtype=np.float64), r, mode="edge")
    a = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 0, a)
    return np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 1, a)


def resize_bilinear(m: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Bilinear resize with pixel centres at +0.5 (same convention as the browser canvas)."""
    m = np.asarray(m, dtype=np.float64)
    h, w = m.shape
    ys = np.clip((np.arange(out_h) + 0.5) * h / out_h - 0.5, 0, h - 1)
    xs = np.clip((np.arange(out_w) + 0.5) * w / out_w - 0.5, 0, w - 1)
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    fy, fx = (ys - y0)[:, None], (xs - x0)[None, :]
    top = m[y0][:, x0] * (1 - fx) + m[y0][:, x1] * fx
    bot = m[y1][:, x0] * (1 - fx) + m[y1][:, x1] * fx
    return top * (1 - fy) + bot * fy


def pixel_maps(dist_maps: np.ndarray, out_h: int, out_w: int, sigma: float) -> np.ndarray:
    """Upsample every patch map to [out_h, out_w] and blur — the maps used for pixel metrics."""
    return np.stack([smooth(resize_bilinear(m, out_h, out_w), sigma) for m in dist_maps]).astype(np.float32)


def parse_defect_types(label: str) -> list[str]:
    """'missing,dirt' → ['missing', 'dirt']; 'normal' → []."""
    return [] if label.strip() == "normal" else [p.strip() for p in label.split(",") if p.strip()]
