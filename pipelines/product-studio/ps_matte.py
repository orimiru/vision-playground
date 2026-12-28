"""Pure post-processing for Product Studio (numpy / OpenCV only — unit-tested without a GPU).

Conventions used throughout this module:

* images are float32 RGB in [0, 1], shape [H, W, 3]; alpha is float32 in [0, 1], shape [H, W]
* "straight" colour = the object's own colour F; "premultiplied" = F * alpha
* pixel coordinates have their origin top-left
"""

from __future__ import annotations

import cv2
import numpy as np

# --- alpha clean-up -----------------------------------------------------------------


def clean_alpha(alpha: np.ndarray, *, lo: float = 0.02, hi: float = 0.985, keep_frac: float = 0.02) -> np.ndarray:
    """Snap near-0/near-1 values and drop small detached islands.

    Components of (alpha > 0.5) smaller than `keep_frac` of the largest one are removed
    together with the soft fringe around them; everything attached to a kept component stays.
    """
    a = alpha.astype(np.float32).copy()
    a[a < lo] = 0
    a[a > hi] = 1
    solid = (a > 0.5).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    if n <= 1:
        return a
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.flatnonzero(areas >= keep_frac * areas.max()) + 1
    kept = np.isin(labels, keep).astype(np.uint8)
    # soft pixels survive only when they belong to a blob (alpha > 0) that touches a kept component
    n2, lab2 = cv2.connectedComponents((a > 0).astype(np.uint8), connectivity=8)
    ok = np.zeros(n2, bool)
    ok[np.unique(lab2[kept > 0])] = True
    ok[0] = False
    a[~ok[lab2]] = 0
    return a


def choke(alpha: np.ndarray, sigma: float) -> np.ndarray:
    """Pull the matte edge inwards by roughly `sigma` pixels and leave a soft ramp.

    A segmentation-style matte is nearly binary and its edge sits on pixels that the lens
    has already mixed with the old background. Blurring and remapping [0.5, 1] → [0, 1]
    drops that outermost mixed pixel and gives an antialiased edge; opaque areas more than
    ~2·sigma inside the object are unchanged.
    """
    if sigma <= 0:
        return alpha
    soft = cv2.GaussianBlur(alpha, (0, 0), sigma)
    return np.minimum(alpha, np.clip((soft - 0.5) * 2, 0, 1))


def alpha_bbox(alpha: np.ndarray, thresh: float = 0.02) -> tuple[int, int, int, int] | None:
    """Tight [x, y, width, height] of pixels with alpha > thresh, or None when empty."""
    ys, xs = np.nonzero(alpha > thresh)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    return x0, y0, x1 - x0 + 1, y1 - y0 + 1


def pad_bbox(bbox: tuple[int, int, int, int], pad: int, width: int, height: int) -> tuple[int, int, int, int]:
    x, y, w, h = bbox
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(width, x + w + pad), min(height, y + h + pad)
    return x0, y0, x1 - x0, y1 - y0


# --- straight / premultiplied alpha ------------------------------------------------------


def premultiply(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    return rgb * alpha[..., None]


def unpremultiply(premult: np.ndarray, alpha: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Recover straight colour; where alpha is ~0 the colour is undefined and returned as 0."""
    out = np.zeros_like(premult)
    m = alpha > eps
    out[m] = premult[m] / alpha[m][:, None]
    return np.clip(out, 0, 1)


def composite(fg: np.ndarray, alpha: np.ndarray, bg: np.ndarray | tuple[float, float, float]) -> np.ndarray:
    """Straight-alpha "over": fg * a + bg * (1 - a)."""
    bg = np.broadcast_to(np.asarray(bg, np.float32), fg.shape)
    a = alpha[..., None]
    return fg * a + bg * (1 - a)


def resize_rgba(fg: np.ndarray, alpha: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Area-resample a straight-alpha cut-out to (width, height).

    Resampling must happen on premultiplied colour: averaging straight colours lets the
    (arbitrary) colour of fully transparent pixels bleed into the edge.
    """
    pm = cv2.resize(premultiply(fg, alpha), size, interpolation=cv2.INTER_AREA)
    a = np.clip(cv2.resize(alpha, size, interpolation=cv2.INTER_AREA), 0, 1)
    return unpremultiply(pm, a), a


# --- edge colour decontamination ---------------------------------------------------------


def _blur(x: np.ndarray, r: int) -> np.ndarray:
    return cv2.blur(x, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def _blur_fusion_step(
    image: np.ndarray, fg: np.ndarray, bg: np.ndarray, alpha: np.ndarray, r: int
) -> tuple[np.ndarray, np.ndarray]:
    a = alpha[..., None]
    blurred_a = _blur(alpha, r)[..., None]
    blurred_f = _blur(fg * a, r) / (blurred_a + 1e-5)
    blurred_b = _blur(bg * (1 - a), r) / ((1 - blurred_a) + 1e-5)
    f = blurred_f + a * (image - a * blurred_f - (1 - a) * blurred_b)
    return np.clip(f, 0, 1), blurred_b


def estimate_foreground(image: np.ndarray, alpha: np.ndarray, *, radius: int | None = None, fine: int = 6) -> np.ndarray:
    """Foreground colour F with I ≈ a·F + (1 − a)·B, by two passes of "Blur Fusion".

    Method: Forte & Pitié, "Approximate Fast Foreground Colour Estimation", ICIP 2021.
    A smooth F and B are estimated as alpha-weighted local means, then F is corrected so
    that the compositing equation holds at every pixel. First a large neighbourhood
    (default 4.5 % of the long side), then a small one to sharpen the estimate.
    """
    if radius is None:
        radius = max(8, round(0.045 * max(alpha.shape)))
    f, b = _blur_fusion_step(image, image, image, alpha, radius)
    f, _ = _blur_fusion_step(image, f, b, alpha, fine)
    return f


def decontaminate(image: np.ndarray, alpha: np.ndarray, *, opaque: float = 0.985) -> np.ndarray:
    """Cut-out colour: the photo's own pixels wherever the matte is opaque, the estimated
    foreground colour only on semi-transparent edge pixels (so no old background shows through).
    """
    f = estimate_foreground(image, alpha)
    solid = alpha >= opaque
    f[solid] = image[solid]
    return f


# --- geometry handed to the browser ------------------------------------------------------


def contact_line(alpha: np.ndarray, n: int = 48, thresh: float = 0.5) -> list[float | None]:
    """Lowest opaque point per column band, as a fraction of the cut-out height.

    The width is split into `n` equal bands; each value is (lowest row with alpha > thresh
    + 1) / height for that band — i.e. 1.0 means the object reaches the bottom edge — or None
    when the band holds no object.
    """
    h, w = alpha.shape
    solid = alpha > thresh
    any_col = solid.any(axis=0)
    lowest = h - np.argmax(solid[::-1], axis=0)  # row index + 1 of the lowest opaque pixel
    out: list[float | None] = []
    edges = np.linspace(0, w, n + 1).round().astype(int)
    for i in range(n):
        sl = slice(edges[i], max(edges[i] + 1, edges[i + 1]))
        if not any_col[sl].any():
            out.append(None)
        else:
            out.append(round(float(lowest[sl][any_col[sl]].max()) / h, 4))
    return out


def footprint(line: list[float | None], tol: float = 0.035) -> tuple[float, float] | None:
    """[left, right] (fractions of the width) of the bands that touch the ground, i.e. whose
    lowest point lies within `tol` (fraction of the height) of the overall lowest point."""
    vals = [v for v in line if v is not None]
    if not vals:
        return None
    ground = max(vals)
    idx = [i for i, v in enumerate(line) if v is not None and v >= ground - tol]
    n = len(line)
    return round(idx[0] / n, 4), round((idx[-1] + 1) / n, 4)


def convex_hull(alpha: np.ndarray, thresh: float = 0.5, max_points: int = 40) -> list[list[float]]:
    """Convex hull of the object as [[x, y], ...] in fractions of the cut-out width/height."""
    h, w = alpha.shape
    ys, xs = np.nonzero(alpha > thresh)
    if len(xs) < 3:
        return []
    # pixel (x, y) covers [x, x+1] × [y, y+1]; use both corners so the hull encloses the pixels
    pts = np.concatenate([np.stack([xs, ys], 1), np.stack([xs + 1, ys + 1], 1), np.stack([xs + 1, ys], 1), np.stack([xs, ys + 1], 1)])
    hull = cv2.convexHull(pts.astype(np.int32)).reshape(-1, 2).astype(np.float32)
    eps = 0.0
    while len(hull) > max_points:
        eps += 0.5
        hull = cv2.approxPolyDP(hull.reshape(-1, 1, 2), eps, True).reshape(-1, 2)
    return [[round(float(x) / w, 4), round(float(y) / h, 4)] for x, y in hull]


# --- debug rendering -----------------------------------------------------------------


def checkerboard(width: int, height: int, cell: int = 16) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width]
    c = ((xx // cell + yy // cell) % 2).astype(np.float32)
    return np.repeat((0.55 + 0.3 * c)[..., None], 3, axis=2)
