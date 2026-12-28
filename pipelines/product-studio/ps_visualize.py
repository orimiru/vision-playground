"""Debug renders for Product Studio → outputs/product-studio/ (never published).

Mattes have to be looked at: composites on black, white and a checkerboard, plus 100 %
crops along the edge on dark and light backgrounds.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import ps_matte as pm
from PIL import Image, ImageDraw


def _u8(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def _fit(img: np.ndarray, height: int) -> np.ndarray:
    im = Image.fromarray(_u8(img))
    w = max(1, round(im.width * height / im.height))
    return np.asarray(im.resize((w, height), Image.LANCZOS), np.float32) / 255


def _hstack(tiles: list[np.ndarray], gap: int = 6) -> np.ndarray:
    h = max(t.shape[0] for t in tiles)
    out = []
    for t in tiles:
        if t.shape[0] < h:
            t = np.concatenate([t, np.full((h - t.shape[0], t.shape[1], 3), 0.5, np.float32)])
        out += [t, np.full((h, gap, 3), 0.5, np.float32)]
    return np.concatenate(out[:-1], axis=1)


def _vstack(rows: list[np.ndarray], gap: int = 6) -> np.ndarray:
    w = max(r.shape[1] for r in rows)
    out = []
    for r in rows:
        if r.shape[1] < w:
            r = np.concatenate([r, np.full((r.shape[0], w - r.shape[1], 3), 0.5, np.float32)], axis=1)
        out += [r, np.full((gap, w, 3), 0.5, np.float32)]
    return np.concatenate(out[:-1], axis=0)


def edge_crop_centres(alpha: np.ndarray, n: int = 4, size: int = 200) -> list[tuple[int, int]]:
    """Top-left corners of `n` crops spread along the matte edge (most semi-transparent first)."""
    h, w = alpha.shape
    soft = ((alpha > 0.05) & (alpha < 0.95)).astype(np.float32)
    ys, xs = np.nonzero(soft)
    if len(xs) == 0:
        return [(max(0, w // 2 - size // 2), max(0, h // 2 - size // 2))]
    cx, cy = xs.mean(), ys.mean()
    ang = np.arctan2(ys - cy, xs - cx)
    picks = []
    for i in range(n):
        lo = -np.pi + 2 * np.pi * i / n
        m = (ang >= lo) & (ang < lo + 2 * np.pi / n)
        if not m.any():
            continue
        # the edge pixel in this sector with the most soft pixels around it
        cand = np.flatnonzero(m)[:: max(1, int(m.sum()) // 60)]
        best = max(
            cand,
            key=lambda j: soft[max(0, ys[j] - size // 2) : ys[j] + size // 2, max(0, xs[j] - size // 2) : xs[j] + size // 2].sum(),
        )
        x0 = int(np.clip(xs[best] - size // 2, 0, max(0, w - size)))
        y0 = int(np.clip(ys[best] - size // 2, 0, max(0, h - size)))
        picks.append((x0, y0))
    return picks


def _edge_rows(fg: np.ndarray, alpha: np.ndarray, image: np.ndarray | None, size: int = 200) -> np.ndarray:
    tiles = []
    for x0, y0 in edge_crop_centres(alpha, size=size):
        sl = (slice(y0, y0 + size), slice(x0, x0 + size))
        col = [pm.composite(fg[sl], alpha[sl], (0.03, 0.03, 0.03)), pm.composite(fg[sl], alpha[sl], (1.0, 1.0, 1.0))]
        if image is not None:
            col.insert(0, image[sl])
            col.append(pm.composite(image[sl], alpha[sl], (1.0, 1.0, 1.0)))  # without decontamination
        tiles.append(_vstack(col, gap=2))
    return _hstack(tiles)


def review_sheet(image: np.ndarray, raw_alpha: np.ndarray, res: dict, path: Path) -> None:
    """Row 1: photo, raw matte, composites on black / white / checkerboard (fit to 420 px high).
    Row 2: 100 % edge crops at working resolution — photo, on black, on white, and on white
    WITHOUT decontamination (the halo that the foreground estimation removes)."""
    fg, alpha = res["fg_full"], res["alpha_full"]
    h, w = alpha.shape
    row1 = _hstack(
        [
            _fit(image, 420),
            _fit(np.repeat(raw_alpha[..., None], 3, 2), 420),
            _fit(pm.composite(fg, alpha, (0.0, 0.0, 0.0)), 420),
            _fit(pm.composite(fg, alpha, (1.0, 1.0, 1.0)), 420),
            _fit(pm.composite(fg, alpha, pm.checkerboard(w, h, 32)), 420),
        ]
    )
    sheet = _vstack([row1, _edge_rows(fg, alpha, image)])
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_u8(sheet)).save(path, quality=90)


def compare_sheet(image: np.ndarray, results: dict[str, dict], path: Path) -> None:
    """Same edge crops for every candidate model (rows), on black and on white."""
    first = next(iter(results.values()))
    crops = edge_crop_centres(first["alpha_full"], size=220)
    rows = []
    for key, res in results.items():
        tiles = []
        for x0, y0 in crops:
            sl = (slice(y0, y0 + 220), slice(x0, x0 + 220))
            tiles.append(pm.composite(res["fg_full"][sl], res["alpha_full"][sl], (0.03, 0.03, 0.03)))
            tiles.append(pm.composite(res["fg_full"][sl], res["alpha_full"][sl], (1.0, 1.0, 1.0)))
        row = Image.fromarray(_u8(_hstack(tiles, gap=3)))
        ImageDraw.Draw(row).text((4, 4), key, fill=(255, 60, 60))
        rows.append(np.asarray(row, np.float32) / 255)
    whole = _hstack([_fit(pm.composite(r["fg_full"], r["alpha_full"], (1.0, 1.0, 1.0)), 360) for r in results.values()])
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_u8(_vstack([whole, *rows]))).save(path, quality=90)


def published_check(webp: Path, res: dict, path: Path) -> None:
    """Decode the published WebP again and composite it: what visitors actually get."""
    rgba = np.asarray(Image.open(webp).convert("RGBA"), np.float32) / 255
    fg, alpha = rgba[..., :3], rgba[..., 3]
    h, w = alpha.shape
    whole = _hstack(
        [
            _fit(pm.composite(fg, alpha, (0.0, 0.0, 0.0)), 420),
            _fit(pm.composite(fg, alpha, (1.0, 1.0, 1.0)), 420),
            _fit(pm.composite(fg, alpha, pm.checkerboard(w, h, 24)), 420),
        ]
    )
    sheet = _vstack([whole, _edge_rows(fg, alpha, None, size=min(200, h, w))])
    Image.fromarray(_u8(sheet)).save(path, quality=90)
    err = float(np.abs(alpha - res["alpha"]).max())
    print(f"    published WebP alpha: max abs error vs. matte {err:.3f}")
