"""Debug overlays for Paper to Excel → outputs/paper-to-excel/ (for humans; not published)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _font(font_path: Path | None, size: int):
    if font_path and font_path.is_file():
        return ImageFont.truetype(str(font_path), size)
    return ImageFont.load_default()


def photo_overlay(photo_bgr: np.ndarray, page_quad, cell_quads: list, gt_quad=None) -> Image.Image:
    """Detected page outline (green; ground truth in magenta) and every cell quad (cyan) on the photo."""
    img = photo_bgr.copy()
    if gt_quad is not None:
        cv2.polylines(img, [np.asarray(gt_quad, np.int32)], True, (255, 0, 255), 2, cv2.LINE_AA)
    cv2.polylines(img, [np.asarray(page_quad, np.int32)], True, (0, 220, 0), 3, cv2.LINE_AA)
    for i, p in enumerate(np.asarray(page_quad, np.int32)):
        cv2.circle(img, tuple(int(v) for v in p), 9, (0, 220, 0), -1)
        cv2.putText(
            img,
            "TL TR BR BL".split()[i],
            (int(p[0]) + 12, int(p[1]) + 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 220, 0),
            2,
        )
    for q in cell_quads:
        cv2.polylines(img, [np.round(np.asarray(q)).astype(np.int32)], True, (255, 200, 0), 1, cv2.LINE_AA)
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def table_overlay(
    rect_bgr: np.ndarray,
    cells: list[dict],
    texts: list[dict],
    wrong: set[tuple[int, int]],
    low_conf: float,
    font_path: Path | None,
) -> Image.Image:
    """Cell boxes with the recognised text on the rectified page.

    Box colour: green = matches ground truth, red = differs, orange outline = low confidence.
    """
    img = Image.fromarray(cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    f = _font(font_path, 15)
    for t in texts:
        x0, y0, x1, y1 = t["bbox"]
        d.rectangle([x0, y0, x1, y1], outline=(120, 120, 255, 255), width=1)
        d.text((x0, y1 + 1), f"{t['text']} {t['confidence']:.2f}", font=f, fill=(60, 60, 220, 255))
    for c in cells:
        x0, y0, x1, y1 = c["bbox"]
        bad = (c["row"], c["col"]) in wrong
        d.rectangle([x0, y0, x1, y1], outline=(230, 30, 30, 255) if bad else (0, 160, 60, 255), width=3 if bad else 2)
        if c["confidence"] is not None and c["confidence"] < low_conf:
            d.rectangle([x0 + 4, y0 + 4, x1 - 4, y1 - 4], outline=(255, 150, 0, 255), width=2)
        label = f"r{c['row']}c{c['col']}"
        if c["rowSpan"] > 1 or c["colSpan"] > 1:
            label += f" {c['rowSpan']}x{c['colSpan']}"
        d.text((x0 + 3, y0 + 1), label, font=_font(font_path, 11), fill=(0, 110, 200, 255))
        if c["text"]:
            conf = f" {c['confidence']:.2f}" if c["confidence"] is not None else ""
            d.text((x0 + 3, y1 - 19), c["text"] + conf, font=f, fill=(200, 0, 0, 255) if bad else (0, 110, 40, 255))
    return Image.alpha_composite(img, layer).convert("RGB")
