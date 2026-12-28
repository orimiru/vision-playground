"""Review contact sheet (outputs/video-manual/<sample>-sheet.jpg): signal plot + keyframes + text."""

from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONTS = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def _font(size: int) -> ImageFont.ImageFont:
    for f in _FONTS:
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def _plot(doc: dict, signal: dict, width: int, height: int) -> Image.Image:
    im = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(im)
    dur = doc["duration"]
    pad = 30
    x = lambda t: pad + (width - 2 * pad) * t / dur  # noqa: E731
    change = np.asarray(signal["change"])
    top = max(float(change.max()), signal["threshold"]) * 1.1 or 1.0
    y = lambda v: height - 20 - (height - 40) * v / top  # noqa: E731
    motion = np.asarray(signal["motion"])
    if motion.max() > 0:
        pts = [(x(i * signal["dt"]), y(v / motion.max() * top * 0.6)) for i, v in enumerate(motion)]
        d.line(pts, fill=(200, 200, 200), width=1)
    d.line([(x(i * signal["dt"]), y(v)) for i, v in enumerate(change)], fill=(20, 120, 200), width=2)
    d.line([(pad, y(signal["threshold"])), (width - pad, y(signal["threshold"]))], fill=(230, 150, 0), width=1)
    for b in signal["boundaries"]:
        col = (150, 150, 150) if b["forced"] else (220, 40, 40)
        d.line([(x(b["time"]), 10), (x(b["time"]), height - 20)], fill=col, width=2)
    f = _font(12)
    for s in doc["steps"]:
        d.text((x((s["start"] + s["end"]) / 2) - 4, 0), str(s["index"]), fill="black", font=f)
        d.ellipse([x(s["keyframeTime"]) - 3, height - 18, x(s["keyframeTime"]) + 3, height - 12], fill=(0, 160, 80))
    for t in range(0, int(dur) + 1, 5):
        d.text((x(t) - 6, height - 12), str(t), fill=(90, 90, 90), font=_font(10))
    return im


def contact_sheet(doc: dict, signal: dict, keyframes: list[Image.Image], path: Path) -> None:
    """One row per step: keyframe, times, English and Japanese text. The plot shows the change
    signal (blue), motion energy (grey), threshold (orange), boundaries (red; grey = forced by
    the maximum step length) and keyframe positions (green dots)."""
    width, row_h, kf_w = 1200, 190, 300
    f, fb = _font(15), _font(17)
    sheet = Image.new("RGB", (width, 60 + 170 + row_h * len(doc["steps"])), "white")
    d = ImageDraw.Draw(sheet)
    d.text((12, 8), f"{doc['task']['en']}  /  {doc['task']['ja']}", fill="black", font=fb)
    d.text((12, 34), f"{doc['duration']:.1f} s, {doc['fps']} fps, {len(doc['steps'])} steps", fill=(90, 90, 90), font=f)
    sheet.paste(_plot(doc, signal, width, 160), (0, 60))
    for i, (s, kf) in enumerate(zip(doc["steps"], keyframes, strict=True)):
        y0 = 230 + i * row_h
        k = kf.copy()
        k.thumbnail((kf_w, row_h - 10))
        sheet.paste(k, (10, y0))
        lines = [
            f"{s['index']}.  {s['start']:.1f}–{s['end']:.1f} s  (keyframe {s['keyframeTime']:.2f} s)",
            f"EN  {s['title']['en']}",
            *textwrap.wrap(s["instruction"]["en"], 100),
            f"JA  {s['title']['ja']}",
            *textwrap.wrap(s["instruction"]["ja"], 52),
        ]
        for j, line in enumerate(lines[:8]):
            d.text((kf_w + 30, y0 + 4 + j * 22), line, fill="black", font=fb if line[:2] in ("EN", "JA") else f)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=88)
