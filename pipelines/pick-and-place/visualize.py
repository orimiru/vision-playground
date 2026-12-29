"""Review renders for outputs/pick-and-place/ (and the coloured depth picture that is published)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import perception
from PIL import Image, ImageDraw

_STOPS = np.array([[250, 235, 120], [240, 140, 60], [190, 60, 90], [100, 40, 130], [30, 20, 70]], dtype=np.float64)


def depth_image(depth: np.ndarray) -> Image.Image:
    """Colour a depth map: near = warm/bright, far = dark. Invalid pixels are black."""
    ok = np.isfinite(depth) & (depth > 0)
    lo, hi = np.percentile(depth[ok], [0.5, 99.5])
    s = np.clip((depth - lo) / max(hi - lo, 1e-9), 0, 1) * (len(_STOPS) - 1)
    i = np.minimum(s.astype(int), len(_STOPS) - 2)
    f = (s - i)[..., None]
    rgb = _STOPS[i] * (1 - f) + _STOPS[i + 1] * f
    rgb[~ok] = 0
    return Image.fromarray(rgb.astype(np.uint8))


def perception_overlay(rgb: np.ndarray, sim: dict, k: np.ndarray, cam: np.ndarray, scale: int = 2) -> Image.Image:
    """Camera image with every detection's top rectangle, class and grasp line drawn on it."""
    img = Image.fromarray(rgb).resize((rgb.shape[1] * scale, rgb.shape[0] * scale), Image.LANCZOS)
    d = ImageDraw.Draw(img)
    for det, grasp, cls in zip(sim["detections"], sim["grasps"], sim["classes"], strict=True):
        uv = perception.project(np.array(det["corners"]), k, cam) * scale
        d.polygon([tuple(p) for p in uv], outline=(255, 255, 255), width=3)
        top = det["center"][2] + det["size"][2] / 2
        c, s = np.cos(grasp["yaw"]), np.sin(grasp["yaw"])
        half = grasp["opening"] / 2 + 0.012
        ends = np.array(
            [[grasp["position"][0] + sg * c * half, grasp["position"][1] + sg * s * half, top] for sg in (-1, 1)]
        )
        e = perception.project(ends, k, cam) * scale
        d.line([tuple(e[0]), tuple(e[1])], fill=(0, 255, 160), width=4)
        for p in e:
            d.ellipse([p[0] - 6, p[1] - 6, p[0] + 6, p[1] + 6], fill=(0, 255, 160))
        label = (
            f"#{det['id']} {cls} {det['size'][0] * 1000:.0f}x{det['size'][1] * 1000:.0f}x{det['size'][2] * 1000:.0f} mm"
        )
        d.text(
            (uv[:, 0].min(), uv[:, 1].min() - 16), label, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0)
        )
    return img


def contact_sheet(frames: list[Path], count: int, cols: int = 4, size: tuple[int, int] = (480, 360)) -> Image.Image:
    pick = [frames[i] for i in np.linspace(0, len(frames) - 1, count).round().astype(int)] if frames else []
    rows = max(1, int(np.ceil(len(pick) / cols)))
    sheet = Image.new("RGB", (cols * size[0], rows * size[1]), (30, 30, 30))
    for n, f in enumerate(pick):
        sheet.paste(Image.open(f).convert("RGB").resize(size), ((n % cols) * size[0], (n // cols) * size[1]))
    return sheet
