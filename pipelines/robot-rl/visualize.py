"""Review renders for outputs/robot-rl/ (not published, except the fallback thumbnail): a plain
side-view drawing of the recorded episodes — arm as a polyline through its link frames, cube,
target — and the learning curve. No simulator and no GPU: positions come from recording.py."""

from __future__ import annotations

import numpy as np
import recording
from PIL import Image, ImageDraw

BG, GRID, ARM, CUBE, TARGET, OK, FAIL = (
    (11, 13, 16),
    (52, 58, 66),
    (225, 228, 232),
    (245, 158, 11),
    (125, 211, 252),
    (74, 222, 128),
    (248, 113, 113),
)
SPINE = ["fr3_link0", "fr3_link1", "fr3_link3", "fr3_link4", "fr3_link5", "fr3_link7", "fr3_hand"]


def episode_panel(
    chain: list[dict], q: np.ndarray, cube: np.ndarray, target: np.ndarray, ok: bool, size: int = 150
) -> Image.Image:
    """One moment of one episode seen from the robot's right side (x → right, z → up)."""
    img = Image.new("RGB", (size, size), BG)
    d = ImageDraw.Draw(img)
    scale = size / 1.15

    def px(p) -> tuple[float, float]:
        return (0.12 * size + (p[0] + 0.15) * scale, size * 0.9 - p[2] * scale)

    d.line([px([-0.15, 0, 0]), px([0.95, 0, 0])], fill=GRID, width=2)
    poses = recording.chain_poses(chain, q)
    pts = [px(poses[n][:3, 3]) for n in SPINE]
    hand = poses["fr3_hand"]
    pts.append(px(hand[:3, 3] + hand[:3, 2] * 0.1034))
    d.line(pts, fill=ARM, width=4, joint="curve")
    t = px(target)
    r = 0.05 * scale
    d.ellipse([t[0] - r, t[1] - r, t[0] + r, t[1] + r], outline=TARGET, width=2)
    c = px(cube[:3])
    h = 0.025 * scale
    d.rectangle([c[0] - h, c[1] - h, c[0] + h, c[1] + h], fill=CUBE)
    d.rectangle([0, 0, size - 1, size - 1], outline=OK if ok else FAIL, width=2)
    return img


def stage_sheet(
    chain: list[dict], q: np.ndarray, cube: np.ndarray, targets: np.ndarray, ok: np.ndarray, label: str
) -> Image.Image:
    """q [frames, episodes, 9], cube [frames, episodes, 7]: every episode at the end of the episode."""
    n = q.shape[1]
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    size = 150
    sheet = Image.new("RGB", (cols * size, rows * size + 24), BG)
    ImageDraw.Draw(sheet).text((6, 5), label, fill=(255, 255, 255))
    for e in range(n):
        panel = episode_panel(chain, q[-1, e], cube[-1, e], targets[e], bool(ok[e]), size)
        sheet.paste(panel, ((e % cols) * size, 24 + (e // cols) * size))
    return sheet


def time_strip(
    chain: list[dict], q: np.ndarray, cube: np.ndarray, target: np.ndarray, ok: bool, count: int = 8
) -> Image.Image:
    """q [frames, 9], cube [frames, 7]: one episode at `count` moments, left to right."""
    size = 150
    strip = Image.new("RGB", (count * size, size), BG)
    for k, f in enumerate(np.linspace(0, len(q) - 1, count).round().astype(int)):
        strip.paste(episode_panel(chain, q[f], cube[f], target, ok, size), (k * size, 0))
    return strip


def stack(images: list[Image.Image], labels: list[str] | None = None) -> Image.Image:
    pad = 22 if labels else 0
    w = max(i.width for i in images)
    out = Image.new("RGB", (w, sum(i.height + pad for i in images)), BG)
    y = 0
    for k, i in enumerate(images):
        if labels:
            ImageDraw.Draw(out).text((6, y + 5), labels[k], fill=(255, 255, 255))
        out.paste(i, (0, y + pad))
        y += i.height + pad
    return out


def curve_image(
    iterations: np.ndarray,
    success: np.ndarray,
    stages: list[int],
    size: tuple[int, int] = (640, 480),
    train: tuple[np.ndarray, np.ndarray] | None = None,
) -> Image.Image:
    """Success rate (0–1) against training iteration; replayable stages as dots. Optionally the
    training-time near-target rate as a thin line."""
    w, h = size
    img = Image.new("RGB", size, BG)
    d = ImageDraw.Draw(img)
    left, right, top, bottom = 0.1 * w, 0.95 * w, 0.1 * h, 0.85 * h
    x_max = float(max(iterations.max(), 1))

    def px(x: float, y: float) -> tuple[float, float]:
        return (left + (right - left) * x / x_max, bottom - (bottom - top) * y)

    for y in (0.0, 0.5, 1.0):
        d.line([px(0, y), px(x_max, y)], fill=GRID, width=1)
        d.text((4, px(0, y)[1] - 6), f"{int(y * 100)}%", fill=(154, 161, 171))
    d.text((left, bottom + 8), "0", fill=(154, 161, 171))
    d.text((right - 40, bottom + 8), f"{int(x_max)}", fill=(154, 161, 171))
    if train is not None:
        d.line([px(float(x), float(y)) for x, y in zip(*train, strict=True)], fill=(90, 110, 130), width=1)
    d.line(
        [px(float(x), float(y)) for x, y in zip(iterations, success, strict=True)],
        fill=OK,
        width=max(3, w // 160),
        joint="curve",
    )
    r = max(5, w // 90)
    for i in stages:
        c = px(float(iterations[i]), float(success[i]))
        d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=BG, outline=OK, width=3)
    return img
