"""Debug renders written to outputs/empty-room/ so results are looked at, not just produced."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import postprocess as pp
from PIL import Image

_COLORS = [(34, 211, 238), (248, 113, 113), (74, 222, 128), (251, 191, 36), (192, 132, 252), (251, 146, 60), (125, 211, 252), (244, 114, 182)]


def _save(img: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(path, quality=90)


def _tint(img: np.ndarray, mask: np.ndarray, color, alpha: float) -> None:
    img[mask] = (img[mask] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)


def detections(rgb: np.ndarray, boxes: np.ndarray, objs: np.ndarray, ids: list[str], path: Path) -> None:
    img = rgb.copy()
    for k, (b, o) in enumerate(zip(boxes, objs, strict=True)):
        c = _COLORS[k % len(_COLORS)]
        _tint(img, o, c, 0.45)
        x0, y0, x1, y1 = (int(v) for v in b)
        cv2.rectangle(img, (x0, y0), (x1, y1), c, 2)
        cv2.putText(img, ids[k], (x0 + 4, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(img, ids[k], (x0 + 4, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
    _save(img, path)


def masks(rgb: np.ndarray, objs: np.ndarray, shadows: np.ndarray, removal: np.ndarray, ids: list[str], path: Path) -> None:
    """Object = tinted, heuristic shadow = red, repaint region = white outline."""
    img = rgb.copy()
    for k in range(len(objs)):
        c = _COLORS[k % len(_COLORS)]
        _tint(img, objs[k], c, 0.4)
        _tint(img, shadows[k], (255, 0, 0), 0.6)
        cs, _ = cv2.findContours(removal[k].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cs, -1, (255, 255, 255), 1)
        ys, xs = np.nonzero(objs[k])
        cv2.putText(img, ids[k], (int(xs.mean()) - 30, int(ys.mean())), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(img, ids[k], (int(xs.mean()) - 30, int(ys.mean())), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    _save(img, path)


def subsets(rgb, empty, patches, behind, carries, ids: list[str], path: Path) -> None:
    """Mixed selections: two largest; everything but each of the two largest (minus what they carry)."""
    n = len(ids)
    order = list(range(n))
    picks = [set(order[:2]), *[set(order) - {i, *carries[i]} for i in order[:2]]]
    tiles = []
    for sel in picks:
        sel = sel | {c for i in sel for c in carries[i]}
        img = pp.compose(rgb, empty, patches, sel, order, behind, carries)
        plan = pp.composition_plan(sel, order, behind, carries)
        text = " ".join(f"{ids[i]}:{kind[0]}" for i, kind in plan)
        cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        tiles.append(img)
    _save(np.concatenate(tiles, axis=0), path)


def candidates(images: list[np.ndarray], captions: list[str], chosen: int, path: Path) -> None:
    """Diffusion candidates for one region, half size, the chosen one framed in green."""
    tiles = []
    for i, (img, cap) in enumerate(zip(images, captions, strict=True)):
        t = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
        cv2.putText(t, cap, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 4)
        cv2.putText(t, cap, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        if i == chosen:
            cv2.rectangle(t, (1, 1), (t.shape[1] - 2, t.shape[0] - 2), (0, 255, 0), 3)
        tiles.append(t)
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.concatenate(tiles[i : i + 2], axis=1) for i in range(0, len(tiles), 2)]
    _save(np.concatenate(rows, axis=0), path)
