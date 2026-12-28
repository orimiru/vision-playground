"""Debug overlays written to outputs/change-detection/ — the outputs must be looked at."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

KIND_BGR = {"added": (80, 220, 80), "removed": (80, 80, 250), "moved": (30, 200, 250), "changed": (240, 120, 240)}


def _save(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 85])


def matches(
    path: Path,
    before: np.ndarray,
    after: np.ndarray,
    pts_after: np.ndarray,
    pts_before: np.ndarray,
    inlier: np.ndarray,
    n: int = 200,
) -> None:
    canvas = np.concatenate([before, after], axis=1)
    off = before.shape[1]
    idx = np.random.default_rng(0).permutation(len(inlier))[:n]
    for i in idx:
        col = (90, 230, 90) if inlier[i] else (60, 60, 240)
        a = (int(pts_before[i][0]), int(pts_before[i][1]))
        b = (int(pts_after[i][0]) + off, int(pts_after[i][1]))
        cv2.line(canvas, a, b, col, 1, cv2.LINE_AA)
    _save(path, canvas)


def blend(path: Path, before: np.ndarray, aligned: np.ndarray, valid: np.ndarray) -> None:
    """Left: 50/50 blend (ghosting = misregistration). Right: checkerboard of the two."""
    mix = cv2.addWeighted(before, 0.5, aligned, 0.5, 0)
    mix[~valid] = before[~valid] // 3
    yy, xx = np.mgrid[0 : before.shape[0], 0 : before.shape[1]]
    chk = ((yy // 64 + xx // 64) % 2 == 0)[..., None]
    board = np.where(chk, before, aligned)
    _save(path, np.concatenate([mix, board], axis=1))


def heat(path: Path, before: np.ndarray, map_u8: np.ndarray) -> None:
    big = cv2.resize(map_u8, (before.shape[1], before.shape[0]), interpolation=cv2.INTER_LINEAR)
    colour = cv2.applyColorMap(big, cv2.COLORMAP_INFERNO)
    a = (np.clip(big.astype(np.float32) / 90.0, 0, 1) * 0.85)[..., None]
    _save(path, (before * (1 - a) + colour * a).astype(np.uint8))


def regions(path: Path, base: np.ndarray, regs: list[dict], truth: list[dict]) -> None:
    out = base.copy()
    for t in truth:
        for p in t["parts"]:
            x, y, w, h = (int(v) for v in p["bbox"])
            cv2.rectangle(out, (x, y), (x + w, y + h), (255, 255, 255), 1, cv2.LINE_AA)
    for r in regs:
        x, y, w, h = (int(v) for v in r["bbox"])
        col = KIND_BGR[r["kind"]]
        cv2.rectangle(out, (x, y), (x + w, y + h), col, 2, cv2.LINE_AA)
        cv2.putText(
            out,
            f"{r['id']}:{r['kind']} {r['score']:.2f}",
            (x, max(12, y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            col,
            1,
            cv2.LINE_AA,
        )
    _save(path, out)
