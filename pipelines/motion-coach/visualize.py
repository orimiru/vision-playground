"""Review renders for Motion Coach: skeleton overlays to look at before publishing."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

BONES = [(5, 6), (11, 12), (5, 11), (6, 12), (5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16)]
LEFT, RIGHT, CENTER = (238, 211, 34), (36, 191, 251), (242, 244, 244)  # BGR


def draw_pose(frame_rgb: np.ndarray, kpts: np.ndarray, min_score: float = 0.3) -> np.ndarray:
    img = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    t = max(2, round(min(img.shape[:2]) / 160))
    for a, b in BONES:
        if kpts[a, 2] < min_score or kpts[b, 2] < min_score:
            continue
        color = CENTER if {a, b} <= {5, 6, 11, 12} else LEFT if a % 2 == 1 else RIGHT
        cv2.line(img, tuple(int(v) for v in kpts[a, :2]), tuple(int(v) for v in kpts[b, :2]), color, t, cv2.LINE_AA)
    for i in range(5, 17):
        color = LEFT if i % 2 == 1 else RIGHT
        c = tuple(int(v) for v in kpts[i, :2])
        cv2.circle(img, c, t + 2, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(img, c, t, color if kpts[i, 2] >= min_score else (90, 90, 90), -1, cv2.LINE_AA)
    return img


def contact_sheet(frames: list[np.ndarray], kpts: np.ndarray, dest: Path, n: int = 12, cols: int = 4, cell_w: int = 480) -> None:
    """n evenly spaced frames with the skeleton, labelled with the frame index."""
    idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
    cells = []
    for i in idx:
        img = draw_pose(frames[i], kpts[i])
        scale = cell_w / img.shape[1]
        img = cv2.resize(img, (cell_w, round(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        cv2.putText(img, f"#{i}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cells.append(img)
    while len(cells) % cols:
        cells.append(np.zeros_like(cells[0]))
    rows = [np.hstack(cells[r : r + cols]) for r in range(0, len(cells), cols)]
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def overlay_frames(frames: list[np.ndarray], kpts: np.ndarray) -> list[np.ndarray]:
    return [cv2.cvtColor(draw_pose(f, k), cv2.COLOR_BGR2RGB) for f, k in zip(frames, kpts, strict=True)]
