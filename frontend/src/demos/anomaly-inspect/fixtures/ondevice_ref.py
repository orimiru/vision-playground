"""Python reference of the on-device ("your own photos") path of anomaly-inspect.

Mirrors frontend/src/demos/anomaly-inspect/ownPhotos.ts + ownLogic.ts step by step, with
onnxruntime on the CPU instead of ONNX Runtime Web. Used by make_ondevice_fixtures.py (the
numbers the Vitest and Playwright tests compare the browser with) and by the offline
evaluation recorded in docs/demos/anomaly-inspect.md. Needs numpy, pillow, onnxruntime.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

PATCH = 14
SHORT_SIDE = 448
MAX_ASPECT = 1.5
WORK_SIDE = 1024
TOP_FRAC = 0.01
THRESHOLD_FACTOR = 1.15
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

MODELS = Path(__file__).resolve().parents[4] / "public" / "demos" / "anomaly-inspect" / "models"


def crop_for(w: int, h: int) -> tuple[int, int, int, int]:
    """Centred crop (x, y, w, h) so that long side / short side ≤ MAX_ASPECT."""
    if w > h * MAX_ASPECT:
        cw = int(np.floor(h * MAX_ASPECT + 0.5))
        return (w - cw) // 2, 0, cw, h
    if h > w * MAX_ASPECT:
        ch = int(np.floor(w * MAX_ASPECT + 0.5))
        return 0, (h - ch) // 2, w, ch
    return 0, 0, w, h


def grid_for(w: int, h: int) -> tuple[int, int]:
    """(gw, gh): the short side becomes 448 px (32 patches); same rule as the pipeline's grid_for."""
    s = SHORT_SIDE / min(w, h)
    return max(1, int(np.floor(w * s / PATCH + 0.5))), max(1, int(np.floor(h * s / PATCH + 0.5)))


def _axis_matrix(src: int, dst: int) -> np.ndarray:
    """[dst, src] weights: exact area average when shrinking, linear (centres aligned) when enlarging."""
    m = np.zeros((dst, src), np.float32)
    scale = src / dst
    for i in range(dst):
        if scale > 1:
            a, b = i * scale, min(src, (i + 1) * scale)
            s = int(np.floor(a))
            while s < b - 1e-9 and s < src:
                m[i, s] = np.float32((min(b, s + 1) - max(a, s)) / scale)
                s += 1
        else:
            c = (i + 0.5) * scale - 0.5
            f = int(np.floor(c))
            t = c - f
            s0, s1 = min(src - 1, max(0, f)), min(src - 1, max(0, f + 1))
            if s0 == s1:
                m[i, s0] = 1
            else:
                m[i, s0] = np.float32(1 - t)
                m[i, s1] = np.float32(t)
    return m


def resample(rgb: np.ndarray, dw: int, dh: int) -> np.ndarray:
    """[h, w, 3] → [dh, dw, 3] float32 — the same arithmetic as `resample` in src/lib/ondevice/image.ts."""
    h, w = rgb.shape[:2]
    tmp = np.einsum("xs,ysc->yxc", _axis_matrix(w, dw), rgb.astype(np.float32))
    return np.einsum("ys,sxc->yxc", _axis_matrix(h, dh), tmp)


def working_copy(img: Image.Image) -> np.ndarray:
    """What decodePhoto(file, 1024) hands over: upright RGB, long side ≤ 1024. Browsers use their own
    high-quality downscale here; this reference uses an area average. Not applied to small images."""
    img = img.convert("RGB")
    k = min(1.0, WORK_SIDE / max(img.size))
    if k < 1:
        size = (max(1, int(np.floor(img.width * k + 0.5))), max(1, int(np.floor(img.height * k + 0.5))))
        img = img.resize(size, Image.BOX)
    return np.asarray(img)


def model_input(work: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Working copy [h, w, 3] uint8 → (NCHW tensor, gw, gh)."""
    h, w = work.shape[:2]
    x0, y0, cw, ch = crop_for(w, h)
    gw, gh = grid_for(cw, ch)
    px = resample(work[y0 : y0 + ch, x0 : x0 + cw], gw * PATCH, gh * PATCH)
    return ((px / 255 - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32), gw, gh


def session(threads: int = 4):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    return ort.InferenceSession(str(MODELS / "dinov2-small-int8.onnx"), so, providers=["CPUExecutionProvider"])


def tokens(sess, work: np.ndarray) -> tuple[np.ndarray, int, int]:
    """L2-normalised patch tokens [gh·gw, 384] float32 (token 0, [CLS], dropped)."""
    x, gw, gh = model_input(work)
    t = sess.run(None, {"pixel_values": x})[0][0, 1:].astype(np.float32)
    return t / np.linalg.norm(t, axis=1, keepdims=True), gw, gh


def distances(query: np.ndarray, bank: list[np.ndarray]) -> np.ndarray:
    """Per query patch: 1 − max cosine similarity over every patch of every registered photo."""
    best = np.full(query.shape[0], -1.0, np.float32)
    for b in bank:
        np.maximum(best, (query @ b.T).max(1), out=best)
    return np.clip(1 - best, 0, None)


def image_score(dist: np.ndarray) -> float:
    """Mean of the top 1 % of patch distances (≥ 1 patch) — ai_scoring.image_score."""
    flat = np.sort(np.asarray(dist, np.float64).ravel())
    k = max(1, round(flat.size * TOP_FRAC))
    return float(flat[-k:].mean())


def leave_one_out(bank: list[np.ndarray]) -> list[float]:
    """Score of every registered photo against the other registered photos (needs ≥ 2)."""
    return [image_score(distances(b, bank[:j] + bank[j + 1 :])) for j, b in enumerate(bank)]


def default_threshold(loo: list[float]) -> float:
    return THRESHOLD_FACTOR * float(np.mean(loo))
