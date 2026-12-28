"""Change maps on an aligned pair: classical colour difference and deep-feature difference."""

from __future__ import annotations

import cv2
import numpy as np

RGB_SCALE = 60.0  # colour distance (CIELAB-ish units) mapped to 255
FEATURE_SCALE = 1.0  # cosine distance mapped to 255
MAP_DOWNSCALE = 2  # published maps are 1/2 of the photo resolution
BORDER_PX = 12  # feature map is blanked this close to the edge of the overlap
CLOSE_PX = 7  # grey closing on the colour map (map px) joins fragments of one object


def to_lab(bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)  # L 0..100, a/b ±127
    return lab


def photometric_align(
    before: np.ndarray, after: np.ndarray, valid: np.ndarray, *, field_sigma: float = 48.0, iters: int = 3
) -> np.ndarray:
    """Make the aligned after photo's exposure/white balance match the before photo.

    Per-channel gain+offset fitted in Lab on pixels that look unchanged (iteratively
    re-selected), followed by a smooth low-frequency correction field so a lighting
    gradient across the scene is not reported as change. Returns float32 Lab.
    """
    lb, la = to_lab(before), to_lab(after)
    keep = valid.copy()
    for _ in range(iters):
        for c in range(3):
            x, y = la[..., c][keep], lb[..., c][keep]
            vx = x.var()
            gain = float(((x - x.mean()) * (y - y.mean())).mean() / vx) if vx > 1e-6 else 1.0
            gain = float(np.clip(gain, 0.5, 2.0))
            la[..., c] = la[..., c] * gain + (y.mean() - gain * x.mean())
        d = np.linalg.norm(lb - la, axis=2)
        keep = valid & (d <= np.percentile(d[valid], 70))
    w = keep.astype(np.float32)
    wsum = cv2.GaussianBlur(w, (0, 0), field_sigma) + 1e-3
    for c in range(3):
        field = cv2.GaussianBlur((lb[..., c] - la[..., c]) * w, (0, 0), field_sigma) / wsum
        la[..., c] += field
    return la


def rgb_difference(
    lab_before: np.ndarray, lab_after: np.ndarray, valid: np.ndarray, *, tolerance_px: int = 2
) -> np.ndarray:
    """Classical change map (float32, colour-distance units), full resolution.

    Inputs are Lab images, the after one already photometrically aligned. Both are lightly
    blurred and compared; each pixel takes the smallest distance within ±tolerance_px in
    either direction, so a residual misregistration of a pixel or two along edges does
    not light up.
    """
    la = cv2.GaussianBlur(lab_after, (0, 0), 1.2)
    lb = cv2.GaussianBlur(lab_before, (0, 0), 1.2)
    weight = np.array([0.7, 1.0, 1.0], np.float32)  # lightness is the least reliable channel
    h, w = valid.shape
    t = tolerance_px
    pa = cv2.copyMakeBorder(la, t, t, t, t, cv2.BORDER_REPLICATE)
    pb = cv2.copyMakeBorder(lb, t, t, t, t, cv2.BORDER_REPLICATE)
    d_ab = np.full((h, w), np.inf, np.float32)
    d_ba = np.full((h, w), np.inf, np.float32)
    for dy in range(-t, t + 1):
        for dx in range(-t, t + 1):
            sa = pa[t + dy : t + dy + h, t + dx : t + dx + w]
            sb = pb[t + dy : t + dy + h, t + dx : t + dx + w]
            d_ab = np.minimum(d_ab, np.linalg.norm((lb - sa) * weight, axis=2))
            d_ba = np.minimum(d_ba, np.linalg.norm((la - sb) * weight, axis=2))
    d = np.maximum(d_ab, d_ba)
    d[~valid] = 0
    # An object on a similar background differs only in patches (a white frame on a white
    # wall, the digits of a display): closing joins them into one place.
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CLOSE_PX * MAP_DOWNSCALE + 1, CLOSE_PX * MAP_DOWNSCALE + 1))
    d = cv2.morphologyEx(cv2.GaussianBlur(d, (0, 0), 2.0), cv2.MORPH_CLOSE, k)
    d[~valid] = 0
    return d


def to_map_u8(d: np.ndarray, scale: float, valid: np.ndarray) -> np.ndarray:
    """Full-resolution float map → published 8-bit map at 1/MAP_DOWNSCALE resolution."""
    h, w = d.shape
    small = cv2.resize(d, (w // MAP_DOWNSCALE, h // MAP_DOWNSCALE), interpolation=cv2.INTER_AREA)
    v = (
        cv2.resize(valid.astype(np.uint8), (w // MAP_DOWNSCALE, h // MAP_DOWNSCALE), interpolation=cv2.INTER_NEAREST)
        > 0
    )
    out = np.clip(small / scale * 255.0, 0, 255).astype(np.uint8)
    out[~v] = 0
    return out


# ---------------------------------------------------------------- deep features

_MODEL = None


def load_dinov2(model_id: str, revision: str, device: str):
    """DINOv2 backbone in FP16 (FP32 on CPU). Cached for the whole run."""
    global _MODEL
    if _MODEL is None:
        import torch
        from transformers import AutoModel

        dtype = torch.float16 if device == "cuda" else torch.float32
        _MODEL = AutoModel.from_pretrained(model_id, revision=revision, torch_dtype=dtype).to(device).eval()
    return _MODEL


def dense_features(model, bgr: np.ndarray, *, upscale: float = 1.5, shift: int = 0, layer: int = -1) -> np.ndarray:
    """L2-normalised patch features (gh, gw, C) float32 for one image.

    The image is enlarged so the 14 px patches cover fewer scene pixels; ``shift`` pads the
    top-left by that many pixels to move the patch grid (two passes are averaged later).
    """
    import torch

    p = model.config.patch_size
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if shift:
        rgb = cv2.copyMakeBorder(rgb, shift, 0, shift, 0, cv2.BORDER_REFLECT)
    gh, gw = round(rgb.shape[0] * upscale / p), round(rgb.shape[1] * upscale / p)
    rgb = cv2.resize(rgb, (gw * p, gh * p), interpolation=cv2.INTER_CUBIC)
    x = (rgb.astype(np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], np.float32)) / np.array(
        [0.229, 0.224, 0.225], np.float32
    )
    dev = next(model.parameters()).device
    t = torch.from_numpy(x).permute(2, 0, 1)[None].to(dev, dtype=next(model.parameters()).dtype)
    with torch.inference_mode():
        out = model(pixel_values=t, output_hidden_states=True)
        tok = out.hidden_states[layer][:, 1:, :]  # drop CLS
        if layer == -1:
            tok = model.layernorm(tok)
        tok = torch.nn.functional.normalize(tok.float(), dim=-1)
    return tok[0].reshape(gh, gw, -1).cpu().numpy()


def feature_difference(
    model, before: np.ndarray, after_aligned: np.ndarray, valid: np.ndarray, *, upscale: float = 1.5, layer: int = -1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deep change map (float32 cosine distance, full resolution) + both feature grids.

    Pixels the after photo does not cover are filled from the before photo, so they add
    no difference and do not disturb neighbouring patches.
    """
    h, w = valid.shape
    filled = np.where(valid[..., None], after_aligned, before)
    p = model.config.patch_size
    acc = np.zeros((h, w), np.float32)
    feats = None
    shifts = (0, p // 2)
    for s in shifts:
        fb = dense_features(model, before, upscale=upscale, shift=s, layer=layer)
        fa = dense_features(model, filled, upscale=upscale, shift=s, layer=layer)
        d = 1.0 - (fb * fa).sum(-1)
        big = cv2.resize(d, (w + s, h + s), interpolation=cv2.INTER_CUBIC)[s:, s:]
        acc += np.clip(big, 0, 2)
        if feats is None:
            feats = (fb, fa)
    d = cv2.GaussianBlur(acc / len(shifts), (0, 0), 2.0)
    # Patches that straddle the edge of the overlap see a seam, not the scene: drop a
    # border of roughly one patch so the outline of the after photo is not reported.
    core = cv2.erode(valid.astype(np.uint8), np.ones((BORDER_PX * 2 + 1, BORDER_PX * 2 + 1), np.uint8)).astype(bool)
    d[~core] = 0
    assert feats is not None
    return d, feats[0], feats[1]


def pooled_descriptor(feat: np.ndarray, mask_full: np.ndarray) -> np.ndarray:
    """Mean feature inside a full-resolution mask (area-resampled to the grid), L2-normalised."""
    gh, gw, _ = feat.shape
    wgt = cv2.resize(mask_full.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
    if wgt.sum() <= 1e-6:
        wgt = (cv2.resize(mask_full.astype(np.float32), (gw, gh), interpolation=cv2.INTER_LINEAR) > 0).astype(
            np.float32
        )
    v = (feat * wgt[..., None]).sum((0, 1))
    return v / (np.linalg.norm(v) + 1e-9)


def object_evidence(lab: np.ndarray, mask: np.ndarray, valid: np.ndarray) -> float:
    """How much the content under ``mask`` stands out from the ring around it (colour units).

    Low when the region shows the same surface as its surroundings (nothing there),
    high when an object sits there.
    """
    k = max(5, int(np.sqrt(mask.sum()) * 0.35) | 1)
    grown = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2).astype(bool)
    ring = (
        cv2.dilate(grown.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
        & ~grown
        & valid
    )
    if ring.sum() < 10 or mask.sum() < 4:
        return 0.0
    bg = np.median(lab[ring], axis=0)
    spread = np.median(np.linalg.norm(lab[ring] - bg, axis=1))  # texture of the surroundings
    inside = np.linalg.norm(lab[mask] - bg, axis=1)
    return float(max(0.0, np.percentile(inside, 60) - spread))
