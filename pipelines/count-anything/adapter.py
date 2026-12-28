"""Model adapters. Everything model-specific lives here; the rest of the pipeline only sees
`propose_masks(image) -> (masks, scores)` and `patch_features(image) -> [gh, gw, C]`, so the
segmenter or backbone can be swapped without touching post-processing, export or the UI."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

SAM = {
    "name": "facebook/sam2.1-hiera-large",
    "role": "class-agnostic object proposals (automatic mask generation)",
    "revision": "665f8e2ad61cf5f53d65644ff27c8ee525124610",
    "license": "Apache-2.0",
    "url": "https://huggingface.co/facebook/sam2.1-hiera-large",
}
DINO = {
    "name": "facebook/dinov2-base",
    "role": "visual features (patch tokens, masked average pooling)",
    "revision": "f9e44c814b77203eaa57a6bdbbd535f21ede1415",
    "license": "Apache-2.0",
    "url": "https://huggingface.co/facebook/dinov2-base",
}


@torch.inference_mode()
def propose_masks(image: Image.Image, *, points_per_side: int, pred_iou_thresh: float, stability_thresh: float):
    from transformers import pipeline

    # float32: the pipeline's box NMS mixes dtypes under bf16/fp16; SAM 2.1-L fits easily anyway.
    gen = pipeline("mask-generation", model=SAM["name"], revision=SAM["revision"], device=0)
    # The mask-generation pipeline lays its point grid out wrongly for non-square inputs
    # (the bottom of landscape images gets no prompts — verified on transformers 5.27), so
    # run on a square canvas and crop the masks back.
    w, h = image.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (124, 116, 104))
    canvas.paste(image, (0, 0))
    out = gen(
        canvas,
        points_per_batch=64,
        points_per_crop=points_per_side,
        pred_iou_thresh=pred_iou_thresh,
        stability_score_thresh=stability_thresh,
        crops_nms_thresh=0.7,
    )
    full = np.stack([np.asarray(m, dtype=bool) for m in out["masks"]])
    scores = np.asarray([float(s) for s in out["scores"]], dtype=np.float32)
    masks = full[:, :h, :w]
    # drop proposals that mostly cover the padding
    inside = masks.reshape(len(masks), -1).sum(1) / full.reshape(len(full), -1).sum(1).clip(min=1)
    masks, scores = masks[inside > 0.9], scores[inside > 0.9]
    del gen
    torch.cuda.empty_cache()
    return masks, scores


@torch.inference_mode()
def patch_features(image: Image.Image, *, long_side: int) -> np.ndarray:
    """DINOv2 patch tokens for the whole image, as [gh, gw, C] float32."""
    from transformers import AutoModel

    model = AutoModel.from_pretrained(DINO["name"], revision=DINO["revision"], dtype=torch.float16).to("cuda").eval()
    patch = model.config.patch_size
    scale = long_side / max(image.size)
    gw, gh = (max(1, round(s * scale / patch)) for s in image.size)
    resized = image.convert("RGB").resize((gw * patch, gh * patch), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(resized)).permute(2, 0, 1).float().div(255)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    x = ((x - mean) / std).unsqueeze(0).to("cuda", torch.float16)
    tokens = model(pixel_values=x).last_hidden_state[0, 1:]  # drop [CLS]
    feat = tokens.float().reshape(gh, gw, -1).cpu().numpy()
    del model
    torch.cuda.empty_cache()
    return feat
