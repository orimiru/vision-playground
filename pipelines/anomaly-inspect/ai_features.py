"""Model adapter: DINOv2 patch features and GPU nearest-neighbour search.

The rest of the pipeline only sees `embed(paths) -> list of [gh·gw, C] float16 tensors`
and `nearest_distance(query, bank) -> [n] distances`, so the backbone can be swapped.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

DINO = {
    "name": "facebook/dinov2-base",
    "role": "frozen feature extractor (patch tokens); the only learned component — never trained on these products",
    "revision": "f9e44c814b77203eaa57a6bdbbd535f21ede1415",
    "license": "Apache-2.0",
    "url": "https://huggingface.co/facebook/dinov2-base",
}
PATCH = 14


def grid_for(size: tuple[int, int], short_side: int) -> tuple[int, int]:
    """(gw, gh) patch grid: the shorter image side becomes `short_side` px, both sides multiples of 14."""
    w, h = size
    scale = short_side / min(w, h)
    return max(1, round(w * scale / PATCH)), max(1, round(h * scale / PATCH))


def load_model() -> torch.nn.Module:
    from transformers import AutoModel

    return AutoModel.from_pretrained(DINO["name"], revision=DINO["revision"], dtype=torch.float16).to("cuda").eval()


@torch.inference_mode()
def embed(model: torch.nn.Module, path: Path, gw: int, gh: int) -> torch.Tensor:
    """L2-normalised last-layer patch tokens of one image, [gh·gw, C] float16 on the GPU."""
    img = Image.open(path).convert("RGB").resize((gw * PATCH, gh * PATCH), Image.BICUBIC)
    x = torch.from_numpy(np.array(img)).to("cuda").permute(2, 0, 1).float().div(255)
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(3, 1, 1)
    x = ((x - mean) / std).unsqueeze(0).half()
    tokens = model(pixel_values=x).last_hidden_state[0, 1:].float()  # drop [CLS]
    return torch.nn.functional.normalize(tokens, dim=-1).half()


@torch.inference_mode()
def nearest_distance(query: torch.Tensor, bank: torch.Tensor, chunk: int = 262144) -> torch.Tensor:
    """Cosine distance (1 − max similarity) from each query row to its nearest bank row. [n] float32."""
    best = torch.full((query.shape[0],), -1.0, device=query.device, dtype=torch.float16)
    for i in range(0, bank.shape[0], chunk):
        best = torch.maximum(best, (query @ bank[i : i + chunk].T).max(dim=1).values)
    return (1.0 - best.float()).clamp_(min=0)
