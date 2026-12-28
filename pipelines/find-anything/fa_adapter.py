"""Model adapters for Find Anything. Everything model-specific lives here.

`propose_masks` is the same SAM 2.1 automatic-mask call as pipelines/count-anything/adapter.py,
including its two workarounds (square canvas, fp32). Pipelines must not import each other, so
the code is copied; a shared adapter in pipelines/common would be the right home for it.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

SAM = {
    "name": "facebook/sam2.1-hiera-large",
    "role": "class-agnostic region proposals (automatic mask generation)",
    "revision": "665f8e2ad61cf5f53d65644ff27c8ee525124610",
    "license": "Apache-2.0",
    "url": "https://huggingface.co/facebook/sam2.1-hiera-large",
}
# Image-text encoders that were compared (docs/demos/find-anything.md). All Apache-2.0, all
# multilingual. ACTIVE is the one whose embeddings are published.
ENCODERS = {
    "siglip2-so400m-384": {
        "name": "google/siglip2-so400m-patch16-384",
        "revision": "dd658faac399427308559e2c3ac1e99cbe43845d",
    },
    "siglip2-giant-opt-384": {
        "name": "google/siglip2-giant-opt-patch16-384",
        "revision": "a713301b217d38485fb2204c808367d10bc3cc40",
    },
    "msiglip-base-256": {
        "name": "google/siglip-base-patch16-256-multilingual",
        "revision": "8952a4eafcde3cb7ab46b1dd629b33f8784ca9c6",
    },
}
ACTIVE = "siglip2-so400m-384"
SIGLIP = {
    **ENCODERS[ACTIVE],
    "role": "multilingual image-text embeddings (region crops and query words)",
    "license": "Apache-2.0",
    "url": f"https://huggingface.co/{ENCODERS[ACTIVE]['name']}",
}
TEXT_MAX_LENGTH = 64  # SigLIP / SigLIP 2 were trained with text padded to 64 tokens


@torch.inference_mode()
def propose_masks(image: Image.Image, *, points_per_side: int, pred_iou_thresh: float, stability_thresh: float):
    from transformers import pipeline

    # float32: the pipeline's box NMS mixes dtypes under bf16/fp16; SAM 2.1-L fits easily anyway.
    gen = pipeline("mask-generation", model=SAM["name"], revision=SAM["revision"], device=0)
    # The mask-generation pipeline lays its point grid out wrongly for non-square inputs
    # (the bottom of landscape images gets no prompts — transformers 5.27), so run on a
    # square canvas and crop the masks back.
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


def _pooled(out) -> torch.Tensor:
    return out if isinstance(out, torch.Tensor) else out.pooler_output


class ImageTextEncoder:
    """SigLIP 2 behind two functions: `embed_images(list of uint8 crops)` and `embed_texts(list of str)`.
    Both return L2-normalised float32 numpy arrays. `scale`/`bias` are the model's learned
    sigmoid parameters: p(match) = sigmoid(scale * cosine + bias)."""

    def __init__(self, *, dtype: str = "float16", device: str = "cuda"):
        from transformers import AutoModel, AutoTokenizer

        self.dtype = getattr(torch, dtype)
        self.device = device
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(SIGLIP["name"], revision=SIGLIP["revision"])
            self._raw_tokenizer = None
        except ImportError:
            # mSigLIP's tokenizer class needs SentencePiece, which the root env does not have.
            # Its tokenizer.json (lower-casing, punctuation removal, </s> appended) gives
            # identical ids — checked on all 308 prompts of this demo against the
            # SentencePiece tokenizer (`uv run --with sentencepiece`), see the demo notes.
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer

            self.tokenizer = None
            self._raw_tokenizer = Tokenizer.from_file(
                hf_hub_download(SIGLIP["name"], "tokenizer.json", revision=SIGLIP["revision"])
            )
            self._pad_id = self._raw_tokenizer.token_to_id("</s>")
        self.model = (
            AutoModel.from_pretrained(SIGLIP["name"], revision=SIGLIP["revision"], dtype=self.dtype).to(device).eval()
        )
        self.size = int(self.model.config.vision_config.image_size)
        self.scale = float(self.model.logit_scale.float().exp().item())
        self.bias = float(self.model.logit_bias.float().item())

    def info(self) -> dict:
        tm = self.model.text_model
        emb = tm.embeddings.token_embedding.weight
        n_text = sum(p.numel() for p in tm.parameters())
        return {
            "imageSize": self.size,
            "dim": int(emb.shape[1])
            if not hasattr(self.model.config.text_config, "projection_size")
            else int(self.model.config.text_config.projection_size),
            "vocab": int(emb.shape[0]),
            "textParams": int(n_text),
            "textEmbeddingTableParams": int(emb.numel()),
            "visionParams": int(sum(p.numel() for p in self.model.vision_model.parameters())),
        }

    @torch.inference_mode()
    def embed_images(self, crops: list[np.ndarray], *, batch: int = 32) -> np.ndarray:
        out = []
        for s in range(0, len(crops), batch):
            imgs = [
                np.asarray(Image.fromarray(c).resize((self.size, self.size), Image.BICUBIC), dtype=np.float32)
                for c in crops[s : s + batch]
            ]
            x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).div(255).sub(0.5).div(0.5)
            e = _pooled(self.model.get_image_features(pixel_values=x.to(self.device, self.dtype))).float()
            out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 1), dtype=np.float32)

    def _tokenize(self, texts: list[str]) -> torch.Tensor:
        if self.tokenizer is not None:
            return self.tokenizer(
                texts, padding="max_length", max_length=TEXT_MAX_LENGTH, truncation=True, return_tensors="pt"
            )["input_ids"]
        rows = []
        for t in texts:
            ids = self._raw_tokenizer.encode(t).ids[:TEXT_MAX_LENGTH]
            rows.append(ids + [self._pad_id] * (TEXT_MAX_LENGTH - len(ids)))
        return torch.tensor(rows, dtype=torch.long)

    @torch.inference_mode()
    def embed_texts(self, texts: list[str], *, batch: int = 64) -> np.ndarray:
        out = []
        for s in range(0, len(texts), batch):
            ids = self._tokenize(texts[s : s + batch])
            e = _pooled(self.model.get_text_features(input_ids=ids.to(self.device))).float()
            out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
        return np.concatenate(out)

    def close(self) -> None:
        del self.model
        torch.cuda.empty_cache()
