"""Model adapters for Empty Room AI. Everything model-specific lives here; the pipeline only
sees `detect(image) -> boxes/scores/phrases`, `segment_boxes(image, boxes) -> masks`,
`Inpainter.fill(image, mask) -> image` and `diffusion_inpaint(jobs) -> report`, so each model
can be swapped independently. Models are loaded one after another and freed (single 16 GB GPU)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import urllib.request
from pathlib import Path

import numpy as np
import torch
from orimiru_common.paths import MODELS_DIR
from PIL import Image

DETECTOR = {
    "name": "IDEA-Research/grounding-dino-base",
    "role": "open-vocabulary furniture detection (text-prompted boxes)",
    "revision": "12bdfa3120f3e7ec7b434d90674b3396eccf88eb",
    "license": "Apache-2.0",
    "url": "https://huggingface.co/IDEA-Research/grounding-dino-base",
}
SAM = {
    "name": "facebook/sam2.1-hiera-large",
    "role": "box-prompted segmentation of each detected piece of furniture",
    "revision": "665f8e2ad61cf5f53d65644ff27c8ee525124610",
    "license": "Apache-2.0",
    "url": "https://huggingface.co/facebook/sam2.1-hiera-large",
}
# LaMa "big-lama" (Suvorov et al., WACV 2022; code and weights Apache-2.0 at
# github.com/advimman/lama), here as the TorchScript export distributed by IOPaint
# (github.com/Sanster/IOPaint, Apache-2.0). A GitHub release asset has no commit SHA, so the
# file is pinned by its SHA-256, which is also what the manifest records as "revision".
LAMA_URL = "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt"
LAMA_SHA256 = "344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9"
SDXL = {
    "name": "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
    "role": "diffusion inpainting of large removed regions (started from the LaMa fill)",
    "revision": "115134f363124c53c7d878647567d04daf26e41e",
    "license": "CreativeML Open RAIL++-M",
    "url": "https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
}
LAMA = {
    "name": "LaMa big-lama (TorchScript export)",
    "role": "inpainting of small removed regions; first pass for large ones; clean-up of furniture the diffusion model invented",
    "revision": f"sha256:{LAMA_SHA256}",
    "license": "Apache-2.0",
    "url": "https://github.com/advimman/lama",
}


class Detector:
    """Grounding DINO. `detect` returns (boxes [N, 4] xyxy float32, scores [N], matched text per box)."""

    def __init__(self) -> None:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.proc = AutoProcessor.from_pretrained(DETECTOR["name"], revision=DETECTOR["revision"])
        model = AutoModelForZeroShotObjectDetection.from_pretrained(DETECTOR["name"], revision=DETECTOR["revision"])
        self.model = model.to("cuda").eval()

    @torch.inference_mode()
    def detect(self, image: Image.Image, groups: list[list[str]], *, box_threshold: float, text_threshold: float):
        boxes, scores, texts = [], [], []
        # A long prompt dilutes Grounding DINO's text attention, so each group of related
        # phrases is sent as its own prompt and the results are pooled.
        for group in groups:
            inputs = self.proc(images=image, text=" . ".join(group) + " .", return_tensors="pt").to("cuda")
            out = self.model(**inputs)
            res = self.proc.post_process_grounded_object_detection(
                out, inputs.input_ids, threshold=box_threshold, text_threshold=text_threshold, target_sizes=[image.size[::-1]]
            )[0]
            boxes.append(res["boxes"].float().cpu().numpy().reshape(-1, 4))
            scores.append(res["scores"].float().cpu().numpy())
            texts += list(res.get("text_labels") or res.get("labels"))
        return np.concatenate(boxes).astype(np.float32), np.concatenate(scores).astype(np.float32), texts

    def close(self) -> None:
        del self.model
        torch.cuda.empty_cache()


class Segmenter:
    """SAM 2.1 with one box prompt per object.

    `segment` returns SAM's alternative masks per box, (masks [N, 3, H, W] bool, predicted
    IoU [N, 3]); choosing among them is post-processing (postprocess.pick_mask).
    """

    def __init__(self) -> None:
        from transformers import Sam2Model, Sam2Processor

        self.proc = Sam2Processor.from_pretrained(SAM["name"], revision=SAM["revision"])
        self.model = Sam2Model.from_pretrained(SAM["name"], revision=SAM["revision"]).to("cuda").eval()  # fp32, see count-anything

    @torch.inference_mode()
    def segment(self, image: Image.Image, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if len(boxes) == 0:
            return np.zeros((0, 3, image.size[1], image.size[0]), bool), np.zeros((0, 3), np.float32)
        inputs = self.proc(images=image, input_boxes=[boxes.tolist()], return_tensors="pt").to("cuda")
        out = self.model(**inputs, multimask_output=True)
        masks = self.proc.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"].cpu())[0]
        return np.asarray(masks.numpy(), dtype=bool), out.iou_scores[0].float().cpu().numpy()

    def close(self) -> None:
        del self.model
        torch.cuda.empty_cache()


def _lama_weights() -> Path:
    path = MODELS_DIR / "lama" / "big-lama.pt"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(LAMA_URL, headers={"User-Agent": "orimiru-model-fetch/0.1"})
        path.write_bytes(urllib.request.urlopen(req, timeout=600).read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != LAMA_SHA256:
        raise RuntimeError(f"{path} has sha256 {digest}, expected {LAMA_SHA256}")
    return path


class Inpainter:
    """LaMa. `fill` returns the network's raw output for the whole frame (uint8 RGB): inside
    the mask it is generated, outside it is a close reconstruction of the input."""

    def __init__(self) -> None:
        self.model = torch.jit.load(str(_lama_weights()), map_location="cuda").eval()

    @torch.inference_mode()
    def fill(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        h, w = mask.shape
        ph, pw = (-h) % 8, (-w) % 8
        img = torch.from_numpy(np.ascontiguousarray(image).copy()).permute(2, 0, 1).float().div(255).unsqueeze(0)
        msk = torch.from_numpy(mask.astype(np.float32))[None, None]
        img = torch.nn.functional.pad(img, (0, pw, 0, ph), mode="reflect").to("cuda")
        msk = torch.nn.functional.pad(msk, (0, pw, 0, ph), mode="reflect").to("cuda")
        out = self.model(img, msk)[0, :, :h, :w].clamp(0, 1)
        return (out.permute(1, 2, 0) * 255).round().byte().cpu().numpy()

    def close(self) -> None:
        del self.model
        torch.cuda.empty_cache()


def diffusion_inpaint(jobs: list[dict], *, prompt: str, negative: str, steps: int, guidance: float, work: Path) -> dict:
    """Run SDXL inpainting jobs in the worker's own environment (see worker.py). Blocking.

    Must be called inside the GPU job: the child inherits CUDA_VISIBLE_DEVICES and the
    driver library path. Returns the worker's report (peak VRAM of the child, timings).
    """
    here = Path(__file__).parent
    spec, report = work / "diffusion-job.json", work / "diffusion-report.json"
    spec.write_text(
        json.dumps(
            {
                "model": SDXL["name"],
                "revision": SDXL["revision"],
                "prompt": prompt,
                "negative": negative,
                "steps": steps,
                "guidance": guidance,
                "jobs": jobs,
                "report": str(report),
            }
        )
    )
    torch.cuda.empty_cache()
    env = os.environ | {"HF_HUB_OFFLINE": "1"} if _sdxl_cached() else os.environ.copy()
    env.pop("VIRTUAL_ENV", None)
    cmd = ["uv", "run", "--frozen", "--project", str(here), "python", str(here / "worker.py"), str(spec)]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"diffusion worker failed ({r.returncode}):\n{r.stderr[-3000:]}")
    return json.loads(report.read_text())


def _sdxl_cached() -> bool:
    hub = Path(os.environ.get("HF_HOME", MODELS_DIR / "huggingface")) / "hub"
    return (hub / ("models--" + SDXL["name"].replace("/", "--")) / "snapshots" / SDXL["revision"] / "model_index.json").is_file()
