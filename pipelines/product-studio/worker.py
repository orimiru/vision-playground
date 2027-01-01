"""Matting worker for Product Studio. Runs in this folder's own uv environment:

    uv run --frozen --project pipelines/product-studio python pipelines/product-studio/worker.py \
        --image photo.png --models birefnet-hr-matting --out-dir work/ --stats work/stats.json

It is started by pipeline.py from inside `make infer` (which holds the machine-wide GPU lock
and pins CUDA_VISIBLE_DEVICES to the project GPU); do not start it by hand on the GPU.

For every requested model key it writes `<out-dir>/alpha-<key>.png` (8-bit, same size as the
input, 255 = product) and records load/inference time and the peak VRAM torch allocated in
this process. Nothing but the alpha matte is produced here: no pixel of the photo is changed.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
os.environ.setdefault("HF_HOME", str(REPO_ROOT / "models" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

MODELS: dict[str, dict] = json.loads((HERE / "models.json").read_text())


def _birefnet(spec: dict, image, device: str):
    """BiRefNet family: resize to the training resolution, sigmoid of the last output."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForImageSegmentation

    # trust_remote_code: the model class lives in the Hugging Face repo; the revision is pinned
    # to a commit SHA in models.json, so the code that runs is the code that was reviewed.
    model = AutoModelForImageSegmentation.from_pretrained(spec["name"], revision=spec["revision"], trust_remote_code=True)
    model = model.to(device).eval().half()
    side = spec["resolution"]
    x = torch.from_numpy(np.asarray(image.convert("RGB"))).permute(2, 0, 1).float().div(255).unsqueeze(0)
    h, w = x.shape[-2:]
    x = F.interpolate(x, size=(side, side), mode="bilinear", antialias=True, align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    x = ((x - mean) / std).to(device).half()
    t0 = time.perf_counter()
    pred = model(x)[-1].sigmoid().float()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    alpha = F.interpolate(pred, size=(h, w), mode="bilinear", antialias=True, align_corners=False)[0, 0]
    out = alpha.clamp(0, 1).cpu().numpy()
    del model, pred, x
    return out, dt


def _trimap(alpha, *, band_frac: float):
    """Trimap from a coarse matte: sure foreground / sure background / unknown band (128)."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    h, w = alpha.shape
    r = max(3, round(band_frac * max(h, w)))
    a = torch.from_numpy(alpha)[None, None]
    k = 2 * r + 1
    fg = -F.max_pool2d(-(a > 0.95).float(), k, stride=1, padding=r)  # erosion
    not_bg = F.max_pool2d((a > 0.05).float(), k, stride=1, padding=r)  # dilation
    tri = np.full((h, w), 128, np.uint8)
    tri[not_bg[0, 0].numpy() < 0.5] = 0
    tri[fg[0, 0].numpy() > 0.5] = 255
    return tri


def _vitmatte(spec: dict, image, coarse, device: str):
    """ViTMatte refinement of the unknown band of a trimap derived from a coarse matte."""
    import numpy as np
    import torch
    from PIL import Image
    from transformers import VitMatteForImageMatting, VitMatteImageProcessor

    proc = VitMatteImageProcessor.from_pretrained(spec["name"], revision=spec["revision"])
    model = VitMatteForImageMatting.from_pretrained(spec["name"], revision=spec["revision"]).to(device).eval()
    # ViT global attention grows with the square of the pixel count: 2048 x 1365 peaks at
    # 9.3 GB and 2048 x 1713 ran out of memory on 16 GB, so larger inputs are downscaled.
    full_h, full_w = coarse.shape
    k = min(1.0, (spec["max_pixels"] / (full_h * full_w)) ** 0.5)
    if k < 1:
        size = (round(full_w * k), round(full_h * k))
        image = image.resize(size, Image.LANCZOS)
        coarse = np.asarray(Image.fromarray((coarse * 255).astype(np.uint8)).resize(size, Image.LANCZOS), np.float32) / 255
    tri = _trimap(coarse, band_frac=spec["band_frac"])
    inputs = proc(images=image.convert("RGB"), trimaps=Image.fromarray(tri), return_tensors="pt").to(device)
    t0 = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.float16):
        alphas = model(**inputs).alphas
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    h, w = coarse.shape
    out = alphas[0, 0, :h, :w].float().clamp(0, 1).cpu().numpy()
    out[tri == 0] = 0
    out[tri == 255] = 1
    if k < 1:
        out = np.asarray(Image.fromarray((out * 255 + 0.5).astype(np.uint8)).resize((full_w, full_h), Image.BICUBIC), np.float32) / 255
    del model, alphas
    return out, dt, np.asarray(tri)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--models", required=True, help="comma-separated keys from models.json")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stats", required=True)
    args = ap.parse_args()

    import numpy as np
    import torch
    from PIL import Image

    if not torch.cuda.is_available():
        raise SystemExit("worker: CUDA is not available (run through `make infer`)")
    name = torch.cuda.get_device_name(0)
    allowed = os.environ.get("ORIMIRU_ALLOWED_GPU", "")  # set by the runner's GPU lock
    if not allowed or allowed not in name:
        raise SystemExit(f"worker: refusing to run on '{name}' (only the project GPU is allowed; run through `make infer`)")
    device = "cuda"
    image = Image.open(args.image).convert("RGB")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats: dict = {"device": name, "torch": torch.__version__, "imageSize": list(image.size), "models": {}}
    mattes: dict[str, np.ndarray] = {}

    with torch.inference_mode():
        for key in args.models.split(","):
            spec = MODELS[key]
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            if spec["kind"] == "birefnet":
                alpha, infer = _birefnet(spec, image, device)
            elif spec["kind"] == "vitmatte":
                base = spec["coarse"]
                if base not in mattes:
                    mattes[base], _ = _birefnet(MODELS[base], image, device)
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                alpha, infer, tri = _vitmatte(spec, image, mattes[base], device)
                Image.fromarray(tri).save(out_dir / f"trimap-{key}.png")
            else:
                raise SystemExit(f"unknown model kind {spec['kind']}")
            mattes[key] = alpha
            Image.fromarray((alpha * 255 + 0.5).astype(np.uint8)).save(out_dir / f"alpha-{key}.png")
            stats["models"][key] = {
                "totalSec": round(time.perf_counter() - t0, 2),
                "inferSec": round(infer, 3),
                "peakVramMb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            }
            torch.cuda.empty_cache()
    Path(args.stats).write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
