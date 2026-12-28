"""Model adapters for Video to Manual. Everything model-specific lives here.

The rest of the pipeline only sees `embed_frames(frames) -> [n, C]` and
`write_steps(task_images, step_images, work_dir) -> dict`, so either model can be swapped.
Both run locally on the RTX 5080, one after the other: DINOv2 in this process, the
vision-language model in a child process (worker.py) in its own uv environment, because
4-bit loading needs bitsandbytes + accelerate, which the root environment does not carry.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image

DINO = {
    "name": "facebook/dinov2-base",
    "role": "per-frame visual features for step segmentation and keyframe choice",
    "revision": "f9e44c814b77203eaa57a6bdbbd535f21ede1415",
    "license": "Apache-2.0",
    "url": "https://huggingface.co/facebook/dinov2-base",
}
VLM = {
    "name": "Qwen/Qwen3-VL-8B-Instruct",
    "role": "vision-language model writing step titles and instructions in English and Japanese (language model 4-bit NF4, vision encoder BF16)",
    "revision": "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
    "license": "Apache-2.0",
    "url": "https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct",
}
VLM_QUANT = "nf4"
HERE = Path(__file__).parent
REPO_ROOT = HERE.parents[1]
# Outside pipelines/ so the cache's code hash does not walk a virtualenv.
WORKER_ENV = REPO_ROOT / "data" / "intermediate" / "video-manual" / ".venv-vlm"


@torch.inference_mode()
def embed_frames(frames: list[np.ndarray], *, height: int = 224, batch: int = 16) -> np.ndarray:
    """DINOv2 features, one per RGB frame: [CLS ; mean patch token], L2-normalised, float32."""
    from transformers import AutoModel

    model = AutoModel.from_pretrained(DINO["name"], revision=DINO["revision"], dtype=torch.float16).to("cuda").eval()
    patch = model.config.patch_size
    h0, w0 = frames[0].shape[:2]
    gh = max(1, round(height / patch))
    gw = max(1, round(height * w0 / h0 / patch))
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    out = []
    for i in range(0, len(frames), batch):
        imgs = [
            np.asarray(Image.fromarray(f).resize((gw * patch, gh * patch), Image.BICUBIC))
            for f in frames[i : i + batch]
        ]
        x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float().div(255)
        x = ((x - mean) / std).to("cuda", torch.float16)
        tokens = model(pixel_values=x).last_hidden_state.float()
        feat = torch.cat([tokens[:, 0], tokens[:, 1:].mean(1)], dim=1)
        out.append(torch.nn.functional.normalize(feat, dim=1).cpu().numpy())
    del model
    torch.cuda.empty_cache()
    return np.concatenate(out).astype(np.float32)


def write_steps(task_images: list[Image.Image], step_images: list[list[Image.Image]], work_dir: Path) -> dict:
    """Run worker.py on the given frames. Returns its result (task, steps, raw replies, peak VRAM).

    The caller holds the GPU lock; the environment is passed through unchanged so the
    driver user-space override (LD_LIBRARY_PATH / PATH) and CUDA_VISIBLE_DEVICES still apply.
    """
    img_dir = work_dir / "vlm"
    img_dir.mkdir(exist_ok=True)

    def save(im: Image.Image, name: str) -> str:
        path = img_dir / name
        im.save(path)
        return str(path)

    job = {
        "model": {"name": VLM["name"], "revision": VLM["revision"], "quant": VLM_QUANT},
        "taskImages": [save(im, f"task-{i:02d}.png") for i, im in enumerate(task_images)],
        "steps": [
            {"index": i + 1, "images": [save(im, f"step-{i + 1:02d}-{j}.png") for j, im in enumerate(images)]}
            for i, images in enumerate(step_images)
        ],
    }
    job_path, result_path = work_dir / "vlm-job.json", work_dir / "vlm-result.json"
    job_path.write_text(json.dumps(job, indent=1))
    result_path.unlink(missing_ok=True)
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    # Offline: the weights are already in models/. USE_HUB_KERNELS=NO: plain torch ops only —
    # transformers must not fetch pre-compiled kernels from the Hub at run time.
    env |= {"UV_PROJECT_ENVIRONMENT": str(WORKER_ENV), "HF_HUB_OFFLINE": "1", "USE_HUB_KERNELS": "NO"}
    subprocess.run(
        ["uv", "run", "--project", str(HERE), "python", str(HERE / "worker.py"), str(job_path), str(result_path)],
        check=True,
        env=env,
    )
    return json.loads(result_path.read_text())
