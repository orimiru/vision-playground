"""SDXL inpainting worker. Runs in this folder's own uv environment (pyproject.toml here):

    uv run --frozen --project pipelines/empty-room python pipelines/empty-room/worker.py job.json

It is started by pipeline.py as a subprocess *inside* the GPU job (it inherits
CUDA_VISIBLE_DEVICES, the model cache location and the driver library path), never on its
own. job.json:

    {"model": ..., "revision": ..., "prompt": ..., "negative": ..., "steps": 30, "guidance": 6.0,
     "jobs": [{"init": "prefilled.png", "mask": "mask.png", "out": "out.png", "strength": 0.9, "seed": 0}],
     "report": "report.json"}

`init` is the photo with the hole already filled by LaMa; the diffusion model starts from a
noised version of it (strength < 1), which keeps it from inventing new furniture in the hole.
The report records the peak VRAM of this process (torch allocator and reserved).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from diffusers import StableDiffusionXLInpaintPipeline
from PIL import Image


def main() -> None:
    job = json.loads(Path(sys.argv[1]).read_text())
    t0 = time.perf_counter()
    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
        job["model"], revision=job["revision"], torch_dtype=torch.float16, variant="fp16", use_safetensors=True
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    load_sec = time.perf_counter() - t0
    torch.cuda.reset_peak_memory_stats()
    times = []
    for j in job["jobs"]:
        init = Image.open(j["init"]).convert("RGB")
        mask = Image.open(j["mask"]).convert("L")
        w, h = init.size
        ww, hh = w - w % 8, h - h % 8  # the VAE needs multiples of 8; crop, the caller pastes back
        t = time.perf_counter()
        with torch.inference_mode():
            out = pipe(
                prompt=j.get("prompt", job["prompt"]),
                negative_prompt=job["negative"],
                image=init.crop((0, 0, ww, hh)),
                mask_image=mask.crop((0, 0, ww, hh)),
                width=ww,
                height=hh,
                strength=j["strength"],
                num_inference_steps=job["steps"],
                guidance_scale=j.get("guidance", job["guidance"]),
                generator=torch.Generator("cuda").manual_seed(j["seed"]),
            ).images[0]
        times.append(round(time.perf_counter() - t, 2))
        full = init.copy()
        full.paste(out, (0, 0))
        full.save(j["out"])
    Path(job["report"]).write_text(
        json.dumps(
            {
                "peakAllocatedMb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                "peakReservedMb": round(torch.cuda.max_memory_reserved() / 2**20, 1),
                "loadSec": round(load_sec, 2),
                "jobSec": times,
                "torch": torch.__version__,
            }
        )
    )


if __name__ == "__main__":
    main()
