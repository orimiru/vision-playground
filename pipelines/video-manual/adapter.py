"""Model adapters for Video to Manual. Everything model-specific lives here.

The rest of the pipeline only sees `embed_frames(frames) -> [n, C]` and
`Vlm.ask(images, prompt, max_new_tokens) -> str`, so either model can be swapped.
Both run on the project GPU, one after the other: DINOv2 in this process, the
vision-language model in a child process (worker.py) in its own uv environment, because
4-bit loading needs bitsandbytes + accelerate, which the root environment does not carry.
"""

from __future__ import annotations

import hashlib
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
    "name": "Qwen/Qwen3.5-9B",
    "role": "vision-language model: watches the frames, groups them into steps and writes the manual in English and Japanese (language model 8-bit, vision encoder BF16, reasoning mode off)",
    "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    "license": "Apache-2.0",
    "url": "https://huggingface.co/Qwen/Qwen3.5-9B",
}
VLM_QUANT = "int8"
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


class Vlm:
    """The vision-language model behind `ask(images, prompt) -> reply text`.

    Replies are cached on disk by (model, prompt, image bytes, token limit): decoding is
    greedy, so a cached reply is what the model would say again, and a rerun that changes
    nothing the model sees does not need the GPU. The child process is started on the
    first request that is not cached. The caller holds the GPU lock; the environment is
    passed through unchanged so the driver user-space override and CUDA_VISIBLE_DEVICES
    still apply.
    """

    def __init__(self, work_dir: Path, spec: dict | None = None) -> None:
        self.spec = spec or {"name": VLM["name"], "revision": VLM["revision"], "quant": VLM_QUANT, "thinking": False}
        self.cache_path = work_dir / "vlm-cache.json"
        self.cache: dict[str, dict] = json.loads(self.cache_path.read_text()) if self.cache_path.exists() else {}
        self.proc: subprocess.Popen | None = None
        self.transcript: list[dict] = []
        self.stats = {"calls": 0, "cachedCalls": 0, "generateSec": 0.0, "loadSec": 0.0}
        self.device: str | None = None

    def __enter__(self) -> Vlm:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _rpc(self, req: dict) -> dict:
        assert self.proc and self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("VLM worker exited unexpectedly")
        res = json.loads(line)
        if "error" in res:
            raise RuntimeError(f"VLM worker: {res['error']}")
        return res

    def _start(self) -> None:
        env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
        # Offline: the weights are already in models/. USE_HUB_KERNELS=NO: plain torch ops only —
        # transformers must not fetch pre-compiled kernels from the Hub at run time.
        env |= {"UV_PROJECT_ENVIRONMENT": str(WORKER_ENV), "HF_HUB_OFFLINE": "1", "USE_HUB_KERNELS": "NO"}
        self.proc = subprocess.Popen(
            ["uv", "run", "--project", str(HERE), "python", str(HERE / "worker.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=env,
        )
        res = self._rpc({"op": "load", "model": self.spec})
        self.stats["loadSec"] = res["loadSec"]
        self.device = res["device"]

    def ask(self, images: list[Path], prompt: str, max_new_tokens: int, *, stage: str) -> str:
        h = hashlib.sha256(json.dumps([self.spec, prompt, max_new_tokens], sort_keys=True).encode())
        for p in images:
            h.update(Path(p).read_bytes())
        key = h.hexdigest()
        hit = self.cache.get(key)
        if hit is None:
            if self.proc is None:
                self._start()
            res = self._rpc(
                {"op": "ask", "images": [str(p) for p in images], "prompt": prompt, "max_new_tokens": max_new_tokens}
            )
            hit = {"text": res["text"], "sec": res["sec"], "promptTokens": res["promptTokens"]}
            self.cache[key] = hit
            self.cache_path.write_text(json.dumps(self.cache, ensure_ascii=False, indent=1))
        else:
            self.stats["cachedCalls"] += 1
        self.stats["calls"] += 1
        self.stats["generateSec"] = round(self.stats["generateSec"] + hit["sec"], 2)
        self.transcript.append(
            {"stage": stage, "images": [Path(p).name for p in images], "prompt": prompt, "reply": hit["text"]}
        )
        return hit["text"]

    def close(self) -> None:
        if self.proc is None:
            return
        try:
            self.stats |= self._rpc({"op": "stats"})
            self._rpc_quit()
        finally:
            self.proc.wait(timeout=60)
            self.proc = None

    def _rpc_quit(self) -> None:
        assert self.proc and self.proc.stdin
        self.proc.stdin.write(json.dumps({"op": "quit"}) + "\n")
        self.proc.stdin.flush()
        self.proc.stdin.close()
