# GPU guide

One GPU (16 GB) is shared by every pipeline, every agent and the desktop.

## Rules

1. GPU work runs only inside `orimiru_common.gpu.gpu_job(...)`. The pipeline runner does
   this automatically for pipelines with `NEEDS_GPU = True`, so in practice: **run
   inference only through `make infer`**.
2. One job at a time. The lock is an OS advisory lock (`flock`) on
   `~/.local/state/orimiru/gpu.lock`; the kernel releases it if the holder crashes.
   `gpu.lock.json` beside it records pid, task and start time.
3. A waiting job prints who holds the lock every few seconds. It never kills anything.
   While waiting, do CPU or frontend work.
4. Only a device whose name matches the local setting — one line in the git-ignored `gpu.local`, or `ORIMIRU_ALLOWED_GPU` (`gpu.py`) — is selected (`CUDA_VISIBLE_DEVICES` is
   pinned to its UUID). Other GPUs are ignored even if present.
5. Before starting, free VRAM is read from the host driver (`nvidia-smi`), so memory held
   by other programs counts. If less than the pipeline's `NEED_FREE_MB` is free the job
   stops with an explanation instead of evicting anyone.

`make gpu-status` shows the lock holder and VRAM. `make report` shows time and peak VRAM
per sample from `logs/inference-*.jsonl` (every run is logged with models, inputs,
config, duration, peak VRAM, outputs, success/error).

## VRAM budget: ≤ 14 GB

- `torch.inference_mode()`, batch size 1
- FP16/BF16 where the model tolerates it (see per-demo notes for exceptions)
- load models one after another and free them (`del model; torch.cuda.empty_cache()`)
- downscale inputs to what the output needs; tile large inputs
- quantize (INT8/INT4) or offload to CPU before considering a smaller model
- cache intermediate results in `data/intermediate/<demo>/<sample>/`

## Cache

A sample is skipped when its cache key matches: pipeline `VERSION`, a hash of the
pipeline's `.py` files, the bytes of every input, the config dict and the model
revisions. `FORCE=1` regenerates regardless. Changes to `pipelines/common` do not
invalidate caches — bump `VERSION` if a shared change alters outputs.

## Measured (see `make report` for current numbers)

| Demo | Models | Time / sample | Peak VRAM (torch) |
|---|---|---|---|
| count-anything | SAM 2.1 Hiera-L (fp32) → DINOv2 ViT-B/14 (fp16), sequential | 4–8 s (first sample includes model load) | ≈ 3.8 GB |
| change-detection | DINOv2 ViT-B/14 (fp16) | 2–4 s | ≈ 0.5 GB |
| image-to-3d | TRELLIS-image-large + DINOv2-reg-L + BiRefNet (child process) | 48–71 s | 8.7–10.8 GB (device peak) |
| video-manual | DINOv2 ViT-B/14 → Qwen3.5-9B (8-bit LM, child process); 4-bit NF4 breaks this model's output | 180–263 s generation per sample | 13.3 GB allocated / 13.6 GB reserved |
| product-studio | BiRefNet_HR fp16 (child process) | 6–7 s | 5.1 GB |
| find-anything | SAM 2.1 Hiera-L (fp32) → SigLIP 2 So400m (fp16) | 7–10 s | 3.8 GB |
| empty-room | Grounding DINO + SAM 2.1 + LaMa (runner) → SDXL inpainting (child process) | 82–254 s (≈ 5.6 s per SDXL job, 8–28 jobs) | runner 3.3 GB; SDXL worker 9.3 GB allocated / 10.5 GB reserved |
| pick-and-place | Isaac Sim 6.2 (PhysX on CPU, RTX rendering on the GPU; child process) | not published | not published — see `docs/demos/pick-and-place.md`, "Numbers kept internal" |
| robot-il | Isaac Sim 6.2 (PhysX CPU + RTX camera; child process) → own PyTorch behaviour-cloning training | not published | not published — see `docs/demos/robot-il.md`, "Numbers kept internal" |
| robot-rl | Isaac Sim 6.2 PhysX on the GPU (4096 environments) + PPO (rsl_rl), run by `pipelines/robot-rl/run_gpu.py`; export is CPU | not published | not published — see `docs/demos/robot-rl.md`, "Numbers kept internal" |
| anomaly-inspect | DINOv2 ViT-B/14 (fp16) + exact nearest-neighbour on a 1.0–2.3 M-patch memory kept on the GPU | 21–60 s / category | 2.9–5.0 GB |
| room-3d | gsplat 3DGS fitting, 20k steps, ≤ 200k Gaussians (child process); `room`: 30k steps, ≤ 400k | 211–244 s; `room` 298 s (fit) | 2.1 GB reserved (worker); `room` 2.9 GB |
| motion-coach | RT-DETR R50vd + ViTPose+ Huge, FP16, 115–282 frames | 17–48 s per sample incl. load | 1.9 GB |
| load-rate | SAM 2.1 Hiera-L (fp32), only when masks are not cached; geometry on CPU | 3.6–7.6 s | 3.8 GB |
| paper-to-excel | PP-OCRv5 (CPU) | 23–38 s | 0 |

Pipelines whose model runs in a child process report their own peak through `Result.peak_vram_mb`.
Exception: empty-room records the worker peak in each manifest under `data.diffusionWorker`, so `make report` shows only its runner (3.3 GB).
Other demos: see `docs/demos/<id>.md`.
