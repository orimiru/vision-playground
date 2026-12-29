# Troubleshooting

## `nvidia-smi`: "Failed to initialize NVML: Driver/library version mismatch"; torch: "Error 804: forward compatibility was attempted on non supported HW"

**Cause.** The distro upgraded the NVIDIA driver packages (user-space 580.196.07) while
the old kernel module (580.178.04) is still loaded. Seen on 2026-12-28.

**Proper fix.** Reboot (needs the machine owner; other logins on the machine are affected).

**Workaround in place (no root, no system change).** `scripts/nvidia-userspace.sh`
downloads NVIDIA's public driver package for the *loaded* module version and extracts
`libcuda`, `libnvidia-ml`, `nvidia-smi` and friends into `.tools/nvidia/<version>/`.
`orimiru_common.gpu.ensure_userspace()` re-executes the CLI with that directory on
`LD_LIBRARY_PATH`, so `make infer` and `make gpu-status` work. After a reboot the
versions match and the override switches itself off. For ad-hoc Python:
`LD_LIBRARY_PATH=$PWD/.tools/nvidia/$(cat /sys/module/nvidia/version) uv run python …`
(but GPU work belongs in `make infer`).

## Playwright WebKit: "Host system is missing dependencies"

`sudo npx playwright install-deps` is not used here. `scripts/setup-webkit-libs.sh`
unpacks the needed `.deb`s into `.tools/webkit-libs/`; `frontend/playwright.config.ts`
starts WebKit through `scripts/webkit-run.sh` when that folder exists. Run e2e through
`make e2e` (it sets `PLAYWRIGHT_SKIP_VALIDATE_HOST_REQUIREMENTS=1`).

## SAM 2 automatic mask generation misses the bottom of landscape images

transformers 5.27 `pipeline("mask-generation")` places its point grid wrongly for
non-square inputs. `pipelines/count-anything/adapter.py` pads to a square canvas and
crops the masks back. Also: bf16/fp16 breaks that pipeline's box NMS → SAM runs in fp32.

## Image-search APIs return HTTP 429 / empty results

Wikimedia Commons and Openverse throttle anonymous clients quickly, especially when
several agents search at once. Use a descriptive User-Agent, ≥ 1 s between requests, and
do sample hunting from one agent at a time. Commons CC0/PD filter: `haslicense:unrestricted`.

## e2e runs collide when several agents test at once

Use a private port: `E2E_PORT=41xx make e2e ARGS="<spec>"` — the build then goes to
`frontend/dist-e2e-41xx/` instead of the shared `dist/`.

## `ffmpeg` is not installed

`uv run --with imageio-ffmpeg python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"`
gives a static binary without touching the system.

## A dependency tries to phone home (`@mediapipe/tasks-vision` usage metrics)

tasks-vision 1.5.0 POSTs usage logs to `odml.pa.googleapis.com` (documented in its README,
no opt-out). Two layers stop it: `frontend/src/demos/motion-coach/landmarker.ts` rejects
cross-origin `fetch` while a landmarker exists, and the production build carries a
Content-Security-Policy meta tag (`frontend/vite.config.ts`, `connect-src 'self'`).
The CSP is build-only — the dev server is not covered. If a new library needs `eval`,
a CDN, or an external request, it will fail in the build: self-host it or do without.

## Console shows "Failed to load resource: 404" on a deep link

Expected. GitHub Pages (and `scripts/serve-pages.mjs`, used by e2e) answers unknown
paths with `404.html` and status 404; the SPA then renders the right page. e2e checks
for console errors should ignore that one message.

## Pipelines with generic module names

Sibling modules (`adapter.py`, `postprocess.py`…) are imported by bare name. The runner
forgets the previous pipeline's siblings before loading the next, so `make infer-all`
is safe; pytest files should load pipeline modules by path under a unique name (see
`tests/test_count_anything.py`).

## transformers tries to download "hub kernels" at model load

With the `kernels` package installed, transformers 5.27 fetches pre-compiled kernels from
the HF Hub when loading some models. Workers set `USE_HUB_KERNELS=NO` (and
`HF_HUB_OFFLINE=1` once weights are cached) — see `pipelines/video-manual/worker.py`.

## A pipeline's own virtualenv

Keep it out of the pipeline folder's hashed files: either rely on the cache digest
skipping hidden folders (`.venv`), or point `UV_PROJECT_ENVIRONMENT` at
`data/intermediate/<demo>/.venv-…` as `video-manual` does.

## A sample re-runs although nothing changed

Editing a pipeline file while its `make infer` is running stores the cache key of the
old code, so the next run is not `cached`. Run it once more; the second run is.

## WebKit e2e tests all time out on one port

WebKit refuses some ports ("Not allowed to use restricted network port 4190"). Pick
another `E2E_PORT` (4181–4189 and 4191 have worked).

## Isaac Sim finds no GPU ("No device could be created", CUDA error 804)

Same cause as the `nvidia-smi` mismatch above. Run
`pipelines/pick-and-place/stage_nvidia_userspace.sh` once: it stages the CUDA and Vulkan
libraries matching the loaded kernel module under `.tools/nvidia/<version>-full/`, and
`isaac_env.driver_env()` points Kit at them. Nothing is installed system-wide.

## `make infer DEMO=pick-and-place` stops with "simulation finished and cached"

Intended: pass 1 simulates, pass 2 exports, so that Isaac's runtime does not land in the
published manifest (`generation.durationSec`). Run it again. (TASKS P2-09.)

## Several Isaac Sim processes at once stall at start-up

With four parallel Kit workers, three sat at high CPU after "app ready" and never ran an
episode (cause not found). Run one Isaac worker at a time (`WORKERS = 1` in
`pipelines/robot-il/job.py`). The first Kit start of a fresh venv also takes minutes
(shader cache); later starts are fast.

## Isaac Sim: GPU PhysX with many cloned environments is far slower than expected

Cause: every step copies each body's pose to Fabric/USD. When nothing is rendered, pass
the Kit arguments listed in `pipelines/robot-rl/sim_worker.py` (`--/physics/updateToUsd=false`
and the related `fabricUpdate…` switches).

## Isaac Sim: cloned fixed-base arms all sit at environment 0; joints become NaN

The URDF's fixed base joint is not shifted per clone. Clone with all environments
co-located and separated by environment id (`replicate_physics=True, enable_env_ids=True`),
as `pipelines/robot-rl/sim_worker.py` does.

## `make infer DEMO=robot-rl` reports "blocked: missing input …/eval.npz"

Intended: this pipeline only exports. Run `pipelines/robot-rl/run_gpu.py train`, then
`evaluate`, then `stress` first (each takes the GPU lock; training resumes from its
latest checkpoint).

## Building a CUDA extension without a system CUDA toolkit

Install `nvidia-cuda-nvcc`, `nvidia-cuda-crt` and `nvidia-nvvm` from PyPI, all pinned to
the same 13.0.x (a newer nvvm gives "ptxas: Unsupported .version"; a newer crt gives
"`__cudaLaunch` was not declared"). `pipelines/room-3d/worker.py: ensure_toolkit()`
stages a `CUDA_HOME` of symlinks under `.tools/cuda/13.0`. gsplat 1.5.3 also needs
`packaging`, which it does not declare.

## `make new-demo NAME=x` says "already exists"

It refuses when either `pipelines/x/` or `frontend/src/demos/x/` exists. Scaffold first,
or create the missing folder by hand from the template.

## `make infer DEMO=load-rate` reports "blocked: missing evaluation.json"

Run `pipelines/load-rate/generate_scenes.py` and then `evaluate.py` first. The pipeline
takes the GPU lock only when the SAM mask cache under `data/intermediate/load-rate/` is
missing.
