# Development

## The project GPU (local setting)

The name of the one GPU the pipelines may use is not in the repository. Write part of the
device name on one line into `gpu.local` at the repo root (git-ignored), or set
`ORIMIRU_ALLOWED_GPU`. Without it no GPU job starts. `make gpu-status` shows which detected
device is allowed.

## Machine (audited 2026-12-28)

| | |
|---|---|
| OS | Ubuntu 22.04.5 LTS, kernel 6.8 |
| CPU / RAM | Intel Core Ultra 9 285 (24 threads) / 125 GiB |
| GPU | one NVIDIA consumer GPU, 16 GB (the only GPU that may be used) |
| Driver | kernel module 580.178.04; system user-space 580.196.07 (mismatch until reboot — see TROUBLESHOOTING) |
| Disk | 1.4 TB free |

## Toolchain (pinned by lockfiles)

| Tool | Version | Where |
|---|---|---|
| Node.js | v26.15.1 LTS (`.node-version`) | `.tools/node/` — project-local, git-ignored |
| npm deps | `frontend/package-lock.json` | React 19, Vite 8, TypeScript 7, Tailwind 4, Vitest 5, Playwright 1.66 |
| Python | 3.12 (`.python-version`), managed by uv | `.venv/` |
| PyTorch | 2.14.1+cu130 (`uv.lock`) | CUDA 13.0 wheels from `download.pytorch.org/whl/cu130` |

Why cu130: Blackwell (sm_120) needs CUDA ≥ 12.8 builds, and driver branch 580 is the
baseline for CUDA 13.0. `torch.cuda.get_arch_list()` includes `sm_120`. Re-check the
PyTorch install matrix before bumping.

Nothing is installed globally: no `npm -g`, no `sudo apt`, no global git config.

## Setup

```bash
make setup     # Node → .tools/, npm ci, uv sync, Playwright browsers, WebKit libs → .tools/
make doctor    # read-only environment report
make dev       # http://127.0.0.1:5173
```

Outside `make`, put Node on PATH: `export PATH=$PWD/.tools/node/bin:$PATH`.

## Everyday commands

See `make help`. Typical loops:

```bash
make infer DEMO=count-anything            # cached unless inputs/config/model/code changed
make infer DEMO=count-anything FORCE=1    # regenerate
make assets-check && make report          # validate assets; time + peak VRAM per sample
make test                                 # pytest + vitest
make e2e ARGS="count-anything"            # Playwright, 4 browser profiles
E2E_PORT=4181 make e2e ARGS="..."         # parallel-safe: own port and build folder
SHOTS=1 make e2e ARGS="shots"             # review screenshots → outputs/screenshots/
make check                                # lint + typecheck + test + assets-check + build
```

## Per-pipeline Python environments

The root environment covers torch/transformers/OpenCV. When a model's dependencies
conflict with it, the pipeline gets its own uv project inside `pipelines/<id>/` and its
`run()` calls a worker script there with `uv run --project pipelines/<id> …`
(example: `paper-to-excel`). The runner, GPU lock, cache and manifest stay shared.

## Model weights and raw data

`use_local_model_cache()` points `HF_HOME`/`TORCH_HOME` at `models/` (git-ignored).
Raw inputs live in `data/raw/<demo>/` and are reproducible from a fetch/generate script
next to each pipeline. Only optimized assets under `frontend/public/demos/` are tracked.
