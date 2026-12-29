# Orimiru — Vision Playground

**Weaving perspectives into clarity.** / 視点を織り重ね、世界を鮮明に。

An interactive computer-vision playground: count, measure, compare and read the visual
world, hands-on, in the browser. Heavy models run ahead of time on a single local GPU;
the site itself is static files, so it stays online with no server and no running cost.

[日本語 README](README.ja.md)

## Try it

**<https://orimiru.github.io/vision-playground/>** — nothing to install; works on a phone.

<a href="https://orimiru.github.io/vision-playground/"><img src="docs/assets/qr-site.png" width="160" alt="QR code for https://orimiru.github.io/vision-playground/"></a>

Scan with a phone camera to open the site.

> Status: published, still in development. See [docs/STATUS.md](docs/STATUS.md) for what
> actually works today — demos marked "beta" on the site are not finished, and no demo has
> been checked on a real iPhone yet.

## Demos

| # | Demo | What it does |
|---|---|---|
| 01 | Count Anything | Tap one object, count all similar ones |
| 02 | Spot the Difference | Find what changed between two photos |
| 03 | Empty Room AI | Remove furniture from a room photo |
| 04 | Video to Manual | Turn a work video into an illustrated procedure |
| 05 | Measure Anything | Tap two points, get the real-world distance |
| 06 | Paper to Excel | Paper forms to an editable spreadsheet |
| 07 | Find Anything | Search objects in an image with words |
| 08 | Product Studio | Product photos for e-commerce from a snapshot |
| 09 | Motion Coach | Real-time pose estimation on your own device |
| 10 | Image to 3D | A 3D object from a single image |

Every demo states how its results are produced: **Precomputed AI Results**,
**Interactive Analysis** (computed live in your browser from stored results) or
**On-device AI** (a model running on your device). Nothing is sent to a server.

## How it works

```
local RTX 5080  ──►  pipelines/<demo>  ──►  frontend/public/demos/<demo>/<sample>/
 (offline)            SAM, DINOv2, OCR…      manifest.json + compact assets
                                                      │
                                    static site (GitHub Pages) ──► your browser
```

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start

Requirements: Linux, `make`, `curl`, [uv](https://docs.astral.sh/uv/). For inference: an
NVIDIA GPU (the project targets one RTX 5080, 16 GB). Node.js is installed into the
project folder by the setup script — nothing global is touched.

```bash
make setup     # Node → .tools/, npm ci, Python env (uv), Playwright browsers
make doctor    # environment report
make dev       # http://127.0.0.1:5173
```

The repository already contains the generated demo assets, so the site runs without a GPU.

## Commands

| Command | |
|---|---|
| `make dev` / `make build` / `make preview` | develop / production build / serve the build |
| `make test` | unit tests (pytest + Vitest) |
| `make e2e` | Playwright end-to-end tests, Chromium + WebKit, desktop + mobile (`ARGS="…"` to filter) |
| `make lint` / `make typecheck` / `make check` | ruff + oxlint / tsc strict / everything CI runs |
| `make infer DEMO=<id>` | run a demo's pipeline; add `SAMPLE=<id>` for one sample, `FORCE=1` to ignore the cache |
| `make infer-all` | run every pipeline, skipping samples that are up to date |
| `make export DEMO=<id>` | alias of `infer` (export is its last step; cached inference is reused) |
| `make test-demo DEMO=<id>` | tests of one demo |
| `make new-demo NAME=<id>` | scaffold a new demo |
| `make status` | what exists on disk per demo |
| `make gpu-status` | GPU lock holder and VRAM |
| `make assets-check` | validate manifests, files and size budgets |
| `make report` | inference time and peak VRAM per sample |
| `make build-pages` | build for the GitHub Pages subpath |

## Repository layout

```
frontend/     React + TypeScript + Vite + Tailwind static site
pipelines/    offline inference pipelines (+ common GPU lock, cache, export)
schemas/      asset manifest schema shared by Python and TypeScript
tests/        pytest          scripts/   setup and tooling
docs/         project documentation
```

## Documentation

Start with [AGENTS.md](AGENTS.md) (project rules) and [docs/STATUS.md](docs/STATUS.md)
(where work stands). Then: [ARCHITECTURE](docs/ARCHITECTURE.md) ·
[ADDING_A_DEMO](docs/ADDING_A_DEMO.md) · [DEVELOPMENT](docs/DEVELOPMENT.md) ·
[GPU_GUIDE](docs/GPU_GUIDE.md) · [MODEL_REGISTRY](docs/MODEL_REGISTRY.md) ·
[DATA_REGISTRY](docs/DATA_REGISTRY.md) · [LICENSE_AUDIT](docs/LICENSE_AUDIT.md) ·
[DEPLOYMENT](docs/DEPLOYMENT.md) · [TROUBLESHOOTING](docs/TROUBLESHOOTING.md).

## Licences

Models, datasets and sample images each keep their own licence; every one used is listed
in [docs/LICENSE_AUDIT.md](docs/LICENSE_AUDIT.md). The licence of this repository's own
code has not been chosen yet.
