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
| 01 | Empty Room AI | Tap furniture in a photo of a lived-in room to remove it and see the room empty. |
| 02 | AI-built CAD Parts | From a written request, an AI agent builds a 3D CAD part whose dimensions you can still change. |
| 03 | Teach a Robot by Showing | Show a robot arm some demonstrations and it learns to sort from camera images alone. See how the success rate changes with the number of demonstrations — replayed from recorded simulations. |
| 04 | Image to 3D | From a single photo, AI builds a 3D model you can spin with your finger. |
| 05 | Inspection that learns from good products only | An AI that has only ever seen good products finds scratches, chips and stains it was never shown. |
| 06 | Load Rate | How full is the truck bed or roll cage? Measured by camera, as a number. |
| 07 | Product Studio | An everyday snapshot becomes a shop-ready product image — just pick a background. |
| 08 | Pick and Place | A camera finds objects and measures their size and orientation; a robot arm picks them up and sorts them — replayed from a recorded simulation. |
| 09 | Robot RL | Watch a robot arm learn to grasp and lift by trial and error alone — no demonstrations — and compare it at each stage of training. |
| 10 | Paper to Excel | Snap a paper form with your phone. AI reads the table and turns it into a spreadsheet you can edit. |
| 11 | Measure Anything | Tap two points on a photo and get the real-world length or area. |
| 12 | Find Anything | Pick a word. The places in the photo that match it light up. |
| 13 | Spot the Difference | From two photos taken on different days, AI finds what was added, removed or moved. |
| 14 | Count Anything | Tap one object. Every similar object is found and counted. |
| 15 | Room 3D (beta) | A few hundred photos taken while walking become a 3D model of the space that you can look around in. |
| 16 | Motion Coach (beta) | AI reads a person's movement from video and turns it into numbers: joint angles, repetitions, tempo and time spent in each posture. |
| 17 | Video to Manual (beta) | AI watches a work video with no captions and no sound, and drafts the procedure. |

Every demo states how its results are produced: **Precomputed AI Results**,
**Interactive Analysis** (computed live in your browser from stored results) or
**On-device AI** (a model running on your device). Nothing is sent to a server.

## How it works

```
local GPU       ──►  pipelines/<demo>  ──►  frontend/public/demos/<demo>/<sample>/
 (offline)            SAM, DINOv2, OCR…      manifest.json + compact assets
                                                      │
                                    static site (GitHub Pages) ──► your browser
```

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start

Requirements: Linux, `make`, `curl`, [uv](https://docs.astral.sh/uv/). For inference: an
NVIDIA GPU (the project targets one 16 GB GPU). Node.js is installed into the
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
