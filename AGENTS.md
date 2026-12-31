# Orimiru — rules for coding agents (canonical)

This file is the single source of truth for project rules. `CLAUDE.md` only points here.
Read it at the start of every session, then `docs/STATUS.md` and `docs/TASKS.md`.

## What this is

Orimiru (織る + 見る) — an interactive Computer Vision playground. Heavy models run
**offline on one local GPU**; the public site is **fully static** (GitHub Pages),
replaying precomputed results or running small models in the visitor's browser.
Primary audience: non-engineers at networking events, on an iPhone. Success = they ask
"could this work for my business?". Details: `docs/PROJECT.md`.

## Hard constraints (never negotiable)

1. **Compute**: only this PC — the single project GPU (16 GB), local CPU/RAM/disk, and the
   visitor's browser. If another GPU is detected, do not use it.
2. **Forbidden — do not connect to, configure, read credentials for, or submit jobs to**:
   AWS (EC2/S3/Lambda/SageMaker…), GCP, Azure, any employer/on-prem server, GPU cluster,
   Kubernetes, Slurm, company network/GitHub/storage, RunPod, Modal, Colab, any external
   GPU service, any external inference API, any paid cloud service. Do not read existing
   `~/.aws`, `~/.ssh`, or other credentials even if present. Lack of compute is never a
   reason to use them — shrink the model, quantize, tile, or mark the task BLOCKED.
3. **Allowed external services**: personal GitHub (+ Pages, Actions for light build/test/
   deploy only — no inference or training in CI), Hugging Face public model downloads,
   public datasets/repos/papers/docs, npm, PyPI.
4. **Separation from employment**: no employer code, data, images, models, documents,
   accounts or credentials. Never state the developer's employer anywhere in the repo or site.
   The developer is named and linked to their personal site (`site.author`, owner's decision
   2026-12-31); that is the only personal detail here besides the contacts in `site.ts`.
5. **Static site**: no backend, database, API keys, auth, or analytics. Must work with
   this PC switched off. Target running cost: ¥0.
6. **Honesty in the UI**: label every demo `Precomputed AI Results` / `Interactive Analysis`
   / `On-device AI` truthfully. Never present precomputed output as live inference, nor
   placeholder/manual data as model output (`generation.dataKind` in the manifest).
7. **Licenses**: only assets/models whose commercial-use and redistribution terms are
   verified and recorded (`docs/LICENSE_AUDIT.md`, `MODEL_REGISTRY.md`, `DATA_REGISTRY.md`).
   Unknown terms → not published. No copyrighted characters.
8. **Git**: `git config --local` only (never `--global`); remote is
   `git@github.com:orimiru/vision-playground.git`, branch `main`; do not touch other repos'
   remotes or SSH config; never use an employer account/identity. **Do not push, publish
   Pages, or make the repo public without an explicit instruction from the owner.**
   Develop on the `dev` branch (owner's rule, 2026-12-29): `main` is what the live site is
   deployed from, so new work is committed to `dev` and reaches `main` only when the owner
   says so. Since 2026-12-31 a push to `main` is published automatically once CI
   passes — never commit unfinished work to `main`.
9. **Contacts**: only what is set in `frontend/src/config/site.ts`. Never invent addresses.
10. Do not report something as working unless it was actually run and checked.
11. **No hardware in public material** (owner's rule, 2026-12-30): do not name the GPU model
    or the machine on the site, in shipped data (`manifest.json` records only `cuda` / `cpu`) or
    in these documents, and do not describe where inference ran ("local PC", "local GPU") in
    site copy — say it was computed in advance. Timings may say "a single consumer GPU (16 GB)".

## Layout

```
frontend/            React + TS + Vite + Tailwind static site
  src/demos/<id>/    one self-contained module per demo (auto-discovered)
  public/demos/<id>/<sample>/   published, optimized assets + manifest.json (tracked)
pipelines/common/orimiru_common/   GPU lock, cache, runner, export, CLI
pipelines/<id>/pipeline.py         offline pipeline per demo
schemas/             manifest JSON Schema + fixtures shared by Python and TS tests
tests/               pytest         scripts/   setup, doctor, scaffolding
docs/                everything else (see below)
data/ models/ outputs/ logs/ .tools/ .venv/     git-ignored
```

## Commands (`make help`)

`make setup` · `make doctor` · `make dev` · `make build` · `make preview` · `make test` ·
`make e2e` · `make lint` · `make typecheck` · `make check` · `make status` ·
`make gpu-status` · `make assets-check` · `make report` ·
`make infer DEMO=<id> [SAMPLE=<id>] [FORCE=1]` · `make infer-all` ·
`make test-demo DEMO=<id>` · `make new-demo NAME=<id>`

Node is project-local in `.tools/` (the Makefile puts it on PATH; outside make use
`export PATH=$PWD/.tools/node/bin:$PATH`). Python runs through `uv run`.

## GPU rules

- All GPU work goes through `orimiru_common.gpu.gpu_job` (the runner does this when a
  pipeline sets `NEEDS_GPU = True`). One job at a time, machine-wide flock.
- Never kill another process to free the GPU. While waiting, do CPU/frontend work.
- Target ≤ 14 GB VRAM: FP16/BF16, `torch.inference_mode()`, batch 1, load models
  sequentially, tile, offload. Details and measured numbers: `docs/GPU_GUIDE.md`.
- Subagents must not run GPU jobs outside this mechanism.

## Conventions

- TypeScript strict; no `any`; UI strings live in locale JSON (`src/i18n/locales`, or
  `src/demos/<id>/locales`) in **both ja and en** — not inline in components.
- Reuse `src/components/*` (ImageStage, BeforeAfterSlider, Controls, States…) before
  writing new UI. Use design tokens from `src/styles/index.css` (`docs/DESIGN_SYSTEM.md`).
- A demo never imports another demo. Shared code moves to `src/lib` or `src/components`.
- Frontend depends on the manifest/asset format only, never on a specific model.
- Mobile first: design at 390 px, tap targets ≥ 44 px, no hover-only affordances.
- Python: ruff-clean, type hints, pure functions for geometry/postprocessing so they are
  unit-testable without a GPU.
- Add dependencies sparingly; `package.json`/lockfiles are edited by one agent at a time.
- Avoid speculative abstraction and empty placeholder directories.

## Testing

Unit: `make test` (pytest + Vitest). E2E: `make e2e` (Playwright; Chromium + WebKit;
390×844, 430×932, 768×1024, 1440×900). Every demo ships Vitest tests for its pure logic
and an e2e spec for its main interaction. Model output must be **looked at** (overlay
renders in `outputs/`), not just produced. Real-device Safari status is tracked in
`docs/STATUS.md` — emulated WebKit is not a real iPhone.

## Session start

1. Read this file, `docs/STATUS.md` and `docs/TASKS.md`.
2. `make doctor` and `make gpu-status`.
3. Pick the top unblocked task from `docs/TASKS.md`.

## Session end (or before a long pause / context compaction)

1. `make check` (and `make e2e` if UI changed); record the result.
2. Update `docs/STATUS.md` (state, last test results), `docs/TASKS.md` (open work, next steps), `CHANGELOG.md` (what was completed). One fact lives in one file.
3. Commit locally on `dev` in small feature-sized commits. Do not push.

## Where things are documented

| Need | File |
|---|---|
| Mission, audience, priorities | `docs/PROJECT.md` |
| Architecture, data flow, schema | `docs/ARCHITECTURE.md` |
| Add a demo end to end | `docs/ADDING_A_DEMO.md` |
| Per-demo page/content spec | `docs/DEMO_SPEC.md`, `docs/demos/<id>.md` |
| Dev environment, toolchain versions | `docs/DEVELOPMENT.md` |
| GPU lock, VRAM, measured timings | `docs/GPU_GUIDE.md` |
| Models / data / licenses | `docs/MODEL_REGISTRY.md`, `docs/DATA_REGISTRY.md`, `docs/LICENSE_AUDIT.md` |
| Design tokens and components | `docs/DESIGN_SYSTEM.md` |
| Deploy to GitHub Pages | `docs/DEPLOYMENT.md` |
| Current state / open tasks / next steps | `docs/STATUS.md`, `docs/TASKS.md` |
| Plans | `docs/ROADMAP.md` |
| Decisions and their reasons | `docs/decisions/` |
| Known problems and fixes | `docs/TROUBLESHOOTING.md` |
| Customer-interview template | `docs/PRODUCT_DISCOVERY.md` |
