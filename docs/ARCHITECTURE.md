# Architecture

```
            offline, on the one local GPU                      │   online: static files only
                                                               │
 data/raw/<demo>/ ──► pipelines/<demo>/pipeline.py             │
                        │   (run by orimiru_common.pipeline)   │
                        │   GPU lock · cache key · timing      │
                        ▼                                      │
        frontend/public/demos/<demo>/<sample>/                 │      GitHub Pages
          manifest.json  (schema v1, validated)   ─────────────┼──►  browser
          image.webp, *.f16, *.json, *.glb, *.mp4              │       ├─ loads manifest + assets
        frontend/public/demos/<demo>/samples.json              │       ├─ Interactive Analysis (JS)
                                                               │       └─ On-device AI (wasm/WebGL)
```

There is no server-side code at runtime. A demo is one of three honest modes, shown as
badges: **Precomputed AI Results**, **Interactive Analysis**, **On-device AI**.

## Frontend

- `src/lib/registry.ts` discovers demos with `import.meta.glob`: `metadata.ts` eagerly
  (tiny), `Demo.tsx` as one lazy chunk per demo. The home page loads no demo code or data.
- `src/pages/DemoPage.tsx` owns everything generic: sample index + manifest loading and
  validation, `?sample=` state, loading/error/retry, error boundary, and the standard page
  frame (`DemoLayout`). A demo only implements its interaction.
- `src/lib/manifest.ts` is the Zod mirror of `schemas/manifest.schema.json`.
- Routing: `BrowserRouter` with `basename = import.meta.env.BASE_URL`; the build copies
  `index.html` to `404.html` so deep links work on GitHub Pages (ADR 0001).
- i18n: site strings in `src/i18n/locales`, demo strings in each demo's `locales/`, merged
  under `demos.<id>`; language from `?lang=`, then localStorage, then the browser.

## Pipelines

`orimiru_common` provides: `gpu.py` (machine-wide flock, single-allowed-GPU selection, VRAM
checks), `cache.py` (content-addressed keys), `export.py` (`AssetWriter`, manifest
validation, `samples.json`), `pipeline.py` (the runner), `cli.py` (Makefile entry points).

Runner guarantees, per sample: inputs exist → cache key from (pipeline version, pipeline
source, input bytes, config, model revisions) → skip if fresh → take GPU lock if needed →
run into a temp dir → validate manifest and files → atomically swap into `public/` →
append a record to `logs/inference-<demo>.jsonl`. A failing sample never leaves a
half-written folder and never stops the other samples.

## Manifest (schema v1)

One per sample. Fields: `schemaVersion`, `demoId`, `sampleId`, `title{ja,en}`,
`inferenceMode`, `source` (origin, description, license…), `models[]` (name, role, pinned
revision, license), `generation` (pipeline, version, time, `dataKind`, device, duration,
peak VRAM), `conventions`, `assets{}` (path, kind, dtype, shape, bytes), `license`, and a
free `data` object validated by the demo itself.

Conventions that hold everywhere:

- Pixel coordinates: origin top-left, x right, y down.
- Binary arrays: little-endian, C-order (row-major); dtype and shape are in the manifest.
- Anything else (units, bbox format, matrix direction, depth scale) is written in
  `conventions.notes` by the pipeline and documented in `docs/demos/<id>.md`.

Drift between Python and TypeScript is caught three ways: both validate the shared
fixtures in `schemas/fixtures/`; the runner validates before publishing; `make
assets-check` validates everything on disk and the size budgets.

## Swapping a model

Model-specific code lives in the pipeline's adapter module. As long as the exported
assets keep their format, the frontend does not change. Bump `VERSION` (or the revision
in `MODELS`) and the cache invalidates itself.
