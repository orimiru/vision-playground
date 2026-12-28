# Adding a demo

A demo is two self-contained folders plus generated assets. Nothing else is edited:
the registry, router, Playground grid, i18n and `make infer-all` all discover it.

```
frontend/src/demos/<id>/        metadata.ts, Demo.tsx, locales/{ja,en}.json, *.test.ts
pipelines/<id>/pipeline.py      offline pipeline (omit for purely on-device demos)
frontend/public/demos/<id>/     samples.json + <sample>/manifest.json + assets (generated)
```

`make new-demo NAME=<id>` scaffolds the first two.

## 1. Frontend module

**`metadata.ts`** — default-export a `DemoMetadata` (`src/types/demo.ts`). `id` must equal
the folder name. `inferenceModes` must be truthful. `hasSamples: true` means
`public/demos/<id>/samples.json` exists. Use `status: 'planned'` until real results exist
(the page then shows "coming soon" instead of the demo).

**`Demo.tsx`** — default-export a component taking `DemoProps`:

```ts
{ manifest?: Manifest; assetBase: string }   // assetBase ends with "/"
```

`DemoPage` has already fetched and validated `samples.json` and the selected sample's
`manifest.json`, renders the sample selector, a loading state, an error state with retry,
and an error boundary. The component is re-mounted (`key`) when the sample changes, so
local state resets for free. Inside `Demo.tsx`:

- resolve files with `assetBase + manifest.assets.<key>.path`
- fetch with `fetchBinary` / `fetchJson` / `loadImage` from `@/lib/assets`
  (throwing inside an effect? catch and render `<ErrorState>`; throwing during render is
  caught by the boundary)
- decode typed arrays with `typedArrayFor(entry, buffer)` — it checks dtype and shape
- validate `manifest.data` with your own Zod schema in `types.ts`
- build UI from `@/components`: `ImageStage` (pinch-zoom, pan, tap → image pixels),
  `BeforeAfterSlider`, `ParameterSlider`, `Segmented`, `ResetButton`, `Stat`,
  `DownloadButton`, `FullscreenButton`, `LoadingState`, `ErrorState`
- keep pure logic (scoring, geometry, export) in plain `.ts` files with Vitest tests
- release what you allocate (object URLs, WebGL resources, camera streams, workers) in
  effect cleanups

**`locales/ja.json` and `en.json`** — same keys in both. The page frame reads:

```jsonc
{
  "title": "…", "tagline": "one sentence a non-engineer gets in 3 seconds",
  "howToUse": ["step", "step"],
  "howItWorks": [{ "title": "…", "body": "…" }],
  "useCases": [{ "industry": "…", "body": "…" }],
  "tech": ["bullet", "bullet"],
  "limits": ["honest limitation", "…"],
  "ui": { "…": "strings used inside Demo.tsx → t('demos.<id>.ui.…')" }
}
```

## 2. Pipeline

`pipelines/<id>/pipeline.py` implements the contract in
`pipelines/common/orimiru_common/pipeline.py`:

```python
VERSION = "1"            # bump when output semantics change (invalidates cache)
NEEDS_GPU = True         # runner then takes the machine-wide GPU lock
NEED_FREE_MB = 6000      # optional: refuse to start with less free VRAM
MODELS = [{"name": "...", "role": "...", "revision": "<commit sha>", "license": "...", "url": "..."}]

def list_samples() -> list[Sample]: ...
def run(sample: Sample, out: AssetWriter, ctx: RunContext) -> Result: ...
```

- Put raw inputs in `data/raw/<id>/` (git-ignored) with a fetch/generate script next to
  the pipeline so they are reproducible; list them in `Sample.inputs` (hashed for cache).
- Write outputs only through `out` (`out.image`, `out.array`, `out.json`, `out.file`).
  Name the sample thumbnail asset `thumbnail` (≈ 320 px WebP) — the selector uses it.
- Return `Result(data_kind=…)` honestly: `model-output`, `classical-cv`,
  `manual-annotation`, `ground-truth` or `placeholder`.
- Record coordinate conventions in `Result.notes` (units, bbox format, matrix order,
  depth scale). Pixel coords are always origin top-left.
- Pin model revisions (commit SHA), load with FP16/BF16 under `torch.inference_mode()`.
- Split into small modules beside `pipeline.py` when it grows: `adapter.py` (model
  loading/inference behind a model-agnostic function), `postprocess.py` (pure, tested),
  `visualize.py` (debug overlays to `outputs/<id>/`). Do not add layers you do not need.

Run: `make infer DEMO=<id>` (cached; `FORCE=1` to regenerate), then `make assets-check`.

## 3. Verify (Definition of Done)

- [ ] real inference ran and the output was inspected visually (`outputs/<id>/`)
- [ ] ≥ 3 samples where feasible; sample switching works
- [ ] interaction works with touch at 390 px; ja + en complete
- [ ] How-it-works, use cases, tech details, limitations written
- [ ] loading-failure path shows the error state
- [ ] models in `docs/MODEL_REGISTRY.md`, data in `docs/DATA_REGISTRY.md`, licenses in
      `docs/LICENSE_AUDIT.md`, notes in `docs/demos/<id>.md`
- [ ] Vitest for pure logic, pytest for postprocessing, e2e spec for the main interaction
- [ ] `make check` and `make e2e` pass; `docs/STATUS.md` row updated truthfully
