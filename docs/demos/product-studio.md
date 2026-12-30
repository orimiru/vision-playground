# Product Studio

Turn an ordinary snapshot of a product into listing-ready images: the product is cut out
offline, and background, shadow, placement and export are composed live in the browser.

**What is and is not done to the product.** Only: cut-out (alpha matte), colour
decontamination of semi-transparent edge pixels, and geometric transforms (move, scale,
rotate). No generative repainting, no relighting, no text changes. Opaque pixels of the
cut-out are the photo's own pixels (asserted bit-for-bit in `tests/test_product_studio.py`
before resampling/WebP encoding).

## Pipeline (`pipelines/product-studio/`)

| File | Role |
|---|---|
| `pipeline.py` | orchestration, export, manifest data |
| `worker.py` | matting models, run as a subprocess in this folder's own uv env (`pyproject.toml`, `uv.lock`, `.venv/`: root torch build + timm, kornia, einops) |
| `models.json` | candidate models with pinned revisions |
| `ps_matte.py` | pure post-processing (numpy/OpenCV), unit-tested |
| `ps_visualize.py` | review sheets → `outputs/product-studio/` |
| `samples.json`, `fetch_samples.py` | sample provenance and download |

1. Load the photo, apply EXIF orientation and the optional per-sample crop, downscale to
   ≤ 2048 px (working resolution).
2. **Matte** — BiRefNet_HR at 2048 × 2048, FP16, `sigmoid` of the last output, resized back.
3. **Choke** (`ps_matte.choke`, σ = 1.2 px) — Gaussian-blur the matte and remap
   [0.5, 1] → [0, 1]. Pulls the nearly binary edge ≈ 1 px inwards (dropping the outermost
   pixel the lens already mixed with the old background) and leaves an antialiased ramp.
4. **Clean** — snap α < 0.02 → 0 and α > 0.985 → 1; drop detached islands smaller than
   2 % of the largest component.
5. **Edge colour decontamination** — foreground colour estimation by two passes of
   *Blur Fusion* (Forte & Pitié, "Approximate Fast Foreground Colour Estimation", ICIP 2021):
   F and B are estimated as α-weighted (resp. (1−α)-weighted) box-filtered means, then
   `F ← F̄ + α·(I − α·F̄ − (1−α)·B̄)`; first with radius 4.5 % of the long side, then 6 px.
   Where α ≥ 0.985 the photo's pixel is written back unchanged, so the estimate only
   affects the edge ramp.
6. Crop to the tight bbox + 6 px margin; area-resample to ≤ 1200 px **on premultiplied
   colour** (never upscaled).
7. Geometry for the browser: per-band contact line (lowest opaque point in 48 vertical
   bands), footprint (bands within 3.5 % of the lowest point), convex hull (≤ 40 points).
8. Export `original.webp` (≤ 1200 px, q80), `cutout.webp` (RGBA, straight alpha, q86,
   alpha_quality 92), `thumb.webp`; conventions are in the manifest's `conventions.notes`.

Shadows and backgrounds are **not** precomputed: the browser renders them from the alpha
of `cutout.webp` plus the contact line / hull.

### Model comparison (2026-12-28/29, visual only)

All four candidates ran on the same photos via `PRODUCT_STUDIO_COMPARE=1 make infer
DEMO=product-studio FORCE=1` (review sheets: `outputs/product-studio/<sample>-compare.jpg`,
100 % edge crops on black and white). There are no ground-truth mattes for these photos, so
**quality was judged by eye only**; no SAD/MSE numbers are claimed.

| Candidate | Weights licence (model card) | Revision | Peak VRAM¹ | Inference² | Observations |
|---|---|---|---|---|---|
| `ZhengPeng7/BiRefNet` @1024 | MIT | `ee8863f3d5a4…` | 1.6 GB | 0.45 s | correct objects; edges slightly coarser (lace ends, pot lid) |
| **`ZhengPeng7/BiRefNet_HR` @2048 — chosen** | MIT | `076862d28815…` | 5.1 GB | 0.26 s | cleanest and most robust: closed handles, laces, both glass bottles, no shadow leakage |
| `ZhengPeng7/BiRefNet_HR-matting` @2048 | MIT | `235c7cfcaf92…` | 5.1 GB | 0.26 s | softer edges, but: dropped the clear glass bottle entirely, kept a table reflection, leaked the pot's ground shadow, blurry hole inside a mug handle, kept steam but lost part of a handle (early test photo) |
| BiRefNet_HR → trimap → `hustvl/vitmatte-base-composition-1k` | Apache-2.0 | `bf486d01a7d9…` | 9.1–9.3 GB at ≤ 2.4 MP; **OOM at 2048 × 1713** | 0.24 s | no visible gain on hard-edged products, some fringes at the pot base; memory-hungry (global attention), input had to be capped at 2.4 MP |

¹ `torch.cuda.max_memory_allocated` inside the worker process. ² forward pass only, model
already loaded, project GPU, FP16 (ViTMatte under autocast).

Not evaluated: BRIA RMBG-1.4/2.0 (non-commercial without a paid licence — excluded by
rule), U²-Net / IS-Net / InSPyReNet as the offline model (would need vendored model code; the `1038lab/inspyrenet`
mirror on Hugging Face has no licence field), SAM 2.1 box prompt (BiRefNet_HR already
selected the right object on every sample).

Licence notes: the BiRefNet model cards and GitHub repository state MIT for code and
weights. The model code is loaded from the Hugging Face repo (`trust_remote_code=True`) at
the pinned commit. ViTMatte's card says Apache-2.0 but it was trained on Adobe
Composition-1k, whose data licence is restrictive — one more reason it is only a comparison
baseline here and not used for published assets.

### Measured (chosen model, `make infer DEMO=product-studio`)

- Per sample 5.8–6.7 s wall time in the runner; of that the worker subprocess is ≈ 3.6 s
  (interpreter + model load + 0.64 s first-call inference), the rest is CPU post-processing
  and WebP/PNG encoding. First ever run adds the weight download.
- Peak VRAM **5.14 GB** (torch, measured in the worker and stored in
  `manifest.data.worker.peakVramMb`). `make report` shows `-` for this demo because the
  runner only sees torch in its own process — see "Shared-code gaps".
- Second run: all four samples `cached`.

## Samples

All from StockSnap; each photo page states "CC0" for the image (checked again by
`fetch_samples.py`, which refuses to download if the page no longer says CC0 by the recorded
author). Site licence page: <https://stocksnap.io/license>.

| id | Photo page | Author | Licence | Crop | Cut-out |
|---|---|---|---|---|---|
| `sneakers` | <https://stocksnap.io/photo/sneakers-shoes-U20YIXFQBC> | Kristin Hardwick | CC0 1.0 | – | 1200 × 587 |
| `mug` | <https://stocksnap.io/photo/work-desk-9DKMNK4GAG> | Kristin Hardwick | CC0 1.0 | to the mug | 1086 × 1132 |
| `bottle` | <https://stocksnap.io/photo/colored-bottles-GKR7IL8PZO> | The World is a Stage | CC0 1.0 | to the bottles | 635 × 1200 |
| `coffee-pot` | <https://stocksnap.io/photo/table-bench-YOIWUBO1MI> | Michal Parzuchowski | CC0 1.0 | – | 989 × 1084 |

Rejected during selection: a red insulated bottle (legible brand lettering on the lid
band), boots with a maker's label, a mug with printed lettering, photos credited to "Burst"
(own licence upstream), museum object photos (not "everyday snapshots").
Wikimedia Commons and Openverse were throttled (HTTP 429 / 10 searches per day) while other
agents were searching, which is why all four come from one site.

## Visual quality (honest)

Checked on `outputs/product-studio/<sample>-birefnet-hr.jpg` (working resolution, 100 %
crops, with and without decontamination) and `<sample>-published.jpg` (the WebP decoded
again, on black / white / checkerboard).

- `sneakers`: laces, eyelets and the sole tread are clean. White-on-light original; no halo
  seen on black.
- `mug`: handle hole is open and clean. Before the choke step a thin bright rim of the white
  desk was visible along the handle on black; after it, not visible at 100 %.
- `coffee-pot`: spout, lid knob and thin handle are clean. A thin dark band under the base
  (contact shadow of the original bench) remains part of the cut-out. The pot is tilted in
  the original photo; the tilt slider can straighten it.
- `bottle` — **the deliberate hard case**: both bottles are cut out, but glass is treated as
  opaque. The clear bottle keeps the white wall seen through it, so it looks like frosted
  white glass on dark or coloured backgrounds, and the rendered shadow does not show through
  it. A proper result would need a transparency-aware matte plus refraction, which this demo
  does not attempt.
- General: the matte is segmentation-style (nearly binary + 1–2 px ramp). Fine hair, fur,
  steam and motion blur would not get true fractional alpha.
- Shadow: a flattened, blurred silhouette plus a contact ellipse. Plausible for upright
  objects seen from the front; not physically based, and it looks wrong after large
  rotations or for top-down shots.

## Assets

| Sample | `cutout.webp` | same as PNG | lossless WebP | `original.webp` | thumb |
|---|---|---|---|---|---|
| sneakers | 58.6 KB | 725 KB | 517 KB | 28.2 KB | 3.8 KB |
| mug | 218.5 KB | 1570 KB | 933 KB | 30.4 KB | 3.5 KB |
| bottle | 77.6 KB | 856 KB | 618 KB | 43.1 KB | 4.5 KB |
| coffee-pot | 78.1 KB | 1016 KB | 656 KB | 38.1 KB | 5.7 KB |

Whole demo incl. manifests: **0.60 MB** (`du`: 631 549 bytes; `make assets-check`: 0.58 MB
of assets). Lossy WebP with `alpha_quality=92` was chosen: 7–13× smaller than PNG; maximum
alpha error after decoding 0.006 (1.5/255), printed per sample by the pipeline. The alpha is
straight (non-premultiplied); `test_webp_alpha_roundtrip_keeps_straight_alpha` checks that.

## Browser (`frontend/src/demos/product-studio/`)

- `compose.ts` (pure, 30 Vitest tests): aspect/layout sizes, placement matrix, drag/pinch,
  hull hit-testing, shadow matrix, ground/footprint, box blur, export naming.
- `backgrounds.ts`: procedural background definitions (no photographic backgrounds).
- `render.ts`: Canvas 2D. Background → cast shadow → contact shadow → product. The same
  function draws the preview (device resolution, DPR capped at 2, long side ≤ 1400) and the
  export (1600 px long side, off-screen canvas).
- Shadow blur without `ctx.filter`: the silhouette is drawn into a ≤ 360–720 px buffer, its
  alpha is box-blurred three times in JS, tinted black and scaled back up.
- Rendering is scheduled with `requestAnimationFrame` only when state or size changed.
- Input: mouse must grab the product (hull + 8 px); touch/pen drags from anywhere on the
  canvas, two fingers pinch to resize; arrow keys nudge. Canvas has `touch-action: none` and
  is capped at 62 % of the viewport height so the page stays scrollable around it.
- Export: `canvas.toBlob`; WebP is offered only if a probe `toBlob('image/webp')` really
  returns `image/webp`, and the file extension always follows the returned blob type.

## "Try it with your own photo" — On-device AI (added 2026-12-31)

An addition to the samples, not a replacement: a card above the stage (closed by default)
lets a visitor cut out their own photo **in their browser**. Shared runtime and rules:
`docs/ONDEVICE.md`. Nothing is requested until the visitor opens the card and taps
"Load the AI model (19 MB)"; a failure there leaves the samples untouched.

| | |
|---|---|
| Model | U²-Netp (salient-object segmentation), ONNX, 4,574,861 B, sha256 `309c8469…f4ddd8` |
| Source | `BritishWerewolf/U-2-Netp` @ `7112208dbac3a3642496c8d54e2f0f9bb3dc1dc8`, `onnx/model.onnx` (byte-identical to rembg's `u2netp.onnx`); original: `xuebinqin/U-2-Net` |
| Licence | Apache-2.0 (model card: "licensed under the Apache License 2.0 to match the original U-2-Net model"; upstream `LICENSE` is Apache-2.0). Shipped: `public/demos/product-studio/models/{LICENSE,NOTICE}.txt`. Upstream README says the weights were trained on DUTS-TR. |
| Runtime | onnxruntime-web 1.31.1 (MIT), WebAssembly, 1 thread, Web Worker |
| Download | 19.4 MB once (runtime 14.85 MB + model 4.57 MB; 3.8 + 4.2 MB gzipped), then Cache Storage |

Flow (`OwnPhotoPanel.tsx`, `ownPhoto.ts`, `matte.ts`):

1. `decodePhoto`: EXIF-upright, long side ≤ 1024 px (the only copy kept).
2. Stretch to 320 × 320 by exact area averaging in JS, round to 8 bit, divide by the image
   maximum, ImageNet mean/std, NCHW → model → first output, min–max normalised, bilinear
   upsampling to the working size (same as `outputs/ondevice-eval/matte/eval_matte.py`).
3. The pipeline's clean-up, ported to TypeScript (`matte.ts`): choke σ = 1.2 px, snap + island
   removal, bbox + 6 px, Blur-Fusion edge decontamination (opaque pixels stay the photo's own),
   contact line (48 bands), convex hull (≤ 40 points). `matte.test.ts` compares each step with
   `ps_matte.py` on two sample photos reduced to 96 px (`fixtures/make_matte_fixtures.py`):
   alpha within 1/255, colours within 2/255 (whole cut-out ≤ 3/255), bbox and contact line
   identical, hull area within 2 % (different vertex-reduction rule than OpenCV's).
4. The cut-out canvas goes into the same compositor as the samples; a banner with the
   On-device AI badge marks the result as the quick version, "Original" shows the visitor's
   photo, exports are named `…-my-photo-…`.

Measured in the browser (e2e, production build, the published `original.webp` of each sample
fed through the file input; IoU at alpha ≥ 0.5 against the published `cutout.webp` placed back
into the photo; identical in desktop/mobile Chromium, ±0.0005 in WebKit):

| Sample | IoU vs published cut-out | product area missed | extra area | Offline eval (raw mattes) |
|---|---|---|---|---|
| sneakers | 0.991 | 0.8 % | 0.1 % | 0.994 |
| mug | 0.987 | 1.2 % | 0.05 % | 0.993 |
| coffee-pot | 0.961 | 3.2 % | 0.8 % | 0.965 |
| bottle | 0.502 | 49.8 % | 0 % | 0.515 |

The bottle result is the expected failure: the clear bottle is dropped entirely. Timings on a
desktop CPU in headless browsers (one thread): model 0.89–1.06 s, clean-up on
the page 0.11–0.20 s, runtime start 0.3–0.4 s after the download. **Not measured on a phone.**

Looked at (`outputs/product-studio/ondevice/<project>/`, all four e2e projects): sneakers and
mug are clean at page size on light and dark backgrounds; the coffee pot keeps a sliver of the
bench shadow under its base (and about 3 % of the published product area is missing, see the table); edges are visibly softer than
the samples when zoomed; the bottle sample shows only the green bottle.

Failure behaviour (all e2e-tested): model 404 or HTML fallback → "could not be found" + retry;
no byte for 20 s → "taking too long" + retry; wrong size/hash → "damaged", not used; a file
that is not an image → "could not be opened"; a photo with no clear subject → "no product was
found". In each case the sample stays as it was.

Unverified: real iPhone/Android behaviour (memory with 12–48 MP photos, speed, Cache Storage
persistence, the camera-capture button), HEIC decoding outside Safari.

## Verified (2026-12-29)

- `make infer DEMO=product-studio` → ok; again → 4 × `cached`. `make assets-check` passes.
- `pytest tests/test_product_studio.py` 10 passed; ruff clean.
- `tsc -b`: no errors in this demo's files (the project build currently reports one error
  in another demo's e2e file); Vitest 30 passed; oxlint clean.
- `E2E_PORT=4187 make e2e ARGS="product-studio.spec"`: 44 passed (11 tests × desktop/mobile
  Chromium + WebKit): load, background pixels, mouse drag, synthetic touch drag + pinch,
  sliders, aspect ratios, PNG download (signature + 1600×1600 / 1600×900 from IHDR), WebP
  download where offered, before/after, reset, sample switch, asset failure + retry, English.
- Screenshots and exported PNGs for six scenes × four projects were captured with
  `PS_SHOTS=1 E2E_PORT=4187 make e2e ARGS="product-studio -g shot"` into
  `outputs/product-studio/screens/` and looked at (390×844 and 1440×900, Chromium + WebKit):
  shadows and WebP alpha render the same in both engines, no halo visible.

## Not verified / open

- **Real iPhone/iPad Safari**: only Playwright's WebKit build on Linux was used. That build
  encodes WebP from canvas, so the "PNG only" fallback was exercised only through the unit
  test of `actualFormat` and the e2e branch that accepts either outcome — not on a browser
  that really lacks the encoder. Pinch was tested with synthetic pointer events, not fingers.
- Frame rate on a real phone was not measured.
- No quantitative matting metric (no ground truth).
- The StockSnap download uses the site's own "Free Download" form (CSRF token + POST); if
  the site changes its markup, `fetch_samples.py` stops with an explicit message.

## Shared-code gaps (worked around locally)

- `make report` / `generation.peakVramMb` only measure torch in the runner process; for
  pipelines that infer in a child process the value is missing. Here the worker's own
  measurement is stored in `manifest.data.worker`.
- `orimiru_common.cache.code_digest` hashes every `*.py` under the pipeline folder,
  including an isolated `.venv/` (≈ 5.5 GB here): slow-ish and the key changes if the env
  is re-synced.
- `logs/inference-product-studio.jsonl` still contains two early `test-mug*` runs from
  model evaluation (no published assets remain for them).

## Reproduce

```bash
uv run python pipelines/product-studio/fetch_samples.py
(cd pipelines/product-studio && uv sync --frozen)     # first time only
make infer DEMO=product-studio                        # FORCE=1 to regenerate
PRODUCT_STUDIO_COMPARE=1 make infer DEMO=product-studio FORCE=1   # + comparison sheets
make test-demo DEMO=product-studio
E2E_PORT=4187 make e2e ARGS="product-studio.spec ondevice-runtime.spec"
uv run python frontend/src/demos/product-studio/fixtures/make_matte_fixtures.py   # Vitest fixtures for matte.ts
PS_SHOTS=1 E2E_PORT=4187 make e2e ARGS="product-studio -g own-shot"              # on-device screenshots
```
