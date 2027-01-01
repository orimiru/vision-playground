# Spot the Difference (`change-detection`)

Two photos of the same scene → what was added, removed, moved or changed.
Modes: `precomputed` (registration, change maps, kinds) + `interactive` (threshold,
connected components, scoring and the game run in the browser).

## Pipeline (`pipelines/change-detection/`)

| Step | File | Classical / deep |
|---|---|---|
| Build pairs + answer key from one real photo | `fetch_samples.py`, `cd_scenes.py`, `cd_compose.py` | scripted image editing, no model |
| Registration: CLAHE → SIFT (≤ 8000 kp) → mutual ratio-test matches (0.75) → MAGSAC homography (3 px) | `cd_registration.py` | classical (OpenCV 5.1.0) |
| Warp after → before frame, valid-overlap mask (2 px margin) | `cd_registration.py`, `cd_geometry.py` | classical |
| Photometric normalisation: per-channel gain/offset in CIELAB fitted on the 70 % least-different pixels (3 rounds) + low-frequency correction field (σ = 48 px) | `cd_changemaps.py` | classical |
| (a) Colour difference: weighted Lab distance, min over ±2 px shifts in both directions, blur, grey closing (7 map px) | `cd_changemaps.py` | classical |
| (b) Feature difference: DINOv2 ViT-B/14 last-layer patch tokens (layernorm, L2), input upscaled 1.5× (110×82 tokens), two passes with the grid shifted by 7 px, cosine distance, bicubic upsampling, blur; a 12 px border of the overlap is blanked | `cd_changemaps.py` | deep, FP16, `torch.inference_mode()` |
| Regions: `map >= threshold`, 8-connected components, min area | `cd_postprocess.py` (mirrored in `regions.ts`) | classical |
| added / removed: how much the region stands out from the ring around it in each photo (needs ≥ 12 colour units and a 1.8× imbalance, else `changed`) | `cd_changemaps.object_evidence`, `cd_postprocess.classify_presence` | classical heuristic |
| moved: mutual-best cosine similarity ≥ 0.8 between pooled DINOv2 features of a removed and an added region, area ratio ≤ 2.5 | `cd_postprocess.pair_moved` | deep |
| Scoring against the key | `cd_postprocess.score_regions` (mirrored in `scoring.ts`) | — |

Defaults (same for all samples): colour threshold 64/255 (= 15 colour units), min area
40 map px; feature threshold 104/255 (= 0.41 cosine distance), min area 60 map px.
**They were chosen by looking at the sweep on these same four samples** (no held-out set).

Coordinates: before-photo pixels, origin top-left corner, pixel centres at +0.5, boxes
`[x, y, w, h]`. `data.homographyAfterToBefore` is row-major 3×3 and maps an after-photo
pixel `(x, y, 1)` into the before frame (divide by the third component). OpenCV's
index-convention matrices are converted with `cd_geometry.index_to_corner`.

Reproduce:

```
uv run --no-sync python pipelines/change-detection/fetch_samples.py --debug   # download + verify licence + build pairs/keys
make infer DEMO=change-detection                                              # GPU job through the shared lock
```

Debug renders (matches, blend/checkerboard, heat maps, regions vs. key, metric sweeps):
`outputs/change-detection/`; pair-building renders: `outputs/change-detection/build/`.

## Models

| Model | Role | Licence | Revision |
|---|---|---|---|
| `facebook/dinov2-base` (HF) | feature difference, moved pairing | Apache-2.0 (model card; verified via HF API 2026-12-28) | `f9e44c814b77203eaa57a6bdbbd535f21ede1415` |
| SIFT + MAGSAC (OpenCV) | registration | Apache-2.0 (OpenCV ≥ 4.5; SIFT patent expired 2020) | opencv-python-headless 5.1.0 |

Learned matchers — checked, **not used and not evaluated**:

- SuperPoint (+ LightGlue/SuperGlue): Magic Leap non-commercial licence; `ETH-CVG/lightglue_superpoint` is tagged `license: other`. Excluded.
- LightGlue + DISK (`ETH-CVG/lightglue_disk`, Apache-2.0) and LightGlue + ALIKED (BSD-3-Clause, `cvg/LightGlue` README): licences are fine, but the HF checkpoint needs `kornia`, `trust_remote_code` and transformers ≤ 5.4 (root env has 5.27.1), and the `lightglue` package is a git install. Running it needs an isolated environment with its own torch; not done. On these pairs SIFT already registers to ≤ 1.1 px mean error.
- EfficientLoFTR (`zju-community/efficientloftr`): HF card says Apache-2.0, but the upstream repository's LICENSE is now a "Project Registration License v1.0" that requires registration for organisational use. Conflicting terms → excluded.

## Samples and data provenance

Every sample is a **partly synthetic** pair (`source.origin = "synthetic"` in the manifest):
one real photo from Wikimedia Commons, edited by script (objects erased, moved, recoloured,
or erased from the *before* image so they appear as "added"), then rendered through two
virtual cameras (homographies: zoom, rotation, shift, keystone — exact for a flat scene or
a rotating camera) with different exposure, gamma, white balance, brightness ramp, noise
and blur. They are not two real exposures. Licence of each exact file was read from the
Commons API (`extmetadata.LicenseShortName`) by `fetch_samples.py`, which also checks the
download against the API's SHA-1; the record is `pipelines/change-detection/sources.json`.

| Sample | Source file (Commons) | Author | Licence | Scripted changes |
|---|---|---|---|---|
| `tools` | `File:Tools 66.jpg` | Wilfredo Rodríguez (Wilfredor) | CC0 | 2 removed, 1 added, 1 colour change, 1 moved (short distance) |
| `desk` | `File:Top Workspace Office.jpg` | Kristin Hardwick | CC0 | 2 moved, 1 removed, 1 added, 1 colour change |
| `room` | `File:Markus Spiske 2017-04-25 (Unsplash).jpg` | Markus Spiske | CC0 | 2 removed, 1 moved, 1 added, 2 state/colour changes |
| `shelf` | `File:Processed with VSCOcamStartup Stock PhotoStartup Stock (24244438501).jpg` | www.Pixel.la Free Stock Photos | CC0 | 2 removed, 1 moved (short), 1 added, 1 colour change |

Raw downloads and built pairs: `data/raw/change-detection/` (git-ignored).

## Ground truth

`pipelines/change-detection/ground_truth/<sample>.json`, published as `truth.json`.
Provenance `scripted-edit`: the outlines are the masks the edit script used, mapped into
the before photo with the known camera homography. No model output is involved, so the
key is independent of the AI; the page scores visitor and AI against it. The true
after→before homography is stored there too and is used only for the registration metric.
The build refuses a change whose box is < 70 % inside either photo.

## Metrics (final run, defaults above; 4 samples, 21 changes, 26 parts)

A detected box counts for a key box when IoU ≥ 0.2, or its centre is inside the key box
and its area ≤ 6× the key box. Item = one change (a moved object is one item, two parts).

| Sample | Reg. error vs. true H, mean / max px | Inliers / matches | Overlap | Colour: items, regions, false alarms | Features: items, regions, false alarms |
|---|---|---|---|---|---|
| tools | 0.05 / 0.14 | 1528 / 1581 | 92 % | 5/5, 5, 0 | 4/5, 4, 0 |
| desk | 0.35 / 1.23 | 225 / 266 | 81 % | 5/5, 10, 0 | 5/5, 10, 0 |
| room | 1.10 / 3.34 | 283 / 345 | 86 % | 6/6, 10, 0 | 5/6, 5, 0 |
| shelf | 0.05 / 0.11 | 786 / 811 | 84 % | 5/5, 5, 0 | 4/5, 5, 0 |
| **all** | | | | **21/21 items, 26/26 parts, precision 30/30** | **18/21 items, 21/26 parts, precision 24/24** |

- The three items the feature method misses are the pure colour changes in tools, room
  and shelf (it does find the gold→silver ornament on the desk).
- Kind of the regions that hit a key box — correct / abstained as `changed` / wrong:
  colour 15 / 6 / 9, features 11 / 9 / 4. Wrong labels come mostly from fragments of
  one object (the overlapping from/to of a slightly moved notebook reads as separate
  added/removed pieces) and from state changes read as "removed". The kind is a weak
  heuristic and is described as such in the UI.
- These numbers are for an easy regime (exact homography, synthetic lighting change) with
  thresholds picked on the same data. They say nothing about real two-shot pairs.

## Timing / VRAM (`make report`, project GPU)

| Sample | Seconds | Peak VRAM (torch) |
|---|---|---|
| tools (includes model load) | 4.19 | 511.6 MiB |
| desk | 2.00 | 511.6 MiB |
| room | 1.97 | 511.6 MiB |
| shelf | 1.83 | 511.6 MiB |

## Published assets (`frontend/public/demos/change-detection/`, 1.07 MB total)

Per sample (≈ 200–350 KB): `before.webp`, `after.webp` (unaligned), `after_aligned.webp`
(1024×768; q88, the aligned after-photo q80), `valid.png`, `diff_rgb.png`, `diff_feature.png` (512×384 8-bit grey),
`matches.json` (160 match pairs + inlier flag), `truth.json`, `thumb.webp`, `manifest.json`
(regions of both methods at the defaults, homography, registration stats, metrics).
`valid.png` is exported but the page does not read it (uncovered pixels are already black
in `after_aligned.webp` and zero in the maps).

## Frontend (`frontend/src/demos/change-detection/`)

Views: Compare (shared `BeforeAfterSlider`, alignment ON/OFF swaps aligned ↔ raw after
photo) · Differences (`ImageStage`, canvas heat overlay, method switch, live threshold →
connected components in `regions.ts`, list with kind badges; tapping an entry highlights
it) · Alignment (match lines between the two original photos, after-photo outline) · Game
(tap, timer, reveal, visitor vs. feature method vs. colour method against `truth.json`).
Live regions take their kind from the offline region they overlap most, else `changed`.
Connected components on a 512×384 map run on the main thread (no worker needed).

## Limitations

- Homography only: parallax from a moved camera in a 3-D scene would be reported as change.
- Feature map is noisy on large plain surfaces and blind to pure colour changes; the
  colour map reacts to shadows/reflections and fragments objects that resemble the background.
- Small/thin objects depend on the threshold; a slightly moved object is one `changed` region.
- Erase patches in the edited photos are visible on close inspection (desk: faint lighter
  area where objects were removed).

## Verified / not verified

Verified (2026-12-28/29): `make infer` (ok, then `cached`), `make assets-check`, pytest
(21), ruff, `tsc -b`, Vitest (21), oxlint, Playwright `change-detection` on all four
projects (28 passed; the screenshot helper is skipped unless `CD_SHOTS=1`), debug renders
and 390×844 / 1440×900 screenshots inspected.

Not verified: real iPhone Safari; real two-shot pairs; any learned matcher; behaviour of
`ImageStage` pinch-zoom together with game taps on a physical touch screen.
