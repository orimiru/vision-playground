# Demo 16 — Inspection that learns from good products only (`anomaly-inspect`)

Photos of good products only → a memory of what "good" looks like → every test photo gets
a heat map of what is unlike that memory, a score, and a good/defect verdict.
Modes: `precomputed` (features, memory, distance maps, scores) + `interactive` (threshold,
verdicts, totals over the whole test set, heat-map colouring run in the browser) +
`on-device` ("Try it with your own photos": a small model in the visitor's browser — see
"On-device mode" below; an addition that never replaces the precomputed samples).

## Pipeline (`pipelines/anomaly-inspect/`)

| Step | File | Notes |
|---|---|---|
| Fetch + verify the dataset | `fetch_samples.py`, `samples.json` | SHA-256 of the archive, split file byte-identical to the publisher's, licence file present |
| Patch features | `ai_features.embed` | DINOv2 ViT-B/14, frozen, FP16, `torch.inference_mode()`, batch 1; shorter side 672 px → 48 patches; last-layer patch tokens (layernorm), L2-normalised, 768-d |
| Memory bank | `pipeline._compute_maps` | every patch of 90 % of the good training photos (no sub-sampling, no coreset); kept on the GPU as FP16 |
| Distance map | `ai_features.nearest_distance` | per patch: 1 − max cosine similarity to the bank (exact search, chunked matmul) |
| Image score | `ai_scoring.image_score` | mean of the top 1 % of patch distances |
| Threshold | `ai_scoring.calibrate_threshold` | mean + 3σ of the scores of the held-out 10 % of **good** training photos (every 10th by file name) |
| Metrics | `ai_scoring.auroc`, `confusion`, `pixel_maps` | against the dataset's labels and masks, on every test image |
| Export | `pipeline.run` | 24 photos per category, sprite of thumbnails, six training photos, uint8 patch maps, scores of all test images |

This is the nearest-neighbour patch-memory idea of PatchCore (Roth et al., 2022) with the
simplifications of AnomalyDINO (Damm et al., 2025): DINOv2 last-layer tokens, cosine
distance, top-1 % mean as image score. It is our own ~150-line implementation; no code
from either project is used. Not done: coreset sub-sampling, foreground masking,
rotation augmentation, multi-layer features.

**No defective image and no label is used before the metrics step.** The backbone is
never trained or fine-tuned here; "training" is storing features of good photos.

All settings are the same for every category and were fixed before the first run
(`CONFIG` in `pipeline.py`); nothing was tuned on the test set. After seeing the results,
other threshold rules were tried on paper (mean + 2σ, maximum, 95th percentile of the
held-out good scores) and **not adopted** — see "Threshold" below.

Display scale: `score = raw / calibrated threshold × 50`, so the default threshold reads
50 for every category. Heat maps are stored as `round(2 × score-scale value)` clipped to
255. Coordinates: published-image pixels, origin top-left; heat-map cell (0, 0) is the
top-left patch; outlines are flat `[x0, y0, x1, y1, …]` polygons.

Reproduce:

```
uv run --no-sync python pipelines/anomaly-inspect/fetch_samples.py   # 1.9 GB download, verified
make infer DEMO=anomaly-inspect                                      # GPU job through the shared lock
```

Distance maps are cached in `data/intermediate/anomaly-inspect/<category>/maps-*.npz`
(keyed by backbone revision, feature settings and file lists), so a change to the export
code re-runs in seconds; in that case `generation.durationSec` in the manifest covers the
export only. The published manifests come from a run with the cache deleted.

Review renders (looked at): `outputs/anomaly-inspect/<category>-sheet.jpg` — the 24
published photos with heat map, dataset outline (cyan), score and right/wrong;
`<category>-metrics.json`; page screenshots in `outputs/anomaly-inspect/screens/`.

## Model

| Model | Role | Licence | Revision |
|---|---|---|---|
| `facebook/dinov2-base` (HF) | frozen patch features | Apache-2.0 (model card; already audited for count-anything / change-detection) | `f9e44c814b77203eaa57a6bdbbd535f21ede1415` |

The `dinov2-base` weights are not redistributed. Published: scores, uint8 distance maps (not
features). The on-device mode ships a different, smaller model — see "On-device mode".

## Data and licence

**Visual Anomaly (VisA) dataset** — Zou, Jeong, Pemula, Zhang, Dabeer (Amazon),
"SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and
Segmentation", ECCV 2022, arXiv:2207.14315. 10,821 photos, 12 product categories, masks
for defects.

Licence: **CC BY 4.0**, read on 2026-12-29 at three places of the publisher:

- <https://github.com/amazon-science/spot-diff> README, "Data License": *"The data is released under the CC BY 4.0 license."*
- the repository's `NOTICE`: *"The dataset is made available under the Creative Common Attribution 4.0 license. See the LICENSE-DATASET file."* (`LICENSE-DATASET` is the CC BY 4.0 legal text)
- <https://registry.opendata.aws/visa/>: *License: https://creativecommons.org/licenses/by/4.0/*

Rejected without downloading: MVTec AD, MVTec LOCO, MVTec AD 2, MPDD, KolektorSDD
(CC BY-NC-SA — non-commercial).

**Where the bytes came from.** The publisher's download is an S3 bucket
(`amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar`). It was **not
contacted** (project rule 2 names S3). The archive used is a third-party copy on the
Hugging Face Hub: `hdtech/visual_anomaly_dataset` @ `aea1f3af`,
`visual_anomaly_(visa)_dataset.zip`, 1,908,228,921 bytes, SHA-256 `b8ec5809…2914fd1950`
(pinned in `samples.json`). Checks made on it: it contains the publisher's
`LICENSE-DATASET`; its `split_csv/1cls.csv` is byte-identical to the one in the
publisher's GitHub repository at commit `2a692ab5`; all 10,821 images and all masks the
split names are present; per-category counts match the publisher's table. The image
bytes themselves could not be compared with the publisher's archive.

Split: the publisher's one-class split (`split_csv/1cls.csv`) — training = good only,
test = good + defective.

Attribution (in every manifest, in the page under the demo and in "Data & models"):
*Images: Visual Anomaly (VisA) dataset by Zou et al. (Amazon), CC BY 4.0 — resized and
re-encoded; heat maps and scores added by this project.*

Published per category: 24 test photos at ≤ 512 px (WebP), one sprite of their
thumbnails, one strip of six training photos, a card image with the heat map burnt in.
Raw data stays in `data/raw/anomaly-inspect/` (git-ignored).

**Which photos are published.** Not a best-of: within good and within defective test
photos, 12 each are taken at evenly spaced score ranks, always including the lowest and
the highest (`ai_scoring.pick_spread`). So the worst miss (lowest-scoring defect) and the
worst false-alarm candidate (highest-scoring good product) of every category are on the
page. The totals and the dot plot use **all** test photos.

## Results (2026-12-29, all test images of each category)

| Category | Good photos used (memory + calibration) | Test: good / defective | Image AUROC | Pixel AUROC | At the default threshold: caught / missed / false alarms | Fewest possible errors (oracle threshold) |
|---|---|---|---|---|---|---|
| `chewinggum` | 453 (408 + 45) | 50 / 100 | 0.993 | 0.994 | 96 / 4 / 1 | 5 |
| `pcb4` (circuit board) | 904 (814 + 90) | 101 / 100 | 0.992 | 0.981 | 94 / 6 / 5 | 10 |
| `capsules` | 542 (488 + 54) | 60 / 100 | 0.983 | 0.991 | 77 / 23 / 1 | 10 |
| `cashew` | 450 (405 + 45) | 50 / 100 | 0.980 | 0.997 | 69 / 31 / 0 | 8 |

- These four categories were chosen by looking at sample photos **before** any model was
  run (one electronics, two food, one pharma-like). The other eight VisA categories were
  not evaluated. All four evaluated categories are published; none was dropped.
- Image AUROC: rank statistic over all test images. Pixel AUROC: over every pixel of
  every test image at 256 px short side, maps upsampled bilinearly and blurred (σ = 4 px),
  masks binarised (any defect class). Defects cover 0.4–1.2 % of the pixels, so pixel
  AUROC is flattering; no AUPRO / pixel AP was computed.
- "Oracle" = the threshold with the fewest total errors, found using the answers. It is a
  reference only and is not used anywhere on the page.
- The test sets are small (50–101 good photos): one false alarm is 1–2 %.

### Threshold

The default (mean + 3σ of 45–90 held-out good scores) is a low-false-alarm operating
point: 0–5 % false alarms, at the price of 23 % and 31 % misses on capsules and cashew.
Their missed defects are small (a bubble, a pin-hole of a few pixels): the top-1 % mean
dilutes them and their scores overlap the upper tail of good products. Alternatives
checked afterwards on the same maps (misses / false alarms): mean + 2σ — gum 3/4,
pcb4 0/12, capsules 15/1, cashew 19/1; 95th percentile — 3/4, 0/13, 9/2, 17/1. No rule is
better everywhere, so the pre-registered rule was kept, the page says that lowering the
threshold trades misses for false alarms, and categories with ≥ 15 % misses at the
default show a warning line.

### What the heat maps look like (review sheets)

- Chewing gum: large, clean blobs on the defect, matching the dataset outlines. One
  defective photo with different exposure lights up the whole background (still flagged
  correctly). The miss shown is "corner missing" — a shape change with no texture change.
- Circuit board: missing/extra/burnt components are hit precisely. Dirt on the black mat
  also responds; the false alarm shown is caused by something at the image border, not by
  the board.
- Capsules: leaks, misshapen and discoloured capsules are found; single small bubbles
  score just under the threshold. The false alarm shown is a photo with a different
  background brightness, where the whole mat responds weakly.
- Cashew: stuck-together nuts, burns and holes are found with tight localisation; tiny
  holes and same-colour spots are missed. The textured mat produces faint background
  response in a few photos.

## Measured cost (project GPU, from `make report` and `outputs/anomaly-inspect/*-metrics.json`)

| Category | Time / category (features of all good photos + scoring + export) | Peak VRAM (torch) | Memory patches | Published |
|---|---|---|---|---|
| `pcb4` | 60 s (16 s memory, 39 s scoring 191 photos) | 5.0 GB | 2,305,248 | 0.81 MB |
| `cashew` | 21 s | 2.9 GB | 1,010,880 | 1.48 MB |
| `chewinggum` | 23 s | 3.3 GB | 1,135,872 | 0.67 MB |
| `capsules` | 37 s | 4.4 GB | 1,686,528 | 0.91 MB |

Total published: 3.56 MB (`make assets-check`). Feature extraction plus scoring of one photo against the full
memory takes ≈ 0.06–0.2 s on this GPU; it is exact search and would need a coreset or an
index to run on a CPU line PC.

## Frontend (`frontend/src/demos/anomaly-inspect/`)

`Demo.tsx` (page), `logic.ts` (verdicts, totals, heat colour, bilinear upsampling, dot
plot — Vitest in `logic.test.ts`), `types.ts` (Zod). The heat-map colour depends on the
threshold: transparent below 0.6 × threshold, yellow → red above; so dragging the slider
also changes how much is painted. `heat_rgba` in `pipeline.py` mirrors it for the review
sheets. The score axis of the dot plot is linear to 100 and compressed above.

Tests: `tests/test_anomaly_inspect.py` (15, no GPU; also checks the published manifests
against their items and that the hardest case of each class is published),
`logic.test.ts` (15), `ownLogic.test.ts` (8, against the Python reference),
`frontend/e2e/anomaly-inspect.spec.ts` (8 sample tests + 9 on-device tests × 4 projects, plus
an opt-in sweep).

## On-device mode — "Try it with your own photos" (2026-12-31)

A card under the samples (`OwnPhotosPanel.tsx`, `ownPhotos.ts`, `ownLogic.ts`), built on the
shared runtime of `docs/ONDEVICE.md`. Closed by default; nothing is requested until the visitor
opens it and taps "Load the AI model (39 MB)". Flow: register 2–8 photos of a good item
(4 or more recommended; multi-select or camera) → check another photo → heat map of "areas
that differ from your good photos", a score, a threshold slider. The card is wrapped in an
error boundary; the samples do not depend on it.

### Method (same definitions as the pipeline)

| Step | Where | Notes |
|---|---|---|
| Working copy | `decodePhoto(file, 1024)` | EXIF-upright, long side ≤ 1024 px; long photos are centre-cropped to 3 : 2 |
| Model input | `ownPhotos.embedPhoto` | short side 448 px (32 patches), both sides multiples of 14 (`grid_for`), exact area-average resample in TypeScript, ImageNet normalisation; at most 48 × 32 = 1,536 patches |
| Features | `dinov2-small-int8.onnx` in the runtime worker | last hidden state, token 0 dropped, 384-d patch tokens L2-normalised |
| Memory | page memory | every patch of every registered photo (≤ 8 photos, ≤ 12,288 vectors, ≤ 19 MB); no sub-sampling |
| Search | `patch-search.onnx` in the same worker | exact: `MatMul` of two photos' patches + `ReduceMax` in both directions, one call per registered photo (≈ 20 ms each); results are cached per photo pair, so removing a photo needs no recomputation |
| Patch distance / image score | `ownLogic.distances`, `imageScore` | 1 − max cosine similarity; mean of the top 1 % |
| Default threshold | `ownLogic.defaultThreshold` | 1.15 × mean leave-one-out score of the registered photos (needs ≥ 2); shown as 50, slider 0–100, same heat colouring (`paintHeat`) as the samples |

Python reference of exactly this path: `frontend/src/demos/anomaly-inspect/fixtures/ondevice_ref.py`.

### Model files (`frontend/public/demos/anomaly-inspect/models/`)

| File | Bytes | SHA-256 | What |
|---|---|---|---|
| `dinov2-small-int8.onnx` | 24,429,256 | `ae39ab6749eedc3cdada14a133149b296fb920f758ab8b21532e6483d736e785` | DINOv2 ViT-S/14 — our ONNX export (opset 17, dynamic H/W) of `facebook/dinov2-small` @ `ed25f3a31f01632728cabb09d1542f84ab7b0056`, dynamically quantised to int8 (QInt8, per channel, reduced range) |
| `patch-search.onnx` | 334 | `6dddbbcfe11a0d9c6ca1c4ed97af7269e37142bdf5d81c747bc96ef724f94c9f` | written by us node by node; no weights |
| `LICENSE.txt`, `NOTICE.txt` | 11,359 / 3,117 | — | Apache-2.0 text from the DINOv2 repository; source, revision, authors, "converted and quantised by us" |

Reproduce (CPU only, isolated environment from the script's own dependency block; the project
environment is not touched):

```
uv run pipelines/anomaly-inspect/export_ondevice.py            # export, verify, compare with the pinned hashes
uv run pipelines/anomaly-inspect/export_ondevice.py --install  # … and copy into frontend/public
```

With torch 2.16.0, transformers 5.27.1, onnx 1.24.0, onnxruntime 1.32.0, numpy 2.6.0, Python 3.12
(x86-64) the script reproduced both files byte for byte, twice (2026-12-31). Other versions may
give other bytes; then the measurements below have to be repeated. Patch tokens of the int8
file vs the fp32 PyTorch weights on random inputs: cosine 0.987 mean, 0.912 minimum.

Licence (re-read 2026-12-31): model card at the pinned revision — `license: apache-2.0`;
<https://github.com/facebookresearch/dinov2> README @ `7764ea0f`, section "License" — *"DINOv2
code and model weights are released under the Apache License 2.0. See LICENSE for additional
details."* (The same repository also hosts XRay-DINO and Cell-DINO under non-commercial
licences; they are not used.) Not used: `onnx-community/dinov2-small` (no licence field).

### Measured offline (the shipped file, the browser's preprocessing, CPU)

Same four VisA categories and test sets as above; k good photos drawn from a fixed pool of 16
training photos, 5 draws per k; `outputs/ondevice-eval/anomaly/` (`extract_browser.py`,
`evalfs.py`, `thr.py`; results `fewshot-ship-browser-*.json`, `thresholds-ship-browser-*.json`).

| Image AUROC (mean of 5 draws) | chewinggum | pcb4 | capsules | cashew | mean |
|---|---|---|---|---|---|
| precomputed samples (ViT-B, 672 px, 405–814 photos) | 0.993 | 0.992 | 0.983 | 0.980 | 0.987 |
| on-device, 1 photo | 0.979 | 0.903 | 0.952 | 0.948 | 0.946 |
| on-device, 2 photos | 0.983 | 0.916 | 0.953 | 0.928 | 0.945 |
| on-device, 4 photos | 0.986 | 0.945 | 0.954 | 0.937 | 0.956 |
| on-device, 8 photos | 0.982 | 0.968 | 0.957 | 0.945 | 0.963 |
| hand-held simulation, 1 photo | 0.955 | 0.780 | 0.879 | 0.772 | 0.847 |
| hand-held simulation, 2 photos | 0.971 | 0.884 | 0.890 | 0.829 | 0.894 |
| hand-held simulation, 4 photos | 0.986 | 0.926 | 0.889 | 0.914 | 0.929 |
| hand-held simulation, 8 photos | 0.985 | 0.941 | 0.909 | 0.911 | 0.937 |

- "Hand-held simulation": every photo (registered and checked) rotated ±8°, scaled 0.9–1.1,
  shifted ±5 %, brightness ±15 %. Real visitor photos differ in more ways (focus, perspective,
  lighting, background) and were **not measured**.
- Pixel AUROC at 4 photos: 0.992 / 0.971 / 0.976 / 0.995 (hand-held: 0.992 / 0.936 / 0.959 / 0.990).
- These agree with the figures of the model evaluation that selected this file (0.952 / 0.955 /
  0.963 at 1 / 4 / 8 photos, there with bicubic resizing from the full-size originals).
- Default threshold (1.15 × leave-one-out mean), misses / false alarms over all test photos:
  8 photos — 3–12 % / 11–19 %; 4 photos — 5–19 % / 8–23 %; 2 photos — 7–36 % / 3–19 %;
  hand-held 4 photos — 8–33 % / 1–17 %, hand-held 2 photos — 36–70 % / 2–8 %. No factor works
  for every category, which is why the page calls it a rough default and gives no verdict.
- **Score noise.** The int8 model reacts to imperceptible input changes: ±1 grey level of pixel
  noise moves a photo's score by 2–4 % (median), 6–10 % (90th percentile), up to 22 %; the fp32
  export moves 1 % (median), up to 8 %. The default threshold, a mean, moves ≤ 1.4 %. A score
  within ~10 % of the threshold therefore means nothing either way.

### Measured in the browser (Playwright, production build, 2026-12-31)

- Agreement with the Python reference on the demo's own published photos (4 good photos
  registered, the other 20 checked, all four products, desktop Chromium, opt-in sweep
  `AI_SWEEP=1`): score difference median 1.3–2.1 %, worst 10.3 %; AUROC over the 20 photos
  browser / Python: 1.000 / 0.979, 1.000 / 1.000, 0.885 / 0.896, 0.948 / 0.969. Six photos of
  `chewinggum` are checked in all four projects on every run: differences 0.2–6.0 %, identical
  in Chromium and WebKit. Reference: `fixtures/ondevice-reference.json`
  (`make_ondevice_fixtures.py`); tolerances in the spec are set from the noise above.
- Time on a desktop CPU core, WebAssembly, one thread, 532 × 448 input (1,216 patches), while
  other jobs were running on the machine: model 1.2–1.3 s per photo; search 0.02 s per
  registered photo; registering 4 photos 5.4 s, photos 3–8 of 8 another 8.4–8.9 s; one check 1.3 s (4 photos) /
  1.4 s (8 photos). A 4 : 3 phone photo is 1,376 patches (≈ 13 % more). Download 39.3 MB once
  (runtime 14.85 MB + model 24.43 MB), then Cache Storage.
- Looked at (`outputs/anomaly-inspect/ondevice/`, `review-sheet.jpg`, one screenshot per checked
  photo): burnt/damaged board areas, a capsule leak, a cracked cashew and a chunk missing from
  the gum are covered by tight red blobs. Failures seen: a missing small part on the board
  (score 46, no colour), capsules with bubbles (34–50, nothing), small holes in a cashew (44,
  nothing); a good piece of gum with a slightly different shadow gets the shadow painted and
  reads 56–66 (above the threshold); three of eight good gum photos are above the default.

### Limits of the on-device mode

- No real phone was used. Memory headroom on iPhone Safari (24 MB model + runtime + up to 19 MB
  of vectors + a 48 × 32 input), speed and thermal behaviour are unverified.
- A 14 px patch at 448 px is ≈ 3 % of the short side: smaller defects are diluted.
- No alignment and no foreground mask: a shifted item, another background, a shadow or another
  exposure all count as "different".
- Switching the sample product remounts the demo (shared page behaviour), so registered photos
  and the loaded model are dropped; the card says so.
- 24.4 MB is above the "≲ 20 MB of models" guideline of `docs/ONDEVICE.md`; the demo's
  published assets are 26.9 MB of the 40 MB budget.

## Limits

- The samples are fixed. A visitor's own photos go through the much weaker on-device mode
  (above); the pipeline quality needs hundreds of good photos and the GPU pipeline.
- Reacts to anything unusual in the frame — mat stains, exposure changes, debris — not
  only to product defects. No foreground mask is used.
- Small defects are missed at the default threshold (see table). Resolution is one
  patch = 14 px at 672 px short side, i.e. ≈ 2 % of the image height.
- Needs consistent imaging. A new camera position, lighting or background means new good
  photos; a new product variant too (the pcb4 good test photos show two different board markings).
- One memory per product; 1–2.3 million 768-d vectors on the GPU. Not optimised.
- The defects are real photographs from a research dataset; whether they are production
  rejects or were made for the dataset was not checked.
- Does not classify the defect type; the type shown on the page is the dataset's label.
- Thresholds, and therefore the totals, come from 45–90 good photos; a real line would
  calibrate on more and choose the operating point from the cost of a miss vs. a re-check.

## Business applications

Visual inspection where defect examples are rare or unpredictable: machined and moulded
parts (scratches, dents, burrs), PCB assembly (missing / misplaced / burnt components),
food and tablets (chips, burns, foreign matter), incoming-goods and packaging checks
("does this look like it always does?"). Typical first project: 200–500 good photos per
product on a fixed camera, this pipeline as a first-pass filter that sends 1–5 % of
items to a human, then defect classes added once enough rejects are collected.
