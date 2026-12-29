# Count Anything

Tap one object; every similar object is found and counted.

## Pipeline (`pipelines/count-anything/`)

1. Resize to ≤ 1024 px long side.
2. **Proposals** — SAM 2.1 Hiera-L automatic mask generation (48×48 point grid, predicted
   IoU ≥ 0.80, stability ≥ 0.90). Run on a square-padded canvas in fp32 (two upstream
   quirks, see TROUBLESHOOTING).
3. **Filter / de-duplicate** — keep masks covering 0.04 %–35 % of the image; greedy NMS at
   mask IoU 0.80.
4. **Features** — DINOv2 ViT-B/14 patch tokens of the whole image at 1554 px long side
   (fp16); area-weighted masked average pooling per candidate.
5. **Centre + normalise** — subtract the image's mean candidate vector, L2-normalise.
   Without centring every pair of regions scores ≥ 0.5 and thresholds are meaningless;
   with it, "same kind" lands around 0.55–0.9 and unrelated objects near or below 0.
6. **Export** — `image.webp`, `candidates.json` (bbox, area, SAM score, outer-contour
   polygons, overlap pairs with containment ≥ 0.6), `features.f16` ([N, 768] float16).

## Browser (`frontend/src/demos/count-anything/`)

- score = max cosine similarity to any positive example; a candidate at least as close to
  a negative example is excluded
- initial threshold: Otsu on similarities > 0.15, clamped to [0.4, 0.8]
- selection: best first, skipping candidates that overlap an already selected one
- tap picks the smallest region under the finger; tapping again steps to larger ones
- views: mask / box / heat map; count by threshold or top-K

## Samples

| id | Source | Licence | Candidates |
|---|---|---|---|
| `vegetable-stand` | USDA (Flickr `USDAgov`) | Public Domain Mark 1.0 | 163 |
| `tools` | Wikimedia Commons `Tools 66.jpg` (Wilfredo Rodríguez) | CC0 1.0 | 71 |

## What was checked (2026-12-28)

- Candidate overlays inspected (`outputs/count-anything/*-candidates.jpg`): whole-object
  masks on the vegetable stand and the pins.
- Tapping a striped squash on `vegetable-stand` selects 20 objects at the default
  threshold; visually all are striped squash and the round and plain-yellow ones are
  excluded (`review-vegetable-stand-striped-squash.png`). A few striped squash at the
  pile's edge have no SAM mask and cannot be counted.
- `push-pins` is a **weak** sample: tapping a red pin selects neighbouring pins of other
  colours. Pose varies a lot, several pins have no mask, and pooled features of large,
  overlapping objects carry their surroundings.
- `tools`: tapping one combination wrench selects exactly the 6 wrenches (similarity ≥ 0.87 for all six, next candidate 0.43); tapping a spring clamp selects 3 (`review-tools-*.png`). The photo shows two tool brand logos — owner's call (see LICENSE_AUDIT).
- `paper-clips` (11 candidates) was dropped in favour of `tools`.
- No ground-truth counts yet → no accuracy number is claimed.

## Open issues

- Replace `push-pins` with a scene of many well-separated objects
  (screws/tools flat-lay, a product shelf) — ideally the owner's own photos (TASKS P1-02).
- Add hand-counted ground truth per sample and report counting error (TASKS P2-01).
- Per-pixel heat map would need dense features (currently per-region).

## Reproduce

```bash
uv run python pipelines/count-anything/fetch_samples.py
make infer DEMO=count-anything
REVIEW=1 make e2e ARGS="review-count --project=desktop-chromium"   # visual check
```

## Sample order (2026-12-29)

`tools` is shown first: tapping a wrench selects exactly the six wrenches, which is the
clearest result for a first-time visitor. `vegetable-stand` is second (striped squash and
pattypan are clean; a zucchini tap also picks up two striped squash). `push-pins` was
removed from the published samples because a tap selected pins of other colours.
Mentions of `push-pins` above describe the removed sample.
