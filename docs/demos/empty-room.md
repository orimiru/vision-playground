# Empty Room AI

Tap furniture in a photo of a furnished room to remove it; "remove all" shows the room
empty. Everything is precomputed offline; the browser only composites prepared pieces.
Removed areas are **AI-generated estimates, not photographs of the real empty room** —
the UI says so permanently under the image, and again under Limits.

## Pipeline (`pipelines/empty-room/`)

Working resolution = published resolution: long side ≤ 1280 px.

1. **Detection** — Grounding DINO (base). The furniture vocabulary is sent as 8 short
   prompts (`GROUPS` in `pipeline.py`) and pooled, because one long prompt changes scores
   unpredictably. Box threshold 0.27, class-agnostic NMS at IoU 0.6, boxes > 65 % of the
   image dropped. Categories: furniture; `decor` (small things that stand on furniture);
   `part` (furniture legs); `cable`.
2. **Segmentation** — SAM 2.1 Hiera-L, one box prompt per detection, fp32,
   `multimask_output=True`. `pick_mask` takes the largest of SAM's three masks that SAM rates
   within 0.1 of its best and that stays ≥ 90 % inside the box (seat *and* legs).
3. **Mask refinement** (`postprocess.py`, pure, unit-tested)
   - specks dropped, hairline gaps closed (`clean_mask`)
   - duplicates (mask IoU > 0.6) → best detector score; a mask ≥ 70 % inside a larger one
     is merged into it; remaining overlaps go to the smaller object (`resolve_objects`)
   - legs join the object they touch (`attach_parts`); for chairs/tables/desks/stools/
     benches the convex hull of the lower half of the mask is added (`hull_lower`)
   - **things standing on furniture** (`support_pairs`): bottom part touches the carrier
     over ≥ 30 % of its width *and* the carrier continues further down. Small items,
     `decor` and cushions are merged into the carrier (with the gap below a hovering mask,
     e.g. candle → holder, `bridge_down`); larger ones (TV, pot plant) stay selectable but
     are *carried*: removing the carrier removes them
   - holes filled unless another object sits in them (`fill_holes`)
   - at most 8 objects per room, by detector score
4. **Shadow heuristic** (`grow_shadow`) — not a learned shadow detector. Around the lower
   35 % of each object, within a reach of 30 % of its size (10–110 px): floor reference =
   median Lab colour of a ring just outside; candidates = pixels darker than 0.86 × the
   reference lightness with chroma within 14 of it; kept only if connected to the object's
   outline (4 px slack); discarded entirely if larger than 60 % of the object (then it is a
   dark floor, not a shadow). Other objects are never added.
5. **Repaint regions** — object ∪ shadow, dilated 9 px (`removal_masks`), then grown and
   gap-closed (`expand_region`: 3/12 px for small regions, 14/18 px for regions repainted
   by diffusion — thin leftovers such as a chair-leg tip make a diffusion model paint new
   furniture around them). Pixels between two objects go to the nearer one (`closer_to`),
   and nothing that stays in the photo is ever repainted, including detected things that
   are not offered for removal.
6. **Inpainting**
   - region < 3 % of the image → **LaMa** (big-lama)
   - larger → LaMa fill, then **SDXL inpainting** started from it at strength 0.99, 30
     steps, guidance 8, 4 seeds, prompt "empty unfurnished room, bare walls, bare floor,
     vacant apartment, real estate photo" + a furniture negative prompt. Runs in an
     isolated uv environment (`pyproject.toml`/`uv.lock` here, `worker.py`) as a subprocess
     inside the GPU job.
   - colour drift of the diffusion output relative to the photo is removed
     (`match_colors`), and only the region is ever pasted back
   - **hallucination control**: a diffusion model asked to empty a room likes to furnish
     it. Grounding DINO is run on every candidate; furniture it finds inside the region
     (and that was not already in the photo) is segmented with SAM and erased again with
     LaMa, up to 2 rounds. Among candidates whose remaining furniture score is < 0.3 the
     one with the fewest colours that do not occur around the region is kept
     (`novel_colour_fraction` — rejects invented dark wainscots and radiators); otherwise
     the lowest furniture score. Scores, seeds and whether a person overrode the choice
     are recorded per object in `objects.json` (`inpainting`).
7. **Export** — see below. Debug renders go to `outputs/empty-room/`
   (`*-1-detected`, `*-2-masks`, `*-3-all-removed`, `*-solo-*`, `*-cand-*`, `*-4-subsets`).

Two things learned the hard way (both measured, see code comments): with `strength = 1.0`
this pipeline starts from pure noise and the whole frame comes out ≈ 40 grey levels darker
than the photo; and starting from the photo instead of the LaMa fill invites a new sofa
where the blue sofa was.

## Combinations: what is precomputed, what the browser does

Visitors toggle individual pieces, but 2^N images cannot be shipped. Per sample:

| Asset | Content |
|---|---|
| `original.webp` | the photo |
| `empty.webp` | all selectable objects removed in **one joint** inpainting pass |
| `patch-<id>.webp` | RGBA cut-out per object: RGB = inpainting with this object, everything it carries **and the neighbours in front of it** removed; A = repaint region, feathered towards floor/wall, cut off hard at other objects |
| `objects.json` | labels, detector score/box, mask polygons, repaint polygons, patch placement, `carries`, `neighbors`, `behind`, inpainting record, drawing `order` |

Rule (`composition_plan` in Python, `compositionPlan` in `compose.ts`, same tests):

1. Removing an object removes what it carries; putting a carried object back puts its
   carrier back (`toggleObject`).
2. A removed object carried by another removed object is not drawn (the carrier's patch
   covers it).
3. Each other removed object draws **`empty` through its patch's alpha ("joint")** if every
   neighbour *behind* it is removed too, otherwise **its own patch ("solo")**. Solo first,
   joint on top, in `order` (large first). All selected → `empty.webp` as is.

Why this works: a neighbour in front of a removed object keeps its own pixels either way,
so only what is *behind* matters. If nothing behind it is still there, the all-removed
image is exactly right inside its region; if something is, the object's own patch shows
that thing continuing. Objects with nothing behind them never need a patch of their own
(their patch reuses `empty`; `inpainting.sharedWithEmpty`).

Front/behind is an image-space heuristic (`in_front`): what meets the floor lower in the
picture — compared around the columns where two objects meet — is in front; carried
objects are in front of their carrier.

**Trade-offs, honestly**

- Exact for: one object; any set closed under "behind"; everything.
- Approximate when an object is removed, something behind it stays, *and* another
  neighbour behind it is removed: its solo patch still shows a trace of that removed
  neighbour at their shared edge. Limited by the nearest-object partition, not eliminated.
- Solo patches and `empty` come from different diffusion runs, so texture (floorboards)
  does not line up exactly across the seam between a "solo" and a "joint" region.
- If `in_front` is wrong for a pair, removing the nearer object leaves a bite in the
  farther one. Checked by eye on the three samples; not validated beyond them.
- Cost: per sample 0.35–0.45 MB instead of N + 1 full frames.

## Models

| Model | Role | Licence | Revision | Notes |
|---|---|---|---|---|
| `IDEA-Research/grounding-dino-base` | detection + hallucination check | Apache-2.0 (model card) | `12bdfa3120f3e7ec7b434d90674b3396eccf88eb` | fp32 |
| `facebook/sam2.1-hiera-large` | segmentation | Apache-2.0 (model card) | `665f8e2ad61cf5f53d65644ff27c8ee525124610` | fp32 |
| LaMa big-lama, TorchScript export from IOPaint (`github.com/Sanster/models`, release `add_big_lama`) | small regions, first pass, clean-up | Apache-2.0 (LICENSE of `advimman/lama` and of `Sanster/IOPaint`, both read) | `sha256:344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9` | a release asset has no commit; pinned and verified by hash on load |
| `diffusers/stable-diffusion-xl-1.0-inpainting-0.1` | large regions | CreativeML Open RAIL++-M | `115134f363124c53c7d878647567d04daf26e41e` | fp16 variant, isolated env (diffusers 0.43.0) |

**Reading of the Open RAIL++-M licence** (text read at
`stabilityai/stable-diffusion-xl-base-1.0/LICENSE.md`, which the inpainting model card
links): section 6 — "Licensor claims no rights in the Output You generate"; the user is
accountable for outputs and may not use them against the licence. Use is permitted for any
lawful purpose, commercial included, subject to the use restrictions in Attachment A (no
illegal use, no harm to minors, no false information *with the purpose of harming others*,
no harmful PII, defamation, discriminatory or rights-affecting automated decisions,
medical advice, law-enforcement profiling). Publishing clearly labelled empty-room
estimates of CC0 photos falls outside all of them. The weights are not redistributed, so
the redistribution conditions (pass on the restrictions) do not come into play. This is a
developer's reading, not legal advice. Not used: FLUX.1 Fill [dev] (non-commercial).

## GPU, timing (project GPU, `make infer DEMO=empty-room FORCE=1` from empty caches, 2026-12-29)

| Sample | Objects | SDXL jobs | Time | Peak VRAM, runner process (torch) | Peak VRAM, SDXL worker (torch allocated / reserved) |
|---|---|---|---|---|---|
| `living-room` | 8 | 28 | 253.7 s | 3308 MiB | 9281 / 10518 MiB |
| `office` | 3 | 8 | 81.7 s | 3308 MiB | 9281 / 10518 MiB |
| `bedroom` | 4 | 8 | 87.3 s | 3316 MiB | 9281 / 10518 MiB |

One SDXL job (1280 × 848–856, 30 steps) ≈ 5.6 s. Models run one after another: detector
and SAM are freed before the worker starts; after it exits, detector + SAM + LaMa are
loaded together for the check/clean-up (the 3.3 GiB peak). The two processes never hold
their peaks at the same time, but the runner keeps its CUDA context while the worker runs;
`make report` shows only the runner's number — the worker's is in the manifest
(`data.diffusionWorker`). Whole run: 7 min 5 s wall-clock. Second run: all `cached`.
Diffusion outputs are also cached by content hash in `data/intermediate/empty-room/`, so
tuning masks or selection does not regenerate unchanged regions.

## Samples

| id | Photo | Author | Licence | Source |
|---|---|---|---|---|
| `living-room` | "Living room (Unsplash).jpg" | Jarosław Ceborski | CC0 1.0 (Unsplash, published 2017-05-03, before Unsplash left CC0) | <https://commons.wikimedia.org/wiki/File:Living_room_(Unsplash).jpg> |
| `office` | "My working space (Unsplash).jpg" | Vadim Sherbakov | CC0 1.0 (Unsplash, 2017-06-05) | <https://commons.wikimedia.org/wiki/File:My_working_space_(Unsplash).jpg> |
| `bedroom` | "Double bedroom in the Zengin Cafe.jpg" | Moran Tsai | CC0 1.0 (Flickr, 2019) | <https://commons.wikimedia.org/wiki/File:Double_bedroom_in_the_Zengin_Cafe.jpg> |

Licence and author were read from the Commons API (`extmetadata`) on 2026-12-28.
`fetch_samples.py` downloads the Commons renditions listed in `samples.json`
(1920 px / 1280 px wide) into `data/raw/empty-room/`.

SHA-256 of the files used: living-room `21847871…c54fc7`, office `cb655b27…e38b`,
bedroom `951b9833…9f87`.

Rejected candidates: a desk photo with brand logos on the wall; a hotel promo photo whose
"public domain" claim came from the uploader only.

### Hand curation (`samples.json` → `curation`), all of it

| Sample | What | Why |
|---|---|---|
| living-room | relabel `desk-1` → cabinet, `monitor-1` → TV | detector category wrong; flagged `labelCorrected` |
| living-room | SDXL candidate for `lamp-1` picked by hand | the automatic choice painted a dark leg under the sideboard; flagged `chosenByHand` |
| office | `cabinet-1` not offered | removal looked bad: objects on top of it were never detected and stayed floating, and every candidate invented a pilaster/frame |
| office | trunk (`decor-4`, with the bag on it) not offered | all 4 candidates put a new object in the corner (bin, crate, radiator) — `outputs/empty-room/failure-office-trunk-candidates.jpg` |
| office | `plant-1` (planters on the window sill) not offered | bamboo stalks remained |
| office | PC tower attached to the desk; a shelf compartment detected as "shelf" attached to the cabinet | not sensible on their own |
| bedroom | relabel `table-1` → bench, `armchair-1` → chair, `bed-1` → "bed and sofa" | the sofa in the foreground was never detected separately and SAM's bed mask includes it |

So the office sample offers only 3 pieces (desk with what is on it, stool, lamp) and its
"remove all" leaves the shelf unit and the trunk in place.

## Quality assessment (looked at: every solo result, every all-removed result, every
candidate sheet, three mixed selections per sample — 2026-12-29)

Good
- `living-room` all-removed: wall, skirting board, herringbone floor and curtain continue
  plausibly; no invented objects. Sofa, TV, plants, armchair on their own are clean.
- `bedroom` all-removed and bed-only: the wood panel under the window and the floor
  continue; plausible.
- `office` desk / stool / lamp: clean; the wall and skirting behind the desk are plausible.

Known flaws that are published
- `living-room`, sideboard removed while the armchair stays: a small second radiator is
  painted next to the curtain (invented; absent in the all-removed image).
- `living-room`, everything except the sideboard removed: a thin dark vertical stroke
  remains at the sideboard's left corner (lamp cord / chair-leg trace), and the curtain
  hem changes shape.
- Floorboard pattern under removed furniture does not match the real floor's lighting
  (sun patches are simplified); the curtain pattern in repainted parts is garbled on
  close inspection.
- `bedroom`: one object labelled "bed and sofa"; the blind cord is redrawn slightly
  differently; the room is dim, which hides errors.
- Things the detector never found stay: the lamp cord's far end, items on top of the
  office shelf, bamboo stalks.
- The shadow heuristic adds little on these photos (a few hundred to a few thousand
  pixels per object, the bed excepted); soft shadows away from the furniture are handled by the generous repaint
  region, not by it. Reflections are not handled.

Not published because they looked bad: see the curation table.

LaMa alone was tried first and rejected for large pieces (grey smear where the sofa and
sideboard were). SDXL without the clean-up/selection furnished the gaps with benches,
chairs and consoles in most candidates.

## Published assets

| Sample | Size | Files |
|---|---|---|
| `living-room` | 427 KB | original, empty, 8 patches, objects.json, thumb, manifest |
| `office` | 450 KB | original, empty, 3 patches, … |
| `bedroom` | 352 KB | original, empty, 4 patches, … |
| **demo total** | **1.19 MB** | budget: < 2.5 MB per sample, < 8 MB per demo |

WebP quality 88; patches are lossy colour + lossless alpha. Alpha WebP compositing is
exercised in emulated WebKit by the e2e tests (pixel checks).

## Frontend (`frontend/src/demos/empty-room/`)

- `ImageStage` + two canvases (composition, overlay); tap → `objectAt` (smallest mask
  under the finger, 2 % slop for thin shapes inside their detector box)
- chips per object (with detector confidence), remove all / put all back, undo / redo
  (`history.ts` reducer), reset
- "Compare" = shared `BeforeAfterSlider` (original vs current state)
- "What the AI saw" = masks, repaint regions (dashed) and labels over the original photo
- processing steps for the last tapped object, drawn from the published data (box → mask
  → repaint region → patch); no extra images
- `manifest.data` and `objects.json` validated with Zod (`types.ts`)

## Verified vs. not

Verified (2026-12-29)
- `make infer DEMO=empty-room FORCE=1` from empty caches → 3 × ok; again → 3 × `cached`
- `make assets-check` (no errors; empty-room 1.19 MB), `make report`
- `pytest tests/test_empty_room.py` 26 passed; ruff clean
- `tsc -b`; Vitest 18 passed; oxlint clean
- `E2E_PORT=4188 make e2e ARGS="empty-room"`: 24 passed on desktop/mobile Chromium and
  WebKit (4 opt-in screenshot tests skipped)
- screenshots at 390 × 844 and 1440 × 900 written with `SHOTS=1` and looked at

Not verified
- a real iPhone / real Safari (emulated WebKit only); pinch-zoom on a touch device
- reproducibility of the SDXL candidates on other hardware or library versions — the
  hand-picked candidate index for `lamp-1` assumes the same four images
- any photo beyond these three; the heuristics (support, front/behind, shadow, candidate
  selection) were tuned on them
- no quantitative metric: there is no ground-truth empty room

## Reproduce

```bash
uv run python pipelines/empty-room/fetch_samples.py
(cd pipelines/empty-room && uv sync --frozen)        # isolated SDXL env, once
make infer DEMO=empty-room                            # FORCE=1 to regenerate
E2E_PORT=4188 make e2e ARGS="empty-room"
SHOTS=1 E2E_PORT=4188 make e2e ARGS="empty-room -g screenshots --project=mobile-chromium"
```

The LaMa weights are downloaded on first use to `models/lama/` and checked against the
pinned SHA-256; Hugging Face models go to `models/huggingface/`.
