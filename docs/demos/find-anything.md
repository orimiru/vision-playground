# Find Anything

Pick a word (Japanese or English); the regions of the photo that match it light up.

Modes: `Precomputed AI Results` + `Interactive Analysis`. **No model runs in the browser** —
only the listed words can be searched (see "Free-text input").

## Pipeline (`pipelines/find-anything/`)

1. Resize to ≤ 1024 px long side.
2. **Proposals** — SAM 2.1 Hiera-L automatic masks (48×48 points, predicted IoU ≥ 0.70,
   stability ≥ 0.85), square-padded canvas, fp32 (same two workarounds as Count Anything;
   the code is copied into `fa_adapter.py` because pipelines must not import each other).
3. **Filter / de-duplicate** — area 0.07 %–45 % of the image, greedy NMS at mask IoU 0.80,
   at most 260 regions.
4. **Region embeddings** — per region a square crop (bbox + 6 % padding, ≥ 48 px) with
   everything outside the mask replaced by neutral grey → SigLIP 2 So400m/16 @ 384 px (fp16)
   → L2-normalised 1152-d vector.
5. **Text embeddings** — every curated word in Japanese and in English (bare word, English
   lower-cased, padded to 64 tokens) plus five generic prompts per language
   (`an object, a thing, something, a photo, background` / `物, もの, 何か, 写真, 背景`).
6. **Calibration** — per region and language a baseline
   `b = log Σ_g exp(scale · cos(region, generic_g))`. Score of a query:
   `p = sigmoid(scale · cos(region, query) − b)` = softmax of the query against the generic
   prompts ("does this look more like *X* than like just *an object*?").
   `scale = exp(logit_scale) = 109.86` is the model's own temperature.
7. **2-D map** — PCA (numpy SVD) of the region embeddings, scaled to [-1, 1]. Query points:
   text embeddings shifted by (mean region − mean query) to remove the modality gap, then
   projected. Display only.
8. **Export** per sample: `image.webp`, `thumb.webp`, `candidates.json` (bbox, area, SAM
   score, polygons, map xy, overlap pairs), `regions.f16` [N, 1152], `queries.json`
   (id, ja, en, yomi, group, map xy), `queries.f16` [2, Q, 1152] (0 = ja, 1 = en),
   `baselines.f32` [2, N]. Conventions are in each manifest's `conventions.notes`.

Intermediates (masks, crop embeddings, `eval-<encoder>.npz` with every crop/prompt variant)
are cached in `data/intermediate/find-anything/<sample>/`, so editing `queries.json` only
re-runs the text encoder.

## Models

| Model | Role | Licence | Revision | Precision |
|---|---|---|---|---|
| `facebook/sam2.1-hiera-large` | region proposals | Apache-2.0 | `665f8e2ad61cf5f53d65644ff27c8ee525124610` | fp32 |
| `google/siglip2-so400m-patch16-384` | image + multilingual text embeddings | Apache-2.0 (model card) | `dd658faac399427308559e2c3ac1e99cbe43845d` | fp16 |

Measured on the project GPU (job log, clean run without cached intermediates, 2026-12-28):
**7.2–10.3 s per sample, peak 3.78 GB VRAM** (torch allocator; models loaded one after
the other). With cached masks/embeddings (only text re-encoded): 2.5–4.2 s, 2.3 GB.
The very first run also downloads the weights.

fp16 vs fp32 for SigLIP 2 (all four samples): image-embedding cosine ≥ 0.99994, text
cosine 1.00000, largest change of a published score 0.018, no query changed its top-1 region.

Compared but not used (all Apache-2.0; `fa_adapter.ENCODERS`, `evaluate.py --encoder`),
SigLIP-sigmoid scores, best crop/text variant each:

| Encoder | ja hits@1 / @3 | en hits@1 / @3 |
|---|---|---|
| SigLIP 2 So400m/16-384 | 0.76 / 0.90 | 0.88 / 0.94 |
| SigLIP 2 giant-opt/16-384 (rev `a713301b…`) | 0.76 / 0.84 | 0.90 / 0.92 |
| mSigLIP B/16-256 multilingual (rev `8952a4ea…`) | 0.67 / 0.86 | 0.80 / 0.90 |

mSigLIP's tokenizer class needs SentencePiece (not in the root env); its `tokenizer.json`
loaded with `tokenizers` gave identical ids on all 308 prompts (checked once with
`uv run --with sentencepiece`, nothing was added to the project).

## Evaluation (`evaluate.py`, CPU)

`eval_relevance.json` is a **manual annotation, evaluation only**: hand-drawn target boxes
for the 49 "present" queries, written by looking at gridded photos
(`outputs/find-anything/annot/`). A region hits when ≥ 70 % of its bbox lies in a target and
it covers ≥ 25 % of it (no cover requirement for groups/surfaces marked `partOk`).
`pipeline.py` never reads the file. 28 further queries are labelled "absent".

    uv run python pipelines/find-anything/evaluate.py --json outputs/find-anything/eval.json

### Published configuration (masked crop, bare word, generic-baseline calibration)

| | hits@1 | hits@3 | absent queries ≥ 0.8 | present queries < 0.8 |
|---|---|---|---|---|
| Japanese | 42/49 (0.86) | 45/49 (0.92) | 1/28 | 3/49 |
| English | 42/49 (0.86) | 45/49 (0.92) | 1/28 | 4/49 |

Per sample (hits@1 ja / en): work-desk 10/12, 8/12 · tool-wall 13/15, 15/15 ·
kitchen 9/11, 10/11 · office 10/11, 9/11.

**These numbers are optimistic.** Crop strategy, text strategy, the calibration scheme and
the 0.8 threshold were chosen on these same 49 + 28 queries (four images, one annotator);
there is no held-out set. Differences of one or two queries are noise.

### Crop strategy (hits@1 / hits@3, generic-baseline calibration, bare word)

| Crop | ja | en |
|---|---|---|
| masked (background → grey, 6 % pad) — **published** | 0.86 / 0.92 | 0.86 / 0.92 |
| context (plain bbox + 20 % pad) | 0.67 / 0.88 | 0.67 / 0.86 |
| both (normalised sum) | 0.84 / 0.90 | 0.86 / 0.94 |

Context crops often contain a neighbouring object that wins. "both" is within noise of
"masked" and needs twice the image passes.

### Prompt templates

"a photo of a {}" neither helps nor hurts English (0.86 → 0.86). The Japanese template
"{}の写真" **hurts** (0.86 → 0.73, with SigLIP-sigmoid scores 0.76 → 0.51); other Japanese
templates tried on CPU ("{}の画像", "これは{}の写真です", "写真: {}", …) were no better than the
bare word. Published: bare word in both languages.

### Calibration

| Calibration (masked, bare) | ja hits@1 | en hits@1 | ja AUC | en AUC |
|---|---|---|---|---|
| SigLIP sigmoid `σ(scale·cos + bias)` | 0.76 | 0.88 | 0.937 | 0.993 |
| softmax vs. generic prompts — **published** | 0.86 | 0.86 | 0.993 | 0.983 |

AUC = P(best score of a correctly found present query > best score of an absent query).
SigLIP's own sigmoid is far from calibrated on small region crops: correct matches ranged
from p ≈ 0.001 to 0.8, and Japanese words scored systematically lower than English ones, so
no single threshold worked. Some crops attract *any* text; subtracting the per-region
generic baseline removes that and brings Japanese level with English. Per-query z-scores
were rejected because they make absent words look present. The generic prompt list was
written before looking at results and not tuned.

### Failure cases (looked at in `outputs/find-anything/*-top3-{ja,en}-*.jpg`)

- No region at all: the headphones hanging on the monitor (thin band), the kitchen sink,
  the graphs on the office screens (SAM cuts the whole screen). These words score low or
  pick something else.
- False positive on an "absent" word: `ヘルメット / helmet` → the ear defenders (0.94 / 0.82).
  It stays in the list on purpose. Near misses below the threshold: `電動ドリル` 0.79,
  `コーヒーメーカー` 0.67 (ja).
- One "absent" word was **replaced after seeing results**: `電話機 / telephone` (office)
  scored 0.81 / 0.68 on a small handset-like device on the desk. Whether that object is a
  phone cannot be told from the photo, so the manual "absent" label was unreliable; it was
  swapped for `傘 / umbrella` (0.58 / 0.50). With the original word the Japanese
  false-positive count was 2/28 instead of 1/28.
- Parts and look-alikes: `イヤーマフ` picks one cup of the ear defenders first;
  `収納ケース` picks the wicker basket before the plastic boxes; `サンダル` fails in both
  languages (the sandal is cut off at the image edge); English `chair` and `green notebook`
  miss on the work desk; `モニター` in the office also selects a laptop screen (92 %).
- `ハンマー` returns the two hammers (100 %) and a third region at 89 % that is not a hammer.

## Browser (`frontend/src/demos/find-anything/`)

- `search.ts` (pure, Vitest): score, ranking with overlap suppression, reverse lookup,
  query filter (NFKC, lower-case, katakana → hiragana; matches ja, en and the kana reading),
  hit testing, map geometry. `fixtures/scoring.json` is asserted by both pytest and Vitest.
- UI: filter box + word chips ("present" / "should not be in this photo" groups are manual
  labels), highlight as mask / box / heat map, ranking list (tap → dashed outline), threshold
  slider (default 80 %), honest empty state with the best score, tap on the photo or on the
  semantic map → the three closest words for that region, reset.

## Free-text input — not shipped

The text tower of SigLIP 2 So400m has **707.8 M parameters, 294.9 M of them in the
256 000-token embedding table** (measured from the loaded model; in every manifest under
`data.textEncoder`). Even 8-bit quantised that is ≈ 0.7 GB to download and hold in memory —
not workable in a phone browser on a static site. A Base-size SigLIP 2 text tower still
carries a 256 000 × 768 ≈ 197 M-parameter embedding table (from its config; total not
measured here), and a Base model retrieved worse in the one Base comparison made (mSigLIP
row above).

Not done / not measured: no ONNX export, no quantisation, no cosine-agreement measurement
(`onnx`/`onnxruntime` are not in the root env and `onnxruntime-web` is not installed).
What a future attempt would need: `onnxruntime-web` (wasm files self-hosted for the CSP), a
Base-size text tower with the vocabulary pruned to the tokens Japanese + English actually
use, a JS port of the tokenizer, region embeddings recomputed with the matching image tower,
and agreement ≥ 0.98 against PyTorch on the query list. Until then the UI says plainly that
the box only filters the list.

## Samples

| id | Photo | Author | Licence | Regions | Words (present + absent) | Size |
|---|---|---|---|---|---|---|
| `work-desk` | [Bàn học của em Hiền tại Hóc Môn năm 2016 (1).jpg](https://commons.wikimedia.org/wiki/File:B%C3%A0n_h%E1%BB%8Dc_c%E1%BB%A7a_em_Hi%E1%BB%81n_t%E1%BA%A1i_H%C3%B3c_M%C3%B4n_n%C4%83m_2016_(1).jpg) | Phương Huy | Public domain (`PD-self`) | 54 | 12 + 7 | 412 KB |
| `tool-wall` | [Garage Workbench - (1).jpg](https://commons.wikimedia.org/wiki/File:Garage_Workbench_-_(1).jpg) | btwashburn (Flickr, licence reviewed by FlickreviewR) | CC BY 2.0 | 122 | 15 + 7 | 605 KB |
| `kitchen` | [Kitchen renovation project mostly finished tools still on counter.JPG](https://commons.wikimedia.org/wiki/File:Kitchen_renovation_project_mostly_finished_tools_still_on_counter.JPG) | Tomwsulcer | CC0 1.0 | 68 | 11 + 7 | 340 KB |
| `office` | [412_DSP_WesternEcology_047](https://commons.wikimedia.org/wiki/File:412_DSP_WesternEcology_047_-_DPLA_-_ae0c74a0ffe975fb697cbad119852865.jpg) (NARA 5999488) | Eric Vance, U.S. EPA | Public domain (`PD-USGov-EPA`) | 60 | 11 + 7 | 350 KB |

Licences were read from each file page's wikitext licence template on 2026-12-28. The
1280 px renditions are downloaded by `fetch_samples.py`. Total published: **1.65 MB**.
Attribution for `tool-wall` (CC BY) is in its manifest (`source.author`, shown under
"Data & models").

Small product logos are visible (monitor bezels, paint cans). No people or faces.
**There is no product-shelf sample**: every free-licence shop shelf found was dominated by
brand packaging (or was CC BY-SA), and both search APIs were rate-limited during the hunt
(Openverse: 10 anonymous searches/day exhausted; Commons API: HTTP 429 — category pages
were browsed instead). The tool wall takes that slot. An own photo of a neutral shelf would
be the better fourth sample.

## Verified (2026-12-28) vs. not

Verified: `make infer DEMO=find-anything` (4 × ok), second run 4 × `cached`;
`make assets-check`; `make report`; pytest 18 passed; ruff clean; `tsc -b`; Vitest 19 passed;
oxlint clean; e2e 32 passed on desktop/mobile Chromium + WebKit (`E2E_PORT=4186`);
top-3 contact sheets for every query in both languages and Playwright screenshots at
390×844 and 1440×900 looked at (`outputs/find-anything/shots/`): hammers, clock, fire
extinguisher, refrigerator and monitors are highlighted correctly; "自転車" gives the empty
state.

Not verified: a real iPhone (emulated WebKit only); `make check` for the whole repo (other
agents were editing); held-out retrieval accuracy; in-browser text encoding (not built).

## Limitations

- Only listed words; only regions SAM produced; four fixed photos.
- Scores near 100 % saturate — the slider mostly separates "clear match" from "weak".
- The words' "present / absent" grouping is a manual label, not model output.
- PCA map: two axes of a 1152-d space; neighbours are suggestive, not exact.

## Reproduce

```bash
uv run python pipelines/find-anything/fetch_samples.py
make infer DEMO=find-anything
uv run python pipelines/find-anything/evaluate.py
E2E_PORT=4186 make e2e ARGS="find-anything"
REVIEW=1 E2E_PORT=4186 make e2e ARGS="find-anything -g review --project=mobile-chromium --project=desktop-chromium"
```

To compare another encoder: set `ACTIVE` in `fa_adapter.py`, run `make infer`, then
`evaluate.py --encoder <key>`; set it back and re-run before publishing.
