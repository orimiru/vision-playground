# Demo 06 — Paper to Excel

Photo of a paper form → editable table → Excel / CSV / JSON, with every cell linked to the
place on the photo it was read from. Inference modes: **precomputed** (OCR ran offline) +
**interactive** (linking, editing, totals and file export run in the browser) + **on-device**
("Try it with your own photo": two small OCR models run in the visitor's browser — see
[On-device mode](#on-device-mode-try-it-with-your-own-photo)).

Code: `pipelines/paper-to-excel/` · `frontend/src/demos/paper-to-excel/` ·
tests `tests/test_paper_to_excel.py`, `frontend/src/demos/paper-to-excel/*.test.ts`,
`frontend/e2e/paper-to-excel.spec.ts`.

## Pipeline

| # | Stage | How | Kind |
|---|---|---|---|
| 1 | Document detection | Otsu on the per-pixel minimum channel → largest blob → 4 corners, each edge re-fitted as a line (`postprocess.detect_page_quad`) | classical CV |
| 2 | Perspective + lighting correction | homography to a 1240 px wide page; divide by a smooth paper-colour estimate (`normalize_illumination`) | classical CV |
| 3 | Layout analysis | PP-DocLayout_plus-L → the `table` region | model |
| 4 | OCR | PP-OCRv5_server_det + PP-OCRv5_server_rec on the whole rectified page | model |
| 5 | Table structure | ruled lines inside the table region → row/column positions → merged cells where a separator segment is missing (`detect_table_grid`) | classical CV |
| 6 | Structured extraction | text lines → cells by overlap; row kinds (header / body / summary), numeric columns, `label：value` fields outside the table | rules |
| 7 | Evaluation | against the generator's ground truth; stored in `table.json` and `outputs/paper-to-excel/*.evaluation.json` | — |

`manifest.generation.dataKind` is `model-output`: the text and confidences are model output.
The manifest note `whatIsModelOutput` states which parts are classical CV.

Text clean-up (fixed rules, applied to every string, never per sample):
1. `worker.japanize` — a character that Shift_JIS (JIS X 0208) cannot encode is mapped through
   OpenCC `s2t` → `t2jp` and kept only if the result is one JIS character (单→単, 额→額, 笺→箋).
   PP-OCRv5 is a joint Chinese/Japanese recogniser and sometimes emits the simplified shape.
2. `postprocess.fix_katakana_lookalikes` — inside a run that contains real katakana, 一/口/力/夕/卜/才/儿…
   become ー/ロ/カ/タ/ト/オ/ル. Known over-correction: a kanji 一 or 力 right after a katakana word.

**Nothing is hand-corrected.** The published output still contains the model's mistakes.

OCR runs on **CPU** in an isolated uv project (`pipelines/paper-to-excel/pyproject.toml` +
`uv.lock`, own `.venv`), called by `pipeline.py` through
`uv run --frozen --project pipelines/paper-to-excel python worker.py …`. `NEEDS_GPU = False`;
the worker sets `CUDA_VISIBLE_DEVICES=""`. A GPU build was not attempted: pages take ~20 s on
CPU and the GPU is shared.

### What was evaluated and not used

- **PP-StructureV3 table recognition** (`TableRecognitionPipelineV2`, default models: SLANeXt_wired,
  RT-DETR-L_wired_table_cell_det, PP-OCRv4_server_rec_doc), run once on the three rectified pages:
  rows/columns were right on all three and the inventory header spans were right, but the invoice
  totals rows came out as `colspan=4` + an extra cell (truth: 5), and its built-in OCR was much worse
  on these photos (e.g. `段箱60サ`, `b≥△`). The ruled-line grid reproduced the ground-truth structure
  exactly on all three, so it is used instead. Cost: borderless tables are not supported.
- Rectifying at 1.5×/2× resolution, unsharp masking, a 1.5× larger simulated photo, and re-reading
  low-confidence cells as individual crops: none reduced the errors (some added errors). Lighting
  normalisation did help (+1 to +3 correct cells per sample) and is kept.

## Models

| Model | Role | License (weights) | Revision (Hugging Face commit) | Source | Size |
|---|---|---|---|---|---|
| PP-OCRv5_server_det | text line detection | Apache-2.0 | `ca867c897ecbca8873081573a802ad70d499cb94` | https://huggingface.co/PaddlePaddle/PP-OCRv5_server_det | 85 MB |
| PP-OCRv5_server_rec | text recognition | Apache-2.0 | `b26c3587fda8da3c8ec0ce357214b4d661ff1558` | https://huggingface.co/PaddlePaddle/PP-OCRv5_server_rec | 82 MB |
| PP-DocLayout_plus-L | layout analysis | Apache-2.0 | `aa52b8528c84f9b1a34ac3a88fe0e576edb9d11d` | https://huggingface.co/PaddlePaddle/PP-DocLayout_plus-L | 125 MB |

License checked on each Hugging Face model card (`license: apache-2.0`) on 2026-12-28; the
PaddleOCR repository is Apache-2.0 as well. Weights are downloaded by `worker.ensure_models` at the
pinned revisions into `models/paddlex/pinned/` (git-ignored). Pins live in
`pipelines/paper-to-excel/models.json`.

Software (worker env, pinned in `uv.lock`): paddlepaddle 3.3.1 (Apache-2.0, CPU wheel),
paddleocr 3.8.0 (Apache-2.0), paddlex 3.8.0 (Apache-2.0), opencc 1.4.2 (Apache-2.0).
`enable_mkldnn=False` is required: paddlepaddle 3.3.1 + oneDNN fails on these graphs
(`ConvertPirAttribute2RuntimeAttribute not support …`).

## Samples (all fictional, self-generated)

`pipelines/paper-to-excel/make_samples.py` (deterministic; re-running gives byte-identical JPEGs)
draws each page with PIL and writes to `data/raw/paper-to-excel/`: `<id>.jpg` (photo),
`<id>.page.png` (clean page), `<id>.gt.json` (ground truth: cells with row/col/spans/text/bbox, and
the true page corners in the photo).

| Sample | Content | Notes |
|---|---|---|
| `invoice` | 請求書: 6 line items + 小計 / 消費税 / 合計 rows whose label spans 5 columns | printed |
| `order-form` | 注文票: 5 filled rows, 2 empty rows, 合計 row | **handwriting-style font, not real handwriting** — stated in the manifest source description, the sample title, a notice in the UI and the limitations |
| `inventory` | 在庫管理表: two-row header with row and column spans, 10 items, codes like `A-1001` | printed |

Company, shop and person names, addresses and phone numbers are invented and visibly fake
(架空商事株式会社, 見本 太郎, 東京都架空区見本町, 000-0000-0000).

"Phone photo" simulation (1500 × 2000 px): page drawn at 2× then warped onto a procedural wood-like
desk (no photograph is used) with per-sample rotation and corner jitter, drop shadow, a lighting
ramp plus one soft shadow band, warm white balance, Gaussian blur σ = 1.1 px, noise σ = 3.5, JPEG
quality 74. This is a simulation: no real camera, no paper curl, no motion blur.

Fonts (downloaded from `github.com/google/fonts` at commit
`66a36c8c94b1a5d992ee4e7f392fccfe4945767c`, SHA-256 verified by the script):

| Font | Use | License |
|---|---|---|
| Noto Sans JP (variable) — `ofl/notosansjp/NotoSansJP[wght].ttf` | printed text | SIL OFL 1.1 |
| Zen Kurenaido — `ofl/zenkurenaido/ZenKurenaido-Regular.ttf` | handwriting-style entries | SIL OFL 1.1 |

The fonts are not redistributed (they stay in git-ignored `data/raw/`); only rendered images are
published, which the OFL does not restrict. Sample documents and photos: CC0-1.0.

## Measured results (2026-12-28, CPU)

Against the generator's ground truth. *Normalized* = NFKC + whitespace removed (so `（円）` = `(円)`,
`A4 500枚` = `A4500枚`); *strict* = raw strings.

| Sample | Cells | Structure (rows/cols/spans) | Cell match, normalized | Cell match, strict | CER normalized | CER strict | Page-corner error | Cell IoU on photo |
|---|---|---|---|---|---|---|---|---|
| invoice | 48 | 100 % | 93.8 % (45/48) | 89.6 % | 1.84 % | 4.22 % | 2.1 px | 0.985 |
| order-form | 45 (30 non-empty) | 100 % | 100 % | 97.8 % | 0.00 % | 0.85 % | 1.7 px | 0.985 |
| inventory | 78 | 100 % | 96.2 % (75/78) | 92.3 % | 3.30 % | 4.69 % | 2.7 px | 0.984 |

Remaining errors (normalized): invoice `単価→単倆`, `コピー用紙A4500枚→ピー用紙A4500枚`, `冊→册`;
inventory `梱包テープ50m→包一50m`, `ラベルシール→ラベルール`, `カッター替刃→力一替刃`. All digits and all
numeric cells were read correctly in the three samples. The "handwriting-style" sample scoring 100 %
says the font is easy for the model — it says nothing about real handwriting.

Low-confidence flag (score < 0.9): 15 cells flagged over the three samples, 4 of them actually
wrong; of the 6 wrong cells, 4 were flagged and 2 were not (`ピー用紙A4500枚` 0.96, `册` 0.99). The
flag is a hint, not a guarantee — the UI and the limitations say so.

Three documents is a sanity check, not a benchmark.

Timing (a desktop CPU, other jobs running on the machine): worker model load ≈ 1 s
(after the first download), layout ≈ 1.4 s, OCR 18.6–32.5 s per page; whole sample 23–38 s.
VRAM: none (GPU not used).

## Published assets

`frontend/public/demos/paper-to-excel/` — 541 kB in total (540,627 bytes).

| Per sample | Size |
|---|---|
| `photo.webp` (1500 × 2000, q78) | 78–82 kB |
| `rectified.webp` (1240 × ~1750–1790, q78) | 68–81 kB |
| `thumb.webp` | 5–6 kB |
| `table.json` | 11–16 kB |
| `manifest.json` | 4 kB |

`table.json`: `photo`/`rectified` sizes, `pageQuad` (TL, TR, BR, BL, photo px), `homography` (3×3
row-major, photo px → rectified px), `lowConfidence`, `table` (`nRows`, `nCols`, `rowKinds`,
`numericCols`, `cells[]` with `row`, `col`, `rowSpan`, `colSpan`, `text`, `confidence` (min line
score, `null` when empty), `bbox` `[x0,y0,x1,y1]` in rectified px, `quad` TL,TR,BR,BL in photo px),
`texts[]` and `fields[]` outside the table, `evaluation`. The frontend validates it with Zod
(`types.ts`), including that cells do not overlap or leave the grid.

## Frontend

- Photo / corrected image in the shared `ImageStage` (pinch-zoom, tap in image pixels) with an SVG
  overlay; tap a region → cell selected; focus a cell → region highlighted. A panel under the image
  edits the selected cell, so linking works on a phone without scrolling to the table.
- Per-cell editing, low-confidence tint with percentage (toggle), edited-cell marker, reset.
- Column totals over body rows of numeric columns (`parseNumber`: `1,200`, `¥1,200`, full-width
  digits, `△500`; a 1,2,3… row-number column is not summed). Unreadable cells are counted, not added.
- Downloads built in the browser: `.xlsx` (`write-excel-file/browser`, `worker: false`), CSV
  (UTF-8 BOM, CRLF, RFC 4180 quoting), JSON.
- **Formula injection**: a cell starting (after optional whitespace) with `= + - @`, tab, CR or the
  full-width `＝＋－＠` gets a leading `'` in CSV. XLSX cells are only ever typed `String` or `Number`
  (numeric-column cells that parse become numbers), never `Formula`.

## On-device mode ("Try it with your own photo")

Built on the shared runtime (`docs/ONDEVICE.md`). The prepared samples stay the default; nothing
of this mode is fetched until the visitor opens the panel and taps the load button (which states
36 MB). The photo never leaves the page.

| Step | Where it runs | Code |
|---|---|---|
| decode, EXIF-upright, long side ≤ 2000 px | page | `decodePhoto` (shared) |
| page corners | demo worker | `cv.ts` `detectPageQuad` — port of `postprocess.detect_page_quad` |
| homography, bicubic warp to 1240 px, lighting normalisation | demo worker | `cv.ts` `homographyFromQuad`, `warpPerspective`, `normalizeIllumination` |
| text-line detection (PP-OCRv5_mobile_det, input long side 1280) | shared ORT worker | `ocr.ts` `detInput`, `detBoxes` |
| recognition, one run per line (PP-OCRv5_mobile_rec, height 48) | shared ORT worker | `ocr.ts` `recInput`, `ctcDecode`, `cleanText` |
| rows / columns / merged cells from ruled lines | demo worker | `cv.ts` `detectTableGrid` — port of `postprocess.detect_table_grid` |
| text → cells, row kinds, numeric columns, fields | page (cheap) | `structure.ts` — ports of `assign_lines_to_cells`, `cell_text`, `classify_rows`, `numeric_columns`, `extract_fields` |

Orchestration: `ownPhoto.ts` (`readDocument`), UI: `OwnPhotoPanel.tsx`, `CornerEditor.tsx`,
worker: `cv.worker.ts`. The result is the same table model as `table.json` minus `evaluation`
(`OwnTable`), so the editor, cell ↔ image linking, tint, totals and XLSX / CSV / JSON export are
the sample code paths unchanged.

Differences from the offline pipeline: mobile instead of server OCR models; no layout model (the
grid search covers the whole page); axis-aligned text boxes from connected components instead of
DB polygons; a text line detected across a cell border is cut at the border and each part read
again (`splitAcrossCells`; the offline pipeline re-runs detection inside the cells); detector
input long side 1280 instead of the offline evaluation's 1760 (measured as accurate on the three
samples at a third of the time and memory). No OpenCV.js or other new dependency: the OpenCV
operations used (8-bit Gaussian blur, Otsu, elliptical morphology, connected components, contour
tracing, polygon approximation, Huber line fit, perspective warp, adaptive threshold) are
re-implemented in `cv.ts`.

**Fallback chain**: automatic corners → when no sheet is found the corner editor opens (and it
can be opened from any result with "Adjust the corners and read again") → when no ruled grid with
at least 2 × 2 cells is found, the text lines are listed in reading order as a one-column table
(`mode: lines`). No text at all → a message. When ≥ 30 % of the cells with text are below the
confidence threshold, the result carries a "the whole reading is doubtful" warning.

### Files shipped (`frontend/public/demos/paper-to-excel/models/`, 21.5 MB)

| File | Bytes | SHA-256 | Source |
|---|---|---|---|
| `ppocrv5_mobile_det.onnx` | 4,826,518 | `a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d` | `PaddlePaddle/PP-OCRv5_mobile_det_onnx` @ `e6f4fa85f00e168c862bc462aebca69eef9b3d3d`, `inference.onnx` |
| `ppocrv5_mobile_rec.onnx` | 16,534,782 | `da72dc72ca4dc220df0dfde68c1dedc31c58d3e76a25871122e5056227d50092` | `PaddlePaddle/PP-OCRv5_mobile_rec_onnx` @ `ed152b8b495f84de93cda5709d768548a9127622`, `inference.onnx` |
| `ppocrv5_dict.txt` | 74,012 | `d1979e9f794c464c0d2e0b70a7fe14dd978e9dc644c0e71f14158cdf8342af1b` | `PostProcess.character_dict` of `inference.yml` in the rec repository, same revision |
| `japanize_map.json` | 19,133 | `91f4a65619447b86bbad70b4288562295b3b4fa74b1cb8487c32276d405ccb47` | derived from OpenCC 1.4.2 (`s2t` → `t2jp`) for the characters of the dictionary; 1,593 entries |
| `LICENSE.txt`, `NOTICE.txt` | 11,376 / 3,021 | — | Apache-2.0 text (PaddleOCR repository); sources, revisions, hashes |

All Apache-2.0 (model cards `license: apache-2.0`, PaddleOCR `LICENSE`, OpenCC README / `LICENSE` /
PyPI metadata), re-checked 2026-12-31; the LFS hashes reported by the Hugging Face API equal the
local files; the dictionary and the kanji table were regenerated from their sources and are
byte-identical. Download for a visitor: 21.5 MB + the shared 14.85 MB runtime = 36.3 MB, once.

### Measured in the browser (2026-12-31)

Production build, headless Chromium and WebKit (Playwright), desktop and phone viewport —
identical results in all four. Input: the published `photo.webp` of each sample; ground truth: the
generator's (rebuilt in the e2e spec from `table.json` + its `evaluation.errors`).

| Sample | Cell match (normalized) | Structure | Misreads | Low-confidence cells | Precomputed (server models) |
|---|---|---|---|---|---|
| invoice | 97.9 % (47/48) | 100 % | `冊→册` | 4 | 93.8 % |
| order-form | 100 % (45/45) | 100 % | — | 3 | 100 % |
| inventory | 97.4 % (76/78) | 100 % | `段ボール箱60サイズ→段術ール箱60サイズ`, `梱包テープ 50m→捆包テープ50m` | 8 | 96.2 % |

All three misreads were flagged low-confidence; all numeric cells were right. With the original
JPEGs instead of the WebP copies: 97.9 % / — / 96.2 %. Page corners agree with the offline
pipeline's within 4 px. **Three synthetic documents are a sanity check, not a benchmark.**

Time per page (one browser at a time, desktop CPU, WebAssembly, one thread): corners 0.5 s,
straighten + lighting 1.4–1.6 s, detector 0.55–0.7 s, recognition 43–78 lines × 40–50 ms =
1.8–3.3 s, grid 0.12 s; **5–6.5 s in total**. Not timed on any phone.

Photograph-like degradations of the invoice / inventory photos (`outputs/paper-to-excel/ondevice/
make_degraded.py`, read through the page by the opt-in e2e test `extra photos from a folder`):

| Degradation | invoice | inventory | What happens |
|---|---|---|---|
| extra perspective (12 %, 22 % keystone), rotation 12° / 35° | 97.9–100 % | 93.6–97.4 % | fine |
| JPEG quality 25; noise σ 12 | 93.8 % | 93.6–97.4 % | a few more misreads |
| half resolution (750 × 1000) | 95.8 % | 89.7 % | small kanji degrade |
| a third of the resolution (500 × 667) | 81.2 % | 66.7 % | structure still right, text unreliable |
| Gaussian blur σ 2 / σ 3 | 87.5 % / 70.8 % | 80.8 % / 11.5 % | text collapses; at σ 3 the grid starts to break |
| motion blur 9 px | 4.2 % | 14.1 % | grid and text both wrong |
| strong light ramp + hard-edged shadow band | 97.9 % | 9.0 % | the shadow splits the sheet: wrong corners (silently) → needs manual corners |
| perspective + blur 1.5 + shadow + JPEG 40 | 79.2 % | 9.0 % (3 lines, list mode) | as above |
| desk as bright as the paper | — | — | no sheet found → manual corner editor |
| photo turned 90° without EXIF | 0 % | 6.4 % | garbage, but flagged by the "doubtful reading" warning |

### Tests

Vitest (`cv.test.ts`, `ocr.test.ts`, `structure.test.ts`, 77 tests) against
`fixtures/cv-fixtures.json`, written by `fixtures/make_cv_fixtures.py` from the Python functions
and OpenCV 5.1.0 on small synthetic images: Gaussian blur, Otsu, page mask, contour, lighting
normalisation, grey conversion, adaptive threshold and line masks are bit-exact; page corners
within 0.1 px; the bicubic warp within 2 grey levels (99 % within 1); grid positions, merged
cells, cell assignment, row kinds, numeric columns, fields and the katakana rule equal.
e2e (`e2e/paper-to-excel.spec.ts`, block "your own photo"): nothing fetched before the tap; the
three sample photos against ground truth; model 404 + retry; stalled download; missing character
table + retry; bad file / no sheet / no text; list mode; manual corners (mouse drag + keyboard);
EXIF-rotated, 12-megapixel and sideways photos. Screenshots and measured numbers:
`P2E_OUT=<dir>`; a folder of extra photos: `P2E_PHOTOS=<dir>`.

### Not verified

- **No real phone and no real photograph.** Memory use (the detector runs at 896 × 1280), speed
  and Cache Storage on iOS Safari are unknown; every input was a simulated or degraded photo.
- Handwriting, vertical text, curled or folded paper, borderless tables, several tables per page.
- The "line across a cell border" re-read is unit-tested for the geometry and ran on blurred
  inputs, but no clean sample triggers it.
- The Huber line fit starts from least squares, OpenCV from random subsets: equal to 0.1 px on
  the fixture, not bit for bit.

## Reproduce

```
uv run --no-sync python pipelines/paper-to-excel/make_samples.py   # fonts + samples + ground truth
make infer DEMO=paper-to-excel                                      # first run downloads weights and builds the worker env
make assets-check
```

Debug overlays and per-sample metrics: `outputs/paper-to-excel/`.

## Verified vs. not

Verified (2026-12-28): `make infer` runs and a second run reports all three samples `cached`;
`make assets-check` passes; overlays inspected (page outline, cell boxes and text line up; errors
are the ones listed above); pytest (46) and Vitest (88) pass; ruff / tsc / oxlint clean; e2e
passes on desktop/mobile Chromium and WebKit (44 tests incl. CSV content, BOM, injection, XLSX and
JSON download, error state); screenshots at 390 × 844 and 1440 × 900 inspected; a downloaded
`.xlsx` opened with openpyxl: merged cells present, `=1+1` stored as a string, no formula cells.

Not verified / not done:
- Real photographs, real handwriting, real business forms — only the three simulated samples.
- A real iPhone (emulated WebKit only); the downloaded files opened in real Excel / Numbers.
- The "text line straddles two cells → re-read those cells as crops" branch: unit-tested for
  detection and the worker `crops` command was run by hand, but no sample triggers it.
- Borderless tables, multiple tables per page, rotated (> 45°) or curled pages, multi-line cells.
- GPU inference for the OCR stack.
- Row-kind, numeric-column and field extraction are heuristics tuned on Japanese business forms.
