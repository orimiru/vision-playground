# Demo 06 — Paper to Excel

Photo of a paper form → editable table → Excel / CSV / JSON, with every cell linked to the
place on the photo it was read from. Inference modes: **precomputed** (OCR ran offline) +
**interactive** (linking, editing, totals and file export run in the browser).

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

## Measured results (2026-12-28, this PC, CPU)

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

Timing (CPU, Intel Core Ultra 9 285, other jobs running on the machine): worker model load ≈ 1 s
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
