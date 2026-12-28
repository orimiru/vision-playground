"""Paper to Excel — offline pipeline. Contract: orimiru_common/pipeline.py, docs/ADDING_A_DEMO.md.

photo → page detection (classical CV) → perspective + lighting correction → layout analysis
and OCR (PaddleOCR models, CPU, in this folder's own uv environment via worker.py) →
ruled-line table structure (classical CV) → cells, row kinds, fields → evaluation against
the generator's ground truth → web assets. Details: docs/demos/paper-to-excel.md.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np
import postprocess as pp
import visualize
from orimiru_common.export import AssetWriter
from orimiru_common.paths import DATA_RAW, REPO_ROOT
from orimiru_common.pipeline import Result, RunContext, Sample
from PIL import Image

VERSION = "1"
NEEDS_GPU = False  # OCR runs on CPU (≈ 20 s per page); the shared GPU is not used
HERE = Path(__file__).resolve().parent
_MODEL_SPECS = json.loads((HERE / "models.json").read_text())
MODELS = [{k: m[k] for k in ("name", "role", "revision", "license", "url")} for m in _MODEL_SPECS]
SAMPLE_ORDER = ["invoice", "order-form", "inventory"]

RAW = DATA_RAW / "paper-to-excel"
OUT_DEBUG = REPO_ROOT / "outputs" / "paper-to-excel"
RECT_WIDTH = 1240  # rectified page width in px (A4 at 150 dpi)
LOW_CONFIDENCE = 0.9  # cells below this recognition score are flagged in the UI

_SOURCE_NOTE = (
    "Fictional document drawn by pipelines/paper-to-excel/make_samples.py (no real company, person, address or "
    "phone number) and turned into a simulated phone photo: perspective, procedural desk, uneven light, blur, "
    "noise, JPEG. Fonts: Noto Sans JP{hand} (SIL OFL 1.1)."
)
_SAMPLES = {
    "invoice": ({"ja": "請求書", "en": "Invoice"}, False),
    "order-form": ({"ja": "注文票（手書き風）", "en": "Order form (handwriting-style)"}, True),
    "inventory": ({"ja": "在庫管理表", "en": "Inventory sheet"}, False),
}


def list_samples() -> list[Sample]:
    out = []
    for sid in SAMPLE_ORDER:
        title, hand = _SAMPLES[sid]
        desc = _SOURCE_NOTE.format(hand=" and Zen Kurenaido" if hand else "")
        if hand:
            desc += (
                " The filled-in entries use a handwriting-STYLE font; this is a synthetic sample, not real handwriting."
            )
        out.append(
            Sample(
                sid,
                title,
                {"origin": "synthetic", "description": desc, "license": "CC0-1.0", "author": "Orimiru"},
                inputs=[RAW / f"{sid}.jpg", RAW / f"{sid}.gt.json"],
                config={"rectWidth": RECT_WIDTH, "lowConfidence": LOW_CONFIDENCE},
                asset_license="CC0-1.0",
            )
        )
    return out


def _worker(*args: str) -> None:
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    cmd = ["uv", "run", "--frozen", "--project", str(HERE), "python", str(HERE / "worker.py"), *args]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"OCR worker failed ({r.returncode}):\n{r.stderr[-3000:]}")


def _round_pts(pts, nd: int = 1) -> list[list[float]]:
    return [[round(float(x), nd), round(float(y), nd)] for x, y in np.asarray(pts).reshape(-1, 2)]


def _clean(line: dict) -> dict:
    return line | {"text": pp.fix_katakana_lookalikes(line["text"])}


def run(sample: Sample, out: AssetWriter, ctx: RunContext) -> Result:
    photo = cv2.imread(str(sample.inputs[0]))
    gt = json.loads(sample.inputs[1].read_text())
    ph, pw = photo.shape[:2]

    # 1-2. document detection + perspective correction (classical CV)
    quad = pp.detect_page_quad(photo)
    rw, rh = pp.rectified_size(quad, RECT_WIDTH)
    hmat = pp.homography_from_quad(quad, rw, rh)  # photo → rectified
    hinv = np.linalg.inv(hmat)
    rect = pp.normalize_illumination(cv2.warpPerspective(photo, hmat, (rw, rh), flags=cv2.INTER_CUBIC))
    rect_path = ctx.work_dir / "rectified.png"
    cv2.imwrite(str(rect_path), rect)

    # 3-4. layout analysis + OCR (models, isolated env)
    ocr_path = ctx.work_dir / "ocr.json"
    _worker("page", "--image", str(rect_path), "--out", str(ocr_path))
    ocr = json.loads(ocr_path.read_text())
    lines = [_clean(ln) for ln in ocr["lines"]]

    # 5. table structure: ruled lines inside the table region proposed by the layout model
    tables = sorted((r for r in ocr["layout"] if r["label"] == "table"), key=lambda r: -r["score"])
    region = None
    if tables:
        x0, y0, x1, y1 = tables[0]["bbox"]
        region = (x0 - 25, y0 - 25, x1 + 25, y1 + 25)
    grid = pp.detect_table_grid(cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY), region)
    outside, straddling = pp.assign_lines_to_cells(grid.cells, lines, grid.bbox)
    reread = 0
    if straddling:
        # a text line was detected across a cell border: read the touched cells one by one
        ids = {id(s) for s in straddling}
        touched = [c for c in grid.cells if any(id(t) in ids for t in c.texts)]
        for s in straddling:
            sx0, sy0, sx1, sy1 = pp.poly_bbox(s["poly"])
            for c in grid.cells:
                bx0, by0, bx1, by1 = c.bbox
                if c not in touched and min(sx1, bx1) - max(sx0, bx0) > 8 and min(sy1, by1) - max(sy0, by0) > 8:
                    touched.append(c)
        boxes_path, crops_path = ctx.work_dir / "boxes.json", ctx.work_dir / "crops.json"
        boxes_path.write_text(json.dumps([list(c.bbox) for c in touched]))
        _worker("crops", "--image", str(rect_path), "--boxes", str(boxes_path), "--out", str(crops_path))
        for c, crop_lines in zip(touched, json.loads(crops_path.read_text())["crops"], strict=True):
            c.texts = [_clean(ln) for ln in crop_lines]
        reread = len(touched)

    # 6. structured extraction
    cells = []
    for c in grid.cells:
        text, conf = pp.cell_text(c)
        cells.append(
            {
                "row": c.row,
                "col": c.col,
                "rowSpan": c.row_span,
                "colSpan": c.col_span,
                "text": text,
                "confidence": None if conf is None else round(conf, 3),
                "bbox": [round(float(v), 1) for v in c.bbox],
                "quad": _round_pts(pp.map_points(hinv, pp.bbox_to_quad(c.bbox))),
            }
        )
    n_rows, n_cols = len(grid.ys) - 1, len(grid.xs) - 1
    row_kinds = pp.classify_rows(n_rows, n_cols, cells)
    texts = []
    for ln in outside:
        b = pp.poly_bbox(ln["poly"])
        texts.append(
            {
                "text": ln["text"],
                "confidence": round(ln["score"], 3),
                "bbox": [round(v, 1) for v in b],
                "quad": _round_pts(pp.map_points(hinv, pp.bbox_to_quad(b))),
            }
        )
    fields = pp.extract_fields(texts)

    # evaluation against the generator's ground truth (never used to alter the output)
    ev = pp.evaluate_table(cells, gt["table"]["cells"])
    gt_quad = np.array(gt["photo"]["pageQuad"])
    gt_h = cv2.getPerspectiveTransform(
        np.float32(
            [[0, 0], [gt["page"]["width"], 0], [gt["page"]["width"], gt["page"]["height"]], [0, gt["page"]["height"]]]
        ),
        gt_quad.astype(np.float32),
    )
    gt_by_pos = {(c["row"], c["col"]): c for c in gt["table"]["cells"]}
    ious = [
        pp.quad_iou(c["quad"], pp.map_points(gt_h, pp.bbox_to_quad(gt_by_pos[(c["row"], c["col"])]["bboxPage"])))
        for c in cells
        if (c["row"], c["col"]) in gt_by_pos
    ]
    evaluation = {
        "against": "ground truth written by make_samples.py",
        "rowsMatch": n_rows == gt["table"]["nRows"],
        "colsMatch": n_cols == gt["table"]["nCols"],
        **ev,
        "pageCornerErrorPx": round(pp.corner_error(quad, gt_quad), 2),
        "meanCellIoU": round(float(np.mean(ious)), 4) if ious else 0.0,
    }

    table = {
        "version": 1,
        "photo": {"width": pw, "height": ph},
        "rectified": {"width": rw, "height": rh},
        "pageQuad": _round_pts(quad),
        "homography": [round(float(v), 9) for v in hmat.ravel()],
        "lowConfidence": LOW_CONFIDENCE,
        "table": {
            "nRows": n_rows,
            "nCols": n_cols,
            "bbox": [round(float(v), 1) for v in (grid.xs[0], grid.ys[0], grid.xs[-1], grid.ys[-1])],
            "rowKinds": row_kinds,
            "numericCols": pp.numeric_columns(n_cols, cells, row_kinds),
            "cells": cells,
        },
        "texts": texts,
        "fields": fields,
        "evaluation": evaluation,
    }

    # debug overlays — look at these (AGENTS.md: model output must be looked at)
    OUT_DEBUG.mkdir(parents=True, exist_ok=True)
    wrong = {(e["row"], e["col"]) for e in ev["errors"]}
    visualize.photo_overlay(photo, quad, [c["quad"] for c in cells], gt_quad).save(
        OUT_DEBUG / f"{sample.id}.photo-overlay.png"
    )
    visualize.table_overlay(rect, cells, texts, wrong, LOW_CONFIDENCE, RAW / "fonts" / "NotoSansJP[wght].ttf").save(
        OUT_DEBUG / f"{sample.id}.table-overlay.png"
    )
    (OUT_DEBUG / f"{sample.id}.evaluation.json").write_text(
        json.dumps(
            evaluation | {"timing": ocr["timing"], "versions": ocr["versions"], "rereadCells": reread},
            ensure_ascii=False,
            indent=1,
        )
    )

    # export
    photo_rgb = Image.fromarray(cv2.cvtColor(photo, cv2.COLOR_BGR2RGB))
    rect_rgb = Image.fromarray(cv2.cvtColor(rect, cv2.COLOR_BGR2RGB))
    out.image("photo", "photo.webp", photo_rgb, quality=78, description="Input photo (simulated phone photo)")
    out.image(
        "rectified", "rectified.webp", rect_rgb, quality=78, description="Perspective- and lighting-corrected page"
    )
    thumb = photo_rgb.copy()
    thumb.thumbnail((320, 320))
    out.image("thumbnail", "thumb.webp", thumb, quality=70)
    out.json("table", "table.json", table, description="Recognised table: cells, geometry, homography, evaluation")

    low = sum(1 for c in cells if c["confidence"] is not None and c["confidence"] < LOW_CONFIDENCE)
    return Result(
        data_kind="model-output",
        image_size=(pw, ph),
        data={
            "kind": gt["kind"],
            "rows": n_rows,
            "cols": n_cols,
            "cells": len(cells),
            "lowConfidenceCells": low,
            "ocrSec": ocr["timing"]["ocrSec"],
            "evaluation": {
                k: evaluation[k]
                for k in (
                    "cellAccuracyNormalized",
                    "cellAccuracyStrict",
                    "cerNormalized",
                    "cerStrict",
                    "structureMatch",
                )
            },
        },
        notes={
            "coordinates": "All coordinates are pixels, origin top-left. imageWidth/imageHeight describe photo.webp.",
            "cell.bbox": "[x0, y0, x1, y1] in rectified.webp pixels (table.json 'rectified' gives its size).",
            "cell.quad": "4 points TL, TR, BR, BL in photo.webp pixels = inverse homography applied to bbox corners.",
            "homography": "3x3 row-major, maps photo pixels [x, y, 1]^T to rectified pixels (divide by w).",
            "pageQuad": "Detected sheet corners TL, TR, BR, BL in photo pixels.",
            "confidence": "Lowest text-line recognition score in the cell (0-1); null when no text was found.",
            "rowKinds": "header | body | summary, a heuristic (see postprocess.classify_rows).",
            "whatIsModelOutput": "Text, confidence and the table region come from the listed models. Page corners, "
            "perspective/lighting correction and the row/column grid (ruled lines) are classical computer vision. "
            "Recognised text passes two fixed clean-up rules (non-Japanese kanji forms → Japanese forms via OpenCC; "
            "katakana look-alikes such as 一→ー next to katakana). Nothing is corrected by hand.",
            "evaluation": "Compared with the generator's ground truth. 'Normalized' = NFKC + whitespace removed.",
        },
        license_notes="Sample documents are fictional and self-generated (dedicated to the public domain, CC0-1.0). "
        "Rendered with Noto Sans JP and Zen Kurenaido, both SIL OFL 1.1 (documents made with OFL fonts are unrestricted).",
    )
