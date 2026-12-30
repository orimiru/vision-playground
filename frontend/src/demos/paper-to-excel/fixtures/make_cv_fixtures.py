"""Reference outputs of pipelines/paper-to-excel/postprocess.py (and of the OpenCV calls it
makes) for cv.test.ts, structure.test.ts and ocr.test.ts. Inputs are small synthetic images
drawn here, so nothing outside the repository is needed. Run from the repository root:

    uv run --no-sync python frontend/src/demos/paper-to-excel/fixtures/make_cv_fixtures.py
"""

from __future__ import annotations

import base64
import copy
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "pipelines" / "paper-to-excel"))
import postprocess as pp  # noqa: E402

OUT = Path(__file__).with_name("cv-fixtures.json")


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def bits(mask: np.ndarray) -> str:
    return b64(np.packbits(mask.reshape(-1) > 0))


def element_rows(k: int) -> list[list[int]]:
    el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    c = k // 2
    rows = []
    for i in range(k):
        xs = np.flatnonzero(el[i])
        if len(xs):
            assert len(xs) == xs[-1] - xs[0] + 1
            rows.append([i - c, int(xs[0]) - c, int(xs[-1]) - c])
    return rows


def photo_fixture(rng: np.random.Generator) -> dict:
    """A bright sheet with dark 'text' on a darker, textured desk, seen at an angle."""
    w, h = 150, 200
    desk = np.zeros((h, w, 3), np.float32)
    desk[:] = (60, 85, 120)  # BGR, brownish
    desk += 14 * np.sin(np.arange(w)[None, :, None] / 5.0) + rng.normal(0, 5, (h, w, 1))
    page = np.full((260, 190, 3), 236, np.float32)
    for y in range(24, 240, 14):
        cv2.line(page, (18, y), (int(rng.integers(70, 172)), y), (40, 40, 40), 2)
    cv2.rectangle(page, (18, 150), (172, 236), (30, 30, 30), 1)
    quad = np.float32([[24.5, 31.2], [128.3, 22.4], [136.9, 171.6], [16.8, 178.9]])
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [190, 0], [190, 260], [0, 260]]), quad)
    warped = cv2.warpPerspective(page, m, (w, h), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.ones((260, 190), np.float32), m, (w, h), flags=cv2.INTER_LINEAR)[..., None]
    img = desk * (1 - mask) + warped * mask
    img *= np.linspace(1.0, 0.78, h, dtype=np.float32)[:, None, None]  # lighting ramp
    bgr = np.clip(cv2.GaussianBlur(img, (0, 0), 0.7) + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)

    mn = bgr.min(axis=2)
    blur = cv2.GaussianBlur(mn, (0, 0), 3)
    otsu, mask0 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    cleaned = cv2.morphologyEx(cv2.morphologyEx(mask0, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(contours, key=cv2.contourArea)
    q = pp.detect_page_quad(bgr)
    rw, rh = pp.rectified_size(q, 120)
    hmat = pp.homography_from_quad(q, rw, rh)
    rect = cv2.warpPerspective(bgr, hmat, (rw, rh), flags=cv2.INTER_CUBIC)
    norm = pp.normalize_illumination(rect)
    return {
        "width": w,
        "height": h,
        "rgb": b64(bgr[..., ::-1]),
        "blur3": b64(blur),
        "otsu": int(otsu),
        "mask": bits(cleaned),
        "contourArea": float(cv2.contourArea(cnt)),
        "contourPoints": len(cnt),
        "trueQuad": quad.tolist(),
        "quad": q.tolist(),
        "rectified": [rw, rh],
        "homography": hmat.ravel().tolist(),
        "rect": b64(rect[..., ::-1]),
        "normalized": b64(norm[..., ::-1]),
        "gray": b64(cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)),
    }


def grid_fixture(rng: np.random.Generator) -> dict:
    """A ruled table with merged cells, some text-like strokes, a stray underline and uneven light."""
    w, h = 330, 250
    img = np.full((h, w), 238, np.float32)
    xs, ys = [30, 95, 170, 235, 300], [50, 85, 120, 155, 190, 225]
    for y in ys:
        cv2.line(img, (xs[0], y), (xs[-1], y), 35, 2)
    for x in xs:
        cv2.line(img, (x, ys[0]), (x, ys[-1]), 35, 2)
    # merged cells: (row 0, cols 1-2) and (rows 1-2, col 3), and a summary row whose label spans 3 columns
    cv2.line(img, (xs[2], ys[0] + 2), (xs[2], ys[1] - 2), 238, 4)
    cv2.line(img, (xs[3] + 2, ys[2]), (xs[4] - 2, ys[2]), 238, 4)
    for x in xs[1:3]:
        cv2.line(img, (x, ys[4] + 2), (x, ys[5] - 2), 238, 4)
    for r in range(5):
        for c in range(4):
            if rng.random() < 0.75:
                x, y = xs[c] + 8, ys[r] + 17
                for i in range(int(rng.integers(2, 6))):
                    cv2.rectangle(img, (x + i * 8, y - 5), (x + i * 8 + 5, y + 4), 50, 1)
    cv2.line(img, (40, 28), (150, 28), 40, 1)  # a title underline, not part of the table
    cv2.line(img, (2, 0), (2, h), 60, 3)  # the desk showing at the sheet's edge
    img *= np.linspace(1.0, 0.8, w, dtype=np.float32)[None, :]
    gray = np.clip(cv2.GaussianBlur(img, (0, 0), 0.6) + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)
    out = {"width": w, "height": h, "gray": b64(gray), "masks": []}
    out["binary"] = bits(cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 12))
    for min_len in (15, 16, 40):
        hor, ver = pp.line_masks(gray, min_len)
        out["masks"].append({"minLen": min_len, "hor": bits(hor), "ver": bits(ver)})
    hor, ver = pp.line_masks(gray, 40)
    for m in (hor, ver):
        m[:10], m[-10:], m[:, :10], m[:, -10:] = 0, 0, 0, 0
    out["tableBbox"] = list(pp.find_table_bbox(hor, ver))
    g = pp.detect_table_grid(gray)
    out["grid"] = {
        "xs": g.xs,
        "ys": g.ys,
        "bbox": list(g.bbox),
        "cells": [[c.row, c.col, c.row_span, c.col_span, *c.bbox] for c in g.cells],
    }
    blank = np.full((120, 200), 230, np.uint8)
    try:
        pp.detect_table_grid(blank)
        out["blankRaises"] = False
    except ValueError:
        out["blankRaises"] = True
    return out


def separators_fixture() -> list[dict]:
    cases = []
    rng = np.random.default_rng(5)
    for rows, cols in ((3, 4), (4, 3), (2, 2), (1, 5)):
        xs = [float(10 + 40 * i) for i in range(cols + 1)]
        ys = [float(5 + 30 * i) for i in range(rows + 1)]
        h_sep = rng.random((max(rows - 1, 0), cols)) > 0.3
        v_sep = rng.random((rows, max(cols - 1, 0))) > 0.3
        cells = pp.cells_from_separators(xs, ys, h_sep, v_sep)
        cases.append(
            {
                "xs": xs,
                "ys": ys,
                "hSep": h_sep.tolist(),
                "vSep": v_sep.tolist(),
                "cells": [[c.row, c.col, c.row_span, c.col_span, *c.bbox] for c in cells],
            }
        )
    return cases


def structure_fixture() -> dict:
    """Text → cells, row kinds, numeric columns, fields and the text clean-up, on a hand-made table."""
    xs, ys = [100.0, 180.0, 520.0, 640.0, 800.0], [300.0, 360.0, 420.0, 480.0, 540.0, 600.0]
    h_sep = np.ones((4, 4), bool)
    v_sep = np.ones((5, 3), bool)
    v_sep[4, 0] = v_sep[4, 1] = False  # totals label spans three columns
    cells = pp.cells_from_separators(xs, ys, h_sep, v_sep)

    def line(text: str, x0: float, y0: float, x1: float, y1: float, score: float) -> dict:
        return {"text": text, "score": score, "poly": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]}

    lines = [
        line("No.", 110, 312, 160, 345, 0.99),
        line("品名", 300, 312, 380, 346, 0.98),
        line("数量", 540, 313, 610, 345, 0.97),
        line("金額", 680, 312, 760, 346, 0.99),
        line("1", 130, 372, 150, 405, 0.99),
        line("コピー用紙", 190, 371, 330, 406, 0.93),
        line("A4 500枚", 190, 391, 300, 415, 0.88),
        line("10", 600, 372, 632, 405, 0.99),
        line("4,800", 700, 372, 790, 405, 0.995),
        line("2", 130, 432, 150, 465, 0.99),
        line("ボールペン", 190, 432, 330, 466, 0.96),
        line("ペン 12", 400, 432, 640, 466, 0.91),  # one detection across two cells
        line("1,440", 700, 432, 790, 465, 0.99),
        line("3", 130, 492, 150, 525, 0.99),
        line("付箋", 190, 492, 250, 525, 0.72),
        line("5", 615, 492, 632, 525, 0.99),
        line("△500", 700, 492, 790, 525, 0.97),
        line("合計", 300, 552, 380, 585, 0.99),
        line("5,740", 700, 552, 790, 585, 0.99),
        line("請求書", 380, 80, 560, 140, 0.999),
        line("発行日：2026年4月15日", 560, 180, 800, 210, 0.98),
        line("担当: 見本 太郎", 100, 180, 300, 210, 0.97),
        line("備考 なし", 100, 640, 300, 670, 0.95),
    ]
    work = copy.deepcopy(cells)
    outside, straddling = pp.assign_lines_to_cells(work, lines, (100, 300, 800, 600))
    out_cells = []
    for c in work:
        text, conf = pp.cell_text(c)
        out_cells.append(
            {
                "row": c.row,
                "col": c.col,
                "rowSpan": c.row_span,
                "colSpan": c.col_span,
                "text": text,
                "confidence": conf,
                "bbox": list(c.bbox),
            }
        )
    kinds = pp.classify_rows(5, 4, out_cells)
    texts = [{"text": t["text"]} for t in outside]
    katakana = [
        "コピ一用紙",
        "力ッ夕ー替刃",
        "一月",
        "力一",
        "ビル一階",
        "A-1001",
        "テ-プ-50m",
        "セロ八ンテ—プ",
        "ラベル シ一ル",
        "卜レー",
        "",
    ]
    numeric = ["1,200", "¥1,200", "１，２００円", "△500", "10%", "A-1001", "12個", "3.5", "", "1,2", "-30", "１２"]
    return {
        "xs": xs,
        "ys": ys,
        "gridBbox": [100, 300, 800, 600],
        "grid": [[c.row, c.col, c.row_span, c.col_span, *c.bbox] for c in cells],
        "lines": lines,
        "cells": out_cells,
        "outside": [lines.index(t) for t in outside],
        "straddling": [lines.index(t) for t in straddling],
        "rowKinds": kinds,
        "numericCols": pp.numeric_columns(4, out_cells, kinds),
        "fields": pp.extract_fields(texts),
        "katakana": [[s, pp.fix_katakana_lookalikes(s)] for s in katakana],
        "numeric": [[s, pp.looks_numeric(s)] for s in numeric],
    }


# --- OCR pre/post-processing. Reference: outputs/ondevice-eval/ocr/light_ocr.py (git-ignored
# evaluation code, the implementation the published accuracy figures were measured with);
# the three functions are copied here unchanged apart from taking arrays instead of sessions.


def det_boxes(prob: np.ndarray, w: int, h: int, thresh=0.3, box_thresh=0.6, unclip=1.5) -> list[dict]:
    nh, nw = prob.shape
    mask = (prob > thresh).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes = []
    for i in range(1, n):
        x0, y0, bw, bh, area = stats[i]
        if bw < 3 or bh < 3:
            continue
        comp = labels[y0 : y0 + bh, x0 : x0 + bw] == i
        score = float(prob[y0 : y0 + bh, x0 : x0 + bw][comp].mean())
        if score < box_thresh:
            continue
        d = (bw * bh) * unclip / (2 * (bw + bh))
        fx, fy = w / nw, h / nh
        bx0, by0 = max(0.0, (x0 - d) * fx), max(0.0, (y0 - d) * fy)
        bx1, by1 = min(float(w), (x0 + bw + d) * fx), min(float(h), (y0 + bh + d) * fy)
        boxes.append({"bbox": [bx0, by0, bx1, by1], "detScore": score})
    boxes.sort(key=lambda b: (round(b["bbox"][1] / 10), b["bbox"][0]))
    return boxes


def det_size(w: int, h: int, long_side: int) -> tuple[int, int]:
    sc = min(1.0, long_side / max(h, w))
    return max(32, int(round(w * sc / 32)) * 32), max(32, int(round(h * sc / 32)) * 32)


def rec_input(crop_bgr: np.ndarray, height=48, min_w=320, max_w=3200) -> np.ndarray:
    h, w = crop_bgr.shape[:2]
    tw = min(max_w, max(1, math.ceil(height * w / h)))
    img = cv2.resize(crop_bgr, (tw, height), interpolation=cv2.INTER_LINEAR)
    x = (img.astype(np.float32) / 255.0 - 0.5) / 0.5
    canvas = np.zeros((height, max(min_w, tw), 3), np.float32)
    canvas[:, :tw] = x
    return canvas.transpose(2, 0, 1)


def ctc(out: np.ndarray, chars: list[str]) -> tuple[str, float]:
    idx, p = out.argmax(1), out.max(1)
    text, scores, prev = [], [], 0
    for i, pi in zip(idx, p, strict=True):
        if i != 0 and i != prev:
            text.append(chars[i] if i < len(chars) else "")
            scores.append(float(pi))
        prev = i
    return "".join(text), (float(np.mean(scores)) if scores else 0.0)


def rec_case(crop: np.ndarray) -> dict:
    """The tensor as 8-bit values (v * 127.5 + 127.5); only the columns that hold the image, the rest is zero padding."""
    t = rec_input(crop)
    h, w = crop.shape[:2]
    tw = min(3200, max(1, math.ceil(48 * w / h)))
    assert not t[:, :, tw:].any()
    return {
        "width": w,
        "height": h,
        "rgb": b64(crop[..., ::-1]),
        "tensorWidth": int(t.shape[2]),
        "imageWidth": tw,
        "tensor": b64((t[:, :, :tw] * 127.5 + 127.5).round().astype(np.uint8)),
    }


def ocr_fixture(rng: np.random.Generator) -> dict:
    nw, nh, w, h = 96, 64, 150, 96
    prob = np.zeros((nh, nw), np.float32)
    for x0, y0, x1, y1, v in (
        (6, 5, 40, 12, 0.9),
        (50, 6, 90, 13, 0.8),
        (8, 30, 30, 38, 0.95),
        (40, 31, 44, 33, 0.9),
        (60, 44, 92, 52, 0.5),
        (4, 54, 60, 60, 0.7),
    ):
        prob[y0:y1, x0:x1] = v
    prob[40:42, 10:20] = 0.9  # too thin
    prob = np.clip(prob + rng.normal(0, 0.03, prob.shape).astype(np.float32) * (prob > 0), 0, 1).astype(np.float32)
    crop = rng.integers(0, 256, (37, 131, 3), dtype=np.uint8)
    crop = cv2.GaussianBlur(crop, (0, 0), 1.5)
    wide = cv2.GaussianBlur(rng.integers(0, 256, (20, 60, 3), dtype=np.uint8), (0, 0), 1.2)
    chars = ["<blank>", *"あいう一二三ABC", " "]
    t, c = 14, len(chars)
    logits = rng.random((t, c)).astype(np.float32) * 0.3
    for i, k in enumerate([0, 1, 1, 0, 1, 4, 4, 0, 0, 7, 10, 10, 9, 0]):
        logits[i, k] = 0.6 + 0.03 * i
    text, score = ctc(logits, chars)
    return {
        "detSizes": [
            [w_, h_, long, *det_size(w_, h_, long)]
            for w_, h_, long in (
                (1240, 1754, 1280),
                (1240, 1790, 1760),
                (1240, 1770, 1760),
                (1500, 2000, 1280),
                (40, 20, 1280),
                (1240, 1744, 1760),
                (1240, 1680, 1760),
            )
        ],
        "det": {"nw": nw, "nh": nh, "width": w, "height": h, "prob": b64(prob), "boxes": det_boxes(prob, w, h)},
        "rec": [
            rec_case(crop),
            rec_case(wide),
        ],
        "ctc": {"chars": chars, "steps": t, "logits": b64(logits), "text": text, "score": score},
    }


def main() -> None:
    rng = np.random.default_rng(20261231)
    data = {
        "opencv": cv2.__version__,
        "elements": {str(k): element_rows(k) for k in (3, 5, 7, 15, 25)},
        "kernels": {
            str(s): (cv2.getGaussianKernel(int(round(s * 6 + 1)) | 1, s).ravel() * 256).tolist() for s in (1, 3, 15)
        },
        "photo": photo_fixture(rng),
        "table": grid_fixture(rng),
        "separators": separators_fixture(),
        "structure": structure_fixture(),
        "ocr": ocr_fixture(rng),
    }
    OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} kB)")
    print("page quad", np.round(data["photo"]["quad"], 2).tolist(), "true", data["photo"]["trueQuad"])
    print(
        "grid", data["table"]["grid"]["xs"], data["table"]["grid"]["ys"], len(data["table"]["grid"]["cells"]), "cells"
    )
    print(
        "structure",
        data["structure"]["rowKinds"],
        data["structure"]["numericCols"],
        data["structure"]["fields"],
        data["structure"]["straddling"],
    )
    print("det boxes", len(data["ocr"]["det"]["boxes"]), "ctc", data["ocr"]["ctc"]["text"], data["ocr"]["ctc"]["score"])


if __name__ == "__main__":
    main()
