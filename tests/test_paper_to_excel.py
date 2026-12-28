"""Pure post-processing of the Paper to Excel pipeline (no models, no OCR env needed)."""

import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[1] / "pipelines" / "paper-to-excel" / "postprocess.py"
_spec = importlib.util.spec_from_file_location("paper_to_excel_postprocess", _PATH)
pp = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = pp  # dataclasses resolve their module through sys.modules
_spec.loader.exec_module(pp)


# ---------------------------------------------------------------- quads & homography


@pytest.mark.parametrize("shift", range(4))
@pytest.mark.parametrize("reverse", [False, True])
def test_order_quad_is_tl_tr_br_bl_for_any_input_order(shift, reverse):
    quad = np.array([[12, 20], [410, 35], [395, 590], [5, 570]], float)  # TL TR BR BL
    pts = np.roll(quad, shift, axis=0)
    if reverse:
        pts = pts[::-1]
    assert np.allclose(pp.order_quad(pts), quad)


def test_order_quad_handles_a_rotated_sheet():
    a = np.deg2rad(20)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    base = np.array([[-100, -150], [100, -150], [100, 150], [-100, 150]], float)
    quad = base @ rot.T + 500
    assert np.allclose(pp.order_quad(quad[[2, 0, 3, 1]]), quad)


def test_homography_maps_corners_and_round_trips():
    quad = np.array([[100, 80], [900, 120], [860, 1300], [60, 1250]], float)
    w, h = pp.rectified_size(quad, 620)
    assert w == 620 and h == pytest.approx(620 * pp.quad_size(quad)[1] / pp.quad_size(quad)[0], abs=1)
    hmat = pp.homography_from_quad(quad, w, h)
    assert np.allclose(pp.map_points(hmat, quad), [[0, 0], [w, 0], [w, h], [0, h]], atol=1e-3)
    pts = np.array([[300.0, 400.0], [512.5, 77.0], [10.0, 10.0]])
    back = pp.map_points(np.linalg.inv(hmat), pp.map_points(hmat, pts))
    assert np.allclose(back, pts, atol=1e-4)


def test_map_points_applies_the_perspective_divide():
    hmat = np.array([[1, 0, 0], [0, 1, 0], [0.001, 0, 1]], float)
    assert np.allclose(pp.map_points(hmat, [[1000, 500]]), [[500, 250]])


def test_bbox_to_quad_order():
    assert pp.bbox_to_quad([1, 2, 5, 9]).tolist() == [[1, 2], [5, 2], [5, 9], [1, 9]]


def _synthetic_photo(quad, size=(900, 1200)):
    img = np.full((size[1], size[0], 3), (60, 84, 112), np.uint8)  # brown desk (BGR)
    page = np.full((700, 500, 3), 245, np.uint8)
    cv2.putText(page, "TEST", (80, 200), cv2.FONT_HERSHEY_SIMPLEX, 3, (30, 30, 30), 8)
    hmat = cv2.getPerspectiveTransform(np.float32([[0, 0], [500, 0], [500, 700], [0, 700]]), np.float32(quad))
    mask = cv2.warpPerspective(np.full((700, 500), 255, np.uint8), hmat, size)
    warped = cv2.warpPerspective(page, hmat, size)
    img[mask > 127] = warped[mask > 127]
    return img


def test_detect_page_quad_on_a_synthetic_photo():
    quad = np.array([[150, 120], [760, 170], [800, 1080], [90, 1010]], float)
    found = pp.detect_page_quad(_synthetic_photo(quad))
    assert pp.corner_error(found, quad) < 4.0


def test_detect_page_quad_rejects_a_photo_without_a_sheet():
    with pytest.raises(ValueError):
        pp.detect_page_quad(np.full((400, 300, 3), (60, 84, 112), np.uint8))


# ---------------------------------------------------------------- grid


def test_cluster_positions_merges_within_tolerance_and_weights_the_mean():
    out = pp.cluster_positions([100, 103, 200, 98], [10, 30, 5, 10], tol=6)
    assert len(out) == 2
    assert out[0][0] == pytest.approx((100 * 10 + 103 * 30 + 98 * 10) / 50) and out[0][1] == 50
    assert out[1] == (200.0, 5.0)
    assert pp.cluster_positions([], [], 5) == []


def test_cells_from_separators_merges_col_and_row_spans():
    xs, ys = [0, 10, 20, 30], [0, 5, 10, 15]
    h_sep = np.ones((2, 3), bool)
    v_sep = np.ones((3, 2), bool)
    v_sep[0, 0] = False  # row 0: cols 0-1 merged
    h_sep[1, 2] = False  # col 2: rows 1-2 merged
    cells = {(c.row, c.col): c for c in pp.cells_from_separators(xs, ys, h_sep, v_sep)}
    assert (cells[(0, 0)].row_span, cells[(0, 0)].col_span, cells[(0, 0)].bbox) == (1, 2, (0, 0, 20, 5))
    assert (cells[(1, 2)].row_span, cells[(1, 2)].col_span, cells[(1, 2)].bbox) == (2, 1, (20, 5, 30, 15))
    assert (0, 1) not in cells and (2, 2) not in cells
    assert len(cells) == 7
    covered = sum(c.row_span * c.col_span for c in cells.values())
    assert covered == 9


def test_cells_from_separators_never_emits_an_l_shaped_cell():
    xs, ys = [0, 10, 20], [0, 10, 20]
    h_sep = np.ones((1, 2), bool)
    v_sep = np.ones((2, 1), bool)
    v_sep[0, 0] = False  # (0,0)+(0,1)
    h_sep[0, 0] = False  # (0,0)+(1,0)  → L shape
    cells = pp.cells_from_separators(xs, ys, h_sep, v_sep)
    assert len(cells) == 4 and all(c.row_span == 1 and c.col_span == 1 for c in cells)


def _draw_table(xs, ys, skip_v=(), skip_h=(), size=(700, 500), angle=0.0):
    """Ruled table on white. skip_v: (row, x-index) segments to omit; skip_h: (y-index, col)."""
    img = np.full((size[1], size[0]), 245, np.uint8)
    for yi, y in enumerate(ys):
        for c in range(len(xs) - 1):
            if (yi, c) not in skip_h:
                cv2.line(img, (xs[c], y), (xs[c + 1], y), 30, 2)
    for xi, x in enumerate(xs):
        for r in range(len(ys) - 1):
            if (r, xi) not in skip_v:
                cv2.line(img, (x, ys[r]), (x, ys[r + 1]), 30, 2)
    cv2.putText(img, "123", (xs[0] + 10, ys[0] + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 30, 2)
    cv2.line(img, (40, 30), (400, 30), 30, 2)  # an underline outside the table must be ignored
    if angle:
        m = cv2.getRotationMatrix2D((size[0] / 2, size[1] / 2), angle, 1.0)
        img = cv2.warpAffine(img, m, size, borderValue=245)
    return img


def test_detect_table_grid_recovers_rows_columns_and_positions():
    xs, ys = [60, 200, 380, 520, 640], [100, 150, 200, 250, 300, 350]
    grid = pp.detect_table_grid(_draw_table(xs, ys))
    assert len(grid.xs) == 5 and len(grid.ys) == 6 and len(grid.cells) == 20
    assert np.allclose(grid.xs, xs, atol=2) and np.allclose(grid.ys, ys, atol=2)
    assert all(c.row_span == 1 and c.col_span == 1 for c in grid.cells)


def test_detect_table_grid_finds_merged_cells():
    xs, ys = [60, 200, 380, 520, 640], [100, 150, 200, 250, 300, 350]
    img = _draw_table(xs, ys, skip_v={(4, 1), (4, 2)}, skip_h={(1, 3)})
    cells = {(c.row, c.col): c for c in pp.detect_table_grid(img).cells}
    assert (cells[(4, 0)].row_span, cells[(4, 0)].col_span) == (1, 3)  # totals label across 3 columns
    assert (cells[(0, 3)].row_span, cells[(0, 3)].col_span) == (2, 1)  # two-row header cell
    assert len(cells) == 20 - 2 - 1


def test_detect_table_grid_tolerates_slight_skew_and_region_restriction():
    xs, ys = [60, 200, 380, 520, 640], [100, 150, 200, 250, 300, 350]
    grid = pp.detect_table_grid(_draw_table(xs, ys, angle=0.4), region=(30, 70, 670, 380))
    assert (len(grid.ys) - 1, len(grid.xs) - 1) == (5, 4)


def test_detect_table_grid_raises_without_a_table():
    with pytest.raises(ValueError):
        pp.detect_table_grid(np.full((300, 300), 245, np.uint8))


# ---------------------------------------------------------------- text → cells


def _line(text, x0, y0, x1, y1, score=0.99):
    return {"text": text, "score": score, "poly": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]}


def _grid_2x2():
    return [
        pp.GridCell(0, 0, bbox=(0, 0, 100, 50)),
        pp.GridCell(0, 1, bbox=(100, 0, 200, 50)),
        pp.GridCell(1, 0, bbox=(0, 50, 100, 100)),
        pp.GridCell(1, 1, bbox=(100, 50, 200, 100)),
    ]


def test_assign_lines_to_cells_by_overlap_and_reports_outside_and_straddling():
    cells = _grid_2x2()
    lines = [
        _line("a", 10, 10, 60, 40),
        _line("b", 120, 12, 190, 38),
        _line("title", 10, -60, 150, -30),  # above the table
        _line("wide", 60, 60, 150, 90),  # 40 px in (1,0), 50 px in (1,1)
        _line("nudge", 92, 60, 190, 90),  # overhangs by 8 px only
    ]
    outside, straddling = pp.assign_lines_to_cells(cells, lines, (0, 0, 200, 100))
    assert [ln["text"] for ln in outside] == ["title"]
    assert [ln["text"] for ln in straddling] == ["wide"]
    assert [t["text"] for t in cells[0].texts] == ["a"] and [t["text"] for t in cells[1].texts] == ["b"]
    assert {t["text"] for t in cells[3].texts} == {"wide", "nudge"}


def test_cell_text_reading_order_and_min_confidence():
    c = pp.GridCell(0, 0, bbox=(0, 0, 300, 100))
    c.texts = [
        _line("right", 150, 10, 250, 40, 0.8),
        _line("below", 10, 55, 100, 85, 0.95),
        _line("left", 10, 12, 100, 42, 0.99),
    ]
    assert pp.cell_text(c) == ("left right below", 0.8)
    assert pp.cell_text(pp.GridCell(0, 0)) == ("", None)


@pytest.mark.parametrize(
    ("raw", "fixed"),
    [
        ("段ボ一ル箱", "段ボール箱"),
        ("緩衝材口一ル", "緩衝材ロール"),
        ("株式会社才リ儿見本工房", "株式会社オリル見本工房"),
        ("手書き風フォン卜", "手書き風フォント"),
        ("コピ-用紙", "コピー用紙"),
        ("一月の売上", "一月の売上"),  # kanji 一 without katakana before it stays
        ("見本工房", "見本工房"),
        ("力一替刃", "力一替刃"),  # no real katakana neighbour: deliberately left alone
        ("A-1001", "A-1001"),
        ("ルーム-A", "ルーム-A"),
        ("リンゴ二個", "リンゴ二個"),
        ("一ル", "一ル"),  # a long-vowel mark cannot start a word
        ("ー", "ー"),
        ("", ""),
    ],
)
def test_fix_katakana_lookalikes(raw, fixed):
    assert pp.fix_katakana_lookalikes(raw) == fixed


# ---------------------------------------------------------------- structure heuristics


def _cells(rows, spans=None):
    spans = spans or {}
    out = []
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            if text is None:
                continue
            rs, cs = spans.get((r, c), (1, 1))
            out.append({"row": r, "col": c, "rowSpan": rs, "colSpan": cs, "text": text})
    return out


def test_looks_numeric():
    for ok in ["1,200", "１２００", "¥980", "35", "12.5", "-3", "10%", "1200円"]:
        assert pp.looks_numeric(ok), ok
    for bad in ["", "A-1001", "棚A-1", "1,2", "2026年4月15日", "No."]:
        assert not pp.looks_numeric(bad), bad


def test_classify_rows_header_body_summary():
    rows = [
        ["No.", "品名", "金額"],
        ["1", "紙", "480"],
        ["2", "ペン", "120"],
        ["小計", None, "600"],
        ["合計", "", "660"],
    ]
    cells = _cells(rows, {(3, 0): (1, 2)})
    assert pp.classify_rows(5, 3, cells) == ["header", "body", "body", "summary", "summary"]
    assert pp.numeric_columns(3, cells, ["header", "body", "body", "summary", "summary"]) == [True, False, True]


def test_classify_rows_extends_header_over_row_spans_and_keeps_blank_rows_as_body():
    rows = [["品番", "数量", None], [None, "在庫", "発注点"], ["A-1", "5", "6"], ["", "", ""]]
    cells = _cells(rows, {(0, 0): (2, 1), (0, 1): (1, 2)})
    assert pp.classify_rows(4, 3, cells) == ["header", "header", "body", "body"]


def test_extract_fields_from_label_value_lines():
    lines = [
        {"text": "発行日：2026年4月15日"},
        {"text": "請求書"},
        {"text": "TEL: 03-0000-0000"},
        {"text": "とても長いラベルのような文章です：値"},
    ]
    assert pp.extract_fields(lines) == [
        {"label": "発行日", "value": "2026年4月15日", "line": 0},
        {"label": "TEL", "value": "03-0000-0000", "line": 2},
    ]


# ---------------------------------------------------------------- evaluation


def test_normalize_text_and_edit_distance():
    assert pp.normalize_text("単価（円） １，２００") == "単価(円)1,200"
    assert pp.edit_distance("", "abc") == 3
    assert pp.edit_distance("kitten", "sitting") == 3
    assert pp.edit_distance("コピー用紙", "ピー用紙") == 1
    assert pp.edit_distance("same", "same") == 0


def test_evaluate_table_counts_cells_and_characters():
    gt = _cells([["品名", "単価（円）"], ["コピー用紙", "480"], ["", "1,200"]])
    pred = _cells([["品名", "単価 (円)"], ["ピー用紙", "480"], ["", "1,200"]])
    ev = pp.evaluate_table(pred, gt)
    assert ev["cells"] == 6 and ev["structureMatch"] == 1.0
    assert ev["cellAccuracyStrict"] == pytest.approx(4 / 6, abs=1e-4)
    assert ev["cellAccuracyNormalized"] == pytest.approx(5 / 6, abs=1e-4)
    assert ev["nonEmptyCells"] == 5 and ev["nonEmptyCellAccuracyNormalized"] == pytest.approx(4 / 5)
    gt_chars_norm = len("品名") + len("単価(円)") + len("コピー用紙") + len("480") + len("1,200")
    assert ev["cerNormalized"] == pytest.approx(1 / gt_chars_norm, abs=1e-4)
    assert ev["errors"] == [{"row": 1, "col": 0, "expected": "コピー用紙", "got": "ピー用紙"}]


def test_evaluate_table_penalises_missing_extra_and_wrongly_merged_cells():
    gt = _cells([["a", "b"], ["c", "d"]])
    pred = _cells([["a", None], ["c", "d"], ["zz", None]], {(0, 0): (1, 2)})
    ev = pp.evaluate_table(pred, gt)
    assert ev["structureMatch"] == 0.5  # (0,0) has the wrong span, (0,1) is missing
    assert ev["cellAccuracyStrict"] == 0.75
    assert ev["cerStrict"] == pytest.approx((1 + 2) / 4)  # 'b' deleted + 'zz' inserted
    assert {"row": 2, "col": 0, "expected": None, "got": "zz"} in ev["errors"]


def test_quad_iou_and_corner_error():
    a = [[0, 0], [10, 0], [10, 10], [0, 10]]
    b = [[5, 0], [15, 0], [15, 10], [5, 10]]
    assert pp.quad_iou(a, a) == pytest.approx(1.0)
    assert pp.quad_iou(a, b) == pytest.approx(50 / 150)
    assert pp.quad_iou(a, [[20, 20], [30, 20], [30, 30], [20, 30]]) == 0.0
    assert pp.corner_error(a, b) == pytest.approx(5.0)


def test_normalize_illumination_flattens_a_lighting_gradient():
    page = np.full((300, 400, 3), 240, np.float32)
    page[100:110, 50:350] = 30  # a dark stroke
    ramp = np.linspace(1.0, 0.55, 400, dtype=np.float32)[None, :, None]
    out = pp.normalize_illumination((page * ramp).astype(np.uint8))
    paper = out[200:280, :, 0].astype(float)
    assert paper.max() - paper.min() < 20 and paper.mean() > 230  # was 240 → 132 across the page
    assert out[105, 200, 0] < 90  # ink stays dark
