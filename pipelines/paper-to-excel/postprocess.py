"""Pure geometry / table post-processing for Paper to Excel (numpy + OpenCV only, no models).

Conventions (also recorded in the manifest notes):
- pixel coordinates, origin top-left, x right, y down
- quads are 4 points ordered TL, TR, BR, BL
- homographies are 3x3, row-major, acting on column vectors [x, y, 1]^T
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

import cv2
import numpy as np

# ---------------------------------------------------------------- quads & homographies


def order_quad(pts) -> np.ndarray:
    """Order 4 points TL, TR, BR, BL (robust to moderate rotation, < 45 degrees)."""
    pts = np.asarray(pts, np.float64).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]  # clockwise on screen (y down), starting somewhere
    start = int(np.argmin(pts.sum(axis=1)))  # TL has the smallest x + y
    return np.roll(pts, -start, axis=0)


def quad_size(quad: np.ndarray) -> tuple[float, float]:
    """Mean (width, height) of a TL,TR,BR,BL quad."""
    q = np.asarray(quad, np.float64)
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    return float(w), float(h)


def rectified_size(quad: np.ndarray, width: int) -> tuple[int, int]:
    w, h = quad_size(quad)
    return width, int(round(width * h / w))


def homography_from_quad(quad: np.ndarray, width: int, height: int) -> np.ndarray:
    """H mapping photo pixels -> rectified pixels (quad corners -> image corners)."""
    dst = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float64)
    return cv2.getPerspectiveTransform(np.asarray(quad, np.float32), dst.astype(np.float32)).astype(np.float64)


def map_points(h: np.ndarray, pts) -> np.ndarray:
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    p = np.hstack([pts, np.ones((len(pts), 1))]) @ np.asarray(h, np.float64).T
    return p[:, :2] / p[:, 2:3]


def bbox_to_quad(b) -> np.ndarray:
    x0, y0, x1, y1 = b
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)


def _line_intersection(l1, l2) -> np.ndarray:
    (vx1, vy1, x1, y1), (vx2, vy2, x2, y2) = l1, l2
    a = np.array([[vx1, -vx2], [vy1, -vy2]], np.float64)
    t = np.linalg.solve(a, np.array([x2 - x1, y2 - y1], np.float64))
    return np.array([x1 + t[0] * vx1, y1 + t[0] * vy1])


def detect_page_quad(bgr: np.ndarray) -> np.ndarray:
    """Find the sheet of paper in a photo: the largest bright, low-chroma blob.

    Classical CV (no model): Otsu on the per-pixel minimum channel (paper is bright in every
    channel, a wooden desk is not), largest contour, 4-corner approximation, then each edge
    is re-fitted as a line through the contour points and the corners are the intersections.
    """
    mn = bgr.min(axis=2)
    mn = cv2.GaussianBlur(mn, (0, 0), 3)
    if int(mn.max()) - int(mn.min()) < 40:
        raise ValueError("no page-like region found (image has no bright sheet on a darker background)")
    _, mask = cv2.threshold(mn, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("no page-like region found")
    cnt = max(contours, key=cv2.contourArea)
    if not 0.15 * mask.size < cv2.contourArea(cnt) < 0.97 * mask.size:
        raise ValueError("page region too small, or the sheet fills the frame so its edges are not visible")
    hull = cv2.convexHull(cnt)
    peri = cv2.arcLength(hull, True)
    approx = None
    for eps in (0.02, 0.03, 0.05, 0.08):
        a = cv2.approxPolyDP(hull, eps * peri, True)
        if len(a) == 4:
            approx = a.reshape(4, 2)
            break
    if approx is None:
        approx = cv2.boxPoints(cv2.minAreaRect(hull))
    quad = order_quad(approx)
    # refine: fit a line to the contour points near each edge (ignoring the corner regions)
    pts = cnt.reshape(-1, 2).astype(np.float64)
    lines = []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        d = b - a
        length = np.linalg.norm(d)
        t = ((pts - a) @ d) / (length**2)
        dist = np.abs((pts[:, 0] - a[0]) * d[1] - (pts[:, 1] - a[1]) * d[0]) / length
        sel = pts[(t > 0.1) & (t < 0.9) & (dist < 12)]
        if len(sel) < 20:
            lines.append((d[0] / length, d[1] / length, a[0], a[1]))
        else:
            lines.append(tuple(cv2.fitLine(sel.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()))
    refined = np.array([_line_intersection(lines[i - 1], lines[i]) for i in range(4)])
    return order_quad(refined)


def normalize_illumination(bgr: np.ndarray) -> np.ndarray:
    """Flatten uneven lighting / shadows: divide by a smooth estimate of the paper colour."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    bg = cv2.GaussianBlur(cv2.morphologyEx(bgr, cv2.MORPH_CLOSE, k), (0, 0), 15).astype(np.float32)
    return np.clip(bgr.astype(np.float32) / np.maximum(bg, 1) * 245, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- ruled-line table grid


@dataclass
class GridCell:
    row: int
    col: int
    row_span: int = 1
    col_span: int = 1
    bbox: tuple[float, float, float, float] = (0, 0, 0, 0)  # x0, y0, x1, y1 (rectified px)
    texts: list[dict] = field(default_factory=list)


def cluster_positions(values: list[float], weights: list[float], tol: float) -> list[tuple[float, float]]:
    """1-D clustering of line coordinates. Returns [(weighted mean position, total weight)]."""
    if not values:
        return []
    order = np.argsort(values)
    groups: list[list[int]] = [[int(order[0])]]
    for i in order[1:]:
        if values[i] - values[groups[-1][-1]] <= tol:
            groups[-1].append(int(i))
        else:
            groups.append([int(i)])
    out = []
    for g in groups:
        w = np.array([weights[i] for i in g], np.float64)
        v = np.array([values[i] for i in g], np.float64)
        out.append((float((v * w).sum() / w.sum()), float(w.sum())))
    return out


def line_masks(gray: np.ndarray, min_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Binary masks of long horizontal and long vertical dark strokes."""
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 12)
    hor = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (min_len, 1)))
    ver = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_len)))
    return hor, ver


def find_table_bbox(hor: np.ndarray, ver: np.ndarray) -> tuple[int, int, int, int]:
    """The table is the largest connected set of crossing ruled lines. Returns x0, y0, x1, y1."""
    both = cv2.dilate(cv2.bitwise_or(hor, ver), np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(both, connectivity=8)
    best, best_score = None, 0
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        if w <= 60 or h <= 60:
            continue
        comp = labels[y : y + h, x : x + w] == i
        # a table has both kinds of line; score by ruled-line pixels so that one long
        # underline plus a stray edge cannot beat a real grid
        n_hor = int((hor[y : y + h, x : x + w][comp] > 0).sum())
        n_ver = int((ver[y : y + h, x : x + w][comp] > 0).sum())
        score = min(n_hor, n_ver)
        if score > best_score:
            best, best_score = (int(x), int(y), int(x + w), int(y + h)), score
    if best is None:
        raise ValueError("no ruled table found")
    return best


def _line_positions(mask: np.ndarray, axis: int, tol: float, min_total: float) -> list[float]:
    """Cluster line components of a mask into positions along `axis` (0: y of rows, 1: x of cols)."""
    n, _, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
    vals, wts = [], []
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        length = w if axis == 0 else h
        vals.append(float(cent[i][1] if axis == 0 else cent[i][0]))
        wts.append(float(length))
    return [p for p, w in cluster_positions(vals, wts, tol) if w >= min_total]


def _coverage(mask: np.ndarray, pos: float, a: float, b: float, axis: int, band: int = 4) -> float:
    """Fraction of the segment [a, b] at line position `pos` that is covered by the mask."""
    p0, p1 = max(0, int(round(pos)) - band), int(round(pos)) + band + 1
    a, b = int(round(a)), int(round(b))
    margin = max(2, (b - a) // 8)
    a, b = a + margin, b - margin
    if b <= a:
        return 1.0
    strip = mask[p0:p1, a:b] if axis == 0 else mask[a:b, p0:p1]
    return float((strip.max(axis=0 if axis == 0 else 1) > 0).mean())


def cells_from_separators(xs: list[float], ys: list[float], h_sep: np.ndarray, v_sep: np.ndarray) -> list[GridCell]:
    """Merge elementary grid cells that are not separated by a ruled segment.

    h_sep[r, c] is True when a horizontal line exists below elementary cell (r, c)
    (shape (rows-1, cols)); v_sep[r, c] when a vertical line exists to its right
    (shape (rows, cols-1)). Non-rectangular merges fall back to elementary cells.
    """
    rows, cols = len(ys) - 1, len(xs) - 1
    parent = list(range(rows * cols))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols and not v_sep[r, c]:
                parent[find(r * cols + c)] = find(r * cols + c + 1)
            if r + 1 < rows and not h_sep[r, c]:
                parent[find(r * cols + c)] = find((r + 1) * cols + c)
    groups: dict[int, list[tuple[int, int]]] = {}
    for r in range(rows):
        for c in range(cols):
            groups.setdefault(find(r * cols + c), []).append((r, c))
    cells = []
    for members in groups.values():
        rs, cs = [m[0] for m in members], [m[1] for m in members]
        r0, r1, c0, c1 = min(rs), max(rs), min(cs), max(cs)
        if (r1 - r0 + 1) * (c1 - c0 + 1) == len(members):
            cells.append(GridCell(r0, c0, r1 - r0 + 1, c1 - c0 + 1, (xs[c0], ys[r0], xs[c1 + 1], ys[r1 + 1])))
        else:
            cells += [GridCell(r, c, 1, 1, (xs[c], ys[r], xs[c + 1], ys[r + 1])) for r, c in members]
    return sorted(cells, key=lambda c: (c.row, c.col))


@dataclass
class Grid:
    xs: list[float]
    ys: list[float]
    cells: list[GridCell]
    bbox: tuple[int, int, int, int]


def detect_table_grid(gray: np.ndarray, region: tuple[int, int, int, int] | None = None) -> Grid:
    """Recover rows, columns and merged cells of a ruled table from its lines.

    `region` (x0, y0, x1, y1) optionally restricts the search, e.g. to a table box from a
    layout model; otherwise the largest connected block of ruled lines is used.
    """
    h_img, w_img = gray.shape
    min_len = max(40, w_img // 25)
    hor, ver = line_masks(gray, min_len)
    edge = 10  # the rectified sheet's own border (desk bleeding in) is not a ruled line
    for m in (hor, ver):
        m[:edge], m[-edge:], m[:, :edge], m[:, -edge:] = 0, 0, 0, 0
    if region is not None:
        keep = np.zeros_like(hor)
        x0, y0, x1, y1 = (int(v) for v in region)
        keep[max(0, y0) : y1, max(0, x0) : x1] = 255
        hor, ver = cv2.bitwise_and(hor, keep), cv2.bitwise_and(ver, keep)
    x0, y0, x1, y1 = find_table_bbox(hor, ver)
    box = np.zeros_like(hor)
    box[y0:y1, x0:x1] = 255
    hor, ver = cv2.bitwise_and(hor, box), cv2.bitwise_and(ver, box)
    tol = 7.0
    ys = _line_positions(hor, 0, tol, 0.08 * (x1 - x0))
    xs = _line_positions(ver, 1, tol, 0.08 * (y1 - y0))
    if len(xs) < 2 or len(ys) < 2:
        raise ValueError("table grid lines not found")
    rows, cols = len(ys) - 1, len(xs) - 1
    h_sep = np.ones((max(rows - 1, 0), cols), bool)
    v_sep = np.ones((rows, max(cols - 1, 0)), bool)
    for r in range(rows - 1):
        for c in range(cols):
            h_sep[r, c] = _coverage(hor, ys[r + 1], xs[c], xs[c + 1], 0) >= 0.5
    for r in range(rows):
        for c in range(cols - 1):
            v_sep[r, c] = _coverage(ver, xs[c + 1], ys[r], ys[r + 1], 1) >= 0.5
    return Grid(xs, ys, cells_from_separators(xs, ys, h_sep, v_sep), (x0, y0, x1, y1))


# ---------------------------------------------------------------- text → cells


def poly_bbox(poly) -> tuple[float, float, float, float]:
    p = np.asarray(poly, np.float64).reshape(-1, 2)
    return float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())


def _overlap_1d(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def assign_lines_to_cells(cells: list[GridCell], lines: list[dict], grid_bbox) -> tuple[list[dict], list[dict]]:
    """Put each OCR line into the cell containing most of its box.

    Returns (outside, straddling): lines outside the table, and lines whose box overlaps a
    second cell by more than 30 % of its width (the caller may re-read those per cell).
    Each line dict needs "poly"; cells get the dicts appended to `texts`.
    """
    gx0, gy0, gx1, gy1 = grid_bbox
    outside, straddling = [], []
    for ln in lines:
        x0, y0, x1, y1 = poly_bbox(ln["poly"])
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if not (gx0 <= cx <= gx1 and gy0 <= cy <= gy1):
            outside.append(ln)
            continue
        area = max((x1 - x0) * (y1 - y0), 1e-6)
        shares = []
        for cell in cells:
            bx0, by0, bx1, by1 = cell.bbox
            inter = _overlap_1d(x0, x1, bx0, bx1) * _overlap_1d(y0, y1, by0, by1)
            if inter > 0:
                shares.append((inter / area, cell))
        if not shares:
            outside.append(ln)
            continue
        shares.sort(key=lambda s: -s[0])
        shares[0][1].texts.append(ln)
        if len(shares) > 1 and shares[1][0] > 0.3:
            straddling.append(ln)
    return outside, straddling


def cell_text(cell: GridCell) -> tuple[str, float | None]:
    """Join a cell's lines in reading order; confidence is the lowest line score."""
    if not cell.texts:
        return "", None
    heights = [poly_bbox(t["poly"])[3] - poly_bbox(t["poly"])[1] for t in cell.texts]
    band = max(float(np.median(heights)) * 0.6, 1.0)
    items = sorted(cell.texts, key=lambda t: (round(poly_bbox(t["poly"])[1] / band), poly_bbox(t["poly"])[0]))
    return " ".join(t["text"].strip() for t in items).strip(), float(min(t["score"] for t in items))


# ---------------------------------------------------------------- OCR text clean-up

# Kanji / symbols that OCR confuses with katakana of the same shape. Number kanji that
# commonly follow katakana words (二, 八, 千) are deliberately not in the table.
_KATAKANA_LOOKALIKES = {
    "一": "ー", "口": "ロ", "力": "カ", "夕": "タ", "卜": "ト", "才": "オ", "儿": "ル",
    "匕": "ヒ", "厶": "ム", "乂": "メ", "-": "ー", "—": "ー", "―": "ー",
}  # fmt: skip
_DASHES = "-—―"


def _is_katakana(ch: str) -> bool:
    return "ァ" <= ch <= "ヺ" or ch == "ー"


def fix_katakana_lookalikes(text: str) -> str:
    """Replace katakana look-alikes (一→ー, 口→ロ, 力→カ …) inside katakana words.

    Deterministic rule applied to every recognised string: take each maximal run of
    katakana and look-alike characters; if it contains at least one real katakana, the
    look-alikes in it become katakana. A long-vowel mark cannot start a word, so a leading
    一 is kept; an ASCII/long dash is only converted between katakana and a non-alphanumeric.
    Runs without any real katakana (力一 …) are left as read. Known cost: a kanji 一 or 力
    directly after a katakana word ("ビル一階") is over-corrected.
    """
    chars = list(text)
    n = len(chars)
    i = 0
    while i < n:
        if not (_is_katakana(chars[i]) or chars[i] in _KATAKANA_LOOKALIKES):
            i += 1
            continue
        j = i
        while j < n and (_is_katakana(chars[j]) or chars[j] in _KATAKANA_LOOKALIKES):
            j += 1
        if any(_is_katakana(c) for c in chars[i:j]):
            for k in range(i, j):
                rep = _KATAKANA_LOOKALIKES.get(chars[k])
                if rep is None:
                    continue
                if rep == "ー" and k == i:
                    continue
                if chars[k] in _DASHES and k + 1 < n and chars[k + 1].isascii() and chars[k + 1].isalnum():
                    continue
                chars[k] = rep
        i = j
    return "".join(chars)


# ---------------------------------------------------------------- structured extraction

_NUM_RE = re.compile(
    r"^[-+−△▲]?[¥￥$]?\s*\d{1,3}(,\d{3})*(\.\d+)?\s*(円|個|本|枚|%)?$|^[-+−△▲]?[¥￥$]?\s*\d+(\.\d+)?\s*(円|個|本|枚|%)?$"
)
_SUMMARY_WORDS = ("合計", "小計", "総計", "消費税", "税込", "税抜", "total", "subtotal", "tax")


def looks_numeric(text: str) -> bool:
    t = unicodedata.normalize("NFKC", text).strip()
    return bool(t) and bool(_NUM_RE.match(t))


def classify_rows(n_rows: int, n_cols: int, cells: list[dict]) -> list[str]:
    """Label each row 'header', 'body' or 'summary' (heuristic, documented as such).

    Header: the leading rows without any numeric cell (extended over rows covered by a
    row-spanning header cell). Summary: a row whose first cell contains a totals word, or
    that has a column-spanning cell below the header.
    """
    by_row: dict[int, list[dict]] = {r: [] for r in range(n_rows)}
    for c in cells:
        by_row[c["row"]].append(c)
    kinds = ["body"] * n_rows
    header_end = 0
    for r in range(n_rows):
        if r > 0 and r >= header_end:
            break
        row_cells = by_row[r]
        if any(looks_numeric(c["text"]) for c in row_cells) or not any(c["text"] for c in row_cells):
            break
        header_end = max(header_end, r + 1, *(c["row"] + c["rowSpan"] for c in row_cells))
    for r in range(min(header_end, n_rows)):
        kinds[r] = "header"
    for r in range(header_end, n_rows):
        row_cells = sorted(by_row[r], key=lambda c: c["col"])
        first = next((c["text"] for c in row_cells if c["text"]), "")
        norm = unicodedata.normalize("NFKC", first).lower().replace(" ", "")
        if any(norm.startswith(w) for w in _SUMMARY_WORDS) or any(c["colSpan"] > 1 for c in row_cells):
            kinds[r] = "summary"
    return kinds


def numeric_columns(n_cols: int, cells: list[dict], row_kinds: list[str]) -> list[bool]:
    """A column is numeric when most of its non-empty body cells parse as numbers."""
    out = []
    for col in range(n_cols):
        vals = [
            c["text"]
            for c in cells
            if c["col"] == col and c["colSpan"] == 1 and row_kinds[c["row"]] == "body" and c["text"]
        ]
        out.append(len(vals) > 0 and sum(looks_numeric(v) for v in vals) / len(vals) >= 0.6)
    return out


_FIELD_RE = re.compile(r"^\s*([^:：]{1,12})[:：]\s*(.+?)\s*$")


def extract_fields(lines: list[dict]) -> list[dict]:
    """'label: value' pairs among the text outside the table (e.g. 発行日：2026年4月15日)."""
    out = []
    for i, ln in enumerate(lines):
        m = _FIELD_RE.match(ln["text"])
        if m:
            out.append({"label": m.group(1).strip(), "value": m.group(2), "line": i})
    return out


# ---------------------------------------------------------------- evaluation


def normalize_text(s: str) -> str:
    """NFKC (full-width → half-width etc.) and all whitespace removed."""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s))


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def evaluate_table(pred_cells: list[dict], gt_cells: list[dict]) -> dict:
    """Cell-level accuracy and character error rate against the ground-truth table.

    Cells are matched by (row, col). 'strict' compares raw strings (outer whitespace
    stripped); 'normalized' compares after NFKC + whitespace removal. CER = total edit
    distance / total ground-truth characters, over all ground-truth cells plus any text
    predicted in cells that do not exist in the ground truth (counted as insertions).
    """
    pred = {(c["row"], c["col"]): c for c in pred_cells}
    gt = {(c["row"], c["col"]): c for c in gt_cells}
    n = len(gt)
    struct_ok = sum(
        1
        for k, g in gt.items()
        if k in pred and pred[k]["rowSpan"] == g["rowSpan"] and pred[k]["colSpan"] == g["colSpan"]
    )
    exact = exact_norm = 0
    dist = dist_norm = chars = chars_norm = 0
    non_empty = non_empty_ok = 0
    errors = []
    for k, g in gt.items():
        p = pred[k]["text"].strip() if k in pred else ""
        t = g["text"].strip()
        pn, tn = normalize_text(p), normalize_text(t)
        exact += p == t
        exact_norm += pn == tn
        dist += edit_distance(p, t)
        dist_norm += edit_distance(pn, tn)
        chars += len(t)
        chars_norm += len(tn)
        if tn:
            non_empty += 1
            non_empty_ok += pn == tn
        if pn != tn:
            errors.append({"row": k[0], "col": k[1], "expected": t, "got": p})
    for k, p in pred.items():
        if k not in gt and p["text"].strip():
            dist += len(p["text"].strip())
            dist_norm += len(normalize_text(p["text"]))
            errors.append({"row": k[0], "col": k[1], "expected": None, "got": p["text"]})
    return {
        "cells": n,
        "predictedCells": len(pred),
        "structureMatch": round(struct_ok / n, 4) if n else 0.0,
        "cellAccuracyStrict": round(exact / n, 4) if n else 0.0,
        "cellAccuracyNormalized": round(exact_norm / n, 4) if n else 0.0,
        "nonEmptyCells": non_empty,
        "nonEmptyCellAccuracyNormalized": round(non_empty_ok / non_empty, 4) if non_empty else 0.0,
        "cerStrict": round(dist / chars, 4) if chars else 0.0,
        "cerNormalized": round(dist_norm / chars_norm, 4) if chars_norm else 0.0,
        "gtChars": chars,
        "errors": errors,
    }


def quad_iou(a, b) -> float:
    a = np.asarray(a, np.float32).reshape(-1, 2)
    b = np.asarray(b, np.float32).reshape(-1, 2)
    inter, _ = cv2.intersectConvexConvex(a, b)
    union = cv2.contourArea(a) + cv2.contourArea(b) - inter
    return float(inter / union) if union > 0 else 0.0


def corner_error(pred_quad, gt_quad) -> float:
    """Mean distance (px) between corresponding corners of two TL,TR,BR,BL quads."""
    return float(np.linalg.norm(np.asarray(pred_quad, np.float64) - np.asarray(gt_quad, np.float64), axis=1).mean())
