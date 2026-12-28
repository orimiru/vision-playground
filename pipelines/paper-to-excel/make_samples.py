"""Generate the fictional sample documents for Paper to Excel, deterministically.

    uv run --no-sync python pipelines/paper-to-excel/make_samples.py

For each sample this writes to data/raw/paper-to-excel/:
    <id>.jpg         simulated phone photo (perspective, desk, uneven light, blur, noise, JPEG)
    <id>.page.png    the clean rendered page (not used by the pipeline; for reference)
    <id>.gt.json     GROUND TRUTH: table cells (row/col/spans/text/bbox), page quad in the photo

Everything is drawn here with PIL — no real company, person, address or phone number is
used. The "hand-filled" order form uses a handwriting-STYLE font (Zen Kurenaido, OFL); it
is synthetic, not real handwriting. Fonts are downloaded from a pinned commit of
github.com/google/fonts and verified by SHA-256.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "data" / "raw" / "paper-to-excel"
FONT_DIR = OUT_DIR / "fonts"

GOOGLE_FONTS_COMMIT = "66a36c8c94b1a5d992ee4e7f392fccfe4945767c"
FONTS = {
    "sans": {
        "file": "NotoSansJP[wght].ttf",
        "path": "ofl/notosansjp/NotoSansJP[wght].ttf",
        "sha256": "c2f3b4d463500a2ddcd3849cded1fceeb9fd6d1c32e6cbecd568453ba50fc68f",
        "license": "SIL Open Font License 1.1",
    },
    "hand": {
        "file": "ZenKurenaido-Regular.ttf",
        "path": "ofl/zenkurenaido/ZenKurenaido-Regular.ttf",
        "sha256": "58b8d930d9fc10c8a5810c085bae378dacb98d0779073ee6d53d919f19ee6a4f",
        "license": "SIL Open Font License 1.1",
    },
}

PAGE_W, PAGE_H = 1240, 1754  # A4 at 150 dpi
K = 1.0  # photo scale relative to the 1500x2000 scene layout (raising it did not change OCR errors)
PHOTO_W, PHOTO_H = int(1500 * K), int(2000 * K)
SS = 2  # the page is drawn at 2x (300 dpi) so the warp samples crisp glyphs
INK = (28, 28, 32)
HAND_INK = (24, 38, 112)
PAPER = (250, 249, 245)


def font_path(kind: str) -> Path:
    spec = FONTS[kind]
    path = FONT_DIR / spec["file"]
    if not path.is_file():
        FONT_DIR.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/google/fonts/{GOOGLE_FONTS_COMMIT}/" + urllib.parse.quote(
            spec["path"]
        )
        print(f"downloading {url}", flush=True)
        with urllib.request.urlopen(url, timeout=120) as r:  # noqa: S310 - fixed https URL
            path.write_bytes(r.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != spec["sha256"]:
        raise SystemExit(f"{path.name}: sha256 {digest} does not match the pinned {spec['sha256']}")
    return path


def sans(size: int, weight: int = 400) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(str(font_path("sans")), size)
    f.set_variation_by_axes([weight])
    return f


def hand(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(font_path("hand")), size)


# ---------------------------------------------------------------- document model


@dataclass
class Cell:
    row: int
    col: int
    text: str = ""
    row_span: int = 1
    col_span: int = 1
    align: str = "left"  # left | center | right
    bold: bool = False
    handwritten: bool = False
    shade: bool = False


@dataclass
class Table:
    x: int
    y: int
    col_widths: list[int]
    row_heights: list[int]
    cells: list[Cell]
    font_size: int = 26
    hand_size: int = 36


@dataclass
class Text:
    x: int
    y: int
    text: str
    size: int = 26
    weight: int = 400
    anchor: str = "la"
    handwritten: bool = False


@dataclass
class Doc:
    id: str
    title: dict[str, str]
    kind: str
    texts: list[Text]
    table: Table
    fields: list[dict] = field(default_factory=list)
    rules: list[tuple[int, int, int, int]] = field(default_factory=list)  # decorative lines
    photo: dict = field(default_factory=dict)  # warp/light parameters


def _row(r: int, values: list[str], aligns: str, **kw) -> list[Cell]:
    amap = {"l": "left", "c": "center", "r": "right"}
    return [Cell(r, c, v, align=amap[a], **kw) for c, (v, a) in enumerate(zip(values, aligns, strict=True))]


def invoice() -> Doc:
    items = [
        ("1", "コピー用紙 A4 500枚", "10", "冊", "480", "4,800"),
        ("2", "ボールペン（黒）", "24", "本", "120", "2,880"),
        ("3", "クリアファイル", "50", "枚", "35", "1,750"),
        ("4", "付箋 75×75mm", "12", "個", "260", "3,120"),
        ("5", "トナーカートリッジ", "2", "本", "8,900", "17,800"),
        ("6", "配送料", "1", "式", "1,200", "1,200"),
    ]
    cells = _row(0, ["No.", "品名", "数量", "単位", "単価", "金額"], "cccccc", bold=True, shade=True)
    for i, it in enumerate(items, start=1):
        cells += _row(i, list(it), "clrcrr")
    for j, (label, value) in enumerate([("小計", "31,550"), ("消費税（10%）", "3,155"), ("合計", "34,705")]):
        r = len(items) + 1 + j
        cells.append(Cell(r, 0, label, col_span=5, align="right", bold=True, shade=True))
        cells.append(Cell(r, 5, value, align="right", bold=j == 2))
    table = Table(
        x=110,
        y=640,
        col_widths=[80, 430, 110, 100, 140, 160],
        row_heights=[62] + [58] * len(items) + [58] * 3,
        cells=cells,
    )
    texts = [
        Text(PAGE_W // 2, 130, "請 求 書", 60, 700, "ma"),
        Text(110, 270, "架空商事株式会社　御中", 34, 600),
        Text(110, 345, "下記のとおりご請求申し上げます。", 24),
        Text(110, 430, "ご請求金額", 28, 600),
        Text(300, 418, "¥34,705（税込）", 42, 700),
        Text(1130, 262, "請求番号：INV-2026-0042", 22, anchor="ra"),
        Text(1130, 296, "発行日：2026年4月15日", 22, anchor="ra"),
        Text(1130, 330, "お支払期限：2026年5月31日", 22, anchor="ra"),
        Text(1130, 400, "株式会社オリミル見本工房（架空）", 24, 600, "ra"),
        Text(1130, 438, "〒000-0000 東京都架空区見本町1-2-3", 20, anchor="ra"),
        Text(1130, 468, "TEL 03-0000-0000", 20, anchor="ra"),
        Text(110, 590, "ご請求明細", 24, 600),
        Text(110, 1260, "お振込先：みほん銀行 架空支店 普通 0000000", 22),
        Text(110, 1300, "※この請求書はデモ用に作成した架空の書類です。", 20),
    ]
    fields = [
        {"label": "請求番号", "value": "INV-2026-0042"},
        {"label": "発行日", "value": "2026年4月15日"},
        {"label": "お支払期限", "value": "2026年5月31日"},
    ]
    return Doc(
        "invoice",
        {"ja": "請求書", "en": "Invoice"},
        "printed",
        texts,
        table,
        fields,
        rules=[(110, 485, 660, 485)],
        photo={"seed": 11, "rot_deg": -3.0, "margin": 0.085, "jitter": 0.035, "light": 0.30, "shadow": 0.18},
    )


def order_form() -> Doc:
    rows = [
        ("りんごジャム", "3", "650", "1,950", ""),
        ("はちみつ 500g", "2", "1,800", "3,600", "ギフト包装"),
        ("緑茶ティーバッグ", "5", "420", "2,100", ""),
        ("米粉クッキー", "4", "380", "1,520", ""),
        ("ドライフルーツ", "1", "980", "980", "小袋希望"),
        ("", "", "", "", ""),
        ("", "", "", "", ""),
    ]
    cells = _row(0, ["商品名", "数量", "単価（円）", "金額（円）", "備考"], "ccccc", bold=True, shade=True)
    for i, r in enumerate(rows, start=1):
        cells += _row(i, list(r), "lrrrl", handwritten=True)
    last = len(rows) + 1
    cells.append(Cell(last, 0, "合計", align="center", bold=True, shade=True))
    cells += [
        Cell(last, 1, "15", align="right", handwritten=True),
        Cell(last, 2, "", align="right"),
        Cell(last, 3, "10,150", align="right", handwritten=True),
        Cell(last, 4, "", align="left"),
    ]
    table = Table(
        x=100, y=560, col_widths=[350, 110, 160, 180, 240], row_heights=[64] + [78] * len(rows) + [78], cells=cells
    )
    texts = [
        Text(PAGE_W // 2, 120, "注 文 票", 58, 700, "ma"),
        Text(100, 250, "みほん農園 直売所（架空のお店です）", 24, 500),
        Text(100, 330, "ご注文日", 26, 600),
        Text(260, 316, "2026年5月8日", 40, handwritten=True),
        Text(100, 410, "お名前", 26, 600),
        Text(260, 396, "見本 太郎", 42, handwritten=True),
        Text(560, 410, "様", 26),
        Text(660, 410, "お電話", 26, 600),
        Text(790, 396, "000-0000-0000", 40, handwritten=True),
        Text(100, 490, "お届け先", 26, 600),
        Text(260, 476, "架空県見本市さんぷる町 4-5-6", 40, handwritten=True),
        Text(100, 1300, "※ 太枠の中をご記入ください。", 22),
        Text(100, 1340, "※ デモ用の架空の注文票です。手書き風フォントで記入を再現しています。", 20),
    ]
    rules = [(250, 368, 620, 368), (250, 448, 540, 448), (780, 448, 1140, 448), (250, 528, 1140, 528)]
    fields = [
        {"label": "ご注文日", "value": "2026年5月8日"},
        {"label": "お名前", "value": "見本 太郎"},
        {"label": "お電話", "value": "000-0000-0000"},
    ]
    return Doc(
        "order-form",
        {"ja": "注文票（手書き風）", "en": "Order form (handwriting-style)"},
        "handwriting-style",
        texts,
        table,
        fields,
        rules,
        photo={"seed": 23, "rot_deg": 4.5, "margin": 0.10, "jitter": 0.045, "light": 0.34, "shadow": 0.22},
    )


def inventory() -> Doc:
    rows = [
        ("A-1001", "段ボール箱 60サイズ", "棚A-1", "240", "100", "85", ""),
        ("A-1002", "段ボール箱 80サイズ", "棚A-2", "64", "80", "120", "要発注"),
        ("B-2010", "梱包テープ 50m", "棚B-1", "36", "24", "298", ""),
        ("B-2011", "緩衝材ロール", "棚B-3", "5", "6", "1,480", "要発注"),
        ("C-3105", "宅配袋（大）", "棚C-2", "410", "200", "32", ""),
        ("C-3106", "宅配袋（小）", "棚C-2", "1,250", "300", "18", ""),
        ("D-4200", "納品書用紙", "事務所", "12", "10", "550", ""),
        ("D-4201", "ラベルシール", "事務所", "8", "15", "720", "要発注"),
        ("E-5003", "軍手 12双組", "倉庫入口", "20", "10", "398", ""),
        ("E-5004", "カッター替刃", "倉庫入口", "45", "20", "210", ""),
    ]
    cells = [
        Cell(0, 0, "品番", row_span=2, align="center", bold=True, shade=True),
        Cell(0, 1, "品名", row_span=2, align="center", bold=True, shade=True),
        Cell(0, 2, "保管場所", row_span=2, align="center", bold=True, shade=True),
        Cell(0, 3, "数量", col_span=2, align="center", bold=True, shade=True),
        Cell(0, 5, "単価（円）", row_span=2, align="center", bold=True, shade=True),
        Cell(0, 6, "状態", row_span=2, align="center", bold=True, shade=True),
        Cell(1, 3, "在庫数", align="center", bold=True, shade=True),
        Cell(1, 4, "発注点", align="center", bold=True, shade=True),
    ]
    for i, r in enumerate(rows, start=2):
        cells += _row(i, list(r), "cllrrrc")
    table = Table(
        x=80,
        y=400,
        col_widths=[140, 330, 150, 115, 115, 130, 100],
        row_heights=[50, 50] + [60] * len(rows),
        cells=cells,
        font_size=25,
    )
    texts = [
        Text(PAGE_W // 2, 120, "在庫管理表", 56, 700, "ma"),
        Text(80, 260, "拠点：見本倉庫（架空）", 24),
        Text(80, 300, "棚卸日：2026年6月30日", 24),
        Text(1160, 260, "担当：架空 花子", 24, anchor="ra"),
        Text(1160, 300, "No. ZK-0630-01", 24, anchor="ra"),
        Text(80, 1160, "※「要発注」は在庫数が発注点を下回った品目です。", 22),
        Text(80, 1200, "※ デモ用に作成した架空の在庫表です。", 20),
    ]
    fields = [{"label": "棚卸日", "value": "2026年6月30日"}, {"label": "担当", "value": "架空 花子"}]
    return Doc(
        "inventory",
        {"ja": "在庫管理表", "en": "Inventory sheet"},
        "printed",
        texts,
        table,
        fields,
        photo={"seed": 37, "rot_deg": 1.5, "margin": 0.07, "jitter": 0.05, "light": 0.38, "shadow": 0.25},
    )


DOCS = [invoice, order_form, inventory]

# ---------------------------------------------------------------- rendering


def _edges(sizes: list[int], start: int) -> list[int]:
    out = [start]
    for s in sizes:
        out.append(out[-1] + s)
    return out


def cell_bbox(t: Table, c: Cell) -> tuple[int, int, int, int]:
    xs, ys = _edges(t.col_widths, t.x), _edges(t.row_heights, t.y)
    return xs[c.col], ys[c.row], xs[c.col + c.col_span], ys[c.row + c.row_span]


def _draw_hand(page: Image.Image, text: str, font: ImageFont.FreeTypeFont, x: float, y: float, rng) -> None:
    """Handwriting-style text with a little position/rotation jitter, as ink on its own layer."""
    left, t, r, b = font.getbbox(text)
    pad = 12 * SS
    layer = Image.new("L", (r - left + 2 * pad, b - t + 2 * pad), 0)
    ImageDraw.Draw(layer).text((pad - left, pad - t), text, font=font, fill=255)
    layer = layer.rotate(float(rng.uniform(-1.6, 1.6)), resample=Image.BICUBIC, expand=True)
    ox = int(round(x + rng.uniform(-3, 3) * SS - (layer.width - (r - left)) / 2))
    oy = int(round(y + t + rng.uniform(-3, 3) * SS - (layer.height - (b - t)) / 2))
    page.paste(Image.new("RGB", layer.size, HAND_INK), (ox, oy), layer)


def render_page(doc: Doc) -> Image.Image:
    """Draw the page at SS x resolution. All layout numbers are in 150-dpi page pixels."""
    rng = np.random.default_rng(doc.photo["seed"] + 1000)
    page = Image.new("RGB", (PAGE_W * SS, PAGE_H * SS), PAPER)
    d = ImageDraw.Draw(page)
    for tx in doc.texts:
        if tx.handwritten:
            _draw_hand(page, tx.text, hand(tx.size * SS), tx.x * SS, tx.y * SS, rng)
        else:
            d.text((tx.x * SS, tx.y * SS), tx.text, font=sans(tx.size * SS, tx.weight), fill=INK, anchor=tx.anchor)
    for x0, y0, x1, y1 in doc.rules:
        d.line([(x0 * SS, y0 * SS), (x1 * SS, y1 * SS)], fill=INK, width=2 * SS)

    t = doc.table
    for c in t.cells:
        x0, y0, x1, y1 = (v * SS for v in cell_bbox(t, c))
        if c.shade:
            d.rectangle([x0, y0, x1, y1], fill=(232, 234, 238))
    for c in t.cells:
        x0, y0, x1, y1 = (v * SS for v in cell_bbox(t, c))
        d.rectangle([x0, y0, x1, y1], outline=INK, width=2 * SS)
        if not c.text:
            continue
        pad = 16 * SS
        if c.handwritten:
            f = hand(t.hand_size * SS)
            w = f.getlength(c.text)
            box = f.getbbox(c.text)
            h = box[3] - box[1]
        else:
            f = sans(t.font_size * SS, 600 if c.bold else 400)
            w = f.getlength(c.text)
        if c.align == "left":
            x = x0 + pad
        elif c.align == "right":
            x = x1 - pad - w
        else:
            x = (x0 + x1 - w) / 2
        if c.handwritten:
            _draw_hand(page, c.text, f, x, (y0 + y1 - h) / 2 - box[1], rng)
        else:
            d.text((x, (y0 + y1) / 2), c.text, font=f, fill=INK, anchor="lm")
    xs, ys = _edges(t.col_widths, t.x), _edges(t.row_heights, t.y)
    d.rectangle([xs[0] * SS, ys[0] * SS, xs[-1] * SS, ys[-1] * SS], outline=INK, width=4 * SS)
    return page


def _smooth_noise(rng, w: int, h: int, cell: int) -> np.ndarray:
    small = rng.random((h // cell + 2, w // cell + 2)).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def desk_background(rng) -> np.ndarray:
    """Procedural wood-like desk (no photo is used, so there is nothing to license)."""
    w, h = PHOTO_W, PHOTO_H
    base = np.array([112, 84, 60], np.float32)
    grain = cv2.resize(rng.random((int(h / (3 * K)), 12)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    grain = cv2.GaussianBlur(grain, (0, 0), 1.2 * K)
    plank = int(250 * K)
    planks = np.repeat(rng.uniform(0.9, 1.08, w // plank + 1), plank)[:w][None, :].astype(np.float32)
    tone = (0.82 + 0.3 * grain + 0.12 * _smooth_noise(rng, w, h, int(160 * K))) * planks
    img = base[None, None, :] * tone[..., None]
    seams = (np.arange(w) % plank) < int(3 * K)
    img[:, seams] *= 0.72
    return np.clip(img, 0, 255)


def photo_quad(p: dict) -> np.ndarray:
    """Where the page corners (TL, TR, BR, BL) land in the photo."""
    rng = np.random.default_rng(p["seed"])
    m = p["margin"]
    avail_w, avail_h = PHOTO_W * (1 - 2 * m), PHOTO_H * (1 - 2 * m)
    s = min(avail_w / PAGE_W, avail_h / PAGE_H)
    w, h = PAGE_W * s, PAGE_H * s
    cx, cy = PHOTO_W / 2, PHOTO_H / 2
    quad = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]], np.float32)
    a = np.deg2rad(p["rot_deg"])
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    quad = quad @ rot.T
    quad += rng.uniform(-1, 1, (4, 2)).astype(np.float32) * p["jitter"] * np.array([w, h], np.float32)
    # keep-out: shrink toward the centre so the whole sheet stays inside the frame
    lim = np.abs(quad).max(axis=0) / np.array([PHOTO_W / 2 - 30 * K, PHOTO_H / 2 - 30 * K])
    quad /= max(1.0, float(lim.max()))
    return quad + np.array([cx, cy], np.float32)


def make_photo(page: Image.Image, p: dict) -> tuple[Image.Image, np.ndarray, bytes]:
    rng = np.random.default_rng(p["seed"] + 1)
    quad = photo_quad(p)
    pw, ph = page.size
    src = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], np.float32)
    hmat = cv2.getPerspectiveTransform(src, quad)
    paper = np.asarray(page).astype(np.float32)
    paper *= (0.97 + 0.05 * _smooth_noise(rng, pw, ph, 90 * SS))[..., None]  # faint paper unevenness
    size = (PHOTO_W, PHOTO_H)
    warped = cv2.warpPerspective(paper, hmat, size, flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.ones((ph, pw), np.float32), hmat, size, flags=cv2.INTER_LINEAR)
    bg = desk_background(rng)
    # soft drop shadow under the sheet
    shadow = cv2.GaussianBlur(np.roll(mask, (int(10 * K), int(8 * K)), axis=(0, 1)), (0, 0), 9 * K)
    bg *= (1 - 0.45 * shadow)[..., None]
    img = bg * (1 - mask[..., None]) + warped * mask[..., None]
    # uneven lighting: a diagonal falloff plus one soft-edged shadow band (a hand / the phone)
    yy, xx = np.mgrid[0:PHOTO_H, 0:PHOTO_W].astype(np.float32)
    ang = rng.uniform(0, 2 * np.pi)
    ramp = ((xx / PHOTO_W - 0.5) * np.cos(ang) + (yy / PHOTO_H - 0.5) * np.sin(ang)) + 0.5
    light = 1.04 - p["light"] * np.clip(ramp, 0, 1)
    ang2 = rng.uniform(0, np.pi)
    dist = (xx - PHOTO_W * rng.uniform(0.3, 0.7)) * np.cos(ang2) + (yy - PHOTO_H * rng.uniform(0.55, 0.8)) * np.sin(
        ang2
    )
    band = 1 / (1 + np.exp(-dist / (60.0 * K)))
    light *= 1 - p["shadow"] * band
    img *= light[..., None]
    img *= np.array([1.0, 0.985, 0.94], np.float32)  # warm indoor white balance
    img = cv2.GaussianBlur(img, (0, 0), 1.1)  # lens / focus softness, in photo pixels
    img += rng.normal(0, 3.5, img.shape).astype(np.float32)
    out = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=74, subsampling=2)
    return Image.open(io.BytesIO(buf.getvalue())), quad, buf.getvalue()


def ground_truth(doc: Doc, quad: np.ndarray) -> dict:
    t = doc.table
    return {
        "id": doc.id,
        "kind": doc.kind,
        "note": "Fictional document generated by make_samples.py. "
        + (
            "Entries use a handwriting-style font (Zen Kurenaido); this is not real handwriting."
            if doc.kind == "handwriting-style"
            else "Printed text only."
        ),
        "page": {"width": PAGE_W, "height": PAGE_H},
        "photo": {
            "width": PHOTO_W,
            "height": PHOTO_H,
            "pageQuad": [[round(float(x), 2), round(float(y), 2)] for x, y in quad],
        },
        "table": {
            "nRows": len(t.row_heights),
            "nCols": len(t.col_widths),
            "cells": [
                {
                    "row": c.row,
                    "col": c.col,
                    "rowSpan": c.row_span,
                    "colSpan": c.col_span,
                    "text": c.text,
                    "bboxPage": list(cell_bbox(t, c)),
                    "handwritten": c.handwritten,
                }
                for c in sorted(t.cells, key=lambda c: (c.row, c.col))
            ],
        },
        "fields": doc.fields,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for make in DOCS:
        doc = make()
        page = render_page(doc)
        _, quad, jpeg = make_photo(page, doc.photo)
        page.resize((PAGE_W, PAGE_H), Image.LANCZOS).save(OUT_DIR / f"{doc.id}.page.png")
        (OUT_DIR / f"{doc.id}.jpg").write_bytes(jpeg)
        (OUT_DIR / f"{doc.id}.gt.json").write_text(
            json.dumps(ground_truth(doc, quad), ensure_ascii=False, indent=1) + "\n"
        )
        print(f"{doc.id}: {len(jpeg) / 1024:.0f} kB  sha256={hashlib.sha256(jpeg).hexdigest()[:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
