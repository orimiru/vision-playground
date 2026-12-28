"""Debug renders for Find Anything → outputs/find-anything/. Meant to be looked at."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
RANK_COLOURS = [(34, 211, 238), (250, 204, 21), (248, 113, 113), (74, 222, 128), (192, 132, 252)]


def _font(size: int) -> ImageFont.ImageFont:
    for f in _FONT_CANDIDATES:
        if Path(f).is_file():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def candidates_overlay(image: Image.Image, cands: list[dict], path: Path) -> None:
    rng = np.random.default_rng(0)
    over = image.convert("RGBA")
    layer = Image.new("RGBA", over.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for c in cands:
        col = tuple(int(v) for v in rng.integers(60, 255, 3))
        for poly in c["polys"]:
            d.polygon(poly, fill=(*col, 80), outline=(*col, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.alpha_composite(over, layer).convert("RGB").save(path, quality=88)


def crop_sheet(
    masked: list[np.ndarray], context: list[np.ndarray], path: Path, *, n: int = 24, size: int = 112
) -> None:
    """First n regions: masked crop above context crop."""
    n = min(n, len(masked))
    sheet = Image.new("RGB", (max(1, (n + 1) // 2) * size, size * 4), (20, 20, 20))
    for i in range(n):
        col, row = i // 2, (i % 2) * 2
        sheet.paste(Image.fromarray(masked[i]).resize((size, size)), (col * size, row * size))
        sheet.paste(Image.fromarray(context[i]).resize((size, size)), (col * size, (row + 1) * size))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=85)


def topk_panel(
    image: Image.Image, cands: list[dict], scores: np.ndarray, title: str, *, k: int = 3, width: int = 480
) -> Image.Image:
    s = width / image.width
    panel = image.resize((width, round(image.height * s)), Image.BILINEAR).convert("RGB")
    d = ImageDraw.Draw(panel)
    font = _font(15)
    order = np.argsort(-scores)[:k]
    for rank, i in reversed(list(enumerate(order))):
        col = RANK_COLOURS[rank % len(RANK_COLOURS)]
        for poly in cands[i]["polys"]:
            d.line([v * s for v in poly] + [poly[0] * s, poly[1] * s], fill=col, width=3)
        x, y = cands[i]["bbox"][0] * s, cands[i]["bbox"][1] * s
        d.rectangle([x, y - 17, x + 62, y], fill=col)
        d.text((x + 2, y - 18), f"{rank + 1}:{scores[i]:.2f}", fill=(0, 0, 0), font=font)
    d.rectangle([0, 0, width, 22], fill=(0, 0, 0))
    d.text((4, 1), title, fill=(255, 255, 255), font=font)
    return panel


def topk_sheets(
    image: Image.Image,
    cands: list[dict],
    queries: list[dict],
    prob: dict[str, np.ndarray],
    out_dir: Path,
    sample_id: str,
    *,
    per_sheet: int = 12,
) -> None:
    """Contact sheets: for every query and language, the top-3 regions with their score."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(f"{sample_id}-top3-*.jpg"):
        old.unlink()
    for lang, p in prob.items():
        panels = [
            topk_panel(image, cands, p[:, qi], f"[{q['group']}] {q[lang]}  best {p[:, qi].max():.2f}")
            for qi, q in enumerate(queries)
        ]
        for s in range(0, len(panels), per_sheet):
            chunk = panels[s : s + per_sheet]
            cols = 3
            rows = (len(chunk) + cols - 1) // cols
            pw, ph = chunk[0].size
            sheet = Image.new("RGB", (cols * pw, rows * ph), (15, 15, 15))
            for i, pn in enumerate(chunk):
                sheet.paste(pn, ((i % cols) * pw, (i // cols) * ph))
            sheet.save(out_dir / f"{sample_id}-top3-{lang}-{s // per_sheet + 1}.jpg", quality=85)
