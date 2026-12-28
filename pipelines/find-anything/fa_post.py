"""Pure post-processing for Find Anything (numpy / OpenCV only, no torch).

Unit-tested in tests/test_find_anything.py. The mask helpers follow the same conventions
as Count Anything (bbox = [x, y, w, h], polygons = flat outer contours, overlap pairs).
"""

from __future__ import annotations

import unicodedata

import cv2
import numpy as np

NEUTRAL = (124, 116, 104)

# ---------------------------------------------------------------- masks → candidates


def filter_masks(masks: np.ndarray, scores: np.ndarray, *, min_area_frac: float, max_area_frac: float) -> np.ndarray:
    """Indices of masks whose area is within [min, max] fraction of the image, best score first."""
    area = masks.reshape(len(masks), -1).sum(1) / masks[0].size
    keep = np.flatnonzero((area >= min_area_frac) & (area <= max_area_frac))
    return keep[np.argsort(-scores[keep], kind="stable")]


def dedupe_masks(masks: np.ndarray, order: np.ndarray, *, iou_thresh: float) -> list[int]:
    """Greedy NMS on mask IoU. `order` is best-first; near-duplicates of a kept mask are dropped."""
    flat = masks.reshape(len(masks), -1)
    areas = flat.sum(1)
    kept: list[int] = []
    for i in order:
        a = flat[i]
        dup = False
        for j in kept:
            inter = np.logical_and(a, flat[j]).sum()
            if inter and inter / (areas[i] + areas[j] - inter) > iou_thresh:
                dup = True
                break
        if not dup:
            kept.append(int(i))
    return kept


def overlap_pairs(masks: np.ndarray, *, min_containment: float) -> list[list[int]]:
    """Pairs [i, j] (i < j) where one mask covers >= min_containment of the other."""
    flat = masks.reshape(len(masks), -1).astype(np.float32)
    inter = flat @ flat.T
    area = np.diag(inter)
    cont = inter / np.minimum(area[:, None], area[None, :]).clip(min=1)
    ii, jj = np.nonzero(np.triu(cont >= min_containment, k=1))
    return [[int(i), int(j)] for i, j in zip(ii, jj, strict=True)]


def mask_to_polygons(mask: np.ndarray, *, epsilon: float = 1.0, min_points: int = 3) -> list[list[float]]:
    """Outer contours as flat [x0, y0, x1, y1, ...] in pixel coordinates (origin top-left). Holes are dropped."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in contours:
        c = cv2.approxPolyDP(c, epsilon, True)
        if len(c) >= min_points and cv2.contourArea(c) >= 4:
            polys.append([float(v) for v in c.reshape(-1)])
    return polys


def bbox_of(mask: np.ndarray) -> list[int]:
    """[x, y, w, h] in pixels."""
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]


# ---------------------------------------------------------------- crop geometry


def square_crop_box(
    bbox: list[int] | tuple[int, ...], *, pad_frac: float, min_side: int = 0
) -> tuple[int, int, int, int]:
    """Square window (x0, y0, x1, y1), x1/y1 exclusive, centred on a [x, y, w, h] bbox.

    side = max(w, h) * (1 + 2 * pad_frac), at least `min_side`. The window may extend past
    the image; `extract_crop` fills what lies outside. A square window keeps the object's
    aspect ratio when the encoder resizes its input to a square.
    """
    x, y, w, h = bbox
    side = max(int(np.ceil(max(w, h) * (1 + 2 * pad_frac))), int(min_side), 1)
    cx, cy = x + w / 2, y + h / 2
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    return x0, y0, x0 + side, y0 + side


def extract_crop(
    image: np.ndarray,
    box: tuple[int, int, int, int],
    *,
    mask: np.ndarray | None = None,
    fill: tuple[int, int, int] = NEUTRAL,
) -> np.ndarray:
    """Cut `box` out of an [H, W, 3] uint8 image. Pixels outside the image — and, when a mask
    is given, pixels outside the mask — are set to `fill`."""
    x0, y0, x1, y1 = box
    h, w = image.shape[:2]
    out = np.empty((y1 - y0, x1 - x0, 3), dtype=np.uint8)
    out[:] = fill
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if sx1 <= sx0 or sy1 <= sy0:
        return out
    src = image[sy0:sy1, sx0:sx1]
    if mask is not None:
        src = np.where(mask[sy0:sy1, sx0:sx1, None], src, np.asarray(fill, dtype=np.uint8))
    out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = src
    return out


# ---------------------------------------------------------------- embeddings


def l2_normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(min=1e-12)


def combine_embeddings(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Average of two sets of unit vectors, re-normalised (the 'both crops' strategy)."""
    return l2_normalize(l2_normalize(a) + l2_normalize(b))


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-x))


def pair_probability(region: np.ndarray, text: np.ndarray, *, scale: float, bias: float) -> np.ndarray:
    """SigLIP's own pairwise probability, [regions, queries]: sigmoid(scale * cos + bias) with the
    model's learned temperature (scale = exp(logit_scale)) and bias.

    Kept for comparison only (evaluate.py, calibration "raw"): on small region crops it is
    far from calibrated across queries and languages — see docs/demos/find-anything.md.
    """
    return sigmoid(scale * (l2_normalize(region) @ l2_normalize(text).T) + bias)


def generic_baseline(region: np.ndarray, generic: np.ndarray, *, scale: float) -> np.ndarray:
    """Per-region baseline logit: log sum_g exp(scale * cos(region, generic prompt g)).

    Some crops attract *any* text more than others (and by a different amount in each
    language). The generic prompts ("an object", "a thing", ...) measure exactly that.
    """
    logits = scale * (l2_normalize(region) @ l2_normalize(generic).T).astype(np.float64)
    m = logits.max(1, keepdims=True)
    return (m[:, 0] + np.log(np.exp(logits - m).sum(1))).astype(np.float32)


def match_probability(region: np.ndarray, text: np.ndarray, *, scale: float, baseline: np.ndarray) -> np.ndarray:
    """Published score, [regions, queries]: softmax of the query against the generic prompts,

        p = exp(s·cos(r, q)) / (exp(s·cos(r, q)) + Σ_g exp(s·cos(r, g))) = sigmoid(s·cos(r, q) − baseline_r)

    i.e. "does this region look more like <query> than like just 'an object'?". Independent
    per query, so a word with no match stays low on every region and one threshold applies
    to all queries. The browser computes the same expression (search.ts).
    """
    logits = scale * (l2_normalize(region) @ l2_normalize(text).T).astype(np.float64)
    return sigmoid(logits - np.asarray(baseline, dtype=np.float64)[:, None])


# ---------------------------------------------------------------- 2-D map


def pca_fit(x: np.ndarray, k: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """(mean [D], components [k, D]) of the rows of x. Component signs are fixed so the
    largest-magnitude loading of each component is positive (deterministic output)."""
    x = np.asarray(x, dtype=np.float64)
    mean = x.mean(0)
    _, _, vt = np.linalg.svd(x - mean, full_matrices=False)
    comps = vt[:k].copy()
    for c in comps:
        if c[np.argmax(np.abs(c))] < 0:
            c *= -1
    return mean.astype(np.float32), comps.astype(np.float32)


def pca_project(x: np.ndarray, mean: np.ndarray, comps: np.ndarray) -> np.ndarray:
    return ((np.asarray(x, dtype=np.float32) - mean) @ comps.T).astype(np.float32)


def shift_to_image_space(text: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Move text embeddings onto the image-embedding cloud before projecting them.

    Image and text embeddings of contrastive models occupy separate cones (the "modality
    gap"), so a raw text vector projects far outside the region cloud. Subtracting the mean
    text vector and adding the mean region vector removes that constant offset. Used for the
    2-D map only — never for scoring.
    """
    return text - text.mean(0, keepdims=True) + region.mean(0, keepdims=True)


def normalize_map(points: np.ndarray, extra: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Scale 2-D points to [-1, 1] (same factor on both axes, centred on the bbox of `points`).
    `extra` (query markers) gets the same transform and is clipped to [-1.15, 1.15]."""
    lo, hi = points.min(0), points.max(0)
    centre = (lo + hi) / 2
    half = max(float((hi - lo).max()) / 2, 1e-9)
    p = ((points - centre) / half).astype(np.float32)
    e = None if extra is None else np.clip((extra - centre) / half, -1.15, 1.15).astype(np.float32)
    return p, e


# ---------------------------------------------------------------- queries


def kata_to_hira(s: str) -> str:
    return "".join(chr(ord(ch) - 0x60) if "ァ" <= ch <= "ヶ" else ch for ch in s)


def normalize_query_text(s: str) -> str:
    """Search-box normalisation (mirrored in the frontend): NFKC, lower-case, katakana →
    hiragana, whitespace removed."""
    return "".join(kata_to_hira(unicodedata.normalize("NFKC", s).lower()).split())


def validate_queries(entry: dict) -> None:
    """Raise ValueError unless a sample's query list is well-formed."""
    qs = entry.get("queries")
    if not isinstance(qs, list) or not qs:
        raise ValueError("queries: non-empty list expected")
    seen: set[str] = set()
    for q in qs:
        for key in ("id", "ja", "en", "group"):
            if not isinstance(q.get(key), str) or not q[key].strip():
                raise ValueError(f"query {q!r}: missing '{key}'")
        if q["group"] not in ("present", "absent"):
            raise ValueError(f"query {q['id']}: group must be 'present' or 'absent'")
        if q["id"] in seen:
            raise ValueError(f"duplicate query id {q['id']}")
        seen.add(q["id"])
        if "yomi" in q and (not isinstance(q["yomi"], str) or kata_to_hira(q["yomi"]) != q["yomi"]):
            raise ValueError(f"query {q['id']}: yomi must be hiragana")
    if not any(q["group"] == "absent" for q in qs):
        raise ValueError("at least one 'absent' query is required (honest empty result)")


def prompts_for(q: dict, lang: str, templates: dict[str, list[str]]) -> list[str]:
    """Text prompts for one query in one language: every template with the word filled in."""
    return [t.format(q[lang].lower() if lang == "en" else q[lang]) for t in templates[lang]]


# ---------------------------------------------------------------- evaluation helpers


def region_hits_target(
    region_bbox: list[int], target: list[float], *, min_inside: float = 0.7, min_cover: float = 0.25
) -> bool:
    """True when a region's bbox lies mostly inside a hand-drawn target box and covers a
    substantial part of it (a tiny part of the object does not count as finding it)."""
    rx, ry, rw, rh = region_bbox
    tx, ty, tw, th = target
    iw = min(rx + rw, tx + tw) - max(rx, tx)
    ih = min(ry + rh, ty + th) - max(ry, ty)
    if iw <= 0 or ih <= 0:
        return False
    inter = iw * ih
    return inter / (rw * rh) >= min_inside and inter / (tw * th) >= min_cover
