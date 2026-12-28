"""Pure post-processing for change-detection: regions from a change map, kind
classification, moved pairing and scoring against a ground-truth key.

The browser re-implements ``extract_regions`` (frontend/src/demos/change-detection/
regions.ts) so the live threshold slider gives the same regions as this file; keep the
two in step (8-connectivity, `value >= threshold`, min-area filter, [x, y, w, h] boxes).

Boxes are [x, y, w, h] in image pixels, origin top-left (corner convention).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

EIGHT = np.ones((3, 3), dtype=bool)


@dataclass
class Region:
    bbox: list[float]  # [x, y, w, h] full-resolution image px
    area: float  # full-resolution px²
    score: float  # mean map value inside the region, 0..1
    centroid: list[float]
    mask_slice: tuple[slice, slice]  # into the map (map px)
    mask: np.ndarray  # bool, cropped to mask_slice


def extract_regions(
    change_map: np.ndarray, threshold: int, *, min_area: int = 1, valid: np.ndarray | None = None, scale: float = 1.0
) -> list[Region]:
    """Connected components (8-neighbourhood) of ``change_map >= threshold``.

    ``change_map`` is uint8; ``min_area`` is in map pixels; ``scale`` multiplies map
    coordinates to get image pixels. Sorted by area, largest first (ties: top-left first).
    """
    binary = change_map >= threshold
    if valid is not None:
        binary &= valid
    labels, n = ndimage.label(binary, structure=EIGHT)
    out: list[Region] = []
    for i, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        m = labels[sl] == i
        area = int(m.sum())
        if area < min_area:
            continue
        ys, xs = np.nonzero(m)
        y0, x0 = sl[0].start, sl[1].start
        out.append(
            Region(
                bbox=[x0 * scale, y0 * scale, (sl[1].stop - x0) * scale, (sl[0].stop - y0) * scale],
                area=area * scale * scale,
                score=float(change_map[sl][m].mean() / 255.0),
                centroid=[(x0 + xs.mean() + 0.5) * scale, (y0 + ys.mean() + 0.5) * scale],
                mask_slice=sl,
                mask=m,
            )
        )
    out.sort(key=lambda r: (-r.area, r.bbox[1], r.bbox[0]))
    return out


def bbox_iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def bbox_contains(b: list[float], x: float, y: float, margin: float = 0.0) -> bool:
    return b[0] - margin <= x <= b[0] + b[2] + margin and b[1] - margin <= y <= b[1] + b[3] + margin


IOU_MATCH = 0.2
MAX_AREA_RATIO = 6.0


def region_hits_part(region_bbox: list[float], part_bbox: list[float]) -> bool:
    """A detected box counts for a ground-truth box when they overlap enough (IoU), or
    when its centre lies inside the truth box and it is not vastly larger than it."""
    if bbox_iou(region_bbox, part_bbox) >= IOU_MATCH:
        return True
    cx, cy = region_bbox[0] + region_bbox[2] / 2, region_bbox[1] + region_bbox[3] / 2
    small_enough = region_bbox[2] * region_bbox[3] <= MAX_AREA_RATIO * part_bbox[2] * part_bbox[3]
    return small_enough and bbox_contains(part_bbox, cx, cy)


def score_regions(region_bboxes: list[list[float]], truth: list[dict]) -> dict:
    """Score detected boxes against the key. ``truth`` items: {"id", "parts": [{"bbox"}]}.

    item recall  = items with ≥ 1 part hit / items      (a moved object is one item)
    part recall  = parts hit / parts                    (a moved object has two parts)
    precision    = detected boxes hitting any part / detected boxes
    """
    part_hit = [[False] * len(t["parts"]) for t in truth]
    false_alarms: list[int] = []
    for ri, rb in enumerate(region_bboxes):
        hit = False
        for ti, t in enumerate(truth):
            for pi, p in enumerate(t["parts"]):
                if region_hits_part(rb, p["bbox"]):
                    part_hit[ti][pi] = True
                    hit = True
        if not hit:
            false_alarms.append(ri)
    n_parts = sum(len(h) for h in part_hit)
    found = [t["id"] for t, h in zip(truth, part_hit, strict=True) if any(h)]
    n_pred = len(region_bboxes)
    tp = n_pred - len(false_alarms)
    precision = tp / n_pred if n_pred else 1.0
    recall = len(found) / len(truth) if truth else 1.0
    return {
        "items": len(truth),
        "itemsFound": len(found),
        "foundIds": found,
        "parts": n_parts,
        "partsFound": sum(sum(h) for h in part_hit),
        "regions": n_pred,
        "falseAlarms": len(false_alarms),
        "falseAlarmIdx": false_alarms,
        "precision": round(precision, 4),
        "itemRecall": round(recall, 4),
        "partRecall": round(sum(sum(h) for h in part_hit) / n_parts, 4) if n_parts else 1.0,
        "f1": round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0,
    }


def classify_presence(evidence_before: float, evidence_after: float, *, ratio: float = 1.8, floor: float = 12.0) -> str:
    """Which photo holds "something" at a region, from two object-evidence scores.

    The evidence is how much the region's content stands out from its surroundings in
    each photo (see pipeline.object_evidence). Only a clear imbalance is trusted:
    present only afterwards → "added", only before → "removed", otherwise "changed".
    """
    if evidence_after >= floor and evidence_after >= ratio * evidence_before:
        return "added"
    if evidence_before >= floor and evidence_before >= ratio * evidence_after:
        return "removed"
    return "changed"


def pair_moved(
    removed_desc: np.ndarray,
    added_desc: np.ndarray,
    removed_area: list[float],
    added_area: list[float],
    *,
    min_sim: float = 0.8,
    max_area_ratio: float = 2.5,
) -> list[tuple[int, int, float]]:
    """Pair "removed here" with "added there" regions that look like the same object.

    Descriptors are L2-normalised rows. A pair needs to be mutual best matches, similar
    enough (cosine ≥ min_sim) and of comparable size. Returns (removed_i, added_j, sim).
    """
    if len(removed_desc) == 0 or len(added_desc) == 0:
        return []
    sim = np.asarray(removed_desc) @ np.asarray(added_desc).T
    pairs = []
    for i in range(sim.shape[0]):
        j = int(sim[i].argmax())
        if int(sim[:, j].argmax()) != i or sim[i, j] < min_sim:
            continue
        a, b = removed_area[i], added_area[j]
        if max(a, b) / max(min(a, b), 1e-9) > max_area_ratio:
            continue
        pairs.append((i, j, float(sim[i, j])))
    return pairs


def kind_accuracy(pred: list[dict], truth: list[dict]) -> dict:
    """Of the detected regions that hit a truth part, how many carry that item's kind."""
    n = ok = 0
    for r in pred:
        kinds = {t["kind"] for t in truth for p in t["parts"] if region_hits_part(r["bbox"], p["bbox"])}
        if kinds:
            n += 1
            ok += r["kind"] in kinds
    return {"judged": n, "correct": ok}
