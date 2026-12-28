"""Count Anything — offline pipeline.

image → SAM 2.1 automatic masks → filter / de-duplicate → DINOv2 patch features →
masked average pooling → one L2-normalised vector per candidate object.
The browser then does all the interaction (similarity, threshold, counting) on these.
"""

from __future__ import annotations

import json
from pathlib import Path

import adapter
import numpy as np
import postprocess as pp
from orimiru_common.export import AssetWriter
from orimiru_common.paths import DATA_RAW, REPO_ROOT
from orimiru_common.pipeline import Result, RunContext, Sample
from PIL import Image, ImageDraw

VERSION = "2"
NEEDS_GPU = True
NEED_FREE_MB = 6000
MODELS = [adapter.SAM, adapter.DINO]

HERE = Path(__file__).parent
CONFIG = {
    "max_side": 1024,
    "points_per_side": 48,
    "pred_iou_thresh": 0.80,
    "stability_thresh": 0.90,
    "min_area_frac": 0.0004,
    "max_area_frac": 0.35,
    "dedupe_iou": 0.80,
    "overlap_containment": 0.60,
    "dino_long_side": 1554,
    "polygon_epsilon": 0.8,
}


def list_samples() -> list[Sample]:
    return [
        Sample(
            id=s["id"],
            title=s["title"],
            source=s["source"],
            inputs=[DATA_RAW / "count-anything" / s["file"]],
            config=CONFIG,
            asset_license="CC0 1.0 (image as published by its source; derived masks and features dedicated to the public domain)",
        )
        for s in json.loads((HERE / "samples.json").read_text())
    ]


def _debug_overlay(image: Image.Image, cands: list[dict], path: Path) -> None:
    rng = np.random.default_rng(0)
    over = image.convert("RGBA")
    layer = Image.new("RGBA", over.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for c in cands:
        col = tuple(int(v) for v in rng.integers(60, 255, 3))
        for poly in c["polys"]:
            d.polygon(poly, fill=(*col, 90), outline=(*col, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.alpha_composite(over, layer).convert("RGB").save(path, quality=88)


def run(sample: Sample, out: AssetWriter, ctx: RunContext) -> Result:
    cfg = sample.config
    image = Image.open(sample.inputs[0]).convert("RGB")
    if max(image.size) > cfg["max_side"]:
        image.thumbnail((cfg["max_side"], cfg["max_side"]), Image.LANCZOS)
    w, h = image.size

    masks, scores = adapter.propose_masks(
        image,
        points_per_side=cfg["points_per_side"],
        pred_iou_thresh=cfg["pred_iou_thresh"],
        stability_thresh=cfg["stability_thresh"],
    )
    order = pp.filter_masks(masks, scores, min_area_frac=cfg["min_area_frac"], max_area_frac=cfg["max_area_frac"])
    kept = pp.dedupe_masks(masks, order, iou_thresh=cfg["dedupe_iou"])
    masks, scores = masks[kept], scores[kept]

    feat = adapter.patch_features(image, long_side=cfg["dino_long_side"])
    vectors = pp.masked_average_pool(feat, masks)

    cands = []
    for i, m in enumerate(masks):
        polys = pp.mask_to_polygons(m, epsilon=cfg["polygon_epsilon"])
        if not polys or not np.any(vectors[i]):
            continue
        cands.append(
            {"i": i, "bbox": pp.bbox_of(m), "area": int(m.sum()), "score": round(float(scores[i]), 3), "polys": polys}
        )
    idx = [c.pop("i") for c in cands]
    masks, vectors = masks[idx], pp.center_and_normalize(vectors[idx])
    pairs = pp.overlap_pairs(masks, min_containment=cfg["overlap_containment"])

    out.image("image", "image.webp", image, quality=84)
    thumb = image.copy()
    thumb.thumbnail((320, 320), Image.LANCZOS)
    out.image("thumbnail", "thumb.webp", thumb, quality=78)
    out.json("candidates", "candidates.json", {"candidates": cands, "overlaps": pairs})
    out.array(
        "features",
        "features.f16",
        vectors.astype(np.float16),
        description="one L2-normalised feature vector per candidate, same order as candidates.json",
    )
    _debug_overlay(image, cands, REPO_ROOT / "outputs" / "count-anything" / f"{sample.id}-candidates.jpg")
    print(f"  {sample.id}: {len(scores)} masks after NMS → {len(cands)} candidates, feature dim {vectors.shape[1]}")
    return Result(
        data_kind="model-output",
        image_size=(w, h),
        data={"numCandidates": len(cands), "featureDim": int(vectors.shape[1])},
        notes={
            "bbox": "[x, y, width, height] in image pixels",
            "polys": "list of outer contours per candidate, each a flat [x0, y0, x1, y1, ...] in image pixels",
            "overlaps": "pairs [i, j] of candidate indices where one mask covers >= 60% of the other",
            "features": "row-major [numCandidates, featureDim] float16 little-endian, rows mean-centred per image then L2-normalised",
            "area": "mask area in pixels",
            "score": "SAM predicted IoU",
        },
    )
