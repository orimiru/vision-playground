"""change-detection — Spot the Difference. Contract: orimiru_common/pipeline.py.

before/after photos → SIFT + RANSAC homography → after warped into the before frame →
(a) classical colour difference after photometric normalisation, (b) DINOv2 deep-feature
difference → regions (threshold + connected components) → added / removed / moved /
changed → scored against an answer key that was written by the edit script, not a model.

Inputs are built by fetch_samples.py (run it first).
"""

from __future__ import annotations

import json
from pathlib import Path

import cd_changemaps as cm
import cd_postprocess as pp
import cd_scenes
import cd_visualize as viz
import cv2
import numpy as np
from cd_geometry import quad_in_dst, reprojection_error
from cd_registration import register_sift, warp_to_before
from orimiru_common.export import AssetWriter
from orimiru_common.pipeline import Result, RunContext, Sample
from PIL import Image

VERSION = "1"
NEEDS_GPU = True
NEED_FREE_MB = 3000
DINO = {
    "name": "facebook/dinov2-base",
    "role": "deep-feature difference + matching moved objects",
    "revision": "f9e44c814b77203eaa57a6bdbbd535f21ede1415",
    "license": "Apache-2.0",
    "url": "https://huggingface.co/facebook/dinov2-base",
}
MODELS = [
    DINO,
    {
        "name": "SIFT + MAGSAC homography (OpenCV 5.1.0)",
        "role": "registration (classical, no learned weights)",
        "revision": "opencv-python-headless 5.1.0",
        "license": "Apache-2.0",
        "url": "https://opencv.org",
    },
]
SAMPLE_ORDER = list(cd_scenes.SCENES)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW = ROOT / "data" / "raw" / "change-detection"
OUT_DEBUG = ROOT / "outputs" / "change-detection"

# Defaults shown when the page opens. One value per method for all samples.
DEFAULTS = {"rgb": {"threshold": 64, "minArea": 40}, "feature": {"threshold": 104, "minArea": 60}}
MAX_REGIONS = 40
MAX_MATCHES = 160


def list_samples() -> list[Sample]:
    record = json.loads((HERE / "sources.json").read_text()) if (HERE / "sources.json").exists() else {}
    out = []
    for key, scene in cd_scenes.SCENES.items():
        src = record.get(scene["source"], {})
        out.append(
            Sample(
                id=key,
                title=scene["title"],
                source={
                    "origin": "synthetic",
                    "description": (
                        f"Partly synthetic pair built from one real photo ({src.get('title', '?')} by {src.get('author', '?')}, "
                        "Wikimedia Commons). Objects were digitally removed, moved, recoloured or erased from the 'before' "
                        "image by a script; the second viewpoint and the lighting change are simulated."
                    ),
                    "url": src.get("pageUrl", ""),
                    "author": src.get("author", ""),
                    "license": src.get("license", ""),
                    "licenseUrl": src.get("licenseUrl", ""),
                },
                inputs=[RAW / key / "before.png", RAW / key / "after.png", HERE / "ground_truth" / f"{key}.json"],
                config={"defaults": DEFAULTS, "scales": [cm.RGB_SCALE, cm.FEATURE_SCALE]},
            )
        )
    return out


def _region_dicts(regs: list[pp.Region], prefix: str) -> list[dict]:
    out = []
    for i, r in enumerate(regs[:MAX_REGIONS]):
        ys, xs = r.mask_slice
        contours, _ = cv2.findContours(r.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(contours, key=cv2.contourArea)
        poly = (cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2) + [xs.start, ys.start] + 0.5) * cm.MAP_DOWNSCALE
        out.append(
            {
                "id": f"{prefix}{i + 1}",
                "bbox": [round(v, 1) for v in r.bbox],
                "area": round(r.area),
                "score": round(r.score, 3),
                "centroid": [round(v, 1) for v in r.centroid],
                "polygon": poly.round(1).tolist(),
                "kind": "changed",
            }
        )
    return out


def _full_mask(r: pp.Region, shape: tuple[int, int]) -> np.ndarray:
    small = np.zeros((shape[0] // cm.MAP_DOWNSCALE, shape[1] // cm.MAP_DOWNSCALE), np.uint8)
    small[r.mask_slice][r.mask] = 1
    return cv2.resize(small, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0


def classify(
    regs: list[pp.Region],
    dicts: list[dict],
    lab_b: np.ndarray,
    lab_a: np.ndarray,
    valid: np.ndarray,
    fb: np.ndarray,
    fa: np.ndarray,
) -> None:
    """Fill in ``kind`` (and ``pair`` for moved objects) on each region dict, in place."""
    masks = [_full_mask(r, valid.shape) for r in regs[: len(dicts)]]
    for d, m in zip(dicts, masks, strict=True):
        eb, ea = cm.object_evidence(lab_b, m, valid), cm.object_evidence(lab_a, m, valid)
        d["kind"] = pp.classify_presence(eb, ea)
        d["evidence"] = [round(eb, 1), round(ea, 1)]
    rem = [i for i, d in enumerate(dicts) if d["kind"] == "removed"]
    add = [i for i, d in enumerate(dicts) if d["kind"] == "added"]
    if rem and add:
        dr = np.stack([cm.pooled_descriptor(fb, masks[i]) for i in rem])
        da = np.stack([cm.pooled_descriptor(fa, masks[i]) for i in add])
        for i, j, sim in pp.pair_moved(dr, da, [dicts[k]["area"] for k in rem], [dicts[k]["area"] for k in add]):
            a, b = dicts[rem[i]], dicts[add[j]]
            a["kind"] = b["kind"] = "moved"
            a["pair"], b["pair"] = b["id"], a["id"]
            a["role"], b["role"] = "from", "to"
            a["similarity"] = b["similarity"] = round(sim, 3)


def run(sample: Sample, out: AssetWriter, ctx: RunContext) -> Result:
    before = cv2.imread(str(sample.inputs[0]), cv2.IMREAD_COLOR)
    after = cv2.imread(str(sample.inputs[1]), cv2.IMREAD_COLOR)
    gt = json.loads(sample.inputs[2].read_text())
    h, w = before.shape[:2]

    # 1. registration (CPU, classical)
    reg = register_sift(before, after)
    aligned, valid = warp_to_before(after, reg.h_after_to_before, (w, h))
    err = reprojection_error(
        reg.h_after_to_before, np.asarray(gt["homographyAfterToBefore"]), (after.shape[1], after.shape[0])
    )

    # 2. change maps
    lab_b = cm.to_lab(before)
    lab_a = cm.photometric_align(before, aligned, valid)
    map_rgb = cm.to_map_u8(cm.rgb_difference(lab_b, lab_a, valid), cm.RGB_SCALE, valid)
    model = cm.load_dinov2(DINO["name"], DINO["revision"], ctx.device)
    d_feat, fb, fa = cm.feature_difference(model, before, aligned, valid)
    map_feat = cm.to_map_u8(d_feat, cm.FEATURE_SCALE, valid)
    valid_small = (
        cv2.resize(
            valid.astype(np.uint8), (w // cm.MAP_DOWNSCALE, h // cm.MAP_DOWNSCALE), interpolation=cv2.INTER_NEAREST
        )
        > 0
    )

    # 3. regions, kinds, scores
    methods: dict[str, dict] = {}
    sweep: dict[str, list[dict]] = {}
    for name, m in (("rgb", map_rgb), ("feature", map_feat)):
        cfg = DEFAULTS[name]
        regs = pp.extract_regions(m, cfg["threshold"], min_area=cfg["minArea"], scale=cm.MAP_DOWNSCALE)
        dicts = _region_dicts(regs, "c" if name == "rgb" else "f")
        classify(regs, dicts, lab_b, lab_a, valid, fb, fa)
        score = pp.score_regions([d["bbox"] for d in dicts], gt["changes"])
        methods[name] = {
            "defaultThreshold": cfg["threshold"],
            "minArea": cfg["minArea"],
            "regions": dicts,
            "metrics": {
                k: score[k]
                for k in (
                    "items",
                    "itemsFound",
                    "parts",
                    "partsFound",
                    "regions",
                    "falseAlarms",
                    "precision",
                    "itemRecall",
                    "partRecall",
                    "f1",
                )
            }
            | {"kind": pp.kind_accuracy(dicts, gt["changes"])},
        }
        sweep[name] = []
        for thr in range(16, 241, 8):
            rs = pp.extract_regions(m, thr, min_area=cfg["minArea"], scale=cm.MAP_DOWNSCALE)[:MAX_REGIONS]
            s = pp.score_regions([r.bbox for r in rs], gt["changes"])
            sweep[name].append(
                {"threshold": thr}
                | {k: s[k] for k in ("regions", "falseAlarms", "precision", "itemRecall", "partRecall", "f1")}
            )
        viz.heat(OUT_DEBUG / f"{sample.id}_heat_{name}.jpg", before, m)
        viz.regions(OUT_DEBUG / f"{sample.id}_regions_{name}.jpg", aligned, dicts, gt["changes"])
    viz.matches(OUT_DEBUG / f"{sample.id}_matches.jpg", before, after, reg.pts_after, reg.pts_before, reg.inlier)
    viz.blend(OUT_DEBUG / f"{sample.id}_blend.jpg", before, aligned, valid)

    # 4. export
    def pil(bgr: np.ndarray) -> Image.Image:
        return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    out.image("before", "before.webp", pil(before), quality=88, description="before photo")
    out.image("after", "after.webp", pil(after), quality=88, description="after photo as taken (not aligned)")
    aligned_show = aligned.copy()
    aligned_show[~valid] = 0
    out.image(
        "afterAligned",
        "after_aligned.webp",
        pil(aligned_show),
        quality=80,
        description="after photo warped into the before frame; uncovered pixels are black",
    )
    out.image(
        "valid",
        "valid.png",
        Image.fromarray(valid_small.astype(np.uint8) * 255),
        optimize=True,
        description="255 where both photos overlap (map resolution)",
    )
    out.image(
        "diffRgb",
        "diff_rgb.png",
        Image.fromarray(map_rgb),
        optimize=True,
        description="classical colour-difference map, 8-bit, map resolution",
    )
    out.image(
        "diffFeature",
        "diff_feature.png",
        Image.fromarray(map_feat),
        optimize=True,
        description="DINOv2 feature-difference map, 8-bit, map resolution",
    )
    idx = np.sort(np.random.default_rng(0).permutation(len(reg.inlier))[:MAX_MATCHES])
    out.json(
        "matches",
        "matches.json",
        {
            "columns": ["xAfter", "yAfter", "xBefore", "yBefore", "inlier"],
            "pairs": [
                [*reg.pts_after[i].round(1).tolist(), *reg.pts_before[i].round(1).tolist(), int(reg.inlier[i])]
                for i in idx
            ],
        },
        description="subsample of SIFT matches; after coords are in the unaligned after photo",
    )
    out.json(
        "truth",
        "truth.json",
        {"provenance": gt["provenance"], "note": gt["note"], "changes": gt["changes"]},
        description="independent answer key written by the edit script (not model output)",
    )
    thumb = pil(before)
    thumb.thumbnail((320, 320))
    out.image("thumbnail", "thumb.webp", thumb, quality=70)

    data = {
        "imageSize": [w, h],
        "mapSize": [w // cm.MAP_DOWNSCALE, h // cm.MAP_DOWNSCALE],
        "mapScale": cm.MAP_DOWNSCALE,
        "homographyAfterToBefore": [[float(f"{v:.9g}") for v in row] for row in reg.h_after_to_before],
        "afterOutlineInBefore": quad_in_dst(reg.h_after_to_before, (after.shape[1], after.shape[0])).round(1).tolist(),
        "registration": {
            "keypointsBefore": reg.n_kp_before,
            "keypointsAfter": reg.n_kp_after,
            "matches": len(reg.inlier),
            "inliers": int(reg.inlier.sum()),
            "errorVsTruePx": {k: round(v, 3) for k, v in err.items()},
            "validFraction": round(float(valid.mean()), 4),
        },
        "methods": methods,
    }
    (OUT_DEBUG / f"{sample.id}_metrics.json").write_text(
        json.dumps(
            {
                "registration": data["registration"],
                "defaults": {k: v["metrics"] for k, v in methods.items()},
                "sweep": sweep,
            },
            indent=1,
        )
    )
    return Result(
        data_kind="model-output",
        data=data,
        image_size=(w, h),
        notes={
            "pixels": "origin top-left corner, x right, y down, pixel centres at +0.5; all boxes [x, y, w, h] in before-photo pixels",
            "homography": "data.homographyAfterToBefore is row-major 3x3, maps an after-photo pixel (x, y, 1) to the before frame; divide by the third component",
            "maps": f"diff maps are 8-bit at 1/{cm.MAP_DOWNSCALE} resolution; value = min(255, distance / scale * 255), scale = {cm.RGB_SCALE:g} CIELAB units (diffRgb) / {cm.FEATURE_SCALE:g} cosine distance (diffFeature)",
            "regions": "connected components (8-neighbourhood) of map >= threshold with area >= minArea map px; the browser recomputes them live",
            "classicalVsDeep": "registration (SIFT+RANSAC) and diffRgb are classical CV; diffFeature and the moved-object pairing use DINOv2; added/removed is a classical colour heuristic",
            "truth": "truth.json comes from the script that edited the photos, never from a model; AI and visitor are both scored against it",
        },
        license_notes=f"Derived from {sample.source['url']} ({sample.source['license']}, {sample.source['author']}).",
    )
