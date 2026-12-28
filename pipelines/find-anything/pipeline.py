"""Find Anything — offline pipeline.

image → SAM 2.1 automatic masks → filter / de-duplicate → per-region crops → SigLIP 2 image
embeddings; curated Japanese/English query words → SigLIP 2 text embeddings.
The browser scores regions against a chosen query as a softmax against generic prompts
(p = sigmoid(scale · cosine − baseline_region)); no model runs in the browser.

Expensive steps are cached in data/intermediate/find-anything/<sample>/ (masks, crop
embeddings), so editing queries.json only re-runs the text encoder. Every run also writes
eval-<encoder>.npz there with all crop/prompt variants for evaluate.py (CPU, no GPU needed).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import fa_adapter
import fa_post as fp
import fa_visualize
import numpy as np
from orimiru_common.cache import file_digest
from orimiru_common.export import AssetWriter
from orimiru_common.paths import DATA_RAW, REPO_ROOT
from orimiru_common.pipeline import Result, RunContext, Sample
from PIL import Image

VERSION = "1"
NEEDS_GPU = True
NEED_FREE_MB = 9000
MODELS = [fa_adapter.SAM, fa_adapter.SIGLIP]

HERE = Path(__file__).parent
QUERIES_FILE = HERE / "queries.json"
OUT_DEBUG = REPO_ROOT / "outputs" / "find-anything"

CONFIG = {
    "max_side": 1024,
    "points_per_side": 48,
    "pred_iou_thresh": 0.70,
    "stability_thresh": 0.85,
    "min_area_frac": 0.0007,
    "max_area_frac": 0.45,
    "dedupe_iou": 0.80,
    "max_regions": 260,
    "overlap_containment": 0.60,
    "polygon_epsilon": 1.0,
    # crops
    "context_pad": 0.20,  # bbox crop with surrounding context
    "masked_pad": 0.06,  # tight crop, background replaced by neutral grey
    "min_crop_side": 48,
    "embed_dtype": "float16",
    # what is published (chosen from evaluate.py results, see docs/demos/find-anything.md)
    "region_strategy": "masked",  # masked | context | both
    "text_strategy": "bare",  # bare | template | ensemble
    "templates": {
        "en": ["{}", "a photo of a {}"],
        "ja": ["{}", "{}の写真"],
    },
    # generic "anything" prompts: the per-region baseline every query is compared against
    "generic_prompts": {
        "en": ["an object", "a thing", "something", "a photo", "background"],
        "ja": ["物", "もの", "何か", "写真", "背景"],
    },
    "default_threshold": 0.8,
}
LANGS = ("ja", "en")


def list_samples() -> list[Sample]:
    return [
        Sample(
            id=s["id"],
            title=s["title"],
            source=s["source"],
            inputs=[DATA_RAW / "find-anything" / s["file"], QUERIES_FILE],
            config=CONFIG,
            asset_license=s["assetLicense"],
        )
        for s in json.loads((HERE / "samples.json").read_text())
    ]


def _key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _load_image(path: Path, max_side: int) -> Image.Image:
    image = Image.open(path).convert("RGB")
    if max(image.size) > max_side:
        image.thumbnail((max_side, max_side), Image.LANCZOS)
    return image


def _regions(image: Image.Image, cfg: dict, work: Path, img_digest: str) -> tuple[np.ndarray, np.ndarray]:
    """Filtered, de-duplicated SAM masks [N, H, W] bool and their predicted-IoU scores (cached)."""
    keys = [
        "max_side",
        "points_per_side",
        "pred_iou_thresh",
        "stability_thresh",
        "min_area_frac",
        "max_area_frac",
        "dedupe_iou",
        "max_regions",
    ]
    cache = work / f"masks-{_key(img_digest, fa_adapter.SAM['revision'], [cfg[k] for k in keys])}.npz"
    w, h = image.size
    if cache.is_file():
        z = np.load(cache)
        masks = np.unpackbits(z["bits"], axis=1)[:, : h * w].reshape(-1, h, w).astype(bool)
        return masks, z["scores"]
    masks, scores = fa_adapter.propose_masks(
        image,
        points_per_side=cfg["points_per_side"],
        pred_iou_thresh=cfg["pred_iou_thresh"],
        stability_thresh=cfg["stability_thresh"],
    )
    order = fp.filter_masks(masks, scores, min_area_frac=cfg["min_area_frac"], max_area_frac=cfg["max_area_frac"])
    kept = fp.dedupe_masks(masks, order, iou_thresh=cfg["dedupe_iou"])[: cfg["max_regions"]]
    masks, scores = masks[kept], scores[kept]
    for old in work.glob("masks-*.npz"):
        old.unlink()
    np.savez_compressed(cache, bits=np.packbits(masks.reshape(len(masks), -1), axis=1), scores=scores)
    return masks, scores


def make_crops(
    image: np.ndarray, masks: np.ndarray, bboxes: list[list[int]], cfg: dict
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """(masked crops, context crops) for every region."""
    masked, context = [], []
    for m, bb in zip(masks, bboxes, strict=True):
        masked.append(
            fp.extract_crop(
                image, fp.square_crop_box(bb, pad_frac=cfg["masked_pad"], min_side=cfg["min_crop_side"]), mask=m
            )
        )
        context.append(
            fp.extract_crop(image, fp.square_crop_box(bb, pad_frac=cfg["context_pad"], min_side=cfg["min_crop_side"]))
        )
    return masked, context


def pick_region(masked: np.ndarray, context: np.ndarray, strategy: str) -> np.ndarray:
    return {"masked": masked, "context": context, "both": fp.combine_embeddings(masked, context)}[strategy]


def pick_text(per_template: np.ndarray, strategy: str) -> np.ndarray:
    """per_template: [T, Q, D] unit vectors; template 0 is the bare word."""
    if strategy == "bare":
        return per_template[0]
    if strategy == "template":
        return per_template[1]
    return fp.l2_normalize(per_template.sum(0))


def run(sample: Sample, out: AssetWriter, ctx: RunContext) -> Result:
    cfg = sample.config
    entry = json.loads(QUERIES_FILE.read_text())[sample.id]
    fp.validate_queries(entry)
    queries = entry["queries"]

    image = _load_image(sample.inputs[0], cfg["max_side"])
    w, h = image.size
    img_np = np.asarray(image)
    img_digest = file_digest(sample.inputs[0])

    masks, sam_scores = _regions(image, cfg, ctx.work_dir, img_digest)
    cands = []
    for i, m in enumerate(masks):
        polys = fp.mask_to_polygons(m, epsilon=cfg["polygon_epsilon"])
        if polys:
            cands.append(
                {
                    "i": i,
                    "bbox": fp.bbox_of(m),
                    "area": int(m.sum()),
                    "score": round(float(sam_scores[i]), 3),
                    "polys": polys,
                }
            )
    idx = [c.pop("i") for c in cands]
    masks = masks[idx]
    bboxes = [c["bbox"] for c in cands]

    # --- embeddings (SigLIP 2). Region embeddings are cached; text is always recomputed.
    enc = fa_adapter.ImageTextEncoder(dtype=cfg["embed_dtype"])
    emb_cache = ctx.work_dir / (
        "emb-"
        + _key(
            img_digest,
            fa_adapter.SIGLIP["revision"],
            bboxes,
            [cfg[k] for k in ("context_pad", "masked_pad", "min_crop_side", "embed_dtype")],
        )
        + ".npz"
    )
    if emb_cache.is_file():
        z = np.load(emb_cache)
        e_masked, e_context = z["masked"], z["context"]
    else:
        crops_m, crops_c = make_crops(img_np, masks, bboxes, cfg)
        e_masked, e_context = enc.embed_images(crops_m), enc.embed_images(crops_c)
        np.savez_compressed(emb_cache, masked=e_masked, context=e_context)
        fa_visualize.crop_sheet(crops_m, crops_c, OUT_DEBUG / f"{sample.id}-crops.jpg")

    text: dict[str, np.ndarray] = {}  # lang → [T, Q, D]
    for lang in LANGS:
        n_t = len(cfg["templates"][lang])
        prompts = [p for q in queries for p in fp.prompts_for(q, lang, cfg["templates"])]
        e = enc.embed_texts(prompts).reshape(len(queries), n_t, -1)
        text[lang] = np.ascontiguousarray(e.transpose(1, 0, 2))
    generic = {lang: enc.embed_texts(cfg["generic_prompts"][lang]) for lang in LANGS}
    scale, bias, info = enc.scale, enc.bias, enc.info()
    enc.close()

    np.savez_compressed(
        ctx.work_dir / f"eval-{fa_adapter.ACTIVE}.npz",
        masked=e_masked,
        context=e_context,
        text_ja=text["ja"],
        text_en=text["en"],
        generic_ja=generic["ja"],
        generic_en=generic["en"],
        bboxes=np.asarray(bboxes),
        scale=scale,
        bias=bias,
        query_ids=np.asarray([q["id"] for q in queries]),
        embed_dtype=cfg["embed_dtype"],
        encoder=fa_adapter.ACTIVE,
    )

    region = pick_region(e_masked, e_context, cfg["region_strategy"])
    q_emb = np.stack([pick_text(text[lang], cfg["text_strategy"]) for lang in LANGS])  # [2, Q, D]

    # --- 2-D map (PCA of the region embeddings; queries shifted onto the image cloud first)
    mean, comps = fp.pca_fit(region, 2)
    xy = fp.pca_project(region, mean, comps)
    q_xy = fp.pca_project(fp.shift_to_image_space(q_emb.reshape(-1, q_emb.shape[-1]), region), mean, comps)
    xy, q_xy = fp.normalize_map(xy, q_xy)
    q_xy = q_xy.reshape(2, len(queries), 2)

    for c, p in zip(cands, xy, strict=True):
        c["map"] = [round(float(p[0]), 3), round(float(p[1]), 3)]
    pairs = fp.overlap_pairs(masks, min_containment=cfg["overlap_containment"])
    pub_queries = []
    for qi, q in enumerate(queries):
        item = {k: q[k] for k in ("id", "ja", "en", "group")}
        if "yomi" in q:
            item["yomi"] = q["yomi"]
        item["map"] = {lang: [round(float(v), 3) for v in q_xy[li, qi]] for li, lang in enumerate(LANGS)}
        pub_queries.append(item)

    out.image("image", "image.webp", image, quality=82)
    thumb = image.copy()
    thumb.thumbnail((320, 320), Image.LANCZOS)
    out.image("thumbnail", "thumb.webp", thumb, quality=78)
    out.json("candidates", "candidates.json", {"candidates": cands, "overlaps": pairs})
    out.array(
        "regionEmbeddings",
        "regions.f16",
        region.astype(np.float16),
        description="one L2-normalised image embedding per candidate region, same order as candidates.json",
    )
    out.json("queries", "queries.json", {"queries": pub_queries})
    out.array(
        "queryEmbeddings",
        "queries.f16",
        q_emb.astype(np.float16),
        description="[language (0 = ja, 1 = en), query, dim] L2-normalised text embeddings, same order as queries.json",
    )

    # Baselines and debug renders use the float16-rounded vectors the browser will see.
    region16 = region.astype(np.float16).astype(np.float32)
    q16 = q_emb.astype(np.float16).astype(np.float32)
    baseline = np.stack([fp.generic_baseline(region16, generic[lang], scale=scale) for lang in LANGS])  # [2, N]
    out.array(
        "baselines",
        "baselines.f32",
        baseline.astype(np.float32),
        description="[language (0 = ja, 1 = en), candidate] per-region baseline logit against the generic prompts",
    )
    prob = {
        lang: fp.match_probability(region16, q16[li], scale=scale, baseline=baseline[li])
        for li, lang in enumerate(LANGS)
    }
    fa_visualize.candidates_overlay(image, cands, OUT_DEBUG / f"{sample.id}-candidates.jpg")
    fa_visualize.topk_sheets(image, cands, queries, prob, OUT_DEBUG, sample.id)
    print(
        f"  {sample.id}: {len(cands)} regions, {len(queries)} queries × 2 languages, dim {region.shape[1]}, "
        f"scale {scale:.2f} (model bias {bias:.2f} not used)"
    )
    return Result(
        data_kind="model-output",
        image_size=(w, h),
        data={
            "numCandidates": len(cands),
            "numQueries": len(queries),
            "dim": int(region.shape[1]),
            "languages": list(LANGS),
            "calibration": {
                "kind": "generic-baseline",
                "scale": round(scale, 6),
                "defaultThreshold": cfg["default_threshold"],
                "genericPrompts": cfg["generic_prompts"],
            },
            "regionStrategy": cfg["region_strategy"],
            "textStrategy": cfg["text_strategy"],
            "textEncoder": info,
        },
        notes={
            "bbox": "[x, y, width, height] in image pixels",
            "polys": "list of outer contours per candidate, each a flat [x0, y0, x1, y1, ...] in image pixels",
            "overlaps": "pairs [i, j] of candidate indices where one mask covers >= 60% of the other",
            "area": "mask area in pixels",
            "score": "SAM predicted IoU of the region (not a search score)",
            "regionEmbeddings": "row-major [numCandidates, dim] float16 little-endian, L2-normalised; "
            "regionStrategy 'masked' = embedding of the crop with everything outside the mask replaced by neutral grey",
            "queryEmbeddings": "row-major [2, numQueries, dim] float16 little-endian, L2-normalised; index 0 = Japanese text, 1 = English text; "
            "textStrategy 'bare' = the word itself, no prompt template",
            "baselines": "row-major [2, numCandidates] float32 little-endian; index 0 = Japanese, 1 = English; "
            "baseline = log(sum over generic prompts g of exp(scale * dot(region, g)))",
            "calibration": "p = sigmoid(scale * dot(region, query) - baseline[language][region]) = softmax of the query against the "
            "generic prompts; scale = exp(logit_scale) of SigLIP 2. Thresholded directly on p",
            "map": "2-D PCA of the region embeddings, scaled to [-1, 1]; query points are text embeddings shifted by "
            "(mean region - mean query) before projection, clipped to [-1.15, 1.15] — for display only",
            "group": "'present' / 'absent' is a manual label of the curated query list (is the thing visible in the photo?), not model output",
        },
        license_notes="Derived masks, embeddings and query lists are dedicated to the public domain (CC0 1.0).",
    )
