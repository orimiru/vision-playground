"""Empty Room AI — offline pipeline.

photo → Grounding DINO (furniture boxes) → SAM 2.1 (one mask per box) → mask refinement
(parts merged, overlaps resolved, holes filled, things standing on furniture attached to
it) → shadow heuristic → inpainting, once per object alone ("solo") and once for
everything together ("joint"): LaMa for small regions, SDXL inpainting (isolated
environment, worker.py) for large ones, followed by a detector-guided clean-up of furniture
the diffusion model invented.

The browser never inpaints. It composites the precomputed pieces for whatever subset the
visitor removes; the rule is `postprocess.composition_plan` (mirrored in compose.ts) and
is explained in docs/demos/empty-room.md.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import adapter
import numpy as np
import postprocess as pp
import visualize
from orimiru_common.export import AssetWriter
from orimiru_common.paths import DATA_RAW, REPO_ROOT
from orimiru_common.pipeline import Result, RunContext, Sample
from PIL import Image

VERSION = "1"
NEEDS_GPU = True
NEED_FREE_MB = 12000
MODELS = [adapter.DETECTOR, adapter.SAM, adapter.LAMA, adapter.SDXL]
SAMPLE_ORDER = ["living-room", "office", "bedroom"]

HERE = Path(__file__).parent
OUT_DEBUG = REPO_ROOT / "outputs" / "empty-room"

# Detector phrases, sent to Grounding DINO one group per prompt. Each phrase maps to a category.
# "decor": small things that usually stand on furniture — never offered on their own, only
# attached to the furniture carrying them. "part": legs SAM tends to leave out of the
# furniture mask — attached to the object they touch. "cable": likewise, but attached last,
# so a cord lying on the floor does not take part in deciding what stands in front of what.
GROUPS: list[list[tuple[str, str]]] = [
    [("sofa", "sofa"), ("couch", "sofa"), ("armchair", "armchair"), ("chair", "chair"), ("stool", "stool"), ("bench", "bench")],
    [("coffee table", "table"), ("table", "table"), ("desk", "desk"), ("nightstand", "nightstand"), ("bed", "bed")],
    [("cabinet", "cabinet"), ("sideboard", "cabinet"), ("tv stand", "cabinet"), ("dresser", "cabinet"), ("bookshelf", "shelf"), ("shelf", "shelf")],
    [("floor lamp", "lamp"), ("lamp", "lamp"), ("potted plant", "plant"), ("rug", "rug"), ("television", "tv"), ("monitor", "monitor")],
    [("cushion", "cushion"), ("pillow", "cushion"), ("candlestick", "decor"), ("vase", "decor"), ("flower pot", "decor"), ("book", "decor")],
    [("box", "decor"), ("speaker", "decor"), ("laptop", "decor"), ("bottle", "decor"), ("basket", "decor"), ("picture frame", "decor")],
    [("trunk", "storage"), ("suitcase", "storage"), ("bag", "decor"), ("sculpture", "decor"), ("sign", "decor"), ("computer", "decor")],
    [("furniture leg", "part"), ("cable", "cable")],
]
PHRASES = sorted(((p, c) for g in GROUPS for p, c in g), key=lambda pc: -len(pc[0]))  # longest phrase first
LABELS = {
    "sofa": ("ソファ", "Sofa"), "armchair": ("アームチェア", "Armchair"), "chair": ("椅子", "Chair"), "stool": ("スツール", "Stool"),
    "bench": ("ベンチ", "Bench"), "table": ("テーブル", "Table"), "desk": ("デスク", "Desk"), "nightstand": ("ナイトテーブル", "Nightstand"),
    "bed": ("ベッド", "Bed"), "bedsofa": ("ベッドとソファ", "Bed and sofa"), "cabinet": ("収納棚", "Cabinet"), "shelf": ("棚", "Shelf"), "lamp": ("ランプ", "Lamp"),
    "plant": ("観葉植物", "Plant"), "rug": ("ラグ", "Rug"), "tv": ("テレビ", "TV"), "monitor": ("モニター", "Monitor"),
    "cushion": ("クッション", "Cushion"), "storage": ("収納ボックス", "Storage trunk"), "decor": ("小物", "Decor"), "part": ("部品", "Part"),
}  # fmt: skip
LEGGED = {"chair", "armchair", "stool", "table", "desk", "bench"}  # leg zone is filled (postprocess.hull_lower)
NO_CARRIER = {"rug"}  # a rug does not "carry" the table on it: removing the rug keeps the table

CONFIG = {
    "max_side": 1280,
    "groups": [[p for p, _ in g] for g in GROUPS],
    # what must not appear in a repainted region: furniture, plus things diffusion models like to add
    "check_groups": [*[[p for p, _ in g] for g in GROUPS[:4]], ["box", "bag", "animal", "appliance"]],
    "box_threshold": 0.27,
    "text_threshold": 0.25,
    "box_max_area_frac": 0.65,
    "box_nms_iou": 0.6,
    "dup_iou": 0.6,
    "part_containment": 0.7,
    "min_area_frac": 0.004,
    "attach_area_frac": 0.006,
    "max_objects": 8,
    "dilate_px": 9,
    "small_grow_px": 3,
    "small_close_px": 12,
    "intrude_px": 3,
    "feather_px": 4,
    "shadow": {"reach_frac": 0.3, "lower_frac": 0.35, "darker_ratio": 0.86, "max_chroma_delta": 14.0, "max_area_frac": 0.6},
    "polygon_epsilon": 1.2,
    # SDXL pass: only for regions LaMa cannot fill convincingly (large ones)
    "diffusion": {
        "min_area_frac": 0.03,
        "grow_px": 14,
        "close_px": 18,
        "feather_px": 12,
        # (strength, seed). Strength must stay below 1: at exactly 1 this pipeline starts from pure
        # noise and the whole frame comes out ~40 grey levels darker than the photo (measured).
        "candidates": [[0.99, 33], [0.99, 5], [0.99, 11], [0.99, 2]],
        "steps": 30,
        "guidance": 8.0,
        "check_threshold": 0.3,
        "cleanup_rounds": 2,
        "cleanup_dilate_px": 10,
        "prompt": "empty unfurnished room, bare walls, bare floor, vacant apartment, real estate photo",
        "negative": "furniture, sofa, chair, table, desk, bed, lamp, plant, shelf, cabinet, television, rug, objects, clutter, animal, people, text, watermark, blurry",
    },
}


def list_samples() -> list[Sample]:
    return [
        Sample(
            id=s["id"],
            title=s["title"],
            source=s["source"],
            inputs=[DATA_RAW / "empty-room" / s["file"]],
            # per-sample curation (`exclude`: objects judged too poor to publish) is part of the cache key
            config=CONFIG | {"curation": s.get("curation", {}), "overrides": s.get("config", {})},
            asset_license=s.get("assetLicense", "CC0 1.0"),
        )
        for s in json.loads((HERE / "samples.json").read_text())
    ]


def category_for(text: str) -> str:
    """Map the detector's matched text (may be several words/phrases) to a category key."""
    t = text.lower()
    for phrase, cat in PHRASES:
        if phrase in t:
            return cat
    return "decor"


def _detect_and_segment(image: Image.Image, cfg: dict, work: Path):
    """Detector + SAM, cached on disk so mask/inpainting tuning does not redo them."""
    key = hashlib.sha256(
        image.tobytes()
        + json.dumps([cfg[k] for k in ("groups", "box_threshold", "text_threshold", "box_max_area_frac", "box_nms_iou")]).encode()
        + (adapter.DETECTOR["revision"] + adapter.SAM["revision"]).encode()
    ).hexdigest()[:20]
    cache = work / f"detseg-{key}.npz"
    if cache.is_file():
        z = np.load(cache, allow_pickle=False)
        return z["boxes"], z["scores"], [str(t) for t in z["texts"]], z["masks"], z["ious"]
    det = adapter.Detector()
    boxes, scores, texts = det.detect(image, cfg["groups"], box_threshold=cfg["box_threshold"], text_threshold=cfg["text_threshold"])
    det.close()
    keep = pp.filter_boxes(boxes, scores, image.size, max_area_frac=cfg["box_max_area_frac"], nms_iou=cfg["box_nms_iou"])
    boxes, scores, texts = boxes[keep], scores[keep], [texts[i] for i in keep]
    seg = adapter.Segmenter()
    masks, ious = seg.segment(image, boxes)
    seg.close()
    np.savez_compressed(cache, boxes=boxes, scores=scores, texts=np.array(texts), masks=masks, ious=ious)
    return boxes, scores, texts, masks, ious


def _find_objects(rgb: np.ndarray, image: Image.Image, cfg: dict, work: Path, debug: Path):
    """Detection → masks → objects. Returns (ids, categories, masks, boxes, scores, not_published)."""
    cur = cfg["curation"]
    boxes, scores, texts, masks3, ious3 = _detect_and_segment(image, cfg, work)
    raw = [masks3[k][pp.pick_mask(masks3[k], ious3[k], boxes[k])] for k in range(len(boxes))]
    cleaned = np.stack([pp.clean_mask(m) for m in raw]) if raw else np.zeros((0, *rgb.shape[:2]), bool)
    kept, objs = pp.resolve_objects(
        cleaned, scores, dup_iou=cfg["dup_iou"], part_containment=cfg["part_containment"], min_area_frac=cfg["min_area_frac"] / 8
    )
    cats = [category_for(texts[i]) for i in kept]
    boxes, scores = boxes[kept], scores[kept]
    # legs join the object they touch; cables are set aside and attached at the very end
    is_cable = np.array([c == "cable" for c in cats], bool)
    cables = objs[is_cable]
    is_part = np.array([c in ("part", "cable") for c in cats], bool)
    if is_part.any():
        legs = np.array([c == "part" for c in cats], bool)
        objs_only = pp.attach_parts(objs[~is_part], objs[legs])
        objs, boxes, scores = objs_only, boxes[~is_part], scores[~is_part]
        cats = [c for c in cats if c not in ("part", "cable")]
        kept = [k for k, part in zip(kept, is_part, strict=True) if not part]

    # stable ids (category + running number, left to right) — curation in samples.json refers to them
    xs = [float(np.nonzero(o)[1].mean()) for o in objs]
    ids = [""] * len(kept)
    seen: dict[str, int] = {}
    for k in sorted(range(len(kept)), key=lambda k: xs[k]):
        seen[cats[k]] = seen.get(cats[k], 0) + 1
        ids[k] = f"{cats[k]}-{seen[cats[k]]}"
    visualize.detections(rgb, boxes, objs, ids, debug)
    relabel = cur.get("relabel", {})  # hand-corrected categories (recorded as labelCorrected)
    cats = [relabel.get(i, c) for i, c in zip(ids, cats, strict=True)]

    alive = [True] * len(ids)
    core = objs.copy()  # each object on its own, before small items and cables are merged in
    objs = objs.copy()

    def merge(child: int, parent: int) -> None:
        taken = np.delete(objs, [child, parent], axis=0).any(0)
        objs[parent] |= objs[child] | (pp.dilate(pp.bridge_down(objs[child], objs[parent]), 3) & ~taken)
        alive[child] = False

    # things standing on furniture: small ones (and anything curated) become part of their carrier
    gaps = [0.8 if c == "decor" else 0.0 for c in cats]
    carrier = {y: x for x, y in pp.support_pairs(objs, gap_frac=gaps) if cats[x] not in NO_CARRIER}
    for child_id, parent_id in cur.get("attach", {}).items():
        if child_id in ids and parent_id in ids:
            carrier[ids.index(child_id)] = ids.index(parent_id)
    small = cfg["attach_area_frac"] * objs[0].size if len(objs) else 0
    excluded = set(cur.get("exclude", []))

    def root(k: int) -> int:
        while not alive[k]:
            k = carrier[k]
        return k

    for k in sorted(carrier, key=lambda k: objs[k].sum()):
        if cats[k] in ("decor", "cushion") or objs[k].sum() < small or ids[k] in excluded or ids[k] in cur.get("attach", {}):
            merge(k, root(carrier[k]))
    not_published = []
    for k in range(len(ids)):
        if alive[k] and (cats[k] == "decor" or ids[k] in excluded or objs[k].sum() < cfg["min_area_frac"] * objs[k].size):
            alive[k] = False
            not_published.append(ids[k])
    order = sorted((k for k in range(len(ids)) if alive[k]), key=lambda k: -scores[k])
    not_published += [ids[k] for k in order[cfg["max_objects"] :]]
    order = sorted(order[: cfg["max_objects"]], key=lambda k: -objs[k].sum())  # drawing order: large first
    final = np.stack([objs[k] for k in order]) if order else np.zeros((0, *rgb.shape[:2]), bool)
    union = final.any(0)
    final = np.stack([pp.fill_holes(o, blocked=union & ~o) for o in final]) if order else final
    for j, k in enumerate(order):
        if cats[k] in LEGGED:
            final[j] = pp.hull_lower(final[j], blocked=np.delete(final, j, axis=0).any(0))
    if order and len(cables):
        final = pp.attach_parts(final, cables)
    out_cats = [cats[k] for k in order]
    corrected = [ids[k] in relabel for k in order]
    left = [k for k in range(len(ids)) if ids[k] in not_published]
    remaining = boxes[left].reshape(-1, 4)
    # pixels of detected things that stay in the photo (unpublished or dropped): never repainted
    remaining_mask = objs[left].any(0) & ~final.any(0) if left else np.zeros(rgb.shape[:2], bool)
    remaining_mask &= ~final.any(0)
    core = core[order] if order else final
    return [ids[k] for k in order], out_cats, corrected, final, core, boxes[order], scores[order], sorted(not_published), remaining, remaining_mask


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def _inpaint_units(
    rgb: np.ndarray,
    unit_masks: list[np.ndarray],
    large: list[bool],
    names: list[str],
    known: list[np.ndarray],
    objs_of: list[np.ndarray],
    cfg: dict,
    work: Path,
    debug: str,
):
    """Fill every mask. Small regions: LaMa. Large regions: LaMa → SDXL inpainting → clean-up.

    For each large mask several diffusion candidates (strength, seed) are generated. A
    diffusion model asked to empty a room likes to put new furniture into it, so the
    detector is run on every candidate; whatever furniture it finds inside the repainted
    region is segmented (SAM) and erased again with LaMa — up to `cleanup_rounds` times. The
    candidate in which the detector finally sees the least furniture is kept
    (postprocess.hallucination_score). Diffusion outputs are cached in the work dir by
    content hash, so re-exports do not regenerate them.

    Returns (full-frame results, info per mask, diffusion worker report).
    """
    dcfg = cfg["diffusion"]
    lama = adapter.Inpainter()
    results = [lama.fill(rgb, m) for m in unit_masks]
    lama.close()
    info: list[dict] = [{"method": "lama"} for _ in unit_masks]
    ddir = work / "diffusion"
    ddir.mkdir(exist_ok=True)
    jobs, cands = [], {}
    fixed = json.dumps([adapter.SDXL["revision"], {k: dcfg[k] for k in ("steps", "guidance", "prompt", "negative")}])
    for k, m in enumerate(unit_masks):
        if not large[k]:
            continue
        # Start from the LaMa fill, not the photo: at strength just below 1 the low frequencies
        # of the start image survive, and a blue blob where the sofa stood invites a new sofa.
        init = Image.fromarray(np.where(m[..., None], results[k], rgb))
        mask = Image.fromarray(m.astype(np.uint8) * 255)
        base = hashlib.sha256(_png_bytes(init) + _png_bytes(mask) + fixed.encode()).hexdigest()[:20]
        cands[k] = []
        for strength, seed in dcfg["candidates"]:
            out = ddir / f"{base}-s{int(strength * 100)}-{seed}.png"
            if not out.is_file():
                init.save(ddir / f"{base}-init.png")
                mask.save(ddir / f"{base}-mask.png")
                jobs.append(
                    {"init": str(ddir / f"{base}-init.png"), "mask": str(ddir / f"{base}-mask.png"), "out": str(out), "strength": strength, "seed": seed}
                )
            cands[k].append((strength, seed, out))
    report: dict = {}
    last = work / "diffusion-last-report.json"
    if jobs:
        report = adapter.diffusion_inpaint(
            jobs, prompt=dcfg["prompt"], negative=dcfg["negative"], steps=dcfg["steps"], guidance=dcfg["guidance"], work=work
        )
        last.write_text(json.dumps(report))
    elif last.is_file():
        report = json.loads(last.read_text()) | {"cached": True}
    if not cands:
        return results, info, report

    det, seg, lama = adapter.Detector(), adapter.Segmenter(), adapter.Inpainter()

    def detect(img: np.ndarray):
        boxes, scores, texts = det.detect(Image.fromarray(img), cfg["check_groups"], box_threshold=0.2, text_threshold=cfg["text_threshold"])
        keep = pp.filter_boxes(boxes, scores, (img.shape[1], img.shape[0]), max_area_frac=cfg["box_max_area_frac"], nms_iou=cfg["box_nms_iou"])
        return boxes[keep], scores[keep], [texts[i] for i in keep]

    # Whatever the detector already reports in the untouched photo and that is not being removed
    # (a radiator, a door, an unpublished object) is "known" and must not count as invented.
    orig_boxes, _, _ = detect(rgb)

    def look(img: np.ndarray, hole: np.ndarray, k: int):
        gone = objs_of[k]
        stays = [b for b in orig_boxes if gone[int(b[1]) : int(np.ceil(b[3])), int(b[0]) : int(np.ceil(b[2]))].mean() < 0.5]
        kn = np.concatenate([known[k].reshape(-1, 4), np.array(stays, np.float32).reshape(-1, 4)])
        boxes, scores, texts = detect(img)
        flagged = pp.flagged_boxes(boxes, scores, hole, known=kn, threshold=dcfg["check_threshold"])
        seen = [f"{t}:{s:.2f}" for b, s, t in zip(boxes, scores, texts, strict=True) if any((b == f).all() for f in flagged)]
        return pp.hallucination_score(boxes, scores, hole, known=kn), flagged, seen

    for k, options in cands.items():
        m = unit_masks[k]
        hole = pp.dilate(m, 6)
        scored = []
        for strength, seed, path in options:
            img = pp.match_colors(np.asarray(Image.open(path).convert("RGB")), rgb, m)
            img = np.where(m[..., None], img, rgb)  # only the region is ever changed
            first, flagged, seen = look(img, hole, k)
            score, rounds, cleaned, log = first, 0, 0, [seen]
            while len(flagged) and rounds < dcfg["cleanup_rounds"]:
                masks3, ious3 = seg.segment(Image.fromarray(img), flagged)
                extra = np.zeros_like(m)
                for j in range(len(flagged)):
                    extra |= pp.dilate(pp.clean_mask(masks3[j][pp.pick_mask(masks3[j], ious3[j], flagged[j])]), dcfg["cleanup_dilate_px"])
                extra &= m
                if not extra.any():
                    break
                img = np.where(extra[..., None], lama.fill(img, extra), img)
                cleaned += int(extra.sum())
                rounds += 1
                score, flagged, seen = look(img, hole, k)
                log.append(seen)
            dev = pp.novel_colour_fraction(img, rgb, m)
            scored.append({"score": score, "first": first, "rounds": rounds, "cleaned": cleaned, "strength": strength, "seed": seed, "img": img, "dev": dev})
        # Among candidates in which the detector sees no furniture (score below the threshold), keep
        # the one that paints the fewest colours not already found around the hole (no invented
        # wainscot or radiator); if none passes, the lowest furniture score.
        passing = [i for i, x in enumerate(scored) if x["score"] < dcfg["check_threshold"]]
        if passing:
            best = min(passing, key=lambda i: (round(scored[i]["dev"], 2), round(scored[i]["score"], 2), i))
        else:
            best = min(range(len(scored)), key=lambda i: (scored[i]["score"], i))
        forced = cfg["curation"].get("candidate", {}).get(names[k])
        if forced is not None:
            best = forced
        c = scored[best]
        results[k] = c["img"]
        info[k] = {
            "method": "sdxl+lama" if c["rounds"] else "sdxl",
            "strength": c["strength"],
            "seed": c["seed"],
            "furnitureScore": round(c["score"], 3),
            "furnitureScoreBeforeCleanup": round(c["first"], 3),
            "cleanupRounds": c["rounds"],
            "cleanupAreaPx": c["cleaned"],
            "novelColourFraction": round(c["dev"], 3),
            "candidateScores": [round(x["score"], 3) for x in scored],
            "candidateNovelColour": [round(x["dev"], 3) for x in scored],
            "chosenByHand": forced is not None,
        }
        captions = [f"{i}: seed={x['seed']} det {x['first']:.2f}>{x['score']:.2f} r{x['rounds']} novel {x['dev']:.2f}" for i, x in enumerate(scored)]
        visualize.candidates([x["img"] for x in scored], captions, best, Path(f"{debug}-cand-{names[k]}.jpg"))
    det.close()
    seg.close()
    lama.close()
    return results, info, report


def run(sample: Sample, out: AssetWriter, ctx: RunContext) -> Result:
    cfg = sample.config | sample.config.get("overrides", {})
    cur = cfg["curation"]
    image = Image.open(sample.inputs[0]).convert("RGB")
    if cur.get("crop"):
        image = image.crop(tuple(cur["crop"]))
    if max(image.size) > cfg["max_side"]:
        image.thumbnail((cfg["max_side"], cfg["max_side"]), Image.LANCZOS)
    w, h = image.size
    rgb = np.asarray(image)
    OUT_DEBUG.mkdir(parents=True, exist_ok=True)

    ids, cats, corrected, objs, core, det_boxes, det_scores, dropped, remaining, remaining_mask = _find_objects(
        rgb, image, cfg, ctx.work_dir, OUT_DEBUG / f"{sample.id}-1-detected.jpg"
    )
    n = len(ids)
    if n == 0:
        raise RuntimeError("no furniture detected")

    union = objs.any(0)
    shadows = np.stack([pp.grow_shadow(rgb, o, (union & ~o) | remaining_mask, **cfg["shadow"]) for o in objs])
    removal = pp.removal_masks(objs, shadows, dilate_px=cfg["dilate_px"], intrude_px=cfg["intrude_px"])
    removal &= ~(remaining_mask & ~pp.dilate(union, cfg["intrude_px"]))[None]
    carries = pp.descendants([(x, y) for x, y in pp.support_pairs(objs) if cats[x] not in NO_CARRIER], n)
    # a removal unit = the object plus everything standing on it
    dcfg = cfg["diffusion"]
    units = [removal[[k, *carries[k]]].any(0) for k in range(n)]
    units.append(removal.any(0))  # last unit: everything
    large = [bool(u.sum() >= dcfg["min_area_frac"] * u.size) for u in units]
    for k in range(n + 1):
        # Close slits and swallow thin leftovers (leg tips, leaf tips) without repainting what stays
        # in the photo. Diffusion needs this more than LaMa, so large regions grow further.
        members = [] if k == n else [j for j in range(n) if j != k and j not in carries[k]]
        own = union if k == n else objs[[k, *carries[k]]].any(0)
        stay = (objs[members].any(0) | remaining_mask) & ~pp.dilate(own, cfg["intrude_px"])
        grow, close = (dcfg["grow_px"], dcfg["close_px"]) if large[k] else (cfg["small_grow_px"], cfg["small_close_px"])
        units[k] = pp.expand_region(units[k], stay, grow_px=grow, close_px=close)
        # in-between pixels belong to the nearest object, so patches of neighbours do not overlap
        units[k] &= pp.closer_to(own, objs[members].any(0) | remaining_mask, slack_px=cfg["intrude_px"])
    # Who is next to whom, and who stands in front of whom. An object's own patch is inpainted
    # with its front neighbours removed too (their pixels are never part of its patch, and what
    # is behind *them* must not be painted with them still in the way); objects with nothing
    # behind them need no patch of their own: the all-removed image is always right for them.
    regions = np.stack(units[:n])
    pairs = pp.neighbour_pairs(regions, objs, margin_px=dcfg["feather_px"] + 2)
    behind = pp.behind_lists(core, pairs, carries)
    fronts = [[j for j in range(n) if k in behind[j] and j not in carries[k]] for k in range(n)]
    need = [k for k in range(n) if behind[k]]
    fills = [units[k] | regions[fronts[k]].any(0) for k in need] + [units[n]]
    gone = [[k, *carries[k], *fronts[k], *[c for f in fronts[k] for c in carries[f]]] for k in need]
    # what legitimately remains in the photo for each fill: unpublished things + all other objects
    known = [np.concatenate([remaining, det_boxes[[j for j in range(n) if j not in g]].reshape(-1, 4)]) for g in gone] + [remaining]
    objs_of = [objs[g].any(0) for g in gone] + [union]  # object pixels removed with each fill
    big = [bool(f.sum() >= dcfg["min_area_frac"] * f.size) for f in fills]
    results, info, report = _inpaint_units(
        rgb, fills, big, [*[ids[k] for k in need], "all"], known, objs_of, cfg, ctx.work_dir, str(OUT_DEBUG / sample.id)
    )
    all_result, all_info = results[-1], info[-1]
    result_of = {k: (results[i], info[i]) for i, k in enumerate(need)}
    feather_of = lambda i: dcfg["feather_px"] if i["method"] != "lama" else cfg["feather_px"]  # noqa: E731
    empty = pp.paste_patch(rgb, *_full_patch(all_result, pp.feather_alpha(units[n], feather_of(all_info))))
    patches, obj_info = [], []
    for k in range(n):
        res, inf = result_of.get(k, (empty, all_info | {"sharedWithEmpty": True}))
        own = objs[[k, *carries[k]]].any(0)
        others = np.delete(objs, [k, *carries[k]], axis=0).any(0) | remaining_mask
        alpha = pp.patch_alpha(units[k], own, others, feather_px=feather_of(inf), intrude_px=cfg["intrude_px"])
        patches.append(pp.extract_patch(res, alpha))
        obj_info.append(inf)
    unit_polys = [pp.mask_to_polygons(u, epsilon=cfg["polygon_epsilon"]) for u in units[:n]]
    methods = [i["method"] for i in obj_info] + [all_info["method"]]
    info = [*obj_info, all_info]

    # ---- export
    out.image("original", "original.webp", image, quality=88)
    out.image("empty", "empty.webp", Image.fromarray(empty), quality=88, description="all selectable objects inpainted together")
    thumb = image.copy()
    thumb.thumbnail((320, 320), Image.LANCZOS)
    out.image("thumbnail", "thumb.webp", thumb, quality=78)
    objects = []
    for k in range(n):
        rgba, (px, py, pw, ph) = patches[k]
        key = f"patch-{ids[k]}"
        out.image(key, f"{key}.webp", Image.fromarray(rgba, "RGBA"), quality=88, alpha_quality=100)
        x0, y0, x1, y1 = (float(v) for v in det_boxes[k])
        objects.append(
            {
                "id": ids[k],
                "category": cats[k],
                "label": dict(zip(("ja", "en"), LABELS[cats[k]], strict=True)),
                "labelCorrected": corrected[k],
                "score": round(float(det_scores[k]), 3),
                "box": [round(x0, 1), round(y0, 1), round(x1 - x0, 1), round(y1 - y0, 1)],
                "area": int(objs[k].sum()),
                "shadowArea": int(shadows[k].sum()),
                "polys": pp.mask_to_polygons(objs[k], epsilon=cfg["polygon_epsilon"]),
                "removalPolys": unit_polys[k],
                "patch": {"asset": key, "x": px, "y": py, "width": pw, "height": ph},
                "inpainting": info[k],
                "carries": [ids[c] for c in carries[k]],
                "neighbors": sorted({ids[b if a == k else a] for a, b in pairs if k in (a, b)}),
                "behind": [ids[j] for j in behind[k]],
            }
        )
    out.json("objects", "objects.json", {"objects": objects, "order": ids})

    visualize.masks(rgb, objs, shadows, np.stack(units[:n]), ids, OUT_DEBUG / f"{sample.id}-2-masks.jpg")
    Image.fromarray(empty).save(OUT_DEBUG / f"{sample.id}-3-all-removed.jpg", quality=92)
    for k in range(n):
        one = pp.compose(rgb, empty, patches, {k, *carries[k]}, list(range(n)), behind, carries)
        Image.fromarray(one).save(OUT_DEBUG / f"{sample.id}-solo-{ids[k]}.jpg", quality=90)
    visualize.subsets(rgb, empty, patches, behind, carries, ids, OUT_DEBUG / f"{sample.id}-4-subsets.jpg")
    print(
        f"  {sample.id}: {n} objects {ids}; not published: {dropped or 'none'}; methods: {methods}; "
        f"shadows: {[int(s.sum()) for s in shadows]}; carries: { {ids[k]: [ids[c] for c in carries[k]] for k in range(n) if carries[k]} }; "
        f"behind: { {ids[k]: [ids[j] for j in behind[k]] for k in range(n) if behind[k]} }; diffusion worker: {report or 'not run'}"
    )
    data = {
        "numObjects": n,
        "notPublished": dropped,
        "composition": "front-aware-v3",
        "emptyInpainting": all_info,
    }
    if report:
        data["diffusionWorker"] = {k: report[k] for k in ("peakAllocatedMb", "peakReservedMb") if k in report}
    return Result(
        data_kind="model-output",
        image_size=(w, h),
        data=data,
        notes={
            "box": "detector box [x, y, width, height] in image pixels",
            "polys": "object mask outline(s): list of flat [x0, y0, x1, y1, ...] in image pixels (tap hit-testing, mask view); things standing on a piece of furniture that are too small to offer separately are part of its mask",
            "removalPolys": "outline(s) of the region repainted when this object is removed: its mask and those of everything it carries + heuristic shadows, dilated (more generously for large regions)",
            "patch": "RGBA WebP placed with its top-left corner at (x, y), drawn source-over at 1:1 scale; RGB = inpainting with this object, everything it carries and the neighbours in front of it removed (objects with an empty `behind` list reuse the pixels of `empty`: inpainting.sharedWithEmpty), A = feathered repaint region",
            "carries": "ids of objects standing on this one (transitive); removing this object removes them too, and its patch already covers them",
            "empty": "same size as original; every selectable object removed in one joint inpainting pass",
            "behind": "ids of neighbouring objects standing behind this one (image-space heuristic); `neighbors` lists all objects whose repaint regions touch this one",
            "composition": "start from original; skip removed objects that are carried by another removed object; for each remaining removed object in `order`: if every object in its `behind` list is removed too, draw `empty` through the patch's alpha ('joint'), else draw the patch ('solo'); solo patches first, then joint ones",
            "inpainting": "method: lama = LaMa only (small regions); sdxl = SDXL inpainting (large regions); sdxl+lama = SDXL, then furniture the detector found in the result was erased again with LaMa (cleanupRounds, cleanupAreaPx). furnitureScore = highest detector confidence for furniture inside the repainted region of the chosen candidate (0 = none seen); novelColourFraction = share of repainted pixels whose colour does not occur around the region in the photo (the candidate selection prefers small values); chosenByHand = candidate picked by a person instead of by lowest score",
            "score": "Grounding DINO box confidence",
            "labelCorrected": "true when the detector's category was corrected by hand (see docs/demos/empty-room.md)",
            "area": "object mask area in pixels; shadowArea = pixels added by the shadow heuristic",
            "diffusionWorker": "peak VRAM (MiB) of the SDXL worker process, which the runner's peakVramMb does not include",
            "generated": "removed regions are generated by inpainting models — an estimate, not a photograph of the empty room",
        },
        license_notes="Source photo as licensed by its author (see source). Inpainted regions are AI-generated estimates.",
    )


def _full_patch(raw: np.ndarray, alpha: np.ndarray):
    return np.dstack([raw, np.round(alpha * 255).astype(np.uint8)]), (0, 0)
