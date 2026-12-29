"""Visual inspection — offline pipeline.

For one product category of the VisA dataset:

  good training photos ──► DINOv2 patch tokens ──► memory bank (every patch of every good product)
  held-out good photos ──► nearest-neighbour distance per patch ──► image scores ──► threshold (mean + 3σ)
  test photos (good + defective) ──► distance map + image score ──► metrics against the dataset's labels/masks

No defective image and no label is used before the metrics step. The browser gets the
scores of every test image, heat maps and photos of a published subset, and does the
thresholding, verdicts and tallies itself.
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path

import ai_features
import ai_scoring as sc
import cv2
import numpy as np
from orimiru_common.export import AssetWriter
from orimiru_common.paths import DATA_RAW, REPO_ROOT
from orimiru_common.pipeline import Result, RunContext, Sample
from PIL import Image, ImageDraw

VERSION = "1"
NEEDS_GPU = True
NEED_FREE_MB = 8000
MODELS = [ai_features.DINO]

HERE = Path(__file__).parent
META = json.loads((HERE / "samples.json").read_text())
ROOT = DATA_RAW / "anomaly-inspect" / "visa" / META["download"]["root"]
SPLIT = ROOT / "split_csv" / "1cls.csv"
OUT_DEBUG = REPO_ROOT / "outputs" / "anomaly-inspect"
SAMPLE_ORDER = ["chewinggum", "pcb4", "capsules", "cashew"]  # clearest result first

FEATURE_CONFIG = {
    "short_side": 672,  # px fed to the backbone on the shorter image side → 48 patches
    "holdout_every": 10,  # every 10th good training photo is kept out of the memory for calibration
}
CONFIG = {
    **FEATURE_CONFIG,
    "top_frac": 0.01,  # image score = mean of the top 1 % patch distances
    "n_sigma": 3.0,  # threshold = mean + 3 σ of held-out good scores
    "shown_good": 12,
    "shown_defect": 12,
    "image_side": 512,
    "thumb_width": 104,
    "pixel_eval_short_side": 256,
    "pixel_eval_sigma": 4.0,
}


def _rows(category: str) -> list[dict]:
    with open(SPLIT, newline="") as f:
        return [r for r in csv.DictReader(f) if r["object"] == category]


def _defect_labels(category: str) -> dict[str, str]:
    with open(ROOT / category / "image_anno.csv", newline="") as f:
        return {r["image"]: r["label"] for r in csv.DictReader(f)}


def list_samples() -> list[Sample]:
    if not SPLIT.is_file():
        return [
            Sample(id=c["id"], title=c["title"], source=_source(c), inputs=[SPLIT], config=CONFIG)
            for c in META["categories"]
        ]
    out = []
    for c in META["categories"]:
        rows = _rows(c["id"])
        inputs = [SPLIT, ROOT / c["id"] / "image_anno.csv"] + [ROOT / r["image"] for r in rows]
        inputs += [ROOT / r["mask"] for r in rows if r["mask"]]
        out.append(
            Sample(
                id=c["id"],
                title=c["title"],
                source=_source(c),
                inputs=inputs,
                config=CONFIG,
                asset_license="CC BY 4.0 (photos: VisA dataset, resized and re-encoded; heat maps, scores and outlines derived by this project)",
            )
        )
    return out


def _source(cat: dict) -> dict:
    return {
        "origin": "public-dataset",
        "description": f"{cat['description']}. {META['name']} — {META['paper']}. Changes: resized, re-encoded as WebP, tiled into contact sheets.",
        "url": META["homepage"],
        "author": META["authors"],
        "license": META["license"],
        "licenseUrl": META["licenseUrl"],
    }


# ---------------------------------------------------------------- GPU stage (cached on disk)


def _compute_maps(category: str, work: Path) -> dict:
    """Distance maps for held-out good and all test images. Cached in data/intermediate/."""
    import torch

    rows = _rows(category)
    train = sorted(r["image"] for r in rows if r["split"] == "train")
    test = sorted((r for r in rows if r["split"] == "test"), key=lambda r: (r["label"] != "normal", r["image"]))
    keep, hold = sc.holdout_split(len(train), FEATURE_CONFIG["holdout_every"])
    key = hashlib.sha256(
        json.dumps([FEATURE_CONFIG, ai_features.DINO["revision"], train, [r["image"] for r in test]]).encode()
    ).hexdigest()[:16]
    cache = work / f"maps-{key}.npz"
    if cache.is_file():
        z = np.load(cache, allow_pickle=False)
        return {k: z[k] for k in z.files} | {"cached": True}

    with Image.open(ROOT / train[0]) as im:
        size = im.size
    gw, gh = ai_features.grid_for(size, FEATURE_CONFIG["short_side"])
    n = gw * gh
    model = ai_features.load_model()
    t0 = time.perf_counter()
    bank = torch.empty((len(keep) * n, model.config.hidden_size), dtype=torch.float16, device="cuda")
    for j, i in enumerate(keep):
        bank[j * n : (j + 1) * n] = ai_features.embed(model, ROOT / train[i], gw, gh)
    t_bank = time.perf_counter() - t0

    def maps_for(paths: list[str], model=model, bank=bank) -> np.ndarray:
        out = np.empty((len(paths), gh, gw), dtype=np.float32)
        for j, p in enumerate(paths):
            q = ai_features.embed(model, ROOT / p, gw, gh)
            out[j] = ai_features.nearest_distance(q, bank).reshape(gh, gw).cpu().numpy()
        return out

    t0 = time.perf_counter()
    hold_maps = maps_for([train[i] for i in hold])
    test_maps = maps_for([r["image"] for r in test])
    t_score = time.perf_counter() - t0
    res = {
        "hold_maps": hold_maps,
        "test_maps": test_maps,
        "grid": np.array([gw, gh]),
        "image_size": np.array(size),
        "bank_rows": np.array(bank.shape[0]),
        "timing": np.array([t_bank, t_score]),
        "peak_vram_mb": np.array(torch.cuda.max_memory_allocated() / 2**20),
    }
    del bank, model, maps_for
    torch.cuda.empty_cache()
    work.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **res)
    return res | {"cached": False}


# ---------------------------------------------------------------- export helpers


def _fit(img: Image.Image, side: int) -> Image.Image:
    out = img.convert("RGB")
    out.thumbnail((side, side), Image.LANCZOS)
    return out


def _sheet(images: list[Image.Image], cols: int, gap: int = 0, bg: tuple[int, int, int] = (10, 12, 16)) -> Image.Image:
    w, h = images[0].size
    rows = -(-len(images) // cols)
    sheet = Image.new("RGB", (cols * w + (cols - 1) * gap, rows * h + (rows - 1) * gap), bg)
    for i, im in enumerate(images):
        sheet.paste(im, ((i % cols) * (w + gap), (i // cols) * (h + gap)))
    return sheet


def _mask_polys(mask_path: Path, out_w: int, out_h: int) -> list[list[float]]:
    """Outer contours of the dataset's defect mask, in published-image pixels (flat x0,y0,x1,y1,…)."""
    m = (np.asarray(Image.open(mask_path).convert("L")) > 0).astype(np.uint8)
    sx, sy = out_w / m.shape[1], out_h / m.shape[0]
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in contours:
        c = cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2).astype(np.float64)
        if len(c) < 3:  # a dot or a line: publish its bounding box so it stays visible
            x, y, w, h = cv2.boundingRect(c.astype(np.int32))
            c = np.array([[x, y], [x + w + 1, y], [x + w + 1, y + h + 1], [x, y + h + 1]], dtype=np.float64)
        polys.append([round(float(v), 1) for p in c for v in ((p[0] + 0.5) * sx, (p[1] + 0.5) * sy)])
    return polys


def heat_rgba(display_map: np.ndarray, threshold: float, w: int, h: int) -> Image.Image:
    """Overlay used in review renders: transparent below 0.6·threshold, yellow → red above (as on the page)."""
    v = sc.resize_bilinear(display_map, h, w) / threshold
    a = np.clip((v - 0.6) / 0.6, 0, 1)
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., 0] = 255
    rgba[..., 1] = np.clip(230 - 230 * (v - 0.6) / 0.8, 0, 230).astype(np.uint8)
    rgba[..., 2] = 30
    rgba[..., 3] = (a * 190).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")


def _overlay(img: Image.Image, display_map: np.ndarray, threshold: float) -> Image.Image:
    return Image.alpha_composite(img.convert("RGBA"), heat_rgba(display_map, threshold, *img.size)).convert("RGB")


# ---------------------------------------------------------------- run


def run(sample: Sample, out: AssetWriter, ctx: RunContext) -> Result:
    cfg = sample.config
    cat = sample.id
    res = _compute_maps(cat, ctx.work_dir)
    rows = _rows(cat)
    train = sorted(r["image"] for r in rows if r["split"] == "train")
    test = sorted((r for r in rows if r["split"] == "test"), key=lambda r: (r["label"] != "normal", r["image"]))
    keep, hold = sc.holdout_split(len(train), cfg["holdout_every"])
    labels = np.array([r["label"] != "normal" for r in test])
    types = _defect_labels(cat)
    gw, gh = (int(v) for v in res["grid"])

    # ---- scores, calibration (good products only), metrics (all test images)
    hold_scores = np.array([sc.image_score(m, cfg["top_frac"]) for m in res["hold_maps"]])
    raw = np.array([sc.image_score(m, cfg["top_frac"]) for m in res["test_maps"]])
    thr_raw = sc.calibrate_threshold(hold_scores, cfg["n_sigma"])
    disp = sc.to_display(raw, thr_raw)
    disp_maps = sc.to_display(res["test_maps"], thr_raw)
    image_auroc = sc.auroc(raw, labels)
    conf = sc.confusion(disp, labels, 50.0)
    oracle_t, oracle_err = sc.best_balanced_threshold(disp, labels)

    iw, ih = (int(v) for v in res["image_size"])
    scale = cfg["pixel_eval_short_side"] / min(iw, ih)
    pw, ph = round(iw * scale), round(ih * scale)
    pmaps = sc.pixel_maps(res["test_maps"], ph, pw, cfg["pixel_eval_sigma"])
    gt = np.zeros((len(test), ph, pw), dtype=bool)
    for i, r in enumerate(test):
        if r["mask"]:
            m = Image.fromarray(((np.asarray(Image.open(ROOT / r["mask"]).convert("L")) > 0) * 255).astype(np.uint8))
            gt[i] = np.asarray(m.resize((pw, ph), Image.BOX)) > 0
    pixel_auroc = sc.auroc(pmaps, gt)
    defect_pixel_frac = float(gt.mean())

    # ---- which test images are published: evenly spread over the score range of each class
    good_idx = np.flatnonzero(~labels)
    bad_idx = np.flatnonzero(labels)
    shown = [int(good_idx[i]) for i in sc.pick_spread(raw[good_idx], cfg["shown_good"])]
    shown += [int(bad_idx[i]) for i in sc.pick_spread(raw[bad_idx], cfg["shown_defect"])]
    shown.sort(key=lambda i: -raw[i])

    items, pub_images = [], []
    for k, i in enumerate(shown):
        r = test[i]
        img = _fit(Image.open(ROOT / r["image"]), cfg["image_side"])
        pub_images.append(img)
        out.image(f"img{k:02d}", f"t{k:02d}.webp", img, quality=76)
        kinds = sc.parse_defect_types(types.get(r["image"], "normal")) if labels[i] else []
        items.append(
            {
                "file": f"img{k:02d}",
                "defect": bool(labels[i]),
                "score": round(float(disp[i]), 2),
                "types": [META["defectTypes"].get(t, {"ja": t, "en": t}) for t in kinds],
                "truth": _mask_polys(ROOT / r["mask"], *img.size) if r["mask"] else [],
                "sourceFile": r["image"],
            }
        )
    pw_img, ph_img = pub_images[0].size
    tw = cfg["thumb_width"]
    th = round(tw * ph_img / pw_img)
    out.image("thumbs", "thumbs.webp", _sheet([im.resize((tw, th), Image.LANCZOS) for im in pub_images], 6), quality=72)
    out.array(
        "heat",
        "heat.u8",
        sc.quantize_maps(disp_maps[shown]),
        description="per published test image, patch-grid anomaly map; value = 2 × display score scale (100 = default threshold)",
    )

    # ---- what the AI saw: six good training photos, evenly spaced through the training list
    pick = [keep[int(p)] for p in np.rint(np.linspace(0, len(keep) - 1, 6)).astype(int)]
    goods = [_fit(Image.open(ROOT / train[i]), 200) for i in pick]
    out.image("good", "good.webp", _sheet(goods, 6, gap=4), quality=74)
    out.image("thumbnail", "thumb.webp", _fit(goods[0], 320), quality=76)
    # card image: the published defect closest to the median defect score, with its heat map
    shown_bad = [k for k, i in enumerate(shown) if labels[i]]
    card_k = shown_bad[len(shown_bad) // 2]
    card = _overlay(pub_images[card_k], disp_maps[shown[card_k]], 50.0)
    out.image("card", "card.webp", _fit(card, 400), quality=78)

    out.json(
        "items",
        "items.json",
        {
            "items": items,
            "all": {"scores": [round(float(v), 2) for v in disp], "defect": [bool(v) for v in labels]},
        },
    )

    # ---- review renders (looked at by a human; not published)
    OUT_DEBUG.mkdir(parents=True, exist_ok=True)
    tiles = []
    for k, i in enumerate(shown):
        t = _overlay(pub_images[k], disp_maps[i], 50.0)
        d = ImageDraw.Draw(t)
        for poly in items[k]["truth"]:
            d.line(poly + poly[:2], fill=(0, 255, 255), width=2)
        verdict = "FLAG" if disp[i] >= 50 else "pass"
        truth = "DEFECT" if labels[i] else "good"
        okay = (disp[i] >= 50) == labels[i]
        d.rectangle([0, 0, t.width, 26], fill=(0, 0, 0))
        d.text(
            (4, 6),
            f"{disp[i]:.1f} {verdict} | truth {truth} {'OK' if okay else 'WRONG'}",
            fill=(120, 255, 120) if okay else (255, 90, 90),
        )
        tiles.append(t)
    _sheet(tiles, 6, gap=4).save(OUT_DEBUG / f"{cat}-sheet.jpg", quality=85)
    metrics = {
        "category": cat,
        "trainGood": len(train),
        "memoryImages": len(keep),
        "calibrationImages": len(hold),
        "testGood": int((~labels).sum()),
        "testDefect": int(labels.sum()),
        "imageAuroc": round(image_auroc, 4),
        "pixelAuroc": round(pixel_auroc, 4),
        "defectPixelFraction": round(defect_pixel_frac, 5),
        "thresholdRaw": round(thr_raw, 5),
        "atDefaultThreshold": conf,
        "oracleThreshold": round(oracle_t, 2),
        "oracleErrors": oracle_err,
        "grid": [gw, gh],
        "memoryPatches": int(res["bank_rows"]),
        "bankSeconds": round(float(res["timing"][0]), 1),
        "scoreSeconds": round(float(res["timing"][1]), 1),
        "peakVramMb": round(float(res["peak_vram_mb"])),
        "holdoutScoreMeanStd": [round(float(hold_scores.mean()), 5), round(float(hold_scores.std(ddof=1)), 5)],
    }
    (OUT_DEBUG / f"{cat}-metrics.json").write_text(json.dumps(metrics, indent=1))
    print(f"  {cat}: {json.dumps(metrics)}")

    return Result(
        data_kind="model-output",
        image_size=(pw_img, ph_img),
        peak_vram_mb=float(res["peak_vram_mb"]),
        data={
            "trainGood": len(train),
            "memoryImages": len(keep),
            "calibrationImages": len(hold),
            "memoryPatches": int(res["bank_rows"]),
            "testGood": int((~labels).sum()),
            "testDefect": int(labels.sum()),
            "imageAuroc": round(image_auroc, 3),
            "pixelAuroc": round(pixel_auroc, 3),
            "defaultThreshold": 50,
            "grid": [gw, gh],
            "thumb": {"width": tw, "height": th, "columns": 6},
            "attribution": META["attribution"],
        },
        notes={
            "score": "image score = mean of the top 1 % patch distances, divided by the calibrated threshold and multiplied by 50; so 50 is the default threshold. flagged when score >= threshold",
            "threshold": "calibrated on held-out GOOD training photos only: mean + 3 standard deviations of their scores",
            "heat": "uint8 [numPublished, gridH, gridW], row-major, same order as items.json; value / 2 is on the score scale; cell (0,0) is the top-left patch",
            "truth": "defect outlines from the dataset's masks: list of polygons, each flat [x0, y0, x1, y1, ...] in published-image pixels",
            "all": "display scores and labels (true = defective per the dataset) of EVERY test image of the category, published or not",
            "metrics": "imageAuroc over all test images; pixelAuroc over all pixels of all test images at 256 px short side",
            "items": "published subset: per class, evenly spaced by score rank including the lowest and highest; sorted by score, highest first",
        },
        license_notes=META["attribution"],
    )
