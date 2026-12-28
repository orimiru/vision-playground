"""Product Studio — offline pipeline.

photo → alpha matte (BiRefNet, in an isolated env via worker.py) → clean-up → edge colour
decontamination (foreground estimation) → tight crop → WebP with alpha + geometry hints.

The product's own pixels are never repainted: where the matte is opaque the cut-out holds
the photo's pixels, only semi-transparent edge pixels get an estimated foreground colour.
Backgrounds, shadows and layout are rendered live in the browser from these assets.

Set PRODUCT_STUDIO_COMPARE=1 to also run the other candidate models (debug renders only,
`make infer DEMO=product-studio FORCE=1`); the published assets always come from CHOSEN.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import ps_matte as pm
import ps_visualize as viz
from orimiru_common.export import AssetWriter
from orimiru_common.paths import DATA_RAW, REPO_ROOT
from orimiru_common.pipeline import Result, RunContext, Sample
from PIL import Image, ImageOps

VERSION = "1"
NEEDS_GPU = True
NEED_FREE_MB = 6000

HERE = Path(__file__).parent
ALL_MODELS: dict[str, dict] = json.loads((HERE / "models.json").read_text())
CHOSEN = "birefnet-hr"
COMPARE = ["birefnet", "birefnet-hr", "birefnet-hr-matting", "birefnet-hr+vitmatte"]
MODELS = [
    {
        "name": ALL_MODELS[CHOSEN]["name"],
        "role": "alpha matte of the product (background removal)",
        "revision": ALL_MODELS[CHOSEN]["revision"],
        "license": ALL_MODELS[CHOSEN]["license"],
        "url": ALL_MODELS[CHOSEN]["url"],
    }
]
CONFIG = {
    "model": CHOSEN,
    "work_side": 2048,  # matting runs on the photo downscaled to this long side
    "original_side": 1200,  # published "before" photo
    "cutout_side": 1200,  # published cut-out, long side (never upscaled)
    "choke_sigma": 1.2,  # px at work resolution; see ps_matte.choke
    "pad": 6,  # transparent margin around the tight bbox, px at work resolution
    "contact_bands": 48,
    "webp_quality": 86,
    "webp_alpha_quality": 92,
}
OUT_DEBUG = REPO_ROOT / "outputs" / "product-studio"


def list_samples() -> list[Sample]:
    return [
        Sample(
            id=s["id"],
            title=s["title"],
            source=s["source"],
            inputs=[DATA_RAW / "product-studio" / s["file"]],
            config=CONFIG | ({"crop": s["crop"]} if s.get("crop") else {}),
            asset_license=s["assetLicense"],
        )
        for s in json.loads((HERE / "samples.json").read_text())
    ]


SAMPLE_ORDER = [s["id"] for s in json.loads((HERE / "samples.json").read_text())]


def _worker(image: Path, models: list[str], out_dir: Path) -> dict:
    """Run worker.py in this folder's own environment; it inherits the GPU pinning."""
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    stats = out_dir / "stats.json"
    cmd = ["uv", "run", "--frozen", "--project", str(HERE), "python", str(HERE / "worker.py")]
    cmd += ["--image", str(image), "--models", ",".join(models), "--out-dir", str(out_dir), "--stats", str(stats)]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"matting worker failed ({r.returncode}):\n{r.stderr[-3000:]}")
    return json.loads(stats.read_text())


def load_photo(path: Path, *, crop: list[float] | None, side: int) -> Image.Image:
    """EXIF-upright RGB photo, optionally cropped ([x0, y0, x1, y1] as fractions), long side ≤ side."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if crop:
        w, h = img.size
        img = img.crop((round(crop[0] * w), round(crop[1] * h), round(crop[2] * w), round(crop[3] * h)))
    if max(img.size) > side:
        img.thumbnail((side, side), Image.LANCZOS)
    return img


def cut_out(image: np.ndarray, raw_alpha: np.ndarray, cfg: dict) -> dict:
    """Matte → published cut-out. Pure (no model); see ps_matte for each step."""
    h, w = raw_alpha.shape
    alpha = pm.clean_alpha(pm.choke(raw_alpha, cfg["choke_sigma"]))
    bbox = pm.alpha_bbox(alpha)
    if bbox is None:
        raise RuntimeError("matte is empty — no product found")
    fg = pm.decontaminate(image, alpha)
    x, y, bw, bh = pm.pad_bbox(bbox, cfg["pad"], w, h)
    fg_c, a_c = fg[y : y + bh, x : x + bw], alpha[y : y + bh, x : x + bw]
    scale = min(1.0, cfg["cutout_side"] / max(bw, bh))
    size = (max(1, round(bw * scale)), max(1, round(bh * scale)))
    if scale < 1:
        fg_c, a_c = pm.resize_rgba(fg_c, a_c, size)
    line = pm.contact_line(a_c, cfg["contact_bands"])
    return {
        "alpha_full": alpha,
        "fg_full": fg,
        "fg": fg_c,
        "alpha": a_c,
        "bbox_work": (x, y, bw, bh),
        "size": size,
        "contact": line,
        "footprint": pm.footprint(line),
        "hull": pm.convex_hull(a_c),
    }


def to_rgba(fg: np.ndarray, alpha: np.ndarray) -> Image.Image:
    rgba = np.dstack([fg, alpha])
    return Image.fromarray((rgba * 255 + 0.5).astype(np.uint8), "RGBA")


def run(sample: Sample, out: AssetWriter, ctx: RunContext) -> Result:
    cfg = sample.config
    photo = load_photo(sample.inputs[0], crop=cfg.get("crop"), side=cfg["work_side"])
    w, h = photo.size
    work_png = ctx.work_dir / "work.png"
    photo.save(work_png)

    compare = os.environ.get("PRODUCT_STUDIO_COMPARE") == "1"
    keys = COMPARE if compare else [cfg["model"]]
    t0 = time.perf_counter()
    stats = _worker(work_png, keys, ctx.work_dir)
    worker_sec = round(time.perf_counter() - t0, 2)

    image = np.asarray(photo, np.float32) / 255
    results = {}
    for k in keys:
        raw = np.asarray(Image.open(ctx.work_dir / f"alpha-{k}.png"), np.float32) / 255
        results[k] = cut_out(image, raw, cfg)
        viz.review_sheet(image, raw, results[k], OUT_DEBUG / f"{sample.id}-{k}.jpg")
    res = results[cfg["model"]]
    if compare:
        viz.compare_sheet(image, results, OUT_DEBUG / f"{sample.id}-compare.jpg")
        (OUT_DEBUG / f"{sample.id}-compare-stats.json").write_text(json.dumps(stats, indent=1))

    # published "before" photo and its scale relative to the working resolution
    orig = photo.copy()
    if max(orig.size) > cfg["original_side"]:
        orig.thumbnail((cfg["original_side"], cfg["original_side"]), Image.LANCZOS)
    ow, oh = orig.size
    k_orig = ow / w
    bx, by, bw, bh = res["bbox_work"]
    cw, chh = res["size"]

    out.image("original", "original.webp", orig, quality=80, description="the photo as taken (before)")
    cut = to_rgba(res["fg"], res["alpha"])
    out.image(
        "cutout",
        "cutout.webp",
        cut,
        quality=cfg["webp_quality"],
        alpha_quality=cfg["webp_alpha_quality"],
        description="product cut-out, straight (non-premultiplied) alpha, cropped to bbox",
    )
    thumb = orig.copy()
    thumb.thumbnail((320, 320), Image.LANCZOS)
    out.image("thumbnail", "thumb.webp", thumb, quality=78)

    # size comparison for the docs: the same cut-out as PNG and lossless WebP (not published)
    cut.save(ctx.work_dir / "cutout.png", optimize=True)
    cut.save(ctx.work_dir / "cutout-lossless.webp", "WEBP", lossless=True, method=6)
    sizes = {
        "webpLossy": (out.out_dir / "cutout.webp").stat().st_size,
        "png": (ctx.work_dir / "cutout.png").stat().st_size,
        "webpLossless": (ctx.work_dir / "cutout-lossless.webp").stat().st_size,
    }
    viz.published_check(out.out_dir / "cutout.webp", res, OUT_DEBUG / f"{sample.id}-published.jpg")

    mstat = stats["models"][cfg["model"]]
    semi = float(((res["alpha"] > 0.02) & (res["alpha"] < 0.985)).mean())
    print(
        f"  {sample.id}: {w}x{h} → cut-out {cw}x{chh}, semi-transparent {semi:.1%}, "
        f"worker {worker_sec}s (infer {mstat['inferSec']}s, peak {mstat['peakVramMb']} MiB), sizes {sizes}"
    )
    (OUT_DEBUG / f"{sample.id}-stats.json").write_text(
        json.dumps({"worker": stats, "workerSec": worker_sec, "sizes": sizes, "cutout": [cw, chh]}, indent=1)
    )
    return Result(
        data_kind="model-output",
        image_size=(ow, oh),
        data={
            "cutout": {"width": cw, "height": chh},
            "bbox": [round(v * k_orig, 2) for v in (bx, by, bw, bh)],
            "contact": res["contact"],
            "footprint": list(res["footprint"]) if res["footprint"] else None,
            "hull": res["hull"],
            "worker": {
                "peakVramMb": mstat["peakVramMb"],
                "inferSec": mstat["inferSec"],
                "totalSec": mstat["totalSec"],
                "inputSize": [w, h],
            },
        },
        notes={
            "imageSize": "conventions.imageWidth/Height are the size of original.webp",
            "cutout": "cutout.webp is RGBA with straight (non-premultiplied) alpha, cropped to the product's bbox plus a small transparent margin; data.cutout is its pixel size",
            "bbox": "[x, y, width, height] of the cut-out rectangle in original.webp pixels (the cut-out may have a different resolution than the photo)",
            "contact": "per vertical band (left to right, equal widths): lowest opaque point as a fraction of the cut-out height (1 = bottom edge), null where the band is empty",
            "footprint": "[left, right] as fractions of the cut-out width: the bands that touch the ground (lowest point within 3.5 % of the height of the overall lowest point)",
            "hull": "convex hull of the product, [[x, y], ...] as fractions of the cut-out width/height",
            "colour": "opaque pixels are the photo's own pixels; only semi-transparent edge pixels carry an estimated foreground colour (Blur Fusion foreground estimation)",
            "worker": "matting ran in a child process (isolated env): its torch peak VRAM, inference and total (load + inference) seconds, and the input size in pixels",
        },
        license_notes="Cut-out derived from the source photo by background removal only; no generative editing.",
    )
