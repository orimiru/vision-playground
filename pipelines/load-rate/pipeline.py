"""load-rate — offline pipeline. Contract: orimiru_common/pipeline.py, docs/ADDING_A_DEMO.md.

"How full is it?" Depth cameras above a truck bed / roll cage / pallet -> height map of the
load -> fill rate, compared with the exactly known truth of a simulated scene.

  geometry (no learned model): calibration from an empty capture, height map, fill rate, box size
  AI: SAM 2.1 splits the colour image into regions; one region = one carton a visitor can tap

Inputs are written by generate_scenes.py (scenes) and evaluate.py (error statistics over
random scenes). SAM runs only when its masks are not cached, so the GPU lock is taken only then.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import lr_adapter as adapter
import lr_estimate as est
import lr_geometry as g
import lr_scenes as sc
import lr_segments as seg
import numpy as np
from orimiru_common.export import AssetWriter
from orimiru_common.paths import DATA_INTERMEDIATE, DATA_RAW, REPO_ROOT
from orimiru_common.pipeline import Result, RunContext, Sample
from PIL import Image

VERSION = "1"
MODELS = [adapter.SAM]
NEED_FREE_MB = 6000
SAMPLE_ORDER = ["truck-mid", "cage-full", "pallet-low", "truck-low"]

RAW = DATA_RAW / "load-rate"
DEBUG_DIR = REPO_ROOT / "outputs" / "load-rate"
SAM_CONFIG = {"points_per_side": 40, "pred_iou_thresh": 0.75, "stability_thresh": 0.88}
SAM_CROP_PAD = 0.06  # the model sees the load space only: its projected box, padded by this share
FLOOR_THRESHOLD = 0.05  # m; default "something is standing here" height for the floor-area fill
PIXEL_HEIGHT_STRIDE = 2  # per-pixel heights of camera A are published at 320 x 240
NO_DATA = 65535

TITLES = {
    "truck-mid": ("トラックの荷台（6割ほど）", "Truck bed, about 60 % full"),
    "cage-full": ("カゴ台車（ほぼ満載）", "Roll cage, nearly full"),
    "pallet-low": ("パレット（3割ほど）", "Pallet, about 30 % full"),
    "truck-low": ("トラックの荷台（3割ほど）", "Truck bed, about 30 % full"),
}
SOURCE = {
    "origin": "synthetic",
    "license": "CC0 1.0",
    "licenseUrl": "https://creativecommons.org/publicdomain/zero/1.0/",
    "author": "Orimiru (own ray caster and depth-sensor model, pipelines/load-rate/lr_render.py; no third-party asset)",
}


def _mask_cache(scene: str) -> Path:
    color = RAW / scene / "color.png"
    tag = hashlib.sha256(
        (color.read_bytes() if color.is_file() else b"")
        + json.dumps([SAM_CONFIG, SAM_CROP_PAD], sort_keys=True).encode()
    ).hexdigest()[:16]
    return DATA_INTERMEDIATE / "load-rate" / scene / f"masks_{tag}.npz"


# The GPU (and its machine-wide lock) is needed only while some scene has no cached masks.
NEEDS_GPU = any(not _mask_cache(s).is_file() for s in sc.SCENES)


def list_samples() -> list[Sample]:
    out = []
    for sid, (kind, seed, fill, style) in sc.SCENES.items():
        d = RAW / sid
        c = sc.CONTAINERS[kind]
        ja, en = TITLES[sid]
        out.append(
            Sample(
                sid,
                {"ja": ja, "en": en},
                SOURCE
                | {
                    "description": (
                        f"Simulated {kind} ({c.length} x {c.width} m, load limit {c.limit} m) loaded with cartons of known "
                        "size, captured by three simulated depth cameras with sensor noise; the true fill rate is known exactly."
                    )
                },
                inputs=[
                    d / "color.png",
                    *[d / f"{p}_{n}.png" for p in ("depth", "empty") for n in "abc"],
                    d / "scene.json",
                    RAW / "evaluation.json",
                ],
                config={
                    "scene": [kind, seed, fill, style],
                    "sam": SAM_CONFIG | {"cropPad": SAM_CROP_PAD},
                    "estimate": est.PARAMS,
                    "segments": seg.PARAMS,
                },
                asset_license="CC0 1.0",
            )
        )
    return out


def _load_space_crop(scene: dict, shape: tuple[int, int]) -> tuple[int, int, int, int]:
    """Pixel box (x0, y0, x1, y1) of the load space in the colour image, from the true camera
    pose of the scene definition (a fixed installation knows where its container is; this only
    decides which part of the picture the segmentation model looks at)."""
    c = scene["container"]
    k = g.Intrinsics(**scene["cameras"][0]["intrinsics"]).scaled(shape[1] / scene["cameras"][0]["intrinsics"]["width"])
    r, t = np.array(scene["truth"]["cameras"][0]["R"]), np.array(scene["truth"]["cameras"][0]["t"])
    corners = np.array(
        [[x, y, z] for x in (0, c["length"]) for y in (0, c["width"]) for z in (0, c["limit"])], dtype=np.float64
    )
    px = g.project(corners @ r.T + t, k)
    pad = SAM_CROP_PAD * max(np.ptp(px[:, 0]), np.ptp(px[:, 1]))
    x0, y0 = np.floor(px.min(0) - pad).astype(int)
    x1, y1 = np.ceil(px.max(0) + pad).astype(int)
    return max(0, x0), max(0, y0), min(shape[1], x1), min(shape[0], y1)


def _masks(scene_id: str, scene: dict, color: np.ndarray) -> np.ndarray:
    """Region proposals for the colour image, [N, H, W] bool, best score first (cached)."""
    cache = _mask_cache(scene_id)
    if cache.is_file():
        return np.unpackbits(np.load(cache)["packed"], axis=-1, count=color.shape[1]).astype(bool)
    x0, y0, x1, y1 = _load_space_crop(scene, color.shape[:2])
    crop = Image.fromarray(color[y0:y1, x0:x1])
    zoom = 1024 / max(crop.size)
    if zoom > 1:
        crop = crop.resize((round(crop.width * zoom), round(crop.height * zoom)), Image.LANCZOS)
    small, scores = adapter.propose_masks(crop, **SAM_CONFIG)
    masks = np.zeros((len(small), *color.shape[:2]), dtype=bool)
    for rank, i in enumerate(np.argsort(-scores)):
        masks[rank, y0:y1, x0:x1] = (
            cv2.resize(small[i].astype(np.uint8), (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST) > 0
        )
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, packed=np.packbits(masks, axis=-1))
    return masks


def _turbo(v: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(
        cv2.applyColorMap((np.clip(v, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB
    )


def _debug(sid: str, color, height, truth, seen, limit, segments, polys, scale) -> None:
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    z = 6
    up = lambda a: cv2.resize(a, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)  # noqa: E731
    diff = np.clip((height - truth) / 0.4, -1, 1)
    dimg = np.full((*diff.shape, 3), 255, np.uint8)
    dimg[..., 1] = dimg[..., 2] = (255 * (1 - np.clip(diff, 0, 1))).astype(np.uint8)
    neg = diff < 0
    dimg[neg, 0] = dimg[neg, 1] = (255 * (1 + diff[neg])).astype(np.uint8)
    dimg[neg, 2] = 255
    sm = np.where(seen[..., None], 255, 60).astype(np.uint8).repeat(3, axis=-1)
    row = np.hstack([up(_turbo(truth / limit)), up(_turbo(height / limit)), up(dimg), up(sm)])
    cv2.imwrite(str(DEBUG_DIR / f"maps_{sid}.png"), cv2.cvtColor(row[::-1].copy(), cv2.COLOR_RGB2BGR))  # y up
    ov = cv2.cvtColor(color, cv2.COLOR_RGB2BGR).copy()
    rng = np.random.default_rng(1)
    for s_, poly in zip(segments, polys, strict=True):
        pts = np.array(poly).reshape(-1, 2).astype(np.int32)
        col = tuple(int(v) for v in rng.integers(80, 255, 3))
        cv2.polylines(ov, [pts], True, col, 2, cv2.LINE_AA)
        txt = f"{s_['est']['l'] * 100:.0f}x{s_['est']['w'] * 100:.0f} h{s_['est']['top'] * 100:.0f}"
        if s_.get("truth"):
            txt += f" ({s_['truth']['l'] * 100:.0f}x{s_['truth']['w'] * 100:.0f} h{s_['truth']['top'] * 100:.0f})"
        cv2.putText(
            ov,
            txt,
            tuple(int(v) for v in pts.mean(0) - (60, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            ov,
            txt,
            tuple(int(v) for v in pts.mean(0) - (60, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(DEBUG_DIR / f"segments_{sid}.jpg"), ov)


def run(sample: Sample, out: AssetWriter, ctx: RunContext) -> Result:
    sid = sample.id
    d = RAW / sid
    scene = json.loads((d / "scene.json").read_text())
    evaluation = json.loads((RAW / "evaluation.json").read_text())
    c = scene["container"]
    length, width, limit, cell = c["length"], c["width"], c["limit"], c["cell"]
    color = cv2.cvtColor(cv2.imread(str(d / "color.png")), cv2.COLOR_BGR2RGB)
    depths = [cv2.imread(str(d / f"depth_{n}.png"), cv2.IMREAD_UNCHANGED) for n in "abc"]
    empties = [cv2.imread(str(d / f"empty_{n}.png"), cv2.IMREAD_UNCHANGED) for n in "abc"]
    ks = [g.Intrinsics(**cam["intrinsics"]) for cam in scene["cameras"]]

    # ---- geometry: calibration, height map, fill rate (ground truth is not read here)
    cals = [est.calibrate(empties[i], ks[i], scene["cameras"][i]["references"], length, width) for i in range(3)]
    mc = est.MEASURE_CAMERAS
    e = est.estimate(
        [depths[i] for i in mc],
        [empties[i] for i in mc],
        [ks[i] for i in mc],
        [cals[i] for i in mc],
        length,
        width,
        limit,
        cell,
    )
    height, seen = e["height"], e["seen"]
    ny, nx = height.shape

    # ---- camera A: per-pixel heights for the picture overlay; regions -> carton tops
    k_a, cal_a = ks[0], cals[0]
    z_a = depths[0].astype(np.float64) / 1000.0
    pts_a = g.to_container(g.backproject(z_a, k_a), cal_a["R"], cal_a["t"])
    valid_a = (z_a > 0) & ~g.flying_pixel_mask(z_a, rel_jump=est.PARAMS["flyingRelJump"])
    inside_a = valid_a & (pts_a[..., 0] > 0) & (pts_a[..., 0] < length) & (pts_a[..., 1] > 0) & (pts_a[..., 1] < width)
    inside_a &= pts_a[..., 2] > -0.15  # not the ground seen under a raised load floor
    empty_a = g.to_container(g.backproject(empties[0] / 1000.0, k_a), cal_a["R"], cal_a["t"])
    wall_a = g.fixture_pixels(z_a, empties[0] / 1000.0, empty_a[..., 2], floor_noise=est.PARAMS["floorNoise"])
    surf = g.surface_height_lookup(pts_a, valid_a & ~wall_a, height, cell)
    h_mm = np.where(np.isfinite(surf), np.clip(np.rint(np.nan_to_num(surf) * 1000), 0, NO_DATA - 1), NO_DATA).astype(
        np.uint16
    )
    h_mm = cv2.medianBlur(h_mm, 5)  # also removes isolated no-data / data specks
    pixel_height = h_mm[::PIXEL_HEIGHT_STRIDE, ::PIXEL_HEIGHT_STRIDE]

    scale = color.shape[1] / k_a.width
    masks_full = _masks(sid, scene, color)
    masks_small = np.stack(
        [
            cv2.resize(m.astype(np.uint8), (k_a.width, k_a.height), interpolation=cv2.INTER_NEAREST) > 0
            for m in masks_full
        ]
    )
    r_ca = cal_a["R"].T  # container -> camera A

    def project_a(p: np.ndarray) -> np.ndarray:
        return g.project((p - cal_a["t"]) @ r_ca.T, k_a)

    flat_a = valid_a & (g.upward_normal(pts_a, valid_a, z_a, radius=3) > 0.5)
    tops = seg.carton_tops(
        masks_small, pts_a, flat_a & inside_a, height, cell, project_a, min_top=est.PARAMS["floorNoise"] * 2
    )
    truth_boxes = scene["truth"]["boxes"]
    segments, polys = [], []
    for t in tops:
        poly = seg.mask_polygon(masks_full[t["mask"]])
        if not poly:
            continue
        tb = seg.match_truth(t, truth_boxes)
        s_: dict = {
            "id": len(segments),
            "polygon": poly,
            "est": {k_: round(t[k_], 4) for k_ in ("cx", "cy", "l", "w", "yaw", "top")},
        }
        if tb:
            s_["truth"] = {"l": tb["l"], "w": tb["w"], "top": tb["z1"]}
        segments.append(s_)
        polys.append(poly)

    # ---- ground truth (used only from here on: comparison and display)
    boxes = sc.boxes_from_json(truth_boxes)
    truth_map = g.true_height_map(boxes, length, width, cell)
    capacity = length * width * limit
    truth_fill = g.boxes_volume(boxes, limit) / capacity
    est_fill = g.volume_fill(height, cell, limit)
    est_floor, truth_floor = g.floor_fill(height, FLOOR_THRESHOLD), g.floor_fill(truth_map, FLOOR_THRESHOLD)
    size_err = [
        max(abs(s_["est"]["l"] - s_["truth"]["l"]), abs(s_["est"]["w"] - s_["truth"]["w"]))
        for s_ in segments
        if "truth" in s_
    ]

    # ---- assets
    img = Image.fromarray(color)
    out.image("image", "image.webp", img, quality=84, description="Colour image of camera A (simulated)")
    th = img.copy()
    th.thumbnail((320, 320), Image.LANCZOS)
    out.image("thumbnail", "thumb.webp", th, quality=75)
    to_mm = lambda a: np.clip(np.rint(a * 1000), 0, NO_DATA - 1).astype(np.uint16)  # noqa: E731
    out.array(
        "height", "height.u16", to_mm(height), description="Estimated height map, mm above the load floor, [ny, nx]"
    )
    out.array("truthHeight", "truth.u16", to_mm(truth_map), description="True height map (cell mean), mm, [ny, nx]")
    out.array(
        "seen",
        "seen.u8",
        seen.astype(np.uint8),
        description="1 where a camera measured the cell, 0 where the height was inferred",
    )
    out.array(
        "pixelHeight",
        "pixel-height.u16",
        pixel_height,
        description=f"For each pixel of camera A (every {PIXEL_HEIGHT_STRIDE}nd): measured height of the stack it shows (height-map value), mm; {NO_DATA} = outside the container or no depth",
    )

    _debug(sid, color, height, truth_map, seen, limit, segments, polys, scale)

    k_pub = k_a.scaled(scale)
    kmat = np.array([[k_pub.fx, 0, k_pub.cx], [0, k_pub.fy, k_pub.cy], [0, 0, 1]])
    proj = kmat @ np.c_[r_ca, -r_ca @ cal_a["t"]]
    summ = evaluation["summary"]
    data = {
        "container": {"kind": c["kind"], "length": length, "width": width, "limit": limit, "cell": cell},
        "grid": {"nx": nx, "ny": ny},
        "floorThreshold": FLOOR_THRESHOLD,
        "projection": [float(f"{v:.9g}") for v in proj.ravel()],
        "pixelHeight": {"width": pixel_height.shape[1], "height": pixel_height.shape[0], "noData": NO_DATA},
        "estimate": {
            "volumeFill": round(est_fill, 4),
            "floorFill": round(est_floor, 4),
            "seenFraction": round(float(seen.mean()), 4),
        },
        "truth": {
            "volumeFill": round(truth_fill, 4),
            "floorFill": round(truth_floor, 4),
            "boxVolume": round(g.boxes_volume(boxes, limit), 4),
            "capacity": round(capacity, 4),
            "boxCount": len(boxes),
            "boxes": [[round(v, 4) for v in (b.cx, b.cy, b.yaw, b.l, b.w, b.z0, b.z1)] for b in boxes],
        },
        "segments": segments,
        "cameras": [
            {
                "name": "ABC"[i],
                "role": "overview" if i not in mc else "measure",
                "position": [round(float(v), 3) for v in cals[i]["t"]],
                "references": cals[i]["references"],
                "floorRmsMm": round(cals[i]["planeRmsMm"], 1),
            }
            for i in range(3)
        ],
        "sensor": {
            "depthWidth": ks[0].width,
            "depthHeight": ks[0].height,
            "axialSigmaA": scene["noise"]["axialSigmaA"],
            "axialSigmaB": scene["noise"]["axialSigmaB"],
            "axialSigmaZ0": scene["noise"]["axialSigmaZ0"],
            "edgeDropProbability": scene["noise"]["edgeDropProbability"],
        },
        "evaluation": {
            "scenes": summ["all"]["scenes"],
            "meanAbsErrorPt": summ["all"]["meanAbsErrorPt"],
            "maxAbsErrorPt": summ["all"]["maxAbsErrorPt"],
            "biasPt": summ["all"]["biasPt"],
        },
    }
    print(
        f"[load-rate/{sid}] volume fill est {est_fill * 100:.1f} % / truth {truth_fill * 100:.1f} % ({(est_fill - truth_fill) * 100:+.2f} pt); "
        f"floor {est_floor * 100:.1f} / {truth_floor * 100:.1f}; seen {seen.mean() * 100:.1f} %; "
        f"{len(masks_full)} masks -> {len(segments)} cartons ({len(size_err)} with truth, "
        f"size error mean {np.mean(size_err) * 100 if size_err else float('nan'):.1f} cm, max {np.max(size_err) * 100 if size_err else float('nan'):.1f} cm)",
        flush=True,
    )
    return Result(
        data_kind="model-output",
        data=data,
        image_size=(color.shape[1], color.shape[0]),
        notes={
            "frame": "container frame: origin at a floor corner, x along the length, y along the width, z up, metres; z = 0 is the load floor",
            "heightMap": "uint16 millimetres, [ny, nx] row-major; cell (j, i) covers x in [i*cell, (i+1)*cell), y in [j*cell, (j+1)*cell)",
            "projection": "3x4 row-major; [u, v, w] = P [x, y, z, 1], pixel = (u/w, v/w) in continuous coordinates of image.webp",
            "segments": "polygon: flat [x0, y0, x1, y1, ...] in pixels of image.webp; est/truth sizes in metres, yaw in radians about z",
            "boxes": "truth.boxes rows: [cx, cy, yaw, l, w, z0, z1], metres/radians",
            "fill": "volumeFill = sum(min(height, limit)) * cell^2 / (length * width * limit); floorFill = share of cells higher than floorThreshold",
            "whatIsAI": "segments[].polygon come from SAM 2.1; every number (heights, fill rates, sizes) is geometry from simulated depth; truth is the scene definition",
        },
        license_notes="Rendered and simulated by this project; released as CC0 1.0.",
    )
