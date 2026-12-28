"""measure-anything — offline pipeline. Contract: orimiru_common/pipeline.py.

Mode A ("planar"): rendered photo of a plane with a printed ArUco reference sheet ->
chessboard calibration -> undistortion -> marker detection -> homography image -> mm.
Mode B ("rgbd"): TUM RGB-D frame (measured sensor depth) -> millimetre depth map,
intrinsics, preview and point cloud. No learned model is involved in either mode.

Inputs: generate_synthetic.py (Mode A) and fetch_data.py (Mode B) write data/raw/.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from functools import cache
from pathlib import Path

import cv2
import ma_geometry as g
import ma_planar as planar
import ma_rgbd as rgbd
import ma_scenes as scenes
import ma_tum as fetch_data
import numpy as np
from orimiru_common.export import AssetWriter
from orimiru_common.paths import DATA_RAW, REPO_ROOT
from orimiru_common.pipeline import Result, RunContext, Sample
from PIL import Image

VERSION = "1"
NEEDS_GPU = False
MODELS: list[dict] = []
SAMPLE_ORDER = ["planar-desk", "rgbd-cabinet", "planar-floor", "rgbd-office"]

RAW = DATA_RAW / "measure-anything"
SYN = RAW / "synthetic"
DEBUG_DIR = REPO_ROOT / "outputs" / "measure-anything"
PUBLISH_WIDTH = 1280  # Mode A photos are rendered at 1600 px and published at 1280 px
MAX_MM_PER_PX = 10.0  # Mode A: beyond this ground resolution a tap is too coarse to trust
POINT_STRIDE = 3

TUM_SOURCE = {
    "origin": "public-dataset",
    "url": "https://cvg.cit.tum.de/data/datasets/rgbd-dataset",
    "author": "J. Sturm, N. Engelhard, F. Endres, W. Burgard, D. Cremers (TUM Computer Vision Group)",
    "license": "CC BY 4.0",
    "licenseUrl": "https://creativecommons.org/licenses/by/4.0/",
}
SYN_SOURCE = {
    "origin": "synthetic",
    "license": "CC BY 4.0",
    "licenseUrl": "https://creativecommons.org/licenses/by/4.0/",
    "author": "Orimiru (procedurally rendered, pipelines/measure-anything/render.py)",
}


def _calibration_inputs() -> list[Path]:
    return sorted((SYN / "calibration").glob("view_*.png")) or [SYN / "calibration" / "view_00.png"]


def list_samples() -> list[Sample]:
    def planar_sample(sid: str, scene: str, ja: str, en: str, desc: str) -> Sample:
        return Sample(
            sid,
            {"ja": ja, "en": en},
            SYN_SOURCE | {"description": desc},
            inputs=[SYN / scene / "photo.png", SYN / scene / "scene.json", *_calibration_inputs()],
            config={"mode": "planar", "scene": scene, "publishWidth": PUBLISH_WIDTH, "maxMmPerPx": MAX_MM_PER_PX},
        )

    def rgbd_sample(sid: str, frame: str, ja: str, en: str, desc: str) -> Sample:
        seq, rgb_ts = fetch_data.FRAMES[frame]
        try:
            rgb, depth, _, _ = fetch_data.frame_paths(frame)
            inputs = [rgb, depth]
        except OSError:  # not fetched yet -> the runner reports the sample as blocked
            inputs = [fetch_data.ROOT / seq / "rgb" / f"{rgb_ts}.png"]
        return Sample(
            sid,
            {"ja": ja, "en": en},
            TUM_SOURCE | {"description": desc},
            inputs=inputs,
            config={"mode": "rgbd", "frame": frame, "sequence": seq, "rgbTimestamp": rgb_ts, "stride": POINT_STRIDE},
        )

    return [
        planar_sample(
            "planar-desk",
            "desk",
            "机の上（基準マーカー）",
            "Desk with reference markers",
            (
                "Rendered (synthetic) photo of a desk with a printed ArUco reference sheet and flat "
                "objects of known size; exact ground truth."
            ),
        ),
        rgbd_sample(
            "rgbd-cabinet",
            "cabinet",
            "キャビネット（深度センサー）",
            "Cabinet (depth sensor)",
            "TUM RGB-D benchmark, sequence freiburg3_cabinet, one RGB frame with its measured depth frame.",
        ),
        planar_sample(
            "planar-floor",
            "floor",
            "床の上（基準マーカー）",
            "Floor with reference markers",
            (
                "Rendered (synthetic) oblique photo of a tiled floor with a printed ArUco reference sheet"
                " and flat objects of known size; exact ground truth."
            ),
        ),
        rgbd_sample(
            "rgbd-office",
            "office-desk",
            "オフィスの机（深度センサー）",
            "Office desk (depth sensor)",
            (
                "TUM RGB-D benchmark, sequence freiburg3_long_office_household, one RGB frame with its "
                "measured depth frame."
            ),
        ),
    ]


def _thumb(rgb: np.ndarray) -> Image.Image:
    im = Image.fromarray(rgb)
    im.thumbnail((320, 320), Image.LANCZOS)
    return im


def _round(a, nd: int = 2) -> list:
    return np.round(np.asarray(a, dtype=np.float64), nd).tolist()


# --------------------------------------------------------------------------- Mode A


@cache
def _calibration() -> dict:
    return planar.calibrate(_calibration_inputs(), scenes.CHESS_COLS, scenes.CHESS_ROWS, scenes.CHESS_SQUARE)


def _run_planar(sample: Sample, out: AssetWriter) -> Result:
    scene = sample.config["scene"]
    gt = json.loads((SYN / scene / "scene.json").read_text())
    photo = cv2.imread(str(SYN / scene / "photo.png"))
    cal = _calibration()
    s = planar.solve_planar(photo, gt, cal, sample.config["publishWidth"], sample.config["maxMmPerPx"])
    rgb = cv2.cvtColor(s["published"], cv2.COLOR_BGR2RGB)
    out.image("image", "image.webp", Image.fromarray(rgb), quality=86, description="Undistorted photo (published size)")
    out.image(
        "topView",
        "top.webp",
        Image.fromarray(cv2.cvtColor(s["top"], cv2.COLOR_BGR2RGB)),
        quality=72,
        description="Rectified top view of the reference plane (uniform mm scale)",
    )
    out.image("thumbnail", "thumb.webp", _thumb(rgb), quality=75)

    dbg = s["published"].copy()
    cv2.polylines(dbg, [np.rint(s["polygon"] - 0.5).astype(np.int32)], True, (0, 255, 255), 2, cv2.LINE_AA)
    for c in s["markers"].values():
        cv2.polylines(dbg, [np.rint(c - 0.5).astype(np.int32)], True, (0, 255, 0), 2, cv2.LINE_AA)
    for r in s["references"]:
        pts = np.rint(np.array(r["points"]) - 0.5).astype(np.int32)
        cv2.polylines(dbg, [pts], r["kind"] == "area", (255, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(
            dbg,
            f"{r['id']} {r['errorPct']:+.2f}%",
            tuple(int(v) for v in pts[0]),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(DEBUG_DIR / f"debug_{sample.id}.jpg"), dbg)
    cv2.imwrite(str(DEBUG_DIR / f"debug_{sample.id}_top.jpg"), s["top"])

    data = {
        "mode": "planar",
        "unit": "mm",
        "homography": [float(f"{v:.12g}") for v in s["h"].ravel()],
        "planePolygon": _round(s["polygon"], 1),
        "resolutionLimitMmPerPx": sample.config["maxMmPerPx"],
        "marker": {
            "dictionary": gt["aruco"]["dictionary"],
            "sizeMm": s["markerSizeMm"],
            "detected": [{"id": i, "corners": _round(c)} for i, c in s["markers"].items()],
        },
        "calibration": {
            "method": "chessboard (Zhang), OpenCV calibrateCamera",
            "views": cal["views"],
            "rmsPx": round(cal["rms"], 4),
        },
        "distortion": "removed",
        "topView": {
            k: (round(v, 6) if isinstance(v, float) else _round(v, 3) if isinstance(v, list) else v)
            for k, v in s["topView"].items()
        },
        "references": s["references"],
    }
    return Result(
        data_kind="classical-cv",
        inference_mode="precomputed",
        data=data,
        image_size=s["size"],
        notes={
            "scene": "Rendered (synthetic) photo with exact ground truth; not a real photograph.",
            "coordinates": (
                "Continuous image coordinates: origin top-left corner, x right, y down, pixel centres at +0.5."
            ),
            "homography": (
                "data.homography is 3x3 row-major; [X, Y, W] = H·[x, y, 1], plane point = (X/W, Y/W) in "
                "millimetres on the reference plane (origin: top-left corner of the reference sheet, x "
                "along its top edge, y along its left edge)."
            ),
            "distortion": (
                "Lens distortion was estimated from chessboard photos and removed; image.webp is the "
                "undistorted photo, so no coefficients are needed in the browser."
            ),
            "planePolygon": (
                "Image polygon inside which taps are accepted: on the reference plane (bounded planes: "
                "outline from the scene definition, not detected), inside the photographed area, and "
                "where one pixel covers at most data.resolutionLimitMmPerPx on the plane."
            ),
            "references": (
                "data.references[].points are the exact image positions of known corners (from the "
                "scene's ground truth); trueValue/measuredValue are mm or mm² (kind 'area'); "
                "measuredValue uses the detected homography at those exact positions."
            ),
            "topView": "top.webp pixel (u, v) continuous = (plane_mm - originMm) * pxPerMm.",
        },
        license_notes=(
            "Synthetic scene rendered by this project; ArUco markers are generated with OpenCV (DICT_4X4_50)."
        ),
    )


# --------------------------------------------------------------------------- Mode B


def _run_rgbd(sample: Sample, out: AssetWriter) -> Result:
    rgb_path, depth_path, rgb_ts, depth_ts = fetch_data.frame_paths(sample.config["frame"])
    rgb, raw = rgbd.load_frame(rgb_path, depth_path)
    depth = rgbd.depth_to_mm(raw)
    k = g.intrinsics_cv_to_continuous(rgbd.TUM_FR3_INTRINSICS_CV)
    near, far = rgbd.depth_range_mm(depth)
    preview = rgbd.colorize_depth(depth, near, far)
    pts, colors = rgbd.point_cloud(depth, rgb, k, sample.config["stride"])
    h, w = depth.shape

    out.image("image", "image.webp", Image.fromarray(rgb), quality=86, description="Colour frame (original 640x480)")
    out.image(
        "depthPreview",
        "depth.webp",
        Image.fromarray(preview),
        quality=80,
        description="Colour-mapped measured depth; near-black = no measurement",
    )
    out.array(
        "depth",
        "depth.u16",
        depth,
        description=(
            "Measured sensor depth along the optical axis, uint16 millimetres, row-major [height, width],"
            " 0 = no measurement"
        ),
    )
    out.array(
        "points",
        "points.f32",
        pts,
        description="Point cloud positions, float32 metres, camera frame (x right, y down, z forward)",
    )
    out.array("pointColors", "points.rgb", colors, description="Point cloud colours, uint8 RGB, same order as points")
    out.image("thumbnail", "thumb.webp", _thumb(rgb), quality=75)

    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    edges = cv2.Canny(cv2.convertScaleAbs(depth, alpha=255.0 / max(1, far)), 10, 30)
    dbg = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    dbg[depth == 0] //= 3
    dbg[edges > 0] = (0, 255, 0)
    cv2.imwrite(str(DEBUG_DIR / f"debug_{sample.id}.jpg"), np.hstack([dbg, cv2.cvtColor(preview, cv2.COLOR_RGB2BGR)]))

    data = {
        "mode": "rgbd",
        "depthKind": "sensor",
        "sensor": "Structured-light RGB-D camera (PrimeSense technology, as used in the TUM RGB-D benchmark)",
        "intrinsics": asdict(k),
        "depth": {
            "width": w,
            "height": h,
            "unitsPerMetre": 1000,
            "validFraction": round(float((depth > 0).mean()), 4),
            "nearMm": near,
            "farMm": far,
            "colorStops": rgbd.color_stops(),
            "windowRadius": g.DEPTH_WINDOW_RADIUS,
            "minValidFraction": g.DEPTH_MIN_VALID_FRACTION,
        },
        "pointCloud": {"count": int(len(pts)), "stride": sample.config["stride"]},
        "frame": {"sequence": sample.config["sequence"], "rgbTimestamp": rgb_ts, "depthTimestamp": depth_ts},
        "references": [],
    }
    return Result(
        data_kind="sensor-measurement",
        inference_mode="precomputed",
        data=data,
        image_size=(w, h),
        notes={
            "depth": (
                "depth.u16 is MEASURED depth from the dataset's RGB-D sensor (not a neural estimate): "
                "uint16 little-endian millimetres along the optical axis (z), row-major, same size as "
                "image.webp, 0 = no measurement. Converted from the dataset's 16-bit PNG (5000 units per "
                "metre) by rounding to the nearest millimetre; already registered to the colour image by "
                "the dataset."
            ),
            "coordinates": (
                "Continuous image coordinates: origin top-left corner, x right, y down, pixel centres at +0.5."
            ),
            "intrinsics": (
                "data.intrinsics (fx, fy, cx, cy in pixels of image.webp) use the continuous convention: "
                "the dataset's Freiburg 3 calibration (535.4, 539.2, 320.1, 247.6; integer pixel centres)"
                " with 0.5 added to cx, cy. X = (x - cx)·Z/fx, Y = (y - cy)·Z/fy."
            ),
            "camera": "Camera frame: x right, y down, z forward; points.f32 in metres.",
            "depthLookup": (
                "The browser takes the median of valid depths in a (2·windowRadius+1)² window around the "
                "tapped pixel and refuses taps whose own pixel is 0 or whose window has fewer than "
                "minValidFraction valid pixels. Holes are never interpolated."
            ),
            "dataKind": "No learned model: the sensor's depth is only unit-converted and back-projected.",
            "groundTruth": "The dataset provides no object dimensions, so no accuracy figure is shown for this sample.",
        },
        license_notes=(
            "Derived from the TUM RGB-D benchmark (CC BY 4.0): J. Sturm et al., 'A Benchmark for the "
            "Evaluation of RGB-D SLAM Systems', IROS 2012. Changes: colour frame re-encoded as WebP; "
            "depth converted to millimetres; point cloud subsampled."
        ),
    )


def run(sample: Sample, out: AssetWriter, ctx: RunContext) -> Result:
    return _run_planar(sample, out) if sample.config["mode"] == "planar" else _run_rgbd(sample, out)
