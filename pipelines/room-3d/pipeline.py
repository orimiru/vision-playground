"""Room 3D — offline pipeline. Contract: orimiru_common/pipeline.py, docs/ADDING_A_DEMO.md.

keyframes of a hand-held RGB-D recording (colour photo + measured depth + tracked camera
position, see fetch_data.py) → 3D Gaussian splatting fitted to them [GPU, worker.py train,
this folder's own uv env] → prune, move to a y-up frame with the floor at 0, order by
importance, pack to 17 bytes per Gaussian, camera path, photo strip [CPU] → web assets.
Details, licence readings and measured numbers: docs/demos/room-3d.md.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import r3d_geometry as g
from orimiru_common.export import AssetWriter
from orimiru_common.paths import DATA_RAW, REPO_ROOT
from orimiru_common.pipeline import Result, RunContext, Sample
from PIL import Image

VERSION = "1"
NEEDS_GPU = True
NEED_FREE_MB = 6000
HERE = Path(__file__).resolve().parent
_SPEC = json.loads((HERE / "samples.json").read_text())
MODELS = [
    {
        "name": "gsplat 1.5.3 (3D Gaussian splatting, MCMC densification)",
        "role": "per-scene optimisation: fits 3D Gaussians to the photos and depth; no pretrained weights",
        "revision": "pypi:gsplat==1.5.3",
        "license": "Apache-2.0",
        "url": "https://github.com/nerfstudio-project/gsplat",
    }
]
SAMPLE_ORDER = ["room", "desk", "office"]  # clearest first

RAW = DATA_RAW / "room-3d"
OUT_DEBUG = REPO_ROOT / "outputs" / "room-3d"

TRAIN = {
    "seed": 7,
    "iterations": 20000,
    "maxGaussians": 200000,
    "testEvery": 8,  # every 8th keyframe is never shown to the optimiser
    "maxDepth": 6.0,  # m; the sensor is unreliable beyond
    "initStride": 4,
    "initVoxel": 0.02,
    "initMinObservations": 2,
    "initOpacity": 0.5,
    "lrMeans": 1.6e-4,
    "noiseLr": 5e5,
    "depthWeight": 0.3,
    "regionVoxel": 0.04,  # m
    "regionMinShare": 0.06,  # a voxel belongs to the model when >= 6 % of the photos measured it
    "regionKeepDilate": 1,  # Gaussians may sit up to 1 voxel outside the measured voxels
    "gapFillPx": 12,
    "emptyWeight": 0.5,
    "solidWeight": 0.1,
    "maxScale": 0.12,  # m; larger Gaussians are smears, not surfaces
    "needleRatio": 6.0,  # longest axis > 6x the second one ...
    "needleMinLength": 0.03,  # ... and longer than 3 cm (standard deviation): a spike, not a surface
    "opacityReg": 0.01,
    "scaleReg": 0.01,
}
EXPORT = {"minOpacity": 0.02, "photos": 12, "photoWidth": 480, "startPhoto": 0}  # startPhoto: strip photo the viewer opens on


def list_samples() -> list[Sample]:
    ds = _SPEC["dataset"]
    return [
        Sample(
            id=s["id"],
            title=s["title"],
            source={
                "origin": "public-dataset",
                "description": f"{ds['name']}, sequence {s['sequence'].removeprefix('rgbd_dataset_')}: hand-held RGB-D recording "
                "(colour, measured depth, camera positions tracked by a motion-capture system). "
                "Changes: keyframes selected, lens distortion removed, reconstructed as 3D Gaussians; thumbnails resized.",
                "url": ds["url"],
                "author": ds["author"],
                "license": ds["license"],
                "licenseUrl": ds["licenseUrl"],
            },
            inputs=[RAW / s["id"] / "frames.json"],
            config={
                "train": TRAIN | s.get("train", {}) | {"calibration": _SPEC["calibrations"][s["camera"]]},
                "export": EXPORT | s.get("export", {}),
            },
            asset_license="CC BY 4.0 (derived from the TUM RGB-D benchmark; attribution in source and license.notes)",
        )
        for s in _SPEC["samples"]
    ]


def _worker(*args: str) -> None:
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    cmd = ["uv", "run", "--frozen", "--project", str(HERE), "python", str(HERE / "worker.py"), *args]
    r = subprocess.run(cmd, env=env, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"room-3d worker failed ({r.returncode}):\n{r.stderr[-4000:]}")


def _train_key(sample: Sample) -> str:
    payload = {
        "input": hashlib.sha256(sample.inputs[0].read_bytes()).hexdigest(),
        "config": sample.config["train"],
        "worker": hashlib.sha256((HERE / "worker.py").read_bytes()).hexdigest(),
        "geometry": hashlib.sha256((HERE / "r3d_geometry.py").read_bytes()).hexdigest(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def depth_preview(depth_m: np.ndarray, near: float = 0.4, far: float = 4.5) -> Image.Image:
    """Colour-code a depth image: near = warm, far = cool, no measurement = black."""
    t = np.clip((depth_m - near) / (far - near), 0, 1)
    stops = np.array([[255, 236, 150], [246, 140, 70], [190, 60, 110], [90, 40, 140], [30, 25, 90]], dtype=np.float64)
    x = t * (len(stops) - 1)
    i = np.minimum(x.astype(int), len(stops) - 2)
    rgb = stops[i] + (stops[i + 1] - stops[i]) * (x - i)[..., None]
    rgb[depth_m <= 0] = 0
    return Image.fromarray(rgb.round().astype(np.uint8))


def run(sample: Sample, out: AssetWriter, ctx: RunContext) -> Result:
    work = ctx.work_dir
    work.mkdir(parents=True, exist_ok=True)
    cfg, exp = sample.config["train"], sample.config["export"]
    scene = sample.inputs[0].parent
    index = json.loads(sample.inputs[0].read_text())
    index["frames"] = [index["frames"][i] for i in g.kept_frames(len(index["frames"]), cfg.get("dropFrames"))]

    # 1. GPU stage; its raw output is kept so that export-only changes do not need the GPU.
    key, key_file = _train_key(sample), work / "train.key"
    reused = key_file.exists() and key_file.read_text().strip() == key and (work / "raw.npz").exists()
    if not reused:
        if ctx.device != "cuda":
            raise RuntimeError("the fitting stage needs the GPU (run through `make infer`)")
        key_file.unlink(missing_ok=True)
        cfg_path = work / "train-config.json"
        cfg_path.write_text(json.dumps(cfg))
        _worker("train", "--scene", str(scene), "--out-dir", str(work), "--config", str(cfg_path), "--debug-dir", str(OUT_DEBUG / sample.id))
        key_file.write_text(key + "\n")
    report = json.loads((work / "train.json").read_text())
    raw = np.load(work / "raw.npz")

    # 2. prune, change frame, order, pack
    keep = raw["opacities"] >= exp["minOpacity"]
    means_w = raw["means"][keep].astype(np.float64)
    floor_z = g.floor_height(raw["init_points"][:, 2])
    centre = np.median(means_w, axis=0)
    to_viewer = g.viewer_transform(np.array([centre[0], centre[1], floor_z]))
    means = means_w @ to_viewer[:3, :3].T + to_viewer[:3, 3]
    quats = g.rotate_gaussians(raw["quats"][keep].astype(np.float64), to_viewer[:3, :3])
    order = g.importance_order(raw["opacities"][keep], raw["log_scales"][keep])
    arrays, meta = g.quantize_splats(means[order], raw["log_scales"][keep][order], quats[order], raw["colors"][keep][order], raw["opacities"][keep][order])
    count = int(len(order))
    out.array("positions", "positions.u16", arrays["positions"], description="Gaussian centres, uint16 per axis between data.splats.boundsMin and boundsMax")
    out.array("scales", "scales.u8", arrays["scales"], description="log of the three standard deviations, uint8 between logScaleMin and logScaleMax")
    out.array("rotations", "rotations.u8", arrays["rotations"], description="orientation quaternion (w, x, y, z): value / 127.5 - 1")
    out.array("colors", "colors.u8", arrays["colors"], description="sRGB colour and opacity (r, g, b, a)")

    # 3. cameras (three.js convention) and the photo strip
    n = len(index["frames"])
    train_idx, test_idx = g.split_train_test(n, cfg["testEvery"])
    held = set(test_idx)
    cams = []
    for i, f in enumerate(index["frames"]):
        pos, quat = g.camera_to_viewer(g.pose_matrix(np.asarray(f["position"]), np.asarray(f["quaternion"])), to_viewer)
        cams.append({"p": [round(float(v), 4) for v in pos], "q": [round(float(v), 5) for v in quat], "heldOut": i in held})
    photo_idx = [train_idx[int(round(j))] for j in np.linspace(0, len(train_idx) - 1, exp["photos"])]
    photos = []
    first: Image.Image | None = None
    for slot, i in enumerate(photo_idx):
        img = Image.open(scene / "rgb" / Path(index["frames"][i]["rgb"]).name).convert("RGB")
        first = first or img
        pw = exp["photoWidth"]
        out.image(f"photo{slot:02d}", f"photo-{slot:02d}.webp", img.resize((pw, round(pw * img.height / img.width)), Image.LANCZOS), quality=72)
        photos.append({"asset": f"photo{slot:02d}", "camera": i})
    assert first is not None
    w, h = first.size
    depth0 = np.asarray(Image.open(scene / "depth" / Path(index["frames"][photo_idx[0]]["depth"]).name)).astype(np.float32) / 5000.0
    out.image("depth", "depth.webp", depth_preview(depth0).resize((exp["photoWidth"], round(exp["photoWidth"] * h / w)), Image.NEAREST), quality=80,
              description="Measured depth of the first strip photo, colour-coded (near = warm, far = cool, black = no measurement)")  # fmt: skip
    poster = Image.open(OUT_DEBUG / sample.id / "novel_views.jpg").crop((0, 0, w, h)) if (OUT_DEBUG / sample.id / "novel_views.jpg").is_file() else first
    out.image("thumbnail", "thumb.webp", poster.resize((320, round(320 * h / w)), Image.LANCZOS), quality=80)

    cal = cfg["calibration"]
    cam_positions = np.array([c["p"] for c in cams])
    width_m, depth_m, height_m = g.extent_on_floor(means)
    m = report["metrics"]["heldOut"]
    print(
        f"  {sample.id}: {count} Gaussians ({sum(a.nbytes for a in arrays.values()) / 1e6:.2f} MB), held-out PSNR {m['psnrDb']} dB, "
        f"SSIM {m['ssim']}, depth error {m['depthMedianAbsErrorM'] * 100:.1f} cm; fit {report['timingSec']['train']} s, "
        f"peak VRAM {report['vramMb']['peakReserved']} MB{' [raw output reused]' if reused else ''}"
    )
    return Result(
        data_kind="model-output",
        image_size=(w, h),
        peak_vram_mb=float(report["vramMb"]["peakReserved"]),
        data={
            "version": 1,
            "splats": {"count": count, **meta},
            "camera": {"fovYDeg": round(math.degrees(2 * math.atan(h / 2 / cal["fy"])), 3), "aspect": round(w / h, 5)},
            "cameras": cams,
            "photos": photos,
            "startCamera": photos[exp["startPhoto"]]["camera"],
            "capture": {
                "sequenceFrames": index["sequenceFrames"],
                "keyframes": n,
                "photosUsed": len(train_idx),
                "photosHeldOut": len(test_idx),
                "durationSec": index["durationSec"],
                "pathLengthM": round(g.path_length(cam_positions), 2),
            },
            "extentM": {"width": round(width_m, 2), "depth": round(depth_m, 2), "height": round(height_m, 2)},
            "quality": {
                "heldOutPsnrDb": m["psnrDb"],
                "heldOutSsim": m["ssim"],
                "heldOutDepthErrorCm": round(m["depthMedianAbsErrorM"] * 100, 2),
                "trainPsnrDb": report["metrics"]["train"]["psnrDb"],
            },
            "fitting": {
                "iterations": report["iterations"],
                "initialPoints": report["initialPoints"],
                "gaussiansFitted": report["gaussians"],
                "timingSec": report["timingSec"],
                "vramMb": report["vramMb"],
                "versions": report["versions"],
            },
        },
        notes={
            "axes": "Viewer frame: right-handed, y up, metres. y = 0 is the estimated floor; x/z are centred on the median Gaussian. "
            "It is the dataset's motion-capture frame (z up) rotated by (x, y, z) -> (x, z, -y) and shifted.",
            "units": "Metres. Scale comes from the depth sensor and the motion-capture system of the dataset, not from the photos.",
            "splats": "Gaussian i: centre = boundsMin + positions[i] / 65535 * (boundsMax - boundsMin); standard deviations = "
            "exp(logScaleMin + scales[i] / 255 * (logScaleMax - logScaleMin)) metres along the axes of the rotation "
            "quaternion (w, x, y, z) = rotations[i] / 127.5 - 1 (normalise); colour = colors[i][0:3] / 255 in the photos' sRGB "
            "space (blend without linearising); opacity = colors[i][3] / 255. Ordered most important first "
            "(opacity x area), so a prefix is a usable lower-detail version.",
            "cameras": "data.cameras[i]: p = position, q = quaternion (x, y, z, w) of a three.js camera (looks down its -z, y up) in the "
            "viewer frame, one per keyframe in capture order. heldOut = not used for fitting, only for the quality numbers. "
            "data.camera.fovYDeg is the vertical field of view of the capture camera.",
            "quality": "Measured on the held-out photos only: PSNR/SSIM of the rendering against the photo (no per-photo exposure "
            "correction), and the median absolute difference between rendered and measured depth, averaged over photos.",
            "timing": "data.fitting.* was measured in the GPU worker when the Gaussians were fitted; generation.durationSec of this "
            "manifest may be shorter when that raw output was reused.",
        },
        license_notes=f"Derived from the {_SPEC['dataset']['name']} ({_SPEC['dataset']['citation']}), licensed CC BY 4.0. Changes: keyframe "
        "selection, lens undistortion, reconstruction as 3D Gaussians (gsplat, Apache-2.0), resized thumbnails. No endorsement by the "
        "dataset authors is implied.",
    )
