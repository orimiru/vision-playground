"""Image to 3D — offline pipeline. Contract: orimiru_common/pipeline.py, docs/ADDING_A_DEMO.md.

photo → background removal (BiRefNet) → image features (DINOv2) → TRELLIS (sparse structure
→ structured latent → mesh + Gaussians)  [GPU, worker.py generate, this folder's own uv env]
→ remove floaters → fix orientation → quadric decimation → UV atlas → texture bake → GLB,
point cloud, review renders  [CPU, worker.py mesh] → web assets.
Details, licence readings and measured numbers: docs/demos/image-to-3d.md.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
from orimiru_common.cache import file_digest
from orimiru_common.export import AssetWriter
from orimiru_common.paths import DATA_RAW, REPO_ROOT
from orimiru_common.pipeline import Result, RunContext, Sample
from PIL import Image

VERSION = "1"
NEEDS_GPU = True
NEED_FREE_MB = 12000
HERE = Path(__file__).resolve().parent
_SPECS = json.loads((HERE / "models.json").read_text())
MODELS = [{k: m[k] for k in ("name", "role", "revision", "license", "url")} for m in _SPECS["models"]]
SAMPLE_ORDER = ["candelabrum", "microscope", "toy-truck", "teapot", "armchair", "shoe"]

RAW = DATA_RAW / "image-to-3d"
OUT_DEBUG = REPO_ROOT / "outputs" / "image-to-3d"

GENERATE = {"seed": 42, "mattingSide": 1024}
MESH = {
    "minComponentRatio": 0.02,  # floaters: components below 2 % of the largest one's area
    "targetFaces": 26000,
    "textureSize": 1024,
    "textureQuality": 86,
    "colorSource": "gaussians",  # "gaussians" | "mesh" (decoder's own vertex colours)
    "points": 40000,
    "renderSize": 512,
}


def list_samples() -> list[Sample]:
    return [
        Sample(
            id=s["id"],
            title=s["title"],
            source=s["source"],
            inputs=[RAW / s["file"]],
            config={"generate": GENERATE | s.get("generate", {}), "mesh": MESH | s.get("mesh", {})},
            asset_license="CC0 1.0 (input photo as published by its source; the generated 3D model, texture and point cloud are dedicated to the public domain)",
        )
        for s in json.loads((HERE / "samples.json").read_text())
    ]


def _worker(*args: str) -> None:
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    cmd = ["uv", "run", "--frozen", "--project", str(HERE), "python", str(HERE / "worker.py"), *args]
    r = subprocess.run(cmd, env=env, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"image-to-3d worker failed ({r.returncode}):\n{r.stderr[-4000:]}")


def _generate_key(sample: Sample) -> str:
    payload = {
        "input": file_digest(sample.inputs[0]),
        "config": sample.config["generate"],
        "models": [[m["name"], m["revision"]] for m in MODELS],
        "upstream": _SPECS["upstream"]["commit"],
        "worker": hashlib.sha256((HERE / "worker.py").read_bytes()).hexdigest(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def run(sample: Sample, out: AssetWriter, ctx: RunContext) -> Result:
    work = ctx.work_dir
    gen_cfg, mesh_cfg = sample.config["generate"], sample.config["mesh"]

    # 1. GPU stage. Its raw output is kept in data/intermediate so that changing only the
    #    CPU post-processing does not need the GPU again (the numbers reported below are
    #    always the ones measured when the raw output was actually generated).
    key, key_file = _generate_key(sample), work / "generate.key"
    reused = key_file.exists() and key_file.read_text().strip() == key and (work / "raw.npz").exists()
    if not reused:
        if ctx.device != "cuda":
            raise RuntimeError("the generation stage needs the GPU (run through `make infer`)")
        key_file.unlink(missing_ok=True)
        _worker(
            "generate",
            "--image", str(sample.inputs[0]),
            "--out-dir", str(work),
            "--seed", str(gen_cfg["seed"]),
            "--matting-side", str(gen_cfg["mattingSide"]),
        )  # fmt: skip
        key_file.write_text(key + "\n")
    gen = json.loads((work / "generate.json").read_text())

    # 2. CPU stage: clean-up, reduction, UVs, texture, GLB, point cloud, review renders
    t0 = time.perf_counter()
    cfg_path = work / "mesh-config.json"
    cfg_path.write_text(json.dumps(mesh_cfg | {"sampleId": sample.id, "debugDir": str(OUT_DEBUG)}))
    _worker("mesh", "--work-dir", str(work), "--config", str(cfg_path))
    mesh = json.loads((work / "mesh.json").read_text())
    mesh_sec = round(time.perf_counter() - t0, 2)

    # 3. export
    cutout = Image.open(work / "cutout.png")
    w, h = cutout.size
    out.image("input", "input.webp", cutout.convert("RGB"), quality=84, description="Input photo")
    out.image("cutout", "cutout.webp", cutout, quality=84, description="Input with the background removed (alpha)")
    out.image("thumbnail", "thumb.webp", Image.open(work / "thumb.png"), quality=80)
    (out.file("model", "model.glb", description="Generated mesh: y-up, unit size, embedded JPEG texture")).write_bytes(
        (work / "model.glb").read_bytes()
    )
    pts = np.load(work / "points.npz")
    out.array("points", "points.i16", pts["xyz"], description="Surface samples, int16: value / 32767 * 0.5 = position")
    out.array("colors", "colors.u8", pts["rgb"], description="sRGB colour per surface sample")

    print(
        f"  {sample.id}: raw {gen['rawFaces']} faces → {mesh['reduced']['faces']} faces, "
        f"GLB {mesh['glbBytes'] / 1e6:.2f} MB; generation {gen['timing']['totalSec']} s "
        f"(peak device VRAM {gen['vram']['peakDeviceUsedMb']} MB){' [raw output reused]' if reused else ''}"
    )
    return Result(
        data_kind="model-output",
        image_size=(w, h),
        data={
            "version": 1,
            "stats": {"raw": mesh["raw"], "cleaned": mesh["cleaned"], "reduced": mesh["reduced"]},
            "floaters": mesh["floaters"],
            "exportedVertices": mesh["exportedVertices"],
            "exportedFaces": mesh["reduced"]["faces"],
            "textureSize": mesh["textureSize"],
            "colorSource": mesh["colorSource"],
            "pointCount": int(pts["xyz"].shape[0]),
            "pointHalfExtent": 0.5,
            "inputView": {k: mesh["inputView"][k] for k in ("azimuthDeg", "elevationDeg")},
            "generation": {
                "seed": gen["seed"],
                "occupiedVoxels": gen["occupiedVoxels"],
                "gaussians": gen["gaussians"],
                "timingSec": gen["timing"],
                "vramMb": gen["vram"],
                "postprocessSec": mesh_sec,
                "versions": gen["versions"],
            },
        },
        notes={
            "axes": "Right-handed, y up (glTF). The model places the object in its own canonical pose, so which side faces +z differs per sample; see inputView.",
            "inputView": "Estimated orbit position from which the result looks most like the photo (silhouette + colour search over rendered views; an estimate, used for the initial camera). azimuthDeg 0 = camera on +z looking at the origin, positive towards +x; elevationDeg positive = camera above.",
            "units": "Not metric. Normalised so the longest side of the bounding box is 1.0 and the box is centred on the origin. A single photo carries no scale.",
            "model": "model.glb: one mesh, POSITION/NORMAL/TEXCOORD_0 float32, uint16 or uint32 indices, one embedded JPEG base-colour texture, no extensions.",
            "uv": "glTF convention: origin at the top-left of the texture, v down.",
            "points": "points.i16 is [pointCount, 3] int16; position = value / 32767 * pointHalfExtent, same frame as the mesh. colors.u8 is [pointCount, 3] sRGB.",
            "stats": "raw = mesh as decoded by the model; cleaned = after removing floaters; reduced = after quadric decimation (before UV seams duplicate vertices; exportedVertices counts those).",
            "unseen": "Everything not visible in the photo (back, underside, inside) is invented by the generative model.",
            "timing": "data.generation.* was measured in the GPU worker process when the raw output was generated; generation.durationSec of this manifest may be shorter when that raw output was reused.",
        },
        license_notes="Input photos: Cleveland Museum of Art Open Access, CC0 1.0. Generated geometry and texture are outputs of MIT-licensed "
        "models (TRELLIS-image-large, BiRefNet) and an Apache-2.0 model (DINOv2); published here under CC0 1.0.",
    )
