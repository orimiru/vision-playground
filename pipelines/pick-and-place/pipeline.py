"""Pick and Place — offline pipeline. Contract: orimiru_common/pipeline.py, docs/ADDING_A_DEMO.md.

scene (samples.json) → NVIDIA Isaac Sim [sim_worker.py, this folder's own uv env]:
  RTX camera renders RGB + depth → perception.py (depth → point cloud → table plane →
  objects → size / pose / colour / shape → grasps) → planner.py (IK + trajectories) → PhysX
  executes the joint targets; the gripper really squeezes and carries each object
→ this file: link poses by forward kinematics, point cloud, review renders, web assets.

Two passes on purpose: the first `make infer DEMO=pick-and-place` runs the simulation and
stops; the second one exports from the cached simulation. That keeps the simulator's runtime
out of the published manifests (docs/demos/pick-and-place.md, "Numbers kept internal").
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import isaac_env
import kinematics
import layout
import numpy as np
import perception
import visualize
from orimiru_common.export import AssetWriter
from orimiru_common.paths import DATA_RAW, REPO_ROOT
from orimiru_common.pipeline import Result, RunContext, Sample
from PIL import Image
from scipy.ndimage import distance_transform_edt

VERSION = "1"
NEEDS_GPU = True
NEED_FREE_MB = 6000
HERE = Path(__file__).resolve().parent
ROBOT = json.loads((HERE / "robot.json").read_text())
SIMULATOR = {
    "name": "NVIDIA Isaac Sim (PhysX rigid-body physics, RTX camera renderer)",
    "role": "simulator — not a learned model; no model weights are involved in this demo",
    "revision": "6.2.0.0 (pip, pypi.nvidia.com)",
    "license": "NVIDIA Software License Agreement + Product Specific Terms for NVIDIA AI Products (code on GitHub: Apache-2.0)",
    "url": "https://docs.isaacsim.omniverse.nvidia.com/6.2.0/",
}
MODELS = [SIMULATOR]
SAMPLE_ORDER = ["sort-by-color", "sort-by-size", "mixed-shapes"]

RAW = DATA_RAW / "pick-and-place"
OUT_DEBUG = REPO_ROOT / "outputs" / "pick-and-place"
INTERNAL_LOG = REPO_ROOT / "logs" / "pick-and-place-internal.jsonl"
LINKS = [f"fr3_link{i}" for i in range(8)] + ["fr3_hand", "fr3_leftfinger", "fr3_rightfinger"]
PUBLISH_EVERY = 2  # recorded 30 Hz → published 15 Hz (the viewer interpolates)
POINT_STRIDE = 2
POINT_SCALE = 5e-5  # int16 → metres
STEP_OF_PHASE = {
    "observe": "see",
    "approach": "grasp",
    "descend": "grasp",
    "grasp": "grasp",
    "lift": "move",
    "move": "move",
    "lower": "place",
    "release": "place",
    "retreat": "place",
    "home": "done",
}


class SimulationCached(RuntimeError):
    pass


def list_samples() -> list[Sample]:
    return [
        Sample(
            id=s["id"],
            title=s["title"],
            source={
                "origin": "synthetic",
                "description": "Simulated scene authored for this demo: primitive objects, table and bins defined in pipelines/pick-and-place; robot arm from the franka_description URDF.",
                "license": "CC0 1.0 (scene); robot meshes Apache-2.0",
                "url": ROBOT["url"],
                "author": "Franka Robotics GmbH (robot description)",
                "licenseUrl": ROBOT["licenseUrl"],
            },
            inputs=[RAW / "fr3.urdf"],
            config={"scene": s, "robotCommit": ROBOT["commit"], "physicsHz": layout.PHYSICS_HZ},
            asset_license="CC0 1.0 for the simulation recording, camera image, point cloud and scene; robot.glb is a reduced copy of Franka Robotics' meshes under Apache-2.0 (see data.robot)",
        )
        for s in json.loads((HERE / "samples.json").read_text())
    ]


def _sim_key(sample: Sample) -> str:
    files = [
        "sim_worker.py",
        "perception.py",
        "planner.py",
        "kinematics.py",
        "layout.py",
        "isaac_env.py",
        "robot.json",
        "uv.lock",
    ]
    payload = {
        "scene": sample.config["scene"],
        "files": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in files},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _worker(script: str, *args: str, isaac: bool = False) -> None:
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    if isaac:
        env |= isaac_env.driver_env()
    cmd = ["uv", "run", "--frozen", "--project", str(HERE), "python", str(HERE / script), *args]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"pick-and-place {script} failed ({r.returncode}):\n{(r.stdout + r.stderr)[-4000:]}")


class _VramWatch(threading.Thread):
    """Device memory in use while the simulator runs — for the internal log only."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.peak, self._stop_event = 0, threading.Event()

    def run(self) -> None:
        while not self._stop_event.wait(0.5):
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
            )
            if r.returncode == 0 and r.stdout.strip():
                self.peak = max(self.peak, max(int(v) for v in r.stdout.split()))

    def stop(self) -> int:
        self._stop_event.set()
        return self.peak


def _simulate(sample: Sample, work: Path) -> None:
    review = OUT_DEBUG / "review" / sample.id
    for f in review.glob("*.jpg") if review.exists() else []:
        f.unlink()
    watch = _VramWatch()
    watch.start()
    t0 = time.perf_counter()
    try:
        _worker(
            "sim_worker.py", "--scene-id", sample.id, "--out-dir", str(work), "--review-dir", str(review), isaac=True
        )
    finally:
        peak = watch.stop()
    INTERNAL_LOG.parent.mkdir(exist_ok=True)
    with open(INTERNAL_LOG, "a") as f:  # never published
        rec = {
            "sample": sample.id,
            "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "wallSec": round(time.perf_counter() - t0, 1),
            "peakDeviceMemoryMb": peak,
        }
        f.write(json.dumps(rec) + "\n")


def link_poses(chains: list[kinematics.Chain], q: np.ndarray) -> np.ndarray:
    """Joint positions [F, 9] (7 arm + 2 fingers) → link poses [F, len(LINKS), 7] as x y z qx qy qz qw."""
    out = np.zeros((len(q), len(LINKS), 7), dtype=np.float32)
    for f, row in enumerate(q):
        tfs = chains[0].link_transforms(np.append(row[:7], row[7]))
        tfs |= chains[1].link_transforms(np.append(row[:7], row[8]))
        for i, name in enumerate(LINKS):
            t = tfs[name]
            w, x, y, z = kinematics.matrix_to_quat(t[:3, :3])
            out[f, i] = [*t[:3, 3], x, y, z, w]
    return out


def continuous_quats(poses: np.ndarray) -> np.ndarray:
    """Flip signs so consecutive quaternions of a body never jump to the antipode (q ≡ −q)."""
    q = poses[..., 3:]
    for f in range(1, len(q)):
        flip = np.sum(q[f] * q[f - 1], axis=-1) < 0
        q[f][flip] *= -1
    return poses


def spread_labels(
    labels: np.ndarray,
    points: np.ndarray,
    rgb: np.ndarray,
    workspace: tuple[float, float, float, float],
    min_height: float = 0.005,
) -> np.ndarray:
    """Labels for the published point cloud (display only). Pixels inside the pick area that
    belong to no detection but go with an object take the label of the nearest detected pixel:
    its edges and lower side faces (above the table), and the shadow it casts on the table
    (clearly darker than the table). The viewer can then hide everything an object left in the
    camera image once the object has been lifted away."""
    if not (labels > 0).any():
        return labels
    x0, x1, y0, y1 = workspace
    x, y, z = points[..., 0], points[..., 1], points[..., 2]
    free = (labels == 0) & (x > x0) & (x < x1) & (y > y0) & (y < y1)
    luma = rgb.astype(np.float64).mean(axis=-1)
    table = np.median(luma[free & (z < min_height)])
    dist, (iy, ix) = distance_transform_edt(labels == 0, return_indices=True)
    take = free & (((z > min_height) & (dist < 12)) | ((luma < 0.9 * table) & (dist < 45)))  # distances in pixels
    out = labels.copy()
    out[take] = labels[iy[take], ix[take]]
    return out


def run(sample: Sample, out: AssetWriter, ctx: RunContext) -> Result:
    work = ctx.work_dir
    work.mkdir(parents=True, exist_ok=True)
    scene = sample.config["scene"]
    key, key_file = _sim_key(sample), work / "sim.key"
    if not (key_file.exists() and key_file.read_text().strip() == key and (work / "sim.npz").exists()):
        if ctx.device != "cuda":
            raise RuntimeError("the simulation stage needs the GPU (run through `make infer`)")
        key_file.unlink(missing_ok=True)
        _simulate(sample, work)
        key_file.write_text(key + "\n")
        raise SimulationCached(
            f"{sample.id}: simulation finished and cached. Run `make infer DEMO=pick-and-place` once more to export — "
            "the export pass is separate so that the simulator's runtime is not written into the published manifest."
        )

    sim = json.loads((work / "sim.json").read_text())
    rec = np.load(work / "sim.npz")
    if sim["placed"] != sim["total"]:
        raise RuntimeError(
            f"{sample.id}: only {sim['placed']}/{sim['total']} objects reached the right bin — not published"
        )

    # robot.glb (reduced Apache-2.0 meshes), shared by every sample
    glb = work.parent / "robot.glb"
    if not glb.exists():
        _worker("robot_assets.py", str(glb))
    out.file(
        "robot",
        "robot.glb",
        description="Robot arm meshes, one node per link, link frames (z up, metres), vertex colours",
    ).write_bytes(glb.read_bytes())

    # Apache-2.0 §4: the licence text, the upstream NOTICE and a statement of our changes travel with the meshes
    src = RAW / "franka_description"
    out.file(
        "robotLicense", "robot-license.txt", description="Licence, NOTICE and change statement for robot.glb"
    ).write_text(
        f"robot.glb — {ROBOT['name']}\nSource: {ROBOT['url']} (commit {ROBOT['commit']})\n\n"
        "Changes made for this site: the visual meshes of the arm and hand were reduced in triangle count, their material colours "
        "were written as vertex colours, and all links were stored in one glTF binary file. Nothing else was altered.\n\n"
        f"----- NOTICE (upstream) -----\n{(src / 'NOTICE').read_text()}\n----- LICENSE (upstream) -----\n{(src / 'LICENSE').read_text()}"
    )

    # motion: link poses by forward kinematics from the recorded joint positions + recorded object poses
    sel = np.unique(np.concatenate([np.arange(0, len(rec["t"]), PUBLISH_EVERY), [len(rec["t"]) - 1]]))
    t = rec["t"][sel]
    chains = [kinematics.load_chain(RAW / "fr3.urdf", "base", tip) for tip in ("fr3_leftfinger", "fr3_rightfinger")]
    links = link_poses(chains, rec["q"][sel])
    oq = rec["obj_quat"][sel]  # w x y z
    objects = np.concatenate([rec["obj_pos"][sel], oq[..., 1:], oq[..., :1]], axis=-1)
    poses = continuous_quats(np.concatenate([links, objects], axis=1).astype(np.float32))
    out.array(
        "poses", "poses.f32", poses, description="[frame, body, 7] world pose x y z qx qy qz qw; bodies = data.bodies"
    )
    out.array("times", "times.f32", t.astype(np.float32), description="[frame] simulated time in seconds")
    out.array(
        "gripper",
        "gripper.f32",
        (rec["q"][sel, 7] + rec["q"][sel, 8]).astype(np.float32),
        description="[frame] finger opening in metres",
    )

    # what the camera saw
    rgb = np.asarray(Image.open(work / "rgb.png").convert("RGB"))
    depth = np.load(work / "depth.npy")
    labels = np.load(work / "labels.npy")
    k, cam = np.array(sim["camera"]["k"]), np.array(sim["camera"]["camToWorld"])
    h, w = depth.shape
    out.image(
        "camera", "camera.webp", Image.fromarray(rgb), quality=88, description="RGB image of the simulated camera"
    )
    out.image(
        "depth",
        "depth.webp",
        visualize.depth_image(depth),
        quality=88,
        description="Depth image, coloured (near = warm)",
    )
    cloud = perception.backproject(depth, k, cam)
    point_labels = spread_labels(labels, cloud, rgb, layout.WORKSPACE)
    pts = cloud[::POINT_STRIDE, ::POINT_STRIDE].reshape(-1, 3)
    out.array(
        "points",
        "points.i16",
        np.round(pts / POINT_SCALE).astype(np.int16),
        description="Point cloud from the depth image: value × pointScale = world metres",
    )
    out.array(
        "pointColors",
        "point-colors.u8",
        rgb[::POINT_STRIDE, ::POINT_STRIDE].reshape(-1, 3),
        description="sRGB per point",
    )
    out.array(
        "pointLabels",
        "point-labels.u8",
        point_labels[::POINT_STRIDE, ::POINT_STRIDE].reshape(-1),
        description="0 = background, n = detection n − 1",
    )

    # review renders (outputs/, not published) + thumbnail
    OUT_DEBUG.mkdir(parents=True, exist_ok=True)
    overlay = visualize.perception_overlay(rgb, sim, k, cam)
    overlay.save(OUT_DEBUG / f"{sample.id}-perception.png")
    visualize.depth_image(depth).save(OUT_DEBUG / f"{sample.id}-depth.png")
    frames = sorted((OUT_DEBUG / "review" / sample.id).glob("*.jpg"))
    visualize.contact_sheet(frames, 12).save(OUT_DEBUG / f"{sample.id}-sheet.jpg", quality=85)
    thumb_t = next(p for p in sim["phases"] if p["phase"] == "move")["t1"]
    thumb = Image.open(frames[min(len(frames) - 1, int(round(thumb_t * 5)) - 1)]).convert("RGB")
    out.image("thumbnail", "thumb.webp", thumb.crop((150, 60, 870, 600)).resize((320, 240), Image.LANCZOS), quality=80)

    # numbers
    vis = [v for v in sim["vision"] if v["truthIndex"] is not None]
    pos_err = [v["positionErrorMm"] for v in vis]
    size_err = [e for v in vis for e in v["sizeErrorMm"]]
    yaw_err = [v["yawErrorDeg"] for v in vis if v["yawErrorDeg"] is not None]
    det_of_truth = {v["truthIndex"]: v["detection"] for v in vis}
    bodies = [{"name": n, "kind": "link"} for n in LINKS]
    for j, o in enumerate(scene["objects"]):
        bodies.append(
            {
                "name": f"obj{j}",
                "kind": "object",
                "shape": o["shape"],
                "size": o["size"],
                "color": perception.COLORS[o["color"]],
                "colorName": o["color"],
                "detection": det_of_truth.get(j),
            }
        )
    steps = []
    for p in sim["phases"]:
        if p["phase"] == "observe":
            # Perception ran once, on the still image taken at t = 0; the arm then waits so the
            # viewer can show "see" and "locate" one after the other.
            mid = round((p["t0"] + p["t1"]) / 2, 3)
            steps += [
                {"step": "see", "object": None, "t0": 0.0, "t1": mid},
                {"step": "locate", "object": None, "t0": mid, "t1": round(p["t1"], 3)},
            ]
            continue
        step = STEP_OF_PHASE[p["phase"]]
        if steps[-1]["step"] == step and steps[-1]["object"] == p["object"]:
            steps[-1]["t1"] = round(p["t1"], 3)
        else:
            steps.append({"step": step, "object": p["object"], "t0": round(p["t0"], 3), "t1": round(p["t1"], 3)})
    print(
        f"  {sample.id}: {sim['placed']}/{sim['total']} placed; vision error mean {np.mean(pos_err):.2f} mm (max {np.max(pos_err):.2f}); "
        f"{len(t)} frames over {t[-1]:.1f} simulated s; own code: perception {sim['ownTimingSec']['perception'] * 1000:.0f} ms, planning {sim['ownTimingSec']['planning'] * 1000:.0f} ms"
    )
    return Result(
        data_kind="classical-cv",
        image_size=(w, h),
        data={
            "version": 1,
            "robot": {k_: ROBOT[k_] for k_ in ("name", "url", "commit", "license", "licenseUrl", "notice")},
            "simulator": {
                "name": "NVIDIA Isaac Sim 6.2.0.0",
                "physics": "PhysX rigid-body simulation, TGS solver, CPU",
                "physicsHz": layout.PHYSICS_HZ,
                "rendering": "RTX renderer (camera RGB + depth), GPU",
            },
            "bodies": bodies,
            "frameCount": int(len(t)),
            "duration": float(t[-1]),
            "pointScale": POINT_SCALE,
            "pointCount": int(len(pts)),
            "scene": {
                "table": layout.TABLE,
                "bins": [
                    {"name": name, "slabs": [{"center": c, "size": s} for c, s in layout.bin_slabs(centre)]}
                    for name, centre in layout.BINS.items()
                ],
                "workspace": list(layout.WORKSPACE),
            },
            "camera": {"k": sim["camera"]["k"], "camToWorld": sim["camera"]["camToWorld"], "width": w, "height": h},
            "rule": scene["rule"],
            "detections": [
                d | {"class": c, "bin": scene["rule"]["bins"].get(c)}
                for d, c in zip(sim["detections"], sim["classes"], strict=True)
            ],
            "grasps": sim["grasps"],
            "order": sim["order"],
            "steps": steps,
            "results": {
                "attempted": int(sum(a["planned"] for a in sim["attempts"])),
                "detected": len(sim["detections"]),
                "objects": sim["total"],
                "placedCorrectly": sim["placed"],
                "classifiedCorrectly": int(sum(v["classCorrect"] for v in vis)),
                "positionErrorMm": {"mean": float(np.mean(pos_err)), "max": float(np.max(pos_err))},
                "sizeErrorMm": {"mean": float(np.mean(size_err)), "max": float(np.max(size_err))},
                "yawErrorDeg": {"mean": float(np.mean(yaw_err)), "max": float(np.max(yaw_err))} if yaw_err else None,
            },
            "ownCodeTimingMs": {
                "perception": round(sim["ownTimingSec"]["perception"] * 1000, 1),
                "planning": round(sim["ownTimingSec"]["planning"] * 1000, 1),
            },
        },
        notes={
            "world": "Right-handed, metres, z up. Origin at the robot base on the table top; x forward (away from the robot), y to the robot's left.",
            "poses": "poses.f32 is [frameCount, bodies, 7] float32: position x y z, then unit quaternion x y z w (three.js order) of each body's frame in the world. Links use their URDF link frames; objects their centre.",
            "robot": "robot.glb has one node per link named as in data.bodies, mesh in the link frame, identity node transform; the viewer sets the node transforms from poses.f32. Link poses were computed by forward kinematics from the joint positions recorded in the simulator.",
            "time": "times.f32 gives the simulated time of each frame (15 per second). data.steps use the same clock.",
            "camera": "data.camera.k is the 3×3 pinhole matrix in pixels; camToWorld is the 4×4 pose of the camera frame (x right, y down, z forward) in the world, row-major. The depth the pipeline used is the distance along the camera z axis; depth.webp is only a coloured picture of it.",
            "points": "points.i16 is [pointCount, 3] int16; world position = value × pointScale. One point per every 2nd pixel in u and v. point-labels.u8: 0 = table/background, n = detection id n − 1 (for display, an object's edge pixels and its shadow take the label of the nearest detected pixel).",
            "detections": "center = estimated object centre (world), size = [length, width, height] with length ≥ width, yaw = direction of the long side from world x (radians), corners = top rectangle (world). bbox = [u0, v0, u1, v1] pixels.",
            "grasps": "position = tool-centre point between the fingertips (world); yaw = closing direction of the fingers from world x; opening = object extent between the fingers.",
            "results": "Errors compare the vision estimate with the simulator's ground-truth object pose before the robot moved. The simulated depth image has no sensor noise.",
            "timing": "ownCodeTimingMs measures only this project's own perception and planning code (CPU). Simulator runtime, simulation speed and simulator memory use are intentionally not published.",
        },
        license_notes=f"Robot meshes: {ROBOT['name']}, {ROBOT['url']} at commit {ROBOT['commit']}, {ROBOT['license']}. {ROBOT['notice']} "
        "Table, bins and objects are primitives authored for this demo. No NVIDIA asset is used or shown.",
    )
