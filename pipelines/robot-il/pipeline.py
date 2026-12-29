"""Robot IL ("show it, and the robot learns") — offline pipeline.
Contract: orimiru_common/pipeline.py, docs/ADDING_A_DEMO.md.

job.py (heavy, cached under data/intermediate/robot-il/sort-cubes):
  scripted expert demonstrates in NVIDIA Isaac Sim, the camera records what it would see
  → train.py: behaviour cloning on the first 10 / 25 / 50 / 100 / 200 demonstrations
  → each policy drives the arm closed-loop in Isaac on the same 50 unseen scenes
→ this file: compact recordings, success statistics, camera frames, robot mesh for the site.

Two passes on purpose: the first `make infer DEMO=robot-il` runs whatever of job.py is still
missing and stops; the second one exports. That keeps the simulator's runtime out of the
published manifest (docs/demos/robot-il.md, "Numbers kept internal").
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import job
import kinematics
import layout
import numpy as np
import recording
from orimiru_common.export import AssetWriter
from orimiru_common.paths import DATA_RAW, REPO_ROOT
from orimiru_common.pipeline import Result, RunContext, Sample
from PIL import Image

VERSION = "1"
NEEDS_GPU = True
NEED_FREE_MB = 9000
HERE = Path(__file__).resolve().parent
ROBOT = json.loads((HERE / "robot.json").read_text())
MODELS = [
    {
        "name": "Visuomotor behaviour-cloning policy (residual CNN + spatial soft-argmax + MLP, action chunking)",
        "role": "the learned part: camera image + hand position → next hand targets; written for this demo and trained from scratch on simulated demonstrations (no pretrained weights)",
        "revision": "trained locally 2026-12-29; weights not published",
        "license": "CC0 1.0 (own code and weights)",
        "url": "https://github.com/orimiru/vision-playground/tree/main/pipelines/robot-il",
    },
    {
        "name": "NVIDIA Isaac Sim (PhysX rigid-body physics, RTX camera renderer)",
        "role": "simulator — not a learned model",
        "revision": "6.2.0.0 (pip, pypi.nvidia.com)",
        "license": "NVIDIA Software License Agreement + Product Specific Terms for NVIDIA AI Products (code on GitHub: Apache-2.0)",
        "url": "https://docs.isaacsim.omniverse.nvidia.com/6.2.0/",
    },
]
SAMPLE_ORDER = ["sort-cubes"]
RAW = DATA_RAW / "robot-il"
OUT_DEBUG = REPO_ROOT / "outputs" / "robot-il"
SHOWN_DEMOS = 6
MIN_BEST_SUCCESS = 0.8  # below this nothing is published as a "learned" result


class StagesCached(RuntimeError):
    pass


def list_samples() -> list[Sample]:
    return [
        Sample(
            id="sort-cubes",
            title={"ja": "色で仕分け（赤は左、青は右）", "en": "Sort by colour (red left, blue right)"},
            source={
                "origin": "synthetic",
                "description": "Simulated task authored for this demo: a cube, a table and two trays defined in pipelines/robot-il; robot arm from the franka_description URDF. Demonstrations come from a scripted routine in the simulator.",
                "license": "CC0 1.0 (scene, recordings); robot meshes Apache-2.0",
                "url": ROBOT["url"],
                "author": "Franka Robotics GmbH (robot description)",
                "licenseUrl": ROBOT["licenseUrl"],
            },
            inputs=[RAW / "fr3.urdf"],
            config={
                "sizes": job.SIZES,
                "testEpisodes": job.TEST_EPISODES,
                "trainSteps": job.TRAIN_STEPS,
                "robotCommit": ROBOT["commit"],
            },
            asset_license="CC0 1.0 for the recordings, camera frames, statistics and scene; robot.glb is a reduced copy of Franka Robotics' meshes under Apache-2.0 (see data.robot)",
        )
    ]


def _episode(path: Path) -> tuple[dict, np.ndarray]:
    d = np.load(path)
    return json.loads(str(d["meta"])), recording.encode(d["rec_q"], d["rec_cube"])


def _entry(group: str, meta: dict, offset: int, frames: int) -> dict:
    return {
        "group": group,
        "seed": meta["seed"],
        "color": meta["scene"]["color"],
        "outcome": meta["outcome"],
        "offset": offset,
        "frames": frames,
        "start": [round(v, 4) for v in meta["cubeStart"][:2]],
    }


def camera_strip(images: np.ndarray, count: int = 6, scale: int = 2) -> Image.Image:
    """`count` evenly spaced camera frames of one episode side by side (3 per row), enlarged."""
    idx = np.linspace(0, len(images) - 1, count).round().astype(int)
    rows = [np.concatenate(list(images[idx[r : r + 3]]), axis=1) for r in range(0, count, 3)]
    sheet = Image.fromarray(np.concatenate(rows, axis=0))
    return sheet.resize((sheet.width * scale, sheet.height * scale), Image.BICUBIC)


def contact_sheet(frames: list[Path], count: int, cols: int = 4, size: tuple[int, int] = (480, 360)) -> Image.Image:
    pick = [frames[i] for i in np.linspace(0, len(frames) - 1, count).round().astype(int)] if frames else []
    rows = max(1, int(np.ceil(len(pick) / cols)))
    sheet = Image.new("RGB", (cols * size[0], rows * size[1]), (30, 30, 30))
    for n, f in enumerate(pick):
        sheet.paste(Image.open(f).convert("RGB").resize(size), ((n % cols) * size[0], (n // cols) * size[1]))
    return sheet


def run(sample: Sample, out: AssetWriter, ctx: RunContext) -> Result:
    if not job.complete():
        if ctx.device != "cuda":
            raise RuntimeError("the simulation and training stages need the GPU (run through `make infer`)")
        job.run_all()
        raise StagesCached(
            "robot-il: demonstrations, training and evaluation finished and cached. Run `make infer DEMO=robot-il` "
            "once more to export — the export pass is separate so that the simulator's runtime is not written into "
            "the published manifest."
        )
    test = range(layout.TEST_SEED0, layout.TEST_SEED0 + job.TEST_EPISODES)

    # ---- recordings: a few demonstrations, then every test episode of the expert and of each policy
    blocks: list[np.ndarray] = []
    episodes: list[dict] = []
    offset = 0

    def add(group: str, path: Path) -> dict:
        nonlocal offset
        meta, frames = _episode(path)
        episodes.append(_entry(group, meta, offset, len(frames)))
        blocks.append(frames)
        offset += len(frames)
        return meta

    demo_meta = [json.loads(str(np.load(f)["meta"])) for f in sorted(job.DEMOS.glob("ep_*.npz"))]
    good = [m for m in demo_meta if m["outcome"] == "success"]
    if len(good) < max(job.SIZES):
        raise RuntimeError(f"only {len(good)} successful demonstrations, {max(job.SIZES)} needed")
    for m in good[:SHOWN_DEMOS]:
        add("demo", job.DEMOS / f"ep_{m['seed']:06d}.npz")

    groups: list[dict] = [{"id": "demo", "kind": "demo", "episodes": SHOWN_DEMOS}]

    def stats(group: str, folder: Path) -> dict:
        metas = [add(group, folder / f"ep_{s:06d}.npz") for s in test]
        counts: dict[str, int] = {}
        for m in metas:
            counts[m["outcome"]] = counts.get(m["outcome"], 0) + 1
        ok = counts.get("success", 0)
        lo, hi = recording.wilson(ok, len(metas))
        return {"episodes": len(metas), "success": ok, "outcomes": counts, "interval95": [round(lo, 3), round(hi, 3)]}

    groups.append({"id": "expert", "kind": "expert"} | stats("expert", job.EVAL / "expert"))
    training = {}
    for n in job.SIZES:
        info = json.loads((job.CKPT / f"n{n}.json").read_text())
        if info["demoSeeds"] != [m["seed"] for m in good[:n]]:
            raise RuntimeError(f"n{n}: the checkpoint was not trained on the current demonstrations")
        training = {k: info[k] for k in ("steps", "batch", "lr", "parameters", "torch")}
        groups.append(
            {"id": f"n{n}", "kind": "policy", "demos": n, "trainFrames": info["frames"]}
            | stats(f"n{n}", job.EVAL / f"n{n}")
        )
    best = max((g for g in groups if g["kind"] == "policy"), key=lambda g: g["success"] / g["episodes"])
    if best["success"] / best["episodes"] < MIN_BEST_SUCCESS:
        raise RuntimeError(
            f"the best policy succeeds in only {best['success']}/{best['episodes']} test scenes — not published as a learned result"
        )
    frames = np.concatenate(blocks)
    out.array(
        "recordings",
        "recordings.i16",
        frames,
        description="[frame, 16] int16: 7 arm joints, 2 fingers, cube x y z, cube quaternion x y z w; scales in data.recording; episodes index it by offset/frames",
    )

    # ---- robot mesh (reduced Apache-2.0 meshes) + licence
    glb = ctx.work_dir.parent / "robot.glb"
    if not glb.exists():
        env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
        cmd = ["uv", "run", "--frozen", "--project", str(HERE), "python", str(HERE / "robot_assets.py"), str(glb)]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"robot_assets.py failed:\n{(r.stdout + r.stderr)[-3000:]}")
    out.file(
        "robot",
        "robot.glb",
        description="Robot arm meshes, one node per link, link frames (z up, metres), vertex colours",
    ).write_bytes(glb.read_bytes())
    src = RAW / "franka_description"
    out.file(
        "robotLicense", "robot-license.txt", description="Licence, NOTICE and change statement for robot.glb"
    ).write_text(
        f"robot.glb — {ROBOT['name']}\nSource: {ROBOT['url']} (commit {ROBOT['commit']})\n\n"
        "Changes made for this site: the visual meshes of the arm and hand were reduced in triangle count, their material colours "
        "were written as vertex colours, and all links were stored in one glTF binary file. Nothing else was altered.\n\n"
        f"----- NOTICE (upstream) -----\n{(src / 'NOTICE').read_text()}\n----- LICENSE (upstream) -----\n{(src / 'LICENSE').read_text()}"
    )
    chains = [kinematics.load_chain(RAW / "fr3.urdf", "base", tip) for tip in ("fr3_leftfinger", "fr3_rightfinger")]
    dofs = {f"fr3_joint{i + 1}": i for i in range(7)} | {"fr3_finger_joint1": 7, "fr3_finger_joint2": 8}
    tree = recording.link_tree(chains, dofs)
    q_check = np.array([0.3, -0.5, 0.2, -2.0, 0.4, 1.9, 0.6, 0.03, 0.02])

    # ---- what the policy looked at: frames of one demonstration and of the best policy on a test scene
    demo_images = np.load(job.DEMOS / f"ep_{good[0]['seed']:06d}.npz")["images"]
    out.image(
        "cameraDemo",
        "camera-demo.webp",
        camera_strip(demo_images),
        quality=86,
        description="Six camera frames (160×120, enlarged) of the first demonstration — the images the policy is trained on",
    )
    best_ok = next(e for e in episodes if e["group"] == best["id"] and e["outcome"] == "success")
    policy_images = np.load(job.EVAL / best["id"] / f"ep_{best_ok['seed']:06d}.npz")["images"]
    out.image(
        "cameraPolicy",
        "camera-policy.webp",
        camera_strip(policy_images),
        quality=86,
        description="Six camera frames the best policy saw while handling an unseen test scene",
    )

    # ---- review sheets (outputs/, not published) + thumbnail from a review render of a demonstration
    OUT_DEBUG.mkdir(parents=True, exist_ok=True)
    for folder in sorted(p for p in (OUT_DEBUG / "review").glob("*") if p.is_dir()):
        seeds = sorted({f.name.split("-")[0] for f in folder.glob("*.jpg")})
        for s in seeds:
            contact_sheet(sorted(folder.glob(f"{s}-*.jpg")), 12).save(
                OUT_DEBUG / f"sheet-{folder.name}-{s}.jpg", quality=85
            )
    review = sorted((OUT_DEBUG / "review" / "demo").glob(f"{good[0]['seed']:06d}-*.jpg"))
    thumb = Image.open(review[int(len(review) * 0.45)]).convert("RGB")
    out.image("thumbnail", "thumb.webp", thumb.crop((150, 60, 870, 600)).resize((320, 240), Image.LANCZOS), quality=80)

    for g in groups[1:]:
        print(f"  {g['id']:>7}: {g['success']}/{g['episodes']} {g['outcomes']}")
    print(f"  {len(episodes)} episodes, {len(frames)} frames, recordings {frames.nbytes / 1e6:.2f} MB")
    return Result(
        data_kind="model-output",
        image_size=(layout.IMG_W, layout.IMG_H),
        data={
            "version": 1,
            "robot": {k: ROBOT[k] for k in ("name", "url", "commit", "license", "licenseUrl", "notice")},
            "simulator": {
                "name": "NVIDIA Isaac Sim 6.2.0.0",
                "physics": "PhysX rigid-body simulation, TGS solver, CPU",
                "physicsHz": layout.PHYSICS_HZ,
                "rendering": "RTX renderer (the policy's camera), GPU",
            },
            "scene": {
                "table": layout.TABLE,
                "trays": [
                    {
                        "name": name,
                        "color": list(layout.TRAY_COLORS[name]),
                        "slabs": [{"center": c, "size": s} for c, s in layout.tray_slabs(centre)],
                    }
                    for name, centre in layout.TRAYS.items()
                ],
                "cube": {"size": layout.CUBE, "colors": {k: list(v) for k, v in layout.COLORS.items()}},
                "pickArea": list(layout.PICK_AREA),
                "rule": layout.TRAY_OF,
            },
            "camera": {
                "k": layout.intrinsics().tolist(),
                "camToWorld": layout.camera_pose_cv().tolist(),
                "width": layout.IMG_W,
                "height": layout.IMG_H,
            },
            "links": tree,
            "fkCheck": {"q": q_check.tolist(), "poses": np.round(recording.tree_fk(tree, q_check), 6).tolist()},
            "recording": {
                "fps": recording.FPS,
                "stride": recording.STRIDE,
                "frameCount": int(len(frames)),
                "armScale": recording.ARM_SCALE,
                "fingerScale": recording.FINGER_SCALE,
                "positionScale": recording.POS_SCALE,
                "quaternionScale": recording.QUAT_SCALE,
            },
            "groups": groups,
            "episodes": episodes,
            "policy": {
                "controlHz": round(1 / layout.CONTROL_DT),
                "chunk": 12,
                "imageSize": [layout.IMG_W, layout.IMG_H],
                "demonstrationsCollected": len(demo_meta),
                "demonstrationsSuccessful": len(good),
            }
            | training,
        },
        notes={
            "world": "Right-handed, metres, z up. Origin at the robot base on the table top; x forward (away from the robot), y to the robot's left.",
            "recordings": "recordings.i16 is [frameCount, 16] int16, 15 frames per simulated second. Per frame: 7 arm joint angles × armScale (rad), 2 finger positions × fingerScale (m), cube centre × positionScale (m), cube unit quaternion x y z w × quaternionScale. data.episodes[i] covers frames offset … offset + frames − 1.",
            "links": "data.links is the robot's link tree: pose of link = pose of parent · origin · joint motion (rotation about `axis` by the joint angle, or translation along it), origin = x y z + quaternion x y z w. robot.glb has one node per link with the mesh in the link frame. data.fkCheck is a reference result for one joint vector.",
            "groups": "demo = demonstrations by the scripted expert (with a small random push on the hand, see docs); expert = the same routine without pushes on the test scenes; nN = the policy trained on the first N demonstrations. Every group except demo ran the same test scenes (same seeds, same order).",
            "outcomes": "Judged from simulator ground truth at the end of the episode: success = cube resting in the tray of its colour and released; wrong-tray; dropped = was lifted but did not end in a tray; missed = never lifted; holding = still in the gripper when time ran out (12 simulated seconds).",
            "interval95": "95 % Wilson score interval of the success rate on the test episodes.",
            "camera": "data.camera.k is the 3×3 pinhole matrix in pixels of the 160×120 image; camToWorld is the 4×4 pose of the camera frame (x right, y down, z forward) in the world, row-major.",
            "timing": "Simulator runtime, simulation speed and simulator memory use are intentionally not published.",
        },
        license_notes=f"Robot meshes: {ROBOT['name']}, {ROBOT['url']} at commit {ROBOT['commit']}, {ROBOT['license']}. {ROBOT['notice']} "
        "Table, trays and cube are primitives authored for this demo. No NVIDIA asset is used or shown. The policy was written and trained for this demo; no pretrained weights.",
    )
