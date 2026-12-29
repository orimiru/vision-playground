"""Generate the load-rate inputs. Each scene is seen by three depth cameras: A, an oblique
overview that also takes the colour image, and B and C above opposite corners of the container. Per camera: a noisy depth
image of the loaded container and one of the same container empty (for calibration); plus
scene.json with the ground truth. CPU only, about a minute per scene.

    uv run --no-sync python pipelines/load-rate/generate_scenes.py [scene-id ...]

Writes data/raw/load-rate/<scene>/{color.png, depth_{a,b,c}.png, empty_{a,b,c}.png,
scene.json}. Depth PNGs: uint16 millimetres along the optical axis, 0 = no reading.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import lr_geometry as g
import lr_render as rd
import lr_scenes as sc
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "data" / "raw" / "load-rate"
COLOR_SCALE = 2  # colour image is rendered at 1280 x 960, registered to the 640 x 480 depth


def simulate(kind: str, seed: int, target_fill: float, style: str, *, color: bool = False) -> dict:
    """Build one scene and 'capture' it. Returns arrays and the scene description."""
    c = sc.CONTAINERS[kind]
    rng = np.random.default_rng(seed)
    items = sc.load_items(c, rng, target_fill, style)
    walls = sc.container_prims(c)
    cargo = sc.cargo_prims(items, rng)
    k = sc.intrinsics(c)
    noise_rng = np.random.default_rng(seed + 100_000)
    refs = sc.reference_points(c)
    cams, depths, empties, poses = [], [], [], []
    for ci in range(3):
        r, t = sc.camera(c, ci)
        eye = -r.T @ t
        depths.append(rd.sensor_depth(rd.render_depth(walls + cargo, k, r, t), noise_rng))
        empties.append(rd.sensor_depth(rd.render_depth(walls, k, r, t), noise_rng))
        # "The installer marks the reference points once in each image": the true projections of
        # the points this camera can see in the empty container, with up to 1 px of error.
        to_ref = refs - eye
        dist = np.linalg.norm(to_ref, axis=1)
        visible = ~rd.occluded(eye, to_ref, walls, 1.0 - 0.02 / dist.min())
        px = g.project(refs @ r.T + t, k)
        visible &= (px[:, 0] > 2) & (px[:, 0] < k.width - 2) & (px[:, 1] > 2) & (px[:, 1] < k.height - 2)
        px = px + noise_rng.uniform(-1.0, 1.0, px.shape)
        cams.append(
            {
                "name": "ABC"[ci],
                "intrinsics": {"fx": k.fx, "fy": k.fy, "cx": k.cx, "cy": k.cy, "width": k.width, "height": k.height},
                "references": [
                    {"point": refs[i].tolist(), "pixel": np.round(px[i], 2).tolist()} for i in np.nonzero(visible)[0]
                ],
            }
        )
        poses.append({"R": r.tolist(), "t": t.tolist()})
    boxes = [it.box for it in items]
    capacity = c.length * c.width * c.limit
    scene = {
        "container": {"kind": c.kind, "length": c.length, "width": c.width, "limit": c.limit, "cell": c.cell},
        "cameras": cams,
        "seed": seed,
        "targetFill": target_fill,
        "style": style,
        "noise": rd.NOISE,
        "truth": {
            "cameras": poses,
            "boxes": sc.items_to_json(items),
            "boxVolume": g.boxes_volume(boxes, c.limit),
            "capacity": capacity,
            "volumeFill": g.boxes_volume(boxes, c.limit) / capacity,
        },
    }
    out = {"scene": scene, "depth": depths, "empty": empties}
    if color:
        r, t = sc.camera(c, 0)
        light = (c.length / 2 + 0.8, c.width / 2 - 0.9, 4.6)
        out["color"] = rd.render_color(
            walls + cargo,
            k.scaled(COLOR_SCALE),
            r,
            t,
            np.random.default_rng(seed + 7),
            light=light,
            supersample=int(os.environ.get("LR_SUPERSAMPLE", "3")),
        )
    return out


def main(ids: list[str]) -> None:
    for sid in ids or list(sc.SCENES):
        kind, seed, fill, style = sc.SCENES[sid]
        res = simulate(kind, seed, fill, style, color=True)
        d = ROOT / sid
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / "color.png"), cv2.cvtColor(res["color"], cv2.COLOR_RGB2BGR))
        for ci, name in enumerate("abc"):
            cv2.imwrite(str(d / f"depth_{name}.png"), res["depth"][ci])
            cv2.imwrite(str(d / f"empty_{name}.png"), res["empty"][ci])
        (d / "scene.json").write_text(json.dumps(res["scene"], indent=1))
        tr = res["scene"]["truth"]
        print(f"{sid}: {len(tr['boxes'])} boxes, true volume fill {tr['volumeFill'] * 100:.1f} % -> {d}")


if __name__ == "__main__":
    main(sys.argv[1:])
