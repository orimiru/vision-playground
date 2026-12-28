"""Render the Mode A inputs into data/raw/measure-anything/synthetic/ (deterministic).

    uv run --no-sync python pipelines/measure-anything/generate_synthetic.py

Writes calibration/view_XX.png (chessboard photos from the same virtual camera),
<scene>/photo.png and <scene>/scene.json (ground truth: camera, object corners, known
lengths). The pipeline detects everything from the PNGs; scene.json is used only to
evaluate the error, to list known reference lengths, and for the desk outline.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent))
import ma_render as render  # noqa: E402
import ma_scenes as scenes  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "data" / "raw" / "measure-anything" / "synthetic"


def main() -> None:
    cal = OUT / "calibration"
    cal.mkdir(parents=True, exist_ok=True)
    cams = [] if "--scenes-only" in sys.argv else scenes.calibration_cameras()
    for i, cam in enumerate(cams):
        img = render.render_chessboard(cam, scenes.CHESS_COLS, scenes.CHESS_ROWS, scenes.CHESS_SQUARE, seed=100 + i)
        cv2.imwrite(str(cal / f"view_{i:02d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        print("calibration view", i, flush=True)
    for name, build in scenes.SCENES.items():
        scene, cam, extra = build()
        d = OUT / name
        d.mkdir(exist_ok=True)
        img = render.render(scene, cam)
        cv2.imwrite(str(d / "photo.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        sheet = extra["sheet"]
        gt = {
            "note": (
                "Ground truth of a rendered scene. World frame: mm, plane z=0. Pixels: OpenCV "
                "integer-centre convention."
            ),
            "camera": {
                "width": cam.width,
                "height": cam.height,
                "K": cam.k.tolist(),
                "dist": cam.dist.tolist(),
                "R": cam.r.tolist(),
                "t": cam.t.tolist(),
            },
            "aruco": {
                "dictionary": render.ARUCO_DICT_NAME,
                "markerSizeMm": sheet.params["marker"],
                "sheetLayoutMm": {str(k): list(v) for k, v in sheet.params["layout"].items()},
            },
            "planeExtentMm": scene.extent,
            "objects": [
                {"name": o.name, "kind": o.kind, "sizeMm": [o.w, o.h], "cornersMm": o.corners().tolist()}
                for o in scene.objects
            ],
            "references": extra["references"],
            "render": {
                "supersampling": 3,
                "patchPxPerMm": 3.0,
                "blurSigmaPx": 0.8,
                "readNoiseSigma": 2.0,
                "shotNoise": "var += 0.03*I",
                "seed": scene.seed,
            },
        }
        (d / "scene.json").write_text(json.dumps(gt, indent=1, ensure_ascii=False) + "\n")
        print("scene", name, img.shape, flush=True)


if __name__ == "__main__":
    main()
