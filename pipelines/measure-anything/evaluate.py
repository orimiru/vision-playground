"""Print the numbers quoted in docs/demos/measure-anything.md from the published assets.

    uv run --no-sync python pipelines/measure-anything/evaluate.py

Mode A: error against ground truth with all sheet markers, and the single-marker ablation.
Mode B: plausibility only — the dataset has no object dimensions, so these are NOT accuracy
figures. The pixel pairs below were picked by eye on the published frames.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import ma_geometry as g  # noqa: E402
import ma_planar as planar  # noqa: E402
import ma_scenes as scenes  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "frontend" / "public" / "demos" / "measure-anything"
SYN = ROOT / "data" / "raw" / "measure-anything" / "synthetic"

PLAUSIBILITY = {
    "rgbd-cabinet": [
        ("cabinet height (near vertical edge)", (360.5, 142.5), (362.5, 296.5)),
        ("cabinet drawer-face width (top edge)", (364.5, 140.5), (450.5, 92.5)),
        ("cabinet side length (top edge)", (354.5, 138.5), (162.5, 70.5)),
    ],
    "rgbd-office": [
        ("keyboard length", (318.5, 216.5), (420.5, 163.5)),
        ("desk front edge, visible part", (95.5, 290.5), (400.5, 425.5)),
    ],
}


def main() -> None:
    cal = planar.calibrate(sorted((SYN / "calibration").glob("view_*.png")), scenes.CHESS_COLS, scenes.CHESS_ROWS, 30.0)
    print(f"calibration: rms {cal['rms']:.3f} px, {cal['views']} views")
    print("  K est ", np.round(cal["K"], 2).tolist(), " true ", scenes.K_TRUE.tolist())
    print("  dist est", np.round(cal["dist"], 4).tolist(), " true ", scenes.DIST_TRUE.tolist())
    for scene in ("desk", "floor"):
        gt = json.loads((SYN / scene / "scene.json").read_text())
        photo = cv2.imread(str(SYN / scene / "photo.png"))
        for ids in (None, [0]):
            s = planar.solve_planar(photo, gt, cal, 1280, 10.0, ids)
            print(f"{scene}: markers {'all four' if ids is None else 'id 0 only'}")
            for r in s["references"]:
                print(
                    f"  {r['id']:14s} true {r['trueValue']:10.1f}  measured {r['measuredValue']:10.1f}  {r['errorPct']:+.2f} %"
                )
    for sample, pairs in PLAUSIBILITY.items():
        m = json.loads((PUBLIC / sample / "manifest.json").read_text())
        d = m["data"]
        depth = np.fromfile(PUBLIC / sample / "depth.u16", dtype="<u2").reshape(
            d["depth"]["height"], d["depth"]["width"]
        )
        k = g.Intrinsics(**d["intrinsics"])
        print(f"{sample}: valid depth {d['depth']['validFraction']:.1%} (plausibility only, no ground truth)")
        for label, a, b in pairs:
            za, zb = g.robust_depth(depth, *a), g.robust_depth(depth, *b)
            if za is None or zb is None:
                print(f"  {label}: no depth at one of the points")
                continue
            pa, pb = g.backproject(*a, za / 1000, k), g.backproject(*b, zb / 1000, k)
            print(f"  {label}: {g.distance(pa, pb) * 100:.1f} cm  (depths {za:.0f} mm, {zb:.0f} mm)")


if __name__ == "__main__":
    main()
