"""Accuracy of the fill-rate estimate over many random scenes (geometry only, CPU).

    uv run --no-sync python pipelines/load-rate/evaluate.py [scenes-per-container] [first-seed] [--gaps=lo,hi]

Seeds 1000+ are used, which are not the seeds of the published scenes and were not used to
choose any parameter of lr_estimate.PARAMS (those were set on seeds 0-99).
Writes data/raw/load-rate/evaluation.json (an input of the pipeline) and prints a table.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import lr_estimate as est
import lr_geometry as g
import lr_scenes as sc
import numpy as np
from generate_scenes import simulate

OUT = Path(__file__).resolve().parents[2] / "data" / "raw" / "load-rate"


def run_one(kind: str, seed: int, fill: float, style: str) -> dict:
    res = simulate(kind, seed, fill, style)
    s = res["scene"]
    c = s["container"]
    ks = [g.Intrinsics(**cam["intrinsics"]) for cam in s["cameras"]]
    cals = [
        est.calibrate(res["empty"][i], ks[i], cam["references"], c["length"], c["width"])
        for i, cam in enumerate(s["cameras"])
    ]
    mc = est.MEASURE_CAMERAS
    e = est.estimate(
        [res["depth"][i] for i in mc],
        [res["empty"][i] for i in mc],
        [ks[i] for i in mc],
        [cals[i] for i in mc],
        c["length"],
        c["width"],
        c["limit"],
        c["cell"],
    )
    boxes = sc.boxes_from_json(s["truth"]["boxes"])
    truth_map = g.true_height_map(boxes, c["length"], c["width"], c["cell"])
    return {
        "kind": kind,
        "seed": seed,
        "style": style,
        "boxes": len(boxes),
        "truth": s["truth"]["volumeFill"] * 100,
        "estimate": e["volumeFill"] * 100,
        "error": (e["volumeFill"] - s["truth"]["volumeFill"]) * 100,
        "floorTruth": g.floor_fill(truth_map, 0.05) * 100,
        "floorEstimate": g.floor_fill(e["height"], 0.05) * 100,
        "seen": float(e["seen"].mean() * 100),
        "planeRmsMm": max(cal["planeRmsMm"] for cal in cals),
    }


def main(n: int, seed0: int = 1000) -> None:
    rows = []
    for kind in sc.CONTAINERS:
        for i in range(n):
            rng = np.random.default_rng(seed0 + i)
            fill = float(rng.uniform(0.1, 0.95))
            style = "front" if rng.uniform() < 0.5 else "layer"
            rows.append(run_one(kind, seed0 + i, fill, style))
            r = rows[-1]
            print(
                f"{kind:6s} seed {r['seed']} {style:5s} boxes {r['boxes']:3d}  truth {r['truth']:5.1f}  est {r['estimate']:5.1f}"
                f"  err {r['error']:+5.2f} pt  floor {r['floorTruth']:5.1f}/{r['floorEstimate']:5.1f}  seen {r['seen']:5.1f} %",
                flush=True,
            )
    summary = {}
    for kind in [*sc.CONTAINERS, "all"]:
        sel = [r for r in rows if kind in ("all", r["kind"])]
        err = np.array([r["error"] for r in sel])
        ferr = np.array([r["floorEstimate"] - r["floorTruth"] for r in sel])
        summary[kind] = {
            "scenes": len(sel),
            "meanAbsErrorPt": round(float(np.abs(err).mean()), 2),
            "maxAbsErrorPt": round(float(np.abs(err).max()), 2),
            "biasPt": round(float(err.mean()), 2),
            "floorMeanAbsErrorPt": round(float(np.abs(ferr).mean()), 2),
            "floorMaxAbsErrorPt": round(float(np.abs(ferr).max()), 2),
        }
        print(kind, summary[kind])
    if seed0 == 1000:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "evaluation.json").write_text(json.dumps({"seed0": seed0, "summary": summary, "scenes": rows}, indent=1))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--gaps=")]
    for a in sys.argv[1:]:
        if a.startswith("--gaps="):  # ablation: clearance between stacks in metres, e.g. --gaps=0.02,0.04
            sc.GAPS = tuple(float(v) for v in a.split("=")[1].split(","))
    # the published statistics come only from the default run (seed 1000, default gaps)
    main(int(args[0]) if args else 20, int(args[1]) if len(args) > 1 else (1000 if sc.GAPS == (0.002, 0.005) else 2000))
