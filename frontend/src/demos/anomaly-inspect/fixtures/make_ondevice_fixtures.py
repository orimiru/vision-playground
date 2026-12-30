"""Reference numbers for the on-device mode, computed in Python (CPU).

    cd frontend/src/demos/anomaly-inspect/fixtures
    uv run --no-project --with onnxruntime==1.32.0 --with numpy --with pillow python make_ondevice_fixtures.py

Writes
- ondevice-logic.json      small synthetic case for ownLogic.test.ts (no model involved);
- ondevice-reference.json  for frontend/e2e/anomaly-inspect.spec.ts: with the shipped model and the
  demo's own published photos (VisA, CC BY 4.0, already on the site), four good photos per product are
  registered and the other twenty are checked. The browser must reproduce these scores.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import ondevice_ref as ref
from PIL import Image

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parents[3] / "public" / "demos" / "anomaly-inspect"
SAMPLES = ["chewinggum", "pcb4", "capsules", "cashew"]
REGISTER = (0, 3, 6, 9)  # of the 12 published good photos, in published order


def auroc(scores: list[float], labels: list[bool]) -> float:
    pos = [s for s, d in zip(scores, labels, strict=True) if d]
    neg = [s for s, d in zip(scores, labels, strict=True) if not d]
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def logic_fixture() -> dict:
    rng = np.random.default_rng(7)
    dim, shapes = 8, [(5, 4), (4, 4), (6, 3)]
    hidden = [rng.standard_normal((1 + gw * gh, dim)).astype(np.float32) for gw, gh in shapes]
    toks = [h[1:] / np.linalg.norm(h[1:], axis=1, keepdims=True) for h in hidden]
    sim = toks[0] @ toks[1].T
    query = rng.standard_normal((1 + 20, dim)).astype(np.float32)
    q = query[1:] / np.linalg.norm(query[1:], axis=1, keepdims=True)
    dist = ref.distances(q, toks)
    loo = ref.leave_one_out(toks)
    sizes = [(512, 427), (1024, 768), (768, 1024), (1024, 576), (20, 40), (1024, 683), (640, 640), (1000, 667), (427, 512), (900, 600)]
    return {
        "dim": dim,
        "hidden": [np.round(h, 6).ravel().tolist() for h in hidden],
        "patches": [gw * gh for gw, gh in shapes],
        "tokens0": toks[0].ravel().tolist(),
        "pair01": {"aBest": sim.max(1).tolist(), "bBest": sim.max(0).tolist()},
        "queryHidden": np.round(query, 6).ravel().tolist(),
        "queryDistances": dist.tolist(),
        "queryScore": ref.image_score(dist),
        "leaveOneOut": loo,
        "defaultThreshold": ref.default_threshold(loo),
        "imageScore": [{"n": n, "score": ref.image_score(np.linspace(0, 1, n) ** 2)} for n in (1, 50, 150, 250, 1024, 1376, 1536)],
        "geometry": [{"size": [w, h], "crop": list(ref.crop_for(w, h)), "grid": list(ref.grid_for(*ref.crop_for(w, h)[2:]))} for w, h in sizes],
    }


def reference() -> dict:
    sess = ref.session()
    out: dict = {"model": "dinov2-small-int8.onnx", "register": list(REGISTER), "samples": {}}
    for sample in SAMPLES:
        items = json.loads((PUBLIC / sample / "items.json").read_text())["items"]
        manifest = json.loads((PUBLIC / sample / "manifest.json").read_text())

        def toks(key: str, sample: str = sample, manifest: dict = manifest) -> np.ndarray:
            return ref.tokens(sess, ref.working_copy(Image.open(PUBLIC / sample / manifest["assets"][key]["path"])))[0]

        goods = [it["file"] for it in items if not it["defect"]]
        registered = [goods[i] for i in REGISTER]
        bank = [toks(k) for k in registered]
        loo = ref.leave_one_out(bank)
        thr = ref.default_threshold(loo)
        checks = []
        for it in items:
            if it["file"] in registered:
                continue
            raw = ref.image_score(ref.distances(toks(it["file"]), bank))
            checks.append({"file": it["file"], "path": manifest["assets"][it["file"]]["path"], "defect": it["defect"], "raw": round(raw, 6), "published": it["score"]})
        with Image.open(PUBLIC / sample / manifest["assets"][registered[0]]["path"]) as im:
            grid = list(ref.grid_for(*ref.crop_for(*im.size)[2:]))
        out["samples"][sample] = {
            "registered": [{"file": k, "path": manifest["assets"][k]["path"], "loo": round(v, 6)} for k, v in zip(registered, loo, strict=True)],
            "thresholdRaw": round(thr, 6),
            "grid": grid,
            "checks": checks,
            "auroc": round(auroc([c["raw"] for c in checks], [c["defect"] for c in checks]), 4),
            "aboveThreshold": {"defect": sum(c["defect"] and c["raw"] >= thr for c in checks), "good": sum((not c["defect"]) and c["raw"] >= thr for c in checks)},
        }
        s = out["samples"][sample]
        print(sample, "grid", grid, "thr", s["thresholdRaw"], "auroc", s["auroc"], "above", s["aboveThreshold"], "of", sum(c["defect"] for c in checks), "defective /", sum(not c["defect"] for c in checks), "good")
    return out


if __name__ == "__main__":
    (HERE / "ondevice-logic.json").write_text(json.dumps(logic_fixture()) + "\n")
    (HERE / "ondevice-reference.json").write_text(json.dumps(reference(), indent=1) + "\n")
