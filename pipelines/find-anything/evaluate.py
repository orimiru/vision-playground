"""Retrieval evaluation for Find Anything (CPU only, no model is loaded).

    uv run python pipelines/find-anything/evaluate.py [--json outputs/find-anything/eval.json]

Reads data/intermediate/find-anything/<sample>/eval-<encoder>.npz (written by every pipeline run: both
crop embeddings and every prompt template) and the hand-written targets in
eval_relevance.json, and reports for each calibration × crop strategy × text strategy × language:

  hits@1 / hits@3   a top-1 / top-3 region (plain ranking by score) hits a target box
  AUC               P(best score of a correctly found 'present' query > best score of an 'absent' query)
  FP@thr            absent queries whose best region reaches the default threshold
  miss@thr          present queries whose best region stays below it

The relevance file is evaluation-only; nothing here feeds back into published assets.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import fa_adapter  # noqa: E402
import fa_post as fp  # noqa: E402
import pipeline as pl  # noqa: E402

INTERMEDIATE = HERE.parents[1] / "data" / "intermediate" / "find-anything"
REGION = ("masked", "context", "both")
TEXT = ("bare", "template", "ensemble")
CALIB = ("raw", "generic")


def _targets(spec: list) -> list[tuple[list[float], bool]]:
    return [(t["box"], bool(t.get("partOk"))) if isinstance(t, dict) else (t, False) for t in spec]


def is_hit(bbox: list[int], targets: list[tuple[list[float], bool]]) -> bool:
    return any(fp.region_hits_target(bbox, box, min_cover=0.0 if part_ok else 0.25) for box, part_ok in targets)


def auc(pos: list[float], neg: list[float]) -> float:
    """P(best score of a correctly found present query > best score of an absent query)."""
    a, b = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float((a > b).mean() + 0.5 * (a == b).mean())


def evaluate_sample(sample_id: str, queries: list[dict], relevance: dict, cfg: dict, encoder: str) -> dict:
    z = np.load(INTERMEDIATE / sample_id / f"eval-{encoder}.npz")
    bboxes = z["bboxes"].tolist()
    scale, bias = float(z["scale"]), float(z["bias"])
    out: dict = {"regions": len(bboxes), "combos": {}, "perQuery": {}}
    reachable = {
        q["id"]: any(is_hit(b, _targets(relevance[q["id"]])) for b in bboxes) for q in queries if q["id"] in relevance
    }
    out["reachable"] = reachable
    for calib in CALIB:
        for rs in REGION:
            region = pl.pick_region(z["masked"], z["context"], rs)
            for ts in TEXT:
                for lang in pl.LANGS:
                    text = pl.pick_text(z[f"text_{lang}"], ts)
                    if calib == "raw":
                        p = fp.pair_probability(region, text, scale=scale, bias=bias)
                    else:
                        base = fp.generic_baseline(region, z[f"generic_{lang}"], scale=scale)
                        p = fp.match_probability(region, text, scale=scale, baseline=base)
                    h1 = h3 = n = 0
                    best_present, best_absent, best_correct = [], [], []
                    per_q = {}
                    for qi, q in enumerate(queries):
                        order = np.argsort(-p[:, qi])
                        best = float(p[order[0], qi])
                        if q["group"] == "absent":
                            best_absent.append(best)
                            per_q[q["id"]] = {"best": round(best, 3)}
                            continue
                        best_present.append(best)
                        t = _targets(relevance[q["id"]])
                        a = is_hit(bboxes[order[0]], t)
                        b = any(is_hit(bboxes[i], t) for i in order[:3])
                        n, h1, h3 = n + 1, h1 + a, h3 + b
                        if a:
                            best_correct.append(best)
                        per_q[q["id"]] = {"best": round(best, 3), "hit1": bool(a), "hit3": bool(b)}
                    thr = cfg["default_threshold"]
                    out["combos"][f"{calib}/{rs}/{ts}/{lang}"] = {
                        "n": n,
                        "hits1": h1,
                        "hits3": h3,
                        "fpAtThr": int(sum(b >= thr for b in best_absent)),
                        "nAbsent": len(best_absent),
                        "missAtThr": int(sum(b < thr for b in best_present)),
                        "nPresent": len(best_present),
                        "bestCorrect": best_correct,
                        "bestAbsent": best_absent,
                    }
                    if calib == "generic" and rs == cfg["region_strategy"] and ts == cfg["text_strategy"]:
                        out["perQuery"][lang] = per_q
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path)
    ap.add_argument("--encoder", default=fa_adapter.ACTIVE, choices=sorted(fa_adapter.ENCODERS))
    args = ap.parse_args()
    cfg = pl.CONFIG
    queries = json.loads(pl.QUERIES_FILE.read_text())
    relevance = json.loads((HERE / "eval_relevance.json").read_text())
    samples = [s["id"] for s in json.loads((HERE / "samples.json").read_text())]
    res = {s: evaluate_sample(s, queries[s]["queries"], relevance[s], cfg, args.encoder) for s in samples}

    total: dict[str, dict] = {}
    for r in res.values():
        for k, v in r["combos"].items():
            t = total.setdefault(k, {f: ([] if isinstance(x, list) else 0) for f, x in v.items()})
            for f in t:
                t[f] += v[f]
    for t in total.values():
        t["auc"] = round(auc(t.pop("bestCorrect"), t.pop("bestAbsent")), 3)
    for r in res.values():
        for v in r["combos"].values():
            del v["bestCorrect"], v["bestAbsent"]
    print(f"encoder: {args.encoder}")
    print(
        f"published: calibration=generic region={cfg['region_strategy']} text={cfg['text_strategy']} "
        f"threshold={cfg['default_threshold']}"
    )
    print(
        "raw = SigLIP sigmoid(scale*cos + bias); generic = softmax against generic prompts. thr applies to 'generic' rows"
    )
    print(
        "(for 'raw' rows FP/miss use the same number on p, which is not a sensible threshold there — compare AUC instead)"
    )
    print(f"{'calib/region/text/lang':34s} hits@1      hits@3      AUC    FP@thr   miss@thr")
    for k, t in total.items():
        print(
            f"{k:34s} {t['hits1']:2d}/{t['n']} {t['hits1'] / t['n']:.2f}  {t['hits3']:2d}/{t['n']} {t['hits3'] / t['n']:.2f}"
            f"  {t['auc']:.3f}  {t['fpAtThr']:2d}/{t['nAbsent']}    {t['missAtThr']:2d}/{t['nPresent']}"
        )
    for s, r in res.items():
        unreachable = [q for q, ok in r["reachable"].items() if not ok]
        print(f"\n{s}: {r['regions']} regions; targets with no matching region at all: {unreachable or 'none'}")
        for lang in pl.LANGS:
            pq = r["perQuery"][lang]
            miss1 = [q for q, v in pq.items() if v.get("hit1") is False]
            miss3 = [q for q, v in pq.items() if v.get("hit3") is False]
            absent = {q: v["best"] for q, v in pq.items() if "hit1" not in v}
            print(f"  {lang}: top-1 wrong: {miss1 or 'none'}; not in top-3: {miss3 or 'none'}")
            print(f"      best score of absent queries: {absent}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps({"config": cfg, "total": total, "samples": res}, ensure_ascii=False, indent=1) + "\n"
        )


if __name__ == "__main__":
    main()
