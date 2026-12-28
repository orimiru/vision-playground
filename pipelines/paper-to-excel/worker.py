"""OCR worker for Paper to Excel. Runs in this folder's own uv environment (PaddleOCR on CPU):

    uv run --project pipelines/paper-to-excel python pipelines/paper-to-excel/worker.py \
        page --image rectified.png --out ocr.json
    ... worker.py crops --image rectified.png --boxes boxes.json --out crops.json

`page`  : layout detection (table regions) + full-page text detection and recognition.
`crops` : text detection + recognition inside given boxes [[x0,y0,x1,y1], ...] (used to
          re-read cells whose text line was merged with a neighbour).

All coordinates in the output are pixels of the input image (origin top-left).
Model weights are downloaded from Hugging Face (PaddlePaddle organisation) into
models/paddlex/ at the revisions pinned in models.json; nothing leaves this machine.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
MODEL_HOME = REPO_ROOT / "models" / "paddlex"

os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(MODEL_HOME))
os.environ.setdefault("PADDLE_PDX_MODEL_SOURCE", "huggingface")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("HF_HOME", str(REPO_ROOT / "models" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only: never touch the shared GPU from here

MODELS = json.loads((HERE / "models.json").read_text())


def ensure_models() -> dict[str, str]:
    """Download each model at its pinned Hugging Face revision; return name -> local dir."""
    from huggingface_hub import snapshot_download

    dirs = {}
    for m in MODELS:
        local = MODEL_HOME / "pinned" / f"{m['name']}@{m['revision'][:12]}"
        if not (local / "inference.yml").is_file():
            snapshot_download(repo_id=m["repo"], revision=m["revision"], local_dir=local)
        dirs[m["name"]] = str(local)
    return dirs


def _name(role: str) -> str:
    return next(m["name"] for m in MODELS if m["role_key"] == role)


def make_ocr(dirs: dict[str, str]):
    from paddleocr import PaddleOCR

    det, rec = _name("text-detection"), _name("text-recognition")
    return PaddleOCR(
        text_detection_model_name=det,
        text_detection_model_dir=dirs[det],
        text_recognition_model_name=rec,
        text_recognition_model_dir=dirs[rec],
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        device="cpu",
        enable_mkldnn=False,  # paddlepaddle 3.3.1 + oneDNN fails on these graphs (PIR attribute bug)
    )


_CC = None


def japanize(text: str) -> str:
    """Map characters that do not exist in Japanese (outside JIS X 0208) to their Japanese form.

    PP-OCRv5 is a joint Chinese/Japanese recogniser and sometimes outputs the simplified
    Chinese shape of a kanji (单 for 単, 额 for 額). Only characters that Shift_JIS cannot
    encode are touched, one by one, via OpenCC simplified → traditional → Japanese shinjitai,
    and only when the result is a single JIS character. Everything else is left as read.
    """
    global _CC
    if _CC is None:
        import opencc

        _CC = (opencc.OpenCC("s2t"), opencc.OpenCC("t2jp"))
    out = []
    for ch in text:
        if ord(ch) < 0x3400 or ch.encode("shift_jis", "ignore"):
            out.append(ch)
            continue
        conv = _CC[1].convert(_CC[0].convert(ch))
        out.append(conv if len(conv) == 1 and conv.encode("shift_jis", "ignore") else ch)
    return "".join(out)


def _lines(res, dx: float = 0.0, dy: float = 0.0) -> list[dict]:
    out = []
    for text, score, poly in zip(res["rec_texts"], res["rec_scores"], res["rec_polys"], strict=True):
        out.append(
            {
                "text": japanize(text),
                "rawText": text,
                "score": round(float(score), 4),
                "poly": [[round(float(x) + dx, 1), round(float(y) + dy, 1)] for x, y in poly],
            }
        )
    return out


def cmd_page(a) -> dict:
    import cv2
    from paddleocr import LayoutDetection

    dirs = ensure_models()
    img = cv2.imread(a.image)
    t0 = time.perf_counter()
    layout_name = _name("layout")
    layout = LayoutDetection(model_name=layout_name, model_dir=dirs[layout_name], device="cpu", enable_mkldnn=False)
    ocr = make_ocr(dirs)
    t_load = time.perf_counter() - t0
    t0 = time.perf_counter()
    regions = [
        {
            "label": b["label"],
            "score": round(float(b["score"]), 4),
            "bbox": [round(float(v), 1) for v in b["coordinate"]],
        }
        for b in layout.predict(img)[0]["boxes"]
    ]
    t_layout = time.perf_counter() - t0
    t0 = time.perf_counter()
    lines = _lines(ocr.predict(img)[0])
    t_ocr = time.perf_counter() - t0
    return {
        "image": {"width": img.shape[1], "height": img.shape[0]},
        "layout": regions,
        "lines": lines,
        "timing": {"loadSec": round(t_load, 2), "layoutSec": round(t_layout, 2), "ocrSec": round(t_ocr, 2)},
    }


def cmd_crops(a) -> dict:
    import cv2

    dirs = ensure_models()
    img = cv2.imread(a.image)
    boxes = json.loads(Path(a.boxes).read_text())
    ocr = make_ocr(dirs)
    t0 = time.perf_counter()
    results = []
    pad = 6
    for x0, y0, x1, y1 in boxes:
        # inset by the ruling so the cell border is not read as a character, then pad with white
        crop = img[int(y0) + pad : int(y1) - pad, int(x0) + pad : int(x1) - pad]
        if crop.size == 0:
            results.append([])
            continue
        crop = cv2.copyMakeBorder(crop, 24, 24, 24, 24, cv2.BORDER_REPLICATE)
        results.append(_lines(ocr.predict(crop)[0], dx=x0 + pad - 24, dy=y0 + pad - 24))
    return {"crops": results, "timing": {"ocrSec": round(time.perf_counter() - t0, 2)}}


def versions() -> dict:
    from importlib.metadata import version

    return {p: version(p) for p in ("paddlepaddle", "paddleocr", "paddlex", "opencc")}


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pg = sub.add_parser("page")
    pg.add_argument("--image", required=True)
    pg.add_argument("--out", required=True)
    cr = sub.add_parser("crops")
    cr.add_argument("--image", required=True)
    cr.add_argument("--boxes", required=True)
    cr.add_argument("--out", required=True)
    a = p.parse_args()
    result = cmd_page(a) if a.cmd == "page" else cmd_crops(a)
    result["versions"] = versions()
    result["device"] = "cpu"
    Path(a.out).write_text(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
