"""Download the source photos and build the before/after pairs + answer keys.

    uv run --no-sync python pipelines/change-detection/fetch_samples.py [--no-download] [--debug]

1. For every source in cd_scenes.SOURCES, ask the Wikimedia Commons API for the exact
   file's licence metadata, refuse anything that is not on the allow-list, download the
   original and check its SHA-1 against the API. → data/raw/change-detection/sources/
   and pipelines/change-detection/sources.json (tracked record of what was verified).
2. Apply each scene's scripted edits (cd_compose.build_pair) → before.png / after.png in
   data/raw/change-detection/<sample>/ and the answer key in
   pipelines/change-detection/ground_truth/<sample>.json (tracked).

No model is involved: the key comes from the edit script alone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cd_compose  # noqa: E402
import cd_scenes  # noqa: E402

RAW = HERE.parents[1] / "data" / "raw" / "change-detection"
DEBUG_DIR = HERE.parents[1] / "outputs" / "change-detection" / "build"
UA = {"User-Agent": "cv-demo-asset-fetch/0.1 (static demo build script)"}
ALLOWED = ("CC0", "Public domain", "CC BY 2.0", "CC BY 2.5", "CC BY 3.0", "CC BY 4.0")


def _get(url: str) -> bytes:
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001 - Commons throttles; retry politely
            print(f"  retry {attempt + 1}: {e}", file=sys.stderr)
            time.sleep(5 * (attempt + 1))
    raise SystemExit(f"download failed: {url}")


def commons_info(title: str) -> dict:
    q = urllib.parse.urlencode(
        {
            "action": "query",
            "titles": title,
            "prop": "imageinfo",
            "iiprop": "url|size|sha1|extmetadata",
            "format": "json",
            "formatversion": "2",
        }
    )
    page = json.loads(_get("https://commons.wikimedia.org/w/api.php?" + q))["query"]["pages"][0]
    if "imageinfo" not in page:
        raise SystemExit(f"{title}: not found on Commons")
    ii = page["imageinfo"][0]
    em = ii["extmetadata"]

    def val(k: str) -> str:
        return re.sub(r"<[^>]+>", "", em.get(k, {}).get("value", "")).strip()

    return {
        "title": title,
        "pageUrl": ii["descriptionurl"],
        "fileUrl": ii["url"].split("?")[0],
        "sha1": ii["sha1"],
        "width": ii["width"],
        "height": ii["height"],
        "license": val("LicenseShortName"),
        "licenseUrl": val("LicenseUrl"),
        "author": re.sub(r"\s+", " ", val("Artist")),
        "credit": val("Credit")[:200],
    }


def fetch_sources(download: bool) -> dict[str, dict]:
    src_dir = RAW / "sources"
    src_dir.mkdir(parents=True, exist_ok=True)
    record_path = HERE / "sources.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else {}
    for key, title in cd_scenes.SOURCES.items():
        dest = src_dir / f"{key}{Path(title).suffix.lower()}"
        if download or key not in record or not dest.exists():
            info = commons_info(title)
            if not info["license"].startswith(ALLOWED):
                raise SystemExit(f"{title}: licence '{info['license']}' is not on the allow-list {ALLOWED}")
            if not dest.exists() or hashlib.sha1(dest.read_bytes()).hexdigest() != info["sha1"]:
                print(f"downloading {title} ({info['license']})")
                data = _get(info["fileUrl"])
                if hashlib.sha1(data).hexdigest() != info["sha1"]:
                    raise SystemExit(f"{title}: SHA-1 mismatch")
                dest.write_bytes(data)
            record[key] = info | {"checkedAt": time.strftime("%Y-%m-%d"), "localFile": dest.name}
            time.sleep(1)
    record = {k: record[k] for k in cd_scenes.SOURCES}
    record_path.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n")
    return record


def canonical(key: str, scene: dict) -> np.ndarray:
    src = next((RAW / "sources").glob(f"{scene['source']}.*"))
    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if "crop" in scene:  # fractions of the source: x, y, w, h
        h, w = img.shape[:2]
        fx, fy, fw, fh = scene["crop"]
        img = img[round(fy * h) : round((fy + fh) * h), round(fx * w) : round((fx + fw) * w)]
    cw = scene["canon_width"]
    img = cv2.resize(img, (cw, round(img.shape[0] * cw / img.shape[1])), interpolation=cv2.INTER_AREA)
    # authoring coordinates include the padding offset: (0, 0) is the padded image's corner
    return cd_compose.pad_plain(img, scene["pad"]) if scene.get("pad") else img


def grid_overlay(img: np.ndarray, step: int = 100) -> np.ndarray:
    out = img.copy()
    for x in range(0, img.shape[1], step):
        cv2.line(out, (x, 0), (x, img.shape[0]), (255, 0, 255), 1)
        cv2.putText(out, str(x), (x + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1, cv2.LINE_AA)
    for y in range(0, img.shape[0], step):
        cv2.line(out, (0, y), (img.shape[1], y), (255, 0, 255), 1)
        cv2.putText(out, str(y), (2, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1, cv2.LINE_AA)
    return out


def draw_key(img: np.ndarray, truth: list[dict]) -> np.ndarray:
    colours = {"added": (80, 220, 80), "removed": (80, 80, 250), "moved": (30, 200, 250), "changed": (240, 120, 240)}
    out = img.copy()
    for t in truth:
        for p in t["parts"]:
            for poly in p["polygons"]:
                cv2.polylines(
                    out, [np.round(np.asarray(poly)).astype(np.int32)], True, colours[t["kind"]], 2, cv2.LINE_AA
                )
            x, y, w, h = p["bbox"]
            cv2.putText(
                out,
                f"{t['id']}:{t['kind']}:{p['role']}",
                (int(x), max(12, int(y) - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                colours[t["kind"]],
                1,
                cv2.LINE_AA,
            )
    return out


def build(debug: bool, only: str | None) -> None:
    for key, scene in cd_scenes.SCENES.items():
        if only and key != only:
            continue
        canon = canonical(key, scene)
        pair = cd_compose.build_pair(canon, scene)
        out = RAW / key
        out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / "before.png"), pair["before"])
        cv2.imwrite(str(out / "after.png"), pair["after"])
        h, w = pair["before"].shape[:2]
        gt = {
            "sampleId": key,
            "provenance": "scripted-edit",
            "note": (
                "Answer key produced by the edit script (cd_scenes.py + cd_compose.py) that created this pair "
                "from one real photo. No model output is involved. Coordinates: 'before' photo pixels, origin "
                "top-left corner, bbox = [x, y, w, h]."
            ),
            "imageSize": [w, h],
            "homographyAfterToBefore": [[round(float(v), 9) for v in row] for row in pair["h_after_to_before"]],
            "homographyConvention": "row-major 3x3, maps after-photo pixel (x, y, 1) to before-photo pixel; pixel centres at +0.5",
            "changes": pair["truth"],
        }
        (HERE / "ground_truth").mkdir(exist_ok=True)
        (HERE / "ground_truth" / f"{key}.json").write_text(
            json.dumps(gt, ensure_ascii=False, separators=(",", ":")) + "\n"
        )
        print(f"{key}: canonical {canon.shape[1]}x{canon.shape[0]}, {len(pair['truth'])} changes")
        if debug:
            DEBUG_DIR.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(DEBUG_DIR / f"{key}_canon_grid.jpg"), grid_overlay(canon), [cv2.IMWRITE_JPEG_QUALITY, 88])
            cv2.imwrite(
                str(DEBUG_DIR / f"{key}_before_key.jpg"),
                draw_key(pair["before"], pair["truth"]),
                [cv2.IMWRITE_JPEG_QUALITY, 88],
            )
            cv2.imwrite(str(DEBUG_DIR / f"{key}_after.jpg"), pair["after"], [cv2.IMWRITE_JPEG_QUALITY, 88])
            cv2.imwrite(str(DEBUG_DIR / f"{key}_after_canon.jpg"), pair["after_canon"], [cv2.IMWRITE_JPEG_QUALITY, 88])
            cv2.imwrite(
                str(DEBUG_DIR / f"{key}_before_canon.jpg"), pair["before_canon"], [cv2.IMWRITE_JPEG_QUALITY, 88]
            )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--no-download", action="store_true", help="reuse files already in data/raw (still verifies new ones)"
    )
    ap.add_argument(
        "--debug", action="store_true", help="write grids and key overlays to outputs/change-detection/build"
    )
    ap.add_argument("--only")
    a = ap.parse_args()
    fetch_sources(download=not a.no_download)
    build(a.debug, a.only)
    return 0


if __name__ == "__main__":
    sys.exit(main())
