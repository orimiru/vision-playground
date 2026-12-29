"""Fetch the VisA dataset (CC BY 4.0) into data/raw/anomaly-inspect/ and check it.

    uv run --no-sync python pipelines/anomaly-inspect/fetch_samples.py

What it does (all recorded in samples.json next to this file):
1. downloads the archive named there and checks its SHA-256;
2. extracts it into its own folder;
3. downloads the publisher's split file (1cls.csv) from the publisher's GitHub repository
   at a pinned commit and requires the archive's copy to be byte-identical;
4. requires the archive to contain the publisher's LICENSE-DATASET (CC BY 4.0 text) and
   every image and mask the split file names.

Nothing here is published: the pipeline publishes a few dozen downsized images per category.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / "data" / "raw" / "anomaly-inspect"
UA = {"User-Agent": "cv-demo-asset-fetch/0.1 (static demo build script)"}


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 22):
            f.write(chunk)
    tmp.rename(dest)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    meta = json.loads((HERE / "samples.json").read_text())
    dl = meta["download"]
    archive = RAW / "dl" / "visa.zip"
    if not archive.is_file():
        print("downloading", dl["url"])
        _download(dl["url"], archive)
    digest = _sha256(archive)
    if digest != dl["sha256"]:
        sys.exit(f"archive SHA-256 mismatch: {digest}")
    print("archive ok", archive.stat().st_size, "bytes")

    root = RAW / "visa" / dl["root"]
    if not (root / "split_csv" / "1cls.csv").is_file():
        with zipfile.ZipFile(archive) as z:
            bad = [n for n in z.namelist() if n.startswith("/") or ".." in Path(n).parts]
            if bad:
                sys.exit(f"unsafe path in archive: {bad[0]}")
            z.extractall(RAW / "visa")

    official = RAW / "meta" / "1cls.csv"
    if not official.is_file():
        _download(dl["splitCsv"], official)
    if official.read_bytes() != (root / "split_csv" / "1cls.csv").read_bytes():
        sys.exit("split file in the archive differs from the publisher's")
    if "Attribution 4.0 International" not in (root / "LICENSE-DATASET").read_text()[:200]:
        sys.exit("LICENSE-DATASET is not the CC BY 4.0 text")

    with open(official, newline="") as f:
        rows = list(csv.DictReader(f))
    missing = [r[k] for r in rows for k in ("image", "mask") if r[k] and not (root / r[k]).is_file()]
    if missing:
        sys.exit(f"{len(missing)} files named by the split are missing, e.g. {missing[0]}")
    print(f"verified: {len(rows)} images, split identical to the publisher's, licence file present")


if __name__ == "__main__":
    main()
