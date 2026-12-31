"""Download the source videos listed in samples.json into data/raw/video-manual/.

    uv run python pipelines/video-manual/fetch_samples.py

Each entry records its Wikimedia Commons page, author, licence and SHA-1; the download is
verified against the SHA-1. Only CC0 / CC BY files are listed, and only when the licence
was confirmed at the source (see docs/demos/video-manual.md for what was read, and when).
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
RAW = HERE.parents[1] / "data" / "raw" / "video-manual"


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for s in json.loads((HERE / "samples.json").read_text()):
        dest = RAW / s["file"]
        if not dest.exists():
            req = urllib.request.Request(s["url"], headers={"User-Agent": "orimiru-sample-fetch/0.1 (python-urllib)"})
            dest.write_bytes(urllib.request.urlopen(req, timeout=300).read())
            print("fetched", dest.name, dest.stat().st_size)
            time.sleep(2)
        sha1 = hashlib.sha1(dest.read_bytes()).hexdigest()  # noqa: S324 - integrity check against Commons metadata
        if sha1 != s["sha1"]:
            raise SystemExit(f"{dest.name}: SHA-1 {sha1} does not match the recorded {s['sha1']}")
        print("ok", dest.name)


if __name__ == "__main__":
    main()
