"""Download the input photos listed in samples.json into data/raw/image-to-3d/.

    uv run python pipelines/image-to-3d/fetch_samples.py

Every entry records its museum landing page and licence. Only images the Cleveland Museum
of Art publishes under its Open Access policy as CC0 1.0 are listed.
"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
RAW = HERE.parents[1] / "data" / "raw" / "image-to-3d"


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for s in json.loads((HERE / "samples.json").read_text()):
        dest = RAW / s["file"]
        if dest.exists():
            print("have", dest.name)
            continue
        req = urllib.request.Request(s["url"], headers={"User-Agent": "orimiru-sample-fetch/0.1"})
        dest.write_bytes(urllib.request.urlopen(req, timeout=60).read())
        print("fetched", dest.name, dest.stat().st_size)
        time.sleep(1.5)


if __name__ == "__main__":
    main()
