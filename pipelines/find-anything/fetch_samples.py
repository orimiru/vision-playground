"""Download the sample photos listed in samples.json into data/raw/find-anything/.

    uv run python pipelines/find-anything/fetch_samples.py

Every entry records its Wikimedia Commons page, author and licence (public domain, CC0 or
CC BY with the attribution kept in the manifest). The 1280 px renditions are fetched; the
pipeline resizes them to 1024 px.
"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
RAW = HERE.parents[1] / "data" / "raw" / "find-anything"


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for s in json.loads((HERE / "samples.json").read_text()):
        dest = RAW / s["file"]
        if dest.exists():
            print("have", dest.name)
            continue
        req = urllib.request.Request(
            s["url"], headers={"User-Agent": "orimiru-sample-fetch/0.1 (static demo sample download)"}
        )
        dest.write_bytes(urllib.request.urlopen(req, timeout=60).read())
        print("fetched", dest.name, dest.stat().st_size)
        time.sleep(2)


if __name__ == "__main__":
    main()
