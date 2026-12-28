"""Download the sample photos listed in samples.json into data/raw/count-anything/.

    uv run python pipelines/count-anything/fetch_samples.py

Every entry records its landing page and licence; only CC0 / public-domain photos are listed.
"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
RAW = HERE.parents[1] / "data" / "raw" / "count-anything"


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
        time.sleep(1)


if __name__ == "__main__":
    main()
