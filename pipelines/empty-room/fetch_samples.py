"""Download the sample photos listed in samples.json into data/raw/empty-room/.

    uv run python pipelines/empty-room/fetch_samples.py

Every entry records its landing page, author and licence (CC0 / public domain only).
Wikimedia throttles anonymous clients: requests are spaced out and retried with back-off.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
RAW = HERE.parents[1] / "data" / "raw" / "empty-room"
UA = "orimiru-sample-fetch/0.1 (static demo sample download; python-urllib)"


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for s in json.loads((HERE / "samples.json").read_text()):
        dest = RAW / s["file"]
        if dest.exists():
            print("have", dest.name)
            continue
        for attempt in range(5):
            try:
                req = urllib.request.Request(s["url"], headers={"User-Agent": UA})
                dest.write_bytes(urllib.request.urlopen(req, timeout=60).read())
                print("fetched", dest.name, dest.stat().st_size)
                break
            except urllib.error.HTTPError as e:
                print(f"  {dest.name}: HTTP {e.code}, retrying")
                time.sleep(20 * (attempt + 1))
        else:
            raise SystemExit(f"could not fetch {s['url']}")
        time.sleep(2)


if __name__ == "__main__":
    main()
