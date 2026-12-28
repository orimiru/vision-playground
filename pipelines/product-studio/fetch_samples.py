"""Download the sample photos listed in samples.json into data/raw/product-studio/.

    uv run python pipelines/product-studio/fetch_samples.py

All photos come from StockSnap (https://stocksnap.io), whose photo pages state "CC0" per
image (public-domain dedication, no attribution required; https://stocksnap.io/license).
The full-resolution file is served by the page's own "Free Download" form, so this script
does what the button does: load the photo page, read the form's CSRF token, submit it.
It also checks that the page still says CC0 and names the author recorded in samples.json,
and refuses to save the file otherwise.
"""

from __future__ import annotations

import http.cookiejar
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
RAW = HERE.parents[1] / "data" / "raw" / "product-studio"
UA = "Mozilla/5.0 (X11; Linux x86_64) orimiru-sample-fetch/0.1"


def fetch(slug: str, author: str, dest: Path) -> None:
    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    opener.addheaders = [("User-Agent", UA)]
    page = f"https://stocksnap.io/photo/{slug}"
    html = opener.open(page, timeout=60).read().decode("utf-8", "ignore")
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))
    m = re.search(r"Free Stock Image\s+(.*?)\s+\d+ Views.*?\d+ x \d+ px.*?(CC0)", text)
    if not m or m.group(1).strip() != author:
        raise SystemExit(f"{slug}: page no longer states 'CC0' by '{author}' — check the licence by hand")
    csrf = re.search(r'name="_csrf" value="([^"]+)"', html)
    pid = re.search(r'name="photoId" value="([^"]+)"', html)
    if not csrf or not pid:
        raise SystemExit(f"{slug}: download form not found")
    data = urllib.parse.urlencode({"_csrf": csrf.group(1), "photoId": pid.group(1)}).encode()
    req = urllib.request.Request("https://stocksnap.io/photo/download", data=data, headers={"Referer": page})
    body = opener.open(req, timeout=300).read()
    if body[:3] != b"\xff\xd8\xff":
        raise SystemExit(f"{slug}: download is not a JPEG")
    dest.write_bytes(body)
    print("fetched", dest.name, len(body))


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for s in json.loads((HERE / "samples.json").read_text()):
        dest = RAW / s["file"]
        if dest.exists():
            print("have", dest.name)
            continue
        fetch(s["stocksnapId"], s["source"]["author"], dest)
        time.sleep(2)


if __name__ == "__main__":
    main()
