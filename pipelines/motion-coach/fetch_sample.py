"""Fetch and cut the Motion Coach sample clips (reproducible, no GPU, no model).

    uv run --with imageio-ffmpeg python pipelines/motion-coach/fetch_sample.py

Downloads the files listed in samples.json from Wikimedia Commons into
data/raw/motion-coach/ (git-ignored), verifies their SHA-1 against the value Commons
reports, and cuts and crops each to a short, lightly compressed H.264 master (30 fps, no audio).
These masters still show the face; `pipeline.py` estimates the pose on them, blurs the
face, removes the clothing wordmark and encodes the clips that are published.

ffmpeg is taken from $ORIMIRU_FFMPEG, then PATH, then the imageio-ffmpeg wheel.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / "data" / "raw" / "motion-coach"
USER_AGENT = "orimiru-playground-fetch/0.1 (static demo asset download; python-urllib)"


def ffmpeg_exe() -> str:
    exe = os.environ.get("ORIMIRU_FFMPEG") or shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
    except ImportError:
        raise SystemExit("ffmpeg not found: run with `uv run --with imageio-ffmpeg python ...`") from None
    return imageio_ffmpeg.get_ffmpeg_exe()


def sha1(path: Path) -> str:
    h = hashlib.sha1()  # noqa: S324 - integrity check against the hash Commons publishes
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, expected_sha1: str) -> None:
    if dest.is_file() and sha1(dest) == expected_sha1:
        print(f"ok (cached)  {dest.name}")
        return
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=120) as r:  # noqa: S310 - fixed https URL
                dest.write_bytes(r.read())
            break
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(15 * (attempt + 1))  # Commons rate limit
    else:
        raise SystemExit(f"rate limited: {url}")
    got = sha1(dest)
    if got != expected_sha1:
        dest.unlink()
        raise SystemExit(f"{dest.name}: sha1 {got} != expected {expected_sha1}")
    print(f"downloaded   {dest.name}")


def transcode(ff: str, src: Path, dest: Path, clip: dict) -> None:
    filters = []
    if clip.get("crop"):
        filters.append(f"crop={clip['crop']}")
    if clip.get("scale", 1) != 1:
        s = clip["scale"]
        # even dimensions are required for yuv420p
        filters.append(f"scale=trunc(iw*{s}/2)*2:trunc(ih*{s}/2)*2:flags=lanczos")
    filters.append("fps=30")
    cmd = [
        ff, "-v", "error", "-y",
        "-ss", str(clip["start"]), "-to", str(clip["end"]), "-i", str(src),  # re-encoding: frame-accurate
        "-vf", ",".join(filters),
        "-an", "-c:v", "libx264", "-profile:v", "main", "-pix_fmt", "yuv420p",
        "-preset", "slow", "-crf", "14", "-g", "30", "-movflags", "+faststart",
        str(dest),
    ]  # fmt: skip
    subprocess.run(cmd, check=True)  # noqa: S603
    print(f"transcoded   {dest.name}  {dest.stat().st_size / 1024:.0f} KB")


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    ff = ffmpeg_exe()
    for s in json.loads((HERE / "samples.json").read_text()):
        raw = RAW / s["raw"]
        download(s["download"], raw, s["sha1"])
        transcode(ff, raw, RAW / f"{s['id']}.mp4", s["clip"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
