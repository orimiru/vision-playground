"""Mode B inputs: single RGB-D frames from the TUM RGB-D benchmark (run via fetch_data.py).

Dataset: J. Sturm, N. Engelhard, F. Endres, W. Burgard, D. Cremers, "A Benchmark for the
Evaluation of RGB-D SLAM Systems", IROS 2012. https://cvg.cit.tum.de/data/datasets/rgbd-dataset
Licence: CC BY 4.0 ("Unless stated otherwise, all data in the TUM RGB-D benchmark is
licensed under a Creative Commons 4.0 Attribution License (CC BY 4.0)").

Each sequence archive (0.5-1.5 GB) is downloaded from the dataset's public server, checked
against the SHA-256 recorded here, and only rgb.txt, depth.txt and the frames named in
FRAMES are extracted to data/raw/measure-anything/tum/<sequence>/ (git-ignored). Archives
are deleted afterwards unless --keep-archives is given.
"""

from __future__ import annotations

import hashlib
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "data" / "raw" / "measure-anything" / "tum"
BASE_URL = "https://cvg.cit.tum.de/rgbd/dataset/freiburg3/"

SEQUENCES = {
    "rgbd_dataset_freiburg3_long_office_household": "c7cd8e1afb87c80e5744a356214819b110fa09b4744fa4ba0cc2382f9ba59e9c",
    "rgbd_dataset_freiburg3_cabinet": "2689527652c3443b373c2c016125210baba32192566cce76a1d5f04f7c0ba1d4",
}

# sample id -> (sequence, RGB timestamp as it appears in rgb.txt)
FRAMES: dict[str, tuple[str, str]] = {
    "office-desk": ("rgbd_dataset_freiburg3_long_office_household", "1341848028.314908"),
    "cabinet": ("rgbd_dataset_freiburg3_cabinet", "1341841297.474593"),
}

MAX_DT_SEC = 0.02  # RGB and depth are recorded at 30 Hz; accept the nearest depth frame within 20 ms


def read_index(path: Path) -> list[tuple[str, str]]:
    """rgb.txt / depth.txt: '<timestamp> <relative path>' lines, '#' comments."""
    rows = []
    for line in path.read_text().splitlines():
        if line and not line.startswith("#"):
            ts, rel = line.split()
            rows.append((ts, rel))
    return rows


def nearest_depth(depth_index: list[tuple[str, str]], rgb_ts: str) -> tuple[str, str]:
    ts, rel = min(depth_index, key=lambda r: abs(float(r[0]) - float(rgb_ts)))
    if abs(float(ts) - float(rgb_ts)) > MAX_DT_SEC:
        raise RuntimeError(f"no depth frame within {MAX_DT_SEC}s of RGB {rgb_ts}")
    return ts, rel


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract(tf: tarfile.TarFile, member: str, dest: Path) -> None:
    src = tf.extractfile(member)
    if src is None:
        raise RuntimeError(f"{member} is not a regular file")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(src.read())  # write the bytes ourselves: no archive-controlled paths


def frame_paths(sample_id: str) -> tuple[Path, Path, str, str]:
    """(rgb png, depth png, rgb timestamp, depth timestamp) of an extracted sample frame."""
    seq, rgb_ts = FRAMES[sample_id]
    d = ROOT / seq
    depth_ts, depth_rel = nearest_depth(read_index(d / "depth.txt"), rgb_ts)
    return d / "rgb" / f"{rgb_ts}.png", d / depth_rel, rgb_ts, depth_ts


def fetch(extra: dict[str, list[str]] | None = None, keep_archives: bool = False) -> None:
    for seq, digest in SEQUENCES.items():
        wanted = [ts for s, ts in FRAMES.values() if s == seq] + (extra or {}).get(seq, [])
        out = ROOT / seq
        if all((out / "rgb" / f"{ts}.png").is_file() for ts in wanted) and (out / "depth.txt").is_file():
            continue
        archive = ROOT / "archives" / f"{seq}.tgz"
        if not archive.is_file():
            archive.parent.mkdir(parents=True, exist_ok=True)
            print(f"downloading {BASE_URL}{seq}.tgz …", flush=True)
            urllib.request.urlretrieve(f"{BASE_URL}{seq}.tgz", archive)  # noqa: S310 - fixed https URL
        if sha256(archive) != digest:
            raise RuntimeError(f"{archive.name}: SHA-256 mismatch — refusing to use it")
        with tarfile.open(archive) as tf:
            for name in ("rgb.txt", "depth.txt"):
                _extract(tf, f"{seq}/{name}", out / name)
            depth_index = read_index(out / "depth.txt")
            for ts in wanted:
                _extract(tf, f"{seq}/rgb/{ts}.png", out / "rgb" / f"{ts}.png")
                _, rel = nearest_depth(depth_index, ts)
                _extract(tf, f"{seq}/{rel}", out / rel)
                print(f"extracted {seq} rgb {ts} + {rel}", flush=True)
        if not keep_archives:
            archive.unlink()
