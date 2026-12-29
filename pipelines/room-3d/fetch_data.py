"""Fetch the Room 3D inputs: keyframes of TUM RGB-D sequences -> data/raw/room-3d/<sample>/.

    uv run python pipelines/room-3d/fetch_data.py [--keep-archives] [sample ...]

Dataset, licence (CC BY 4.0) and the sequences used: samples.json. Each sequence archive
(0.8-2 GB) is downloaded from the dataset's public server and checked against the SHA-256
in samples.json. The archive is read as a stream; nothing is unpacked by path. Per sample:

1. every colour frame is paired with the nearest depth frame (<= 20 ms) and with the
   tracked camera pose interpolated to its timestamp (frames in tracking gaps are dropped);
2. the sequence is cut into `keyframes` equal windows and the sharpest colour frame of each
   window is kept (variance of the Laplacian) — hand-held video has motion blur;
3. those colour + depth PNGs are written unchanged, with frames.json (timestamps, poses,
   SHA-256 of every file). frames.json is the pipeline's hashed input.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r3d_geometry as g  # noqa: E402

ROOT = HERE.parents[1] / "data" / "raw" / "room-3d"
SPEC = json.loads((HERE / "samples.json").read_text())
MAX_DEPTH_DT = 0.02  # s; colour and depth are both 30 Hz
MAX_POSE_GAP = 0.05  # s; the tracker runs at 100 Hz


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(sample: dict) -> Path:
    seq = sample["sequence"]
    archive = ROOT / "archives" / f"{seq}.tgz"
    if not archive.is_file():
        archive.parent.mkdir(parents=True, exist_ok=True)
        url = f"{SPEC['dataset']['baseUrl']}{sample['camera']}/{seq}.tgz"
        print(f"downloading {url} …", flush=True)
        urllib.request.urlretrieve(url, archive)  # noqa: S310 - fixed https URL
    digest = sha256_file(archive)
    if digest != sample["sha256"]:
        raise RuntimeError(f"{archive.name}: SHA-256 {digest} does not match samples.json — refusing to use it")
    return archive


def _read_members(archive: Path, wanted: set[str] | None, visit) -> None:
    """Stream the archive once; call visit(name, bytes) for regular files (all, or only `wanted`)."""
    with tarfile.open(archive, "r|gz") as tf:
        for member in tf:
            if not member.isfile() or (wanted is not None and member.name not in wanted):
                continue
            f = tf.extractfile(member)
            if f is not None:
                visit(member.name, f.read())


def fetch(sample: dict, keep_archive: bool) -> None:
    out = ROOT / sample["id"]
    if (out / "frames.json").is_file():
        print(f"{sample['id']}: already prepared")
        return
    archive = _download(sample)
    seq = sample["sequence"]

    # pass 1: index files + sharpness of every colour frame
    texts: dict[str, str] = {}
    sharp: dict[str, float] = {}

    def scan(name: str, data: bytes) -> None:
        rel = name.removeprefix(f"{seq}/")
        if rel in ("rgb.txt", "depth.txt", "groundtruth.txt"):
            texts[rel] = data.decode()
        elif rel.startswith("rgb/") and rel.endswith(".png"):
            gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
            sharp[rel] = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    _read_members(archive, None, scan)
    rgb, depth = g.read_index(texts["rgb.txt"]), g.read_index(texts["depth.txt"])
    t_traj, p_traj, q_traj = g.read_trajectory(texts["groundtruth.txt"])
    depth_times = np.array([t for t, _ in depth])
    frames = []
    for i, j in g.associate(np.array([t for t, _ in rgb]), depth_times, MAX_DEPTH_DT):
        pose = g.interpolate_pose(t_traj, p_traj, q_traj, rgb[i][0], MAX_POSE_GAP)
        if pose is not None and rgb[i][1] in sharp:
            frames.append({"t": rgb[i][0], "rgb": rgb[i][1], "depth": depth[j][1], "depthT": depth[j][0], "pose": pose})
    keep = [frames[i] for i in g.select_keyframes(np.array([sharp[f["rgb"]] for f in frames]), sample["keyframes"])]

    # pass 2: write the chosen frames unchanged
    names = {f"{seq}/{f[k]}": f[k] for f in keep for k in ("rgb", "depth")}
    digests: dict[str, str] = {}

    def save(name: str, data: bytes) -> None:
        rel = names[name]
        dest = out / rel.split("/")[0] / Path(rel).name  # our own path, never the archive's
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        digests[rel] = hashlib.sha256(data).hexdigest()

    _read_members(archive, set(names), save)
    missing = set(names.values()) - set(digests)
    if missing:
        raise RuntimeError(f"{sample['id']}: {len(missing)} frames not found in the archive")
    index = {
        "sequence": seq,
        "archiveSha256": sample["sha256"],
        "camera": sample["camera"],
        "sequenceFrames": len(rgb),
        "usableFrames": len(frames),
        "durationSec": round(rgb[-1][0] - rgb[0][0], 2),
        "frames": [
            {
                "t": f["t"],
                "rgb": f["rgb"],
                "depth": f["depth"],
                "depthDt": round(f["depthT"] - f["t"], 4),
                "sharpness": round(sharp[f["rgb"]], 1),
                "position": [float(v) for v in f["pose"][0]],
                "quaternion": [float(v) for v in f["pose"][1]],
                "rgbSha256": digests[f["rgb"]],
                "depthSha256": digests[f["depth"]],
            }
            for f in keep
        ],
    }
    (out / "frames.json").write_text(json.dumps(index, indent=1))
    print(f"{sample['id']}: kept {len(keep)} of {len(frames)} usable frames ({len(rgb)} in the sequence)")
    if not keep_archive:
        archive.unlink()


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    for sample in SPEC["samples"]:
        if not args or sample["id"] in args:
            fetch(sample, keep_archive="--keep-archives" in sys.argv)


if __name__ == "__main__":
    main()
