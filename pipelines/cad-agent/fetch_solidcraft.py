"""Download the pinned SolidCraft CLI into .tools/solidcraft/<version>/ and verify its SHA-256.

Project-local only (.tools/ is git-ignored); nothing is installed globally.
Run: uv run --no-sync python pipelines/cad-agent/fetch_solidcraft.py
"""

from __future__ import annotations

import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "solidcraft.json").read_text())
DEST = HERE.parents[1] / ".tools" / "solidcraft" / SPEC["version"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    archive = DEST / SPEC["archive"]
    if not archive.exists():
        print(f"downloading {SPEC['archiveUrl']}")
        urllib.request.urlretrieve(SPEC["archiveUrl"], archive)  # noqa: S310 (pinned https URL)
    digest = sha256(archive)
    if digest != SPEC["archiveSha256"]:
        raise SystemExit(f"SHA-256 mismatch for {archive.name}: {digest} (expected {SPEC['archiveSha256']})")
    if not (DEST / SPEC["binary"]).exists():
        with tarfile.open(archive) as tar:
            tar.extractall(DEST, filter="data")
    print(f"ok: {DEST / SPEC['binary']} (archive sha256 {digest})")


if __name__ == "__main__":
    main()
