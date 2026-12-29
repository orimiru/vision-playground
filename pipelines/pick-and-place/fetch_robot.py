"""Fetch the robot description at the pinned commit and expand its xacro into a plain URDF.

    uv run --project pipelines/pick-and-place python pipelines/pick-and-place/fetch_robot.py

Source, licence and commit: robot.json. Output (git-ignored): data/raw/pick-and-place/
franka_description/ (upstream tree, unmodified) and fr3.urdf (mesh paths made absolute).
No ROS installation is needed: `$(find franka_description)` is replaced by the checkout path.
"""

from __future__ import annotations

import io
import json
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / "data" / "raw" / "pick-and-place"
SPEC = json.loads((HERE / "robot.json").read_text())
SRC = RAW / "franka_description"
URDF = RAW / "fr3.urdf"


def fetch() -> None:
    marker = SRC / ".commit"
    if marker.exists() and marker.read_text().strip() == SPEC["commit"]:
        return
    shutil.rmtree(SRC, ignore_errors=True)
    SRC.mkdir(parents=True)
    url = f"https://codeload.github.com/frankarobotics/franka_description/tar.gz/{SPEC['commit']}"
    with urllib.request.urlopen(url) as r, tarfile.open(fileobj=io.BytesIO(r.read()), mode="r:gz") as tar:
        for m in tar.getmembers():
            m.name = m.name.split("/", 1)[1] if "/" in m.name else ""
            if m.name:
                tar.extract(m, SRC, filter="data")
    marker.write_text(SPEC["commit"] + "\n")


def expand() -> None:
    import xacro

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "franka_description"
        shutil.copytree(SRC, work, ignore=shutil.ignore_patterns("meshes"))
        for f in work.rglob("*.xacro"):
            f.write_text(f.read_text().replace("$(find franka_description)", str(work)))
        doc = xacro.process_file(str(work / SPEC["xacro"]), mappings=SPEC["xacroArgs"])
    URDF.write_text(doc.toprettyxml(indent="  ").replace("package://franka_description/", f"{SRC}/"))


if __name__ == "__main__":
    fetch()
    expand()
    print(f"wrote {URDF}")
