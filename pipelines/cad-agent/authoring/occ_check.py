"""One-off cross-check of the published STEP files with OpenCascade, a CAD kernel unrelated to SolidCraft.

Not part of the pipeline (it needs the cadquery-ocp wheel, which the project does not depend on):

    uv run --no-project --python 3.12 --with cadquery-ocp python pipelines/cad-agent/authoring/occ_check.py

Prints, per part: whether OpenCascade finds the B-rep valid, the number of solids, whether every
shell is closed, and its own volume and bounding box next to the numbers in the manifest.
"""

from __future__ import annotations

import json
from pathlib import Path

from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_SHELL, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer

ROOT = Path(__file__).resolve().parents[3] / "frontend" / "public" / "demos" / "cad-agent"


def count(shape, kind) -> list:
    found, explorer = [], TopExp_Explorer(shape, kind)
    while explorer.More():
        found.append(explorer.Current())
        explorer.Next()
    return found


def main() -> None:
    for sample in ("enclosure", "hose-adapter", "bracket", "parts-tray"):
        manifest = json.loads((ROOT / sample / "manifest.json").read_text())
        data = manifest["data"]
        reader = STEPControl_Reader()
        if reader.ReadFile(str(ROOT / sample / manifest["assets"]["cadStep"]["path"])) != IFSelect_RetDone:
            raise SystemExit(f"{sample}: OpenCascade could not read the STEP file")
        reader.TransferRoots()
        shape = reader.OneShape()
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(shape, props)
        box = Bnd_Box()
        BRepBndLib.AddOptimal_s(shape, box, False, False)
        lo, hi = box.CornerMin(), box.CornerMax()
        final = next(v for v in data["variants"] if v["mesh"] == data["steps"][-1]["mesh"])
        volume = props.Mass()
        print(
            f"{sample}: valid={BRepCheck_Analyzer(shape).IsValid()} solids={len(count(shape, TopAbs_SOLID))} "
            f"closed_shells={all(BRep_Tool.IsClosed_s(s) for s in count(shape, TopAbs_SHELL))} "
            f"volume={volume:.3f} (manifest {final['volumeMm3']}, gap {abs(volume - final['volumeMm3']) / final['volumeMm3']:.2e}) "
            f"size={[round(hi.X() - lo.X(), 3), round(hi.Y() - lo.Y(), 3), round(hi.Z() - lo.Z(), 3)]} (manifest {final['sizeMm']})"
        )


if __name__ == "__main__":
    main()
