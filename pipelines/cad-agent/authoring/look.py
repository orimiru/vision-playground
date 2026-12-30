"""Development-time helper: build a part file (or its first N steps), check the exported mesh
without SolidCraft, and write a four-view contact sheet to outputs/cad-agent/ for review.
Usage: python look.py <part.json> [n_steps] [--param NAME=VALUE ...]"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
import meshtools as mt  # noqa: E402

CLI = next((ROOT / ".tools" / "solidcraft").glob("*/solidcraft-cli-*/solidcraft-cli"))
VIEWS = [(35, 28), (215, 28), (125, 55), (35, -35)]


def main() -> None:
    part = json.loads(Path(sys.argv[1]).read_text())
    rest = sys.argv[2:]
    n = int(rest[0]) if rest and rest[0].isdigit() else len(part["steps"])
    params = [a for a in rest if "=" in a]
    commands = [c for s in part["steps"][:n] for c in s["commands"]]
    with tempfile.TemporaryDirectory() as tmp:
        stl = Path(tmp) / "m.stl"
        sc = Path(tmp) / "m.sc"
        env = os.environ | {"SOLIDCRAFT_GPU": "cpu"}
        r = subprocess.run([str(CLI), "run", "-", "--save", str(sc), "--quiet"], input=json.dumps({"commands": commands}), capture_output=True, text=True, env=env)
        if r.returncode:
            raise SystemExit(r.stderr)
        cmd = [str(CLI), "run", "--in", str(sc), "--out", str(stl), "--chord", "0.05", "--flat-faces", "compact", "--curved-faces", "chord"]
        for p in params:
            cmd += ["--param", p]
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if r.returncode:
            raise SystemExit(r.stderr)
        measured = json.loads(r.stdout)
        tris = mt.parse_binary_stl(stl.read_bytes())
    rep = mt.mesh_report(tris)
    vol = measured["total"]["volume_mm3"]
    print(json.dumps(rep), "\nsolidcraft volume", vol, "gap", mt.relative_gap(vol, rep["volumeMm3"]), "bbox", measured["total"]["bbox"])
    for f in measured.get("timeline", []):
        if f["error"] or f["warning"]:
            print("FEATURE", f["name"], f["error"], f["warning"])
    v, f = mt.weld(tris)
    sheet = np.concatenate([mt.render_flat(v, f, azimuth_deg=a, elevation_deg=e, size=420) for a, e in VIEWS], axis=1)
    out = ROOT / "outputs" / "cad-agent" / "dev"
    out.mkdir(parents=True, exist_ok=True)
    tag = "-".join([part["id"], f"s{n}", *[p.replace("=", "") for p in params]])
    Image.fromarray(sheet).save(out / f"{tag}.png")
    print(out / f"{tag}.png")


if __name__ == "__main__":
    main()
