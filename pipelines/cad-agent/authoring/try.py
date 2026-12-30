"""Development-time helper: run one command script through solidcraft-cli and log the attempt.

Every run of a part's script while it was being written went through this file, so
attempts.jsonl is the honest count of how many tries each part took (failures included).
Usage: python try.py <part-id|probe> <script.json> [note]
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CLI = next((ROOT / ".tools" / "solidcraft").glob("*/solidcraft-cli-*/solidcraft-cli"))


def main() -> int:
    part, script = sys.argv[1], Path(sys.argv[2])
    note = sys.argv[3] if len(sys.argv) > 3 else ""
    raw = json.loads(script.read_text())
    # a part file groups its commands into replay steps; a probe is a bare {"commands": [...]}
    commands = raw["commands"] if "commands" in raw else [c for s in raw["steps"] for c in s["commands"]]
    flat = json.dumps({"commands": commands})
    r = subprocess.run(
        [str(CLI), "eval", "-"], input=flat, capture_output=True, text=True, env=os.environ | {"SOLIDCRAFT_GPU": "cpu"}
    )
    ok = r.returncode == 0
    summary: dict = {}
    if ok:
        m = json.loads(r.stdout)
        summary = {
            "bodies": [
                {k: b[k] for k in ("name", "volume_mm3", "faces", "closed")} | {"bbox": b["bbox"]} for b in m["bodies"]
            ],
            "featureProblems": [
                {k: f[k] for k in ("name", "error", "warning")} for f in m["timeline"] if f["error"] or f["warning"]
            ],
        }
    err = r.stderr.strip()[-1500:]
    rec = {
        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "part": part,
        "commands": len(commands),
        "scriptSha256": hashlib.sha256(flat.encode()).hexdigest()[:16],
        "ok": ok,
        "error": None if ok else err,
        "note": note,
    }
    with open(HERE / "attempts.jsonl", "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=1) if ok else f"FAILED: {err}")
    if ok and err:
        print("stderr:", err)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
