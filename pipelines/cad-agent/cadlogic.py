"""Pure logic of the CAD agent pipeline (no SolidCraft, no files): tested in tests/test_cad_agent.py."""

from __future__ import annotations

import itertools
import json


def flatten(steps: list[dict], upto: int | None = None) -> list[dict]:
    """The commands of the first `upto` replay steps (all when None), in order."""
    return [c for s in steps[:upto] for c in s["commands"]]


def variant_grid(parameters: list[dict]) -> list[dict[str, float]]:
    """Every combination of the parameters' listed values, first parameter slowest."""
    names = [p["name"] for p in parameters]
    return [dict(zip(names, combo, strict=True)) for combo in itertools.product(*(p["values"] for p in parameters))]


def default_values(parameters: list[dict]) -> dict[str, float]:
    return {p["name"]: p["default"] for p in parameters}


def format_number(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else str(v)


def variant_key(values: dict[str, float]) -> str:
    """File-name-safe id of a variant: {"L": 90, "H": 32} → "L90-H32" ("." becomes "p")."""
    return "-".join(f"{k.replace('_', '')}{format_number(v).replace('.', 'p')}" for k, v in values.items())


def param_args(parameters: list[dict], values: dict[str, float]) -> list[str]:
    """`--param NAME=VALUE` arguments; lengths carry their unit, counts are bare numbers."""
    units = {p["name"]: p["unit"] for p in parameters}
    out: list[str] = []
    for name, v in values.items():
        out += ["--param", f"{name}={format_number(v)}{' ' + units[name] if units[name] else ''}"]
    return out


def command_text(command: dict) -> str:
    """One command as shown on the page: `solid.fillet {"radius":8,…}`."""
    return f"{command['command']} {json.dumps(command['params'], ensure_ascii=False, separators=(',', ':'))}"


def attempt_summary(records: list[dict], part: str) -> dict[str, int]:
    """Runs of one part's script during authoring: how many, and how many the CAD refused."""
    mine = [r for r in records if r["part"] == part]
    return {"runs": len(mine), "refused": sum(1 for r in mine if not r["ok"])}


def check_measurement(kernel_volume: float, mesh: dict, kernel_min: list[float], kernel_max: list[float], *, volume_tol: float, bbox_tol_mm: float, bodies: int) -> list[str]:
    """Compare SolidCraft's own numbers with the ones computed from the exported triangles.

    Returns the list of problems (empty = passes): open or inconsistent mesh, a different
    number of pieces, a volume or bounding box that disagrees.
    """
    problems = []
    for key in ("boundaryEdges", "nonManifoldEdges", "misorientedEdges"):
        if mesh[key]:
            problems.append(f"{key} = {mesh[key]}")
    if mesh["components"] != bodies:
        problems.append(f"{mesh['components']} mesh pieces for {bodies} bodies")
    m = max(abs(kernel_volume), abs(mesh["volumeMm3"]))
    gap = abs(kernel_volume - mesh["volumeMm3"]) / m if m else 0.0
    if gap > volume_tol:
        problems.append(f"volume differs by {gap:.2e} (kernel {kernel_volume:.3f}, mesh {mesh['volumeMm3']:.3f})")
    worst = max(abs(a - b) for a, b in zip([*kernel_min, *kernel_max], [*mesh["bboxMin"], *mesh["bboxMax"]], strict=True))
    if worst > bbox_tol_mm:
        problems.append(f"bounding box differs by {worst:.4f} mm")
    return problems
