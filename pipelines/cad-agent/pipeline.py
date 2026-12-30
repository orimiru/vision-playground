"""CAD agent — offline pipeline. Contract: orimiru_common/pipeline.py, docs/ADDING_A_DEMO.md.

parts/<id>.json holds a written request and the modelling commands an AI coding agent
(Claude, in Claude Code) wrote for it at development time, grouped into replay steps. This
pipeline calls no AI: it replays those commands in SolidCraft (a CAD kernel, CPU only),
exports the model after every step and for every listed parameter combination, and checks
each export against numbers computed from the triangles without SolidCraft.
Details, licence readings and measured numbers: docs/demos/cad-agent.md.
"""

from __future__ import annotations

import json
import os
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import cadlogic as cl
import meshtools as mt
import numpy as np
from orimiru_common.export import AssetWriter
from orimiru_common.paths import REPO_ROOT
from orimiru_common.pipeline import Result, RunContext, Sample
from PIL import Image

VERSION = "1"
NEEDS_GPU = False
HERE = Path(__file__).resolve().parent
SOLIDCRAFT = json.loads((HERE / "solidcraft.json").read_text())
CLI = REPO_ROOT / ".tools" / "solidcraft" / SOLIDCRAFT["version"] / SOLIDCRAFT["binary"]
AGENT = {
    "name": "Claude (in Claude Code)",
    "role": "wrote the modelling commands from the written request, at development time; no script calls it",
    "revision": "claude-fable-5-2",
    "license": "commercial AI service; its output here is the command lists in pipelines/cad-agent/parts/",
    "url": "https://claude.com/claude-code",
}
MODELS = [
    AGENT,
    {
        "name": SOLIDCRAFT["name"],
        "role": "parametric CAD kernel that executes the commands, rebuilds the variants, measures and exports",
        "revision": f"{SOLIDCRAFT['version']} (archive sha256 {SOLIDCRAFT['archiveSha256']})",
        "license": "MIT OR Apache-2.0",
        "url": SOLIDCRAFT["url"],
    },
]
SAMPLE_ORDER = ["enclosure", "hose-adapter", "bracket", "parts-tray"]
OUT_DEBUG = REPO_ROOT / "outputs" / "cad-agent"

CONFIG = {
    "webChordRatio": 0.0012,  # chord tolerance of the published meshes, as a share of the part's diagonal
    "checkChordMm": 0.003,  # chord tolerance of the meshes used only for the volume check
    "printChordMm": 0.02,  # chord tolerance of the 3MF download
    "volumeTolerance": 5e-4,  # kernel volume vs volume of the check mesh
    "bboxToleranceMm": 0.01,
    "massTolerance": 1e-6,  # kernel mass vs kernel volume × the material's density
    "thumbSize": 320,
    "view": {"azimuthDeg": 35.0, "elevationDeg": 28.0},
}
MESH_FLAGS = ["--flat-faces", "compact", "--curved-faces", "chord"]


def list_samples() -> list[Sample]:
    samples = []
    for sid in SAMPLE_ORDER:
        path = HERE / "parts" / f"{sid}.json"
        part = json.loads(path.read_text())
        samples.append(
            Sample(
                id=sid,
                title=part["title"],
                source={
                    "origin": "synthetic",
                    "description": "Part modelled for this demo from a written request: commands written by an AI coding agent "
                    "(Claude) at development time, executed by SolidCraft. No scan, photo or third-party model is involved.",
                    "author": "Orimiru",
                    "license": "CC0 1.0",
                    "licenseUrl": "https://creativecommons.org/publicdomain/zero/1.0/",
                },
                inputs=[path, HERE / "authoring" / "attempts.jsonl"],
                config=CONFIG,
                asset_license="CC0 1.0 (the part designs, meshes and CAD files were made for this demo and are dedicated to the public domain)",
            )
        )
    return samples


def _cli(args: list[str], *, script: dict | None = None) -> dict:
    """Run solidcraft-cli (GPU use switched off) and return the measurement it prints."""
    if not CLI.is_file():
        raise RuntimeError(f"SolidCraft CLI not found at {CLI}; run pipelines/cad-agent/fetch_solidcraft.py")
    r = subprocess.run(
        [str(CLI), *args],
        input=json.dumps(script) if script is not None else None,
        capture_output=True,
        text=True,
        env=os.environ | {"SOLIDCRAFT_GPU": "cpu"},
    )
    if r.returncode != 0:
        raise RuntimeError(f"solidcraft-cli {' '.join(args[:3])} failed:\n{r.stderr[-3000:]}")
    return json.loads(r.stdout)


def _read_3mf(path: Path) -> np.ndarray:
    """Triangles [n, 3, 3] of every mesh object in a 3MF file (objects are not transformed)."""
    tris = []
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.endswith(".model"):
                continue
            root = ET.fromstring(z.read(name))
            ns = {"m": root.tag.split("}")[0].strip("{")}
            for mesh in root.iterfind(".//m:mesh", ns):
                v = np.array([[float(e.get(a)) for a in "xyz"] for e in mesh.iterfind("m:vertices/m:vertex", ns)])
                f = np.array([[int(e.get(a)) for a in ("v1", "v2", "v3")] for e in mesh.iterfind("m:triangles/m:triangle", ns)])
                tris.append(v[f])
    return np.concatenate(tris)


def _measure(m: dict) -> dict:
    t = m["total"]
    return {
        "bodies": m["body_count"],
        "faces": t["faces"],
        "volumeMm3": t["volume_mm3"],
        "massG": t["mass_g"],
        "bboxMin": t["bbox"]["min"],
        "bboxMax": t["bbox"]["max"],
    }


def _checked_mesh(label: str, kernel: dict, check_stl: Path, cfg: dict) -> dict:
    """Independent check of one build; raises when SolidCraft's numbers and the mesh disagree."""
    rep = mt.mesh_report(mt.parse_binary_stl(check_stl.read_bytes()))
    problems = cl.check_measurement(
        kernel["volumeMm3"], rep, kernel["bboxMin"], kernel["bboxMax"],
        volume_tol=cfg["volumeTolerance"], bbox_tol_mm=cfg["bboxToleranceMm"], bodies=kernel["bodies"],
    )  # fmt: skip
    if problems:
        raise RuntimeError(f"{label}: geometry check failed: {'; '.join(problems)}")
    return {
        "meshVolumeMm3": round(rep["volumeMm3"], 3),
        "volumeGap": float(f"{mt.relative_gap(kernel['volumeMm3'], rep['volumeMm3']):.2e}"),
        "triangles": rep["triangles"],
        "closed": True,
    }


def _web_mesh(stl: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    v, f = mt.weld(mt.parse_binary_stl(stl.read_bytes()))
    edges = mt.edge_report(f)
    if any(edges.values()):
        raise RuntimeError(f"{stl.name}: published mesh is not a closed solid: {edges}")
    return v, f, {"vertices": int(len(v)), "triangles": int(len(f))}


def _round(values: list[float], nd: int = 3) -> list[float]:
    return [round(float(x), nd) + 0.0 for x in values]


def run(sample: Sample, out: AssetWriter, ctx: RunContext) -> Result:
    cfg = sample.config
    work = ctx.work_dir
    part = json.loads(sample.inputs[0].read_text())
    steps, params = part["steps"], part["parameters"]
    attempts = [json.loads(line) for line in sample.inputs[1].read_text().splitlines() if line.strip()]
    listed = _cli(["exec", "material.list"])
    listed = listed.get("materials", listed) if isinstance(listed, dict) else listed
    density = next(m for m in listed if m["name"] == part["material"])["density_g_cm3"]

    # 1. the finished design: the AI-written commands, then the material (added here, not by the agent)
    commands = cl.flatten(steps)
    bodies = [b["name"] for b in _cli(["eval", "-"], script={"commands": commands})["bodies"]]
    assign = {"command": "material.assign", "params": {"bodies": bodies, "material": part["material"]}}
    design = work / "design.sc"
    final = _measure(_cli(["run", "-", "--save", str(design)], script={"commands": [*commands, assign]}))
    diagonal = float(np.linalg.norm(np.subtract(final["bboxMax"], final["bboxMin"])))
    web_chord = round(diagonal * cfg["webChordRatio"], 4)
    web_flags = ["--chord", str(web_chord), *MESH_FLAGS]
    check_flags = ["--chord", str(cfg["checkChordMm"]), *MESH_FLAGS]

    review: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def export(label: str, key: str, name: str, cli_args: list[str], script: dict | None, *, has_material: bool = True) -> tuple[dict, dict, dict]:
        web, check = work / f"{name}.stl", work / f"{name}.check.stl"
        kernel = _measure(_cli([*cli_args, "--out", str(web), *web_flags], script=script))
        _cli([*cli_args, "--out", str(check), *check_flags], script=script)
        verdict = _checked_mesh(label, kernel, check, cfg)
        if has_material and abs(kernel["massG"] - kernel["volumeMm3"] * density / 1000) > cfg["massTolerance"] * max(kernel["massG"], 1):
            raise RuntimeError(f"{label}: mass {kernel['massG']} g is not volume × {density} g/cm³")
        v, f, counts = _web_mesh(web)
        review[key] = (v, f)
        out.file(key, f"{name}.glb", description=f"{label}: y-up, millimetres, positions + indices only").write_bytes(
            mt.build_glb(mt.z_up_to_y_up(v), f, name=name)
        )
        check.unlink()
        return kernel, verdict, counts

    # 2. step replay: the model after each step, rebuilt from the first commands only
    step_rows = []
    for i, step in enumerate(steps, start=1):
        last = i == len(steps)  # the last step is the default variant, so it carries the material too
        script = {"commands": [*commands, assign] if last else cl.flatten(steps, i)}
        kernel, verdict, counts = export(f"step {i}", f"step{i:02d}", f"step-{i:02d}", ["run", "-"], script, has_material=last)
        step_rows.append(
            {
                "label": step["label"],
                "commands": [cl.command_text(c) for c in step["commands"]],
                "mesh": f"step{i:02d}",
                "bodies": kernel["bodies"],
                "faces": kernel["faces"],
                "sizeMm": _round(np.subtract(kernel["bboxMax"], kernel["bboxMin"]).tolist(), 2),
                "volumeMm3": round(kernel["volumeMm3"], 2),
                **counts,
                "check": verdict,
            }
        )

    # 3. parametric variants: the saved design rebuilt by SolidCraft at other parameter values
    defaults = cl.default_values(params)
    variant_rows = []
    for values in cl.variant_grid(params):
        is_default = values == defaults
        key = f"step{len(steps):02d}" if is_default else "var" + cl.variant_key(values).replace("-", "")
        if is_default:
            kernel, verdict, counts = final, step_rows[-1]["check"], {k: step_rows[-1][k] for k in ("vertices", "triangles")}
        else:
            kernel, verdict, counts = export(
                f"variant {cl.variant_key(values)}", key, f"var-{cl.variant_key(values)}", ["run", "--in", str(design), *cl.param_args(params, values)], None
            )
        variant_rows.append(
            {
                "values": values,
                "mesh": key,
                "sizeMm": _round(np.subtract(kernel["bboxMax"], kernel["bboxMin"]).tolist(), 2),
                "volumeMm3": round(kernel["volumeMm3"], 2),
                "massG": round(kernel["massG"], 2),
                "bodies": kernel["bodies"],
                "faces": kernel["faces"],
                **counts,
                "check": verdict,
            }
        )

    # 4. CAD files of the default design, each read back and checked
    step_file = out.file("cadStep", f"{sample.id}.step", description="STEP B-rep of the default design, millimetres, z up", kind="binary")
    mf_file = out.file("cad3mf", f"{sample.id}.3mf", description=f"3MF mesh of the default design for 3D printing (chord {cfg['printChordMm']} mm), millimetres, z up", kind="binary")
    _cli(["run", "--in", str(design), "--out", str(step_file), "--out", str(mf_file), "--chord", str(cfg["printChordMm"]), *MESH_FLAGS])
    reread = _measure(_cli(["eval", str(step_file)]))  # the STEP file opened again as a foreign file
    step_gap = mt.relative_gap(reread["volumeMm3"], final["volumeMm3"])
    if step_gap > 1e-6 or reread["bodies"] != final["bodies"]:
        raise RuntimeError(f"STEP round trip differs: volume gap {step_gap:.2e}, bodies {reread['bodies']}")
    mf_rep = mt.mesh_report(_read_3mf(mf_file))
    mf_problems = cl.check_measurement(
        final["volumeMm3"], mf_rep, final["bboxMin"], final["bboxMax"], volume_tol=3e-3, bbox_tol_mm=cfg["bboxToleranceMm"], bodies=final["bodies"]
    )
    if mf_problems:
        raise RuntimeError(f"3MF check failed: {'; '.join(mf_problems)}")

    # 5. thumbnail and review sheets (CPU renderer; SolidCraft's own renderer is not used)
    view = cfg["view"]
    v, f = review[f"step{len(steps):02d}"]
    thumb = mt.render_flat(v, f, azimuth_deg=view["azimuthDeg"], elevation_deg=view["elevationDeg"], size=cfg["thumbSize"])
    out.image("thumbnail", "thumb.webp", Image.fromarray(thumb), quality=82)
    OUT_DEBUG.mkdir(parents=True, exist_ok=True)

    def sheet(keys: list[str], name: str, views: list[tuple[float, float]]) -> None:
        rows = [np.concatenate([mt.render_flat(*review[k], azimuth_deg=a, elevation_deg=e, size=300) for a, e in views], axis=1) for k in keys]
        Image.fromarray(np.concatenate(rows, axis=0)).save(OUT_DEBUG / f"{sample.id}_{name}.jpg", quality=88)

    sheet([r["mesh"] for r in step_rows], "steps", [(35, 28), (215, 28), (125, 55), (35, -35)])
    sheet([r["mesh"] for r in variant_rows], "variants", [(35, 28), (215, 28), (125, 55), (35, -35)])

    all_min = np.min([mt.bounds(review[k][0])[0] for k in review], axis=0)
    all_max = np.max([mt.bounds(review[k][0])[1] for k in review], axis=0)
    frame_min, frame_max = mt.bounds(mt.z_up_to_y_up(np.array([all_min, all_max])))
    summary = cl.attempt_summary(attempts, sample.id)
    worst = max(r["check"]["volumeGap"] for r in [*step_rows, *variant_rows])
    print(
        f"  {sample.id}: {len(step_rows)} steps, {len(variant_rows)} variants, web chord {web_chord} mm; worst kernel-vs-mesh volume gap "
        f"{worst:.1e}; STEP round trip {step_gap:.1e}; 3MF {mf_rep['triangles']} triangles, gap {mt.relative_gap(final['volumeMm3'], mf_rep['volumeMm3']):.1e}"
    )
    return Result(
        data_kind="model-output",
        image_size=(cfg["thumbSize"], cfg["thumbSize"]),
        data={
            "version": 1,
            "request": part["request"],
            "authoring": {
                "agent": AGENT["name"],
                "when": "development",
                "runs": summary["runs"],
                "refused": summary["refused"],
                "corrections": part["corrections"],
            },
            "tool": {"name": SOLIDCRAFT["name"], "version": SOLIDCRAFT["version"]},
            "material": {"name": part["material"], "densityGPerCm3": density},
            "steps": step_rows,
            "parameters": params,
            "variants": variant_rows,
            "downloads": {
                "step": {"asset": "cadStep", "roundTripVolumeGap": float(f"{step_gap:.1e}")},
                "threeMf": {"asset": "cad3mf", "triangles": mf_rep["triangles"], "volumeGap": float(f"{mt.relative_gap(final['volumeMm3'], mf_rep['volumeMm3']):.1e}")},
            },
            "frame": {"min": _round(frame_min), "max": _round(frame_max)},
            "view": view,
            "webChordMm": web_chord,
            **({"layoutNote": part["layoutNote"]} if "layoutNote" in part else {}),
        },
        notes={
            "units": "Millimetres everywhere. Volumes mm³, mass g.",
            "axes": "GLB files: right-handed, y up (CAD z → y, CAD y → −z). STEP and 3MF files: the CAD frame, z up.",
            "glb": "One mesh per file: float32 POSITION and uint16/uint32 indices only (no normals, materials or extensions). The viewer computes creased normals and feature edges.",
            "frame": "data.frame is the bounding box (GLB frame) of every step and variant of this part together, so the camera can stay still while they are switched.",
            "view": "data.view: orbit position of the default camera in the CAD frame; azimuth 0 = looking from −y, positive towards +x; elevation positive = above.",
            "steps": "Step k is the design rebuilt by SolidCraft from the commands of steps 1…k only. commands are the exact commands, as text.",
            "variants": "Every variant is the saved design rebuilt by SolidCraft at other parameter values (run --in design.sc --param …). The default variant shares the last step's mesh.",
            "measure": "volumeMm3, massG, faces and sizeMm come from SolidCraft's measure. massG = volume × the density of the built-in material named in data.material (assigned by the pipeline with material.assign).",
            "check": "check.* is computed from an exported triangle mesh (chord 0.003 mm) without SolidCraft: closed = no boundary, non-manifold or flipped edges; volumeGap = |kernel − mesh| / larger. A build that fails the check is not published.",
            "authoring": "authoring.runs counts every run of this part's command script while it was being written (authoring/attempts.jsonl); refused = runs the CAD rejected. corrections lists what had to be fixed, including results that ran but were wrong.",
        },
        license_notes="Designs and files made for this demo: CC0 1.0. Built with SolidCraft (MIT OR Apache-2.0); its name is used only to say so, its logo, icons and user interface do not appear. "
        "SolidCraft's disclaimer applies: geometry can be wrong and must be checked by a qualified person before anyone relies on it.",
    )
