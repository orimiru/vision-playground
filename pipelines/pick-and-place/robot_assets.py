"""Robot meshes for the web viewer: the URDF's visual meshes (Apache-2.0, see robot.json),
reduced in triangle count and written as one compact GLB with a node per link.

    uv run --project pipelines/pick-and-place python pipelines/pick-and-place/robot_assets.py out.glb

Each node keeps its mesh in the LINK frame (URDF convention: metres, z up) with an identity
transform; the viewer moves the nodes with the recorded link poses. Colours come from the
source materials and are stored per vertex (COLOR_0), so the file needs no textures.
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import fast_simplification
import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
URDF = HERE.parents[1] / "data" / "raw" / "pick-and-place" / "fr3.urdf"
LINKS = [f"fr3_link{i}" for i in range(8)] + ["fr3_hand", "fr3_leftfinger", "fr3_rightfinger"]
TARGET_FACES = {"fr3_link0": 6000, "fr3_hand": 3500, "fr3_leftfinger": 624, "fr3_rightfinger": 624}
DEFAULT_FACES = 4500


def link_mesh(visual_path: str, target_faces: int) -> trimesh.Trimesh:
    scene = trimesh.load(visual_path, force="scene")
    parts = []
    for node in scene.graph.nodes_geometry:
        tf, name = scene.graph[node]
        g = scene.geometry[name].copy()
        g.apply_transform(tf)
        colour = np.array(getattr(g.visual.material, "main_color", [200, 200, 200, 255]), dtype=np.uint8)
        parts.append((g, colour))
    total = sum(len(g.faces) for g, _ in parts)
    out = []
    for g, colour in parts:
        g.merge_vertices()
        want = max(60, int(round(target_faces * len(g.faces) / total)))
        v, f = np.asarray(g.vertices, dtype=np.float32), np.asarray(g.faces)
        if len(f) > want:
            v, f = fast_simplification.simplify(v, f, target_count=want)
        m = trimesh.Trimesh(v, f, process=False)
        m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=np.tile(colour, (len(m.vertices), 1)))
        out.append(m)
    mesh = trimesh.util.concatenate(out)
    mesh.fix_normals()
    return mesh


def build(out_path: Path) -> dict:
    root = ET.parse(URDF).getroot()
    visuals = {
        link.get("name"): link.find("visual/geometry/mesh").get("filename")
        for link in root.findall("link")
        if link.find("visual/geometry/mesh") is not None
    }
    scene = trimesh.Scene()
    stats = {}
    for name in LINKS:
        mesh = link_mesh(visuals[name], TARGET_FACES.get(name, DEFAULT_FACES))
        scene.add_geometry(mesh, node_name=name, geom_name=name)
        stats[name] = {"vertices": int(len(mesh.vertices)), "faces": int(len(mesh.faces))}
    out_path.write_bytes(scene.export(file_type="glb"))
    return {
        "links": LINKS,
        "stats": stats,
        "bytes": out_path.stat().st_size,
        "faces": sum(s["faces"] for s in stats.values()),
    }


if __name__ == "__main__":
    info = build(Path(sys.argv[1]))
    print(f"wrote {sys.argv[1]}: {info['faces']} faces, {info['bytes'] / 1e6:.2f} MB")
