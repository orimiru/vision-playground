"""Robot meshes for the web viewer: the URDF's visual meshes (Apache-2.0, see robot.json),
reduced in triangle count and written as one compact GLB with a node per link.

    uv run --project pipelines/robot-rl python pipelines/robot-rl/robot_assets.py out.glb [face-scale]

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
URDF = HERE.parents[1] / "data" / "raw" / "robot-rl" / "fr3.urdf"
LINKS = [f"fr3_link{i}" for i in range(8)] + ["fr3_hand", "fr3_leftfinger", "fr3_rightfinger"]
TARGET_FACES = {"fr3_link0": 6000, "fr3_hand": 3500, "fr3_leftfinger": 624, "fr3_rightfinger": 624}
DEFAULT_FACES = 4500
LITE_CELL = 0.007  # metres; vertex-clustering cell of the reduced version (face scale < 1)


def cluster_vertices(v: np.ndarray, f: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """Vertex clustering: snap vertices to a grid of `cell` metres, merge those that share a cell
    (to their mean) and drop the triangles that collapse. Works on any triangle soup."""
    keys, inverse = np.unique(np.round(v / cell).astype(np.int64), axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    merged = np.zeros((len(keys), 3))
    np.add.at(merged, inverse, v)
    merged /= np.bincount(inverse, minlength=len(keys))[:, None]
    f = inverse[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    _, first = np.unique(np.sort(f, axis=1), axis=0, return_index=True)
    return merged.astype(np.float32), f[np.sort(first)]


def link_mesh(visual_path: str, target_faces: int, floor: int = 60) -> trimesh.Trimesh:
    scene = trimesh.load(visual_path, force="scene")
    parts = []
    for node in scene.graph.nodes_geometry:
        tf, name = scene.graph[node]
        g = scene.geometry[name].copy()
        g.apply_transform(tf)
        colour = np.array(getattr(g.visual.material, "main_color", [200, 200, 200, 255]), dtype=np.uint8)
        parts.append((g, colour))
    if floor < 60:  # the far-away version: leave out screws, sockets and other parts under 4 cm
        big = [(g, c) for g, c in parts if np.linalg.norm(g.extents) >= 0.04]
        parts = big or parts
    total = sum(len(g.faces) for g, _ in parts)
    out = []
    for g, colour in parts:
        g.merge_vertices()
        want = max(floor, int(round(target_faces * len(g.faces) / total)))
        v, f = np.asarray(g.vertices, dtype=np.float32), np.asarray(g.faces)
        if floor < 60:
            v, f = cluster_vertices(v, f, LITE_CELL)
            if len(f) == 0:
                continue
        if len(f) > want:
            v, f = fast_simplification.simplify(v, f, target_count=want)
        m = trimesh.Trimesh(v, f, process=False)
        m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=np.tile(colour, (len(m.vertices), 1)))
        out.append(m)
    mesh = trimesh.util.concatenate(out)
    mesh.fix_normals()
    return mesh


def build(out_path: Path, scale: float = 1.0) -> dict:
    root = ET.parse(URDF).getroot()
    visuals = {
        link.get("name"): link.find("visual/geometry/mesh").get("filename")
        for link in root.findall("link")
        if link.find("visual/geometry/mesh") is not None
    }
    scene = trimesh.Scene()
    stats = {}
    for name in LINKS:
        mesh = link_mesh(visuals[name], int(TARGET_FACES.get(name, DEFAULT_FACES) * scale), max(8, int(60 * scale)))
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
    info = build(Path(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 1.0)
    print(f"wrote {sys.argv[1]}: {info['faces']} faces, {info['bytes'] / 1e6:.2f} MB")
