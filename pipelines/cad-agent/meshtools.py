"""Pure mesh functions of the CAD agent demo (numpy + scipy; tested in tests/test_cad_agent.py).

Everything here works on the triangles SolidCraft exported and is independent of SolidCraft:
it is what the pipeline uses to check the kernel's own numbers (volume, bounding box,
closedness) before anything is published.
"""

from __future__ import annotations

import json
import struct

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

_STL_RECORD = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])


def parse_binary_stl(data: bytes) -> np.ndarray:
    """Binary STL → triangles [n, 3, 3] float64 (the per-facet normals are ignored)."""
    if len(data) < 84:
        raise ValueError("not a binary STL: shorter than its header")
    (n,) = struct.unpack_from("<I", data, 80)
    if len(data) != 84 + 50 * n:
        raise ValueError(f"not a binary STL: {len(data)} bytes for {n} triangles")
    return np.frombuffer(data, dtype=_STL_RECORD, count=n, offset=84)["v"].astype(np.float64)


def weld(triangles: np.ndarray, tol: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """Triangle soup → (vertices [m, 3], faces [k, 3]); corners closer than `tol` are merged.

    Triangles that collapse (two corners merged) are dropped.
    """
    keys = np.round(triangles.reshape(-1, 3) / tol).astype(np.int64)
    uniq, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    ok = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    vertices = triangles.reshape(-1, 3)[first]
    return vertices, faces[ok]


def signed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Volume enclosed by a closed, outward-facing triangle mesh (divergence theorem)."""
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def surface_area(vertices: np.ndarray, faces: np.ndarray) -> float:
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    return float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2.0)


def edge_report(faces: np.ndarray) -> dict[str, int]:
    """How watertight a mesh is.

    boundaryEdges: edges used by one triangle (a hole); nonManifoldEdges: used by more than
    two; misorientedEdges: used by two triangles that run along it the same way (one of them
    is flipped). A closed, consistently oriented solid has all three at 0.
    """
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    und = np.sort(e, axis=1)
    _, inv, counts = np.unique(und, axis=0, return_inverse=True, return_counts=True)
    forward = (e[:, 0] < e[:, 1]).astype(np.int64)
    net = np.bincount(inv, weights=2 * forward - 1, minlength=len(counts))
    two = counts == 2
    return {
        "boundaryEdges": int((counts == 1).sum()),
        "nonManifoldEdges": int((counts > 2).sum()),
        "misorientedEdges": int((two & (net != 0)).sum()),
    }


def components(faces: np.ndarray, n_vertices: int) -> int:
    """Number of connected pieces (triangles joined through shared vertices; unused vertices ignored)."""
    if len(faces) == 0:
        return 0
    rows = np.concatenate([faces[:, 0], faces[:, 1]])
    cols = np.concatenate([faces[:, 1], faces[:, 2]])
    graph = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_vertices, n_vertices))
    _, labels = connected_components(graph, directed=False)
    return int(len(np.unique(labels[np.unique(faces)])))


def bounds(vertices: np.ndarray) -> tuple[list[float], list[float]]:
    return vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()


def mesh_report(triangles: np.ndarray) -> dict:
    """Everything the pipeline checks about one exported mesh, computed without SolidCraft."""
    v, f = weld(triangles)
    lo, hi = bounds(v)
    return {
        "vertices": int(len(v)),
        "triangles": int(len(f)),
        "components": components(f, len(v)),
        **edge_report(f),
        "volumeMm3": signed_volume(v, f),
        "areaMm2": surface_area(v, f),
        "bboxMin": lo,
        "bboxMax": hi,
    }


def relative_gap(a: float, b: float) -> float:
    """|a − b| relative to the larger magnitude (0 when both are 0)."""
    m = max(abs(a), abs(b))
    return 0.0 if m == 0 else abs(a - b) / m


def z_up_to_y_up(vertices: np.ndarray) -> np.ndarray:
    """CAD frame (z up) → glTF frame (y up), right-handed both: (x, y, z) → (x, z, −y)."""
    return np.stack([vertices[:, 0], vertices[:, 2], -vertices[:, 1]], axis=1)


def build_glb(vertices: np.ndarray, faces: np.ndarray, *, name: str = "part") -> bytes:
    """Minimal glTF 2.0 binary: one mesh, float32 POSITION, uint16/uint32 indices.

    No normals, materials or extensions: the viewer computes creased normals and feature
    edges itself, which keeps flat CAD faces sharp and the file small.
    """
    pos = np.ascontiguousarray(vertices, dtype="<f4")
    wide = len(pos) > 65535
    idx = np.ascontiguousarray(faces.reshape(-1), dtype="<u4" if wide else "<u2")
    idx_bytes = idx.tobytes()
    pad = (-len(idx_bytes)) % 4
    blob = idx_bytes + b"\x00" * pad + pos.tobytes()
    gltf = {
        "asset": {"version": "2.0", "generator": "orimiru cad-agent"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": name}],
        "meshes": [{"name": name, "primitives": [{"attributes": {"POSITION": 1}, "indices": 0, "mode": 4}]}],
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(idx_bytes), "target": 34963},
            {"buffer": 0, "byteOffset": len(idx_bytes) + pad, "byteLength": pos.nbytes, "target": 34962},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5125 if wide else 5123, "count": int(idx.size), "type": "SCALAR"},
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": int(len(pos)),
                "type": "VEC3",
                "min": pos.min(axis=0).astype(float).tolist(),
                "max": pos.max(axis=0).astype(float).tolist(),
            },
        ],
    }
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((-len(js)) % 4)
    total = 12 + 8 + len(js) + 8 + len(blob)
    return b"".join(
        [struct.pack("<4sII", b"glTF", 2, total), struct.pack("<I4s", len(js), b"JSON"), js, struct.pack("<I4s", len(blob), b"BIN\x00"), blob]
    )


def parse_glb(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of build_glb (used by the tests and the asset check): → (vertices, faces)."""
    magic, version, total = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2 or total != len(data):
        raise ValueError("not a glTF 2.0 binary")
    jlen, jtype = struct.unpack_from("<I4s", data, 12)
    gltf = json.loads(data[20 : 20 + jlen])
    blen, btype = struct.unpack_from("<I4s", data, 20 + jlen)
    if jtype != b"JSON" or btype != b"BIN\x00":
        raise ValueError("unexpected GLB chunks")
    blob = data[28 + jlen : 28 + jlen + blen]
    prim = gltf["meshes"][0]["primitives"][0]

    def read(i: int, dtype: str, width: int) -> np.ndarray:
        acc = gltf["accessors"][i]
        view = gltf["bufferViews"][acc["bufferView"]]
        return np.frombuffer(blob, dtype=dtype, count=acc["count"] * width, offset=view.get("byteOffset", 0))

    idx_acc = gltf["accessors"][prim["indices"]]
    faces = read(prim["indices"], "<u4" if idx_acc["componentType"] == 5125 else "<u2", 1).astype(np.int64).reshape(-1, 3)
    vertices = read(prim["attributes"]["POSITION"], "<f4", 3).astype(np.float64).reshape(-1, 3)
    return vertices, faces


def orbit_direction(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    """Unit vector from the origin towards a camera on an orbit, z up.

    Azimuth 0 = camera on −y (the CAD "front" view), positive turns towards +x; elevation
    positive = above.
    """
    a, e = np.radians(azimuth_deg), np.radians(elevation_deg)
    return np.array([np.cos(e) * np.sin(a), -np.cos(e) * np.cos(a), np.sin(e)])


def render_flat(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    azimuth_deg: float = 35.0,
    elevation_deg: float = 28.0,
    size: int = 512,
    color: tuple[int, int, int] = (203, 213, 225),
    background: tuple[int, int, int] = (5, 6, 7),
    edge: tuple[int, int, int] = (15, 23, 42),
    supersample: int = 2,
    margin: float = 0.08,
) -> np.ndarray:
    """Orthographic software render (z-buffer, flat shading, dark feature edges) → uint8 [size, size, 3].

    Runs on the CPU only. Used for the review sheets in outputs/ and the sample thumbnails.
    """
    n = size * supersample
    view = orbit_direction(azimuth_deg, elevation_deg)
    right = np.cross([0.0, 0.0, 1.0], view)
    right /= np.linalg.norm(right)
    up = np.cross(view, right)
    centre = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    p = vertices - centre
    x, y, depth = p @ right, p @ up, p @ view  # depth grows towards the camera
    half = max(np.abs(x).max(), np.abs(y).max()) * (1 + margin) or 1.0
    sx = (x / half * 0.5 + 0.5) * (n - 1)
    sy = (0.5 - y / half * 0.5) * (n - 1)

    tri = vertices[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(normal, axis=1)
    keep = length > 1e-12
    normal[keep] /= length[keep, None]
    facing = normal @ view
    light = np.array([0.35, -0.45, 0.82])
    light /= np.linalg.norm(light)
    shade = 0.30 + 0.70 * np.clip(normal @ light, 0, 1) + 0.12 * np.clip(facing, 0, 1)

    zbuf = np.full((n, n), -np.inf)
    shade_buf = np.zeros((n, n))
    id_buf = np.full((n, n), -1, dtype=np.int64)
    normal_buf = np.zeros((n, n, 3))
    for i in np.nonzero(keep & (facing > 1e-6))[0]:
        a, b, c = faces[i]
        xs, ys, zs = sx[[a, b, c]], sy[[a, b, c]], depth[[a, b, c]]
        x0, x1 = int(max(np.floor(xs.min()), 0)), int(min(np.ceil(xs.max()), n - 1))
        y0, y1 = int(max(np.floor(ys.min()), 0)), int(min(np.ceil(ys.max()), n - 1))
        if x1 < x0 or y1 < y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        den = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
        if abs(den) < 1e-12:
            continue
        w0 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / den
        w1 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / den
        w2 = 1 - w0 - w1
        z = w0 * zs[0] + w1 * zs[1] + w2 * zs[2]
        sub = zbuf[y0 : y1 + 1, x0 : x1 + 1]
        hit = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9) & (z > sub)
        if not hit.any():
            continue
        sub[hit] = z[hit]
        shade_buf[y0 : y1 + 1, x0 : x1 + 1][hit] = shade[i]
        id_buf[y0 : y1 + 1, x0 : x1 + 1][hit] = i
        normal_buf[y0 : y1 + 1, x0 : x1 + 1][hit] = normal[i]

    drawn = id_buf >= 0
    img = np.empty((n, n, 3))
    img[:] = background
    img[drawn] = np.clip(shade_buf[drawn, None], 0, 1.15) * np.array(color)
    # feature edges: where the surface direction or the depth jumps between neighbouring pixels
    edges = np.zeros((n, n), dtype=bool)
    span = np.ptp(depth) or 1.0
    for axis in (0, 1):
        dn = (np.roll(normal_buf, 1, axis=axis) * normal_buf).sum(axis=2)
        both = drawn & np.roll(drawn, 1, axis=axis)
        zf = np.where(drawn, zbuf, 0.0)
        dz = np.abs(np.roll(zf, 1, axis=axis) - zf)
        edges |= both & ((dn < 0.90) | (dz > span * 0.02))
        edges |= drawn ^ np.roll(drawn, 1, axis=axis)
    img[edges] = edge
    img = np.clip(img, 0, 255)
    return img.reshape(size, supersample, size, supersample, 3).mean(axis=(1, 3)).astype(np.uint8)
