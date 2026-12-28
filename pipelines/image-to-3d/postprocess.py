"""Pure geometry helpers for Image to 3D (numpy + scipy only, no GPU, no mesh library).

Imported by the root-env pipeline, by the isolated worker and by tests/test_image_to_3d.py.

Conventions
- vertices: float [V, 3]; faces: int [F, 3] (counter-clockwise seen from outside)
- model output (TRELLIS) is z-up in [-0.5, 0.5]^3; everything exported is **y-up**,
  right-handed (glTF), centred on the bounding-box centre, longest bounding-box side = 1.
- UV: glTF convention, origin top-left of the texture image, u right, v down.
"""

from __future__ import annotations

import json
import struct

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

Z_UP_TO_Y_UP = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)  # (x, y, z) -> (x, z, -y)


# ------------------------------------------------------------------------------ input image
def conditioning_image(rgba: np.ndarray, size: int = 518, margin: float = 1.2, alpha_thresh: float = 0.8) -> np.ndarray:
    """Square crop around the opaque object (bbox side × margin), resized, on black.

    Same recipe as TRELLIS' own preprocessing: bbox of alpha > 0.8, 1.2× margin, RGB
    multiplied by alpha. Returns uint8 [size, size, 3].
    """
    from PIL import Image

    alpha = rgba[:, :, 3]
    ys, xs = np.nonzero(alpha > alpha_thresh * 255)
    if len(xs) == 0:
        raise ValueError("matting found no foreground object")
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = int(max(x1 - x0, y1 - y0) * margin)
    box = (int(cx - side // 2), int(cy - side // 2), int(cx + side // 2), int(cy + side // 2))
    crop = Image.fromarray(rgba, "RGBA").crop(box).resize((size, size), Image.LANCZOS)
    a = np.asarray(crop).astype(np.float32) / 255
    return (a[:, :, :3] * a[:, :, 3:4] * 255).astype(np.uint8)


# ------------------------------------------------------------------------------ mesh basics
def face_components(n_vertices: int, faces: np.ndarray) -> np.ndarray:
    """Connected-component label per face (faces sharing a vertex are connected)."""
    if len(faces) == 0:
        return np.zeros(0, dtype=np.int64)
    i = np.concatenate([faces[:, 0], faces[:, 1]])
    j = np.concatenate([faces[:, 1], faces[:, 2]])
    g = coo_matrix((np.ones(len(i), dtype=np.int8), (i, j)), shape=(n_vertices, n_vertices))
    _, vlabel = connected_components(g, directed=False)
    return vlabel[faces[:, 0]]


def compact(vertices: np.ndarray, faces: np.ndarray, *attrs: np.ndarray) -> tuple:
    """Drop vertices no face refers to; returns (vertices, faces, *attrs) re-indexed."""
    used = np.zeros(len(vertices), dtype=bool)
    used[faces.ravel()] = True
    remap = np.full(len(vertices), -1, dtype=np.int64)
    remap[used] = np.arange(int(used.sum()))
    return (vertices[used], remap[faces], *(a[used] for a in attrs))


def remove_small_components(
    vertices: np.ndarray, faces: np.ndarray, *attrs: np.ndarray, min_ratio: float = 0.02
) -> tuple[tuple, dict]:
    """Remove floaters: keep components with at least `min_ratio` × the largest one's area.

    Returns ((vertices, faces, *attrs), info) with component counts before/after.
    """
    labels = face_components(len(vertices), faces)
    areas = np.bincount(labels, weights=face_areas(vertices, faces))
    keep = areas >= min_ratio * areas.max()
    kept_faces = faces[keep[labels]]
    info = {
        "components": int(len(areas)),
        "componentsKept": int(keep.sum()),
        "facesRemoved": int(len(faces) - len(kept_faces)),
    }
    return compact(vertices, kept_faces, *attrs), info


def face_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def signed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    a, b, c = (vertices[faces[:, k]].astype(np.float64) for k in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def orient_outward(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, bool]:
    """Flip the winding of the whole mesh if its signed volume is negative."""
    if signed_volume(vertices, faces) < 0:
        return faces[:, ::-1].copy(), True
    return faces, False


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals (unit length; +y for degenerate vertices)."""
    a, b, c = (vertices[faces[:, k]].astype(np.float64) for k in range(3))
    fn = np.cross(b - a, c - a)
    n = np.zeros((len(vertices), 3))
    for k in range(3):
        np.add.at(n, faces[:, k], fn)
    length = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(length > 1e-20, n / np.maximum(length, 1e-20), np.array([0.0, 1.0, 0.0]))
    return n.astype(np.float32)


def normalize_to_unit(vertices: np.ndarray, *, z_up: bool = True) -> tuple[np.ndarray, dict]:
    """z-up → y-up, centre on the bounding-box centre, scale the longest side to 1."""
    v = vertices.astype(np.float64)
    if z_up:
        v = v @ Z_UP_TO_Y_UP.T
    lo, hi = v.min(0), v.max(0)
    center, extent = (lo + hi) / 2, float((hi - lo).max())
    v = (v - center) / extent
    return v.astype(np.float32), {"center": center.tolist(), "scale": 1.0 / extent}


def apply_normalization(points: np.ndarray, norm: dict, *, z_up: bool = True) -> np.ndarray:
    v = points.astype(np.float64)
    if z_up:
        v = v @ Z_UP_TO_Y_UP.T
    return ((v - np.asarray(norm["center"])) * norm["scale"]).astype(np.float32)


def mesh_stats(vertices: np.ndarray, faces: np.ndarray) -> dict:
    """Counts a visitor can be shown, plus hole indicators for the quality report."""
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    size = (vertices.max(0) - vertices.min(0)) if len(vertices) else np.zeros(3)
    return {
        "vertices": int(len(vertices)),
        "faces": int(len(faces)),
        "components": int(len(np.unique(face_components(len(vertices), faces)))),
        "boundaryEdges": int((counts == 1).sum()),
        "nonManifoldEdges": int((counts > 2).sum()),
        "area": round(float(face_areas(vertices, faces).sum()), 5),
        "size": [round(float(s), 4) for s in size],
    }


# --------------------------------------------------------------------------------- sampling
def sample_surface(
    vertices: np.ndarray, faces: np.ndarray, n: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Area-uniform surface samples → (points [n,3], face index [n], barycentric [n,3])."""
    areas = face_areas(vertices, faces)
    fi = rng.choice(len(faces), size=n, p=areas / areas.sum())
    r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
    bary = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], axis=1)
    pts = np.einsum("nk,nkd->nd", bary, vertices[faces[fi]].astype(np.float64))
    return pts.astype(np.float32), fi, bary.astype(np.float32)


def sample_texture(texture: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Nearest-texel lookup. texture uint8 [H, W, 3]; uv origin top-left."""
    h, w = texture.shape[:2]
    x = np.clip((uv[:, 0] * w).astype(np.int64), 0, w - 1)
    y = np.clip((uv[:, 1] * h).astype(np.int64), 0, h - 1)
    return texture[y, x]


def quantize_points(points: np.ndarray, half_extent: float = 0.5) -> np.ndarray:
    """float → int16 with ±32767 = ±half_extent (decode: q / 32767 * half_extent)."""
    return np.clip(np.round(points / half_extent * 32767), -32767, 32767).astype(np.int16)


# ------------------------------------------------------------------------------ texture bake
def rasterize_uv(uv: np.ndarray, faces: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """For every texel covered by a UV triangle: (face index [H,W] or -1, barycentric [H,W,3])."""
    face_map = np.full((size, size), -1, dtype=np.int64)
    bary_map = np.zeros((size, size, 3), dtype=np.float32)
    p = uv[faces].astype(np.float64) * size - 0.5  # texel centres at integer coordinates
    lo = np.clip(np.floor(p.min(1)).astype(int) - 1, 0, size - 1)
    hi = np.clip(np.ceil(p.max(1)).astype(int) + 1, 0, size - 1)
    for f in range(len(faces)):
        (ax, ay), (bx, by), (cx, cy) = p[f]
        det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(det) < 1e-12:
            continue
        xs = np.arange(lo[f, 0], hi[f, 0] + 1)
        ys = np.arange(lo[f, 1], hi[f, 1] + 1)
        gx, gy = np.meshgrid(xs, ys)
        w0 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / det
        w1 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / det
        w2 = 1 - w0 - w1
        # a one-texel conservative border so bilinear filtering never reaches unbaked texels
        tol = 1.0 / max(abs(det) ** 0.5, 1e-6)
        inside = (w0 >= -tol) & (w1 >= -tol) & (w2 >= -tol)
        exact = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        sub = face_map[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1]
        take = exact | (inside & (sub < 0))
        sub[take] = f
        bary_map[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1][take] = np.stack([w0, w1, w2], -1)[take]
    return face_map, bary_map


def fill_empty_texels(texture: np.ndarray, filled: np.ndarray) -> np.ndarray:
    """Copy the nearest baked texel into every empty one (hides seams under filtering/mipmaps)."""
    if filled.all() or not filled.any():
        return texture
    idx = ndimage.distance_transform_edt(~filled, return_distances=False, return_indices=True)
    return texture[idx[0], idx[1]]


# ------------------------------------------------------------------------------------ render
def view_rotation(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    """World (y-up) → camera rotation for a camera orbiting the origin.

    Azimuth 0 / elevation 0 looks from +z towards the origin; positive azimuth moves the
    camera towards +x, positive elevation moves it up. Camera axes: x right, y up, z towards
    the viewer.
    """
    a, e = np.radians(azimuth_deg), np.radians(elevation_deg)
    ry = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    return rx @ ry


def splat_render(
    points: np.ndarray,
    normals: np.ndarray,
    colors: np.ndarray,
    *,
    azimuth: float,
    elevation: float,
    size: int = 512,
    background: tuple[int, int, int] = (24, 26, 30),
    shade: bool = True,
    mark_backfaces: bool = True,
) -> np.ndarray:
    """Orthographic z-buffered splat of dense surface samples (headless, CPU only).

    Each sample covers 2×2 pixels. With `mark_backfaces`, samples whose normal points away
    from the camera are drawn dark red, so holes that expose the inside of the surface show
    up in the review renders.
    """
    r = view_rotation(azimuth, elevation)
    p = points.astype(np.float64) @ r.T
    n = normals.astype(np.float64) @ r.T
    scale = size * 0.5 / 0.62  # unit-size object with a margin
    fx = np.floor(p[:, 0] * scale + size / 2 - 0.5).astype(np.int64)
    fy = np.floor(-p[:, 1] * scale + size / 2 - 0.5).astype(np.int64)
    col = colors.astype(np.float64)
    if shade:
        light = np.array([0.35, 0.5, 0.8])
        light /= np.linalg.norm(light)
        col = col * (0.45 + 0.6 * np.clip(n @ light, 0, 1))[:, None]
    if mark_backfaces:
        col[n[:, 2] < -0.05] = (150, 20, 30)
    col = np.clip(col, 0, 255).astype(np.uint8)
    order = np.argsort(p[:, 2], kind="stable")  # far → near; the last write wins
    fx, fy, col = fx[order], fy[order], col[order]
    depth_rank = np.full((size, size), -1, dtype=np.int64)
    img = np.empty((size, size, 3), dtype=np.uint8)
    img[:] = background
    rank = np.arange(len(fx))
    for dx in (0, 1):
        for dy in (0, 1):
            x, y = fx + dx, fy + dy
            ok = (x >= 0) & (x < size) & (y >= 0) & (y < size)
            np.maximum.at(depth_rank, (y[ok], x[ok]), rank[ok])
    hit = depth_rank >= 0
    img[hit] = col[depth_rank[hit]]
    return img


def square_object_crop(rgb: np.ndarray, mask: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Tight bounding box of `mask`, padded to a square, resized → (rgb·mask float, mask float)."""
    from PIL import Image

    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros((size, size, 3), np.float32), np.zeros((size, size), np.float32)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    side = max(x1 - x0, y1 - y0)
    canvas = np.zeros((side, side, 4), dtype=np.uint8)
    oy, ox = (side - (y1 - y0)) // 2, (side - (x1 - x0)) // 2
    canvas[oy : oy + y1 - y0, ox : ox + x1 - x0, :3] = rgb[y0:y1, x0:x1] * mask[y0:y1, x0:x1, None]
    canvas[oy : oy + y1 - y0, ox : ox + x1 - x0, 3] = mask[y0:y1, x0:x1] * 255
    a = np.asarray(Image.fromarray(canvas, "RGBA").resize((size, size), Image.BILINEAR)).astype(np.float32)
    return a[:, :, :3], a[:, :, 3] / 255


def estimate_input_view(
    points: np.ndarray,
    normals: np.ndarray,
    colors: np.ndarray,
    target_rgb: np.ndarray,
    target_mask: np.ndarray,
    *,
    azimuths: tuple[float, ...] = tuple(range(0, 360, 10)),
    elevations: tuple[float, ...] = (0, 10, 20, 30, 45),
    size: int = 64,
) -> dict:
    """Which orbit view of the generated object looks most like the input photo?

    The generator places the object in its own canonical pose, not the photo's. This renders
    the textured result from a grid of viewpoints (orthographic) and scores silhouette and
    colour agreement with the cut-out photo, both cropped to the object. Returns the best
    {azimuthDeg, elevationDeg, score}; it is an estimate used only for the initial camera.
    """
    t_rgb, t_mask = square_object_crop(target_rgb, target_mask.astype(bool), size)
    sentinel = (255, 0, 255)

    def score(az: float, el: float) -> float:
        img = splat_render(points, normals, colors, azimuth=az, elevation=el, size=160, background=sentinel, shade=False, mark_backfaces=False)
        r_rgb, r_mask = square_object_crop(img, ~np.all(img == sentinel, axis=-1), size)
        return float(np.abs(r_rgb - t_rgb).mean() / 255 + np.abs(r_mask - t_mask).mean())

    best = min(((score(az, el), az, el) for az in azimuths for el in elevations), key=lambda t: t[0])
    fine = [(score(best[1] + da, best[2] + de), best[1] + da, best[2] + de) for da in (-5, 0, 5) for de in (-5, 0, 5) if (da, de) != (0, 0)]
    s, az, el = min([best, *fine], key=lambda t: t[0])
    return {"azimuthDeg": float(az % 360), "elevationDeg": float(el), "score": round(s, 4)}


# --------------------------------------------------------------------------------------- GLB
def _pad4(b: bytes, fill: bytes = b"\x00") -> bytes:
    return b + fill * (-len(b) % 4)


def write_glb(
    vertices: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    uv: np.ndarray | None = None,
    image_bytes: bytes | None = None,
    image_mime: str = "image/jpeg",
    *,
    name: str = "object",
    generator: str = "orimiru image-to-3d",
) -> bytes:
    """Minimal binary glTF 2.0: one mesh, one primitive, optional base-colour texture.

    No extensions (no Draco/meshopt/KTX2), so any loader reads it without extra decoders.
    """
    v = np.ascontiguousarray(vertices, dtype="<f4")
    n = np.ascontiguousarray(normals, dtype="<f4")
    idx_type, comp = ("<u2", 5123) if len(v) < 65536 else ("<u4", 5125)
    idx = np.ascontiguousarray(faces, dtype=idx_type).ravel()
    chunks: list[bytes] = []
    views: list[dict] = []
    accessors: list[dict] = []

    def add_view(data: bytes, target: int | None = None) -> int:
        offset = sum(len(c) for c in chunks)
        chunks.append(_pad4(data))
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(data)} | ({"target": target} if target else {}))
        return len(views) - 1

    def add_accessor(arr: np.ndarray, component: int, kind: str, target: int, minmax: bool = False) -> int:
        acc = {"bufferView": add_view(arr.tobytes(), target), "componentType": component, "count": len(arr) if kind != "SCALAR" else arr.size, "type": kind}
        if minmax:
            acc["min"], acc["max"] = arr.min(0).tolist(), arr.max(0).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    attributes = {"POSITION": add_accessor(v, 5126, "VEC3", 34962, minmax=True), "NORMAL": add_accessor(n, 5126, "VEC3", 34962)}
    if uv is not None:
        attributes["TEXCOORD_0"] = add_accessor(np.ascontiguousarray(uv, dtype="<f4"), 5126, "VEC2", 34962)
    indices = add_accessor(idx, comp, "SCALAR", 34963)
    material: dict = {"name": "surface", "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 0.85}, "doubleSided": True}
    doc: dict = {
        "asset": {"version": "2.0", "generator": generator},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": name}],
        "meshes": [{"name": name, "primitives": [{"attributes": attributes, "indices": indices, "material": 0, "mode": 4}]}],
        "materials": [material],
    }
    if uv is not None and image_bytes is not None:
        doc["images"] = [{"bufferView": add_view(image_bytes), "mimeType": image_mime}]
        doc["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
        doc["textures"] = [{"source": 0, "sampler": 0}]
        material["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
    doc["accessors"], doc["bufferViews"] = accessors, views
    binary = b"".join(chunks)
    doc["buffers"] = [{"byteLength": len(binary)}]
    js = _pad4(json.dumps(doc, separators=(",", ":")).encode(), b" ")
    total = 12 + 8 + len(js) + 8 + len(binary)
    return b"".join(
        [struct.pack("<4sII", b"glTF", 2, total), struct.pack("<I4s", len(js), b"JSON"), js, struct.pack("<I4s", len(binary), b"BIN\x00"), binary]
    )


_COMPONENT = {5121: "<u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def read_glb(data: bytes) -> dict:
    """Parse a GLB written by `write_glb` (used by tests and to verify exports)."""
    magic, version, total = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2 or total != len(data):
        raise ValueError("not a valid GLB container")
    jlen, jtype = struct.unpack_from("<I4s", data, 12)
    if jtype != b"JSON":
        raise ValueError("first chunk is not JSON")
    doc = json.loads(data[20 : 20 + jlen])
    blen, btype = struct.unpack_from("<I4s", data, 20 + jlen)
    if btype != b"BIN\x00":
        raise ValueError("second chunk is not BIN")
    binary = data[28 + jlen : 28 + jlen + blen]

    def accessor(i: int) -> np.ndarray:
        a = doc["accessors"][i]
        bv = doc["bufferViews"][a["bufferView"]]
        w = _WIDTH[a["type"]]
        arr = np.frombuffer(binary, dtype=_COMPONENT[a["componentType"]], count=a["count"] * w, offset=bv.get("byteOffset", 0))
        return arr.reshape(-1, w) if w > 1 else arr

    prim = doc["meshes"][0]["primitives"][0]
    out = {"json": doc, "vertices": accessor(prim["attributes"]["POSITION"]), "normals": accessor(prim["attributes"]["NORMAL"])}
    out["faces"] = accessor(prim["indices"]).reshape(-1, 3)
    if "TEXCOORD_0" in prim["attributes"]:
        out["uv"] = accessor(prim["attributes"]["TEXCOORD_0"])
    if doc.get("images"):
        bv = doc["bufferViews"][doc["images"][0]["bufferView"]]
        out["image"] = bytes(binary[bv.get("byteOffset", 0) : bv.get("byteOffset", 0) + bv["byteLength"]])
    return out
