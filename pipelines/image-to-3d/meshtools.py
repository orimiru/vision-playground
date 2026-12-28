"""CPU stage of Image to 3D (runs in the worker env: fast-simplification, xatlas).

raw model output (raw.npz) → floaters removed → outward orientation → y-up unit size →
quadric decimation → UV atlas → texture bake → GLB + point cloud + review renders.
Geometry helpers live in postprocess.py (pure numpy/scipy, unit-tested in the root env).
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import postprocess as pp
from PIL import Image
from scipy.spatial import cKDTree

REVIEW_VIEWS = [("front", 0, 10), ("right", 90, 10), ("back", 180, 10), ("left", 270, 10), ("top", 0, 80), ("quarter", 35, 20)]


def decimate(vertices: np.ndarray, faces: np.ndarray, target_faces: int) -> tuple[np.ndarray, np.ndarray]:
    """Quadric edge-collapse decimation (fast-simplification, MIT)."""
    import fast_simplification

    if len(faces) <= target_faces:
        return vertices, faces
    v, f = fast_simplification.simplify(
        np.ascontiguousarray(vertices, dtype=np.float32),
        np.ascontiguousarray(faces, dtype=np.int32),
        target_count=target_faces,
        agg=5,
    )
    f = np.asarray(f, dtype=np.int64)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    v, f = pp.compact(np.asarray(v, dtype=np.float32), f)
    return v, f


def unwrap(vertices: np.ndarray, faces: np.ndarray, texture_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """UV atlas with xatlas (MIT) → (vertex mapping, faces, uv with origin top-left)."""
    import xatlas

    atlas = xatlas.Atlas()
    atlas.add_mesh(vertices, faces.astype(np.uint32))
    pack = xatlas.PackOptions()
    pack.resolution = texture_size
    pack.padding = 3
    pack.bilinear = True
    atlas.generate(pack_options=pack)
    vmap, indices, uv = atlas[0]
    return vmap.astype(np.int64), indices.astype(np.int64), uv.astype(np.float32)


def colors_from_vertices(query: np.ndarray, src_xyz: np.ndarray, src_rgb: np.ndarray, k: int = 3) -> np.ndarray:
    """Inverse-distance blend of the k nearest high-resolution mesh vertices' colours."""
    dist, idx = cKDTree(src_xyz).query(query, k=k, workers=-1)
    w = 1.0 / np.maximum(dist, 1e-6) ** 2
    return (src_rgb[idx] * w[..., None]).sum(1) / w.sum(1, keepdims=True)


def colors_from_gaussians(
    query: np.ndarray, xyz: np.ndarray, rgb: np.ndarray, opacity: np.ndarray, scale: np.ndarray, k: int = 8
) -> np.ndarray:
    """Opacity- and distance-weighted blend of the nearest 3D Gaussians' base colours.

    This reads the colour the model predicted in 3D directly (no rendering, so none of the
    non-commercial rasterisers upstream uses for texture baking are involved). Each Gaussian
    is treated as isotropic with its mean radius.
    """
    keep = opacity > 0.05
    xyz, rgb, opacity, sigma = xyz[keep], rgb[keep], opacity[keep], scale[keep].mean(1)
    dist, idx = cKDTree(xyz).query(query, k=k, workers=-1)
    s = np.maximum(sigma[idx], 1e-4)
    w = opacity[idx] * np.exp(-0.5 * (dist / s) ** 2) + 1e-8 / np.maximum(dist, 1e-6)
    return (rgb[idx] * w[..., None]).sum(1) / w.sum(1, keepdims=True)


def build(work: Path, cfg: dict) -> None:
    raw = np.load(work / "raw.npz")
    v0, f0 = raw["vertices"].astype(np.float32), raw["faces"].astype(np.int64)
    attrs = raw["vertex_attrs"]
    stats_raw = pp.mesh_stats(v0, f0)

    # 1. floaters, orientation
    (v1, f1, a1), floaters = pp.remove_small_components(v0, f0, attrs, min_ratio=cfg["minComponentRatio"])
    f1, flipped = pp.orient_outward(v1, f1)

    # 2. y-up, centred, unit size (the raw mesh is z-up in [-0.5, 0.5]^3)
    v1n, norm = pp.normalize_to_unit(v1)
    stats_clean = pp.mesh_stats(v1n, f1)

    # 3. polygon reduction
    v2, f2 = decimate(v1n, f1, cfg["targetFaces"])
    f2, _ = pp.orient_outward(v2, f2)
    stats_reduced = pp.mesh_stats(v2, f2)

    # 4. UV atlas, normals (computed before UV seams split vertices, so seams shade smoothly)
    normals2 = pp.vertex_normals(v2, f2)
    vmap, f3, uv = unwrap(v2, f2, cfg["textureSize"])
    v3, n3 = v2[vmap], normals2[vmap]

    # 5. texture: every covered texel → its 3D position → colour predicted by the model
    size = cfg["textureSize"]
    face_map, bary = pp.rasterize_uv(uv, f3, size)
    filled = face_map >= 0
    tri = v3[f3[face_map[filled]]]
    pos = np.einsum("nk,nkd->nd", bary[filled], tri)
    if cfg["colorSource"] == "gaussians":
        gs_xyz = pp.apply_normalization(raw["gs_xyz"], norm)
        rgb = colors_from_gaussians(pos, gs_xyz, raw["gs_rgb"], raw["gs_opacity"], raw["gs_scale"] * norm["scale"])
    else:
        rgb = colors_from_vertices(pos, v1n, a1[:, :3])
    texture = np.zeros((size, size, 3), dtype=np.uint8)
    texture[filled] = np.clip(rgb * 255 + 0.5, 0, 255).astype(np.uint8)
    texture = pp.fill_empty_texels(texture, filled)
    buf = io.BytesIO()
    Image.fromarray(texture).save(buf, "JPEG", quality=cfg["textureQuality"], optimize=True, subsampling=1)
    jpeg = buf.getvalue()
    texture = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"))  # what viewers will see

    # 6. GLB (verified by reading it back)
    glb = pp.write_glb(v3, f3, n3, uv, jpeg, name=cfg["sampleId"])
    back = pp.read_glb(glb)
    assert back["faces"].shape == f3.shape and np.array_equal(back["faces"], f3)
    assert np.allclose(back["vertices"], v3) and back["image"] == jpeg
    (work / "model.glb").write_bytes(glb)

    # 7. point cloud for the point view (surface samples with the texture's colours)
    rng = np.random.default_rng(0)
    p, fi, b = pp.sample_surface(v3, f3, cfg["points"], rng)
    p_uv = np.einsum("nk,nkd->nd", b, uv[f3[fi]])
    np.savez(work / "points.npz", xyz=pp.quantize_points(p), rgb=pp.sample_texture(texture, p_uv))

    # 8. review renders (CPU splatting of dense samples of the *exported* mesh)
    debug = Path(cfg["debugDir"])
    debug.mkdir(parents=True, exist_ok=True)
    n_dense = 1_500_000
    dp, dfi, db = pp.sample_surface(v3, f3, n_dense, rng)
    d_uv = np.einsum("nk,nkd->nd", db, uv[f3[dfi]])
    d_rgb = pp.sample_texture(texture, d_uv)
    d_n = np.einsum("nk,nkd->nd", db, n3[f3[dfi]])
    rs = cfg["renderSize"]
    tex_row = [pp.splat_render(dp, d_n, d_rgb, azimuth=az, elevation=el, size=rs) for _, az, el in REVIEW_VIEWS]
    clay = np.full_like(d_rgb, 200)
    clay_row = [pp.splat_render(dp, d_n, clay, azimuth=az, elevation=el, size=rs) for _, az, el in REVIEW_VIEWS]
    cond = np.asarray(Image.open(work / "cond.png").convert("RGB").resize((rs, rs), Image.LANCZOS))
    sheet = np.vstack([np.hstack([cond, *tex_row]), np.hstack([np.zeros_like(cond), *clay_row])])
    Image.fromarray(sheet).save(debug / f"{cfg['sampleId']}-turntable.jpg", quality=88)
    Image.fromarray(texture).save(debug / f"{cfg['sampleId']}-texture.jpg", quality=88)
    # which view of the result matches the photo (initial camera of the viewer)
    cut = np.asarray(Image.open(work / "cutout.png").convert("RGBA"))
    sub = rng.choice(n_dense, 250_000, replace=False)
    view = pp.estimate_input_view(dp[sub], d_n[sub], d_rgb[sub], cut[:, :, :3], cut[:, :, 3] > 128)
    match = pp.splat_render(dp, d_n, d_rgb, azimuth=view["azimuthDeg"], elevation=view["elevationDeg"], size=rs, shade=False)
    Image.fromarray(np.hstack([cond, match])).save(debug / f"{cfg['sampleId']}-input-view.jpg", quality=88)
    # sample thumbnail: the generated result seen from the photo's viewpoint
    thumb = pp.splat_render(dp, d_n, d_rgb, azimuth=view["azimuthDeg"], elevation=view["elevationDeg"], size=640, shade=False, mark_backfaces=False)
    Image.fromarray(thumb).resize((320, 320), Image.LANCZOS).save(work / "thumb.png")

    (work / "mesh.json").write_text(
        json.dumps(
            {
                "raw": stats_raw,
                "cleaned": stats_clean,
                "reduced": stats_reduced,
                "floaters": floaters | {"windingFlipped": flipped},
                "exportedVertices": int(len(v3)),
                "textureSize": size,
                "textureBytes": len(jpeg),
                "glbBytes": len(glb),
                "colorSource": cfg["colorSource"],
                "normalization": norm,
                "inputView": view,
                "atlasCoverage": round(float(filled.mean()), 3),
            },
            indent=1,
        )
    )
    print(
        f"  [worker] mesh: {stats_raw['faces']} → {stats_clean['faces']} (floaters removed: "
        f"{floaters['components'] - floaters['componentsKept']}) → {stats_reduced['faces']} faces; "
        f"{len(v3)} vertices with seams; GLB {len(glb) / 1e6:.2f} MB (texture {len(jpeg) / 1e3:.0f} kB)",
        flush=True,
    )
