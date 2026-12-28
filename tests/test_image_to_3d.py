"""Pure geometry of the Image to 3D pipeline (no GPU, no mesh library, root env)."""

import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

_PATH = Path(__file__).resolve().parents[1] / "pipelines" / "image-to-3d" / "postprocess.py"
_spec = importlib.util.spec_from_file_location("image_to_3d_postprocess", _PATH)
pp = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = pp
_spec.loader.exec_module(pp)


def cube(size: float = 1.0, offset=(0.0, 0.0, 0.0)):
    """Closed cube, outward (counter-clockwise) faces."""
    v = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=np.float32) * size + np.asarray(offset, np.float32)
    f = np.array(
        [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    )
    return v, f


def two_cubes():
    v1, f1 = cube(1.0)
    v2, f2 = cube(0.05, offset=(3, 3, 3))  # a floater
    return np.vstack([v1, v2]), np.vstack([f1, f2 + len(v1)])


# ----------------------------------------------------------------------------- clean-up
def test_cube_is_closed_and_outward():
    v, f = cube()
    s = pp.mesh_stats(v, f)
    assert s == {"vertices": 8, "faces": 12, "components": 1, "boundaryEdges": 0, "nonManifoldEdges": 0, "area": 6.0, "size": [1.0, 1.0, 1.0]}
    assert pp.signed_volume(v, f) == pytest.approx(1.0)


def test_small_components_are_removed_and_attributes_follow():
    v, f = two_cubes()
    colour = np.arange(len(v), dtype=np.float32)[:, None].repeat(3, 1)
    (v2, f2, c2), info = pp.remove_small_components(v, f, colour, min_ratio=0.02)
    assert info == {"components": 2, "componentsKept": 1, "facesRemoved": 12}
    assert len(v2) == 8 and len(f2) == 12 and f2.max() == 7
    assert np.array_equal(c2[:, 0], np.arange(8))  # the big cube's attributes, in order
    assert pp.mesh_stats(v2, f2)["components"] == 1


def test_large_second_component_is_kept():
    v1, f1 = cube(1.0)
    v2, f2 = cube(0.5, offset=(3, 0, 0))
    (v, f), info = pp.remove_small_components(np.vstack([v1, v2]), np.vstack([f1, f2 + 8]), min_ratio=0.02)
    assert info["componentsKept"] == 2 and len(f) == 24


def test_orient_outward_flips_inverted_mesh():
    v, f = cube()
    flipped, did = pp.orient_outward(v, f[:, ::-1])
    assert did and pp.signed_volume(v, flipped) > 0
    same, did = pp.orient_outward(v, f)
    assert not did and np.array_equal(same, f)


def test_vertex_normals_point_outward_and_are_unit():
    v, f = cube()
    n = pp.vertex_normals(v, f)
    assert np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-5)
    assert np.all(np.einsum("ij,ij->i", n, v - 0.5) > 0)


# ------------------------------------------------------------------------ normalisation
def test_normalize_to_unit_centres_scales_and_turns_z_up_into_y_up():
    v = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 4]], dtype=np.float32)  # tallest along z
    out, norm = pp.normalize_to_unit(v)
    assert np.allclose(out.max(0) - out.min(0), [0.5, 1.0, 0.25])  # z (4) became y and the unit side
    assert np.allclose((out.max(0) + out.min(0)) / 2, 0, atol=1e-6)
    assert norm["scale"] == pytest.approx(0.25)
    # the same transform applied to other points (e.g. Gaussians) lands in the same frame
    assert np.allclose(pp.apply_normalization(v, norm), out, atol=1e-6)
    # right-handed: x × (old z → y) = old -y → z
    assert np.linalg.det(pp.Z_UP_TO_Y_UP) == pytest.approx(1.0)


def test_quantize_points_roundtrip():
    p = np.array([[-0.5, 0, 0.5], [0.1234, -0.4321, 0.25]], dtype=np.float32)
    q = pp.quantize_points(p)
    assert q.dtype == np.int16 and q.min() == -32767 and q.max() == 32767
    assert np.allclose(q / 32767 * 0.5, p, atol=1e-5)


# ----------------------------------------------------------------------------- sampling
def test_sample_surface_lies_on_the_surface():
    v, f = cube()
    pts, fi, bary = pp.sample_surface(v, f, 5000, np.random.default_rng(0))
    assert np.allclose(bary.sum(1), 1, atol=1e-5) and bary.min() >= 0
    on_face = np.isclose(pts, 0, atol=1e-5) | np.isclose(pts, 1, atol=1e-5)
    assert on_face.any(axis=1).all()
    assert np.bincount(fi, minlength=12).min() > 250  # equal-area faces get similar shares


def test_rasterize_uv_and_fill():
    uv = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]], dtype=np.float32)
    face_map, bary = pp.rasterize_uv(uv, np.array([[0, 1, 2]]), 64)
    filled = face_map >= 0
    assert 0.25 < filled.mean() < 0.45  # a half-square of 0.8 × 0.8 plus the safety border
    assert face_map[10, 10] == 0 and face_map[60, 60] == -1
    # barycentric coordinates reproduce the texel centre
    y, x = 20, 15
    assert np.allclose(bary[y, x] @ uv * 64 - 0.5, [x, y], atol=1e-3)
    tex = np.zeros((64, 64, 3), np.uint8)
    tex[filled] = 200
    assert (pp.fill_empty_texels(tex, filled) == 200).all()


# ------------------------------------------------------------------------------- render
def test_view_rotation_conventions():
    assert np.allclose(pp.view_rotation(0, 0), np.eye(3))
    # camera on +x: world +x points at the viewer (camera +z)
    assert np.allclose(pp.view_rotation(90, 0) @ [1, 0, 0], [0, 0, 1], atol=1e-9)
    # camera above: world +y points at the viewer
    assert np.allclose(pp.view_rotation(0, 90) @ [0, 1, 0], [0, 0, 1], atol=1e-9)


def test_splat_render_shows_the_near_side():
    rng = np.random.default_rng(0)
    xy = rng.uniform(-0.3, 0.3, (40000, 2))
    front = np.column_stack([xy, np.full(len(xy), 0.2)])
    back = np.column_stack([xy, np.full(len(xy), -0.2)])
    pts = np.vstack([back, front])
    nrm = np.vstack([np.tile([0, 0, -1.0], (len(xy), 1)), np.tile([0, 0, 1.0], (len(xy), 1))])
    col = np.vstack([np.tile([0, 0, 255], (len(xy), 1)), np.tile([0, 255, 0], (len(xy), 1))])
    img = pp.splat_render(pts, nrm, col, azimuth=0, elevation=0, size=64, shade=False, mark_backfaces=False)
    assert tuple(img[32, 32]) == (0, 255, 0) and tuple(img[2, 2]) == (24, 26, 30)
    img = pp.splat_render(pts, nrm, col, azimuth=180, elevation=0, size=64, shade=False, mark_backfaces=False)
    assert tuple(img[32, 32]) == (0, 0, 255)


def test_estimate_input_view_finds_the_coloured_side():
    v, f = cube()
    v = (v - 0.5) * 0.6
    pts, fi, _ = pp.sample_surface(v, f, 60000, np.random.default_rng(1))
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True)
    normals = fn[fi]
    col = np.full((len(pts), 3), 90)
    col[fn[fi][:, 0] > 0.9] = (255, 40, 40)  # only the +x side is red
    target = np.full((80, 80, 3), (255, 40, 40), dtype=np.uint8)
    view = pp.estimate_input_view(pts, normals, col, target, np.ones((80, 80), bool), azimuths=tuple(range(0, 360, 30)), elevations=(0,))
    assert view["azimuthDeg"] == pytest.approx(90, abs=5.1) and abs(view["elevationDeg"]) <= 5


# ------------------------------------------------------------------------------ input image
def test_conditioning_image_crops_to_the_object_on_black():
    rgba = np.zeros((200, 300, 4), np.uint8)
    rgba[80:120, 100:200] = (255, 0, 0, 255)  # a 100 × 40 red object
    out = pp.conditioning_image(rgba, size=120, margin=1.2)
    assert out.shape == (120, 120, 3)
    assert tuple(out[60, 60]) == (255, 0, 0) and tuple(out[5, 60]) == (0, 0, 0)
    red = out[:, :, 0] > 128
    assert red.sum(1).max() == pytest.approx(100, abs=3)  # object width / 1.2 margin
    with pytest.raises(ValueError):
        pp.conditioning_image(np.zeros((10, 10, 4), np.uint8))


# ------------------------------------------------------------------------------------ GLB
def _jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (10, 200, 30)).save(buf, "JPEG")
    return buf.getvalue()


def test_glb_roundtrip_and_container_validity():
    v, f = cube()
    n = pp.vertex_normals(v, f)
    uv = np.random.default_rng(0).random((len(v), 2)).astype(np.float32)
    jpeg = _jpeg()
    glb = pp.write_glb(v, f, n, uv, jpeg, name="cube")
    assert glb[:4] == b"glTF" and int.from_bytes(glb[8:12], "little") == len(glb) and len(glb) % 4 == 0
    back = pp.read_glb(glb)
    assert np.array_equal(back["faces"], f) and np.allclose(back["vertices"], v)
    assert np.allclose(back["normals"], n) and np.allclose(back["uv"], uv)
    assert back["image"] == jpeg
    doc = back["json"]
    assert doc["asset"]["version"] == "2.0" and "extensionsRequired" not in doc and "extensionsUsed" not in doc
    pos = doc["accessors"][doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
    assert pos["min"] == [0, 0, 0] and pos["max"] == [1, 1, 1] and pos["count"] == 8
    idx = doc["accessors"][doc["meshes"][0]["primitives"][0]["indices"]]
    assert idx["componentType"] == 5123 and idx["count"] == 36  # uint16 below 65 536 vertices
    assert all(bv["byteOffset"] % 4 == 0 for bv in doc["bufferViews"])
    assert doc["images"][0]["mimeType"] == "image/jpeg"
    assert doc["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"] == {"index": 0}


def test_glb_without_texture_and_with_many_vertices_uses_uint32():
    v = np.random.default_rng(0).random((70000, 3)).astype(np.float32)
    f = np.arange(69999).reshape(-1, 3)
    glb = pp.write_glb(v, f, np.zeros_like(v))
    back = pp.read_glb(glb)
    assert back["json"]["accessors"][2]["componentType"] == 5125 and "images" not in back["json"]
    assert np.array_equal(back["faces"], f)


def test_read_glb_rejects_garbage():
    with pytest.raises(ValueError):
        pp.read_glb(b"not a glb file at all....")


# ------------------------------------------------------------------- published assets
PUBLIC = Path(__file__).resolve().parents[1] / "frontend" / "public" / "demos" / "image-to-3d"


@pytest.mark.parametrize("manifest", sorted(PUBLIC.glob("*/manifest.json")), ids=lambda p: p.parent.name)
def test_published_glb_matches_its_manifest(manifest):
    m = json.loads(manifest.read_text())
    glb = pp.read_glb((manifest.parent / m["assets"]["model"]["path"]).read_bytes())
    d = m["data"]
    assert len(glb["faces"]) == d["exportedFaces"] == d["stats"]["reduced"]["faces"]
    assert len(glb["vertices"]) == d["exportedVertices"]
    assert glb["faces"].max() < len(glb["vertices"])
    size = glb["vertices"].max(0) - glb["vertices"].min(0)
    assert size.max() == pytest.approx(1.0, abs=2e-3)  # unit size
    assert np.allclose((glb["vertices"].max(0) + glb["vertices"].min(0)) / 2, 0, atol=2e-3)  # centred
    assert np.allclose(np.linalg.norm(glb["normals"], axis=1), 1, atol=1e-3)
    assert glb["uv"].min() >= 0 and glb["uv"].max() <= 1
    img = Image.open(io.BytesIO(glb["image"]))
    assert img.format == "JPEG" and max(img.size) <= 1024
    assert m["assets"]["model"]["bytes"] <= 1_500_000
    pts = np.fromfile(manifest.parent / m["assets"]["points"]["path"], dtype="<i2").reshape(-1, 3)
    assert len(pts) == d["pointCount"] and (manifest.parent / m["assets"]["colors"]["path"]).stat().st_size == 3 * len(pts)
