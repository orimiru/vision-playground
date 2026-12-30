"""Pure functions of the CAD agent pipeline (no SolidCraft binary needed)."""

import importlib.util
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

_DIR = Path(__file__).resolve().parents[1] / "pipelines" / "cad-agent"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"cad_agent_{name}", _DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


mt = _load("meshtools")
cl = _load("cadlogic")


def cube_triangles(size: float = 1.0, offset=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Closed cube as a triangle soup, outward (counter-clockwise) faces."""
    v = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=np.float64) * size + np.asarray(offset)
    f = np.array(
        [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    )
    return v[f]


def to_stl(tris: np.ndarray) -> bytes:
    out = bytearray(b"\x00" * 80 + struct.pack("<I", len(tris)))
    for t in tris.astype("<f4"):
        out += struct.pack("<3f", 0, 0, 0) + t.tobytes() + b"\x00\x00"
    return bytes(out)


# ----------------------------------------------------------------------------- meshes
def test_stl_round_trip_and_bad_input():
    tris = cube_triangles(2.0)
    assert np.allclose(mt.parse_binary_stl(to_stl(tris)), tris)
    with pytest.raises(ValueError):
        mt.parse_binary_stl(b"solid ascii")
    with pytest.raises(ValueError):
        mt.parse_binary_stl(to_stl(tris)[:-3])


def test_cube_report_is_closed_with_exact_volume():
    rep = mt.mesh_report(cube_triangles(2.0, offset=(1, 1, 1)))
    assert rep["vertices"] == 8 and rep["triangles"] == 12 and rep["components"] == 1
    assert rep["boundaryEdges"] == rep["nonManifoldEdges"] == rep["misorientedEdges"] == 0
    assert rep["volumeMm3"] == pytest.approx(8.0)
    assert rep["areaMm2"] == pytest.approx(24.0)
    assert rep["bboxMin"] == [1, 1, 1] and rep["bboxMax"] == [3, 3, 3]


def test_missing_triangle_is_reported_as_open():
    rep = mt.mesh_report(cube_triangles()[:-1])
    assert rep["boundaryEdges"] == 3


def test_flipped_triangle_is_reported():
    tris = cube_triangles()
    tris[0] = tris[0][::-1]
    rep = mt.mesh_report(tris)
    assert rep["boundaryEdges"] == 0 and rep["misorientedEdges"] == 3


def test_two_cubes_are_two_components_and_shared_edge_is_non_manifold():
    apart = np.concatenate([cube_triangles(), cube_triangles(offset=(3, 0, 0))])
    assert mt.mesh_report(apart)["components"] == 2
    assert mt.mesh_report(apart)["volumeMm3"] == pytest.approx(2.0)
    touching = np.concatenate([cube_triangles(), cube_triangles(offset=(1, 1, 0))])  # share one edge
    assert mt.mesh_report(touching)["nonManifoldEdges"] == 1


def test_weld_merges_close_corners_and_drops_collapsed_triangles():
    tris = cube_triangles()
    tris = np.concatenate([tris, [[[0, 0, 0], [0, 0, 0.00001], [1, 0, 0]]]])
    v, f = mt.weld(tris)
    assert len(v) == 8 and len(f) == 12


def test_inside_out_cube_has_negative_volume():
    v, f = mt.weld(cube_triangles())
    assert mt.signed_volume(v, f[:, ::-1]) == pytest.approx(-1.0)


def test_relative_gap():
    assert mt.relative_gap(100.0, 99.0) == pytest.approx(0.01)
    assert mt.relative_gap(0.0, 0.0) == 0.0


def test_z_up_to_y_up_keeps_handedness_and_volume():
    v, f = mt.weld(cube_triangles(2.0))
    y = mt.z_up_to_y_up(np.array([[1.0, 2.0, 3.0]]))
    assert y.tolist() == [[1.0, 3.0, -2.0]]
    assert mt.signed_volume(mt.z_up_to_y_up(v), f) == pytest.approx(8.0)  # still outward


def test_glb_round_trip_is_valid_gltf():
    v, f = mt.weld(cube_triangles(2.0))
    data = mt.build_glb(v, f, name="cube")
    assert data[:4] == b"glTF" and len(data) % 4 == 0
    jlen = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20 : 20 + jlen])
    assert gltf["asset"]["version"] == "2.0" and "extensionsUsed" not in gltf
    assert gltf["accessors"][0]["componentType"] == 5123 and gltf["accessors"][0]["count"] == 36
    assert gltf["accessors"][1]["min"] == [0, 0, 0] and gltf["accessors"][1]["max"] == [2, 2, 2]
    v2, f2 = mt.parse_glb(data)
    assert np.allclose(v2, v) and np.array_equal(f2, f)
    with pytest.raises(ValueError):
        mt.parse_glb(data[:-4])


def test_glb_uses_32_bit_indices_for_large_meshes():
    v = np.random.default_rng(0).random((70000, 3))
    f = np.array([[0, 1, 69999]])
    gltf_len = struct.unpack_from("<I", mt.build_glb(v, f), 12)[0]
    gltf = json.loads(mt.build_glb(v, f)[20 : 20 + gltf_len])
    assert gltf["accessors"][0]["componentType"] == 5125
    assert np.array_equal(mt.parse_glb(mt.build_glb(v, f))[1], f)


def test_orbit_direction_convention():
    assert np.allclose(mt.orbit_direction(0, 0), [0, -1, 0])  # front view: camera on −y
    assert np.allclose(mt.orbit_direction(90, 0), [1, 0, 0])
    assert np.allclose(mt.orbit_direction(0, 90), [0, 0, 1], atol=1e-12)


def test_render_draws_the_cube_on_the_background():
    v, f = mt.weld(cube_triangles(2.0))
    img = mt.render_flat(v, f, size=64, background=(0, 0, 0))
    assert img.shape == (64, 64, 3) and img.dtype == np.uint8
    assert tuple(img[0, 0]) == (0, 0, 0)  # corner is background
    assert img[32, 32].min() > 60  # centre is the lit cube
    covered = (img.sum(axis=2) > 0).mean()
    assert 0.3 < covered < 0.9


# ----------------------------------------------------------------------------- logic
STEPS = [{"commands": [{"command": "a", "params": {}}, {"command": "b", "params": {"x": 1}}]}, {"commands": [{"command": "c", "params": {}}]}]
PARAMS = [{"name": "L", "unit": "mm", "default": 90, "values": [70, 90]}, {"name": "n_vent", "unit": "", "default": 3, "values": [2, 3, 4]}]


def test_flatten_prefixes():
    assert [c["command"] for c in cl.flatten(STEPS)] == ["a", "b", "c"]
    assert [c["command"] for c in cl.flatten(STEPS, 1)] == ["a", "b"]


def test_variant_grid_keys_and_param_args():
    grid = cl.variant_grid(PARAMS)
    assert len(grid) == 6 and grid[0] == {"L": 70, "n_vent": 2} and grid[-1] == {"L": 90, "n_vent": 4}
    assert cl.default_values(PARAMS) in grid
    assert cl.variant_key({"L": 70, "n_vent": 2}) == "L70-nvent2"
    assert cl.variant_key({"t": 2.5}) == "t2p5"
    assert cl.param_args(PARAMS, {"L": 70, "n_vent": 2}) == ["--param", "L=70 mm", "--param", "n_vent=2"]


def test_command_text_is_compact_and_keeps_japanese():
    assert cl.command_text({"command": "solid.fillet", "params": {"radius": 8, "name": "角"}}) == 'solid.fillet {"radius":8,"name":"角"}'


def test_attempt_summary_counts_only_this_part():
    records = [{"part": "a", "ok": True}, {"part": "a", "ok": False}, {"part": "b", "ok": True}, {"part": "probe", "ok": False}]
    assert cl.attempt_summary(records, "a") == {"runs": 2, "refused": 1}
    assert cl.attempt_summary(records, "c") == {"runs": 0, "refused": 0}


def test_check_measurement_passes_and_names_each_problem():
    rep = mt.mesh_report(cube_triangles(10.0))
    ok = cl.check_measurement(1000.0, rep, [0, 0, 0], [10, 10, 10], volume_tol=5e-4, bbox_tol_mm=0.01, bodies=1)
    assert ok == []
    bad = cl.check_measurement(1010.0, rep, [0, 0, 0], [10, 10, 10.5], volume_tol=5e-4, bbox_tol_mm=0.01, bodies=2)
    assert len(bad) == 3 and any("volume" in p for p in bad) and any("bounding box" in p for p in bad) and any("pieces" in p for p in bad)
    open_rep = mt.mesh_report(cube_triangles(10.0)[:-1])
    assert any("boundaryEdges" in p for p in cl.check_measurement(1000.0, open_rep, [0, 0, 0], [10, 10, 10], volume_tol=1, bbox_tol_mm=0.01, bodies=1))


# ----------------------------------------------------------------------------- authored parts
@pytest.mark.parametrize("path", sorted((_DIR / "parts").glob("*.json")), ids=lambda p: p.stem)
def test_part_files_are_complete(path: Path):
    part = json.loads(path.read_text())
    assert part["id"] == path.stem
    for key in ("title", "request"):
        assert part[key]["ja"] and part[key]["en"]
    assert len(part["steps"]) >= 5
    for step in part["steps"]:
        assert step["label"]["ja"] and step["label"]["en"] and step["commands"]
        for c in step["commands"]:
            assert set(c) == {"command", "params"}
    declared = {c["params"]["name"] for s in part["steps"] for c in s["commands"] if c["command"] == "parameters.add"}
    for p in part["parameters"]:
        assert p["name"] in declared and p["default"] in p["values"]
    for fix in part["corrections"]:
        assert fix["ja"] and fix["en"]
    # every sketch that is opened is finished inside the same step, so each step is a whole feature
    for step in part["steps"]:
        names = [c["command"] for c in step["commands"]]
        assert names.count("sketch.create") == names.count("sketch.finish")


def test_attempt_log_covers_every_part_and_its_corrections():
    records = [json.loads(line) for line in (_DIR / "authoring" / "attempts.jsonl").read_text().splitlines() if line.strip()]
    for path in (_DIR / "parts").glob("*.json"):
        part = json.loads(path.read_text())
        summary = cl.attempt_summary(records, part["id"])
        assert summary["runs"] >= 1 + len(part["corrections"])
        last = [r for r in records if r["part"] == part["id"]][-1]
        assert last["ok"] and last["commands"] == len(cl.flatten(part["steps"]))


# ----------------------------------------------------------------------------- published assets
_PUBLIC = Path(__file__).resolve().parents[1] / "frontend" / "public" / "demos" / "cad-agent"


@pytest.mark.parametrize("sample", ["enclosure", "hose-adapter", "bracket", "parts-tray"])
def test_published_meshes_are_closed_and_match_the_kernel_volume(sample: str):
    manifest = json.loads((_PUBLIC / sample / "manifest.json").read_text())
    data = manifest["data"]
    for row in [*data["steps"], *data["variants"]]:
        v, f = mt.parse_glb((_PUBLIC / sample / manifest["assets"][row["mesh"]]["path"]).read_bytes())
        assert len(v) == row["vertices"] and len(f) == row["triangles"]
        assert not any(mt.edge_report(f).values())
        # the display mesh is coarser than the check mesh, so the tolerance is wider (2 %)
        assert mt.relative_gap(mt.signed_volume(v, f), row["volumeMm3"]) < 0.02
        size_y_up = np.ptp(v, axis=0)
        assert np.allclose(sorted(size_y_up), sorted(row["sizeMm"]), atol=0.02)
