"""Independent check of the published GLBs with trimesh (a loader this project did not write).

trimesh is not in the root env, so this is skipped by `make test`. Run it in the worker env:

    env -u VIRTUAL_ENV CUDA_VISIBLE_DEVICES= uv run --frozen --project pipelines/image-to-3d \
        --with pytest pytest -q -p no:cacheprovider tests/test_image_to_3d_glb_isolated.py
"""

import json
from pathlib import Path

import pytest

trimesh = pytest.importorskip("trimesh")

PUBLIC = Path(__file__).resolve().parents[1] / "frontend" / "public" / "demos" / "image-to-3d"


@pytest.mark.parametrize("manifest", sorted(PUBLIC.glob("*/manifest.json")), ids=lambda p: p.parent.name)
def test_trimesh_loads_the_glb_with_matching_counts_and_texture(manifest):
    m = json.loads(manifest.read_text())
    scene = trimesh.load(manifest.parent / m["assets"]["model"]["path"], process=False)
    meshes = list(scene.geometry.values())
    assert len(meshes) == 1
    mesh = meshes[0]
    assert len(mesh.faces) == m["data"]["exportedFaces"]
    assert len(mesh.vertices) == m["data"]["exportedVertices"]
    assert mesh.visual.uv is not None and len(mesh.visual.uv) == len(mesh.vertices)
    image = mesh.visual.material.baseColorTexture
    assert image is not None and max(image.size) == m["data"]["textureSize"]
    assert float(mesh.extents.max()) == pytest.approx(1.0, abs=2e-3)
    assert mesh.volume > 0  # faces wind outward
