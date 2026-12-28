import json
import textwrap

import numpy as np
import pytest
from orimiru_common import export, pipeline
from orimiru_common.export import AssetWriter
from PIL import Image

PIPELINE_SRC = """
from pathlib import Path
import numpy as np
from PIL import Image
from orimiru_common.pipeline import Result, Sample

VERSION = "1"
NEEDS_GPU = False
MODELS = []
HERE = Path(__file__).parent
CALLS = HERE / "calls.txt"

def list_samples():
    src = {"origin": "synthetic", "description": "test", "license": "CC0-1.0"}
    return [
        Sample("good", {"ja": "良", "en": "Good"}, src, inputs=[HERE / "in.txt"], config={"k": 1}),
        Sample("bad", {"ja": "悪", "en": "Bad"}, src, config={"fail": True}),
    ]

def run(sample, out, ctx):
    with open(CALLS, "a") as f:
        f.write(sample.id + "\\n")
    out.image("thumbnail", "thumb.webp", Image.new("RGB", (8, 6)))
    if sample.config.get("fail"):
        raise RuntimeError("boom")
    out.array("features", "features.f32", np.arange(6, dtype=np.float32).reshape(2, 3))
    return Result(data_kind="ground-truth", image_size=(8, 6), data={"n": 2})
"""


@pytest.fixture
def fake_repo(tmp_path, monkeypatch):
    pdir = tmp_path / "pipelines"
    (pdir / "fake-demo").mkdir(parents=True)
    (pdir / "fake-demo" / "pipeline.py").write_text(textwrap.dedent(PIPELINE_SRC))
    (pdir / "fake-demo" / "in.txt").write_text("v1")
    public = tmp_path / "public"
    for mod in (pipeline, export):
        monkeypatch.setattr(mod, "PUBLIC_DEMOS_DIR", public)
    monkeypatch.setattr(pipeline, "PIPELINES_DIR", pdir)
    monkeypatch.setattr(pipeline, "LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr(pipeline, "use_local_model_cache", lambda: None)
    return tmp_path


def _calls(root):
    return (root / "pipelines" / "fake-demo" / "calls.txt").read_text().split()


def test_array_is_little_endian_row_major_with_shape(tmp_path):
    w = AssetWriter(tmp_path)
    w.array("m", "m.f32", np.array([[1, 2, 3], [4, 5, 6]], dtype=">f4"))
    assert w.assets["m"] == {"path": "m.f32", "kind": "binary", "dtype": "float32", "shape": [2, 3]}
    assert np.fromfile(tmp_path / "m.f32", dtype="<f4").tolist() == [1, 2, 3, 4, 5, 6]


def test_write_manifest_rejects_missing_asset_file(tmp_path):
    m = json.loads((export.SCHEMAS_DIR / "fixtures" / "valid-full.json").read_text())
    with pytest.raises(FileNotFoundError):
        export.write_manifest(tmp_path, m)


def test_runner_writes_valid_sample_and_isolates_failures(fake_repo):
    recs = {r["sample"]: r for r in pipeline.run_demo("fake-demo")}
    assert recs["good"]["status"] == "ok" and recs["bad"]["status"] == "failed"
    demo = fake_repo / "public" / "fake-demo"
    m = json.loads((demo / "good" / "manifest.json").read_text())
    export.validate_manifest(m)
    assert m["generation"]["dataKind"] == "ground-truth" and m["conventions"]["imageWidth"] == 8
    assert m["assets"]["features"]["bytes"] == 24
    assert Image.open(demo / "good" / "thumb.webp").size == (8, 6)
    assert not (demo / "bad").exists(), "a failed run must not publish a half-written sample"
    idx = json.loads((demo / "samples.json").read_text())
    assert [s["id"] for s in idx["samples"]] == ["good"] and idx["samples"][0]["thumbnail"] == "thumb.webp"
    log = [json.loads(x) for x in (fake_repo / "logs" / "inference-fake-demo.jsonl").read_text().splitlines()]
    assert {(r["sample"], r["ok"]) for r in log} == {("good", True), ("bad", False)}
    assert "boom" in next(r for r in log if not r["ok"])["error"]


def test_cache_skips_until_input_changes_or_force(fake_repo):
    pipeline.run_demo("fake-demo", sample_id="good")
    assert pipeline.run_demo("fake-demo", sample_id="good")[0]["status"] == "cached"
    assert _calls(fake_repo) == ["good"]
    pipeline.run_demo("fake-demo", sample_id="good", force=True)
    assert _calls(fake_repo) == ["good", "good"]
    (fake_repo / "pipelines" / "fake-demo" / "in.txt").write_text("v2")
    assert pipeline.run_demo("fake-demo", sample_id="good")[0]["status"] == "ok"
    assert len(_calls(fake_repo)) == 3


def test_missing_input_is_reported_blocked_not_run(fake_repo):
    (fake_repo / "pipelines" / "fake-demo" / "in.txt").unlink()
    rec = pipeline.run_demo("fake-demo", sample_id="good")[0]
    assert rec["status"] == "blocked" and "missing input" in rec["error"]
