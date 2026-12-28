from orimiru_common import cache


def _key(tmp_path, **over):
    inp = tmp_path / "in.png"
    if not inp.exists():
        inp.write_bytes(b"pixels")
    base = dict(
        pipeline="p",
        version="1",
        code="c0",
        inputs=[inp],
        config={"thr": 0.5},
        models=[{"name": "m", "revision": "r1"}],
    )
    return cache.compute_key(**(base | over))


def test_key_is_stable(tmp_path):
    assert _key(tmp_path) == _key(tmp_path)


def test_key_changes_with_model_config_code_version(tmp_path):
    base = _key(tmp_path)
    assert _key(tmp_path, models=[{"name": "m", "revision": "r2"}]) != base
    assert _key(tmp_path, config={"thr": 0.6}) != base
    assert _key(tmp_path, code="c1") != base
    assert _key(tmp_path, version="2") != base


def test_key_changes_with_input_content(tmp_path):
    base = _key(tmp_path)
    (tmp_path / "in.png").write_bytes(b"other pixels")
    assert _key(tmp_path) != base


def test_code_digest_tracks_pipeline_source(tmp_path):
    (tmp_path / "pipeline.py").write_text("A = 1\n")
    a = cache.code_digest(tmp_path)
    (tmp_path / "pipeline.py").write_text("A = 2\n")
    assert cache.code_digest(tmp_path) != a


def test_fresh_requires_manifest_and_matching_key(tmp_path):
    assert not cache.is_fresh(tmp_path, "k")
    cache.mark(tmp_path, "k")
    assert not cache.is_fresh(tmp_path, "k")  # no manifest yet
    (tmp_path / "manifest.json").write_text("{}")
    assert cache.is_fresh(tmp_path, "k")
    assert not cache.is_fresh(tmp_path, "other")
