"""Pure functions of the Find Anything pipeline (no GPU, no model)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
PIPE = ROOT / "pipelines" / "find-anything"
FIXTURE = ROOT / "frontend" / "src" / "demos" / "find-anything" / "fixtures" / "scoring.json"

_spec = importlib.util.spec_from_file_location("find_anything_post", PIPE / "fa_post.py")
fp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fp)


# ---------------------------------------------------------------- crop geometry


def test_square_crop_box_is_square_centred_and_padded():
    x0, y0, x1, y1 = fp.square_crop_box([100, 200, 40, 20], pad_frac=0.25)
    assert (x1 - x0, y1 - y0) == (60, 60)  # max(40, 20) * 1.5
    assert ((x0 + x1) / 2, (y0 + y1) / 2) == (120, 210)


def test_square_crop_box_min_side():
    x0, y0, x1, y1 = fp.square_crop_box([10, 10, 4, 6], pad_frac=0.0, min_side=48)
    assert (x1 - x0, y1 - y0) == (48, 48)


def test_extract_crop_fills_outside_image_and_outside_mask():
    img = np.full((20, 30, 3), 200, np.uint8)
    crop = fp.extract_crop(img, (-5, -5, 15, 15), fill=(1, 2, 3))
    assert crop.shape == (20, 20, 3)
    assert crop[0, 0].tolist() == [1, 2, 3]  # outside the image
    assert crop[10, 10].tolist() == [200, 200, 200]
    mask = np.zeros((20, 30), bool)
    mask[0:5, 0:5] = True
    masked = fp.extract_crop(img, (0, 0, 10, 10), mask=mask, fill=(1, 2, 3))
    assert masked[2, 2].tolist() == [200, 200, 200]
    assert masked[7, 7].tolist() == [1, 2, 3]  # inside the image, outside the mask


def test_extract_crop_entirely_outside_is_fill():
    img = np.zeros((10, 10, 3), np.uint8)
    assert (fp.extract_crop(img, (50, 50, 60, 60), fill=(9, 9, 9)) == 9).all()


def test_bbox_polygons_and_overlaps_follow_the_shared_conventions():
    a = np.zeros((40, 40), bool)
    a[5:25, 10:30] = True
    b = np.zeros((40, 40), bool)
    b[8:14, 12:20] = True  # inside a
    c = np.zeros((40, 40), bool)
    c[30:38, 0:8] = True
    assert fp.bbox_of(a) == [10, 5, 20, 20]
    polys = fp.mask_to_polygons(a, epsilon=0.5)
    assert len(polys) == 1 and len(polys[0]) % 2 == 0
    assert fp.overlap_pairs(np.stack([a, b, c]), min_containment=0.6) == [[0, 1]]
    order = fp.filter_masks(
        np.stack([a, b, c]), np.array([0.5, 0.9, 0.7], np.float32), min_area_frac=0.0, max_area_frac=1.0
    )
    assert order.tolist() == [1, 2, 0]
    assert fp.dedupe_masks(np.stack([a, a, c]), np.array([0, 1, 2]), iou_thresh=0.8) == [0, 2]


# ---------------------------------------------------------------- calibration


def test_pair_probability_matches_closed_form():
    r = np.array([[1.0, 0.0], [0.0, 2.0]])
    t = np.array([[3.0, 0.0]])
    p = fp.pair_probability(r, t, scale=10.0, bias=-5.0)
    assert p.shape == (2, 1)
    assert p[0, 0] == pytest.approx(1 / (1 + np.exp(-5.0)))  # cosine 1
    assert p[1, 0] == pytest.approx(1 / (1 + np.exp(5.0)))  # cosine 0


def test_generic_baseline_is_logsumexp_of_generic_logits():
    r = np.array([[1.0, 0.0], [0.0, 1.0]])
    g = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    b = fp.generic_baseline(r, g, scale=2.0)
    assert b[0] == pytest.approx(np.log(np.exp(2.0) + np.exp(0.0) + np.exp(-2.0)), rel=1e-6)
    assert b[1] == pytest.approx(np.log(np.exp(0.0) + np.exp(2.0) + np.exp(0.0)), rel=1e-6)
    # large logits must not overflow
    assert np.isfinite(fp.generic_baseline(r, g, scale=5000.0)).all()


def test_match_probability_is_a_softmax_against_the_generic_prompts():
    r = np.array([[1.0, 0.0]])
    g = np.array([[0.6, 0.8], [0.0, 1.0]])  # cos 0.6 and 0.0
    q = np.array([[1.0, 0.0], [0.6, 0.8], [0.0, -1.0]])  # cos 1, 0.6, 0
    s = 10.0
    p = fp.match_probability(r, q, scale=s, baseline=fp.generic_baseline(r, g, scale=s))
    denom = np.exp(6.0) + np.exp(0.0)
    assert p[0, 0] == pytest.approx(np.exp(10.0) / (np.exp(10.0) + denom), rel=1e-5)
    assert p[0, 1] == pytest.approx(np.exp(6.0) / (np.exp(6.0) + denom), rel=1e-5)  # ties with a generic prompt: < 0.5
    assert p[0, 1] < 0.5 < p[0, 0]
    assert p[0, 2] < 0.01
    assert np.all((p >= 0) & (p <= 1))


def test_combine_embeddings_is_unit_length_and_between_inputs():
    a = np.array([[1.0, 0.0]])
    b = np.array([[0.0, 1.0]])
    c = fp.combine_embeddings(a, b)
    assert np.linalg.norm(c) == pytest.approx(1.0)
    assert c[0, 0] == pytest.approx(c[0, 1])


def test_scoring_fixture_shared_with_the_frontend():
    """The same fixture is asserted by search.test.ts, so Python and TypeScript agree."""
    fx = json.loads(FIXTURE.read_text())
    regions, scale = np.array(fx["regions"]), fx["scale"]
    base = fp.generic_baseline(regions, np.array(fx["generic"]), scale=scale)
    np.testing.assert_allclose(base, np.array(fx["baseline"]), rtol=1e-5)
    p = fp.match_probability(regions, np.array(fx["queries"]), scale=scale, baseline=np.array(fx["baseline"]))
    np.testing.assert_allclose(p, np.array(fx["probability"]), rtol=1e-5, atol=1e-9)


# ---------------------------------------------------------------- 2-D map


def test_pca_recovers_the_dominant_axes_deterministically():
    rng = np.random.default_rng(0)
    x = np.zeros((200, 5))
    x[:, 3] = rng.normal(0, 5, 200)  # largest variance
    x[:, 1] = rng.normal(0, 2, 200)
    x += rng.normal(0, 0.01, x.shape) + 7
    mean, comps = fp.pca_fit(x, 2)
    assert comps.shape == (2, 5)
    assert abs(comps[0, 3]) > 0.99 and abs(comps[1, 1]) > 0.99
    assert comps[0, 3] > 0 and comps[1, 1] > 0  # sign convention
    xy = fp.pca_project(x, mean, comps)
    assert np.allclose(xy.mean(0), 0, atol=1e-3)
    mean2, comps2 = fp.pca_fit(x[::-1], 2)
    np.testing.assert_allclose(comps, comps2, atol=1e-4)


def test_shift_to_image_space_moves_the_text_mean_onto_the_region_mean():
    region = np.array([[1.0, 0.0], [3.0, 0.0]])
    text = np.array([[0.0, 5.0], [0.0, 7.0]])
    shifted = fp.shift_to_image_space(text, region)
    np.testing.assert_allclose(shifted.mean(0), region.mean(0))
    np.testing.assert_allclose(shifted[1] - shifted[0], text[1] - text[0])


def test_normalize_map_fits_points_and_clips_extra():
    pts = np.array([[0.0, 0.0], [10.0, 4.0]])
    p, e = fp.normalize_map(pts, np.array([[100.0, 2.0], [5.0, 2.0]]))
    assert p.min() == -1 and p.max() == 1
    assert p[1].tolist() == pytest.approx([1.0, 0.4])
    assert e[0].tolist() == pytest.approx([1.15, 0.0])
    assert e[1].tolist() == pytest.approx([0.0, 0.0])


# ---------------------------------------------------------------- queries


def test_normalize_query_text():
    assert fp.normalize_query_text("キーボード") == "きーぼーど"
    assert fp.normalize_query_text(" Fire  Extinguisher ") == "fireextinguisher"
    assert fp.normalize_query_text("ＭＯＵＳＥ") == "mouse"
    assert fp.normalize_query_text("ﾏｸﾞｶｯﾌﾟ") == "まぐかっぷ"


def test_prompts_for_fills_templates_and_lowercases_english():
    q = {"id": "x", "ja": "消火器", "en": "Fire Extinguisher", "group": "present"}
    t = {"en": ["{}", "a photo of a {}"], "ja": ["{}", "{}の写真"]}
    assert fp.prompts_for(q, "en", t) == ["fire extinguisher", "a photo of a fire extinguisher"]
    assert fp.prompts_for(q, "ja", t) == ["消火器", "消火器の写真"]


def test_validate_queries_rejects_malformed_lists():
    ok = {
        "queries": [
            {"id": "a", "ja": "机", "en": "desk", "group": "present"},
            {"id": "b", "ja": "猫", "en": "cat", "group": "absent", "yomi": "ねこ"},
        ]
    }
    fp.validate_queries(ok)
    for bad in (
        {"queries": []},
        {"queries": [ok["queries"][0]]},  # no absent query
        {"queries": [ok["queries"][0], {**ok["queries"][1], "id": "a"}]},  # duplicate id
        {"queries": [ok["queries"][0], {**ok["queries"][1], "group": "maybe"}]},
        {"queries": [ok["queries"][0], {**ok["queries"][1], "yomi": "ネコ"}]},  # reading must be hiragana
        {"queries": [ok["queries"][0], {**ok["queries"][1], "en": " "}]},
    ):
        with pytest.raises(ValueError):
            fp.validate_queries(bad)


def test_repository_query_and_sample_files_are_consistent():
    samples = json.loads((PIPE / "samples.json").read_text())
    queries = json.loads((PIPE / "queries.json").read_text())
    relevance = json.loads((PIPE / "eval_relevance.json").read_text())
    assert "MANUAL ANNOTATION" in relevance["_note"]
    for s in samples:
        assert s["source"]["license"] and s["source"]["url"].startswith("https://") and s["source"]["author"]
        entry = queries[s["id"]]
        fp.validate_queries(entry)
        n = len(entry["queries"])
        assert 15 <= n <= 30
        by_id = {q["id"]: q for q in entry["queries"]}
        # evaluation targets exist only for queries labelled present
        for qid in relevance[s["id"]]:
            assert by_id[qid]["group"] == "present"
        assert {q["id"] for q in entry["queries"] if q["group"] == "present"} == set(relevance[s["id"]])


# ---------------------------------------------------------------- evaluation rule


def test_region_hits_target():
    target = [100, 100, 100, 100]
    assert fp.region_hits_target([110, 110, 80, 80], target)
    assert not fp.region_hits_target([110, 110, 10, 10], target)  # a tiny part is not a hit
    assert fp.region_hits_target([110, 110, 10, 10], target, min_cover=0.0)
    assert not fp.region_hits_target([0, 0, 300, 300], target)  # mostly outside the target
    assert not fp.region_hits_target([300, 300, 10, 10], target)
