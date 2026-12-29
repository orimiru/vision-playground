import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parents[1] / "pipelines" / "anomaly-inspect"
_spec = importlib.util.spec_from_file_location("anomaly_inspect_scoring", HERE / "ai_scoring.py")
sc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sc)


def test_image_score_is_mean_of_top_fraction():
    m = np.zeros((10, 10))
    m[0, 0], m[5, 5] = 1.0, 0.5
    assert sc.image_score(m, 0.01) == 1.0  # top 1 % of 100 patches = 1 patch
    assert sc.image_score(m, 0.02) == 0.75
    assert sc.image_score(np.array([[0.2, 0.4]]), 0.01) == 0.4  # never fewer than one patch


def test_calibration_uses_mean_plus_n_sigma_and_needs_two_scores():
    s = np.array([1.0, 2.0, 3.0])
    assert sc.calibrate_threshold(s, 3.0) == pytest.approx(2.0 + 3.0 * 1.0)
    assert sc.calibrate_threshold(s, 0.0) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        sc.calibrate_threshold(np.array([1.0]))


def test_display_scale_puts_threshold_at_50_and_quantisation_at_100():
    assert sc.to_display(0.12, 0.12) == pytest.approx(50.0)
    assert sc.to_display(np.array([0.0, 0.06, 0.24]), 0.12).tolist() == pytest.approx([0.0, 25.0, 100.0])
    q = sc.quantize_maps(np.array([[0.0, 50.0, 127.5, 400.0]]))
    assert q.dtype == np.uint8
    assert q.tolist() == [[0, 100, 255, 255]]


def test_auroc_perfect_inverted_random_and_ties():
    labels = np.array([0, 0, 1, 1], dtype=bool)
    assert sc.auroc(np.array([0.1, 0.2, 0.8, 0.9]), labels) == 1.0
    assert sc.auroc(np.array([0.9, 0.8, 0.2, 0.1]), labels) == 0.0
    assert sc.auroc(np.array([0.5, 0.5, 0.5, 0.5]), labels) == 0.5
    # one of four (good, defect) pairs is ordered wrongly → 0.75
    assert sc.auroc(np.array([0.1, 0.6, 0.5, 0.9]), labels) == 0.75
    with pytest.raises(ValueError):
        sc.auroc(np.array([0.1, 0.2]), np.array([True, True]))


def test_auroc_matches_pairwise_definition_on_random_data():
    rng = np.random.default_rng(0)
    scores = np.round(rng.normal(size=200), 1)  # rounding creates ties
    labels = rng.uniform(size=200) < 0.4
    pos, neg = scores[labels], scores[~labels]
    brute = ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (pos.size * neg.size)
    assert sc.auroc(scores, labels) == pytest.approx(brute)
    # works on n-d input (pixel maps) too
    assert sc.auroc(scores.reshape(10, 20), labels.reshape(10, 20)) == pytest.approx(brute)


def test_confusion_counts_every_image_once_and_flags_at_or_above():
    scores = np.array([10, 40, 60, 90, 30, 70, 50])
    labels = np.array([0, 0, 0, 1, 1, 1, 1], dtype=bool)
    c = sc.confusion(scores, labels, 50)
    assert c == {"caught": 3, "missed": 1, "falseAlarm": 1, "passed": 2}
    assert sum(c.values()) == len(scores)
    assert sc.confusion(scores, labels, 0)["missed"] == 0
    assert sc.confusion(scores, labels, 1000)["caught"] == 0


def test_best_balanced_threshold_minimises_errors():
    scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    labels = np.array([0, 0, 1, 0, 1, 1], dtype=bool)
    t, err = sc.best_balanced_threshold(scores, labels)
    assert err == 1
    assert sc.confusion(scores, labels, t)["missed"] + sc.confusion(scores, labels, t)["falseAlarm"] == 1


def test_pick_spread_includes_extremes_and_is_evenly_spaced():
    scores = np.array([5.0, 1.0, 9.0, 3.0, 7.0, 2.0, 8.0, 4.0, 6.0])
    picked = sc.pick_spread(scores, 3)
    assert [scores[i] for i in picked] == [1.0, 5.0, 9.0]
    assert sorted(sc.pick_spread(scores, 50)) == list(range(9))  # asking for more than exist returns all
    assert sc.pick_spread(scores, 1) == [2]
    assert len(set(sc.pick_spread(np.arange(100.0), 12))) == 12


def test_holdout_split_is_disjoint_and_covers_everything():
    keep, hold = sc.holdout_split(25, 10)
    assert hold == [9, 19]
    assert sorted(keep + hold) == list(range(25))
    assert not set(keep) & set(hold)


def test_smooth_preserves_mean_of_constant_and_spreads_a_peak():
    assert np.allclose(sc.smooth(np.full((7, 9), 3.0), 1.5), 3.0)
    m = np.zeros((15, 15))
    m[7, 7] = 1.0
    s = sc.smooth(m, 1.0)
    assert s[7, 7] < 1.0 and s[7, 8] > 0 and s[7, 7] == s.max()
    assert s.sum() == pytest.approx(1.0)
    assert np.array_equal(sc.smooth(m, 0), m)


def test_resize_bilinear_alignment():
    m = np.array([[0.0, 80.0]])
    out = sc.resize_bilinear(m, 1, 8)
    assert out[0].tolist() == pytest.approx([0, 0, 10, 30, 50, 70, 80, 80])  # same numbers as logic.test.ts
    assert np.allclose(sc.resize_bilinear(np.full((3, 4), 2.5), 9, 12), 2.5)
    assert sc.resize_bilinear(np.arange(12.0).reshape(3, 4), 3, 4) == pytest.approx(np.arange(12.0).reshape(3, 4))


def test_pixel_maps_shape_and_peak_location():
    maps = np.zeros((2, 4, 6))
    maps[1, 3, 5] = 1.0
    out = sc.pixel_maps(maps, 16, 24, 1.0)
    assert out.shape == (2, 16, 24) and out.dtype == np.float32
    assert out[0].max() == 0
    y, x = np.unravel_index(out[1].argmax(), out[1].shape)
    assert y >= 12 and x >= 20  # bottom-right cell stays bottom-right


def test_parse_defect_types():
    assert sc.parse_defect_types("normal") == []
    assert sc.parse_defect_types("missing,dirt") == ["missing", "dirt"]
    assert sc.parse_defect_types("wrong place, dirt") == ["wrong place", "dirt"]


def test_samples_json_records_a_commercial_licence_and_translates_every_defect_type():
    meta = json.loads((HERE / "samples.json").read_text())
    assert meta["license"] == "CC BY 4.0"
    assert all(
        "CC BY 4.0" in s["quote"] or "Attribution 4.0" in s["quote"] or "by/4.0" in s["quote"]
        for s in meta["licenseStatements"]
    )
    assert len(meta["download"]["sha256"]) == 64
    for t in meta["defectTypes"].values():
        assert t["ja"] and t["en"]
    assert {c["id"] for c in meta["categories"]} == {"pcb4", "cashew", "chewinggum", "capsules"}


def test_published_manifests_are_consistent_with_their_items():
    """Runs on the tracked public assets (skipped before the first `make infer`)."""
    pub = Path(__file__).parents[1] / "frontend" / "public" / "demos" / "anomaly-inspect"
    manifests = sorted(pub.glob("*/manifest.json"))
    if not manifests:
        pytest.skip("no published samples")
    meta = json.loads((HERE / "samples.json").read_text())
    known = {json.dumps(v, sort_keys=True) for v in meta["defectTypes"].values()}
    for mf in manifests:
        m = json.loads(mf.read_text())
        d = m["data"]
        items = json.loads((mf.parent / "items.json").read_text())
        scores, defect = np.array(items["all"]["scores"]), np.array(items["all"]["defect"])
        assert len(scores) == d["testGood"] + d["testDefect"]
        assert int(defect.sum()) == d["testDefect"]
        assert sc.auroc(scores, defect) == pytest.approx(d["imageAuroc"], abs=2e-3)  # scores are rounded to 0.01
        assert d["memoryImages"] + d["calibrationImages"] == d["trainGood"]
        gw, gh = d["grid"]
        heat = np.fromfile(mf.parent / "heat.u8", dtype=np.uint8)
        assert heat.size == len(items["items"]) * gw * gh
        assert m["assets"]["heat"]["shape"] == [len(items["items"]), gh, gw]
        assert m["source"]["origin"] == "public-dataset" and m["source"]["license"] == "CC BY 4.0"
        assert m["generation"]["dataKind"] == "model-output"
        for it in items["items"]:
            assert it["file"] in m["assets"]
            assert it["score"] in scores  # every published image is one of the test images
            assert it["defect"] or not it["truth"]  # good products carry no defect outline
            for t in it["types"]:
                assert json.dumps(t, sort_keys=True) in known, t  # no untranslated defect label
        # the hardest case of each class is published: lowest-scoring defect and highest-scoring good
        shown_bad = [it["score"] for it in items["items"] if it["defect"]]
        shown_good = [it["score"] for it in items["items"] if not it["defect"]]
        assert min(shown_bad) == scores[defect].min()
        assert max(shown_good) == scores[~defect].max()
