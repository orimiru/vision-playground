"""Pure functions of the change-detection pipeline (no GPU, no network)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipelines" / "change-detection"))

import cd_geometry as g  # noqa: E402
import cd_postprocess as pp  # noqa: E402

H_TEST = np.array([[1.02, 0.03, 12.0], [-0.02, 0.98, -7.0], [1e-5, -2e-5, 1.0]])


# ---------------------------------------------------------------- homography


def test_apply_h_identity_translation_and_projective_divide():
    pts = np.array([[0.0, 0.0], [10.0, 5.0]])
    assert np.allclose(g.apply_h(np.eye(3), pts), pts)
    assert np.allclose(g.apply_h(g.translation(3, -2), pts), pts + [3, -2])
    # third row scales w: (10, 5) → w = 1 + 0.1*10 = 2
    h = np.array([[1, 0, 0], [0, 1, 0], [0.1, 0, 1.0]])
    assert np.allclose(g.apply_h(h, pts), [[0, 0], [5, 2.5]])


def test_invert_h_round_trip_and_normalisation():
    pts = np.random.default_rng(0).uniform(0, 1000, (50, 2))
    inv = g.invert_h(H_TEST)
    assert inv[2, 2] == pytest.approx(1.0)
    assert np.allclose(g.apply_h(inv, g.apply_h(H_TEST, pts)), pts, atol=1e-6)
    assert np.allclose(g.normalize_h(H_TEST * 7.0), H_TEST)
    with pytest.raises(ValueError):
        g.normalize_h(np.array([[1, 0, 0], [0, 1, 0], [0, 0, 0.0]]))


def test_index_and_corner_conventions_differ_by_half_a_pixel():
    # A 2x scale about the corner origin keeps (0, 0) fixed in corner coordinates …
    scale2 = np.diag([2.0, 2.0, 1.0])
    h_idx = g.corner_to_index(scale2)
    # … so pixel index 0 (centre 0.5) lands on centre 1.0 = index 0.5
    assert np.allclose(g.apply_h(h_idx, [[0.0, 0.0]]), [[0.5, 0.5]])
    assert np.allclose(g.index_to_corner(h_idx), scale2)
    assert np.allclose(g.corner_to_index(g.index_to_corner(H_TEST)), H_TEST)


def test_scale_h_matches_resizing_both_images():
    pts = np.array([[100.0, 40.0], [640.0, 300.0]])
    hs = g.scale_h(H_TEST, 0.5, 0.25)
    assert np.allclose(g.apply_h(hs, pts * 0.5), g.apply_h(H_TEST, pts) * 0.25)


# ---------------------------------------------------------------- valid region


def test_valid_mask_identity_is_all_true_and_margin_shrinks_it():
    assert g.valid_mask(np.eye(3), (8, 6), (8, 6)).all()
    m = g.valid_mask(np.eye(3), (8, 6), (8, 6), margin=1.0)
    assert m.sum() == 6 * 4 and not m[0].any() and not m[:, 0].any() and m[1:5, 1:7].all()


def test_valid_mask_translation_exposes_uncovered_strip():
    # the source is shifted 3 px right and 2 px down inside the destination
    m = g.valid_mask(g.translation(3, 2), (10, 8), (10, 8))
    assert m.shape == (8, 10)
    assert not m[:2].any() and not m[:, :3].any() and m[2:, 3:].all()
    assert m.sum() == 6 * 7


def test_valid_mask_agrees_with_the_warped_outline():
    h = g.translation(20, 20) @ H_TEST  # keeps the whole warped source inside the destination
    m = g.valid_mask(h, (200, 150), (260, 200))
    quad = g.quad_in_dst(h, (200, 150))
    # corners of the outline bound the mask
    ys, xs = np.nonzero(m)
    assert xs.min() + 0.5 >= quad[:, 0].min() - 1e-6 and xs.max() + 0.5 <= quad[:, 0].max() + 1e-6
    assert ys.min() + 0.5 >= quad[:, 1].min() - 1e-6 and ys.max() + 0.5 <= quad[:, 1].max() + 1e-6
    # the number of covered pixels ≈ the area of the outline
    x, y = quad[:, 0], quad[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    assert m.sum() == pytest.approx(area, rel=0.03)


def test_valid_mask_rejects_points_behind_the_plane():
    # strong perspective: the line 1 - 0.02*x = 0 (x = 50) is the horizon of the inverse map
    h = np.array([[1, 0, 0], [0, 1, 0], [0.02, 0, 1.0]])
    m = g.valid_mask(h, (40, 20), (60, 20))
    assert m.any() and not m[:, 45:].any()


def test_reprojection_error_zero_for_same_and_exact_for_pure_shift():
    assert g.reprojection_error(H_TEST, H_TEST, (640, 480))["max"] == pytest.approx(0.0)
    e = g.reprojection_error(g.translation(3, 4) @ H_TEST, H_TEST, (640, 480))
    assert e["mean"] == pytest.approx(5.0) and e["max"] == pytest.approx(5.0)


def test_bbox_of_points():
    assert g.bbox_of_points(np.array([[3, 4], [10, 1], [5, 9]])) == [3.0, 1.0, 7.0, 8.0]


# ---------------------------------------------------------------- regions

# Same 8x6 map and expectations as frontend/src/demos/change-detection/regions.test.ts.
MAP = np.array(
    [
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 200, 220, 0, 0, 0, 0, 0],
        [0, 210, 0, 0, 0, 0, 90, 0],
        [0, 0, 120, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 255, 255, 255],
        [0, 0, 0, 0, 0, 255, 255, 255],
    ],
    dtype=np.uint8,
)


def test_extract_regions_matches_the_browser_implementation():
    r = pp.extract_regions(MAP, 100, scale=2)
    assert [x.bbox for x in r] == [[10, 8, 6, 4], [2, 2, 4, 6]]
    assert [x.area for x in r] == [24, 16]
    assert r[0].score == pytest.approx(1.0)
    assert r[1].score == pytest.approx((200 + 220 + 210 + 120) / 4 / 255)
    assert r[0].centroid == [13.0, 10.0]


def test_extract_regions_threshold_is_inclusive_and_min_area_filters():
    assert len(pp.extract_regions(MAP, 90)) == 3
    assert len(pp.extract_regions(MAP, 91)) == 2
    assert [x.area for x in pp.extract_regions(MAP, 121)] == [6, 3]
    assert [x.area for x in pp.extract_regions(MAP, 121, min_area=4)] == [6]
    assert pp.extract_regions(np.zeros((4, 4), np.uint8), 1) == []


def test_extract_regions_respects_valid_mask_and_returns_cropped_masks():
    valid = np.ones_like(MAP, dtype=bool)
    valid[4:, :] = False
    r = pp.extract_regions(MAP, 100, valid=valid)
    assert len(r) == 1 and r[0].mask.shape == (3, 2) and r[0].mask.sum() == 4
    assert MAP[r[0].mask_slice][r[0].mask].tolist() == [200, 220, 210, 120]


def test_extract_regions_on_synthetic_blobs():
    m = np.zeros((120, 160), np.uint8)
    yy, xx = np.mgrid[0:120, 0:160]
    m[(yy - 30) ** 2 + (xx - 40) ** 2 <= 15**2] = 200  # disc
    m[70:100, 100:150] = 150  # rectangle
    m[5, 5] = 255  # speck
    r = pp.extract_regions(m, 128, min_area=20)
    assert len(r) == 2
    assert r[0].bbox == [100, 70, 50, 30] and r[0].area == 1500
    assert r[1].bbox == [25, 15, 31, 31] and r[1].area == pytest.approx(np.pi * 15**2, rel=0.03)
    assert r[1].centroid == pytest.approx([40.5, 30.5])


# ---------------------------------------------------------------- matching metrics


def test_bbox_iou():
    assert pp.bbox_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert pp.bbox_iou([0, 0, 10, 10], [20, 20, 5, 5]) == 0.0
    assert pp.bbox_iou([0, 0, 10, 10], [5, 0, 10, 10]) == pytest.approx(50 / 150)
    assert pp.bbox_iou([0, 0, 0, 0], [0, 0, 0, 0]) == 0.0


def test_region_hits_part_rules():
    part = [100, 100, 40, 40]
    assert pp.region_hits_part([110, 110, 40, 40], part)  # IoU 900/2300
    assert not pp.region_hits_part([139, 139, 40, 40], part)  # corner touch
    assert pp.region_hits_part([115, 115, 10, 10], part)  # small, centred inside
    assert not pp.region_hits_part([0, 0, 240, 240], part)  # covers it but far too large


TRUTH = [
    {"id": "cup", "kind": "removed", "parts": [{"bbox": [100, 100, 40, 40]}]},
    {"id": "pen", "kind": "moved", "parts": [{"bbox": [300, 100, 20, 80]}, {"bbox": [500, 300, 80, 20]}]},
    {"id": "lamp", "kind": "changed", "parts": [{"bbox": [700, 500, 60, 60]}]},
]


def test_score_regions_item_and_part_level():
    s = pp.score_regions([[102, 98, 38, 44], [300, 100, 20, 80], [900, 20, 30, 30]], TRUTH)
    assert s["foundIds"] == ["cup", "pen"] and s["itemsFound"] == 2 and s["items"] == 3
    assert s["parts"] == 4 and s["partsFound"] == 2
    assert s["falseAlarms"] == 1 and s["falseAlarmIdx"] == [2]
    assert s["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert s["itemRecall"] == pytest.approx(2 / 3, abs=1e-4) and s["partRecall"] == 0.5
    assert s["f1"] == pytest.approx(2 / 3, abs=1e-4)


def test_score_regions_edge_cases():
    empty = pp.score_regions([], TRUTH)
    assert empty["precision"] == 1.0 and empty["itemRecall"] == 0.0 and empty["f1"] == 0.0
    perfect = pp.score_regions([p["bbox"] for t in TRUTH for p in t["parts"]], TRUTH)
    assert perfect["f1"] == 1.0 and perfect["partRecall"] == 1.0 and perfect["falseAlarms"] == 0


def test_kind_accuracy_only_judges_regions_that_hit_something():
    pred = [
        {"bbox": [100, 100, 40, 40], "kind": "removed"},
        {"bbox": [300, 100, 20, 80], "kind": "changed"},  # truth says moved
        {"bbox": [900, 20, 30, 30], "kind": "added"},  # false alarm: not judged
    ]
    assert pp.kind_accuracy(pred, TRUTH) == {"judged": 2, "correct": 1}


# ---------------------------------------------------------------- kinds


def test_classify_presence_needs_a_clear_imbalance():
    assert pp.classify_presence(2.0, 30.0) == "added"
    assert pp.classify_presence(30.0, 2.0) == "removed"
    assert pp.classify_presence(20.0, 25.0) == "changed"  # something in both photos
    assert pp.classify_presence(1.0, 8.0) == "changed"  # too weak to call


def test_pair_moved_requires_mutual_best_similarity_and_size():
    def unit(v):
        v = np.asarray(v, dtype=float)
        return v / np.linalg.norm(v)

    removed = np.stack([unit([1, 0, 0]), unit([0, 1, 0])])
    added = np.stack([unit([0.1, 1, 0]), unit([1, 0.1, 0]), unit([0, 0, 1])])
    assert [(i, j) for i, j, _ in pp.pair_moved(removed, added, [100, 100], [100, 110, 100])] == [(0, 1), (1, 0)]
    # very different size → not the same object
    assert [(i, j) for i, j, _ in pp.pair_moved(removed, added, [100, 100], [100, 900, 100])] == [(1, 0)]
    # dissimilar → nothing
    assert pp.pair_moved(removed[:1], added[2:], [100], [100]) == []
    # two removed regions competing for one added region: only the mutual best pairs
    both = np.stack([unit([1, 0, 0]), unit([1, 0.3, 0])])
    assert [(i, j) for i, j, _ in pp.pair_moved(both, np.stack([unit([1, 0.05, 0])]), [100, 100], [100])] == [(0, 0)]
    assert pp.pair_moved(np.zeros((0, 3)), added, [], [1, 1, 1]) == []
