import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "count_anything_postprocess", Path(__file__).parents[1] / "pipelines" / "count-anything" / "postprocess.py"
)
pp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pp)


def _rect(h, w, y0, y1, x0, x1):
    m = np.zeros((h, w), bool)
    m[y0:y1, x0:x1] = True
    return m


def test_filter_by_area_orders_by_score():
    masks = np.stack(
        [
            _rect(100, 100, 0, 1, 0, 1),
            _rect(100, 100, 0, 20, 0, 20),
            _rect(100, 100, 0, 90, 0, 90),
            _rect(100, 100, 50, 70, 50, 70),
        ]
    )
    order = pp.filter_masks(masks, np.array([0.9, 0.5, 0.99, 0.8]), min_area_frac=0.001, max_area_frac=0.5)
    assert order.tolist() == [3, 1]  # tiny and huge dropped; best score first


def test_dedupe_keeps_best_of_near_duplicates_but_not_nested_parts():
    a = _rect(100, 100, 10, 50, 10, 50)
    a_dup = _rect(100, 100, 10, 50, 10, 48)  # IoU 0.95 with a
    part = _rect(100, 100, 10, 30, 10, 30)  # inside a, IoU 0.25
    masks = np.stack([a, a_dup, part])
    assert pp.dedupe_masks(masks, np.array([0, 1, 2]), iou_thresh=0.8) == [0, 2]
    assert pp.dedupe_masks(masks, np.array([1, 0, 2]), iou_thresh=0.8) == [1, 2]


def test_overlap_pairs_flags_containment_only():
    whole = _rect(100, 100, 10, 50, 10, 50)
    part = _rect(100, 100, 10, 30, 10, 30)
    other = _rect(100, 100, 60, 90, 60, 90)
    touching = _rect(100, 100, 45, 80, 45, 80)  # small overlap with whole
    assert pp.overlap_pairs(np.stack([whole, part, other, touching]), min_containment=0.6) == [[0, 1]]


def test_polygon_and_bbox_use_top_left_pixel_coordinates():
    m = _rect(40, 60, 5, 15, 20, 50)
    assert pp.bbox_of(m) == [20, 5, 30, 10]
    (poly,) = pp.mask_to_polygons(m, epsilon=0.5)
    xs, ys = poly[0::2], poly[1::2]
    assert (min(xs), max(xs), min(ys), max(ys)) == (20, 49, 5, 14)
    assert pp.mask_to_polygons(_rect(40, 60, 0, 1, 0, 1)) == []  # degenerate speck


def test_masked_average_pool_weights_partial_patches_and_normalises():
    feat = np.zeros((2, 2, 3), np.float32)
    feat[0, 0] = [1, 0, 0]
    feat[0, 1] = [0, 1, 0]
    left_only = _rect(8, 8, 0, 4, 0, 4)  # exactly patch (0, 0)
    spans = _rect(8, 8, 0, 4, 0, 6)  # all of (0,0), half of (0,1)
    v = pp.masked_average_pool(feat, np.stack([left_only, spans]))
    np.testing.assert_allclose(v[0], [1, 0, 0], atol=1e-6)
    np.testing.assert_allclose(v[1], np.array([2, 1, 0]) / np.sqrt(5), atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1, atol=1e-6)


def test_centering_removes_shared_component():
    rng = np.random.default_rng(0)
    common = np.array([10.0, 0, 0, 0])
    a = common + np.array([0, 1, 0, 0])
    b = common + np.array([0, 0, 1, 0])
    raw = np.stack([a, a + rng.normal(0, 0.01, 4), b, b + rng.normal(0, 0.01, 4)])
    unit = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    assert unit[0] @ unit[2] > 0.95  # looks "similar" before centring
    c = pp.center_and_normalize(raw)
    assert c[0] @ c[1] > 0.95 and c[0] @ c[2] < -0.9
    np.testing.assert_allclose(np.linalg.norm(c, axis=1), 1, atol=1e-6)
