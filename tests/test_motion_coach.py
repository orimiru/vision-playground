"""Motion Coach: pure post-processing of pose tracks, face/wordmark redaction, sample spec."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1] / "pipelines" / "motion-coach"


@pytest.fixture(scope="module")
def mods():
    sys.path.insert(0, str(HERE))
    try:
        for name in ("postprocess", "media"):
            sys.modules.pop(name, None)
        import media
        import postprocess

        yield postprocess, media
    finally:
        sys.path.remove(str(HERE))
        for name in ("postprocess", "media"):
            sys.modules.pop(name, None)


def _track(t: int = 10) -> np.ndarray:
    k = np.zeros((t, 17, 3))
    k[..., 2] = 0.9
    k[:, [0, 1, 2, 3, 4], 0] = [200, 205, 195, 212, 188]  # face points around x = 200
    k[:, [0, 1, 2, 3, 4], 1] = [100, 95, 95, 98, 98]
    k[:, [5, 6], 0] = [230, 170]
    k[:, [5, 6], 1] = 150
    k[:, [11, 12], 0] = [220, 180]
    k[:, [11, 12], 1] = 300
    k[:, [13, 14], 0] = [220, 180]
    k[:, [13, 14], 1] = 400
    return k


def test_pick_person_prefers_continuity_then_size(mods):
    pp, _ = mods
    boxes = np.array([[0, 0, 50, 100], [100, 0, 300, 400]], dtype=float)
    scores = np.array([0.99, 0.6])
    assert pp.pick_person(boxes, scores, None) == 1  # the large one, despite the lower score
    assert pp.pick_person(boxes, scores, np.array([2, 2, 52, 98.0])) == 0  # the one we were following
    assert pp.pick_person(boxes, scores, np.array([900, 900, 950, 950.0])) == 1  # lost: back to the largest
    assert pp.pick_person(np.zeros((0, 4)), np.zeros(0), None) is None


def test_iou_and_expand_box(mods):
    pp, _ = mods
    assert pp.iou(np.array([0, 0, 10, 10.0]), np.array([0, 0, 10, 10.0])) == pytest.approx(1)
    assert pp.iou(np.array([0, 0, 10, 10.0]), np.array([5, 0, 15, 10.0])) == pytest.approx(1 / 3)
    assert pp.iou(np.array([0, 0, 10, 10.0]), np.array([20, 20, 30, 30.0])) == 0
    out = pp.expand_box(np.array([10, 10, 110, 210.0]), 115, 400, margin=0.1)
    assert out.tolist() == [0, 0, 115, 230]


def test_fill_missing_boxes_uses_nearest_known(mods):
    pp, _ = mods
    a, b = np.array([0, 0, 1, 1.0]), np.array([5, 5, 6, 6.0])
    out = pp.fill_missing_boxes([None, a, None, None, b, None])
    assert out[0].tolist() == a.tolist()
    assert out[2].tolist() == a.tolist()
    assert out[3].tolist() == b.tolist()
    assert out[5].tolist() == b.tolist()
    with pytest.raises(ValueError):
        pp.fill_missing_boxes([None, None])


def test_smooth_track_removes_jitter_keeps_scores_and_ignores_low_confidence(mods):
    pp, _ = mods
    k = _track(21)
    rng = np.random.default_rng(0)
    noisy = k.copy()
    noisy[..., :2] += rng.normal(0, 2, noisy[..., :2].shape)
    sm = pp.smooth_track(noisy)
    assert np.abs(sm[..., :2] - k[..., :2]).mean() < np.abs(noisy[..., :2] - k[..., :2]).mean() * 0.7
    assert np.array_equal(sm[..., 2], noisy[..., 2])
    # one wild, low-confidence sample must not drag its neighbours
    bad = k.copy()
    bad[10, 13, :2] = [5000, 5000]
    bad[10, 13, 2] = 0.05
    sm = pp.smooth_track(bad)
    assert np.allclose(sm[9, 13, :2], k[9, 13, :2])
    assert np.allclose(sm[11, 13, :2], k[11, 13, :2])
    # a straight-line motion is unchanged away from the ends
    lin = _track(21)
    lin[:, 9, 0] = np.arange(21) * 3.0
    assert np.allclose(pp.smooth_track(lin)[3:-3, 9, 0], lin[3:-3, 9, 0])


def test_face_circles_cover_every_face_point_and_bridge_gaps(mods):
    pp, _ = mods
    k = _track(12)
    k[4:7, :5, 2] = 0.0  # face not seen for three frames
    discs = pp.face_circles(k)
    assert discs.shape == (12, 3)
    for i in range(12):
        cx, cy, r = discs[i]
        assert r > 0
        d = np.hypot(k[0, :5, 0] - cx, k[0, :5, 1] - cy)
        assert (d < r).all(), "a face keypoint lies outside the blur disc"
    # a side view bunches the face points together: the torso still sets a floor on the radius
    side = _track(3)
    side[:, :5, 0] = 200
    side[:, :5, 1] = 100
    assert pp.face_circles(side)[0, 2] >= 0.2 * 150
    none = _track(3)
    none[:, :5, 2] = 0
    assert (pp.face_circles(none)[:, 2] == 0).all()


def test_clothing_boxes_span_shoulders_to_knees(mods):
    pp, _ = mods
    k = _track(2)
    boxes = np.array([[150, 60, 250, 500.0]] * 2)
    out = pp.clothing_boxes(k, boxes)
    assert out[0, 0] == 150 and out[0, 2] == 250
    assert 60 < out[0, 1] < 150  # a little above the shoulders
    assert 400 < out[0, 3] < 500  # a little below the knees
    k[:, [5, 6, 13, 14], 2] = 0
    assert pp.clothing_boxes(k, boxes)[0].tolist() == boxes[0].tolist()


def test_quantize_round_trips_within_an_eighth_of_a_pixel(mods):
    pp, _ = mods
    k = np.array([[[123.4567, 0.06, 0.87654]] * 17])
    q = pp.quantize(k)
    assert q.dtype == np.int16 and q.shape == (1, 17, 3)
    assert abs(q[0, 0, 0] / pp.COORD_SCALE - 123.4567) <= 1 / 16
    assert q[0, 0, 2] == 877
    assert pp.quantize(np.array([[[1e9, -1e9, 7.0]] * 17]))[0, 0].tolist() == [32767, -32768, 1000]
    assert len(pp.COCO_KEYPOINTS) == 17


def test_angle_deg(mods):
    pp, _ = mods
    assert pp.angle_deg(np.array([1.0, 0]), np.array([0.0, 0]), np.array([0.0, 1])) == pytest.approx(90)
    assert np.isnan(pp.angle_deg(np.array([0.0, 0]), np.array([0.0, 0]), np.array([0.0, 1])))


def test_blur_disc_destroys_detail_inside_and_leaves_the_rest(mods):
    _, media = mods
    rng = np.random.default_rng(1)
    frame = rng.integers(0, 255, (200, 200, 3), dtype=np.uint8)
    before = frame.copy()
    out = media.blur_disc(frame, 100, 100, 30)
    assert np.array_equal(frame, before)  # input not modified in place
    inside = (slice(85, 115), slice(85, 115))
    assert out[inside].std() < frame[inside].std() * 0.35
    assert np.array_equal(out[:40], frame[:40])  # far from the disc: untouched
    assert media.blur_disc(frame, 100, 100, 0) is frame
    edge = media.blur_disc(frame, 2, 2, 20)  # partly outside the frame
    assert edge.shape == frame.shape


def test_remove_yellow_marks_paints_out_lettering_only(mods):
    _, media = mods
    frame = np.full((120, 160, 3), 20, dtype=np.uint8)  # dark garment
    frame[40:60, 50:110] = (235, 205, 40)  # yellow print (RGB)
    frame[90:110, 20:60] = (200, 150, 120)  # skin
    out = media.remove_yellow_marks(frame, 0, 0, 160, 120)
    patch = out[40:60, 50:110].astype(int)
    assert (patch[..., 0] - patch[..., 2]).max() < 40, "yellow lettering is still visible"
    assert np.array_equal(out[90:110, 20:60], frame[90:110, 20:60]), "skin must not be touched"
    # outside the rectangle nothing changes
    out2 = media.remove_yellow_marks(frame, 0, 70, 160, 120)
    assert np.array_equal(out2, frame)


def test_sample_spec_is_complete_and_attributable():
    specs = json.loads((HERE / "samples.json").read_text())
    assert [s["id"] for s in specs] == ["lunge", "lift", "overhead-press"]
    for s in specs:
        assert s["exercise"] in {"lunge", "lift", "press"}
        assert len(s["sha1"]) == 40
        assert s["download"].startswith("https://upload.wikimedia.org/")
        src = s["source"]
        assert src["url"].startswith("https://commons.wikimedia.org/wiki/File:")
        assert "Public domain" in src["license"] and src["author"]
        assert "endorsement" in s["licenseNotes"]
        assert s["clip"]["end"] > s["clip"]["start"]
        # public copy must not name hardware or say where inference ran (AGENTS.md rule 11)
        blob = json.dumps(s).lower()
        assert "rtx" not in blob and "local pc" not in blob


def test_published_manifests_are_labelled_as_precomputed_model_output():
    pub = HERE.parents[1] / "frontend" / "public" / "demos" / "motion-coach"
    for sid in ("lunge", "lift", "overhead-press"):
        m = json.loads((pub / sid / "manifest.json").read_text())
        assert m["inferenceMode"] == "precomputed"
        assert m["generation"]["dataKind"] == "model-output"
        assert m["generation"]["device"] in {"cuda", "cpu"}
        assert m["data"]["faceBlurred"] is True
        frames, kp, c = m["assets"]["pose"]["shape"]
        assert (kp, c) == (17, 3) and frames == m["data"]["frameCount"]
        assert (pub / sid / "pose.bin").stat().st_size == frames * 17 * 3 * 2
        assert 0 <= m["data"]["posterFrame"] < frames
