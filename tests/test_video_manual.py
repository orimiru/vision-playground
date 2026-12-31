import copy
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "video_manual_segment", Path(__file__).parents[1] / "pipelines" / "video-manual" / "segment.py"
)
sg = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = sg  # dataclasses look the module up by name
_spec.loader.exec_module(sg)


def _sequence(lengths, dim=32, noise=0.05, seed=0):
    """Feature sequence with one random prototype per segment plus noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for n in lengths:
        proto = rng.normal(size=dim)
        rows += [proto + noise * rng.normal(size=dim) for _ in range(n)]
    return np.array(rows, dtype=np.float32)


# ---------------------------------------------------------------- time ↔ frame


def test_time_frame_roundtrip():
    fps, count = 30, 900
    for n in (0, 1, 29, 30, 451, 899):
        assert sg.time_to_frame(sg.frame_time(n, fps), fps, count) == n
        assert sg.time_to_frame(sg.frame_mid_time(n, fps), fps, count) == n
    assert sg.frame_time(45, 30) == 1.5
    assert sg.frame_mid_time(0, 25) == pytest.approx(0.02)


def test_time_to_frame_clamps():
    assert sg.time_to_frame(-1.0, 30, 100) == 0
    assert sg.time_to_frame(999.0, 30, 100) == 99
    assert sg.time_to_frame(1 / 30 - 1e-12, 30, 100) == 1  # float fuzz just below a frame start


def test_sampling_and_boundary_time():
    assert sg.sample_stride(30, 2.0) == 15
    assert sg.sample_stride(25, 2.0) == 12
    assert sg.sample_stride(1, 2.0) == 1
    assert sg.sample_frames(40, 15) == [0, 15, 30]
    # boundary at sample 4 with stride 15 @ 30 fps lies midway between 1.5 s and 2.0 s
    assert sg.boundary_time(4, 15, 30) == pytest.approx(1.75)


# ---------------------------------------------------------------- segmentation


def test_change_signal_peaks_at_known_boundaries():
    feats = _sequence([20, 30, 25])
    sig = sg.change_signal(feats, window=4)
    assert sig.shape == (75,) and sig[0] == 0
    assert int(np.argmax(sig[:35])) == 20
    assert int(np.argmax(sig[35:])) + 35 == 50
    assert sig[10] < 0.05 and sig[20] > 0.5


def test_change_signal_ignores_single_outlier_frame():
    feats = _sequence([40], noise=0.01)
    feats[20] = -feats[20]  # one odd frame, e.g. a flash
    one = sg.change_signal(feats, window=1)
    smooth = sg.change_signal(feats, window=6)
    assert smooth.max() < one.max() / 2


def test_boundaries_recovered():
    feats = _sequence([20, 30, 25, 18])
    sig = sg.change_signal(feats, window=4)
    thr = sg.adaptive_threshold(sig, k=2.0, floor=0.03)
    bounds = sg.pick_boundaries(sig, min_len=8, max_len=60, threshold=thr)
    assert [b.sample for b in bounds] == [20, 50, 75]
    assert not any(b.forced for b in bounds)
    assert sg.segments_from_boundaries([b.sample for b in bounds], len(sig)) == [(0, 20), (20, 50), (50, 75), (75, 93)]


def test_min_length_respected():
    # true boundaries at 20 and 24 are closer than min_len: only one of them may be kept
    feats = _sequence([20, 4, 30])
    sig = sg.change_signal(feats, window=3)
    bounds = [b.sample for b in sg.pick_boundaries(sig, min_len=8, max_len=100, threshold=0.05)]
    segs = sg.segments_from_boundaries(bounds, len(sig))
    assert all(b - a >= 8 for a, b in segs)
    assert len(bounds) == 1 and bounds[0] in (20, 24)


def test_no_boundary_near_the_ends():
    sig = np.zeros(40)
    sig[3] = sig[37] = 1.0
    assert sg.pick_boundaries(sig, min_len=8, max_len=100, threshold=0.5) == []


def test_max_length_forces_split_at_strongest_point():
    sig = np.full(60, 0.01)
    sig[33] = 0.02  # below threshold, but the best place to cut
    bounds = sg.pick_boundaries(sig, min_len=8, max_len=40, threshold=0.5)
    assert [(b.sample, b.forced) for b in bounds] == [(33, True)]
    segs = sg.segments_from_boundaries([b.sample for b in bounds], 60)
    assert all(b - a <= 40 for a, b in segs)


def test_max_steps_keeps_strongest():
    sig = np.zeros(100)
    for k, v in ((20, 0.5), (40, 0.9), (60, 0.7), (80, 0.3)):
        sig[k] = v
    bounds = sg.pick_boundaries(sig, min_len=5, max_len=100, threshold=0.1, max_steps=3)
    assert [b.sample for b in bounds] == [40, 60]


def test_adaptive_threshold_floor_and_scale():
    assert sg.adaptive_threshold(np.zeros(50), k=2.0, floor=0.03) == 0.03
    rng = np.random.default_rng(0)
    noisy = np.abs(rng.normal(0.2, 0.05, 200))
    assert 0.2 < sg.adaptive_threshold(noisy, k=2.0, floor=0.03) < 0.4


# ---------------------------------------------------------------- keyframes


def test_keyframe_is_sharpest_representative_frame():
    feats = _sequence([30], noise=0.02)
    sharp = np.linspace(1, 2, 30)
    sharp[12] = 50.0
    assert sg.select_keyframe(feats, sharp, 0, 30) == 12


def test_keyframe_skips_sharp_but_unrepresentative_frame():
    feats = _sequence([30], noise=0.02)
    feats[12] = -feats[12]  # something else entirely is in view
    sharp = np.ones(30)
    sharp[12] = 50.0
    sharp[20] = 5.0
    assert sg.select_keyframe(feats, sharp, 0, 30) == 20


def test_keyframe_avoids_step_margins_and_stays_inside():
    feats = _sequence([10, 20])
    sharp = np.ones(30)
    sharp[10] = 99.0  # first frame of the step: in the margin
    sharp[17] = 3.0
    assert sg.select_keyframe(feats, sharp, 10, 30) == 17
    assert sg.select_keyframe(feats, sharp, 4, 5) == 4  # one-sample step


def test_spread_samples():
    assert sg.spread_samples(10, 40, 3) == [15, 25, 35]
    assert sg.spread_samples(0, 2, 3) == [0, 1]


def test_laplacian_variance_orders_sharpness():
    rng = np.random.default_rng(0)
    sharp = rng.integers(0, 255, (64, 64)).astype(np.float32)
    blurred = (sharp + np.roll(sharp, 1, 0) + np.roll(sharp, 1, 1) + np.roll(sharp, (1, 1), (0, 1))) / 4
    assert sg.laplacian_variance(sharp) > sg.laplacian_variance(blurred) > sg.laplacian_variance(np.full((64, 64), 7.0))


def test_motion_energy():
    a = np.zeros((4, 4), np.uint8)
    b = np.full((4, 4), 255, np.uint8)
    assert sg.motion_energy([a, a, b]).tolist() == [0.0, 0.0, 1.0]


# ---------------------------------------------------------------- steps file


def _doc():
    step = {
        "title": {"ja": "準備", "en": "Prepare"},
        "instruction": {"ja": "準備します。", "en": "Prepare."},
        "tools": {"ja": ["ドライバー"], "en": ["screwdriver"]},
        "check": {"ja": "", "en": ""},
    }
    return {
        "fps": 30,
        "frameCount": 300,
        "duration": 10.0,
        "task": {"ja": "作業", "en": "Task"},
        "steps": [
            {"index": 1, "start": 0.0, "end": 4.25, "keyframe": "keyframe-01", "keyframeTime": 2.017, **step},
            {"index": 2, "start": 4.25, "end": 10.0, "keyframe": "keyframe-02", "keyframeTime": 7.517, **step},
        ],
    }


def test_valid_steps_pass():
    sg.validate_steps(_doc())


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d["steps"][1].update(start=4.5),  # gap
        lambda d: d["steps"][1].update(end=9.0),  # does not reach the end
        lambda d: d["steps"][0].update(keyframeTime=5.0),  # keyframe outside the step
        lambda d: d["steps"][1].update(index=3),
        lambda d: d["steps"][0].update(title={"ja": " ", "en": "x"}),
        lambda d: d["steps"][0].update(instruction={"en": "x"}),
        lambda d: d["steps"][0].update(keyframe=""),
        lambda d: d["steps"][0].update(tools={"ja": [], "en": ["screwdriver"]}),  # languages disagree
        lambda d: d["steps"][0].update(tools={"ja": [""], "en": ["x"]}),
        lambda d: d["steps"][0].update(check={"ja": "", "en": "Cover sits flush."}),
        lambda d: d["steps"][0].pop("check"),
        lambda d: d.update(steps=[]),
        lambda d: d.update(task={"ja": "", "en": "x"}),
        lambda d: d.update(duration=0),
    ],
)
def test_invalid_steps_rejected(mutate):
    doc = copy.deepcopy(_doc())
    mutate(doc)
    with pytest.raises(ValueError):
        sg.validate_steps(doc)


def test_published_steps_files_are_valid():
    """Every published sample must satisfy the same contract the pipeline enforces."""
    import json

    root = Path(__file__).parents[1] / "frontend" / "public" / "demos" / "video-manual"
    files = sorted(root.glob("*/steps.json"))
    if not files:
        pytest.skip("no published samples yet")
    for f in files:
        doc = json.loads(f.read_text())
        sg.validate_steps(doc)
        manifest = json.loads((f.parent / "manifest.json").read_text())
        for s in doc["steps"]:
            assert s["keyframe"] in manifest["assets"]


def test_forced_split_stays_in_the_middle_half():
    sig = np.full(80, 0.01)
    sig[75] = 0.4  # e.g. a fade-out at the very end: must not create a sliver step
    sig[42] = 0.02
    bounds = sg.pick_boundaries(sig, min_len=4, max_len=50, threshold=0.5)
    assert [(b.sample, b.forced) for b in bounds] == [(42, True)]


# ---------------------------------------------------------------- frame choice, cuts, snapping


def test_diverse_samples_cover_distinct_moments_in_order():
    feats = _sequence([10, 3, 10, 2])  # four different looks inside one step
    picks = sg.diverse_samples(feats, 0, 25, 4)
    assert picks == sorted(picks) and len(picks) == 4
    assert picks[0] == 0 and picks[-1] == 24  # state before and after the step
    groups = {0 if k < 10 else 1 if k < 13 else 2 if k < 23 else 3 for k in picks}
    assert groups == {0, 1, 2, 3}  # one frame from every look, not four near-duplicates


def test_diverse_samples_short_range_and_offset():
    feats = _sequence([30])
    assert sg.diverse_samples(feats, 5, 8, 8) == [5, 6, 7]
    picks = sg.diverse_samples(feats, 10, 30, 3)
    assert picks[0] == 10 and picks[-1] == 29 and all(10 <= k < 30 for k in picks)


def test_hard_cuts_and_snap_boundary():
    feats = _sequence([20, 20, 20])
    sig = sg.change_signal(feats, window=3)
    assert sg.hard_cuts(sig, 0.2, 4) == [20, 40]
    assert sg.hard_cuts(np.full(30, 0.01), 0.2, 4) == []
    assert sg.snap_boundary(sig, 18, 3, 0, 60) == 20  # moves to the cut nearby
    assert sg.snap_boundary(sig, 30, 3, 0, 60) in range(27, 34)  # nothing better nearby: stays close
    assert sg.snap_boundary(sig, 18, 3, 20, 60) == 21  # must stay after the previous boundary
    assert sg.snap_boundary(sig, 5, 3, 10, 12) == 11
