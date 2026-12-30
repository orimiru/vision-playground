"""Room 3D: pure geometry in pipelines/room-3d/r3d_geometry.py (no GPU, no dataset needed)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parents[1] / "pipelines" / "room-3d"
_spec = importlib.util.spec_from_file_location("room_3d_geometry", HERE / "r3d_geometry.py")
g = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g)


def _yaw(deg):
    """Quaternion xyzw for a rotation about z."""
    a = np.radians(deg) / 2
    return np.array([0, 0, np.sin(a), np.cos(a)])


def test_read_index_and_trajectory_skip_comments_and_sort():
    assert g.read_index("# colour\n1.5 rgb/1.5.png\n2.5 rgb/2.5.png\n") == [(1.5, "rgb/1.5.png"), (2.5, "rgb/2.5.png")]
    t, p, q = g.read_trajectory("# gt\n2.0 1 2 3 0 0 0 2\n1.0 0 0 0 0 0 0 1\n")
    assert t.tolist() == [1.0, 2.0]
    assert p[1].tolist() == [1, 2, 3]
    assert np.allclose(np.linalg.norm(q, axis=1), 1)


def test_associate_takes_nearest_within_tolerance():
    a = np.array([0.0, 1.0, 2.0, 3.0])
    b = np.array([0.01, 1.03, 2.5])
    assert g.associate(a, b, 0.02) == [(0, 0)]
    assert g.associate(a, b, 0.05) == [(0, 0), (1, 1)]


def test_quaternion_matrix_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        m = g.quat_to_matrix(q)
        assert np.allclose(m @ m.T, np.eye(3), atol=1e-9)
        assert np.isclose(np.linalg.det(m), 1)
        back = g.matrix_to_quat(m)
        assert np.allclose(back, q if q[3] >= 0 else -q, atol=1e-7)


def test_interpolate_pose_midpoint_and_gaps():
    times = np.array([0.0, 0.01, 1.0])
    pos = np.array([[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0]])
    quats = np.stack([_yaw(0), _yaw(90), _yaw(90)])
    p, q = g.interpolate_pose(times, pos, quats, 0.005)
    assert np.allclose(p, [0.5, 0, 0])
    assert np.allclose(q, _yaw(45), atol=1e-9)
    assert g.interpolate_pose(times, pos, quats, 0.5) is None  # tracking gap of 0.99 s
    assert g.interpolate_pose(times, pos, quats, -1.0) is None
    assert g.interpolate_pose(times, pos, quats, 5.0) is None


def test_select_keyframes_picks_sharpest_per_window():
    sharp = np.array([1, 9, 2, 3, 4, 8, 7, 1, 1, 5.0])
    assert g.select_keyframes(sharp, 2) == [1, 5]
    assert g.select_keyframes(sharp, 100) == list(range(10))
    assert len(g.select_keyframes(np.ones(1000), 280)) == 280


def test_split_train_test_is_disjoint_and_complete():
    train, test = g.split_train_test(20, 8)
    assert test == [4, 12]
    assert sorted(train + test) == list(range(20))
    assert g.split_train_test(5, 0) == ([0, 1, 2, 3, 4], [])


def test_backproject_principal_ray_and_pose():
    depth = np.zeros((4, 6), dtype=np.float32)
    depth[2, 3] = 2.0  # the principal point
    depth[0, 0] = 1.0
    c2w = g.pose_matrix(np.array([10.0, 0, 0]), _yaw(0))
    pts, (v, u) = g.backproject(depth, (100.0, 100.0, 3.0, 2.0), c2w)
    assert len(pts) == 2  # zeros are "no measurement"
    centre = pts[(v == 2) & (u == 3)][0]
    assert np.allclose(centre, [10, 0, 2])
    corner = pts[(v == 0) & (u == 0)][0]
    assert np.allclose(corner, [10 - 0.03, -0.02, 1])


def test_voxel_downsample_averages():
    pts = np.array([[0.01, 0.01, 0.01], [0.03, 0.01, 0.01], [1.0, 1.0, 1.0]])
    cols = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    p, c, n = g.voxel_downsample(pts, cols, 0.05)
    assert sorted(n.tolist()) == [1, 2]
    merged = p[n == 2][0]
    assert np.allclose(merged, [0.02, 0.01, 0.01])
    assert np.allclose(c[n == 2][0], [0.5, 0.5, 0])


def test_floor_height_finds_the_dominant_low_plane():
    rng = np.random.default_rng(1)
    z = np.concatenate([rng.normal(0.31, 0.004, 5000), rng.uniform(0.4, 2.0, 5000), rng.uniform(-0.2, 0.2, 30)])
    assert abs(g.floor_height(z) - 0.31) < 0.02


def test_support_region_keeps_voxels_seen_often_and_the_largest_blob():
    # a 5x5x1 slab seen by 10 frames, a far-away voxel seen by 10 frames, a voxel seen once
    slab = np.array([[x, y, 0] for x in range(5) for y in range(5)], dtype=np.int64)
    far = np.array([[40, 40, 0]], dtype=np.int64)
    once = np.array([[2, 2, 5]], dtype=np.int64)
    frames = [np.concatenate([slab, far])] * 10 + [once]
    grid, origin = g.support_grid(frames, 5)
    assert grid.sum() == 26
    main = g.largest_component(grid)
    assert main.sum() == 25
    pts = np.array([[0.1, 0.1, 0.01], [1.61, 1.61, 0.01], [0.09, 0.09, 0.21], [100.0, 0, 0]])
    assert g.grid_lookup(main, origin, pts, 0.04).tolist() == [True, False, False, False]
    # dilating by one cell accepts a point 1 voxel above the slab, but not 2
    grown = g.dilate(main, 1)
    assert g.grid_lookup(grown, origin, np.array([[0.1, 0.1, 0.05], [0.1, 0.1, 0.09]]), 0.04).tolist() == [True, False]


def test_frame_voxels_are_distinct():
    pts = np.array([[0.01, 0, 0], [0.02, 0, 0], [0.05, 0, 0], [-0.01, 0, 0]])
    assert g.frame_voxels(pts, 0.04).tolist() == [[-1, 0, 0], [0, 0, 0], [1, 0, 0]]


def test_viewer_transform_is_y_up_and_keeps_handedness():
    m = g.viewer_transform(np.array([1.0, 2.0, 0.5]))
    assert np.isclose(np.linalg.det(m[:3, :3]), 1)
    # a point 1 m above the floor offset ends up at y = 1
    assert np.allclose(m @ np.array([1.0, 2.0, 1.5, 1]), [0, 1, 0, 1])
    # world +y (TUM) becomes viewer -z
    assert np.allclose(m[:3, :3] @ [0, 1, 0], [0, 0, -1])


def test_camera_to_viewer_looks_the_same_way():
    # OpenCV camera at the origin looking along world +x (its z axis), image "down" = world -z
    c2w = np.eye(4)
    c2w[:3, 0] = [0, -1, 0]  # right
    c2w[:3, 1] = [0, 0, -1]  # down
    c2w[:3, 2] = [1, 0, 0]  # forward
    pos, quat = g.camera_to_viewer(c2w, g.viewer_transform(np.zeros(3)))
    r = g.quat_to_matrix(quat)
    assert np.allclose(pos, 0)
    assert np.allclose(r @ [0, 0, -1], [1, 0, 0])  # three.js camera looks down its -z: still world +x
    assert np.allclose(r @ [0, 1, 0], [0, 1, 0])  # its up is viewer +y


def test_rotate_gaussians_matches_rotating_the_covariance():
    rng = np.random.default_rng(2)
    q = rng.normal(size=(5, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)  # wxyz
    rot = g.WORLD_TO_VIEWER
    out = g.rotate_gaussians(q, rot)
    s = np.diag([0.3, 0.1, 0.02]) ** 2
    for a, b in zip(q, out, strict=True):
        ra = g.quat_to_matrix(a[[1, 2, 3, 0]])
        rb = g.quat_to_matrix(b[[1, 2, 3, 0]])
        assert np.allclose(rot @ ra @ s @ ra.T @ rot.T, rb @ s @ rb.T, atol=1e-9)


def test_quantize_round_trip_error_bounds():
    rng = np.random.default_rng(3)
    n = 2000
    means = rng.uniform([-3, 0, -2], [3, 2.5, 2], size=(n, 3))
    log_scales = rng.uniform(np.log(0.002), np.log(0.12), size=(n, 3))
    quats = rng.normal(size=(n, 4))
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    colors = rng.uniform(size=(n, 3))
    opac = rng.uniform(size=n)
    arrays, meta = g.quantize_splats(means, log_scales, quats, colors, opac)
    assert {k: (v.dtype.name, v.shape) for k, v in arrays.items()} == {
        "positions": ("uint16", (n, 3)),
        "scales": ("uint8", (n, 3)),
        "rotations": ("uint8", (n, 4)),
        "colors": ("uint8", (n, 4)),
    }
    assert sum(v.nbytes for v in arrays.values()) == 17 * n
    json.dumps(meta)  # plain floats
    m2, s2, q2, c2 = g.dequantize_splats(arrays, meta)
    assert np.abs(m2 - means).max() < 6 / 65535  # < 0.1 mm over a 6 m scene
    assert np.abs(np.exp(s2) / np.exp(log_scales) - 1).max() < 0.01  # sizes within 1 %
    same = np.abs(np.sum(q2 * quats, axis=1))
    assert same.min() > 0.9999  # same orientation up to sign
    assert np.abs(c2[:, :3] - colors).max() <= 0.5 / 255 + 1e-9
    assert np.abs(c2[:, 3] - opac).max() <= 0.5 / 255 + 1e-9


def test_importance_order_puts_big_opaque_first():
    opac = np.array([0.9, 0.9, 0.05])
    log_scales = np.log(np.array([[0.1, 0.1, 0.01], [0.01, 0.01, 0.01], [0.1, 0.1, 0.01]]))
    assert g.importance_order(opac, log_scales).tolist() == [0, 2, 1]


def test_psnr_and_path_length_and_extent():
    a = np.zeros((4, 4, 3))
    assert g.psnr(a, a) == float("inf")
    assert g.psnr(a, a + 0.1) == pytest.approx(20.0)
    assert g.path_length(np.array([[0, 0, 0], [3, 4, 0], [3, 4, 2.0]])) == pytest.approx(7.0)
    pts = np.random.default_rng(4).uniform([-2, 0, -1], [2, 2, 1], size=(20000, 3))
    w, d, h = g.extent_on_floor(pts)
    assert w == pytest.approx(3.92, abs=0.05) and d == pytest.approx(1.96, abs=0.05) and h == pytest.approx(1.96, abs=0.05)


def test_samples_json_is_complete():
    spec = json.loads((HERE / "samples.json").read_text())
    assert spec["dataset"]["license"] == "CC BY 4.0"
    ids = [s["id"] for s in spec["samples"]]
    assert len(ids) == len(set(ids))
    for s in spec["samples"]:
        assert s["camera"] in spec["calibrations"]
        assert len(s["sha256"]) == 64
        assert set(s["title"]) == {"ja", "en"}


def test_kept_frames_drops_inclusive_ranges():
    assert g.kept_frames(6, None) == [0, 1, 2, 3, 4, 5]
    assert g.kept_frames(8, [[1, 2], [5, 6]]) == [0, 3, 4, 7]
    assert g.kept_frames(3, [[0, 10]]) == []


def test_in_cylinders_ignores_height():
    pts = np.array([[0.0, 0.0, 0.0], [0.3, 0.0, 9.0], [0.6, 0.0, 1.0], [2.0, 2.05, -3.0]])
    assert g.in_cylinders(pts, None).tolist() == [False, False, False, False]
    assert g.in_cylinders(pts, [[0.0, 0.0, 0.5], [2.0, 2.0, 0.1]]).tolist() == [True, True, False, True]


def test_dropped_frames_and_cylinders_are_declared_with_a_reason():
    spec = json.loads((HERE / "samples.json").read_text())
    for s in spec["samples"]:
        if s.get("train", {}).get("dropFrames") or s.get("train", {}).get("excludeCylinders"):
            assert s.get("notes"), s["id"]
