"""load-rate: the volume/fill maths against analytic cases. CPU only, no model."""

import sys
from pathlib import Path

import numpy as np
import pytest

# The modules are prefixed lr_ (unique in this repo) and import each other by bare name.
sys.path.insert(0, str(Path(__file__).parents[1] / "pipelines" / "load-rate"))

import lr_estimate as est  # noqa: E402
import lr_geometry as g  # noqa: E402
import lr_render as rd  # noqa: E402
import lr_scenes as sc  # noqa: E402
import lr_segments as seg  # noqa: E402

K = g.Intrinsics(500.0, 500.0, 320.0, 240.0, 640, 480)


def _down_camera(x: float, y: float, h: float):
    """Camera at (x, y, h) looking straight down; returns cam->container (R, t)."""
    r_wc, t_wc = rd.look_at((x, y, h), (x, y, 0.0), up=(0.0, 1.0, 0.0))
    return r_wc.T, -r_wc.T @ t_wc


# ----------------------------------------------------------------------------- camera model


def test_backproject_project_roundtrip_uses_pixel_centres():
    depth = np.full((480, 640), 2.0)
    pts = g.backproject(depth, K)
    assert np.allclose(pts[240, 320], [0.5 * 2 / 500, 0.5 * 2 / 500, 2.0])  # pixel (320, 240) has centre (320.5, 240.5)
    px = g.project(pts, K)
    assert np.allclose(px[100, 200], [200.5, 100.5])


def test_intrinsics_scale_with_the_image():
    k2 = K.scaled(2)
    assert (k2.fx, k2.cx, k2.cy, k2.width, k2.height) == (1000.0, 640.0, 480.0, 1280, 960)


# ----------------------------------------------------------------------------- calibration


def test_plane_fit_recovers_a_noisy_plane_with_outliers():
    rng = np.random.default_rng(0)
    xy = rng.uniform(-1, 1, (4000, 2))
    n_true = np.array([0.1, -0.2, 1.0])
    n_true /= np.linalg.norm(n_true)
    z = (-0.3 - xy @ n_true[:2]) / n_true[2]
    pts = np.c_[xy, z + rng.normal(0, 0.01, len(xy))]
    pts[:400, 2] += rng.uniform(0.2, 1.0, 400)  # 10 % outliers above the plane
    n, d, inl = g.fit_plane_ransac(pts, threshold=0.03)
    if n[2] < 0:
        n, d = -n, -d
    assert np.degrees(np.arccos(n @ n_true)) < 0.1
    assert abs(d - 0.3) < 0.002
    assert 0.85 < inl.mean() < 0.92


def test_pose_from_references_is_exact_for_exact_marks():
    r_wc, t_wc = rd.look_at((0.4, -1.0, 3.0), (0.5, 0.4, 0.3), up=(0.0, 0.0, 1.0))
    refs = np.array([[0, 0, 0], [1, 0, 0], [1, 0.8, 0], [0, 0.8, 0], [0, 0, 0.5], [1, 0.8, 0.5]], dtype=float)
    px = g.project(refs @ r_wc.T + t_wc, K)
    r, t, rms = g.pose_from_references(refs, px, K)
    assert rms < 1e-3
    assert np.allclose(r, r_wc.T, atol=1e-5) and np.allclose(t, -r_wc.T @ t_wc, atol=1e-5)
    # four coplanar points (a pallet's deck corners) are enough
    r, t, _ = g.pose_from_references(refs[:4], px[:4], K)
    assert np.allclose(t, -r_wc.T @ t_wc, atol=1e-4)


def test_levelling_puts_the_measured_floor_at_zero():
    r, t = _down_camera(0.5, 0.5, 3.0)
    # the "measured" floor is tilted and shifted relative to the pose's z = 0
    n = np.array([0.02, -0.01, 1.0])
    n /= np.linalg.norm(n)
    d = -0.03
    r2, t2 = g.level_to_plane(r, t, n, d)
    rng = np.random.default_rng(1)
    xy = rng.uniform(0, 1, (50, 2))
    on_plane = np.c_[xy, (-d - xy @ n[:2]) / n[2]]  # container-frame points on the plane (old frame)
    cam = (on_plane - t) @ r  # same points in the camera frame
    assert np.abs(g.to_container(cam, r2, t2)[:, 2]).max() < 1e-12


def test_in_plane_refinement_removes_yaw_and_shift():
    r_true, t_true = _down_camera(0.6, 0.4, 3.0)
    refs = np.array([[0, 0, 0], [1.2, 0, 0], [1.2, 0.8, 0], [0, 0.8, 0], [0, 0, 0.4], [1.2, 0.8, 0.4]], dtype=float)
    px = g.project((refs - t_true) @ r_true, K)
    a = np.deg2rad(1.5)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    r_bad, t_bad = rz @ r_true, rz @ t_true + np.array([0.04, -0.03, 0.0])
    r, t, rms = g.refine_in_plane(r_bad, t_bad, refs, px, K)
    assert rms < 1e-9
    assert np.allclose(r, r_true, atol=1e-9) and np.allclose(t, t_true, atol=1e-9)


# ----------------------------------------------------------------------------- height map


def test_horizontal_area_sums_to_the_area_seen():
    # tilted camera above a floor; every pixel hits the floor; the pixel areas must add up to
    # the area of the floor quadrilateral the image covers (shoelace on its four corners)
    r_wc, t_wc = rd.look_at((0.0, -1.0, 3.0), (0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0))
    r, t = r_wc.T, -r_wc.T @ t_wc
    rays = g.pixel_rays(K) @ r.T
    depth = -t[2] / rays[..., 2]  # ray parameter with z_cam = 1 is the depth
    area = g.horizontal_area(depth, K, r[2])
    corners_px = np.array([[0, 0], [640, 0], [640, 480], [0, 480]], dtype=float)
    d = np.c_[(corners_px[:, 0] - K.cx) / K.fx, (corners_px[:, 1] - K.cy) / K.fy, np.ones(4)] @ r.T
    quad = t[:2] + d[:, :2] * (-t[2] / d[:, 2])[:, None]
    shoelace = 0.5 * abs(np.sum(quad[:, 0] * np.roll(quad[:, 1], -1) - np.roll(quad[:, 0], -1) * quad[:, 1]))
    assert area.sum() == pytest.approx(shoelace, rel=2e-3)


def test_height_map_gives_the_cell_mean_height_at_a_box_edge():
    # cell 0.1 m; a box top at 0.5 m covers x < 0.25: cells 0 and 1 fully, cell 2 half, cell 3 not
    xs = (np.arange(400) + 0.5) / 1000.0
    ys = (np.arange(100) + 0.5) / 1000.0
    xx, yy = np.meshgrid(xs, ys)
    pts = np.stack([xx, yy, np.where(xx < 0.25, 0.5, 0.0)], axis=-1).reshape(-1, 3)
    w = np.full(len(pts), 1e-6)  # every point stands for 1 mm²
    h, cov = g.height_map(pts, w, 0.4, 0.1, 0.1)
    assert h.shape == (1, 4)
    assert np.allclose(h[0], [0.5, 0.5, 0.25, 0.0], atol=1e-6)
    assert np.allclose(cov, 1.0)
    # the nearer surface is sampled more densely; area weights undo that
    dense = pts[pts[:, 2] > 0]
    pts2 = np.concatenate([pts, dense, dense])
    w2 = np.concatenate([np.where(pts[:, 2] > 0, 1e-6 / 3, 1e-6), np.full(2 * len(dense), 1e-6 / 3)])
    h2, _ = g.height_map(pts2, w2, 0.4, 0.1, 0.1)
    assert np.allclose(h2[0], [0.5, 0.5, 0.25, 0.0], atol=1e-6)


def test_merge_keeps_the_camera_that_saw_most_of_the_cell():
    h = g.merge_cameras(
        [np.array([[1.0, 0.2, np.nan]]), np.array([[0.5, 0.4, 0.3]])],
        [np.array([[0.9, 0.2, 0.0]]), np.array([[0.4, 0.8, 0.1]])],
        min_coverage=0.3,
    )
    assert h[0, 0] == pytest.approx(1.0) and h[0, 1] == pytest.approx(0.4) and np.isnan(h[0, 2])


def test_upward_normal_separates_tops_from_sides():
    # an organised image of a horizontal plane and of a vertical plane (container frame)
    v, u = np.mgrid[0:60, 0:80].astype(float)
    flat = np.stack([u * 0.01, v * 0.01, np.full_like(u, 0.5)], axis=-1)
    wall = np.stack([u * 0.01, np.full_like(u, 0.3), 1.0 - v * 0.01], axis=-1)
    valid = np.ones((60, 80), bool)
    depth = np.full((60, 80), 2.0)
    assert g.upward_normal(flat, valid, depth)[5:-5, 5:-5].min() > 0.999
    assert g.upward_normal(wall, valid, depth)[5:-5, 5:-5].max() < 1e-6
    # a step between two horizontal levels keeps good normals right up to the edge
    step = flat.copy()
    step[:, 40:, 2] = 0.0
    d2 = np.where(u >= 40, 2.5, 2.0)
    assert g.upward_normal(step, valid, d2)[5:-5, 5:-5].min() > 0.999


def test_flying_pixels_are_isolated_in_depth_but_slopes_are_not():
    depth = np.tile(np.linspace(2.0, 2.3, 40), (10, 1))  # a slanted surface
    assert not g.flying_pixel_mask(depth).any()
    depth = np.full((10, 40), 2.0)
    depth[:, 20:] = 3.0
    depth[:, 20] = 2.5  # one column of mixed pixels between the two surfaces
    m = g.flying_pixel_mask(depth)
    assert m[:, 20].all() and m.sum() == 10


def test_fixture_pixels_are_walls_that_did_not_change():
    empty = np.array([[2.0, 2.0, 3.0, 3.0]])
    empty_h = np.array([[1.0, 1.0, 0.0, 0.0]])  # two wall pixels, two floor pixels
    loaded = np.array([[2.01, 1.5, 3.0, 2.2]])  # wall unchanged | box in front of wall | floor | box on floor
    assert g.fixture_pixels(loaded, empty, empty_h, floor_noise=0.05).tolist() == [[True, False, False, False]]


def test_unseen_cells_take_the_surface_their_shadow_falls_on():
    nan = np.nan
    # camera at x = -1: a stack (1.2) hides two cells behind it; the shadow ends on a 0.4 m box
    h = np.array([[0.0, 1.2, nan, nan, 0.4, 0.4]])
    filled, seen = g.fill_unseen(h, 0.1, [(-1.0, 0.05)])
    assert np.allclose(filled, [[0.0, 1.2, 0.4, 0.4, 0.4, 0.4]])
    assert seen.tolist() == [[True, True, False, False, True, True]]
    # two cameras: the lower of the two answers
    filled, _ = g.fill_unseen(h, 0.1, [(-1.0, 0.05), (2.0, 0.05)])
    assert np.allclose(filled[0, 2:4], 0.4)
    # a blind strip at the edge of the container is floor
    filled, _ = g.fill_unseen(np.array([[0.0, 1.2, nan]]), 0.1, [(-1.0, 0.05)])
    assert filled[0, 2] == 0.0
    # a single dead cell in the middle of a surface takes its neighbours' value
    h = np.full((5, 5), 0.7)
    h[2, 2] = nan
    assert g.fill_unseen(h, 0.1, [(-1.0, 0.25)])[0][2, 2] == pytest.approx(0.7)


def test_clean_height_zeroes_floor_noise_and_clamps():
    out = g.clean_height(np.array([-0.02, 0.03, 0.2, 5.0]), floor_noise=0.05, max_height=2.0)
    assert np.allclose(out, [0.0, 0.0, 0.2, 2.0])


# ----------------------------------------------------------------------------- fill rate


def test_volume_and_floor_fill_of_one_box():
    # 2 x 2 m floor, 2 m limit, cell 0.1; one 1 x 1 x 1 m box in a corner: 1 / 8 by volume, 1 / 4 by area
    h = np.zeros((20, 20))
    h[:10, :10] = 1.0
    assert g.occupied_volume(h, 0.1, 2.0) == pytest.approx(1.0)
    assert g.volume_fill(h, 0.1, 2.0) == pytest.approx(0.125)
    assert g.floor_fill(h, 0.05) == pytest.approx(0.25)
    # nothing above the limit counts: with a 0.5 m limit the box fills half of its quarter
    assert g.volume_fill(h, 0.1, 0.5) == pytest.approx(0.25)
    # a full container is 100 %, also when cargo sticks out above the limit
    assert g.volume_fill(np.full((20, 20), 2.6), 0.1, 2.0) == pytest.approx(1.0)
    assert g.floor_fill(h, 1.0) == 0.0  # threshold is exclusive


def test_true_volume_and_true_height_map_agree_for_rotated_stacks():
    boxes = [
        g.Box(0.5, 0.4, np.deg2rad(20), 0.6, 0.4, 0.0, 0.3),
        g.Box(0.5, 0.4, np.deg2rad(20), 0.6, 0.4, 0.3, 0.6),
        g.Box(0.52, 0.41, np.deg2rad(20), 0.3, 0.2, 0.6, 0.85),  # smaller box, fully supported
        g.Box(1.4, 1.0, 0.0, 0.5, 0.5, 0.0, 1.3),
    ]
    exact = 0.6 * 0.4 * 0.6 + 0.3 * 0.2 * 0.25 + 0.5 * 0.5 * 1.3
    assert g.boxes_volume(boxes, 1.5) == pytest.approx(exact)
    tm = g.true_height_map(boxes, 2.0, 1.5, 0.02, supersample=8)
    assert g.occupied_volume(tm, 0.02, 1.5) == pytest.approx(exact, rel=3e-3)
    assert tm.max() == pytest.approx(1.3)
    # only the part of a box below the limit counts
    assert g.boxes_volume(boxes, 1.0) == pytest.approx(exact - 0.5 * 0.5 * 0.3)
    assert g.boxes_volume(boxes, 0.45) == pytest.approx(0.6 * 0.4 * 0.45 + 0.5 * 0.5 * 0.45)


# ----------------------------------------------------------------------------- box size from cells


def test_cells_rectangle_recovers_a_rotated_box_within_a_cell():
    cell = 0.02
    b = g.Box(0.6, 0.5, np.deg2rad(12), 0.60, 0.40, 0.0, 0.5)
    tm = g.true_height_map([b], 1.2, 1.0, cell, supersample=8)
    rect = g.cells_rectangle(tm > 0.5 - 1e-6, cell)  # cells fully inside the top
    assert rect is not None
    assert rect["l"] == pytest.approx(0.60, abs=cell) and rect["w"] == pytest.approx(0.40, abs=cell)
    assert (rect["cx"], rect["cy"]) == pytest.approx((0.6, 0.5), abs=cell / 2)
    assert np.degrees(rect["yaw"]) == pytest.approx(12, abs=2.5)
    assert g.cells_rectangle(np.zeros((5, 5), bool), cell) is None


def test_top_level_ignores_the_part_of_a_region_on_a_lower_surface():
    rng = np.random.default_rng(3)
    top = np.c_[rng.uniform(0, 1, (700, 2)), 0.8 + rng.normal(0, 0.005, 700)]
    side = np.c_[rng.uniform(0, 1, (300, 2)), rng.uniform(0.0, 0.8, 300)]
    assert g.top_level(np.concatenate([top, side])) == pytest.approx(0.8, abs=0.005)
    assert g.top_level(top[:5]) is None


def test_match_truth_needs_a_free_top_close_by():
    boxes = [
        {"cx": 0.5, "cy": 0.5, "z1": 0.6, "l": 0.6, "w": 0.4, "isTop": False},
        {"cx": 0.5, "cy": 0.5, "z1": 0.9, "l": 0.6, "w": 0.4, "isTop": True},
        {"cx": 1.5, "cy": 0.5, "z1": 0.9, "l": 0.5, "w": 0.35, "isTop": True},
    ]
    assert seg.match_truth({"cx": 0.52, "cy": 0.49, "top": 0.91}, boxes) is boxes[1]
    assert seg.match_truth({"cx": 0.52, "cy": 0.49, "top": 0.61}, boxes) is None  # that top is covered
    assert seg.match_truth({"cx": 1.0, "cy": 0.5, "top": 0.9}, boxes) is None


# ----------------------------------------------------------------------------- simulation


def test_ray_caster_depth_of_a_box_seen_from_above():
    prims = [
        rd.Prim((0.0, 0.0, -0.05), (5.0, 5.0, 0.05), material="ground"),
        rd.Prim((0.0, 0.0, 0.25), (0.3, 0.2, 0.25)),
    ]
    r_wc, t_wc = rd.look_at((0.0, 0.0, 3.0), (0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0))
    depth = rd.render_depth(prims, K, r_wc, t_wc)
    assert depth[240, 320] == pytest.approx(2.5, abs=1e-9)  # box top
    assert depth[10, 10] == pytest.approx(3.0, abs=1e-9)  # floor
    # the top covers 0.6 x 0.4 m at 2.5 m: 0.6 * 500 / 2.5 = 120 px by 80 px
    assert (np.abs(depth - 2.5) < 1e-6).sum() == pytest.approx(120 * 80, rel=0.02)


def test_depth_sensor_model_is_unbiased_and_follows_the_stated_sigma():
    rng = np.random.default_rng(0)
    out = rd.sensor_depth(np.full((200, 200), 3.0), rng).astype(np.float64) / 1000.0
    ok = out > 0
    sigma = rd.NOISE["axialSigmaA"] + rd.NOISE["axialSigmaB"] * (3.0 - rd.NOISE["axialSigmaZ0"]) ** 2
    assert out[ok].mean() == pytest.approx(3.0, abs=3 * sigma / np.sqrt(ok.sum()) + 1e-4)
    assert out[ok].std() == pytest.approx(sigma, rel=0.05)
    assert (~ok).mean() == pytest.approx(rd.NOISE["randomDropProbability"], abs=0.002)


@pytest.mark.parametrize("kind", ["truck", "cage", "pallet"])
def test_loader_keeps_boxes_inside_and_never_hides_a_void(kind):
    c = sc.CONTAINERS[kind]
    for seed in range(3):
        items = sc.load_items(c, np.random.default_rng(seed), 0.6, "front" if seed % 2 else "layer")
        boxes = [it.box for it in items]
        assert boxes
        for b in boxes:
            corners = g.rectangle_corners(b.cx, b.cy, b.l, b.w, b.yaw)
            assert corners[:, 0].min() > 0 and corners[:, 0].max() < c.length
            assert corners[:, 1].min() > 0 and corners[:, 1].max() < c.width
            assert b.z1 <= c.limit + 1e-9
        # fully supported stacks: volume under the top surface == sum of the box volumes
        tm = g.true_height_map(boxes, c.length, c.width, c.cell, supersample=10)
        assert g.occupied_volume(tm, c.cell, c.limit) == pytest.approx(g.boxes_volume(boxes, c.limit), rel=4e-3)


def test_end_to_end_without_noise_measures_a_known_box():
    """One 0.6 x 0.4 x 0.5 m box on the pallet, rendered through the cameras with a perfect
    sensor: the whole chain (calibration from references and the empty capture, background
    subtraction, normals, area-weighted height map) must return its volume."""
    c = sc.CONTAINERS["pallet"]
    k = sc.intrinsics(c)
    walls = sc.container_prims(c)
    box = g.Box(0.45, 0.6, np.deg2rad(8), 0.6, 0.4, 0.0, 0.5)
    cargo = [rd.Prim((box.cx, box.cy, 0.25), (0.3, 0.2, 0.25), box.yaw)]
    refs = sc.reference_points(c)
    depths, empties, cals = [], [], []
    for ci in est.MEASURE_CAMERAS:
        r_wc, t_wc = sc.camera(c, ci)
        to_mm = lambda d: np.rint(d * 1000).astype(np.uint16)  # noqa: E731
        depths.append(to_mm(rd.render_depth(walls + cargo, k, r_wc, t_wc)))
        empties.append(to_mm(rd.render_depth(walls, k, r_wc, t_wc)))
        px = g.project(refs @ r_wc.T + t_wc, k)
        marks = [{"point": p.tolist(), "pixel": q.tolist()} for p, q in zip(refs, px, strict=True)]
        cals.append(est.calibrate(empties[-1], k, marks, c.length, c.width))
        assert np.allclose(cals[-1]["t"], -r_wc.T @ t_wc, atol=3e-3)
    e = est.estimate(depths, empties, [k, k], cals, c.length, c.width, c.limit, c.cell)
    true_fill = box.volume / (c.length * c.width * c.limit)
    assert e["volumeFill"] == pytest.approx(true_fill, rel=0.02)
    assert g.floor_fill(e["height"], 0.05) == pytest.approx(0.6 * 0.4 / (c.length * c.width), rel=0.06)
    assert e["seen"].mean() > 0.97


def test_picture_overlay_gives_every_pixel_of_a_stack_the_stack_height():
    # height map: floor | 0.4 m stack | 1.2 m stack, cells of 0.1 m along x
    hm = np.array([[0.0, 0.0, 0.4, 0.4, 1.2, 1.2]])
    pts = np.array(
        [
            [[0.05, 0.05, 0.01]],  # floor
            [[0.25, 0.05, 0.41]],  # top of the low stack
            [[0.19, 0.05, 0.22]],  # its side face, scattered onto the floor cell by depth noise
            [[0.41, 0.05, 0.80]],  # side face of the tall stack
            [[0.38, 0.05, 0.39]],  # top of the low stack right beside the tall one
            [[0.05, 0.05, -0.90]],  # ground under a raised container
            [[0.75, 0.05, 0.50]],  # outside the footprint
        ]
    )
    out = g.surface_height_lookup(pts, np.ones((7, 1), bool), hm, 0.1, radius=1)[:, 0]
    assert np.allclose(out[:5], [0.0, 0.4, 0.4, 1.2, 0.4])
    assert np.isnan(out[5]) and np.isnan(out[6])
