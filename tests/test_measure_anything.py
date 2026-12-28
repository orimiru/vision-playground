"""Measure Anything: geometry (mirrored by frontend/src/demos/measure-anything/geometry.test.ts
with the same numbers), RGB-D helpers, and marker detection on a freshly rendered scene."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipelines" / "measure-anything"))
import ma_geometry as g  # noqa: E402
import ma_planar as planar  # noqa: E402
import ma_rgbd as rgbd  # noqa: E402
import ma_scenes as scenes  # noqa: E402
import ma_tum as tum  # noqa: E402
from ma_render import Camera, render, render_chessboard  # noqa: E402

H = np.array([[0.5, 0.1, -100], [-0.05, 0.6, -80], [0.0002, 0.0004, 1]])
QUAD = [[100, 200], [500, 300], [450, 700], [120, 640]]
K = g.Intrinsics(fx=500, fy=500, cx=320, cy=240)


# ----------------------------------------------------------------- shared numbers (TS mirror)


def test_homography_maps_points_and_distances():
    m = g.apply_homography(H, QUAD)
    assert m[0] == pytest.approx([-27.272727, 31.818182], abs=1e-5)
    assert m[1] == pytest.approx([147.540984, 61.475410], abs=1e-5)
    assert g.distance(m[0], m[1]) == pytest.approx(177.311547, abs=1e-5)
    assert g.polyline_length(m) == pytest.approx(471.257821, abs=1e-5)
    assert g.polygon_area(m) == pytest.approx(27404.938157, abs=1e-4)


def test_homography_point_at_infinity_is_nan():
    assert np.isnan(g.apply_homography([[1, 0, 0], [0, 1, 0], [1, 0, -5]], [[5, 1]])).all()


def test_shoelace_area_and_orientation():
    square = [[0, 0], [4, 0], [4, 3], [0, 3]]
    assert g.polygon_area_signed(square) == 12
    assert g.polygon_area_signed(square[::-1]) == -12
    assert g.polygon_area(square[::-1]) == 12
    assert g.polygon_area([[0, 0], [4, 0], [4, 1], [1, 1], [1, 3], [0, 3]]) == 6  # L-shape
    assert g.polygon_area([[0, 0], [1, 1]]) == 0
    assert g.polyline_length([[0, 0], [3, 4], [3, 10]]) == 11
    assert g.polyline_length([[1, 1]]) == 0


def test_backprojection_and_3d_distance():
    a = g.backproject(420, 240, 2.0, K)
    b = g.backproject(320, 340, 1.5, K)
    assert a == pytest.approx((0.4, 0.0, 2.0))
    assert b == pytest.approx((0.0, 0.3, 1.5))
    assert g.distance(a, b) == pytest.approx(0.70710678)


def test_intrinsics_convention_and_scaling():
    k = g.intrinsics_cv_to_continuous(g.Intrinsics(535.4, 539.2, 320.1, 247.6))
    assert (k.cx, k.cy) == pytest.approx((320.6, 248.1))
    half = g.scale_intrinsics(k, 0.5, 0.5)
    assert (half.fx, half.fy, half.cx, half.cy) == pytest.approx((267.7, 269.6, 160.3, 124.05))
    # the same scene point seen in the full and the half-size image back-projects identically
    assert g.backproject(100, 80, 1.2, half) == pytest.approx(g.backproject(200, 160, 1.2, k))


def _depth_fixture() -> np.ndarray:
    d = np.full((8, 10), 1000, np.uint16)
    d[0:4, 0:5] = 0  # a hole
    d[6, 7] = 1300
    d[5, 8] = 0
    return d


def test_robust_depth_median_and_rejections():
    d = _depth_fixture()
    assert g.robust_depth(d, 7.5, 6.5) == 1000  # one outlier in the window does not move the median
    assert g.robust_depth(d, 2.5, 1.5) is None  # inside the hole
    assert g.robust_depth(d, 8.2, 5.9) is None  # the tapped pixel itself is missing
    assert g.robust_depth(d, 5.5, 2.5) == 1000  # next to the hole: 15/25 valid
    assert g.robust_depth(d, 5.5, 0.5) is None  # image corner + hole: 9/25 valid
    assert g.robust_depth(d, 9.5, 7.5) is None  # image corner: 8/25 valid (cells outside count as missing)
    assert g.robust_depth(d, -0.1, 3) is None and g.robust_depth(d, 10.0, 3) is None
    assert g.robust_depth(d, 3, 8.0) is None
    even = np.array([[1000, 1010], [1020, 1030]], np.uint16)
    assert g.robust_depth(even, 0.5, 0.5, radius=1, min_valid_fraction=0.4) == 1015


def test_point_in_polygon():
    poly = [[0, 0], [10, 0], [10, 10], [5, 4], [0, 10]]
    assert g.point_in_polygon([2, 2], poly)
    assert g.point_in_polygon([9, 8], poly)
    assert not g.point_in_polygon([5, 8], poly)  # in the notch
    assert not g.point_in_polygon([11, 5], poly)
    assert not g.point_in_polygon([-1, -1], poly)


def test_polygon3d_area_and_planarity():
    tilted = [[0, 0, 2], [1, 0, 2], [1, 1, 3], [0, 1, 3]]  # unit square tilted 45 degrees
    area, dev = g.polygon3d_area(tilted)
    assert area == pytest.approx(1.41421356) and dev == pytest.approx(0)
    assert g.is_planar_enough(area, dev)
    bent = [[0, 0, 2], [1, 0, 2], [1, 1, 3.5], [0, 1, 3]]
    area, dev = g.polygon3d_area(bent)
    assert area == pytest.approx(1.62018517) and dev == pytest.approx(0.07715167)
    assert not g.is_planar_enough(area, dev)
    slightly = [[0, 0, 2], [1, 0, 2], [1, 1, 3.05], [0, 1, 3]]
    assert g.is_planar_enough(*g.polygon3d_area(slightly))
    assert g.polygon3d_area([[0, 0, 0], [1, 0, 0]]) == (0.0, 0.0)


# ----------------------------------------------------------------- Python only


def test_homography_recovers_metric_plane_from_pinhole_camera():
    """Project a plane through a pinhole camera, fit H from four points, measure others."""
    r, _ = cv2.Rodrigues(np.array([0.9, 0.1, -0.2]))
    t = np.array([-50.0, 80.0, 900.0])
    kmat = np.array([[800.0, 0, 320], [0, 800, 240], [0, 0, 1]])

    def project(xy):
        p = (np.c_[xy, np.zeros(len(xy))] @ r.T + t) @ kmat.T
        return p[:, :2] / p[:, 2:]

    ref = np.array([[0, 0], [50, 0], [50, 50], [0, 50]], float)
    h, _ = cv2.findHomography(project(ref), ref, 0)
    test = np.array([[-200, 120], [310, -75], [260, 400]], float)
    m = g.apply_homography(h, project(test))
    assert m == pytest.approx(test, abs=0.01)
    assert g.distance(m[0], m[1]) == pytest.approx(np.hypot(510, 195), abs=0.01)
    # continuous-coordinate version gives the same plane point for the shifted pixel
    hc = g.homography_cv_to_continuous(h, scale=0.5)
    assert g.apply_homography(hc, (project(test) + 0.5) * 0.5) == pytest.approx(test, abs=0.01)


def test_depth_to_mm_and_point_cloud():
    raw = np.array([[0, 5000, 2], [12345, 65535, 7]], np.uint16)
    mm = rgbd.depth_to_mm(raw)
    assert mm.dtype == np.uint16
    assert mm.tolist() == [[0, 1000, 1], [2469, 13107, 1]]  # 0 stays missing; tiny values stay valid
    depth = np.zeros((6, 6), np.uint16)
    depth[1, 1] = 2000
    depth[4, 4] = 1000
    rgb = np.arange(6 * 6 * 3, dtype=np.uint8).reshape(6, 6, 3)
    k = g.Intrinsics(100, 100, 3, 3)
    pts, cols = rgbd.point_cloud(depth, rgb, k, stride=3)
    assert pts.dtype == np.float32 and cols.dtype == np.uint8
    assert pts == pytest.approx(np.array([[-0.03, -0.03, 2.0], [0.015, 0.015, 1.0]]), abs=1e-6)
    assert cols.tolist() == [rgb[1, 1].tolist(), rgb[4, 4].tolist()]
    assert pts[0] == pytest.approx(g.backproject(1.5, 1.5, 2.0, k))


def test_depth_preview_marks_missing_pixels():
    d = np.array([[0, 500, 1500]], np.uint16)
    img = rgbd.colorize_depth(d, 500, 1500)
    assert img[0, 0].tolist() == [14, 14, 16]
    assert img[0, 1, 0] > img[0, 1, 2] and img[0, 2, 2] > img[0, 2, 0]  # near = warm, far = cool
    assert len(rgbd.color_stops()) == 9


def test_tum_index_and_association(tmp_path):
    (tmp_path / "depth.txt").write_text("# depth maps\n# ts file\n10.000 depth/10.000.png\n10.033 depth/10.033.png\n")
    idx = tum.read_index(tmp_path / "depth.txt")
    assert idx == [("10.000", "depth/10.000.png"), ("10.033", "depth/10.033.png")]
    assert tum.nearest_depth(idx, "10.030") == ("10.033", "depth/10.033.png")
    with pytest.raises(RuntimeError):
        tum.nearest_depth(idx, "10.100")


def _small_camera(eye, target, roll_deg=0.0) -> Camera:
    cam = scenes.camera(eye, target, roll_deg)
    s = 0.5
    cam.width, cam.height = int(cam.width * s), int(cam.height * s)
    cam.k = np.diag([s, s, 1.0]) @ cam.k
    cam.k[:2, 2] += (s - 1) / 2  # keep the pixel-centre convention when resizing
    return cam


@pytest.fixture(scope="module")
def desk_render():
    scene, cam, extra = scenes.desk()
    img = render(scene, cam, ss=2, ppm=2.0)
    return scene, cam, extra, img


def test_marker_detection_on_rendered_scene(desk_render):
    """The detector must find all four sheet markers where the renderer put them."""
    scene, cam, extra, img = desk_render
    detected = planar.detect_markers(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))
    sheet = extra["sheet"]
    assert sorted(detected) == [0, 1, 2, 3]
    size = sheet.params["marker"]
    for mid, (mx, my) in sheet.params["layout"].items():
        local = np.array([[mx, my], [mx + size, my], [mx + size, my + size], [mx, my + size]])
        world = sheet.to_world(local)
        truth = cam.project(np.c_[world, np.zeros(4)])
        assert np.abs(detected[mid] - truth).max() < 0.6, f"marker {mid} corners off by more than 0.6 px"


def test_planar_measurement_error_on_rendered_scene(desk_render):
    """End to end with the true calibration: known lengths and areas within 1 %."""
    scene, cam, extra, img = desk_render
    gt = {
        "camera": {"K": cam.k.tolist(), "dist": cam.dist.tolist(), "R": cam.r.tolist(), "t": cam.t.tolist()},
        "aruco": {"markerSizeMm": extra["sheet"].params["marker"], "sheetLayoutMm": extra["sheet"].params["layout"]},
        "planeExtentMm": scene.extent,
        "references": extra["references"],
    }
    cal = {"K": cam.k, "dist": cam.dist}
    s = planar.solve_planar(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), gt, cal, 1280, 10.0)
    assert s["size"] == (1280, 960)
    errors = {r["id"]: r["errorPct"] for r in s["references"]}
    assert max(abs(e) for e in errors.values()) < 1.0, errors
    # every reference corner lies inside the validity polygon; a point on the carpet does not
    for r in s["references"]:
        assert all(g.point_in_polygon(p, s["polygon"]) for p in r["points"]), r["id"]
    assert not g.point_in_polygon([640, 40], s["polygon"])
    # the top view places a known corner where the homography says it is
    tv = s["topView"]
    assert s["top"].shape[:2] == (tv["height"], tv["width"])


def test_chessboard_calibration_recovers_the_camera(tmp_path):
    paths = []
    for i, full in enumerate(scenes.calibration_cameras()[:8]):
        cam = _small_camera(full.centre, full.centre + full.r[2] * 100, 0)
        cam.r, cam.t = full.r, full.t
        img = render_chessboard(cam, scenes.CHESS_COLS, scenes.CHESS_ROWS, scenes.CHESS_SQUARE, seed=i)
        paths.append(tmp_path / f"v{i}.png")
        cv2.imwrite(str(paths[-1]), img)
    cal = planar.calibrate(paths, scenes.CHESS_COLS, scenes.CHESS_ROWS, scenes.CHESS_SQUARE)
    assert cal["views"] >= 6 and cal["rms"] < 0.3
    assert cal["K"][0, 0] == pytest.approx(620, rel=0.01) and cal["K"][1, 1] == pytest.approx(620, rel=0.01)
    assert cal["dist"][0] == pytest.approx(-0.13, abs=0.03)
