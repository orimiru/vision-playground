"""Pure geometry of the Pick and Place pipeline: perception, kinematics, planning, layout.
Runs in the root env — no GPU, no Isaac Sim, no downloaded robot description."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_DIR = Path(__file__).resolve().parents[1] / "pipelines" / "pick-and-place"


def _load(name: str, deps: dict | None = None):
    """Load a pipeline module by path under a unique name; `deps` are visible to it under the
    bare sibling names it imports, only while it loads."""
    spec = importlib.util.spec_from_file_location(f"pick_and_place_{name}", _DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    saved = {k: sys.modules.get(k) for k in (deps or {})}
    sys.modules.update(deps or {})
    try:
        spec.loader.exec_module(mod)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return mod


kin = _load("kinematics")
per = _load("perception")
layout = _load("layout")
planner = _load("planner", {"kinematics": kin})

# Kinematic parameters of a Franka-style 7-axis arm (joint origins and limits only), written
# here so the test needs no downloaded files.
_JOINTS = [
    ("0 0 0.333", "0 0 0", -2.90, 2.90),
    ("0 0 0", "-1.5707963 0 0", -1.83, 1.83),
    ("0 -0.316 0", "1.5707963 0 0", -2.90, 2.90),
    ("0.0825 0 0", "1.5707963 0 0", -3.07, -0.12),
    ("-0.0825 0.384 0", "-1.5707963 0 0", -2.87, 2.87),
    ("0 0 0", "1.5707963 0 0", 0.44, 4.62),
    ("0.088 0 0", "1.5707963 0 0", -3.05, 3.05),
]
REST = np.array([0.0, -0.45, 0.0, -2.20, 0.0, 1.75, 0.785])


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    parts = ['<robot name="arm">', '<link name="l0"/>']
    for i, (xyz, rpy, lo, hi) in enumerate(_JOINTS, start=1):
        parts.append(f'<link name="l{i}"/>')
        parts.append(
            f'<joint name="j{i}" type="revolute"><parent link="l{i - 1}"/><child link="l{i}"/>'
            f'<origin xyz="{xyz}" rpy="{rpy}"/><axis xyz="0 0 1"/><limit lower="{lo}" upper="{hi}" velocity="2.6" effort="50"/></joint>'
        )
    parts.append('<link name="tcp"/>')
    parts.append(
        '<joint name="tool" type="fixed"><parent link="l7"/><child link="tcp"/><origin xyz="0 0 0.2104" rpy="0 0 -0.7853982"/></joint>'
    )
    parts.append("</robot>")
    path = tmp_path_factory.mktemp("urdf") / "arm.urdf"
    path.write_text("\n".join(parts))
    return kin.load_chain(path, "l0", "tcp")


# ---------------------------------------------------------------------------------- kinematics
def test_quaternion_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        m = kin.quat_to_matrix(q)
        assert np.allclose(m @ m.T, np.eye(3), atol=1e-9)
        q2 = kin.matrix_to_quat(m)
        assert np.allclose(q2, q if q[0] >= 0 else -q, atol=1e-8)


def test_top_down_rotation_points_down_and_closes_along_yaw():
    r = kin.top_down_rotation(0.3)
    assert np.allclose(r[:, 2], [0, 0, -1])
    assert np.allclose(r[:, 1], [np.cos(0.3), np.sin(0.3), 0])
    assert np.isclose(np.linalg.det(r), 1.0)


def test_jacobian_matches_finite_differences(chain):
    q, eps = REST.copy(), 1e-6
    num = np.zeros((6, 7))
    for i in range(7):
        d = np.zeros(7)
        d[i] = eps
        a, b = chain.fk(q - d), chain.fk(q + d)
        num[:3, i] = (b[:3, 3] - a[:3, 3]) / (2 * eps)
        num[3:, i] = kin.rotation_error(b[:3, :3], a[:3, :3]) / (2 * eps)
    assert np.abs(chain.jacobian(q) - num).max() < 1e-6


def test_ik_reaches_top_down_poses_within_limits(chain):
    for pos, yaw in [((0.45, -0.15, 0.02), 0.4), ((0.62, 0.18, 0.19), -1.2), ((0.40, 0.45, 0.05), 1.5)]:
        target = kin.transform(np.array(pos), kin.top_down_rotation(yaw))
        q = planner.ik_top_down(chain, np.array(pos), yaw, REST, REST)
        t = chain.fk(q)
        assert np.linalg.norm(t[:3, 3] - target[:3, 3]) < 3e-4
        assert np.allclose(t[:3, 2], [0, 0, -1], atol=3e-3)  # still pointing straight down
        assert np.all(q > chain.lower) and np.all(q < chain.upper)


def test_ik_reports_unreachable_target(chain):
    with pytest.raises(planner.PlanningError):
        planner.ik_top_down(chain, np.array([1.6, 0.0, 0.1]), 0.0, REST, REST)


def test_min_jerk_segment_starts_and_ends_at_rest():
    a, b = np.zeros(7), np.linspace(0.1, 0.7, 7)
    seg = kin.joint_segment(a, b, 1.0, 1 / 240)
    assert len(seg) == 240 and np.allclose(seg[-1], b)
    vel = np.diff(np.vstack([a, seg]), axis=0) * 240
    assert np.abs(vel[0]).max() < 1e-3 and np.abs(vel[-1]).max() < 1e-3
    assert np.abs(vel).max() <= 1.875 * 0.7 + 1e-6  # peak of a min-jerk profile


def test_segment_duration_respects_velocity_limits():
    a, b, lim = np.zeros(2), np.array([1.0, 0.2]), np.array([2.0, 2.0])
    t = kin.segment_duration(a, b, lim, speed=0.5, minimum=0.1)
    assert np.isclose(t, 1.875 * 1.0 / (0.5 * 2.0))
    vel = np.diff(np.vstack([a, kin.joint_segment(a, b, t, 1e-3)]), axis=0) / 1e-3
    assert np.abs(vel).max() <= 0.5 * 2.0 + 1e-3


def test_pick_and_place_plan_is_continuous_and_vertical(chain):
    grasp, place = np.array([0.50, -0.10, 0.02]), np.array([0.40, 0.40, 0.04])
    segs = planner.plan_pick_place(chain, REST, grasp, 0.5, 0.05, place, np.pi / 2, rest=REST, dt=1 / 240)
    assert [s.phase for s in segs] == ["approach", "descend", "grasp", "lift", "move", "lower", "release", "retreat"]
    q_all = np.vstack([REST, *[s.q for s in segs]])
    assert np.abs(np.diff(q_all, axis=0)).max() < 0.02  # no jumps between or inside segments
    down = np.array([chain.fk(q)[:3, 3] for q in segs[1].q[::20]])
    assert np.abs(down[:, :2] - grasp[:2]).max() < 1e-3  # straight line down
    assert np.linalg.norm(chain.fk(segs[1].q[-1])[:3, 3] - grasp) < 5e-4
    assert np.linalg.norm(chain.fk(segs[5].q[-1])[:3, 3] - place) < 5e-4
    # gripper: opens just wider than the object, then squeezes, then opens again
    assert segs[0].gripper > 0.025 and segs[2].gripper < 0.025 and segs[6].gripper > 0.025


# ---------------------------------------------------------------------------------- perception
def render_depth(objects, k, cam, width, height):
    """Tiny ray caster for the test: depth along the camera z axis + colour of boxes and
    upright cylinders standing on the plane z = 0."""
    u, v = np.meshgrid(np.arange(width) + 0.0, np.arange(height) + 0.0)
    dirs_cam = np.stack([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones_like(u)], axis=-1)
    dirs = dirs_cam @ cam[:3, :3].T
    origin = cam[:3, 3]
    t_best = -origin[2] / dirs[..., 2]  # the table
    rgb = np.full((height, width, 3), 150, dtype=np.uint8)
    for o in objects:
        c, s = np.cos(o["yaw"]), np.sin(o["yaw"])
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        centre = np.array([o["xy"][0], o["xy"][1], o["size"][2] / 2])
        lo = (origin - centre) @ rot
        ld = dirs @ rot
        half = np.array(o["size"]) / 2
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (-half - lo) / ld, (half - lo) / ld
        t_in, t_out = np.minimum(t1, t2), np.maximum(t1, t2)
        if o["shape"] == "cylinder":
            a = ld[..., 0] ** 2 + ld[..., 1] ** 2
            b = 2 * (lo[0] * ld[..., 0] + lo[1] * ld[..., 1])
            disc = b**2 - 4 * a * (lo[0] ** 2 + lo[1] ** 2 - half[0] ** 2)
            root = np.sqrt(np.maximum(disc, 0))
            near = np.maximum((-b - root) / (2 * a), t_in[..., 2])
            far = np.minimum((-b + root) / (2 * a), t_out[..., 2])
            hit = (disc > 0) & (near < far)
        else:
            near, far = t_in.max(axis=-1), t_out.min(axis=-1)
            hit = near < far
        closer = hit & (near < t_best)
        t_best = np.where(closer, near, t_best)
        rgb[closer] = (np.array(per.COLORS[o["color"]]) * 255).astype(np.uint8)
    return (t_best * dirs_cam[..., 2]).astype(np.float32), rgb


SCENE = [
    {"shape": "box", "size": [0.09, 0.045, 0.04], "color": "red", "xy": [0.45, -0.12], "yaw": np.radians(25)},
    {"shape": "box", "size": [0.05, 0.05, 0.05], "color": "blue", "xy": [0.46, 0.05], "yaw": np.radians(-30)},
    {"shape": "cylinder", "size": [0.05, 0.05, 0.055], "color": "green", "xy": [0.58, -0.05], "yaw": 0.0},
    {"shape": "box", "size": [0.07, 0.04, 0.045], "color": "yellow", "xy": [0.58, 0.14], "yaw": np.radians(70)},
]


@pytest.fixture(scope="module")
def view():
    k, cam = layout.intrinsics(), layout.camera_pose_cv()
    depth, rgb = render_depth(SCENE, k, cam, layout.CAMERA["width"], layout.CAMERA["height"])
    return depth, rgb, k, cam


def test_camera_pose_is_a_rotation_looking_at_the_target():
    cam = layout.camera_pose_cv()
    assert np.allclose(cam[:3, :3] @ cam[:3, :3].T, np.eye(3), atol=1e-12) and np.isclose(np.linalg.det(cam[:3, :3]), 1)
    to_target = np.array(layout.CAMERA["target"]) - cam[:3, 3]
    assert np.allclose(cam[:3, 2], to_target / np.linalg.norm(to_target))


def test_backproject_and_project_are_inverse(view):
    depth, _, k, cam = view
    pts = per.backproject(depth, k, cam)
    assert np.abs(pts[400:, :, 2]).max() < 1e-4  # the table is the plane z = 0
    uv = per.project(pts[::40, ::40], k, cam)
    v, u = np.mgrid[0:480:40, 0:640:40]
    assert np.abs(uv[..., 0] - u).max() < 1e-3 and np.abs(uv[..., 1] - v).max() < 1e-3


def test_backproject_marks_invalid_depth():
    depth = np.array([[1.0, 0.0], [np.inf, np.nan]], dtype=np.float32)
    pts = per.backproject(depth, np.array([[100.0, 0, 1], [0, 100.0, 1], [0, 0, 1]]), np.eye(4))
    assert np.isfinite(pts[0, 0]).all() and np.isnan(pts[0, 1]).all() and np.isnan(pts[1]).all()


def test_plane_ransac_ignores_outliers():
    rng = np.random.default_rng(1)
    xy = rng.uniform(-0.3, 0.3, size=(3000, 2))
    plane = np.column_stack([xy, 0.05 * xy[:, 0] + 0.01 + rng.normal(0, 0.0005, 3000)])
    clutter = rng.uniform(-0.3, 0.3, size=(600, 3)) + [0, 0, 0.3]
    n, d, inliers = per.fit_plane_ransac(np.vstack([plane, clutter]))
    truth = np.array([-0.05, 0, 1]) / np.linalg.norm([-0.05, 0, 1])
    assert np.degrees(np.arccos(abs(n @ truth))) < 0.3
    assert abs(d + 0.01 * truth[2]) < 1e-3
    assert inliers[:3000].mean() > 0.98 and inliers[3000:].mean() < 0.05


def test_min_area_rect_recovers_a_rotated_rectangle():
    rng = np.random.default_rng(2)
    p = rng.uniform(-0.5, 0.5, size=(4000, 2)) * [0.09, 0.04]
    a = np.radians(33)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    centre, length, width, yaw, fill = per.min_area_rect(p @ rot.T + [0.5, -0.1])
    assert np.allclose(centre, [0.5, -0.1], atol=1e-3)
    assert abs(length - 0.09) < 2e-3 and abs(width - 0.04) < 2e-3
    assert abs(np.degrees(yaw) - 33) < 1.5 and fill > 0.95


def test_min_area_rect_fill_separates_discs_from_boxes():
    ang = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    *_, fill = per.min_area_rect(np.column_stack([np.cos(ang), np.sin(ang)]) * 0.025)
    assert abs(fill - np.pi / 4) < 0.01


def test_colour_naming_survives_exposure_changes():
    for name, rgb in per.COLORS.items():
        for gain, lift in ((1.0, 0.0), (0.55, 0.0), (0.7, 0.3)):  # darker, washed out
            assert per.nearest_color(np.clip(np.array(rgb) * gain + lift, 0, 1)) == name


def test_label_objects_splits_touching_objects_of_different_colour():
    height = np.zeros((40, 60))
    height[10:30, 10:50] = 0.05
    rgb = np.full((40, 60, 3), 150, dtype=np.uint8)
    rgb[10:30, 10:30] = (200, 40, 40)
    rgb[10:30, 30:50] = (40, 60, 200)
    labels = per.label_objects(height, rgb, height > 0.01, min_pixels=50)
    assert labels.max() == 2 and labels[20, 20] != labels[20, 40] and labels[5, 5] == 0


def test_detects_every_object_with_millimetre_accuracy(view):
    depth, rgb, k, cam = view
    dets, info = per.detect_objects(depth, rgb, k, cam, workspace=layout.WORKSPACE)
    assert len(dets) == len(SCENE)
    assert np.degrees(np.arccos(info["plane"]["normal"][2])) < 0.2
    match = per.match_to_truth(dets, np.array([o["xy"] for o in SCENE]))
    assert sorted(match) == [0, 1, 2, 3]
    for det, j in zip(dets, match, strict=True):
        o = SCENE[j]
        assert np.linalg.norm(np.array(det.center[:2]) - o["xy"]) < 0.002
        assert abs(det.size[2] - o["size"][2]) < 0.001
        assert abs(det.size[0] - max(o["size"][:2])) < 0.003 and abs(det.size[1] - min(o["size"][:2])) < 0.003
        assert det.shape == o["shape"] and det.color == o["color"]
        if o["shape"] == "box" and o["size"][0] != o["size"][1]:
            assert abs((det.yaw - o["yaw"] + np.pi / 2) % np.pi - np.pi / 2) < np.radians(2)
        u0, v0, u1, v1 = det.bbox
        uv = per.project(np.array([[*o["xy"], o["size"][2]]]), k, cam)[0]
        assert u0 < uv[0] < u1 and v0 < uv[1] < v1


def test_points_above_the_height_limit_are_ignored(view):
    """max_height drops everything higher above the table (e.g. the arm hovering in view)."""
    depth, rgb, k, cam = view
    dets, _ = per.detect_objects(depth, rgb, k, cam, workspace=layout.WORKSPACE, max_height=0.048)
    assert dets and all(d.size[2] < 0.048 for d in dets)
    assert {"red", "yellow"} <= {d.color for d in dets}  # the 40 and 45 mm objects are untouched


def test_grasp_closes_across_the_narrow_side_and_stays_off_the_table(view):
    depth, rgb, k, cam = view
    dets, _ = per.detect_objects(depth, rgb, k, cam, workspace=layout.WORKSPACE)
    for det in dets:
        g = per.plan_grasp(det)
        assert g.feasible and g.opening < per.GRIPPER_MAX_OPENING
        assert g.position[2] >= per.FINGER_CLEARANCE - 1e-9 and g.position[2] < det.size[2]
        if det.shape == "box" and det.size[0] - det.size[1] > 0.01:
            assert abs(abs((g.yaw - det.yaw + np.pi / 2) % np.pi - np.pi / 2) - np.pi / 2) < 1e-6  # ⟂ to the long side
            assert abs(g.opening - det.size[1]) < 1e-9


def test_grasp_rejects_objects_wider_than_the_gripper():
    det = per.Detection(0, [0.5, 0, 0.02], [0.12, 0.09, 0.04], 0.0, "box", "red", [200, 0, 0], 1000, [0, 0, 1, 1], [])
    g = per.plan_grasp(det)
    assert not g.feasible and "wider" in g.reason


def test_size_class_and_true_class_agree():
    rule = {"by": "size", "threshold": 0.068}
    big = {"shape": "box", "size": [0.045, 0.09, 0.04], "color": "green"}
    assert layout.true_class(big, rule) == "large"
    det = per.Detection(0, [0, 0, 0], [0.09, 0.045, 0.04], 0.0, "box", "green", [0, 0, 0], 1, [0, 0, 1, 1], [])
    assert per.size_class(det, threshold=0.068) == "large"
    assert layout.true_class(big, {"by": "color"}) == "green" and layout.true_class(big, {"by": "shape"}) == "box"


# -------------------------------------------------------------------------------------- layout
def test_bins_do_not_overlap_the_pick_area_and_slots_fit():
    x0, x1, y0, y1 = layout.WORKSPACE
    outer = layout.BIN_INNER / 2 + layout.BIN_WALL
    for name, (cx, cy) in layout.BINS.items():
        assert abs(cy) - outer > max(abs(y0), abs(y1)), name
        for sx, sy in layout.BIN_SLOTS:
            assert layout.in_bin(np.array([cx + sx, cy + sy, 0.03]), name)
            assert max(abs(sx), abs(sy)) + 0.055 < layout.BIN_INNER / 2  # room for an open finger
        assert len(layout.bin_slabs([cx, cy])) == 5
    assert not layout.in_bin(np.array([0.5, 0.0, 0.03]), "left")


def test_samples_keep_objects_apart_and_inside_the_pick_area():
    import json

    x0, x1, y0, y1 = layout.WORKSPACE
    for scene in json.loads((_DIR / "samples.json").read_text()):
        xy = np.array([o["xy"] for o in scene["objects"]])
        assert (xy[:, 0] > x0 + 0.04).all() and (xy[:, 0] < x1 - 0.02).all() and (np.abs(xy[:, 1]) < y1 - 0.04).all()
        gaps = np.linalg.norm(xy[:, None] - xy[None], axis=-1) + np.eye(len(xy))
        assert gaps.min() > 0.095, scene["id"]
        for o in scene["objects"]:
            assert min(o["size"][:2]) < per.GRIPPER_MAX_OPENING - 0.012
            assert layout.true_class(o, scene["rule"]) in scene["rule"]["bins"]
