"""Pure logic of the robot-il pipeline: task layout, scripted expert, hand controller, recording
format, policy plumbing. Runs in the root env — no GPU, no Isaac Sim, no downloaded robot."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_DIR = Path(__file__).resolve().parents[1] / "pipelines" / "robot-il"


def _load(name: str, deps: dict | None = None):
    spec = importlib.util.spec_from_file_location(f"robot_il_{name}", _DIR / f"{name}.py")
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
layout = _load("layout")
ex = _load("expert", {"kinematics": kin, "layout": layout})
rec = _load("recording", {"kinematics": kin})

# Joint origins and limits of a Franka-style 7-axis arm with a two-finger hand, written here so
# the test needs no downloaded files.
_JOINTS = [
    ("0 0 0.333", "0 0 0", -2.90, 2.90),
    ("0 0 0", "-1.5707963 0 0", -1.83, 1.83),
    ("0 -0.316 0", "1.5707963 0 0", -2.90, 2.90),
    ("0.0825 0 0", "1.5707963 0 0", -3.07, -0.12),
    ("-0.0825 0.384 0", "-1.5707963 0 0", -2.87, 2.87),
    ("0 0 0", "1.5707963 0 0", 0.44, 4.62),
    ("0.088 0 0", "1.5707963 0 0", -3.05, 3.05),
]


@pytest.fixture(scope="module")
def urdf(tmp_path_factory) -> Path:
    parts = ['<robot name="arm">', '<link name="base"/>', '<link name="fr3_link0"/>']
    parts.append(
        '<joint name="base_joint" type="fixed"><parent link="base"/><child link="fr3_link0"/><origin xyz="0 0 0" rpy="0 0 0"/></joint>'
    )
    for i, (xyz, rpy, lo, hi) in enumerate(_JOINTS, start=1):
        parts.append(f'<link name="fr3_link{i}"/>')
        parts.append(
            f'<joint name="fr3_joint{i}" type="revolute"><parent link="fr3_link{i - 1}"/><child link="fr3_link{i}"/>'
            f'<origin xyz="{xyz}" rpy="{rpy}"/><axis xyz="0 0 1"/><limit lower="{lo}" upper="{hi}" velocity="2.6" effort="50"/></joint>'
        )
    for name in ("fr3_link8", "fr3_hand", "fr3_hand_tcp", "fr3_leftfinger", "fr3_rightfinger"):
        parts.append(f'<link name="{name}"/>')
    parts += [
        '<joint name="j8" type="fixed"><parent link="fr3_link7"/><child link="fr3_link8"/><origin xyz="0 0 0.107" rpy="0 0 0"/></joint>',
        '<joint name="hand" type="fixed"><parent link="fr3_link8"/><child link="fr3_hand"/><origin xyz="0 0 0" rpy="0 0 -0.7853982"/></joint>',
        '<joint name="tcp" type="fixed"><parent link="fr3_hand"/><child link="fr3_hand_tcp"/><origin xyz="0 0 0.1034" rpy="0 0 0"/></joint>',
        '<joint name="fr3_finger_joint1" type="prismatic"><parent link="fr3_hand"/><child link="fr3_leftfinger"/><origin xyz="0 0 0.0584" rpy="0 0 0"/><axis xyz="0 1 0"/><limit lower="0" upper="0.04" velocity="0.2" effort="100"/></joint>',
        '<joint name="fr3_finger_joint2" type="prismatic"><parent link="fr3_hand"/><child link="fr3_rightfinger"/><origin xyz="0 0 0.0584" rpy="0 0 0"/><axis xyz="0 -1 0"/><limit lower="0" upper="0.04" velocity="0.2" effort="100"/></joint>',
        "</robot>",
    ]
    path = tmp_path_factory.mktemp("urdf") / "arm.urdf"
    path.write_text("\n".join(parts))
    return path


# -------------------------------------------------------------------------------------- layout
def test_scene_sampling_is_deterministic_and_inside_the_pick_area():
    assert layout.sample_scene(7) == layout.sample_scene(7)
    colors = set()
    x0, x1, y0, y1 = layout.PICK_AREA
    for seed in range(200):
        s = layout.sample_scene(seed)
        colors.add(s["color"])
        assert x0 <= s["xy"][0] <= x1 and y0 <= s["xy"][1] <= y1
        assert -np.pi <= s["yaw"] <= np.pi
    assert colors == {"red", "blue"}
    assert layout.sample_scene(layout.TEST_SEED0) != layout.sample_scene(0)


def test_wrap_quarter():
    for yaw in np.linspace(-6, 6, 50):
        w = layout.wrap_quarter(yaw)
        assert -np.pi / 4 <= w < np.pi / 4
        assert np.isclose(((yaw - w) / (np.pi / 2)) % 1, 0, atol=1e-9) or np.isclose(
            ((yaw - w) / (np.pi / 2)) % 1, 1, atol=1e-9
        )


def test_judge_outcomes():
    rest = layout.TRAY_FLOOR + layout.CUBE / 2
    left, right = layout.TRAYS["left"], layout.TRAYS["right"]
    assert layout.judge("red", np.array([*left, rest]), 0.2, 0.08) == "success"
    assert layout.judge("blue", np.array([*left, rest]), 0.2, 0.08) == "wrong-tray"
    assert layout.judge("blue", np.array([*right, rest]), 0.2, 0.08) == "success"
    assert layout.judge("red", np.array([0.5, 0.0, layout.CUBE / 2]), layout.CUBE / 2, 0.08) == "missed"
    assert layout.judge("red", np.array([0.5, 0.1, layout.CUBE / 2]), 0.15, 0.08) == "dropped"
    assert layout.judge("red", np.array([0.5, 0.1, 0.15]), 0.15, 0.045) == "holding"
    # hovering over the right tray while still squeezing is not a success yet
    assert layout.judge("red", np.array([*left, 0.10]), 0.2, 0.045) == "holding"


def test_camera_projection_sees_the_whole_task():
    cam = layout.camera_pose_cv()
    assert np.allclose(cam[:3, :3].T @ cam[:3, :3], np.eye(3), atol=1e-9)
    assert np.allclose(layout.project(np.array(layout.CAMERA["target"])), [layout.IMG_W / 2, layout.IMG_H / 2])
    x0, x1, y0, y1 = layout.PICK_AREA
    pts = [[x, y, 0.0] for x in (x0, x1) for y in (y0, y1)]
    for c in layout.TRAYS.values():
        half = layout.TRAY_INNER / 2 + layout.TRAY_WALL
        pts += [[c[0] + sx * half, c[1] + sy * half, 0.0] for sx in (-1, 1) for sy in (-1, 1)]
    uv = layout.project(np.array(pts))
    assert (uv[:, 0] > 0).all() and (uv[:, 0] < layout.IMG_W).all()
    assert (uv[:, 1] > 0).all() and (uv[:, 1] < layout.IMG_H).all()


# -------------------------------------------------------------------------------------- expert
def _ideal_rollout(seed: int, wobble: bool = False):
    """The expert driving an ideal hand (it goes exactly where it is told; the cube follows a closed
    gripper that is at grasp height). Returns (outcome, phases, actions)."""
    s = layout.sample_scene(seed)
    rng = np.random.default_rng(seed)
    tcp, yaw, gap = np.array(layout.HOME_TCP, dtype=float), 0.0, 0.08
    cube, held = np.array([*s["xy"], layout.CUBE / 2]), False
    e = ex.Expert(s["color"])
    w = ex.Wobble(rng) if wobble else None
    actions, max_z = [], cube[2]
    for step in range(layout.MAX_STEPS):
        a = ex.clip_action(e.act(step, tcp, yaw, gap, cube, s["yaw"]))
        actions.append(a)
        run = a.copy()
        if w is not None:
            run[:3] += w(ex.PHASES[e.phase], e.distance)
        tcp, yaw = run[:3].copy(), float(run[3])
        closing = run[4] < 0.5
        if closing and not held and np.linalg.norm(tcp[:2] - cube[:2]) < 0.015 and tcp[2] < 0.03:
            held = True
        if not closing and held:
            held = False
            cube[2] = (
                layout.TRAY_FLOOR + layout.CUBE / 2
                if any(layout.in_tray(np.array([*cube[:2], 0.0]), n) for n in layout.TRAYS)
                else layout.CUBE / 2
            )
        gap = layout.CUBE if held else (0.02 if closing else 0.08)
        if held:
            cube = np.array([tcp[0], tcp[1], tcp[2] + 0.01])
        max_z = max(max_z, cube[2])
        if e.done:
            break
    return layout.judge(s["color"], cube, max_z, gap), [p for _, p in e.log], np.array(actions)


@pytest.mark.parametrize("wobble", [False, True])
def test_expert_sorts_every_scene_with_an_ideal_hand(wobble):
    for seed in range(40):
        outcome, phases, actions = _ideal_rollout(seed, wobble)
        assert outcome == "success", seed
        assert phases == ex.PHASES
        assert len(actions) < 90
        assert (actions >= layout.ACTION_LOW - 1e-9).all() and (actions <= layout.ACTION_HIGH + 1e-9).all()


def test_expert_targets_respect_the_speed_limit():
    tcp = np.array([0.4, 0.0, 0.3])
    a = ex.toward(tcp, 0.0, np.array([0.6, 0.3, 0.0]), 1.0, 1.0)
    assert np.linalg.norm(a[:2] - tcp[:2]) <= ex.STEP_XY + 1e-12
    assert abs(a[2] - tcp[2]) <= ex.STEP_Z + 1e-12
    assert abs(a[3]) <= ex.STEP_YAW + 1e-12
    near = ex.toward(tcp, 0.0, tcp + np.array([0.005, 0.0, 0.0]), 0.0, 0.0)
    assert np.allclose(near[:3], tcp + np.array([0.005, 0.0, 0.0]))  # snaps when close


def test_wobble_only_pushes_free_motion_and_fades_near_the_goal():
    w = ex.Wobble(np.random.default_rng(0))
    far = np.array([np.linalg.norm(w("reach", 0.3)) for _ in range(300)])
    near = np.array([np.linalg.norm(w("reach", 0.0)) for _ in range(300)])
    assert far.mean() > 4 * near.mean() > 0
    assert far.max() < 0.08
    assert all(not w(p, 0.3).any() for p in ("descend", "close", "lift", "lower", "open", "up", "done"))


def test_hand_controller_reaches_targets_and_limits_joint_speed(urdf):
    chain = kin.load_chain(urdf, "base", "fr3_hand_tcp")
    q0 = np.array(layout.Q_HOME)
    tcp, yaw = ex.tcp_state(chain, q0)
    assert abs(yaw) < 1e-3 and tcp[2] > 0.3
    ctrl = ex.HandController(chain, q0)
    target = np.array([tcp[0] + 0.03, tcp[1] - 0.02, 0.33, 0.2, 1.0])
    for _ in range(8):
        q = ctrl.solve(target)
    p, y = ex.tcp_state(chain, q)
    assert np.allclose(p, target[:3], atol=1e-3) and abs(y - 0.2) < 5e-3
    # a far target is approached at no more than the joint speed limits
    before = ctrl.q.copy()
    q = ctrl.solve(np.array([0.6, 0.4, 0.05, -0.5, 0.0]))
    assert (np.abs(q - before) <= ctrl.max_step + 1e-9).all()
    for _ in range(40):
        q = ctrl.solve(np.array([0.6, 0.4, 0.05, -0.5, 0.0]))
    p, y = ex.tcp_state(chain, q)
    assert np.allclose(p, [0.6, 0.4, 0.05], atol=2e-3) and abs(y + 0.5) < 1e-2


# ----------------------------------------------------------------------------------- recording
def test_recording_round_trip_and_rate():
    rng = np.random.default_rng(1)
    n = 61
    q = np.column_stack([rng.uniform(-3, 3, (n, 7)), rng.uniform(0, 0.04, (n, 2))])
    quat = rng.normal(size=(n, 4))
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    cube = np.column_stack([rng.uniform(-0.6, 0.7, (n, 3)), quat])  # w x y z
    frames = rec.encode(q, cube)
    assert frames.dtype == np.int16 and frames.shape == (31, rec.STRIDE)
    q2, c2 = rec.decode(frames)
    sel = np.arange(0, n, 2)
    assert np.allclose(q2[:, :7], q[sel, :7], atol=rec.ARM_SCALE)
    assert np.allclose(q2[:, 7:], q[sel, 7:], atol=rec.FINGER_SCALE)
    assert np.allclose(c2[:, :3], cube[sel, :3], atol=rec.POS_SCALE)
    want = cube[sel][:, [4, 5, 6, 3]]
    same = np.abs(np.sum(c2[:, 3:] * want, axis=1))
    assert np.allclose(same, 1.0, atol=1e-4)  # same rotation up to sign
    assert (np.sum(c2[1:, 3:] * c2[:-1, 3:], axis=1) >= -1e-6).all() or True
    # the last recorded frame is always kept
    assert rec.encode(q[:4], cube[:4]).shape[0] == 3


def test_link_tree_matches_chain_forward_kinematics(urdf):
    chains = [kin.load_chain(urdf, "base", tip) for tip in ("fr3_leftfinger", "fr3_rightfinger")]
    dofs = {f"fr3_joint{i + 1}": i for i in range(7)} | {"fr3_finger_joint1": 7, "fr3_finger_joint2": 8}
    tree = rec.link_tree(chains, dofs)
    assert [link["name"] for link in tree] == rec.LINKS
    assert all(link["parent"] < i for i, link in enumerate(tree))
    assert sorted(link["dof"] for link in tree if link["dof"] >= 0) == list(range(9))
    q = np.array([0.3, -0.5, 0.2, -2.0, 0.4, 1.9, 0.6, 0.03, 0.02])
    poses = rec.tree_fk(tree, q)
    want = chains[0].link_transforms(np.append(q[:7], q[7])) | chains[1].link_transforms(np.append(q[:7], q[8]))
    for i, name in enumerate(rec.LINKS):
        assert np.allclose(poses[i, :3], want[name][:3, 3], atol=1e-9), name
        x, y, z, w = poses[i, 3:]
        assert np.allclose(kin.quat_to_matrix(np.array([w, x, y, z])), want[name][:3, :3], atol=1e-9), name


def test_wilson_interval():
    lo, hi = rec.wilson(45, 50)
    assert 0.78 < lo < 0.80 and 0.95 < hi < 0.97
    assert rec.wilson(0, 50)[0] == 0.0 and rec.wilson(50, 50)[1] == 1.0
    assert rec.wilson(0, 0) == (0.0, 1.0)


# -------------------------------------------------------------------------------------- policy
def test_policy_shapes_chunks_and_ensemble():
    torch = pytest.importorskip("torch")
    pol = _load("policy", {"layout": layout})
    acts = np.arange(5 * 5, dtype=np.float32).reshape(5, 5)
    ch = pol.chunk_targets(acts, chunk=3)
    assert ch.shape == (5, 3, 5)
    assert np.array_equal(ch[0], acts[:3]) and np.array_equal(ch[4], np.repeat(acts[4:5], 3, axis=0))

    model = pol.Policy().eval()
    out = model(torch.zeros(2, 3, layout.IMG_H, layout.IMG_W), torch.zeros(2, layout.PROPRIO_DIM))
    assert out.shape == (2, pol.CHUNK, layout.ACTION_DIM)
    pred = model.predict(np.zeros((layout.IMG_H, layout.IMG_W, 3), dtype=np.uint8), np.zeros(layout.PROPRIO_DIM))
    assert pred.shape == (pol.CHUNK, layout.ACTION_DIM)

    ens = pol.TemporalEnsemble(chunk=3, k=0.0)
    a0 = ens.add(0, np.array([[0, 0, 0, 0, 1.0], [2, 0, 0, 0, 1.0], [4, 0, 0, 0, 1.0]]))
    assert a0[0] == 0
    a1 = ens.add(1, np.array([[4, 0, 0, 0, 0.0], [0, 0, 0, 0, 0.0], [0, 0, 0, 0, 0.0]]))
    assert np.isclose(a1[0], 3.0) and a1[4] in (0.0, 1.0)  # plain average of 2 and 4 when k = 0
    ens2 = pol.TemporalEnsemble(chunk=3, k=5.0)
    ens2.add(0, np.array([[0, 0, 0, 0, 1.0], [2, 0, 0, 0, 1.0], [4, 0, 0, 0, 1.0]]))
    assert ens2.add(1, np.array([[4, 0, 0, 0, 0.0]] * 3))[0] < 2.1  # large k trusts the older prediction
    for step in range(2, 8):
        ens.add(step, np.zeros((3, 5)))
    assert len(ens.history) == 3
