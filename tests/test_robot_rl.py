"""Pure logic of the Robot RL pipeline: task maths, recording encoding, the exported kinematic
chain, stage and episode selection. Runs in the root env — no GPU, no Isaac Sim, no downloads."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_DIR = Path(__file__).resolve().parents[1] / "pipelines" / "robot-rl"


def _load(name: str, deps: dict | None = None):
    spec = importlib.util.spec_from_file_location(f"robot_rl_{name}", _DIR / f"{name}.py")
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
task = _load("task")
rec = _load("recording", {"kinematics": kin})

# A Franka-style arm with a two-finger hand (joint origins only), so the test needs no download.
_URDF = """<robot name="t">
  <link name="base"/>
  <joint name="fr3_base_joint" type="fixed"><parent link="base"/><child link="fr3_link0"/><origin xyz="0 0 0" rpy="0 0 0"/></joint>
  <joint name="fr3_joint1" type="revolute"><origin rpy="0 0 0" xyz="0 0 0.333"/><parent link="fr3_link0"/><child link="fr3_link1"/><axis xyz="0 0 1"/><limit lower="-2.9" upper="2.9" velocity="2"/></joint>
  <joint name="fr3_joint2" type="revolute"><origin rpy="-1.5707963 0 0" xyz="0 0 0"/><parent link="fr3_link1"/><child link="fr3_link2"/><axis xyz="0 0 1"/><limit lower="-1.8" upper="1.8" velocity="2"/></joint>
  <joint name="fr3_joint3" type="revolute"><origin rpy="1.5707963 0 0" xyz="0 -0.316 0"/><parent link="fr3_link2"/><child link="fr3_link3"/><axis xyz="0 0 1"/><limit lower="-2.9" upper="2.9" velocity="2"/></joint>
  <joint name="fr3_joint4" type="revolute"><origin rpy="1.5707963 0 0" xyz="0.0825 0 0"/><parent link="fr3_link3"/><child link="fr3_link4"/><axis xyz="0 0 1"/><limit lower="-3.0" upper="-0.1" velocity="2"/></joint>
  <joint name="fr3_joint5" type="revolute"><origin rpy="-1.5707963 0 0" xyz="-0.0825 0.384 0"/><parent link="fr3_link4"/><child link="fr3_link5"/><axis xyz="0 0 1"/><limit lower="-2.8" upper="2.8" velocity="2"/></joint>
  <joint name="fr3_joint6" type="revolute"><origin rpy="1.5707963 0 0" xyz="0 0 0"/><parent link="fr3_link5"/><child link="fr3_link6"/><axis xyz="0 0 1"/><limit lower="0.4" upper="4.6" velocity="2"/></joint>
  <joint name="fr3_joint7" type="revolute"><origin rpy="1.5707963 0 0" xyz="0.088 0 0"/><parent link="fr3_link6"/><child link="fr3_link7"/><axis xyz="0 0 1"/><limit lower="-3.0" upper="3.0" velocity="2"/></joint>
  <joint name="fr3_joint8" type="fixed"><origin rpy="0 0 0" xyz="0 0 0.107"/><parent link="fr3_link7"/><child link="fr3_link8"/></joint>
  <joint name="fr3_hand_joint" type="fixed"><origin rpy="0 0 -0.7853982" xyz="0 0 0"/><parent link="fr3_link8"/><child link="fr3_hand"/></joint>
  <joint name="fr3_finger_joint1" type="prismatic"><origin rpy="0 0 0" xyz="0 0 0.0584"/><parent link="fr3_hand"/><child link="fr3_leftfinger"/><axis xyz="0 1 0"/><limit lower="0" upper="0.04" velocity="0.2"/></joint>
  <joint name="fr3_finger_joint2" type="prismatic"><origin rpy="0 0 0" xyz="0 0 0.0584"/><parent link="fr3_hand"/><child link="fr3_rightfinger"/><axis xyz="0 -1 0"/><limit lower="0" upper="0.04" velocity="0.2"/></joint>
</robot>"""


@pytest.fixture(scope="module")
def urdf(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("urdf") / "arm.urdf"
    p.write_text(_URDF)
    return p


def test_web_chain_lists_parents_first_and_folds_undrawn_links(urdf):
    chain = rec.web_chain(urdf)
    assert [c["name"] for c in chain] == rec.LINKS
    seen = set()
    for c in chain:
        assert c["parent"] is None or c["parent"] in seen
        seen.add(c["name"])
    hand = next(c for c in chain if c["name"] == "fr3_hand")
    assert hand["parent"] == "fr3_link7" and hand["type"] == "fixed"  # link8 is not drawn
    assert hand["position"] == pytest.approx([0, 0, 0.107])
    assert [c["channel"] for c in chain] == [None, 0, 1, 2, 3, 4, 5, 6, None, 7, 8]


def test_web_chain_reproduces_the_urdf_forward_kinematics(urdf):
    chain = rec.web_chain(urdf)
    rng = np.random.default_rng(0)
    left, right = (kin.load_chain(urdf, "base", t) for t in ("fr3_leftfinger", "fr3_rightfinger"))
    for _ in range(20):
        q = np.concatenate([rng.uniform(-2, 2, 7), rng.uniform(0, 0.04, 2)])
        poses = rec.chain_poses(chain, q)
        want = left.link_transforms(np.append(q[:7], q[7])) | right.link_transforms(np.append(q[:7], q[8]))
        for name in rec.LINKS:
            assert np.allclose(poses[name], want[name], atol=1e-9), name


def test_quantize_round_trip_is_within_half_a_step():
    rng = np.random.default_rng(1)
    q = np.concatenate([rng.uniform(-4.6, 4.6, (5, 7)), rng.uniform(0, 0.04, (5, 2))], -1)
    quat = rng.normal(size=(5, 4))
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    cube = np.concatenate([rng.uniform(-1, 1, (5, 3)), quat], -1)  # x y z, w x y z
    back = rec.dequantize(rec.quantize(q, cube))
    assert rec.quantize(q, cube).dtype == np.int16
    assert np.abs(back[:, :9] - q).max() <= 1.0001e-4
    assert np.abs(back[:, 9:12] - cube[:, :3]).max() <= 0.5001e-4
    assert np.allclose(back[:, 12:15], cube[:, 4:], atol=2e-5)  # x y z
    assert np.allclose(back[:, 15], cube[:, 3], atol=2e-5)  # w last
    assert len(rec.CHANNEL_SCALES) == rec.CHANNELS == 16


def test_quantize_clips_instead_of_wrapping():
    q = np.zeros((1, 9))
    cube = np.array([[9.0, -9.0, 0.0, 1.0, 0.0, 0.0, 0.0]])
    out = rec.quantize(q, cube)
    assert out[0, 9] == 32767 and out[0, 10] == -32767


def test_continuous_quats_removes_sign_flips():
    q = np.array([[[0.0, 0.0, 0.0, 1.0]], [[0.0, 0.0, 0.01, -0.99995]], [[0.0, 0.0, 0.02, 0.9998]]])
    out = rec.continuous_quats(q)
    assert (np.sum(out[1:] * out[:-1], axis=-1) > 0).all()
    assert np.allclose(np.abs(out), np.abs(q))


def test_pick_stages_keeps_first_and_last_and_spreads_over_the_rise():
    its = np.arange(0, 1001, 50)
    rate = np.clip((its - 200) / 400, 0, 1)  # flat, rises between 200 and 600, flat
    idx = rec.pick_stages(its, rate, 7)
    assert idx[0] == 0 and idx[-1] == len(its) - 1
    assert idx == sorted(set(idx)) and len(idx) == 7
    assert 2 in idx  # the "early" stage: iteration 100, halfway to the first success at 250
    assert [round(float(rate[i]), 3) for i in idx[2:6]] == [0.25, 0.375, 0.625, 0.75]  # nearest to 20/40/60/80 %


def test_pick_stages_prefers_the_checkpoint_closest_to_each_level():
    its = np.arange(0, 301, 25)
    rate = np.array([0, 0, 0, 0, 0.02, 0.2, 0.35, 0.58, 0.6, 0.69, 0.92, 1.0, 1.0])
    idx = rec.pick_stages(its, rate, 7)
    assert [float(rate[i]) for i in idx] == [0, 0, 0.2, 0.35, 0.6, 0.69, 1.0]
    assert its[idx[1]] == 50  # halfway to iteration 100, the first success


def test_pick_stages_with_a_jumpy_curve_and_with_few_checkpoints():
    its = np.arange(0, 501, 50)
    rate = (its >= 300).astype(float)
    idx = rec.pick_stages(its, rate, 5)
    assert idx[0] == 0 and idx[-1] == 10 and len(idx) == 5 and idx == sorted(set(idx))
    assert 3 in idx and (5 in idx or 6 in idx)  # the early stage and the jump
    assert rec.pick_stages(np.array([0, 50, 100]), np.array([0, 0.5, 1.0]), 6) == [0, 1, 2]


def test_smooth_keeps_length_and_constant_signals():
    assert np.allclose(rec.smooth(np.full(10, 2.5), 5), 2.5)
    assert len(rec.smooth(np.arange(7.0), 3)) == 7
    assert rec.smooth(np.array([0.0, 3.0, 0.0]), 3)[1] == pytest.approx(1.0)


def test_reward_prefers_reaching_then_lifting_then_the_target():
    z = np.zeros((1, 8))
    v = np.zeros((1, 7))
    target = np.array([[0.5, 0.0, 0.4]])
    on_table = np.array([[0.5, 0.0, 0.025]])

    def total(tcp, cube):
        return float(task.total_reward(task.reward_terms(np, np.array([tcp]), cube, target, z, z, v), 0)[0])

    far = total([0.3, 0.3, 0.5], on_table)
    touching = total([0.5, 0.0, 0.03], on_table)
    lifted = total([0.5, 0.0, 0.2], np.array([[0.5, 0.0, 0.2]]))
    at_target = total([0.5, 0.0, 0.4], target)
    assert far < touching < lifted < at_target
    terms = task.reward_terms(np, np.array([[0.5, 0.0, 0.03]]), on_table, target, z, z, v)
    assert terms["lift"][0] == 0 and terms["goal"][0] == 0  # nothing for the target while the cube is on the table


def test_penalties_grow_after_the_curriculum_step():
    a, b = np.ones((1, 8)), np.zeros((1, 8))
    v = np.ones((1, 7))
    p = np.array([[0.5, 0.0, 0.025]])
    terms = task.reward_terms(np, p, p, p, a, b, v)
    early = task.total_reward(terms, 100)[0]
    late = task.total_reward(terms, task.PENALTY_CURRICULUM["afterPolicySteps"] + 1)[0]
    assert late < early
    assert task.penalty_weight(0) == -1e-4 and task.penalty_weight(10**6) == -1e-1


def test_success_needs_the_cube_at_the_target_for_the_whole_hold():
    steps, hold = task.EPISODE_STEPS, task.SUCCESS_HOLD_STEPS
    d = np.full((steps, 3), 0.01)
    d[: steps - hold, 1] = 0.5  # arrives exactly when the hold window starts
    d[-3, 2] = 0.06  # slips out briefly inside the window
    assert task.episode_success(np, d).tolist() == [True, True, False]
    assert task.EPISODE_STEPS == 250 and hold == 25
