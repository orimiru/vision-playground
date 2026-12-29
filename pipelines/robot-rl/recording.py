"""Pure helpers that turn evaluation rollouts into the compact web recording (numpy only; no
simulator, no GPU). Unit-tested in tests/test_robot_rl.py.

The web page gets joint positions, not link poses: it computes where every link is from the
kinematic chain exported here (forward kinematics — plain geometry of the arm, no physics).
"""

from __future__ import annotations

from pathlib import Path

import kinematics
import numpy as np

LINKS = [f"fr3_link{i}" for i in range(8)] + ["fr3_hand", "fr3_leftfinger", "fr3_rightfinger"]
JOINT_CHANNELS = [f"fr3_joint{i}" for i in range(1, 8)] + ["fr3_finger_joint1", "fr3_finger_joint2"]
# int16 value × scale = physical value. 9 joint channels, then the cube: x y z, quaternion x y z w.
CHANNEL_SCALES = [2e-4] * 7 + [2e-6] * 2 + [1e-4] * 3 + [1 / 32767] * 4
CHANNELS = len(CHANNEL_SCALES)


def web_chain(urdf: Path | str) -> list[dict]:
    """One entry per drawn link, parents first: where the link's frame sits in its parent's frame
    (`position`, `quaternion` x y z w) and how the joint moves it (`type`, `axis`, `channel`).
    Fixed joints through links that are not drawn are folded into the next drawn link."""
    out: dict[str, dict] = {}
    for tip in ("fr3_leftfinger", "fr3_rightfinger"):
        chain = kinematics.load_chain(urdf, "base", tip)
        parent, pending = None, np.eye(4)
        for j in chain.joints:
            if j.kind != "fixed" and not np.allclose(pending, np.eye(4)) and j.child not in LINKS:
                raise ValueError(f"movable joint {j.name} leads to a link that is not drawn")
            pending = pending @ j.origin
            if j.child not in LINKS:
                if j.kind != "fixed":
                    raise ValueError(f"movable joint {j.name} leads to a link that is not drawn")
                continue
            w, x, y, z = kinematics.matrix_to_quat(pending[:3, :3])
            entry = {
                "name": j.child,
                "parent": parent,
                "position": [float(v) for v in pending[:3, 3]],
                "quaternion": [float(x), float(y), float(z), float(w)],
                "type": j.kind,
                "axis": [float(v) for v in j.axis],
                "channel": JOINT_CHANNELS.index(j.name) if j.kind != "fixed" else None,
            }
            out.setdefault(j.child, entry)
            parent, pending = j.child, np.eye(4)
    return [out[name] for name in LINKS]


def _quat_matrix(q_xyzw) -> np.ndarray:
    x, y, z, w = q_xyzw
    return kinematics.quat_to_matrix(np.array([w, x, y, z]))


def chain_poses(chain: list[dict], joints: np.ndarray) -> dict[str, np.ndarray]:
    """4×4 pose of every link in the robot base frame for one joint vector (reference
    implementation of what the web page does)."""
    poses: dict[str, np.ndarray] = {}
    for link in chain:
        t = np.eye(4) if link["parent"] is None else poses[link["parent"]].copy()
        t = t @ kinematics.transform(np.array(link["position"]), _quat_matrix(link["quaternion"]))
        if link["type"] == "revolute":
            rot = kinematics.axis_angle_matrix(np.array(link["axis"]), joints[link["channel"]])
            t = t @ kinematics.transform(np.zeros(3), rot)
        elif link["type"] == "prismatic":
            t = t @ kinematics.transform(np.array(link["axis"]) * joints[link["channel"]], np.eye(3))
        poses[link["name"]] = t
    return poses


def continuous_quats(quat: np.ndarray) -> np.ndarray:
    """[frames, …, 4]: flip signs so consecutive quaternions never jump to the antipode (q ≡ −q)."""
    quat = quat.copy()
    for f in range(1, len(quat)):
        flip = np.sum(quat[f] * quat[f - 1], axis=-1) < 0
        quat[f][flip] *= -1
    return quat


def quantize(q: np.ndarray, cube_wxyz: np.ndarray) -> np.ndarray:
    """q [..., 9] joint positions and cube [..., 7] (x y z, quaternion w x y z) → int16 [..., 16]."""
    cube = np.concatenate([cube_wxyz[..., :3], cube_wxyz[..., 4:], cube_wxyz[..., 3:4]], axis=-1)
    values = np.concatenate([q, cube], axis=-1) / np.array(CHANNEL_SCALES)
    return np.clip(np.round(values), -32767, 32767).astype(np.int16)


def dequantize(rec: np.ndarray) -> np.ndarray:
    return rec.astype(np.float64) * np.array(CHANNEL_SCALES)


def pick_stages(iterations: np.ndarray, success_rate: np.ndarray, count: int) -> list[int]:
    """Indices of the checkpoints to replay, chosen by rule from the curve alone:
    the first (untrained) and the last (trained); one "early" checkpoint halfway (in iterations)
    to the first checkpoint that succeeded at all — the behaviour changes there long before the
    success rate does; and for evenly spaced success levels in between, the checkpoint around the
    first crossing whose rate is closest to the level. Sorted, unique."""
    n = len(iterations)
    if n <= count:
        return list(range(n))
    lo, hi = float(success_rate[0]), float(success_rate[-1])
    picked = {0, n - 1}
    above = np.nonzero(success_rate > lo)[0]
    if len(above) and above[0] > 1:
        half = iterations[0] + (iterations[above[0]] - iterations[0]) / 2
        picked.add(int(np.argmin(np.abs(iterations - half))))
    levels = count - len(picked)
    for k in range(1, levels + 1):
        level = lo + (hi - lo) * k / (levels + 1)
        reached = np.nonzero(success_rate >= level)[0]
        i = int(reached[0]) if len(reached) else n - 1
        if i > 0 and abs(success_rate[i - 1] - level) < abs(success_rate[i] - level):
            i -= 1
        picked.add(i)
    # a jumpy curve gives duplicates: fill with checkpoints spread evenly in iteration number
    for i in np.linspace(0, n - 1, count).round().astype(int):
        if len(picked) >= count:
            break
        picked.add(int(i))
    return sorted(picked)


def smooth(values: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average with shrinking windows at the ends (same length as the input)."""
    values = np.asarray(values, dtype=np.float64)
    out = np.empty_like(values)
    half = window // 2
    for i in range(len(values)):
        out[i] = values[max(0, i - half) : i + half + 1].mean()
    return out
