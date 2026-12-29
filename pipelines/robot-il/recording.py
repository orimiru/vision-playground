"""Compact recordings for the web viewer. Pure numpy.

Instead of the pose of every robot link per frame, the site gets the 9 joint positions and the
cube's pose (16 int16 numbers per frame) plus the robot's link tree; the browser computes the
link poses by forward kinematics — still only a replay of recorded numbers.
"""

from __future__ import annotations

import kinematics
import numpy as np

LINKS = [f"fr3_link{i}" for i in range(8)] + ["fr3_hand", "fr3_leftfinger", "fr3_rightfinger"]
STRIDE = 16  # per frame: 7 arm joints, 2 fingers, cube x y z, cube quaternion x y z w
ARM_SCALE, FINGER_SCALE, POS_SCALE, QUAT_SCALE = 1e-4, 1e-5, 5e-5, 1 / 32767
PUBLISH_EVERY = 2  # recorded 30 Hz → published 15 Hz
FPS = 15


def encode(rec_q: np.ndarray, rec_cube: np.ndarray) -> np.ndarray:
    """rec_q [F, 9] (rad, m), rec_cube [F, 7] (x y z, quaternion w x y z) → int16 [F', 16] at 15 Hz."""
    sel = np.unique(np.concatenate([np.arange(0, len(rec_q), PUBLISH_EVERY), [len(rec_q) - 1]]))
    q, c = rec_q[sel].astype(np.float64), rec_cube[sel].astype(np.float64)
    quat = c[:, [4, 5, 6, 3]] / np.linalg.norm(c[:, 3:], axis=1, keepdims=True)
    for f in range(1, len(quat)):  # q ≡ −q: keep consecutive frames on the same side
        if quat[f] @ quat[f - 1] < 0:
            quat[f] *= -1
    out = np.concatenate(
        [q[:, :7] / ARM_SCALE, q[:, 7:] / FINGER_SCALE, c[:, :3] / POS_SCALE, quat / QUAT_SCALE], axis=1
    )
    return np.clip(np.round(out), -32767, 32767).astype(np.int16)


def decode(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of encode: (q [F, 9], cube [F, 7] as x y z qx qy qz qw)."""
    f = frames.astype(np.float64)
    q = np.concatenate([f[:, :7] * ARM_SCALE, f[:, 7:9] * FINGER_SCALE], axis=1)
    return q, np.concatenate([f[:, 9:12] * POS_SCALE, f[:, 12:] * QUAT_SCALE], axis=1)


def link_tree(chains: list[kinematics.Chain], dof_of_joint: dict[str, int]) -> list[dict]:
    """The published links as a tree for forward kinematics in the browser. For each link:
    parent (index into the list, −1 = world), `origin` = pose of the link's joint frame in the
    parent link frame (x y z, quaternion x y z w; fixed joints in between are folded in),
    joint `type`, `axis` and `dof` (index into the 9 recorded joint values, −1 if fixed)."""
    out: list[dict] = []
    index: dict[str, int] = {}
    for chain in chains:
        parent, acc = -1, np.eye(4)
        for j in chain.joints:
            acc = acc @ j.origin
            if j.child in index:
                parent, acc = index[j.child], np.eye(4)
                continue
            if j.child not in LINKS:
                if j.kind != "fixed":
                    raise ValueError(f"movable joint {j.name} leads to an unpublished link")
                continue
            w, x, y, z = kinematics.matrix_to_quat(acc[:3, :3])
            index[j.child] = len(out)
            out.append(
                {
                    "name": j.child,
                    "parent": parent,
                    "origin": [*(float(v) for v in acc[:3, 3]), float(x), float(y), float(z), float(w)],
                    "type": j.kind,
                    "axis": [float(v) for v in j.axis],
                    "dof": dof_of_joint.get(j.name, -1) if j.kind != "fixed" else -1,
                }
            )
            parent, acc = index[j.child], np.eye(4)
    return out


def tree_fk(tree: list[dict], q: np.ndarray) -> np.ndarray:
    """Reference implementation of what the browser does: link poses [L, 7] (x y z qx qy qz qw)."""
    mats: list[np.ndarray] = []
    out = np.zeros((len(tree), 7))
    for i, link in enumerate(tree):
        o = link["origin"]
        t = kinematics.transform(np.array(o[:3]), kinematics.quat_to_matrix(np.array([o[6], o[3], o[4], o[5]])))
        if link["type"] == "revolute":
            t = t @ kinematics.transform(
                np.zeros(3), kinematics.axis_angle_matrix(np.array(link["axis"]), q[link["dof"]])
            )
        elif link["type"] == "prismatic":
            t = t @ kinematics.transform(np.array(link["axis"]) * q[link["dof"]], np.eye(3))
        t = (mats[link["parent"]] if link["parent"] >= 0 else np.eye(4)) @ t
        mats.append(t)
        w, x, y, z = kinematics.matrix_to_quat(t[:3, :3])
        out[i] = [*t[:3, 3], x, y, z, w]
    return out


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson score interval for a success rate measured on n episodes."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(max(0.0, c - h)), float(min(1.0, c + h))
