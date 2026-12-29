"""Serial-chain kinematics from a URDF: forward kinematics, Jacobian, damped-least-squares
inverse kinematics and joint-space trajectories. Pure numpy — no simulator needed.

Conventions: metres, radians; 4×4 homogeneous transforms map child-frame points into the
parent frame (T_world_link); quaternions are (w, x, y, z).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def rpy_matrix(rpy: np.ndarray) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def transform(xyz: np.ndarray, rot: np.ndarray) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = rot, xyz
    return t


def axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = axis / np.linalg.norm(axis)
    c, s = np.cos(angle), np.sin(angle)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + s * k + (1 - c) * (k @ k)


def matrix_to_quat(m: np.ndarray) -> np.ndarray:
    """Rotation matrix → unit quaternion (w, x, y, z), w ≥ 0."""
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k]) * 2
        q = np.empty(4)
        q[0] = (m[k, j] - m[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (m[j, i] + m[i, j]) / s
        q[1 + k] = (m[k, i] + m[i, k]) / s
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def rotation_error(r_target: np.ndarray, r_current: np.ndarray) -> np.ndarray:
    """Rotation vector (world frame) that turns r_current into r_target."""
    q = matrix_to_quat(r_target @ r_current.T)
    n = np.linalg.norm(q[1:])
    if n < 1e-12:
        return np.zeros(3)
    return q[1:] / n * 2 * np.arctan2(n, q[0])


def top_down_rotation(yaw: float) -> np.ndarray:
    """Tool frame pointing straight down (tool z = −world z), fingers closing along the
    direction at `yaw` from world x (tool y = closing axis)."""
    c, s = np.cos(yaw), np.sin(yaw)
    y_axis = np.array([c, s, 0.0])
    z_axis = np.array([0.0, 0.0, -1.0])
    return np.column_stack([np.cross(y_axis, z_axis), y_axis, z_axis])


@dataclass(frozen=True)
class Joint:
    name: str
    kind: str  # revolute | prismatic | fixed
    parent: str
    child: str
    origin: np.ndarray  # 4×4, child joint frame in the parent link frame
    axis: np.ndarray
    lower: float
    upper: float
    velocity: float


@dataclass(frozen=True)
class Chain:
    """The joints from `base` to `tip`, in order; `q` covers only the movable ones."""

    joints: tuple[Joint, ...]

    @property
    def movable(self) -> tuple[Joint, ...]:
        return tuple(j for j in self.joints if j.kind != "fixed")

    @property
    def lower(self) -> np.ndarray:
        return np.array([j.lower for j in self.movable])

    @property
    def upper(self) -> np.ndarray:
        return np.array([j.upper for j in self.movable])

    @property
    def velocity_limits(self) -> np.ndarray:
        return np.array([j.velocity for j in self.movable])

    def link_transforms(self, q: np.ndarray) -> dict[str, np.ndarray]:
        """T_base_link for every link on the chain (keyed by child link name)."""
        t, out, i = np.eye(4), {}, 0
        for j in self.joints:
            t = t @ j.origin
            if j.kind == "revolute":
                t = t @ transform(np.zeros(3), axis_angle_matrix(j.axis, q[i]))
                i += 1
            elif j.kind == "prismatic":
                t = t @ transform(j.axis * q[i], np.eye(3))
                i += 1
            out[j.child] = t
        return out

    def fk(self, q: np.ndarray) -> np.ndarray:
        return self.link_transforms(q)[self.joints[-1].child]

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        """6×n geometric Jacobian of the tip in the base frame: rows (v, ω)."""
        t, cols, i = np.eye(4), [], 0
        frames = []
        for j in self.joints:
            t = t @ j.origin
            if j.kind != "fixed":
                frames.append((j, t[:3, 3].copy(), t[:3, :3] @ j.axis))
                step = axis_angle_matrix(j.axis, q[i]) if j.kind == "revolute" else np.eye(3)
                shift = j.axis * q[i] if j.kind == "prismatic" else np.zeros(3)
                t = t @ transform(shift, step)
                i += 1
        tip = t[:3, 3]
        for j, p, a in frames:
            cols.append(
                np.concatenate([np.cross(a, tip - p), a]) if j.kind == "revolute" else np.concatenate([a, np.zeros(3)])
            )
        return np.column_stack(cols)


def load_chain(urdf: Path | str, base: str, tip: str) -> Chain:
    root = ET.parse(urdf).getroot()
    by_child: dict[str, Joint] = {}
    for e in root.findall("joint"):
        o = e.find("origin")
        xyz = np.fromstring(o.get("xyz", "0 0 0"), sep=" ") if o is not None else np.zeros(3)
        rpy = np.fromstring(o.get("rpy", "0 0 0"), sep=" ") if o is not None else np.zeros(3)
        ax, lim = e.find("axis"), e.find("limit")
        kind = {"continuous": "revolute"}.get(e.get("type"), e.get("type"))
        j = Joint(
            name=e.get("name"),
            kind=kind,
            parent=e.find("parent").get("link"),
            child=e.find("child").get("link"),
            origin=transform(xyz, rpy_matrix(rpy)),
            axis=np.fromstring(ax.get("xyz"), sep=" ") if ax is not None else np.array([0.0, 0.0, 1.0]),
            lower=float(lim.get("lower", -np.pi)) if lim is not None else -np.pi,
            upper=float(lim.get("upper", np.pi)) if lim is not None else np.pi,
            velocity=float(lim.get("velocity", 1.0)) if lim is not None else 1.0,
        )
        by_child[j.child] = j
    joints, link = [], tip
    while link != base:
        if link not in by_child:
            raise ValueError(f"link {link!r} is not below {base!r} in {urdf}")
        joints.append(by_child[link])
        link = by_child[link].parent
    return Chain(tuple(reversed(joints)))


def solve_ik(
    chain: Chain,
    target: np.ndarray,
    q0: np.ndarray,
    *,
    rest: np.ndarray | None = None,
    iterations: int = 200,
    damping: float = 0.05,
    pos_tol: float = 2e-4,
    rot_tol: float = 2e-3,
    limit_margin: float = 0.03,
) -> tuple[np.ndarray, bool]:
    """Damped least squares with joint limits and a null-space pull towards `rest`.

    Returns (q, converged). Converged means position within pos_tol (m) and orientation
    within rot_tol (rad) while every joint stays `limit_margin` inside its limits.
    """
    lo, hi = chain.lower + limit_margin, chain.upper - limit_margin
    q = np.clip(np.asarray(q0, dtype=float), lo, hi)
    n = len(q)
    for _ in range(iterations):
        t = chain.fk(q)
        err = np.concatenate([target[:3, 3] - t[:3, 3], rotation_error(target[:3, :3], t[:3, :3])])
        if np.linalg.norm(err[:3]) < pos_tol and np.linalg.norm(err[3:]) < rot_tol:
            return q, True
        jac = chain.jacobian(q)
        jj = jac @ jac.T + damping**2 * np.eye(6)
        pinv = jac.T @ np.linalg.inv(jj)
        dq = pinv @ err
        if rest is not None:
            dq += (np.eye(n) - np.linalg.pinv(jac) @ jac) @ (0.05 * (rest - q))  # exact null space: no task error
        step = np.max(np.abs(dq))
        if step > 0.2:
            dq *= 0.2 / step
        q = np.clip(q + dq, lo, hi)
    t = chain.fk(q)
    ok = (
        np.linalg.norm(target[:3, 3] - t[:3, 3]) < pos_tol
        and np.linalg.norm(rotation_error(target[:3, :3], t[:3, :3])) < rot_tol
    )
    return q, bool(ok)


def min_jerk(s: np.ndarray) -> np.ndarray:
    """Smooth 0→1 profile with zero velocity and acceleration at both ends."""
    s = np.clip(s, 0.0, 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def segment_duration(
    q_a: np.ndarray, q_b: np.ndarray, vel_limits: np.ndarray, *, speed: float = 0.35, minimum: float = 0.4
) -> float:
    """Time for a min-jerk move that keeps every joint below `speed` × its velocity limit
    (the profile's peak velocity is 1.875 × the average)."""
    need = 1.875 * np.abs(q_b - q_a) / (speed * vel_limits)
    return float(max(minimum, need.max()))


def joint_segment(q_a: np.ndarray, q_b: np.ndarray, duration: float, dt: float) -> np.ndarray:
    """Min-jerk joint-space interpolation, [steps, n]; the first row is one step after q_a."""
    steps = max(1, int(round(duration / dt)))
    s = min_jerk(np.arange(1, steps + 1) / steps)[:, None]
    return q_a + s * (q_b - q_a)
