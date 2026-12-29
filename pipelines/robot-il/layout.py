"""Task definition shared by the simulation worker, training, the pipeline and the tests.
Pure data + small numpy helpers; no simulator and no torch imports.

Task: one cube lies somewhere in the pick area, at any orientation. Red cubes belong in the
left tray, blue cubes in the right tray. World frame: robot base at the origin on the table
top (z = 0), x forward, y to the robot's left, z up; metres.
"""

from __future__ import annotations

import numpy as np

TABLE = {"center": [0.38, 0.0, -0.02], "size": [1.10, 1.30, 0.04]}
PICK_AREA = (0.38, 0.60, -0.13, 0.13)  # x0, x1, y0, y1: where the cube's centre may start

CUBE = 0.045  # edge length
COLORS = {"red": (0.80, 0.16, 0.14), "blue": (0.13, 0.33, 0.82)}
TRAY_OF = {"red": "left", "blue": "right"}

TRAY_INNER = 0.20
TRAY_WALL = 0.008
TRAY_HEIGHT = 0.035
TRAY_FLOOR = 0.006
TRAYS = {"left": [0.48, 0.33], "right": [0.48, -0.33]}  # centre x, y
TRAY_COLORS = {"left": (0.55, 0.30, 0.29), "right": (0.28, 0.36, 0.56)}  # muted hint of the cube colour

# The camera the policy looks through: fixed, in front of the robot, looking back at the cell.
CAMERA = {"position": [1.20, 0.0, 0.86], "target": [0.47, 0.0, 0.0], "up": [0.0, 0.0, 1.0]}
IMG_W, IMG_H = 160, 120
CAMERA_FX = 168.0  # pixels at IMG_W
RENDER_SCALE = 2  # rendered at 2× and box-filtered down

Q_HOME = [0.0, -0.45, 0.0, -2.20, 0.0, 1.75, 0.785]  # tool at (0.417, 0, 0.456), pointing down
HOME_TCP = [0.44, 0.0, 0.26]
GRIPPER_OPEN = 0.04  # per finger
GRIPPER_CLOSED = 0.010  # per-finger target while squeezing (force-limited, never reached on a cube)
YAW0 = -np.pi / 2  # closing axis of the fingers at hand yaw 0 (the home orientation)

PHYSICS_HZ = 240
CONTROL_EVERY = 24  # → the policy acts 10 times per simulated second
RECORD_EVERY = 8  # → 30 recorded frames per simulated second
CONTROL_DT = CONTROL_EVERY / PHYSICS_HZ
MAX_STEPS = 120  # 12 simulated seconds, then the episode is stopped

# action = where the hand should go next: x, y, z, yaw (rad, relative to home), gripper (1 open, 0 closed)
ACTION_DIM = 5
# proprioception = where the hand is: x, y, z, sin yaw, cos yaw, finger opening (m)
PROPRIO_DIM = 6
ACTION_LOW = np.array([0.25, -0.50, 0.008, -1.0, 0.0])
ACTION_HIGH = np.array([0.72, 0.50, 0.40, 1.0, 1.0])

TEST_SEED0 = 100_000  # test scenes use seeds ≥ this; demonstrations use seeds from 0


def tray_slabs(center: list[float]) -> list[tuple[list[float], list[float]]]:
    """(centre xyz, size xyz) of the five slabs of one open-top tray standing on the table."""
    cx, cy = center
    outer = TRAY_INNER + 2 * TRAY_WALL
    off = TRAY_INNER / 2 + TRAY_WALL / 2
    wall_z = TRAY_HEIGHT / 2
    return [
        ([cx, cy, TRAY_FLOOR / 2], [outer, outer, TRAY_FLOOR]),
        ([cx + off, cy, wall_z], [TRAY_WALL, outer, TRAY_HEIGHT]),
        ([cx - off, cy, wall_z], [TRAY_WALL, outer, TRAY_HEIGHT]),
        ([cx, cy + off, wall_z], [TRAY_INNER, TRAY_WALL, TRAY_HEIGHT]),
        ([cx, cy - off, wall_z], [TRAY_INNER, TRAY_WALL, TRAY_HEIGHT]),
    ]


def camera_pose_cv() -> np.ndarray:
    """4×4 pose of the camera in the world, computer-vision axes (x right, y down, z forward)."""
    eye, target, up = (np.array(CAMERA[k], dtype=float) for k in ("position", "target", "up"))
    fwd = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    t = np.eye(4)
    t[:3, :3] = np.column_stack([right, np.cross(fwd, right), fwd])
    t[:3, 3] = eye
    return t


def intrinsics() -> np.ndarray:
    return np.array([[CAMERA_FX, 0, IMG_W / 2], [0, CAMERA_FX, IMG_H / 2], [0, 0, 1.0]])


def project(p: np.ndarray) -> np.ndarray:
    """World points [..., 3] → pixel coordinates [..., 2] of the policy camera."""
    cam = camera_pose_cv()
    c = (np.asarray(p, dtype=float) - cam[:3, 3]) @ cam[:3, :3]
    k = intrinsics()
    return np.stack([k[0, 0] * c[..., 0] / c[..., 2] + k[0, 2], k[1, 1] * c[..., 1] / c[..., 2] + k[1, 2]], axis=-1)


def sample_scene(seed: int) -> dict:
    """The randomised part of one episode, fully determined by its seed."""
    rng = np.random.default_rng(seed)
    x0, x1, y0, y1 = PICK_AREA
    return {
        "seed": int(seed),
        "color": ("red", "blue")[int(rng.integers(2))],
        "xy": [float(rng.uniform(x0, x1)), float(rng.uniform(y0, y1))],
        "yaw": float(rng.uniform(-np.pi, np.pi)),
        "homeOffset": [float(v) for v in rng.uniform(-0.03, 0.03, size=3)],
    }


def wrap_quarter(yaw: float) -> float:
    """A cube looks the same every 90°: the equivalent yaw in [−45°, 45°)."""
    return float((yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4)


def in_tray(xyz: np.ndarray, name: str) -> bool:
    """Centre inside the tray's inner footprint and resting near its floor."""
    cx, cy = TRAYS[name]
    half = TRAY_INNER / 2
    return bool(abs(xyz[0] - cx) < half and abs(xyz[1] - cy) < half and xyz[2] < TRAY_FLOOR + CUBE / 2 + 0.012)


def judge(color: str, cube_xyz: np.ndarray, max_cube_z: float, finger_gap: float) -> str:
    """Outcome of an episode from the final state (simulator ground truth):
    success | wrong-tray | dropped (was lifted, did not end in a tray) | missed (never lifted) | holding."""
    want = TRAY_OF[color]
    other = "right" if want == "left" else "left"
    released = finger_gap > CUBE + 0.010 or cube_xyz[2] < TRAY_FLOOR + CUBE / 2 + 0.012
    if in_tray(cube_xyz, want) and released:
        return "success"
    if in_tray(cube_xyz, other) and released:
        return "wrong-tray"
    if max_cube_z > CUBE / 2 + 0.03:
        return "holding" if cube_xyz[2] > CUBE / 2 + 0.03 else "dropped"
    return "missed"


def proprio(tcp_xyz: np.ndarray, hand_yaw: float, finger_gap: float) -> np.ndarray:
    return np.array([*tcp_xyz, np.sin(hand_yaw), np.cos(hand_yaw), finger_gap], dtype=np.float32)
