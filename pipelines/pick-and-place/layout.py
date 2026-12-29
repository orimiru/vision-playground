"""Scene layout shared by the simulation worker, the pipeline and the tests (pure data + small
helpers; no simulator imports). World frame: robot base at the origin on the table top (z = 0),
x forward, y left, z up; metres."""

from __future__ import annotations

import numpy as np

TABLE = {"center": [0.38, 0.0, -0.02], "size": [1.10, 1.30, 0.04]}
WORKSPACE = (0.34, 0.68, -0.23, 0.23)  # x0, x1, y0, y1 of the pick area the camera searches

BIN_INNER = 0.26
BIN_WALL = 0.008
BIN_HEIGHT = 0.045
BIN_FLOOR = 0.006
BINS = {"left": [0.45, 0.43], "right": [0.45, -0.43]}  # centre x, y
BIN_SLOTS = [(-0.058, -0.058), (0.058, 0.058), (0.058, -0.058), (-0.058, 0.058)]

CAMERA = {
    "position": [0.80, 0.0, 0.98],
    "target": [0.51, 0.0, 0.0],
    "up": [-1.0, 0.0, 0.0],
    "width": 640,
    "height": 480,
    "fx": 900.0,
}

Q_OBSERVE = [1.35, -0.60, 0.0, -2.25, 0.0, 1.65, 0.785]  # arm swung over the left bin, out of the camera's view
Q_REST = [0.0, -0.45, 0.0, -2.20, 0.0, 1.75, 0.785]  # null-space preference while reaching
GRIPPER_OPEN = 0.04  # per finger

PHYSICS_HZ = 240
RECORD_EVERY = 8  # → 30 recorded frames per simulated second


def bin_slabs(center: list[float]) -> list[tuple[list[float], list[float]]]:
    """(centre xyz, size xyz) of the five slabs of one open-top bin standing on the table."""
    cx, cy = center
    outer = BIN_INNER + 2 * BIN_WALL
    off = BIN_INNER / 2 + BIN_WALL / 2
    wall_z = BIN_HEIGHT / 2
    return [
        ([cx, cy, BIN_FLOOR / 2], [outer, outer, BIN_FLOOR]),
        ([cx + off, cy, wall_z], [BIN_WALL, outer, BIN_HEIGHT]),
        ([cx - off, cy, wall_z], [BIN_WALL, outer, BIN_HEIGHT]),
        ([cx, cy + off, wall_z], [BIN_INNER, BIN_WALL, BIN_HEIGHT]),
        ([cx, cy - off, wall_z], [BIN_INNER, BIN_WALL, BIN_HEIGHT]),
    ]


def camera_pose_cv() -> np.ndarray:
    """4×4 pose of the camera in the world, computer-vision axes (x right, y down, z forward)."""
    eye, target, up = (np.array(CAMERA[k], dtype=float) for k in ("position", "target", "up"))
    fwd = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    t = np.eye(4)
    t[:3, :3] = np.column_stack([right, down, fwd])
    t[:3, 3] = eye
    return t


def intrinsics() -> np.ndarray:
    w, h, f = CAMERA["width"], CAMERA["height"], CAMERA["fx"]
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])


def in_bin(xyz: np.ndarray, name: str) -> bool:
    cx, cy = BINS[name]
    half = BIN_INNER / 2
    return bool(abs(xyz[0] - cx) < half and abs(xyz[1] - cy) < half and xyz[2] < BIN_HEIGHT + 0.06)


def true_class(obj: dict, rule: dict) -> str:
    if rule["by"] == "color":
        return obj["color"]
    if rule["by"] == "shape":
        return obj["shape"]
    return "large" if max(obj["size"][:2]) > rule["threshold"] else "small"
