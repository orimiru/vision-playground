"""Scene definitions for load-rate: containers, a camera per container, and a loader that
stacks cartons of known size so the true fill rate is known exactly.

All dimensions in metres, container frame of lr_geometry (origin at a floor corner, x along
the length, y along the width, z up, z = 0 is the load floor).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from lr_geometry import Box, Intrinsics
from lr_render import Prim, look_at


@dataclass(frozen=True)
class Container:
    kind: str  # truck | cage | pallet
    length: float
    width: float
    limit: float  # usable load height above the floor
    cell: float  # height-map cell size
    floor_z: float  # height of the load floor above the ground
    # camera A: oblique overview (colour + depth); B, C: depth cameras above opposite corners
    eyes: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
    target: tuple[float, float, float]
    ref_height: float  # height of the upper calibration reference points (0 = floor corners only)
    fx: float  # focal length in pixels of the 640 x 480 depth cameras


CONTAINERS: dict[str, Container] = {
    # 2-tonne flatbed truck: 3.1 x 1.6 m bed, load height limit 1.6 m, gantry camera above the bay
    "truck": Container(
        "truck",
        3.10,
        1.60,
        1.60,
        0.025,
        0.95,
        ((1.95, -3.30, 3.70), (0.45, 0.10, 4.45), (2.65, 1.50, 4.45)),
        (1.20, 0.80, 0.45),
        0.40,
        470.0,
    ),
    # roll cage (roll container): 0.80 x 0.60 m inside, 1.70 m high, ceiling camera
    "cage": Container(
        "cage",
        0.80,
        0.60,
        1.70,
        0.02,
        0.16,
        ((-0.75, -1.75, 2.75), (0.15, 0.05, 3.25), (0.65, 0.55, 3.25)),
        (0.40, 0.30, 0.75),
        1.70,
        640.0,
    ),
    # 1.1 x 1.1 m pallet, stacking limit 1.5 m above the deck, ceiling camera
    "pallet": Container(
        "pallet",
        1.10,
        1.10,
        1.50,
        0.02,
        0.144,
        ((-0.55, -1.75, 2.60), (0.20, 0.10, 3.30), (0.90, 1.00, 3.30)),
        (0.55, 0.55, 0.55),
        0.0,
        640.0,
    ),
}

DEPTH_SIZE = (640, 480)

# carton catalogue: name -> (l, w, h), material, base colour
CARTONS: dict[str, tuple[tuple[float, float, float], str, tuple[float, float, float]]] = {
    "L": ((0.60, 0.40, 0.40), "cardboard", (0.66, 0.50, 0.33)),
    "M": ((0.50, 0.35, 0.30), "cardboard", (0.72, 0.57, 0.39)),
    "S": ((0.40, 0.30, 0.25), "cardboard", (0.62, 0.47, 0.32)),
    "XS": ((0.35, 0.25, 0.20), "cardboard", (0.76, 0.62, 0.44)),
    "W": ((0.45, 0.30, 0.30), "cardboard", (0.86, 0.84, 0.80)),  # white carton
    "T": ((0.53, 0.37, 0.32), "tote", (0.16, 0.33, 0.62)),  # blue returnable crate
    "C": ((0.38, 0.28, 0.34), "cardboard", (0.70, 0.54, 0.36)),  # four of these cover a roll cage floor
}
TYPES_FOR = {
    "truck": ["L", "L", "M", "T", "W", "S"],
    "cage": ["C", "C", "M", "S", "XS", "W"],
    "pallet": ["M", "S", "W", "T", "XS", "L"],
}


# Clearance between neighbouring stacks (m): cartons loaded touching. evaluate.py --gaps tests looser loads.
GAPS = (0.002, 0.005)


def intrinsics(c: Container) -> Intrinsics:
    w, h = DEPTH_SIZE
    return Intrinsics(c.fx, c.fx, w / 2, h / 2, w, h)


def camera(c: Container, index: int) -> tuple[np.ndarray, np.ndarray]:
    """World -> camera (R, t) of camera 0 (A), 1 (B) or 2 (C)."""
    return look_at(c.eyes[index], c.target, up=(0.0, 0.0, 1.0) if index == 0 else (0.0, 1.0, 0.0))


def reference_points(c: Container) -> np.ndarray:
    """Points of the empty container whose position is known from its drawing; the installer
    marks them once in each camera image: the four floor corners and, where the container has
    walls or posts, the four points straight above them at ref_height."""
    base = [(0.0, 0.0), (c.length, 0.0), (c.length, c.width), (0.0, c.width)]
    pts = [(x, y, 0.0) for x, y in base]
    if c.ref_height > 0:
        pts += [(x, y, c.ref_height) for x, y in base]
    return np.array(pts, dtype=np.float64)


# ----------------------------------------------------------------------------- loading


@dataclass
class Item:
    box: Box
    type: str
    stack: int
    level: int
    is_top: bool = False


def load_items(c: Container, rng: np.random.Generator, target_fill: float, style: str = "front") -> list[Item]:
    """Stack cartons into the container until the box volume is close to target_fill of
    length x width x limit. Stacks are rows across the width, filled from x = 0.

    Every upper box lies fully inside the top of the box below it, so no empty space is hidden
    under a visible surface: the true box volume and the volume under the true top surface are
    the same number.
    style "front": tall stacks from the front (x = 0) backwards, the rear left empty.
    style "layer": the whole floor covered first, low.
    """
    types = TYPES_FOR[c.kind]
    gap_lo, gap_hi = GAPS
    wall = 0.012  # clearance to the container edge
    # 1. floor plan: rows of stack positions
    spots: list[dict] = []
    x = wall + rng.uniform(0, 0.006)
    row = 0
    while True:
        tname = types[rng.integers(len(types))]
        (l, w, h), _, _ = CARTONS[tname]  # noqa: E741
        if rng.uniform() < 0.5:
            l, w = w, l  # noqa: E741
        if x + l > c.length - wall:
            fits = [
                (t, d)
                for t in sorted(set(types))
                for d in (CARTONS[t][0][:2], CARTONS[t][0][1::-1])
                if x + d[0] <= c.length - wall and d[1] <= c.width - 2 * wall
            ]
            if not fits:
                break
            tname, (l, w) = fits[rng.integers(len(fits))]  # noqa: E741
            h = CARTONS[tname][0][2]
        if w > c.width - 2 * wall:
            l, w = w, l  # noqa: E741
            if w > c.width - 2 * wall or x + l > c.length - wall:
                continue
        n_fit = int((c.width - 2 * wall + gap_lo) // (w + gap_lo))
        slack = c.width - 2 * wall - n_fit * w
        gaps = rng.uniform(0.6, 1.4, n_fit + 1)
        gaps = gaps / gaps.sum() * slack
        gaps[1:-1] = np.maximum(gaps[1:-1], gap_lo)
        y = wall + gaps[0] * 0.5
        for j in range(n_fit):
            if y + w > c.width - wall:
                break
            spots.append({"cx": x + l / 2, "cy": y + w / 2, "l": l, "w": w, "h": h, "type": tname, "row": row})
            y += w + min(gaps[j + 1], gap_hi)
        x += l + rng.uniform(gap_lo, gap_hi)
        row += 1
    # 2. heights
    capacity = c.length * c.width * c.limit
    want = target_fill * capacity
    n_max = [int((c.limit + 1e-9) // s["h"]) for s in spots]
    counts = [0] * len(spots)
    volume = 0.0
    order = list(range(len(spots)))
    if style == "layer":
        rounds = [order] * max(n_max)
    else:  # front: finish a row (to a random height) before starting the next
        rounds = []
        rows = sorted({s["row"] for s in spots})
        for rw in rows:
            idx = [i for i in order if spots[i]["row"] == rw]
            caps = {i: max(1, int(round(n_max[i] * rng.uniform(0.75, 1.0)))) for i in idx}
            for lvl in range(max(caps.values())):
                rounds.append([i for i in idx if lvl < caps[i]])
    for rnd in rounds:
        for i in rnd:
            if counts[i] >= n_max[i]:
                continue
            v = spots[i]["l"] * spots[i]["w"] * spots[i]["h"]
            if volume + v > want + 0.5 * v:
                continue
            counts[i] += 1
            volume += v
        if volume >= want:
            break
    # 3. boxes
    items: list[Item] = []
    for si, (s, n) in enumerate(zip(spots, counts, strict=True)):
        if n == 0:
            continue
        yaw = float(np.deg2rad(rng.uniform(-0.1, 0.1)))
        swap = s["l"] != CARTONS[s["type"]][0][0]
        for lvl in range(n):
            # box x axis = its long side
            b = Box(
                s["cx"],
                s["cy"],
                yaw + (np.pi / 2 if swap else 0.0),
                *CARTONS[s["type"]][0][:2],
                lvl * s["h"],
                (lvl + 1) * s["h"],
            )
            items.append(Item(b, s["type"], si, lvl, is_top=lvl == n - 1))
        # sometimes one smaller box on top, fully supported
        top = n * s["h"]
        smaller = [
            t
            for t in sorted(set(types))
            if CARTONS[t][0][0] <= max(s["l"], s["w"]) - 0.06 and CARTONS[t][0][1] <= min(s["l"], s["w"]) - 0.04
        ]
        if smaller and rng.uniform() < 0.35:
            t2 = smaller[rng.integers(len(smaller))]
            (l2, w2, h2), _, _ = CARTONS[t2]
            v = l2 * w2 * h2
            if top + h2 <= c.limit + 1e-9 and volume + v <= want + 0.5 * v:
                base_l, base_w = CARTONS[s["type"]][0][:2]
                ox = rng.uniform(-1, 1) * (base_l - l2 - 0.02) / 2
                oy = rng.uniform(-1, 1) * (base_w - w2 - 0.02) / 2
                byaw = yaw + (np.pi / 2 if swap else 0.0)
                cx = s["cx"] + ox * np.cos(byaw) - oy * np.sin(byaw)
                cy = s["cy"] + ox * np.sin(byaw) + oy * np.cos(byaw)
                items[-1].is_top = False
                items.append(Item(Box(cx, cy, byaw, l2, w2, top, top + h2), t2, si, n, is_top=True))
                volume += v
    return items


# ----------------------------------------------------------------------------- primitives


def container_prims(c: Container) -> list[Prim]:
    """Floor, surroundings and walls of the container (everything except the cargo)."""
    L, W = c.length, c.width  # noqa: N806
    g = -c.floor_z
    prims: list[Prim] = [
        Prim(
            (L / 2, W / 2, g - 0.05),
            (60.0, 60.0, 0.05),
            material="ground",
            color=(0.47, 0.47, 0.46),
            seed=11,
            params={"line": (-0.45, -0.45, L + 0.45, W + 0.45, 0.07)},
        ),
    ]
    steel = (0.36, 0.39, 0.42)
    if c.kind == "truck":
        th, gate = 0.04, 0.40
        prims += [
            Prim(
                (L / 2, W / 2, -0.06),
                (L / 2 + th, W / 2 + th, 0.06),
                material="wood",
                color=(0.50, 0.37, 0.25),
                seed=3,
                params={"plank": 0.14},
            ),
            Prim(
                (L / 2, -th / 2, gate / 2 - 0.06),
                (L / 2 + th, th / 2, gate / 2 + 0.06),
                material="metal",
                color=steel,
                seed=4,
            ),
            Prim(
                (L / 2, W + th / 2, gate / 2 - 0.06),
                (L / 2 + th, th / 2, gate / 2 + 0.06),
                material="metal",
                color=steel,
                seed=5,
            ),
            Prim(
                (L + th / 2, W / 2, gate / 2 - 0.06),
                (th / 2, W / 2, gate / 2 + 0.06),
                material="metal",
                color=steel,
                seed=6,
            ),
            Prim((-th / 2, W / 2, 0.30), (th / 2, W / 2, 0.42), material="metal", color=steel, seed=7),
            # chassis under the bed, cab in front, wheels as blocks
            Prim(
                (L / 2 - 0.2, W / 2, (g - 0.12) / 2 - 0.06),
                (L / 2 + 0.1, 0.45, (-g - 0.12) / 2),
                material="metal",
                color=(0.12, 0.12, 0.13),
                seed=8,
            ),
            Prim(
                (-0.95, W / 2, 0.30), (0.80, W / 2 + 0.03, 0.30 - g), material="metal", color=(0.82, 0.83, 0.84), seed=9
            ),
            Prim(
                (-1.15, W / 2, 0.30 - g + 0.01),
                (0.45, W / 2 - 0.12, 0.31),
                material="metal",
                color=(0.78, 0.79, 0.80),
                seed=10,
            ),
        ]
        for wx in (0.55, L - 0.55):
            for wy in (-0.02, W + 0.02):
                prims.append(
                    Prim((wx, wy, g + 0.36), (0.36, 0.11, 0.36), material="metal", color=(0.07, 0.07, 0.07), seed=12)
                )
    elif c.kind == "cage":
        post, bar = 0.016, 0.008
        prims.append(
            Prim(
                (L / 2, W / 2, -0.02),
                (L / 2 + 0.03, W / 2 + 0.03, 0.02),
                material="metal",
                color=(0.30, 0.33, 0.37),
                seed=3,
            )
        )
        for wx in (0.08, L - 0.08):  # castors
            for wy in (0.08, W - 0.08):
                prims.append(
                    Prim(
                        (wx, wy, g / 2 - 0.02),
                        (0.05, 0.02, -g / 2 - 0.02),
                        material="metal",
                        color=(0.08, 0.08, 0.08),
                        seed=12,
                    )
                )
        for px in (-post, L + post):
            for py in (-post, W + post):
                prims.append(
                    Prim((px, py, c.limit / 2), (post, post, c.limit / 2), material="metal", color=steel, seed=4)
                )
        for z in np.arange(0.28, c.limit + 0.01, 0.284):
            prims += [
                Prim((L / 2, W + post, z), (L / 2 + post, bar, bar), material="metal", color=steel, seed=5),
                Prim((-post, W / 2, z), (bar, W / 2 + post, bar), material="metal", color=steel, seed=6),
                Prim((L + post, W / 2, z), (bar, W / 2 + post, bar), material="metal", color=steel, seed=7),
            ]
        for xb in np.arange(0.16, L - 0.01, 0.16):  # vertical wires of the back panel
            prims.append(
                Prim((xb, W + post, c.limit / 2), (0.004, 0.004, c.limit / 2), material="metal", color=steel, seed=8)
            )
    else:  # pallet: deck boards on three bearers
        prims.append(
            Prim(
                (L / 2, W / 2, -0.011),
                (L / 2, W / 2, 0.011),
                material="wood",
                color=(0.66, 0.52, 0.34),
                seed=3,
                params={"plank": 0.1375, "along": "x"},
            )
        )
        for by in (0.06, W / 2, W - 0.06):
            prims.append(
                Prim(
                    (L / 2, by, (g - 0.022) / 2),
                    (L / 2, 0.05, (-g - 0.022) / 2),
                    material="wood",
                    color=(0.56, 0.43, 0.28),
                    seed=4,
                    params={"plank": 9.0},
                )
            )
    return prims


def cargo_prims(items: list[Item], rng: np.random.Generator) -> list[Prim]:
    prims = []
    for n, it in enumerate(items):
        (_, _, _), material, color = CARTONS[it.type]
        b = it.box
        jitter = 1.0 + rng.uniform(-0.06, 0.06)
        col = tuple(float(np.clip(v * jitter, 0, 1)) for v in color)
        params: dict = {}
        if material == "cardboard" and it.is_top and rng.uniform() < 0.6:
            params["label"] = (
                rng.uniform(-0.25, 0.25) * b.l,
                (0.5 if rng.uniform() < 0.5 else -0.5) * b.w * 0.55,
                0.10,
                0.07,
            )
        if it.type == "W":
            params["tape"] = (0.72, 0.60, 0.42)
        prims.append(
            Prim(
                (b.cx, b.cy, (b.z0 + b.z1) / 2),
                (b.l / 2, b.w / 2, (b.z1 - b.z0) / 2 - 0.0008),
                b.yaw,
                material,
                col,
                seed=100 + n,
                params=params,
            )
        )
    return prims


def items_to_json(items: list[Item]) -> list[dict]:
    return [
        asdict(it.box) | {"type": it.type, "stack": it.stack, "level": it.level, "isTop": it.is_top} for it in items
    ]


def boxes_from_json(rows: list[dict]) -> list[Box]:
    return [Box(r["cx"], r["cy"], r["yaw"], r["l"], r["w"], r["z0"], r["z1"]) for r in rows]


# published scenes: id -> (container, seed, target fill, style)
SCENES: dict[str, tuple[str, int, float, str]] = {
    "truck-mid": ("truck", 68, 0.60, "front"),
    "cage-full": ("cage", 10, 0.95, "layer"),
    "pallet-low": ("pallet", 43, 0.30, "layer"),
    "truck-low": ("truck", 48, 0.30, "front"),
}
