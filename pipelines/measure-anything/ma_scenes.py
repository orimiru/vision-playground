"""Definitions of the synthetic planar scenes and the virtual camera (ground truth)."""

from __future__ import annotations

import numpy as np
from ma_render import Camera, FlatObject, Scene, look_at, roll, sheet_layout

WIDTH, HEIGHT = 1600, 1200
K_TRUE = np.array([[1240.0, 0, 806.0], [0, 1240.0, 594.0], [0, 0, 1]])
DIST_TRUE = np.array([-0.13, 0.04, 0.0008, -0.0005, 0.0])

CHESS_COLS, CHESS_ROWS, CHESS_SQUARE = 9, 6, 30.0  # inner corners, mm


def camera(eye, target, roll_deg: float = 0.0) -> Camera:
    r, t = roll(*look_at(eye, target), roll_deg)
    return Camera(WIDTH, HEIGHT, K_TRUE.copy(), DIST_TRUE.copy(), r, t)


def calibration_cameras() -> list[Camera]:
    """Twelve hand-held-like views of the chessboard, covering the frame corners."""
    rng = np.random.default_rng(7)
    cams = []
    for i in range(12):
        az, tilt = np.deg2rad(i * 30 + rng.uniform(-10, 10)), np.deg2rad(rng.uniform(5, 38))
        dist = rng.uniform(430, 600)
        eye = dist * np.array([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), np.cos(tilt)])
        target = np.r_[rng.uniform(-70, 70, 2), 0.0]
        cams.append(camera(eye + target, target, roll_deg=rng.uniform(-25, 25) + 90 * (i % 2)))
    return cams


def _sheet(name, w, h, marker, margin, cx, cy, angle, label) -> FlatObject:
    return FlatObject(
        name,
        w,
        h,
        cx,
        cy,
        angle,
        "marker-sheet",
        {"marker": marker, "layout": sheet_layout(w, h, marker, margin), "label": label},
    )


def _ref(rid, kind, ja, en, pts, true) -> dict:
    return {
        "id": rid,
        "kind": kind,
        "label": {"ja": ja, "en": en},
        "world": np.asarray(pts).tolist(),
        "true": float(true),
    }


def desk() -> tuple[Scene, Camera, dict]:
    sheet = _sheet("reference-sheet", 297, 210, 45, 12, -330, -120, 6, "ORIMIRU REF")
    paper = FlatObject("a4-paper", 210, 297, 60, 20, -14, "paper")
    card = FlatObject("card", 85.6, 54.0, 300, -200, 25, "card")
    ruler = FlatObject("ruler", 320, 32, -250, 200, -4, "ruler", {"margin": 10, "length": 300})
    box = FlatObject("box", 320, 230, 430, 120, 8, "box")
    scene = Scene(
        "desk",
        "wood",
        [sheet, paper, card, ruler, box],
        extent=(-700, -350, 700, 350),
        below="carpet",
        light_xy=(-150, 100),
        light_sigma=800,
        seed=11,
    )
    cam = camera((50, -650, 770), (0, -35, 0), roll_deg=-2)
    c, p, b = card.corners(), paper.corners(), box.corners()
    tick = ruler.to_world([[10, 0], [310, 0]])
    refs = [
        _ref("card-long", "length", "カードの長辺", "Card, long edge", c[[0, 1]], 85.6),
        _ref("card-short", "length", "カードの短辺", "Card, short edge", c[[1, 2]], 54.0),
        _ref("a4-long", "length", "A4用紙の長辺", "A4 sheet, long edge", p[[1, 2]], 297.0),
        _ref("a4-diagonal", "length", "A4用紙の対角線", "A4 sheet, diagonal", p[[0, 2]], float(np.hypot(210, 297))),
        _ref("ruler-300", "length", "定規の0〜30cm", "Ruler, 0–30 cm", tick, 300.0),
        _ref("box-long", "length", "箱の長辺", "Box, long edge", b[[0, 1]], 320.0),
        _ref("a4-area", "area", "A4用紙の面積", "A4 sheet, area", p, 210.0 * 297.0),
        _ref("box-area", "area", "箱の底面積", "Box footprint, area", b, 320.0 * 230.0),
    ]
    return scene, cam, {"sheet": sheet, "references": refs}


def floor() -> tuple[Scene, Camera, dict]:
    sheet = _sheet("reference-sheet", 420, 297, 90, 20, -450, -200, -8, "ORIMIRU REF")
    parcel = FlatObject("parcel", 600, 400, 350, 150, 15, "box")
    tape = FlatObject("tape", 1000, 48, -100, 1100, 3, "tape")
    paper = FlatObject("a4-paper", 210, 297, -650, 500, 30, "paper")
    scene = Scene("floor", "tile", [sheet, parcel, tape, paper], light_xy=(200, 600), light_sigma=2200, seed=23)
    cam = camera((0, -1500, 1450), (0, 300, 0), roll_deg=1.5)
    b, p, t = parcel.corners(), paper.corners(), tape.corners()
    tiles = np.array([[902.5, -297.5], [902.5, 602.5]])  # grout-line centres, 3 tiles apart
    refs = [
        _ref("parcel-long", "length", "荷物の長辺", "Parcel, long edge", b[[0, 1]], 600.0),
        _ref("parcel-short", "length", "荷物の短辺", "Parcel, short edge", b[[1, 2]], 400.0),
        _ref("tape-1m", "length", "テープの長さ（1 m）", "Tape strip (1 m)", t[[3, 2]], 1000.0),
        _ref("a4-long", "length", "A4用紙の長辺", "A4 sheet, long edge", p[[1, 2]], 297.0),
        _ref("tiles-3", "length", "タイル3枚分（目地の中心）", "Three tiles (grout centres)", tiles, 900.0),
        _ref("parcel-area", "area", "荷物の底面積", "Parcel footprint, area", b, 600.0 * 400.0),
    ]
    return scene, cam, {"sheet": sheet, "references": refs}


SCENES = {"desk": desk, "floor": floor}
