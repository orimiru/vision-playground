"""Synthetic "photos" of flat scenes with exact ground truth (Mode A inputs).

No camera is available to this project, so the planar samples are rendered: a textured
plane carrying printed ArUco markers and flat objects of known size is projected through a
pinhole camera with Brown-Conrady lens distortion, then lit, blurred and given sensor noise.
Everything is procedural (numpy/OpenCV, fixed seeds) — no third-party textures.

World frame: millimetres, plane z = 0, x right, y away from the camera, z up.
Pixels: OpenCV convention (integer pixel centres) throughout this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

ARUCO_DICT = cv2.aruco.DICT_4X4_50
ARUCO_DICT_NAME = "DICT_4X4_50"


@dataclass
class Camera:
    width: int
    height: int
    k: np.ndarray  # 3x3
    dist: np.ndarray  # k1 k2 p1 p2 k3
    r: np.ndarray  # world -> camera rotation
    t: np.ndarray  # world -> camera translation (mm)

    @property
    def centre(self) -> np.ndarray:
        return -self.r.T @ self.t

    def project(self, pts_world: np.ndarray) -> np.ndarray:
        rvec, _ = cv2.Rodrigues(self.r)
        px, _ = cv2.projectPoints(
            np.asarray(pts_world, dtype=np.float64).reshape(-1, 1, 3), rvec, self.t, self.k, self.dist
        )
        return px.reshape(-1, 2)


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> tuple[np.ndarray, np.ndarray]:
    """World->camera (R, t) for a camera at `eye` looking at `target` (x right, y down, z forward)."""
    eye, target = np.asarray(eye, dtype=np.float64), np.asarray(target, dtype=np.float64)
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, np.asarray(up, dtype=np.float64))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    r = np.stack([x, y, z])
    return r, -r @ eye


def roll(r: np.ndarray, t: np.ndarray, deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Rotate the camera about its optical axis."""
    a = np.deg2rad(deg)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return rz @ r, rz @ t


# --------------------------------------------------------------------------- objects


@dataclass
class FlatObject:
    """An axis-aligned w x h (mm) patch placed on the plane with its centre at (cx, cy),
    rotated by `angle` degrees counter-clockwise (seen from above)."""

    name: str
    w: float
    h: float
    cx: float
    cy: float
    angle: float
    kind: str  # paper | card | ruler | box | marker-sheet | marker | tape
    params: dict = field(default_factory=dict)

    def to_world(self, local: np.ndarray) -> np.ndarray:
        """Local patch coords (mm, origin top-left of the patch, y down) -> world (x, y)."""
        local = np.atleast_2d(np.asarray(local, dtype=np.float64))
        lx, ly = local[:, 0] - self.w / 2, self.h / 2 - local[:, 1]
        a = np.deg2rad(self.angle)
        return np.c_[self.cx + lx * np.cos(a) - ly * np.sin(a), self.cy + lx * np.sin(a) + ly * np.cos(a)]

    def corners(self) -> np.ndarray:
        """World corners in patch order: top-left, top-right, bottom-right, bottom-left."""
        return self.to_world([[0, 0], [self.w, 0], [self.w, self.h], [0, self.h]])


def marker_bits(marker_id: int, px: int) -> np.ndarray:
    return cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(ARUCO_DICT), marker_id, px)


def sheet_layout(w: float, h: float, marker: float, margin: float, ids=(0, 1, 2, 3)) -> dict[int, tuple[float, float]]:
    """Top-left corner (mm, sheet-local, y down) of each marker on a reference sheet."""
    return {
        ids[0]: (margin, margin),
        ids[1]: (w - margin - marker, margin),
        ids[2]: (w - margin - marker, h - margin - marker),
        ids[3]: (margin, h - margin - marker),
    }


def _text(img, s, org, scale, color, thick=1):
    """putText needs 8-bit images in OpenCV 5; draw a coverage mask and blend it in."""
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.putText(mask, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, 255, thick, cv2.LINE_AA)
    a = (mask.astype(np.float32) / 255.0)[..., None]
    img[:] = img * (1 - a) + np.asarray(color, np.float32) * a


def draw_patch(obj: FlatObject, ppm: float, rng: np.random.Generator) -> np.ndarray:
    """RGB float patch (0..1) of the object at `ppm` pixels per millimetre."""
    w, h = int(round(obj.w * ppm)), int(round(obj.h * ppm))
    p = obj.params
    if obj.kind in ("paper", "marker-sheet", "marker"):
        img = np.full((h, w, 3), 0.94, np.float32)
        img += rng.normal(0, 0.004, img.shape).astype(np.float32)
        if obj.kind == "paper":  # faint ruled "text" so the sheet does not look like a hole
            for y in np.arange(30, obj.h - 25, 9.0):
                x1 = obj.w - 22 - rng.uniform(0, 60)
                cv2.line(
                    img,
                    (int(22 * ppm), int(y * ppm)),
                    (int(x1 * ppm), int(y * ppm)),
                    (0.62, 0.63, 0.66),
                    max(1, int(1.1 * ppm)),
                    cv2.LINE_AA,
                )
        else:
            size = p["marker"]
            for mid, (mx, my) in p["layout"].items():
                bits = marker_bits(mid, 8 * 6).astype(np.float32) / 255.0
                x0, y0, s = int(round(mx * ppm)), int(round(my * ppm)), int(round(size * ppm))
                img[y0 : y0 + s, x0 : x0 + s] = (
                    cv2.resize(bits, (s, s), interpolation=cv2.INTER_NEAREST)[..., None] * 0.9 + 0.03
                )
            if p.get("label"):
                _text(
                    img,
                    p["label"],
                    (int((obj.w / 2 - 34) * ppm), int((obj.h / 2 + 2) * ppm)),
                    0.36 * ppm,
                    (0.25, 0.25, 0.28),
                    max(1, int(ppm * 0.6)),
                )
    elif obj.kind == "card":
        img = np.empty((h, w, 3), np.float32)
        img[:] = np.linspace(0, 1, w, dtype=np.float32)[None, :, None] * np.array(
            [0.05, 0.2, 0.3], np.float32
        ) + np.array([0.08, 0.28, 0.5], np.float32)
        cv2.rectangle(
            img, (int(8 * ppm), int(18 * ppm)), (int(20 * ppm), int(28 * ppm)), (0.85, 0.72, 0.35), -1, cv2.LINE_AA
        )
        _text(
            img,
            "0000 0000 0000 0000",
            (int(8 * ppm), int(40 * ppm)),
            0.2 * ppm,
            (0.9, 0.92, 0.95),
            max(1, int(ppm * 0.5)),
        )
    elif obj.kind == "ruler":
        img = np.full((h, w, 3), (0.86, 0.80, 0.42), np.float32)
        m = p["margin"]
        for mm in range(int(p["length"]) + 1):
            tick = 12 if mm % 10 == 0 else 8 if mm % 5 == 0 else 5
            x = (m + mm) * ppm
            cv2.line(
                img,
                (int(round(x)), 0),
                (int(round(x)), int(tick * ppm)),
                (0.08, 0.08, 0.08),
                max(1, int(0.35 * ppm)),
                cv2.LINE_AA,
            )
            if mm % 10 == 0:
                _text(
                    img,
                    str(mm // 10),
                    (int(x - 2 * ppm), int((tick + 7) * ppm)),
                    0.16 * ppm,
                    (0.08, 0.08, 0.08),
                    max(1, int(ppm * 0.45)),
                )
    elif obj.kind == "box":
        img = np.full((h, w, 3), (0.66, 0.50, 0.33), np.float32)
        img += (
            cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 0.6 * ppm, sigmaY=6 * ppm) * 0.06
        )[..., None]
        cv2.rectangle(img, (int(w / 2 - 25 * ppm), 0), (int(w / 2 + 25 * ppm), h), (0.74, 0.62, 0.45), -1)  # tape strip
        cv2.rectangle(
            img, (int(20 * ppm), int(20 * ppm)), (int(120 * ppm), int(80 * ppm)), (0.93, 0.93, 0.91), -1
        )  # label
        for i in range(4):
            cv2.line(
                img,
                (int(28 * ppm), int((32 + i * 11) * ppm)),
                (int((105 - 12 * i) * ppm), int((32 + i * 11) * ppm)),
                (0.3, 0.3, 0.32),
                max(1, int(1.5 * ppm)),
                cv2.LINE_AA,
            )
    elif obj.kind == "tape":
        img = np.full((h, w, 3), (0.88, 0.74, 0.12), np.float32)
        img += rng.normal(0, 0.01, img.shape).astype(np.float32)
    else:
        raise ValueError(obj.kind)
    return np.clip(img, 0, 1)


# --------------------------------------------------------------------------- backgrounds


def _noise(shape, sigma_x, sigma_y, rng) -> np.ndarray:
    pad = int(min(shape[0] // 2, 3 * max(sigma_x, sigma_y)))
    n = np.pad(rng.normal(0, 1, shape).astype(np.float32), pad, mode="wrap")  # blur with wrap-around
    n = cv2.GaussianBlur(n, (0, 0), sigma_x, sigmaY=sigma_y)[pad:-pad, pad:-pad]
    return n / (n.std() + 1e-9)


def _sample_wrap(tex: np.ndarray, x: np.ndarray, y: np.ndarray, mm_per_px: float) -> np.ndarray:
    h, w = tex.shape[:2]
    return cv2.remap(
        tex,
        np.mod(x / mm_per_px, w).astype(np.float32),
        np.mod(y / mm_per_px, h).astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )


class Background:
    """Procedural plane material evaluated at world (x, y) in mm -> RGB float."""

    def __init__(self, kind: str, rng: np.random.Generator):
        self.kind = kind
        self.grain = _noise((1024, 1024), 60, 1.2, rng)  # long streaks along x
        self.fine = _noise((1024, 1024), 1.0, 1.0, rng)
        self.blotch = _noise((512, 512), 40, 40, rng)

    def __call__(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        fine = _sample_wrap(self.fine, x, y, 0.5)
        blotch = _sample_wrap(self.blotch, x, y, 4.0)
        if self.kind == "wood":
            grain = _sample_wrap(self.grain, x, y, 0.7)
            ring = np.sin((y + 14 * blotch) * 0.21)
            v = 0.5 + 0.11 * grain + 0.05 * ring + 0.02 * fine
            return np.clip(np.stack([0.42 + 0.50 * v, 0.27 + 0.42 * v, 0.14 + 0.30 * v], -1), 0, 1).astype(np.float32)
        if self.kind == "tile":
            pitch, grout = 300.0, 5.0
            gx, gy = np.mod(x, pitch), np.mod(y, pitch)
            is_grout = (gx < grout) | (gy < grout)
            tile_id = np.floor(x / pitch) * 7 + np.floor(y / pitch) * 13
            shade = 0.02 * np.sin(tile_id * 1.7)
            v = 0.60 + shade + 0.035 * blotch + 0.015 * fine
            rgb = np.stack([v * 1.0, v * 0.985, v * 0.95], -1)
            rgb[is_grout] = np.array([0.33, 0.32, 0.31]) + 0.02 * fine[is_grout][..., None]
            return np.clip(rgb, 0, 1).astype(np.float32)
        if self.kind == "carpet":
            v = 0.24 + 0.04 * fine + 0.03 * blotch
            return np.clip(np.stack([v * 0.9, v * 0.95, v * 1.1], -1), 0, 1).astype(np.float32)
        raise ValueError(self.kind)


# --------------------------------------------------------------------------- scene + render


@dataclass
class Scene:
    name: str
    surface: str  # material of the reference plane
    objects: list[FlatObject]
    # Extent of the reference plane (world mm): x0, y0, x1, y1. None = unbounded (floor).
    extent: tuple[float, float, float, float] | None = None
    below: str | None = None  # material seen past the edge of a bounded plane
    below_z: float = -720.0  # that surface lies this far below the plane (mm)
    light_xy: tuple[float, float] = (0.0, 0.0)
    light_sigma: float = 900.0
    seed: int = 0


def _pixel_rays(cam: Camera, ss: int) -> tuple[np.ndarray, np.ndarray]:
    """Ray origin and world directions for every sub-pixel sample (ss x ss per pixel)."""
    h, w = cam.height * ss, cam.width * ss
    u = (np.arange(w, dtype=np.float64) + 0.5) / ss - 0.5
    v = (np.arange(h, dtype=np.float64) + 0.5) / ss - 0.5
    uv = np.stack(np.meshgrid(u, v), -1).reshape(-1, 1, 2)
    crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 60, 1e-10)
    n = cv2.undistortPoints(uv, cam.k, cam.dist, None, None, None, crit).reshape(-1, 2)
    d = np.c_[n, np.ones(len(n))] @ cam.r  # R^T d for row vectors
    return cam.centre, d.reshape(h, w, 3)


def _hit(origin: np.ndarray, d: np.ndarray, z: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (z - origin[2]) / d[..., 2]
    ok = np.isfinite(s) & (s > 0)
    s = np.where(ok, s, 0)
    return origin[0] + s * d[..., 0], origin[1] + s * d[..., 1], ok


def render(
    scene: Scene, cam: Camera, *, ss: int = 3, ppm: float = 3.0, blur_sigma: float = 0.8, noise_sigma: float = 2.0
) -> np.ndarray:
    """Render the scene to an 8-bit RGB image as the camera would photograph it."""
    rng = np.random.default_rng(scene.seed)
    origin, d = _pixel_rays(cam, ss)
    x, y, ok = _hit(origin, d, 0.0)
    rgb = Background(scene.surface, rng)(x, y)
    on_plane = ok.copy()
    if scene.extent is not None:
        x0, y0, x1, y1 = scene.extent
        on_plane &= (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    for obj in scene.objects:
        patch = draw_patch(obj, ppm, rng)
        ph, pw = patch.shape[:2]
        # world -> patch pixel (inverse of FlatObject.to_world), sampled at pixel centres
        a = np.deg2rad(obj.angle)
        dx, dy = x - obj.cx, y - obj.cy
        lx = (dx * np.cos(a) + dy * np.sin(a) + obj.w / 2) * ppm - 0.5
        ly = (obj.h / 2 - (-dx * np.sin(a) + dy * np.cos(a))) * ppm - 0.5
        inside = on_plane & (lx >= -0.5) & (ly >= -0.5) & (lx <= pw - 0.5) & (ly <= ph - 0.5)
        if not inside.any():
            continue
        ys, xs = np.nonzero(inside)
        r0, r1, c0, c1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        sub = cv2.remap(
            patch,
            lx[r0:r1, c0:c1].astype(np.float32),
            ly[r0:r1, c0:c1].astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        m = inside[r0:r1, c0:c1]
        # a thin contact shadow just outside the patch would need 3-D; flat objects have none
        rgb[r0:r1, c0:c1][m] = sub[m]
    if scene.extent is not None and scene.below:
        bx, by, bok = _hit(origin, d, scene.below_z)
        below = Background(scene.below, rng)(bx, by) * 0.8
        rgb = np.where(on_plane[..., None], rgb, np.where(bok[..., None], below, 0.02))
        lx_, ly_ = np.where(on_plane, x, bx), np.where(on_plane, y, by)
    else:
        rgb = np.where(on_plane[..., None], rgb, 0.02)
        lx_, ly_ = x, y
    # lighting: a broad lamp over light_xy plus ambient
    r2 = (lx_ - scene.light_xy[0]) ** 2 + (ly_ - scene.light_xy[1]) ** 2
    rgb = rgb * (0.55 + 0.5 * np.exp(-r2 / (2 * scene.light_sigma**2)))[..., None]
    rgb = rgb * np.array([1.03, 1.0, 0.94])  # warm white balance
    img = cv2.resize(rgb.astype(np.float32), (cam.width, cam.height), interpolation=cv2.INTER_AREA)
    # lens vignetting, optical blur, sensor noise (shot + read)
    uu, vv = np.meshgrid(np.arange(cam.width), np.arange(cam.height))
    rr = ((uu - cam.k[0, 2]) ** 2 + (vv - cam.k[1, 2]) ** 2) / (cam.k[0, 0] ** 2)
    img = img / (1 + rr)[..., None] ** 1.2
    img = cv2.GaussianBlur(img, (0, 0), blur_sigma)
    img = img * 255.0
    img = img + rng.normal(0, 1, img.shape) * np.sqrt(noise_sigma**2 + 0.03 * np.clip(img, 0, 255))
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def render_chessboard(cam: Camera, cols: int, rows: int, square: float, seed: int, *, ss: int = 2) -> np.ndarray:
    """A chessboard (one square of white border) centred at the world origin on z = 0."""
    rng = np.random.default_rng(seed)
    origin, d = _pixel_rays(cam, ss)
    x, y, ok = _hit(origin, d, 0.0)
    bw, bh = (cols + 3) * square, (rows + 3) * square
    lx, ly = x + bw / 2, bh / 2 - y
    ix, iy = np.floor(lx / square), np.floor(ly / square)
    inner = (ix >= 1) & (ix <= cols + 1) & (iy >= 1) & (iy <= rows + 1)
    board = (lx >= 0) & (lx <= bw) & (ly >= 0) & (ly <= bh) & ok
    v = np.where(inner & (np.mod(ix + iy, 2) == 0), 0.06, 0.93)
    rgb = np.where(board, v, 0.35)[..., None] * np.ones(3)
    img = cv2.resize(rgb.astype(np.float32), (cam.width, cam.height), interpolation=cv2.INTER_AREA)
    img = cv2.GaussianBlur(img, (0, 0), 0.8) * 255.0
    img = img + rng.normal(0, 2.0, img.shape)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def chessboard_world_corners(cols: int, rows: int, square: float) -> np.ndarray:
    """Inner corners in the board frame used by calibration (mm, z = 0), row by row."""
    xs, ys = np.meshgrid(np.arange(cols), np.arange(rows))
    return np.c_[xs.ravel() * square, ys.ravel() * square, np.zeros(cols * rows)].astype(np.float32)
