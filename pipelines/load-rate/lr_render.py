"""A small ray caster for box scenes: colour image + exact depth, then a depth-sensor model.

No camera and no third-party 3-D asset is used by this demo. Scenes are made of oriented
boxes only (cartons, crates, container walls, floor slabs), so one vectorised ray/box slab
test per primitive is enough. Everything is procedural (numpy/OpenCV, fixed seeds).

World frame = container frame of lr_geometry (z up, metres). Camera: x right, y down,
z forward. Rays are generated with z = 1 in the camera frame, so the ray parameter t of a
hit *is* the depth along the optical axis.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from lr_geometry import Intrinsics

# Axial noise of a structured-light depth camera (Kinect v1), Nguyen, Izadi & Lovell,
# "Modeling Kinect Sensor Noise for Improved 3D Reconstruction and Tracking", 3DIMPVT 2012:
# sigma_z = 0.0012 + 0.0019 * (z - 0.4)^2   [m]
NOISE = {
    "axialSigmaA": 0.0012,
    "axialSigmaB": 0.0019,
    "axialSigmaZ0": 0.4,
    "edgeJump": 0.04,  # a depth step larger than this between neighbours is an edge
    "edgeDropProbability": 0.5,  # edge pixels: this share has no reading ...
    "randomDropProbability": 0.003,  # ... the rest read a mix of both surfaces (flying pixels)
    "quantisation": 0.001,
}


@dataclass
class Prim:
    """Oriented box: centre, half sizes, yaw about z."""

    centre: tuple[float, float, float]
    half: tuple[float, float, float]
    yaw: float = 0.0
    material: str = "cardboard"
    color: tuple[float, float, float] = (0.72, 0.56, 0.38)
    seed: int = 0
    params: dict = field(default_factory=dict)


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> tuple[np.ndarray, np.ndarray]:
    """World -> camera (R, t): p_cam = R @ p_world + t."""
    eye, target = np.asarray(eye, dtype=np.float64), np.asarray(target, dtype=np.float64)
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, np.asarray(up, dtype=np.float64))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    r = np.stack([x, y, z])
    return r, -r @ eye


def cast(origins: np.ndarray, dirs: np.ndarray, prims: list[Prim], *, t_max: float = np.inf):
    """Nearest hit of each ray. origins [3] or [N, 3], dirs [N, 3] (any length).
    Returns t [N] (inf = miss), prim index [N] (-1), hit face axis [N] (0/1/2), face sign [N]."""
    n = len(dirs)
    best_t = np.full(n, t_max if np.isfinite(t_max) else np.inf)
    best_i = np.full(n, -1, dtype=np.int32)
    best_axis = np.zeros(n, dtype=np.int8)
    best_sign = np.zeros(n, dtype=np.int8)
    o_all = np.broadcast_to(np.asarray(origins, dtype=np.float64), (n, 3))
    for idx, p in enumerate(prims):
        c, s = np.cos(p.yaw), np.sin(p.yaw)
        o = o_all - np.asarray(p.centre)
        ol = np.stack([o[:, 0] * c + o[:, 1] * s, -o[:, 0] * s + o[:, 1] * c, o[:, 2]], axis=1)
        dl = np.stack([dirs[:, 0] * c + dirs[:, 1] * s, -dirs[:, 0] * s + dirs[:, 1] * c, dirs[:, 2]], axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / dl
            t1 = (-np.asarray(p.half) - ol) * inv
            t2 = (np.asarray(p.half) - ol) * inv
        near = np.fmin(t1, t2)
        far = np.fmax(t1, t2)
        axis = np.argmax(near, axis=1)
        t_near = near[np.arange(n), axis]
        t_far = far.min(axis=1)
        hit = (t_far >= t_near) & (t_near > 1e-6) & (t_near < best_t)
        best_t[hit] = t_near[hit]
        best_i[hit] = idx
        best_axis[hit] = axis[hit]
        best_sign[hit] = -np.sign(dl[np.arange(n), axis][hit])
    best_t[best_i < 0] = np.inf
    return best_t, best_i, best_axis, best_sign


def occluded(origins: np.ndarray, dirs: np.ndarray, prims: list[Prim], t_max: float) -> np.ndarray:
    """True where the segment origin + t * dir, t in (0, t_max), hits anything."""
    return cast(origins, dirs, prims, t_max=t_max)[1] >= 0


def render_depth(prims: list[Prim], k: Intrinsics, r: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Exact depth [H, W] in metres through the pixel centres (0 = nothing hit)."""
    eye = -r.T @ t
    u = (np.arange(k.width) + 0.5 - k.cx) / k.fx
    v = (np.arange(k.height) + 0.5 - k.cy) / k.fy
    uu, vv = np.meshgrid(u, v)
    d_cam = np.stack([uu.ravel(), vv.ravel(), np.ones(uu.size)], axis=1)
    depth = cast(eye, d_cam @ r, prims)[0]
    depth[~np.isfinite(depth)] = 0.0
    return depth.reshape(k.height, k.width)


def sensor_depth(depth_m: np.ndarray, rng: np.random.Generator, noise: dict = NOISE) -> np.ndarray:
    """Exact depth -> what a depth camera would report, uint16 millimetres (0 = no reading)."""
    z = depth_m.astype(np.float64)
    valid = z > 0
    pad = np.pad(z, 1, mode="edge")
    stack = np.stack([pad[dj : dj + z.shape[0], di : di + z.shape[1]] for dj in range(3) for di in range(3)])
    lo, hi = stack.min(0), stack.max(0)
    edge = valid & ((hi - lo) > noise["edgeJump"])
    sigma = noise["axialSigmaA"] + noise["axialSigmaB"] * (z - noise["axialSigmaZ0"]) ** 2
    out = z + rng.normal(0.0, 1.0, z.shape) * sigma
    mix = lo + rng.uniform(0.0, 1.0, z.shape) * (hi - lo)  # flying pixel: somewhere between the two surfaces
    out[edge] = mix[edge]
    drop = edge & (rng.uniform(size=z.shape) < noise["edgeDropProbability"])
    drop |= rng.uniform(size=z.shape) < noise["randomDropProbability"]
    out[drop | ~valid] = 0.0
    q = noise["quantisation"]
    return np.clip(np.rint(out / q) * (q * 1000.0), 0, 65535).astype(np.uint16)


# ----------------------------------------------------------------------------- shading


def _noise_texture(seed: int, size: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tex = np.zeros((size, size), np.float32)
    for octave, amp in ((8, 0.5), (32, 0.3), (128, 0.2)):
        base = rng.uniform(-1, 1, (octave, octave)).astype(np.float32)
        base = np.pad(base, 2, mode="wrap")
        big = cv2.resize(
            base, (size * (octave + 4) // octave, size * (octave + 4) // octave), interpolation=cv2.INTER_CUBIC
        )
        o = size * 2 // octave
        tex += amp * big[o : o + size, o : o + size]
    return tex


_TEX = _noise_texture(7)


def _noise(u: np.ndarray, v: np.ndarray, scale: float, seed: int) -> np.ndarray:
    ox, oy = (seed * 0.6180339887) % 1.0, (seed * 0.7548776662) % 1.0
    x = ((u * scale + ox) % 1.0 * 512).astype(np.int64) % 512
    y = ((v * scale + oy) % 1.0 * 512).astype(np.int64) % 512
    return _TEX[y, x]


def _albedo(p: Prim, axis: np.ndarray, sign: np.ndarray, local: np.ndarray) -> np.ndarray:
    """Surface colour [N, 3] for hits on primitive p. local = hit point in the box frame."""
    half = np.asarray(p.half)
    n = len(axis)
    # face coordinates (u, v) and face half extents
    ua = np.where(axis == 0, 1, 0)
    va = np.where(axis == 2, 1, 2)
    idx = np.arange(n)
    u, v = local[idx, ua], local[idx, va]
    hu, hv = half[ua], half[va]
    edge = np.minimum(hu - np.abs(u), hv - np.abs(v))
    base = np.asarray(p.color, dtype=np.float64)
    col = np.broadcast_to(base, (n, 3)).copy()
    m = p.material
    if m == "cardboard":
        col *= (1.0 + 0.07 * _noise(u, v, 0.9, p.seed) + 0.03 * _noise(u, v, 7.0, p.seed + 3))[:, None]
        top = (axis == 2) & (sign > 0)
        # packing tape along the long axis of the top, running a little down the short sides
        long_is_x = half[0] >= half[1]
        across = np.where(top, local[:, 1] if long_is_x else local[:, 0], np.inf)
        tape = np.abs(across) < 0.026
        end_face = (axis == (0 if long_is_x else 1)) & (np.abs(u if long_is_x else u) < 0.026) & (v > half[2] - 0.07)
        tape |= end_face
        tape_col = np.array(p.params.get("tape", (0.80, 0.70, 0.52)))
        col[tape] = col[tape] * 0.72 + tape_col * 0.28  # clear tape on kraft board: low contrast
        # a plain shipping label (no text) on the top of some boxes
        if p.params.get("label"):
            lu, lv, lw, lh = p.params["label"]
            lab = top & (np.abs(local[:, 0] - lu) < lw / 2) & (np.abs(local[:, 1] - lv) < lh / 2)
            col[lab] = (0.93, 0.93, 0.91)
            bars = (
                lab
                & ((((local[:, 1] - lv) / lh + 0.5) * 6).astype(np.int64) % 2 == 1)
                & (np.abs(local[:, 0] - lu) < lw * 0.36)
            )
            col[bars] = (0.55, 0.56, 0.58)
        col *= np.clip(0.72 + edge / 0.012 * 0.28, 0.72, 1.0)[:, None]  # darker, worn edges
    elif m == "tote":
        top = (axis == 2) & (sign > 0)
        inset = top & (edge > 0.03)
        col[inset] *= 0.94
        rib = (~top) & (axis != 2) & (((u + hu) / 0.07).astype(np.int64) % 2 == 0) & (np.abs(v) < hv * 0.7)
        col[rib] *= 0.90
        col *= np.clip(0.85 + edge / 0.01 * 0.15, 0.85, 1.0)[:, None]
    elif m == "wood":
        plank = p.params.get("plank", 0.12)
        along_x = p.params.get("along", "x") == "x"
        a = local[:, 1] if along_x else local[:, 0]
        b = local[:, 0] if along_x else local[:, 1]
        k = np.floor((a + 50.0) / plank)
        tone = 0.86 + 0.14 * np.sin(k * 12.9898 + p.seed) ** 2
        grain = 1.0 + 0.06 * _noise(b * 0.35, a * 3.0, 1.0, p.seed)
        gap = np.abs((a + 50.0) / plank - k - 0.5) > 0.47
        col *= (tone * grain)[:, None]
        col[gap & (axis == 2)] *= 0.55
    elif m == "metal":
        col *= (1.0 + 0.05 * _noise(u, v, 1.3, p.seed))[:, None]
        col *= np.clip(0.88 + edge / 0.01 * 0.12, 0.88, 1.0)[:, None]
    elif m == "ground":
        col *= (1.0 + 0.10 * _noise(local[:, 0], local[:, 1], 0.11, p.seed) + 0.04 * _noise(u, v, 1.7, 5))[:, None]
        # painted bay line around the loading position
        line = p.params.get("line")
        if line:
            x0, y0, x1, y1, wd = line
            x, y = local[:, 0] + p.centre[0], local[:, 1] + p.centre[1]
            inside_outer = (x > x0 - wd) & (x < x1 + wd) & (y > y0 - wd) & (y < y1 + wd)
            inside_inner = (x > x0) & (x < x1) & (y > y0) & (y < y1)
            mark = inside_outer & ~inside_inner & (axis == 2)
            col[mark] = col[mark] * 0.3 + np.array((0.86, 0.70, 0.16)) * 0.7
    return np.clip(col, 0.0, 1.0)


def render_color(
    prims: list[Prim],
    k: Intrinsics,
    r: np.ndarray,
    t: np.ndarray,
    rng: np.random.Generator,
    *,
    supersample: int = 2,
    light: tuple[float, float, float] = (0.9, -0.7, 4.5),
    light_radius: float = 0.25,
    background: tuple[float, float, float] = (0.05, 0.05, 0.06),
) -> np.ndarray:
    """sRGB uint8 [H, W, 3]: diffuse shading from an area light at `light` (world position),
    jittered shadow rays (soft shadows), one ambient-occlusion ray per sub-sample, sensor noise."""
    eye = -r.T @ t
    s = supersample
    w, h = k.width * s, k.height * s
    alb = np.zeros((h * w, 3), np.float64)
    shd = np.zeros(h * w, np.float64)
    u = ((np.arange(w) + 0.5) / s - k.cx) / k.fx
    v = ((np.arange(h) + 0.5) / s - k.cy) / k.fy
    uu, vv = np.meshgrid(u, v)
    d_cam = np.stack([uu.ravel(), vv.ravel(), np.ones(uu.size)], axis=1)
    chunk = 400_000
    for a in range(0, len(d_cam), chunk):
        d = d_cam[a : a + chunk] @ r
        tt, pi, axis, sign = cast(eye, d, prims)
        hit = pi >= 0
        alb[a : a + chunk] = background
        shd[a : a + chunk] = 1.0
        if not hit.any():
            continue
        hidx = np.nonzero(hit)[0]
        pos = eye + d[hidx] * tt[hidx, None]
        col = np.zeros((len(hidx), 3))
        normal = np.zeros((len(hidx), 3))
        for i in np.unique(pi[hidx]):
            p = prims[i]
            sel = pi[hidx] == i
            c, sn = np.cos(p.yaw), np.sin(p.yaw)
            o = pos[sel] - np.asarray(p.centre)
            local = np.stack([o[:, 0] * c + o[:, 1] * sn, -o[:, 0] * sn + o[:, 1] * c, o[:, 2]], axis=1)
            ax, sg = axis[hidx][sel], sign[hidx][sel]
            col[sel] = _albedo(p, ax, sg, local)
            nl = np.zeros((sel.sum(), 3))
            nl[np.arange(sel.sum()), ax] = sg
            normal[sel] = np.stack([nl[:, 0] * c - nl[:, 1] * sn, nl[:, 0] * sn + nl[:, 1] * c, nl[:, 2]], axis=1)
        start = pos + normal * 1e-4
        # soft shadow: one ray to a random point of the area light
        lp = np.asarray(light) + np.c_[rng.uniform(-1, 1, (len(hidx), 2)) * light_radius, np.zeros(len(hidx))]
        to_l = lp - start
        dist = np.linalg.norm(to_l, axis=1)
        ndl = np.clip((to_l * normal).sum(1) / dist, 0.0, 1.0)
        lit = ~occluded(start, to_l, prims, 1.0)
        # ambient occlusion: one cosine-weighted ray, 0.7 m reach
        r1, r2 = rng.uniform(size=len(hidx)), rng.uniform(size=len(hidx))
        phi, sr = 2 * np.pi * r1, np.sqrt(r2)
        helper = np.where(np.abs(normal[:, [2]]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
        tx = np.cross(helper, normal)
        tx /= np.linalg.norm(tx, axis=1, keepdims=True)
        ty = np.cross(normal, tx)
        ao_dir = tx * (sr * np.cos(phi))[:, None] + ty * (sr * np.sin(phi))[:, None] + normal * np.sqrt(1 - r2)[:, None]
        open_sky = ~occluded(start, ao_dir * 0.7, prims, 1.0)
        ambient = (0.30 + 0.08 * normal[:, 2]) * (0.25 + 0.75 * open_sky)
        shade = ambient + 0.78 * ndl * lit
        alb[a + hidx] = col
        shd[a + hidx] = shade
    # The one-sample soft shadows and ambient occlusion are grainy: average the sub-samples,
    # then smooth the shading (not the surface colour) with an edge-preserving filter.
    size = (k.width, k.height)
    alb_i = cv2.resize(alb.reshape(h, w, 3), size, interpolation=cv2.INTER_AREA)
    shd_i = cv2.resize(shd.reshape(h, w), size, interpolation=cv2.INTER_AREA).astype(np.float32)
    shd_i = cv2.bilateralFilter(shd_i, 9, 0.12, 4.0)
    shd_i = cv2.bilateralFilter(shd_i, 9, 0.08, 4.0)
    img = alb_i * shd_i[..., None]
    # lens vignetting, mild blur, photon + read noise, sRGB-ish tone curve
    yy, xx = np.mgrid[0 : k.height, 0 : k.width]
    rr = ((xx - k.cx) ** 2 + (yy - k.cy) ** 2) / (k.width / 2) ** 2
    img *= (1.0 - 0.10 * rr)[..., None]
    img = cv2.GaussianBlur(img, (0, 0), 0.6)
    img = np.clip(img, 0, None) ** (1 / 1.9)
    img += rng.normal(0, 1.0, img.shape) * np.sqrt(0.004**2 + 0.00006 * np.clip(img, 0, 1))
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
