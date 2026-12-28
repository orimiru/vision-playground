"""Build before/after photo pairs with exact ground truth from one real photo.

Each scene starts from a real, freely licensed photograph (the "canonical" scene). A
list of edits adds, removes, moves or recolours objects in it; then two virtual camera
views (homographies) and a different exposure/white balance/noise turn the two edited
canonical images into the "before" and "after" photos. Because every edit is scripted,
the answer key (what changed, where) is known exactly and does not depend on any model.

All authoring coordinates are canonical-scene pixels (corner convention, see cd_geometry).
"""

from __future__ import annotations

import cv2
import numpy as np
from cd_geometry import apply_h, bbox_of_points

PHOTO_WH = (1024, 768)


# ---------------------------------------------------------------- masks


def poly_mask(shape: tuple[int, int], poly: list[list[float]]) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(poly, np.float64)).astype(np.int32)], 255)
    return m > 0


def rect_poly(x: float, y: float, w: float, h: float) -> list[list[float]]:
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def object_mask(img: np.ndarray, poly: list[list[float]], mode: str = "bg", tau: float = 9.0) -> np.ndarray:
    """Mask of the object inside a rough outline.

    mode "poly": the outline itself. mode "bg": pixels inside the outline that differ
    from the surrounding background colour (for objects lying on a plain surface) —
    this follows the object's real silhouette, including its contact shadow.
    """
    rough = poly_mask(img.shape[:2], poly)
    if mode == "poly":
        return rough
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    ring = cv2.dilate(rough.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & ~rough
    bg = np.median(lab[ring], axis=0)
    d = np.linalg.norm((lab - bg) * np.array([0.6, 1.0, 1.0], np.float32), axis=2)
    m = ((d > tau) & rough).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    # fill holes: anything not reachable from the outline's outside is object
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m)
    for c in contours:
        if cv2.contourArea(c) >= 40:
            cv2.drawContours(filled, [c], -1, 1, -1)
    return filled.astype(bool)


def mask_polygons(mask: np.ndarray, eps: float = 1.5) -> list[list[list[float]]]:
    """Outer contours of a mask as simplified polygons (corner convention)."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        if cv2.contourArea(c) < 30:
            continue
        a = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(np.float64) + 0.5
        out.append(a.tolist())
    return out


# ---------------------------------------------------------------- edits


def _surface_fill(img: np.ndarray, m: np.ndarray, ring_px: int = 28) -> np.ndarray:
    """Fill the mask with a smooth quadratic colour surface fitted to the background
    around it (robustly, so neighbouring objects in the ring are ignored)."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_px + 1, 2 * ring_px + 1))
    ring = cv2.dilate(m, k).astype(bool) & ~m.astype(bool)
    ys, xs = np.nonzero(ring)
    my, mx = np.nonzero(m)
    cx, cy, sc = xs.mean(), ys.mean(), max(np.ptp(xs), np.ptp(ys), 1) / 2

    def basis(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        u, v = (x - cx) / sc, (y - cy) / sc
        return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], axis=1)

    a_ring, a_mask = (
        basis(xs.astype(np.float64), ys.astype(np.float64)),
        basis(mx.astype(np.float64), my.astype(np.float64)),
    )
    vals = img[ys, xs].astype(np.float64)
    # start from the dominant colour of the ring, then let the surface bend (plane → quadratic)
    res = np.linalg.norm(vals - np.median(vals, axis=0), axis=1)
    keep = res <= 14.0
    coef = None
    for order in (3, 3, 6, 6, 6):
        if keep.sum() < 50:
            keep = res <= np.percentile(res, 60)
        coef = np.zeros((6, 3))
        coef[:order], *_ = np.linalg.lstsq(a_ring[keep][:, :order], vals[keep], rcond=None)
        res = np.linalg.norm(a_ring @ coef - vals, axis=1)
        keep = res <= max(5.0, 2.0 * np.median(res[keep]))
    out = img.copy()
    out[my, mx] = np.clip(a_mask @ coef, 0, 255).astype(np.uint8)
    return out


def _membrane_fill(img: np.ndarray, m: np.ndarray, iters: int = 400) -> np.ndarray:
    """Fill the mask like a stretched membrane: smooth inside, continuous with whatever
    brightness surrounds it (keeps soft shadow gradients). Border pixels that belong to
    a neighbouring object are not used as a source."""
    ys, xs = np.nonzero(m)
    pad = 40
    y0, y1 = max(0, ys.min() - pad), min(img.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(img.shape[1], xs.max() + pad + 1)
    crop = img[y0:y1, x0:x1]
    mc = m[y0:y1, x0:x1].astype(bool)
    ring = cv2.dilate(mc.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool) & ~mc
    odd = np.linalg.norm(crop.astype(np.float32) - np.median(crop[ring], axis=0), axis=2) > 30
    odd = cv2.dilate((odd & ring).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ring
    domain = mc | odd
    cur = cv2.inpaint(crop, domain.astype(np.uint8), 5, cv2.INPAINT_TELEA).astype(np.float32)
    for _ in range(iters):
        cur[domain] = cv2.GaussianBlur(cur, (0, 0), 3.0)[domain]
    out = img.copy()
    out[y0:y1, x0:x1][mc] = np.clip(cur[mc], 0, 255).astype(np.uint8)
    return out


def erase(
    img: np.ndarray, mask: np.ndarray, grow: int = 7, mode: str = "surface", clone_from: tuple[int, int] | None = None
) -> np.ndarray:
    """Remove what is under the mask.

    "surface": replace it by a smooth colour surface fitted to the surrounding background
    (plain desks and walls), then add back fine grain so the patch is not unnaturally
    clean. "membrane": smooth interpolation of the border values (surfaces with soft
    shadows). "rows": per-row backdrop colour read from reference columns
    ``clone_from`` = (x0, x1). "clone": copy the area at offset
    ``clone_from`` (dx, dy) and blend it in (textured surfaces).
    """
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
    m = cv2.dilate(mask.astype(np.uint8), k)
    if mode == "clone":
        assert clone_from is not None
        dx, dy = clone_from
        src = np.roll(img, shift=(-dy, -dx), axis=(0, 1))
        ys, xs = np.nonzero(m)
        centre = (int((xs.min() + xs.max()) // 2), int((ys.min() + ys.max()) // 2))
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        return cv2.seamlessClone(src[y0:y1, x0:x1], img, (m[y0:y1, x0:x1] * 255), centre, cv2.NORMAL_CLONE)
    if mode == "rows":  # backdrop whose shade changes only with height (a lit wall behind a shelf):
        # each row takes the colour the bare backdrop has in the reference columns of that row
        assert clone_from is not None
        x0, x1 = clone_from
        profile = cv2.GaussianBlur(
            np.median(img[:, x0:x1].astype(np.float32), axis=1, keepdims=True), (1, 0), 2.0, sigmaY=2.0
        )
        rng = np.random.default_rng(int(m.sum()))
        grain = cv2.GaussianBlur(rng.normal(0, 1, img.shape).astype(np.float32), (0, 0), 0.7) * 3.0
        a = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.0)[..., None]
        return np.clip(
            img.astype(np.float32) * (1 - a) + (np.broadcast_to(profile, img.shape) + grain) * a, 0, 255
        ).astype(np.uint8)
    filled = _membrane_fill(img, m) if mode == "membrane" else _surface_fill(img, m)
    ring = cv2.dilate(m, np.ones((31, 31), np.uint8)).astype(bool) & ~m.astype(bool)
    grain = img.astype(np.float32) - cv2.GaussianBlur(img, (0, 0), 2).astype(np.float32)
    sigma = float(np.median(np.abs(grain[ring]))) * 1.4826
    rng = np.random.default_rng(int(m.sum()))
    noise = cv2.GaussianBlur(rng.normal(0, 1, img.shape).astype(np.float32), (0, 0), 0.7) * sigma * 1.6
    soft = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 3.0)[..., None]
    blended = img.astype(np.float32) * (1 - soft) + (filled.astype(np.float32) + noise) * soft
    return np.clip(blended, 0, 255).astype(np.uint8)


def rigid(cx: float, cy: float, dx: float, dy: float, rot_deg: float) -> np.ndarray:
    """2x3 matrix rotating by rot_deg about (cx, cy), then translating by (dx, dy)."""
    a = cv2.getRotationMatrix2D((cx, cy), rot_deg, 1.0)
    a[:, 2] += (dx, dy)
    return a


def paste(
    dst: np.ndarray, src: np.ndarray, mask: np.ndarray, affine: np.ndarray, feather: float = 1.2
) -> tuple[np.ndarray, np.ndarray]:
    """Paste the masked part of ``src`` into ``dst`` through a 2x3 affine. Returns (image, pasted mask)."""
    h, w = dst.shape[:2]
    warped = cv2.warpAffine(src, affine, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    wm = cv2.warpAffine(mask.astype(np.float32), affine, (w, h), flags=cv2.INTER_LINEAR)
    alpha = cv2.GaussianBlur(cv2.erode(wm, np.ones((3, 3), np.uint8)), (0, 0), feather)[..., None]
    out = dst.astype(np.float32) * (1 - alpha) + warped.astype(np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8), wm > 0.5


def recolor(
    img: np.ndarray,
    mask: np.ndarray,
    hue_shift: int = 0,
    sat_scale: float = 1.0,
    val_scale: float = 1.0,
    min_sat: int = 60,
    hue_range: tuple[int, int] | None = None,
) -> np.ndarray:
    """Shift hue/saturation/brightness of the saturated pixels under the mask
    (optionally only those whose OpenCV hue, 0..179, lies in ``hue_range``)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    sel = mask & (hsv[..., 1] >= min_sat)
    if hue_range is not None:
        sel &= (hsv[..., 0] >= hue_range[0]) & (hsv[..., 0] <= hue_range[1])
    hsv[..., 0][sel] = (hsv[..., 0][sel] + hue_shift) % 180
    hsv[..., 1][sel] = np.clip(hsv[..., 1][sel] * sat_scale, 0, 255)
    hsv[..., 2][sel] = np.clip(hsv[..., 2][sel] * val_scale, 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    soft = cv2.GaussianBlur(sel.astype(np.float32), (0, 0), 0.8)[..., None]
    return np.clip(img.astype(np.float32) * (1 - soft) + out.astype(np.float32) * soft, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- camera + light


def view_h(
    canon_wh: tuple[int, int],
    *,
    zoom: float = 1.0,
    rot_deg: float = 0.0,
    shift: tuple[float, float] = (0, 0),
    tilt: tuple[float, float] = (0, 0),
    photo_wh: tuple[int, int] = PHOTO_WH,
) -> np.ndarray:
    """Homography canonical → photo (corner convention) for a virtual camera.

    The camera looks at a window of the canonical scene: the largest photo-shaped window
    divided by ``zoom``, rotated, shifted (fraction of canonical size) and keystoned
    (``tilt`` = fraction by which the far edge shrinks horizontally / vertically).
    """
    cw, ch = canon_wh
    pw, ph = photo_wh
    s = min(cw / pw, ch / ph) / zoom
    hw, hh = pw * s / 2, ph * s / 2
    tx, ty = tilt
    quad = np.array(
        [
            [-hw * (1 - tx), -hh * (1 - ty)],
            [hw * (1 - tx), -hh * (1 + ty)],
            [hw * (1 + tx), hh * (1 + ty)],
            [-hw * (1 + tx), hh * (1 - ty)],
        ]
    )
    r = np.deg2rad(rot_deg)
    rot = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
    quad = quad @ rot.T + np.array([cw / 2 + shift[0] * cw, ch / 2 + shift[1] * ch])
    if quad.min() < 0 or quad[:, 0].max() > cw or quad[:, 1].max() > ch:
        raise ValueError("camera window leaves the canonical scene — a real photo has no black border")
    dst = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], dtype=np.float32)
    return cv2.getPerspectiveTransform(quad.astype(np.float32), dst).astype(np.float64)


def render_view(canon: np.ndarray, h_corner: np.ndarray, photo_wh: tuple[int, int] = PHOTO_WH) -> np.ndarray:
    from cd_geometry import corner_to_index

    return cv2.warpPerspective(
        canon, corner_to_index(h_corner), photo_wh, flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT
    )


def relight(
    img: np.ndarray,
    *,
    gain: float = 1.0,
    gamma: float = 1.0,
    wb: tuple[float, float, float] = (1, 1, 1),
    gradient: tuple[float, float] = (0, 0),
    noise: float = 0.0,
    blur: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """Different exposure, tone curve, white balance (B, G, R gains), a left-right /
    top-bottom brightness ramp, sensor noise and focus blur."""
    h, w = img.shape[:2]
    x = (img.astype(np.float32) / 255.0) ** gamma * gain * np.array(wb, np.float32)
    gx, gy = gradient
    ramp = (
        1
        + gx * (np.linspace(-1, 1, w, dtype=np.float32)[None, :])
        + gy * (np.linspace(-1, 1, h, dtype=np.float32)[:, None])
    )
    x = x * ramp[..., None]
    if blur > 0:
        x = cv2.GaussianBlur(x, (0, 0), blur)
    if noise > 0:
        x = x + np.random.default_rng(seed).normal(0, noise / 255.0, x.shape).astype(np.float32)
    return np.clip(x * 255.0, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- scene → pair + key


def pad_plain(img: np.ndarray, pad: int) -> np.ndarray:
    """Extend a plain backdrop outward (edge colours, blurred) so the virtual cameras have
    room to move. Only for scenes whose border is empty background."""
    out = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    soft = cv2.GaussianBlur(out, (0, 0), 12)
    inner = np.zeros(out.shape[:2], np.float32)
    inner[pad:-pad, pad:-pad] = 1
    a = cv2.GaussianBlur(inner, (0, 0), 3)[..., None]
    a[pad + 8 : -pad - 8, pad + 8 : -pad - 8] = 1
    return np.clip(out * a + soft * (1 - a), 0, 255).astype(np.uint8)


def build_pair(canon: np.ndarray, scene: dict) -> dict:
    """Apply a scene's scripted changes. Returns photos, the true homography and the key."""
    before_c, after_c = canon.copy(), canon.copy()
    ch_, cw_ = canon.shape[:2]
    truth = []
    for c in scene["changes"]:
        mask = object_mask(canon, c["poly"], c.get("mask", "bg"), c.get("tau", 9.0))
        er = {"grow": c.get("grow", 7), "mode": c.get("erase", "surface"), "clone_from": c.get("clone_from")}
        parts: list[tuple[str, np.ndarray]] = []
        kind = c["kind"]
        if kind == "removed":
            after_c = erase(after_c, mask, **er)
            parts = [("at", mask)]
        elif kind == "added":
            before_c = erase(before_c, mask, **er)
            parts = [("at", mask)]
        elif kind == "moved":
            ys, xs = np.nonzero(mask)
            aff = rigid(float(xs.mean()), float(ys.mean()), c["to"][0], c["to"][1], c.get("rot", 0.0))
            after_c = erase(after_c, mask, **er)
            after_c, moved_mask = paste(after_c, canon, mask, aff)
            parts = [("from", mask), ("to", moved_mask)]
        elif kind == "changed":
            # a state change: either a new colour, or a detail that disappears (e.g. a display going dark)
            after_c = recolor(after_c, mask, **c["recolor"]) if "recolor" in c else erase(after_c, mask, **er)
            parts = [("at", mask)]
        else:
            raise ValueError(kind)
        truth.append({"id": c["id"], "kind": kind, "label": c["label"], "masks": parts})

    hb = view_h((cw_, ch_), **scene["view_before"])
    ha = view_h((cw_, ch_), **scene["view_after"])
    before = relight(render_view(before_c, hb), **scene.get("light_before", {"noise": 1.2, "seed": 1}))
    after = relight(render_view(after_c, ha), **scene["light_after"])

    key = []
    a_from_b = ha @ np.linalg.inv(hb)
    for t in truth:
        parts = []
        for role, m in t["masks"]:
            polys = [apply_h(hb, np.asarray(p)).round(1).tolist() for p in mask_polygons(m)]
            allpts = np.concatenate([np.asarray(p) for p in polys])
            for frame, pts in (("before", allpts), ("after", apply_h(a_from_b, allpts))):
                x, y, bw, bh = bbox_of_points(pts)
                ix = max(0.0, min(x + bw, PHOTO_WH[0]) - max(x, 0.0))
                iy = max(0.0, min(y + bh, PHOTO_WH[1]) - max(y, 0.0))
                if ix * iy < 0.7 * bw * bh:
                    raise ValueError(
                        f"{t['id']}/{role}: only {ix * iy / (bw * bh):.0%} of its box is inside the {frame} photo — move the camera or the edit"
                    )
            parts.append({"role": role, "bbox": [round(v, 1) for v in bbox_of_points(allpts)], "polygons": polys})
        key.append({"id": t["id"], "kind": t["kind"], "label": t["label"], "parts": parts})
    return {
        "before": before,
        "after": after,
        "before_canon": before_c,
        "after_canon": after_c,
        "h_after_to_before": (hb @ np.linalg.inv(ha)) / (hb @ np.linalg.inv(ha))[2, 2],
        "h_canon_to_before": hb,
        "truth": key,
    }
