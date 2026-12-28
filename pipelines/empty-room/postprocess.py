"""Pure post-processing for Empty Room AI (numpy / OpenCV / scipy only, no torch).

Unit-tested in tests/test_empty_room.py. Conventions: masks are boolean [H, W] arrays,
boxes are [x0, y0, x1, y1] in pixels (origin top-left), images are uint8 RGB [H, W, 3].
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

# ---------------------------------------------------------------- detection boxes


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return float(inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter))


def filter_boxes(
    boxes: np.ndarray, scores: np.ndarray, image_size: tuple[int, int], *, max_area_frac: float, nms_iou: float
) -> list[int]:
    """Class-agnostic NMS, best score first; boxes covering most of the image are dropped."""
    w, h = image_size
    kept: list[int] = []
    for i in np.argsort(-scores, kind="stable"):
        b = boxes[i]
        if (b[2] - b[0]) * (b[3] - b[1]) > max_area_frac * w * h:
            continue
        if all(box_iou(b, boxes[j]) <= nms_iou for j in kept):
            kept.append(int(i))
    return kept


def hallucination_score(boxes: np.ndarray, scores: np.ndarray, hole: np.ndarray, *, known: np.ndarray | None = None) -> float:
    """How strongly a detector still sees furniture inside a repainted region.

    The detector is run on the inpainted image; the result is the highest confidence among
    boxes lying mostly inside `hole` that do not match (IoU ≥ 0.5) one of `known` — things
    that really are still in the photo. 0.0 = nothing found. Used to pick, among several
    diffusion samples, one that did not invent new furniture.
    """
    hits = [float(s) for b, s in zip(boxes, scores, strict=True) if len(flagged_boxes(b[None], np.array([s]), hole, known=known, threshold=0.0))]
    return max(hits, default=0.0)


# ---------------------------------------------------------------- mask refinement


def _disk(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def dilate(mask: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return mask.copy()
    return cv2.dilate(mask.astype(np.uint8), _disk(r)).astype(bool)


def clean_mask(mask: np.ndarray, *, min_component_frac: float = 0.05, close_radius: int = 2) -> np.ndarray:
    """Drop specks (components smaller than a fraction of the largest one) and close hairline gaps."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(mask, dtype=bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = 1 + np.flatnonzero(areas >= min_component_frac * areas.max())
    out = np.isin(labels, keep)
    if close_radius > 0:
        out = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_CLOSE, _disk(close_radius)).astype(bool)
    return out


def fill_holes(mask: np.ndarray, blocked: np.ndarray | None = None) -> np.ndarray:
    """Fill enclosed holes (the floor seen between chair legs must be repainted too).

    Holes that contain pixels of `blocked` (another object, e.g. a table standing on a rug)
    are left open, so one object never swallows another.
    """
    filled = ndimage.binary_fill_holes(mask)
    holes = filled & ~mask
    if blocked is None or not holes.any():
        return filled
    labels, n = ndimage.label(holes)
    if n == 0:
        return filled
    touched = np.unique(labels[blocked & holes])
    return mask | (holes & ~np.isin(labels, touched[touched > 0]))


def hull_lower(mask: np.ndarray, blocked: np.ndarray | None = None, *, lower_frac: float = 0.5) -> np.ndarray:
    """Add the convex hull of the lower part of a mask (the leg zone of chairs and tables).

    SAM often traces thin legs only partly; the floor seen between the legs has to be
    repainted anyway, so the whole zone spanned by the legs is taken. `blocked` (other
    objects) is never included.
    """
    ys, xs = np.nonzero(mask)
    if len(ys) < 3:
        return mask.copy()
    cut = int(ys.max() - lower_frac * (ys.max() - ys.min() + 1))
    sel = ys >= cut
    pts = np.stack([xs[sel], ys[sel]], 1).astype(np.int32)
    if len(pts) < 3:
        return mask.copy()
    hull = np.zeros(mask.shape, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(pts), 1)
    extra = hull.astype(bool)
    if blocked is not None:
        extra &= ~blocked
    return mask | extra


def resolve_objects(
    masks: np.ndarray, scores: np.ndarray, *, dup_iou: float, part_containment: float, min_area_frac: float
) -> tuple[list[int], np.ndarray]:
    """Decide which detections are separate objects and give every pixel to at most one of them.

    * near-duplicate masks (IoU > dup_iou): the higher detector score wins
    * a mask lying mostly inside a larger one (containment > part_containment) is a part of
      it or sits on it (cushion on a sofa) → merged into the larger object
    * remaining partial overlaps go to the smaller object (usually the one in front)
    * objects that end up smaller than min_area_frac of the image are dropped

    Returns (kept indices into `masks`, exclusive masks [K, H, W]).
    """
    n = len(masks)
    area = masks.reshape(n, -1).sum(1).astype(np.float64)
    alive = [bool(a > 0) for a in area]
    merged = masks.copy()
    order = sorted(range(n), key=lambda i: -scores[i])
    for a_pos, i in enumerate(order):  # duplicates
        if not alive[i]:
            continue
        for j in order[a_pos + 1 :]:
            if not alive[j]:
                continue
            inter = np.logical_and(masks[i], masks[j]).sum()
            if inter and inter / (area[i] + area[j] - inter) > dup_iou:
                alive[j] = False
    by_area = sorted((i for i in range(n) if alive[i]), key=lambda i: -area[i])
    for a_pos, big in enumerate(by_area):  # parts
        if not alive[big]:
            continue
        for small in by_area[a_pos + 1 :]:
            if alive[small] and np.logical_and(masks[big], masks[small]).sum() > part_containment * area[small]:
                merged[big] |= masks[small]
                alive[small] = False
    kept = [i for i in range(n) if alive[i]]
    owner = np.full(masks.shape[1:], -1, dtype=np.int32)
    for i in sorted(kept, key=lambda i: -merged[i].sum()):  # smaller objects painted last → win overlaps
        owner[merged[i]] = i
    final = [i for i in kept if (owner == i).sum() >= min_area_frac * owner.size]
    return final, np.stack([owner == i for i in final]) if final else np.zeros((0, *masks.shape[1:]), bool)


def pick_mask(masks: np.ndarray, ious: np.ndarray, box: np.ndarray, *, iou_slack: float = 0.1) -> int:
    """Choose among SAM's alternative masks for one box prompt.

    SAM returns masks at several granularities. For removal the most complete one is wanted
    (seat *and* legs), so the largest mask is taken among those that SAM itself rates within
    `iou_slack` of its best and that stay inside the detector box (≥ 90 % of their area).
    """
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    best = float(ious.max())
    choice, choice_area = int(np.argmax(ious)), -1
    for k, m in enumerate(masks):
        area = int(m.sum())
        if area == 0 or ious[k] < best - iou_slack:
            continue
        inside = int(m[max(y0, 0) : y1 + 1, max(x0, 0) : x1 + 1].sum())
        if inside >= 0.9 * area and area > choice_area:
            choice, choice_area = k, area
    return choice


def support_pairs(
    objs: np.ndarray,
    *,
    contact_px: int = 6,
    bottom_frac: float = 0.35,
    min_contact_frac: float = 0.3,
    gap_frac: list[float] | None = None,
) -> list[tuple[int, int]]:
    """(carrier, carried) pairs: object `carried` stands on object `carrier` (TV on a sideboard).

    Image-space heuristic: the bottom part of the carried object touches the carrier over at
    least `min_contact_frac` of its width, and below that contact the carrier continues
    further down than the carried object's lowest point (so a lamp standing on the floor in
    front of a cabinet does not count). Each object gets at most one carrier (largest contact).

    `gap_frac[i]` (optional) lets object i hover: a gap of up to that fraction of its own
    height is bridged. Used for small items whose mask misses their base — a candle
    segmented without its holder still belongs to the sideboard below it.
    """
    n = len(objs)
    pairs: list[tuple[int, int]] = []
    for y in range(n):
        ys, xs = np.nonzero(objs[y])
        if len(ys) == 0:
            continue
        bottom, height = int(ys.max()), int(ys.max() - ys.min() + 1)
        band = objs[y].copy()
        band[: max(0, int(bottom - bottom_frac * height))] = False
        band_cols = np.flatnonzero(band.any(0))
        gap = int(gap_frac[y] * height) if gap_frac else 0
        near = dilate(band, contact_px)
        if gap > contact_px:  # look straight down, not sideways
            near = near | cv2.dilate(band.astype(np.uint8), np.ones((2 * gap + 1, 1), np.uint8)).astype(bool)
        best: tuple[int, int] | None = None
        for x in range(n):
            if x == y:
                continue
            cols = np.flatnonzero((near & objs[x]).any(0))
            cols = np.intersect1d(cols, band_cols)
            if len(cols) < max(2, min_contact_frac * len(band_cols)):
                continue
            height_idx = np.arange(objs[x].shape[0])[:, None]
            lowest = (objs[x][:, cols] * height_idx).max(0)  # lowest carrier pixel in each contact column
            if np.median(lowest) <= bottom + contact_px:
                continue
            if best is None or len(cols) > best[1]:
                best = (x, len(cols))
        if best:
            pairs.append((best[0], y))
    return pairs


def attach_parts(objs: np.ndarray, parts: np.ndarray, *, contact_px: int = 8) -> np.ndarray:
    """Merge loose parts (a leg, a cable) into the object each one touches most. Returns new masks.

    A part that touches no object within `contact_px` is ignored; pixels already owned by
    another object are never taken over.
    """
    out = objs.copy()
    if len(objs) == 0:
        return out
    owned = objs.any(0)
    for part in parts:
        near = dilate(part, contact_px)
        contact = [int((near & o).sum()) for o in objs]
        k = int(np.argmax(contact))
        if contact[k] > 0:
            out[k] |= part & ~(owned & ~objs[k])
    return out


def bridge_down(child: np.ndarray, parent: np.ndarray) -> np.ndarray:
    """The gap between a hovering child and the parent below it (e.g. the candle holder).

    For every column of the child, the pixels from the child's lowest point down to the
    first parent pixel. Columns with no parent pixel below stay empty.
    """
    out = np.zeros_like(child, dtype=bool)
    h = child.shape[0]
    rows = np.arange(h)[:, None]
    cols = np.flatnonzero(child.any(0))
    if len(cols) == 0:
        return out
    bottom = (child[:, cols] * rows).max(0)  # lowest child pixel per column
    below = parent[:, cols] & (rows > bottom[None, :])
    first = np.where(below.any(0), below.argmax(0), -1)
    for c, b, f in zip(cols, bottom, first, strict=True):
        if f > b:
            out[b + 1 : f, c] = True
    return out


def descendants(pairs: list[tuple[int, int]], n: int) -> list[list[int]]:
    """For each object, everything standing on it directly or indirectly (sorted indices)."""
    children: dict[int, list[int]] = {i: [] for i in range(n)}
    for carrier, carried in pairs:
        children[carrier].append(carried)
    out = []
    for i in range(n):
        seen: set[int] = set()
        stack = list(children[i])
        while stack:
            c = stack.pop()
            if c not in seen and c != i:
                seen.add(c)
                stack += children[c]
        out.append(sorted(seen))
    return out


# ---------------------------------------------------------------- shadow heuristic


def grow_shadow(
    image: np.ndarray,
    obj: np.ndarray,
    blocked: np.ndarray,
    *,
    reach_frac: float = 0.3,
    min_reach: int = 10,
    max_reach: int = 110,
    lower_frac: float = 0.35,
    darker_ratio: float = 0.86,
    max_chroma_delta: float = 14.0,
    max_area_frac: float = 0.6,
) -> np.ndarray:
    """Heuristic cast/contact-shadow mask next to an object (not a learned shadow detector).

    A shadow darkens the floor without changing its colour much. So, around the lower part
    of the object (rows below `bottom - lower_frac * height`), within `reach` pixels:

      1. take a reference ring just outside that band and use its median Lab colour as
         "the floor here"
      2. mark band pixels that are darker than `darker_ratio` × the reference lightness
         while staying within `max_chroma_delta` of its a/b chroma
      3. keep only marked regions connected to the object's outline (region growing)
      4. give up if the result is larger than `max_area_frac` of the object — then it is
         probably a dark floor/rug, not a shadow

    `blocked` are pixels of other objects; they are never added.
    """
    ys, xs = np.nonzero(obj)
    empty = np.zeros_like(obj, dtype=bool)
    if len(ys) == 0:
        return empty
    height, width = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    reach = int(np.clip(reach_frac * max(height, width), min_reach, max_reach))
    rows = np.zeros_like(obj, dtype=bool)
    rows[max(0, int(ys.max() - lower_frac * height)) :, :] = True
    near = dilate(obj, reach)
    free = ~obj & ~blocked & rows
    band = near & free
    ring = dilate(near, int(1.2 * reach)) & ~near & free
    if band.sum() < 20 or ring.sum() < 50:
        return empty
    lab = cv2.cvtColor(cv2.GaussianBlur(image, (5, 5), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
    ref = np.median(lab[ring], axis=0)
    darker = lab[..., 0] < darker_ratio * ref[0]
    same_hue = np.hypot(lab[..., 1] - ref[1], lab[..., 2] - ref[2]) < max_chroma_delta
    cand = band & darker & same_hue
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, _disk(1)).astype(bool)
    # region growing: keep candidates connected to the object (its outline is blurry, so a
    # few pixels of slack bridge the transition between object and shadow)
    seed = dilate(obj, 4)
    labels, n = ndimage.label(cand | seed)
    if n == 0:
        return empty
    obj_labels = np.unique(labels[seed])
    shadow = np.isin(labels, obj_labels[obj_labels > 0]) & cand
    if shadow.sum() > max_area_frac * obj.sum():
        return empty
    return shadow


# ---------------------------------------------------------------- removal masks, alpha, patches


def removal_masks(objs: np.ndarray, shadows: np.ndarray, *, dilate_px: int, intrude_px: int) -> np.ndarray:
    """Per-object region to repaint: object ∪ shadow, dilated to swallow soft edges.

    The dilation may enter a neighbouring object by at most `intrude_px` (so removing one
    object does not repaint the edge of the object next to it).
    """
    out = np.zeros_like(objs)
    union = objs.any(0)
    for i, (o, s) in enumerate(zip(objs, shadows, strict=True)):
        others = union & ~o
        out[i] = dilate(o | s, dilate_px) & ~(others & ~dilate(o, intrude_px))
    return out


def closer_to(own: np.ndarray, others: np.ndarray, *, slack_px: float = 0.0) -> np.ndarray:
    """True where a pixel is at least as close to `own` as to `others` (+ slack).

    Repaint regions of neighbouring objects are dilated and would overlap; giving every
    in-between pixel to the nearest object keeps the per-object patches from painting over
    each other (a patch computed with the neighbour still present would otherwise bring
    the neighbour's fringe back after the neighbour was removed).
    """
    if not others.any():
        return np.ones_like(own, dtype=bool)
    d_own = cv2.distanceTransform((~own).astype(np.uint8), cv2.DIST_L2, 3)
    d_other = cv2.distanceTransform((~others).astype(np.uint8), cv2.DIST_L2, 3)
    return d_own <= d_other + slack_px


def expand_region(region: np.ndarray, protect: np.ndarray, *, grow_px: int, close_px: int) -> np.ndarray:
    """A more generous repaint region for diffusion inpainting.

    Thin leftovers next to a removed object (a chair-leg tip, the gap between a leg and its
    shadow) make a diffusion model paint new furniture around them, so the region is grown
    by `grow_px` and gaps narrower than ~2 × `close_px` are closed. `protect` (objects that
    stay in the photo) is never entered.
    """
    grown = dilate(region, grow_px)
    if close_px > 0:
        pad = close_px + 1  # closing must not treat the image border as background
        padded = np.pad(grown, pad, mode="edge").astype(np.uint8)
        grown = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, _disk(close_px)).astype(bool)[pad:-pad, pad:-pad]
    return (grown & ~protect) | region


def flagged_boxes(
    boxes: np.ndarray, scores: np.ndarray, hole: np.ndarray, *, known: np.ndarray | None, threshold: float, min_inside: float = 0.5
) -> np.ndarray:
    """Detector boxes that count as invented furniture: confident, mostly inside `hole`, not `known`."""
    h, w = hole.shape
    keep = []
    for b, s in zip(boxes, scores, strict=True):
        x0, y0 = max(int(b[0]), 0), max(int(b[1]), 0)
        x1, y1 = min(int(np.ceil(b[2])), w), min(int(np.ceil(b[3])), h)
        if s < threshold or x1 <= x0 or y1 <= y0:
            continue
        if known is not None and any(box_iou(b, k) >= 0.5 for k in known):
            continue
        if hole[y0:y1, x0:x1].mean() >= min_inside:
            keep.append(b)
    return np.array(keep, np.float32).reshape(-1, 4)


def match_colors(generated: np.ndarray, original: np.ndarray, hole: np.ndarray, *, sigmas: tuple[float, ...] = (12, 40, 120)) -> np.ndarray:
    """Remove the colour/brightness drift of a diffusion result relative to the photo.

    An inpainting UNet re-renders the whole frame, and its output is often slightly darker
    or greyer than the input everywhere — invisible on its own, a visible patch once only
    the hole is pasted back. Outside the hole both images show the same scene, so
    `original - generated` there measures the drift. Its low-frequency part is extended
    into the hole by normalised convolution (nearby surroundings count most; coarser scales
    take over deep inside large holes) and added to the generated pixels.

    Returns the corrected image (uint8); only meaningful inside `hole`.
    """
    valid = (~hole).astype(np.float32)
    if valid.sum() < 16:
        return generated.copy()
    diff = (original.astype(np.float32) - generated.astype(np.float32)) * valid[..., None]
    field = np.zeros_like(diff)
    weight = np.zeros(hole.shape, np.float32)
    for sigma in sigmas:  # fine to coarse: each scale fills what the finer ones could not reach
        w = cv2.GaussianBlur(valid, (0, 0), sigma)
        d = cv2.GaussianBlur(diff, (0, 0), sigma)
        conf = np.clip(w / 0.05, 0, 1) * (1 - weight)
        field += conf[..., None] * d / np.maximum(w, 1e-6)[..., None]
        weight += conf
    mean = diff.reshape(-1, 3).sum(0) / valid.sum()
    field += (1 - weight)[..., None] * mean
    return np.clip(np.round(generated.astype(np.float32) + field), 0, 255).astype(np.uint8)


def novel_colour_fraction(
    candidate: np.ndarray,
    original: np.ndarray,
    hole: np.ndarray,
    *,
    ring_px: int = 60,
    tolerance: float = 18.0,
    sigma: float = 3.0,
    min_share: float = 0.003,
) -> float:
    """Fraction of the repainted pixels whose colour does not occur around the hole.

    An emptied region should show more of what surrounds it — the same wall and floor.
    Colours (blurred, 8-bit Lab) are collected from a ring of `ring_px` around the hole in
    the original photo, ignoring colours that make up less than `min_share` of the ring. A
    repainted pixel is "novel" when it is further than `tolerance` from all of them. A dark
    wainscot or a grey radiator painted onto a white wall scores high; more white wall ~0.
    """
    ring = dilate(hole, ring_px) & ~hole
    if not hole.any() or ring.sum() < 50:
        return 0.0
    step = 8  # Lab quantisation of the colour histogram

    def cubes(img: np.ndarray, where: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), sigma), cv2.COLOR_RGB2LAB)
        return (lab[where] // step).astype(np.int32)

    n = 256 // step
    hist = np.zeros((n, n, n), np.int64)
    np.add.at(hist, tuple(cubes(original, ring).T), 1)
    present = hist >= max(3, min_share * ring.sum())
    if not present.any():
        return 0.0
    distance = ndimage.distance_transform_edt(~present) * step  # Lab distance to the nearest ring colour
    c = cubes(candidate, hole)
    return float((distance[c[:, 0], c[:, 1], c[:, 2]] > tolerance).mean())


def feather_alpha(mask: np.ndarray, feather_px: int) -> np.ndarray:
    """Float alpha in [0, 1]: exactly 1 on the mask, fading to 0 within ~feather_px outside it."""
    if feather_px <= 0:
        return mask.astype(np.float32)
    dist = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
    return np.clip(1.0 - dist / feather_px, 0.0, 1.0).astype(np.float32)


def patch_alpha(region: np.ndarray, own: np.ndarray, others: np.ndarray, *, feather_px: int, intrude_px: int) -> np.ndarray:
    """Alpha of an object's patch: the feathered repaint region, cut off hard at other objects.

    The soft edge is fine against floor and wall, but it must not reach into a neighbouring
    object: when that neighbour is still in the photo and this patch shows the all-removed
    image, a feather would blend "no neighbour" into the neighbour's edge.
    """
    alpha = feather_alpha(region, feather_px)
    alpha[others & ~dilate(own, intrude_px)] = 0.0
    return alpha


def alpha_bbox(alpha: np.ndarray) -> tuple[int, int, int, int]:
    """[x, y, w, h] of the non-zero alpha support."""
    ys, xs = np.nonzero(alpha > 0)
    return int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)


def extract_patch(inpainted: np.ndarray, alpha: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """RGBA uint8 patch (inpainted colour + alpha) cropped to the alpha support, and its [x, y, w, h]."""
    x, y, w, h = alpha_bbox(alpha)
    rgba = np.dstack([inpainted[y : y + h, x : x + w], np.round(alpha[y : y + h, x : x + w] * 255).astype(np.uint8)])
    return rgba, (x, y, w, h)


def paste_patch(canvas: np.ndarray, rgba: np.ndarray, xy: tuple[int, int]) -> np.ndarray:
    """Source-over composite of an RGBA patch onto an RGB canvas (what the browser canvas does)."""
    x, y = xy
    h, w = rgba.shape[:2]
    out = canvas.astype(np.float32).copy()
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    out[y : y + h, x : x + w] = out[y : y + h, x : x + w] * (1 - a) + rgba[..., :3].astype(np.float32) * a
    return np.round(out).astype(np.uint8)


def neighbour_pairs(alphas: np.ndarray, objs: np.ndarray, *, margin_px: int) -> list[list[int]]:
    """Pairs [i, j] (i < j) whose repaint regions touch, overlap or reach into the other object.

    `alphas[i]` is the repaint alpha of object i including whatever stands on it, so a
    carrier and the things it carries are always neighbours of each other.
    """
    n = len(alphas)
    sup = [dilate(a > 0, margin_px) for a in alphas]
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            if (sup[i] & sup[j]).any() or (sup[i] & objs[j]).any() or (sup[j] & objs[i]).any():
                pairs.append([i, j])
    return pairs


# ---------------------------------------------------------------- composition rule (mirrored in compose.ts)


def in_front(a: np.ndarray, b: np.ndarray, *, reach_px: int = 8) -> bool:
    """Whether object `a` stands in front of neighbouring object `b` (image-space heuristic).

    On a floor seen from eye height, whatever touches the floor lower in the picture is
    closer to the camera. The two objects' lowest points are compared around the image
    columns where they meet — widened by half the width of the narrower object, so that a
    chair is judged by its feet even when only its armrest overlaps the other object, while
    a long sideboard that reaches the bottom edge far away from the chair is judged by the
    end the chair stands at. Falls back to shared columns, then to the whole objects.
    """
    xa, xb = np.flatnonzero(a.any(0)), np.flatnonzero(b.any(0))
    cols = np.flatnonzero((dilate(a, reach_px) & dilate(b, reach_px)).any(0))
    if len(cols) == 0:
        cols = np.intersect1d(xa, xb)
    if len(cols) == 0 or len(xa) == 0 or len(xb) == 0:
        lo, hi = 0, a.shape[1]
    else:
        widen = int(0.5 * min(xa.max() - xa.min() + 1, xb.max() - xb.min() + 1))
        lo, hi = max(0, cols.min() - widen), min(a.shape[1], cols.max() + widen + 1)
    rows = np.arange(a.shape[0])[:, None]
    return int((a[:, lo:hi] * rows).max()) > int((b[:, lo:hi] * rows).max())


def behind_lists(objs: np.ndarray, pairs: list[list[int]], carries: list[list[int]]) -> list[list[int]]:
    """For each object, the neighbours standing behind it (their hidden parts are what its
    removal would reveal). Something standing on a piece of furniture is in front of it."""
    behind: list[list[int]] = [[] for _ in objs]
    for i, j in pairs:
        if j in carries[i]:
            front = j
        elif i in carries[j]:
            front = i
        else:
            front = i if in_front(objs[i], objs[j]) else j
        behind[front].append(j if front == i else i)
    return [sorted(b) for b in behind]


def composition_plan(
    selected: set[int], order: list[int], behind: list[list[int]], carries: list[list[int]] | None = None
) -> list[tuple[int, str]]:
    """Which precomputed result to draw for each removed object, in drawing order.

    'solo'  — the object's own patch: inpainted with it, whatever stands on it and the
              neighbours in front of it removed; everything behind it still in the photo
    'joint' — the pixels come from the image in which *all* objects were inpainted together

    Objects standing on a removed object are skipped: the carrier's patch already covers
    them. An object uses 'joint' when every neighbour *behind* it is removed as well (then
    nothing that should still be visible is hidden behind it; neighbours in front keep
    their own pixels either way); otherwise 'solo'. Solo patches are drawn first, joint
    ones last (both in `order`). `selected` must be closed under `carries` (removing a
    carrier removes what it carries).
    """
    carries = carries or [[] for _ in behind]
    covered = {c for i in selected for c in carries[i]}
    chosen = [(i, "joint" if set(behind[i]) <= selected else "solo") for i in order if i in selected and i not in covered]
    return [c for c in chosen if c[1] == "solo"] + [c for c in chosen if c[1] == "joint"]


def compose(
    original: np.ndarray,
    empty: np.ndarray,
    patches: list[tuple[np.ndarray, tuple[int, int, int, int]]],
    selected: set[int],
    order: list[int],
    behind: list[list[int]],
    carries: list[list[int]] | None = None,
) -> np.ndarray:
    """Reference implementation of what the browser draws for a selection."""
    out = original.copy()
    for i, kind in composition_plan(selected, order, behind, carries):
        rgba, (x, y, w, h) = patches[i]
        if kind == "joint":
            rgba = np.dstack([empty[y : y + h, x : x + w], rgba[..., 3]])
        out = paste_patch(out, rgba, (x, y))
    return out


# ---------------------------------------------------------------- polygons


def mask_to_polygons(mask: np.ndarray, *, epsilon: float = 1.2) -> list[list[float]]:
    """Outer contours as flat [x0, y0, x1, y1, ...] in image pixels; holes are dropped."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in contours:
        c = cv2.approxPolyDP(c, epsilon, True)
        if len(c) >= 3 and cv2.contourArea(c) >= 16:
            polys.append([float(v) for v in c.reshape(-1)])
    return polys
