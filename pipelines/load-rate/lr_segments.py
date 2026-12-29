"""Pure post-processing of segmentation masks: which regions are carton tops, how large they
are, and which true box each one corresponds to.

The segmentation model only says *which pixels belong together*. The size comes from
geometry: the region's top height from its depth points, then the floor cells of the merged
height map that are at that height and that project into the region."""

from __future__ import annotations

import cv2
import lr_geometry as g
import numpy as np

PARAMS = {
    "minPoints": 40,  # depth pixels of the region on a horizontal surface
    "levelBand": 0.05,  # m; cells within this of the region's top level belong to the top
    "minSide": 0.15,  # m; smaller regions are labels, tape, slivers
    "maxSide": 1.3,
    "minRectFill": 0.8,  # cells found / fitted rectangle (rejects L-shapes and merged regions)
    "maxOverlap": 0.5,  # a region whose cells are mostly taken by accepted regions is a duplicate
    "partMinShare": 0.2,  # a part must be at least this share of the group it belongs to
    "groupCover": 0.88,  # parts must cover this share of a region for it to count as a group
    "matchDistance": 0.06,  # m; centre and top-height tolerance when pairing with a true box
}


def carton_tops(
    masks: np.ndarray,
    points: np.ndarray,
    usable: np.ndarray,
    height: np.ndarray,
    cell: float,
    project_px,
    min_top: float,
) -> list[dict]:
    """masks [N, H, W] bool at the depth resolution of the colour camera, points [H, W, 3] its
    container-frame points, usable [H, W] (valid depth on a near-horizontal surface),
    height [ny, nx] the merged height map, project_px(points [M, 3]) -> [M, 2] pixel
    coordinates in the mask image. Returns accepted regions, largest first: mask index, top
    height and the fitted rectangle (lr_geometry.cells_rectangle).

    The model proposes regions at several granularities (a label, half a lid, a box, a row of
    boxes). Per region: its top level, then the floor cells at that level that project into
    it. Largest first, except that a region made up of two or more smaller box-like regions
    (together covering it) is a group of boxes and is skipped in favour of its parts."""
    ny, nx = height.shape
    jj, ii = np.mgrid[0:ny, 0:nx]
    centres = np.stack([(ii + 0.5) * cell, (jj + 0.5) * cell], axis=-1).reshape(-1, 2)
    hh, ww = masks.shape[1:]
    cands: list[dict] = []
    for mi in range(len(masks)):
        m = masks[mi] & usable
        if int(m.sum()) < PARAMS["minPoints"]:
            continue
        top = g.top_level(points[m])
        if top is None or top < min_top:
            continue
        px = project_px(np.c_[centres, np.full(len(centres), top)])
        u = np.floor(px[:, 0]).astype(np.int64)
        v = np.floor(px[:, 1]).astype(np.int64)
        inside = (u >= 0) & (u < ww) & (v >= 0) & (v < hh)
        in_mask = np.zeros(len(centres), dtype=bool)
        in_mask[inside] = masks[mi][v[inside], u[inside]]
        cells = in_mask.reshape(ny, nx) & (np.abs(height - top) < PARAMS["levelBand"])
        n_lab, lab = cv2.connectedComponents(cells.astype(np.uint8), connectivity=4)
        if n_lab <= 1:
            continue
        cells = lab == 1 + int(np.argmax(np.bincount(lab.ravel())[1:]))
        rect = g.cells_rectangle(cells, cell)
        if rect is None or not (PARAMS["minSide"] <= rect["w"] and rect["l"] <= PARAMS["maxSide"]):
            continue
        n = int(cells.sum())
        fill = n * cell * cell / (rect["l"] * rect["w"])
        if fill < PARAMS["minRectFill"]:
            continue
        cands.append({"mask": int(mi), "top": top, "rectFill": float(fill), "cellMask": cells, "n": n, **rect})
    cands.sort(key=lambda c: -c["n"])
    taken = np.zeros((ny, nx), dtype=bool)
    out: list[dict] = []
    for ci, c in enumerate(cands):
        if (c["cellMask"] & taken).sum() > PARAMS["maxOverlap"] * c["n"]:
            continue
        parts = [
            o["cellMask"]
            for o in cands[ci + 1 :]
            if o["n"] >= PARAMS["partMinShare"] * c["n"] and (o["cellMask"] & c["cellMask"]).sum() >= 0.9 * o["n"]
        ]
        union = np.zeros((ny, nx), dtype=bool)
        used = 0
        for part in parts:  # largest first; count only parts that add something new
            if (part & ~union).sum() >= 0.7 * part.sum():
                union |= part
                used += 1
        if used >= 2 and (union & c["cellMask"]).sum() >= PARAMS["groupCover"] * c["n"]:
            continue
        taken |= c["cellMask"]
        out.append(c)
    return [{k: v for k, v in c.items() if k not in ("cellMask", "n")} for c in out]


def match_truth(rect: dict, boxes: list[dict]) -> dict | None:
    """The true box whose top this region is: a box with nothing on it, centre and top height
    within matchDistance. None when there is no such box."""
    best, best_d = None, PARAMS["matchDistance"]
    for b in boxes:
        if not b["isTop"] or abs(b["z1"] - rect["top"]) > PARAMS["matchDistance"]:
            continue
        d = float(np.hypot(b["cx"] - rect["cx"], b["cy"] - rect["cy"]))
        if d < best_d:
            best, best_d = b, d
    return best


def mask_polygon(mask: np.ndarray, epsilon: float = 1.5) -> list[float]:
    """Outline of the largest connected part of a mask as a flat [x0, y0, x1, y1, ...] list in
    continuous pixel coordinates of the mask's own resolution."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    c = max(contours, key=cv2.contourArea)
    approx = cv2.approxPolyDP(c, epsilon, True).reshape(-1, 2).astype(np.float64) + 0.5
    return [round(float(v), 1) for v in approx.ravel()] if len(approx) >= 3 else []
