import importlib.util
import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

_spec = importlib.util.spec_from_file_location(
    "product_studio_matte", Path(__file__).parents[1] / "pipelines" / "product-studio" / "ps_matte.py"
)
pm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pm)


def _disc(h=120, w=160, cx=80.0, cy=60.0, r=35.0, soft=3.0):
    """Antialiased disc matte: 1 inside, linear ramp of width `soft` at the edge."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.hypot(xx - cx, yy - cy)
    return np.clip((r - d) / soft + 0.5, 0, 1).astype(np.float32)


def test_alpha_bbox_is_tight_and_none_when_empty():
    a = np.zeros((50, 80), np.float32)
    assert pm.alpha_bbox(a) is None
    a[10:30, 20:60] = 1
    a[30, 20:60] = 0.01  # below the threshold: not part of the box
    assert pm.alpha_bbox(a) == (20, 10, 40, 20)
    assert pm.pad_bbox((20, 10, 40, 20), 6, 80, 50) == (14, 4, 52, 32)
    assert pm.pad_bbox((2, 1, 76, 48), 6, 80, 50) == (0, 0, 80, 50)  # clipped to the image


def test_clean_alpha_drops_detached_islands_but_keeps_soft_edges():
    a = _disc()
    a[5:8, 5:8] = 1.0  # speck far from the object
    a[100:104, 140:150] = 0.3  # faint detached smudge
    out = pm.clean_alpha(a)
    assert out[6, 6] == 0 and out[102, 145] == 0
    assert out[60, 80] == 1
    edge = (out > 0) & (out < 1)
    assert edge.sum() > 100  # the antialiased rim survived
    assert np.allclose(out[edge], a[edge])


def test_choke_moves_the_edge_inwards_only():
    a = (_disc(soft=0.01) > 0.5).astype(np.float32)
    out = pm.choke(a, 1.2)
    assert (out <= a + 1e-6).all()  # never grows
    assert out[60, 80] == 1  # interior untouched
    assert 0 < out.sum() < a.sum()
    lost = (a.sum() - out.sum()) / (2 * np.pi * 35)  # ≈ pixels of inward shift
    assert 0.3 < lost < 2.5
    assert pm.choke(a, 0) is a


def test_contact_line_and_footprint():
    a = np.zeros((100, 120), np.float32)
    a[20:80, 30:90] = 1  # body: lowest row 79 → 0.8
    a[80:100, 30:40] = 1  # left leg reaches the bottom → 1.0
    a[80:100, 80:90] = 1  # right leg
    line = pm.contact_line(a, n=12)
    assert len(line) == 12
    assert line[0] is None and line[2] is None and line[9] is None
    assert line[3] == 1.0 and line[8] == 1.0
    assert line[5] == 0.8
    assert pm.footprint(line) == (0.25, 0.75)  # spans both legs
    assert pm.footprint([None, None]) is None
    # a flat-bottomed object touches along its whole width
    assert pm.footprint(pm.contact_line(a[:80], n=12)) == (0.25, 0.75)


def test_convex_hull_encloses_object_in_normalised_coords():
    a = np.zeros((100, 200), np.float32)
    a[10:90, 50:150] = 1
    hull = np.array(pm.convex_hull(a))
    assert hull.min() >= 0 and hull.max() <= 1
    assert np.isclose(hull[:, 0].min(), 0.25) and np.isclose(hull[:, 0].max(), 0.75)
    assert np.isclose(hull[:, 1].min(), 0.10) and np.isclose(hull[:, 1].max(), 0.90)
    assert len(pm.convex_hull(_disc(), max_points=16)) <= 16
    assert pm.convex_hull(np.zeros((10, 10), np.float32)) == []


def test_premultiply_roundtrip_and_composite():
    rng = np.random.default_rng(0)
    rgb = rng.random((8, 8, 3), dtype=np.float32)
    a = rng.random((8, 8), dtype=np.float32)
    a[0, 0] = 0
    back = pm.unpremultiply(pm.premultiply(rgb, a), a)
    assert np.allclose(back[a > 1e-3], rgb[a > 1e-3], atol=1e-4)
    assert (back[0, 0] == 0).all()  # undefined colour under alpha 0 → 0, no NaN
    half = pm.composite(np.ones((2, 2, 3), np.float32), np.full((2, 2), 0.25, np.float32), (0.0, 0.0, 0.0))
    assert np.allclose(half, 0.25)


def test_resize_is_done_on_premultiplied_colour():
    # left half: opaque red. right half: fully transparent, but its stored colour is green.
    fg = np.zeros((4, 4, 3), np.float32)
    fg[:, :2, 0] = 1
    fg[:, 2:, 1] = 1
    a = np.zeros((4, 4), np.float32)
    a[:, :2] = 1
    out, oa = pm.resize_rgba(fg, a, (1, 1))
    assert np.isclose(oa[0, 0], 0.5)
    assert np.allclose(out[0, 0], [1, 0, 0], atol=1e-4)  # pure red: the hidden green did not bleed in
    naive = cv2.resize(fg, (1, 1), interpolation=cv2.INTER_AREA)
    assert naive.reshape(3)[1] > 0.4  # what straight-alpha resampling would have produced


def test_decontamination_removes_background_colour_from_edge_pixels():
    alpha = _disc(soft=6.0)
    fg_true = np.broadcast_to(np.array([0.9, 0.1, 0.1], np.float32), (*alpha.shape, 3))  # red product
    bg = np.broadcast_to(np.array([0.1, 0.8, 0.2], np.float32), (*alpha.shape, 3))  # green backdrop
    photo = pm.composite(fg_true, alpha, bg).astype(np.float32)
    out = pm.decontaminate(photo, alpha)

    edge = (alpha > 0.15) & (alpha < 0.9)
    before = np.abs(photo[edge] - fg_true[edge]).mean()
    after = np.abs(out[edge] - fg_true[edge]).mean()
    assert before > 0.25  # the raw photo pixels on the edge are visibly green-ish
    assert after < 0.25 * before  # the estimate is close to the true product colour
    # on a new white background the halo is gone: compare against the ideal composite
    ideal = pm.composite(fg_true, alpha, (1.0, 1.0, 1.0))
    naive_err = np.abs(pm.composite(photo, alpha, (1.0, 1.0, 1.0)) - ideal)[edge].mean()
    fixed_err = np.abs(pm.composite(out, alpha, (1.0, 1.0, 1.0)) - ideal)[edge].mean()
    assert fixed_err < 0.3 * naive_err
    # the product itself is never repainted: opaque pixels are the photo's pixels, bit for bit
    solid = alpha >= 0.985
    assert solid.sum() > 1000 and np.array_equal(out[solid], photo[solid])
    assert out.min() >= 0 and out.max() <= 1


def test_webp_alpha_roundtrip_keeps_straight_alpha():
    alpha = _disc()
    fg = np.zeros((*alpha.shape, 3), np.float32)
    fg[..., 0] = 0.8
    rgba = (np.dstack([fg, alpha]) * 255 + 0.5).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, "WEBP", quality=86, alpha_quality=92, method=4)
    back = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGBA"))
    assert np.abs(back[..., 3].astype(int) - rgba[..., 3].astype(int)).max() <= 6
    inside = alpha == 1
    assert np.abs(back[inside][:, 0].astype(int) - 204).max() <= 6  # colour not darkened by alpha (not premultiplied)


def test_checkerboard_shape():
    c = pm.checkerboard(40, 20, cell=10)
    assert c.shape == (20, 40, 3) and c[0, 0, 0] != c[0, 10, 0]
