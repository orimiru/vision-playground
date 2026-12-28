import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "empty_room_postprocess", Path(__file__).parents[1] / "pipelines" / "empty-room" / "postprocess.py"
)
pp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pp)


def _rect(h, w, y0, y1, x0, x1):
    m = np.zeros((h, w), bool)
    m[y0:y1, x0:x1] = True
    return m


# ---------------------------------------------------------------- boxes


def test_filter_boxes_nms_and_drops_huge_boxes():
    boxes = np.array([[10, 10, 50, 50], [12, 12, 52, 52], [0, 0, 100, 95], [60, 60, 90, 90]], np.float32)
    scores = np.array([0.5, 0.9, 0.95, 0.4], np.float32)
    kept = pp.filter_boxes(boxes, scores, (100, 100), max_area_frac=0.65, nms_iou=0.6)
    assert kept == [1, 3]  # room-sized box dropped, duplicate suppressed by the better one


# ---------------------------------------------------------------- mask refinement


def test_clean_mask_drops_specks_and_closes_gaps():
    m = _rect(100, 100, 20, 60, 20, 60)
    m[40, 20:60] = False  # hairline gap
    m[90:92, 90:92] = True  # speck
    out = pp.clean_mask(m)
    assert out[40, 30] and not out[90, 90]
    assert not pp.clean_mask(np.zeros((10, 10), bool)).any()


def test_fill_holes_skips_holes_owned_by_another_object():
    rug = _rect(100, 100, 10, 90, 10, 90)
    rug[20:30, 20:30] = False  # floor seen through → fill
    rug[50:70, 50:70] = False  # a table stands here → keep open
    table = _rect(100, 100, 52, 68, 52, 68)
    out = pp.fill_holes(rug, blocked=table)
    assert out[25, 25]
    assert not out[60, 60] and not out[51, 51]
    assert pp.fill_holes(rug)[60, 60]


def test_resolve_objects_merges_parts_drops_duplicates_and_splits_overlaps():
    sofa = _rect(100, 200, 20, 80, 10, 110)
    sofa_dup = _rect(100, 200, 20, 80, 12, 110)
    cushion = _rect(100, 200, 30, 45, 20, 40)  # inside the sofa → part of it
    table = _rect(100, 200, 60, 95, 90, 150)  # overlaps the sofa partly → separate, in front
    speck = _rect(100, 200, 0, 2, 190, 192)
    masks = np.stack([sofa, sofa_dup, cushion, table, speck])
    scores = np.array([0.9, 0.5, 0.8, 0.7, 0.6])
    kept, excl = pp.resolve_objects(masks, scores, dup_iou=0.6, part_containment=0.7, min_area_frac=0.004)
    assert kept == [0, 3]
    assert not (excl[0] & excl[1]).any()  # exclusive ownership
    assert excl[0][35, 30]  # cushion pixels belong to the sofa
    assert excl[1][70, 100] and not excl[0][70, 100]  # overlap goes to the smaller object


# ---------------------------------------------------------------- shadow heuristic


def _floor_scene():
    """Light floor, a box-shaped object, a darker shadow to its lower right, an unrelated dark blob."""
    img = np.full((200, 300, 3), (180, 160, 130), np.uint8)
    obj = _rect(200, 300, 60, 140, 100, 160)
    img[obj] = (60, 60, 200)
    shadow = _rect(200, 300, 125, 150, 160, 190) | _rect(200, 300, 140, 150, 100, 160)
    img[shadow & ~obj] = (126, 112, 91)  # same hue, 70 % brightness
    far = _rect(200, 300, 170, 190, 20, 40)
    img[far] = (126, 112, 91)
    return img, obj, shadow & ~obj, far


def test_grow_shadow_finds_adjacent_darker_floor_only():
    img, obj, shadow, far = _floor_scene()
    got = pp.grow_shadow(img, obj, np.zeros_like(obj))
    inter = (got & shadow).sum()
    assert inter > 0.8 * shadow.sum()  # most of the true shadow
    assert (got & ~shadow).sum() < 0.1 * shadow.sum()  # hardly anything else
    assert not (got & far).any() and not (got & obj).any()


def test_grow_shadow_ignores_colour_changes_blocked_pixels_and_dark_floors():
    img, obj, shadow, _ = _floor_scene()
    red = img.copy()
    red[shadow] = (150, 40, 40)  # darker but a different colour → not a shadow
    assert not pp.grow_shadow(red, obj, np.zeros_like(obj)).any()
    assert not (pp.grow_shadow(img, obj, shadow) & shadow).any()  # other objects are never added
    dark = img.copy()
    dark[130:, :] = (100, 89, 72)  # whole floor strip dark → too large to be this object's shadow
    dark[obj] = (60, 60, 200)
    assert not pp.grow_shadow(dark, obj, np.zeros_like(obj), max_area_frac=0.3).any()


# ---------------------------------------------------------------- removal masks, patches


def test_removal_masks_dilate_but_respect_neighbours():
    a = _rect(100, 100, 30, 70, 20, 50)
    b = _rect(100, 100, 30, 70, 50, 80)  # touching a
    none = np.zeros((2, 100, 100), bool)
    r = pp.removal_masks(np.stack([a, b]), none, dilate_px=8, intrude_px=2)
    assert r[0][50, 14] and not r[0][50, 10]  # grew ~8 px into free space
    assert r[0][50, 51] and not r[0][50, 54]  # but only ~2 px into the neighbour
    assert (r[0] | r[1])[50, 45]


def test_feather_alpha_is_one_on_mask_and_fades_out():
    m = _rect(50, 50, 20, 30, 20, 30)
    a = pp.feather_alpha(m, 4)
    assert (a[m] == 1).all()
    assert 0 < a[25, 31] < 1 and a[25, 36] == 0
    assert a[25, 31] > a[25, 32]


def test_patch_roundtrip_equals_inpainted_inside_mask_and_original_outside():
    rng = np.random.default_rng(0)
    original = rng.integers(0, 255, (80, 120, 3), dtype=np.uint8)
    inpainted = rng.integers(0, 255, (80, 120, 3), dtype=np.uint8)
    mask = _rect(80, 120, 20, 50, 30, 90)
    alpha = pp.feather_alpha(mask, 4)
    rgba, (x, y, w, h) = pp.extract_patch(inpainted, alpha)
    assert (x, y, w, h) == pp.alpha_bbox(alpha) and rgba.shape == (h, w, 4)
    assert w < 120 and h < 80  # cropped
    out = pp.paste_patch(original, rgba, (x, y))
    assert (out[mask] == inpainted[mask]).all()
    assert (out[alpha == 0] == original[alpha == 0]).all()


def test_neighbour_pairs():
    a = _rect(60, 200, 20, 40, 10, 50)
    b = _rect(60, 200, 20, 40, 55, 90)  # 5 px from a
    c = _rect(60, 200, 20, 40, 150, 190)  # far away
    objs = np.stack([a, b, c])
    alphas = np.stack([pp.feather_alpha(pp.dilate(o, 2), 3) for o in objs])
    assert pp.neighbour_pairs(alphas, objs, margin_px=2) == [[0, 1]]


# ---------------------------------------------------------------- composition


def test_in_front_compares_lowest_points_near_where_the_objects_meet():
    board = _rect(200, 300, 100, 140, 80, 300)  # long sideboard …
    board[140:200, 220:300] = True  # … that reaches the bottom edge far to the right
    chair = _rect(200, 300, 90, 120, 40, 100)  # armrest overlaps the board's left end …
    chair[120:170, 40:60] = True  # … but its feet, further left, stand lower than the board does there
    assert pp.in_front(chair, board) and not pp.in_front(board, chair)
    far = _rect(200, 300, 20, 60, 10, 30)  # shares no columns with the board
    assert pp.in_front(board, far)


def test_behind_lists_put_carried_objects_in_front_of_their_carrier():
    objs = _sideboard_scene()  # 0 board, 1 TV (on board), 2 lamp (floor, in front), 3 candle
    behind = pp.behind_lists(objs, [[0, 1], [0, 2]], pp.descendants([(0, 1)], 4))
    assert behind == [[], [0], [0], []]  # board is behind the TV and behind the lamp


def test_composition_plan_uses_joint_when_everything_behind_is_removed():
    # 0 sideboard (nothing behind it), 1 chair in front of the sideboard, 2 lamp in front of chair and sideboard, 3 far sofa
    order, behind = [0, 1, 2, 3], [[], [0], [0, 1], []]
    assert pp.composition_plan(set(), order, behind) == []
    assert pp.composition_plan({0}, order, behind) == [(0, "joint")]  # chair and lamp keep their own pixels
    assert pp.composition_plan({3}, order, behind) == [(3, "joint")]
    assert pp.composition_plan({1}, order, behind) == [(1, "solo")]  # the sideboard must continue behind the chair
    assert pp.composition_plan({1, 2}, order, behind) == [(1, "solo"), (2, "solo")]
    assert pp.composition_plan({0, 1}, order, behind) == [(0, "joint"), (1, "joint")]
    assert pp.composition_plan({0, 2}, order, behind) == [(2, "solo"), (0, "joint")]  # the chair is still behind the lamp
    assert pp.composition_plan({0, 1, 2, 3}, order, behind) == [(i, "joint") for i in order]


def test_compose_matches_solo_and_joint_results():
    h, w = 60, 160
    original = np.full((h, w, 3), 200, np.uint8)
    a, b = _rect(h, w, 20, 40, 20, 60), _rect(h, w, 20, 45, 62, 100)  # b reaches lower: in front of a
    original[a], original[b] = (255, 0, 0), (0, 0, 255)
    objs = np.stack([a, b])
    removal = pp.removal_masks(objs, np.zeros_like(objs), dilate_px=3, intrude_px=1)
    alphas = np.stack([pp.patch_alpha(removal[i], objs[i], objs[1 - i], feather_px=2, intrude_px=1) for i in (0, 1)])
    assert alphas[0][30, 66] == 0 and alphas[0][30, 17] > 0  # no feather into the neighbour, feather into free space
    pairs = pp.neighbour_pairs(alphas, objs, margin_px=2)
    assert pairs == [[0, 1]]
    behind = pp.behind_lists(objs, pairs, [[], []])
    assert behind == [[], [0]]
    solo = [original.copy(), original.copy()]
    solo[0][removal[0]] = (10, 10, 10)
    solo[1][removal[1]] = (20, 20, 20)
    empty = original.copy()
    empty[removal.any(0)] = (99, 99, 99)
    patches = [pp.extract_patch(s, al) for s, al in zip(solo, alphas, strict=True)]

    assert (pp.compose(original, empty, patches, set(), [0, 1], behind) == original).all()
    front = pp.compose(original, empty, patches, {1}, [0, 1], behind)  # a is still behind b → b's own patch
    assert (front[removal[1]] == 20).all() and (front[a & ~removal[1]] == (255, 0, 0)).all()
    back = pp.compose(original, empty, patches, {0}, [0, 1], behind)  # nothing behind a → pixels of `empty`
    assert (back[removal[0]] == 99).all() and (back[b & ~removal[0]] == (0, 0, 255)).all()
    both = pp.compose(original, empty, patches, {0, 1}, [0, 1], behind)
    assert (both[removal.any(0)] == 99).all()
    far = alphas.max(0) == 0
    assert (both[far] == original[far]).all()


def test_mask_to_polygons_returns_flat_outline():
    polys = pp.mask_to_polygons(_rect(50, 50, 10, 30, 10, 40))
    assert len(polys) == 1 and len(polys[0]) % 2 == 0
    xs, ys = polys[0][0::2], polys[0][1::2]
    assert (min(xs), max(xs), min(ys), max(ys)) == (10, 39, 10, 29)


# ---------------------------------------------------------------- SAM mask choice, parts, support


def test_pick_mask_prefers_the_most_complete_mask_inside_the_box():
    seat = _rect(100, 100, 20, 50, 20, 60)
    whole = _rect(100, 100, 20, 80, 20, 60)  # seat + legs
    spill = _rect(100, 100, 0, 100, 0, 100)  # leaks far outside the box
    masks = np.stack([seat, whole, spill])
    box = np.array([18, 18, 62, 82], np.float32)
    assert pp.pick_mask(masks, np.array([0.95, 0.90, 0.93]), box) == 1
    assert pp.pick_mask(masks, np.array([0.95, 0.70, 0.93]), box) == 0  # SAM distrusts the larger one


def test_attach_parts_joins_a_leg_to_the_object_it_touches():
    sofa = _rect(100, 200, 20, 60, 10, 90)
    table = _rect(100, 200, 30, 60, 120, 180)
    leg = _rect(100, 200, 62, 80, 80, 88)  # 2 px below the sofa
    stray = _rect(100, 200, 90, 95, 150, 155)  # touches nothing
    out = pp.attach_parts(np.stack([sofa, table]), np.stack([leg, stray]))
    assert out[0][70, 84] and not out[1][70, 84]
    assert not out.any(0)[92, 152]
    assert (out[1] == table).all()


def _sideboard_scene():
    board = _rect(200, 300, 100, 180, 80, 280)
    tv = _rect(200, 300, 40, 100, 200, 270)  # stands on the board
    lamp = _rect(200, 300, 30, 195, 60, 80) | _rect(200, 300, 185, 195, 50, 95)  # on the floor, in front
    candle = _rect(200, 300, 60, 80, 120, 126)  # mask misses the holder: hovers 20 px above the board
    return np.stack([board, tv, lamp, candle])


def test_support_pairs_and_descendants():
    objs = _sideboard_scene()
    assert pp.support_pairs(objs) == [(0, 1)]  # TV on board; the lamp reaches lower than the board; the candle hovers
    assert sorted(pp.support_pairs(objs, gap_frac=[0, 0, 0, 1.2])) == [(0, 1), (0, 3)]  # small items may hover
    assert pp.descendants([(0, 1), (1, 3)], 4) == [[1, 3], [3], [], []]


def test_bridge_down_fills_the_gap_between_a_hovering_item_and_its_carrier():
    objs = _sideboard_scene()
    gap = pp.bridge_down(objs[3], objs[0])
    assert gap[80:100, 120:126].all() and gap.sum() == 20 * 6
    assert not pp.bridge_down(objs[2], objs[1]).any()  # nothing below the lamp


def test_expand_region_grows_closes_gaps_and_respects_what_stays():
    region = _rect(100, 200, 20, 60, 20, 80) | _rect(100, 200, 20, 60, 90, 120)  # 10 px slit between two parts
    stay = _rect(100, 200, 20, 60, 124, 160)
    out = pp.expand_region(region, stay, grow_px=6, close_px=8)
    assert out[40, 85]  # slit closed
    assert out[40, 15] and not out[40, 5]  # grown by ~6 px
    assert not (out & stay).any()
    assert (out & region).sum() == region.sum()


def test_flagged_boxes_and_hallucination_score():
    hole = _rect(100, 200, 20, 90, 20, 120)
    boxes = np.array([[50, 30, 110, 80], [100, 40, 190, 80], [40, 40, 60, 60], [25, 25, 70, 85]], np.float32)
    scores = np.array([0.6, 0.9, 0.2, 0.8], np.float32)
    known = np.array([[26, 26, 70, 84]], np.float32)  # something that really is still there
    flagged = pp.flagged_boxes(boxes, scores, hole, known=known, threshold=0.3)
    assert flagged.tolist() == [[50, 30, 110, 80]]  # outside-the-hole, weak and known boxes are not flagged
    assert pp.hallucination_score(boxes, scores, hole, known=known) == np.float32(0.6)
    assert pp.hallucination_score(boxes, scores, hole) == np.float32(0.8)
    assert pp.hallucination_score(boxes[1:2], scores[1:2], hole) == 0.0


def test_composition_plan_skips_objects_carried_by_a_removed_object():
    # 0 = sideboard carrying 1 = TV; 2 = chair in front of the sideboard
    order, behind, carries = [0, 1, 2], [[], [0], [0]], [[1], [], []]
    assert pp.composition_plan({1}, order, behind, carries) == [(1, "solo")]
    assert pp.composition_plan({0, 1}, order, behind, carries) == [(0, "joint")]  # the TV is covered by the sideboard's patch
    assert pp.composition_plan({0, 1, 2}, order, behind, carries) == [(0, "joint"), (2, "joint")]


def test_match_colors_removes_a_smooth_brightness_drift():
    rng = np.random.default_rng(1)
    original = rng.integers(90, 160, (120, 160, 3)).astype(np.uint8)
    hole = _rect(120, 160, 40, 90, 50, 120)
    ramp = np.linspace(-20, -8, 160)[None, :, None]  # generated frame is darker, more so on the left
    generated = np.clip(original.astype(np.float32) + ramp, 0, 255).astype(np.uint8)
    generated[hole] = np.clip(120 + ramp[0, 50:120].repeat(50, 0).reshape(-1, 1) + 0 * generated[hole], 0, 255).astype(np.uint8)
    fixed = pp.match_colors(generated, original, hole)
    truth = 120  # what the hole content would be without the drift
    assert abs(float(fixed[hole].mean()) - truth) < 2.5
    assert abs(float(generated[hole].mean()) - truth) > 10  # the drift was real
    # no information outside the hole → unchanged
    assert (pp.match_colors(generated, original, np.ones_like(hole)) == generated).all()


def test_novel_colour_fraction_ranks_a_plain_fill_before_an_invented_dark_band():
    photo = np.full((120, 160, 3), (205, 200, 190), np.uint8)  # wall
    photo[80:] = (170, 120, 70)  # wooden floor
    hole = _rect(120, 160, 30, 110, 30, 130)
    refill = photo.copy()  # slightly different shades of the same wall and floor
    refill[:80] = (200, 196, 188)
    refill[80:] = (165, 118, 72)
    plain = np.where(hole[..., None], refill, photo)
    banded = plain.copy()
    banded[55:80, 30:130] = (40, 50, 70)  # a dark wainscot that was never there
    assert pp.novel_colour_fraction(plain, photo, hole) < 0.02
    assert pp.novel_colour_fraction(banded, photo, hole) > 0.2
    assert pp.novel_colour_fraction(banded, photo, np.zeros_like(hole)) == 0.0


def test_hull_lower_fills_the_leg_zone_but_not_other_objects():
    chair = _rect(100, 100, 20, 50, 30, 70)  # seat
    chair[50:90, 30:33] = True  # left leg
    chair[50:90, 67:70] = True  # right leg
    other = _rect(100, 100, 80, 90, 45, 55)
    out = pp.hull_lower(chair, blocked=other)
    assert out[70, 50]  # floor between the legs
    assert not out[85, 50]  # another object standing there is left alone
    assert not out[30, 20] and (out & chair).sum() == chair.sum()
    assert (pp.hull_lower(np.zeros((10, 10), bool)) == 0).all()


def test_closer_to_splits_the_gap_between_two_objects():
    a = _rect(40, 100, 10, 30, 10, 30)
    b = _rect(40, 100, 10, 30, 50, 70)  # 20 px gap between a and b
    mine = pp.closer_to(a, b)
    assert mine[20, 35] and not mine[20, 45]  # the gap is split down the middle
    assert mine[a].all() and not mine[b].any()
    assert pp.closer_to(a, b, slack_px=3)[20, 41] and not pp.closer_to(a, b, slack_px=3)[20, 42]
    assert pp.closer_to(a, np.zeros_like(a)).all()
    # regions grown from both objects no longer overlap (beyond the slack)
    ra, rb = pp.dilate(a, 15) & pp.closer_to(a, b), pp.dilate(b, 15) & pp.closer_to(b, a)
    assert (ra & rb).sum() <= 40  # only the equidistant column
