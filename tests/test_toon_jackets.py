"""The jackets (`tools/toon_jackets.py`), on the made-up person of `toon_dressed.py`: run with `python tests/test_toon_jackets.py` (numpy only).

A suit closes over a shirt, a blazer hangs open over a blouse. What a jacket has and no other top: a front cut open, whose left side lies over the right one of a man; lapels
that lie on the chest and have a notch; a collar that stands behind the neck; and under it only what one sees of what is worn there."""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "tools")]
import toon_clothes  # noqa: E402
import toon_jackets  # noqa: E402
import toon_legs  # noqa: E402
import toon_outfits  # noqa: E402
import toon_tailor  # noqa: E402
import toon_tops  # noqa: E402
import toon_words  # noqa: E402
from toon_dressed import JOINTS, person, run_all, standing_over  # noqa: E402
from test_toon_tops_kinds import folded  # noqa: E402

INNER = {"suit": dict(kind="shirt", pattern="stripes", colours=dict(cloth=(225, 60, 50), stripe=(238, 238, 238), button=(232, 214, 60)), cut=dict(order=(("cloth", 1), ("stripe", 1)), repeat=0.042, level=True)),
         "blazer": dict(kind="blouse", pattern="plain", colours=dict(cloth=(232, 214, 60))), "coat": dict(kind="blouse", pattern="plain", colours=dict(cloth=(232, 214, 60)))}
SEX = {"suit": "male", "blazer": "female", "coat": "male"}
MADE = {}
COLOURS = dict(cloth=(50, 80, 220), tie=(180, 30, 40))


def worn(kind, whole=False, tie=True):
    """The made-up person, of whole skin or not, in this jacket, a suit with a tie or not: (look, the top as `cut_and_painted` gives it)."""
    if kind == "suit" and not tie:
        with mock.patch.dict(MADE, clear=True), mock.patch.dict(COLOURS, clear=True, cloth=COLOURS["cloth"]):
            made = worn("suit", whole)
        return MADE.setdefault(("open", whole), made)
    if (kind, whole) not in MADE:
        look = person(SEX[kind], whole=whole)
        look.collar, look.name = toon_clothes.neckline_of(look), "nobody"
        toon_outfits.OUTFITS["nobody"] = {"top": dict(kind=kind, pattern="plain", colours={word: ink for word, ink in COLOURS.items() if word == "cloth" or kind == "suit"}, under=INNER[kind])}
        try:
            MADE[kind, whole] = look, toon_clothes.cut_and_painted(look, 512)["top"]
        finally:
            del toon_outfits.OUTFITS["nobody"]
    return MADE[kind, whole]


def outside(cloth, *names):
    """Some pieces of a cloth as a surface."""
    triangles = cloth.triangles(*names)
    return SimpleNamespace(points=cloth.at, triangles=triangles, normals=toon_tailor.normals_of(cloth.at, triangles))


def test_a_jacket_can_be_sewn_and_painted():
    for kind in toon_jackets.KINDS:
        look, top = worn(kind, tie=False)
        cloth = top.cloth
        used = np.unique(np.concatenate([piece.grid[piece.grid >= 0] for piece in cloth.pieces.values()]))
        assert np.isfinite(cloth.at[used]).all() and np.isfinite(top.sheet.colour).all(), kind
        turned = {name: folded(cloth.at, cloth.pieces[name].grid) for name in ("front", "back", "left", "right")}
        assert max(turned.values()) < 90, (kind, turned)
        assert len(cloth.triangles()) < 9000, (kind, len(cloth.triangles()))
        seen = top.sheet.colour.reshape(-1, 3)
        seen = seen[seen.max(axis=1) > 0.25]
        for name, colour in {"cloth": (50, 80, 220), **INNER[kind]["colours"]}.items():
            share = (toon_tailor.unit(seen) @ toon_tailor.unit(np.array(colour, float)) > 0.992).mean()
            assert share > (0.0002 if name == "button" else 0.004), (kind, name, share)


def test_no_skin_stands_over_a_jacket():
    for kind in toon_jackets.KINDS:
        look, top = worn(kind)
        cover = toon_clothes.covering({"top": top})
        skin = look.skin.points + toon_tailor.tucked(cover, look.skin, gives=toon_tops.under_the_neckline(look, top.cut, top.how))
        for points, triangles, edge, *_ in cover:
            over = np.nan_to_num(standing_over(skin, points, triangles))
            inside = np.sqrt(((skin[:, None] - edge[None, ::3]) ** 2).sum(axis=2)).min(axis=1) > 0.025
            bad = (over > 0.0005) & (over < 0.02) & inside
            assert bad.sum() <= 0.005 * len(skin), (kind, int(bad.sum()))


def test_a_suit_closes_and_a_blazer_does_not():
    for kind in toon_jackets.KINDS:
        look, top = worn(kind)
        at, m, how = top.cloth.at, top.cut, top.how
        left, right = at[m.left_edge], at[m.right_edge]
        button = m.low + how["buttons"][0][0] * (m.hole[0][2] - m.low)
        x = [float(np.interp(button, edge[:m.first, 2], edge[:m.first, 0])) for edge in (left, right)]
        if kind == "suit":
            assert x[0] < -0.004 and x[1] > 0.004, (x, "neither side goes over the middle")
            both = [toon_jackets.met_from_the_front(outside(top.cloth, "front"), np.array([0.0]), np.array([button]))]
            half = m.front.shape[1] // 2
            sides = [np.unique(part[part >= 0]) for part in (m.front[:, half:], m.front[:, :half])]
            behind = [toon_tailor.near(np.array([[0.0, -1.0, button]]), SimpleNamespace(points=at, triangles=np.array([row for row in top.cloth.triangles("front") if np.isin(row, side).all()])))[2][0, 1]
                      for side in sides]
            assert behind[0] < behind[1] - 0.003, (behind, both, "the left side of a man's jacket lies over the right one")
        else:
            assert x[0] - x[1] > 0.04, (x, "an open jacket shows what is under it")
        # Down from the button both sides are the same but for that.
        assert np.abs(left[:, 2] - right[:, 2]).max() < 0.002 and np.abs(left[:, 0] + right[:, 0]).max() < 0.004


def test_the_corner_at_the_hem_is_round():
    for kind in toon_jackets.KINDS:
        _, top = worn(kind)
        m = top.cut
        line = np.concatenate([top.cloth.at[m.front[0, m.front.shape[1] // 2:][:6]][::-1], top.cloth.at[m.left_edge[1:6]]])[:, [0, 2]]
        way = toon_tailor.unit(np.diff(line, axis=0))
        turns = np.degrees(np.arccos(np.clip((way[1:] * way[:-1]).sum(axis=1), -1, 1)))
        assert turns.max() < 40, (kind, turns.round(1), "a corner in the hem")


def test_lapels_lie_on_the_chest():
    for kind in toon_jackets.KINDS:
        _, top = worn(kind)
        cloth, m, how = top.cloth, top.cut, top.how
        grid, long = m.lapel, len(m.left_edge) - m.first
        body = outside(cloth, "front", "back", "left", "right")
        for part in (np.s_[:, 3:long], np.s_[:, -long:-3]):
            over = standing_over(cloth.at[grid[:-2][part].ravel()], body.points, body.triangles)
            assert np.nanmin(over) > 0.0015 and np.nanmax(over) < 0.016, (kind, np.nanmin(over), np.nanmax(over))
        # From the lower end it grows wider up to its tip; the notch is narrower than the tip and than the corner of the collar beside it.
        wide = np.linalg.norm(cloth.at[grid[0]] - cloth.at[grid[-1]], axis=1)[:long]
        tip = long - 6
        assert (np.diff(wide[:tip + 1]) > -0.001).all(), (kind, wide.round(4))
        assert wide[tip] > wide[tip + 1] + 0.010 and wide[tip + 2] > wide[tip + 1] + 0.004, (kind, wide.round(4))


def test_the_edge_of_a_collar_is_one_line():
    """`cut_straight`: over a lapel that goes up and down the edge of the leaf lies in one plane and bends one way only."""
    side = np.linspace(0, 0.06, 41)
    grid = np.arange(41 * 41).reshape(41, 41)
    x, z = np.meshgrid(np.linspace(-0.02, 0.08, 41), np.linspace(-0.05, 0.05, 41))
    points = np.stack([x, -0.002 * np.sin(x * 300), z], axis=-1).reshape(-1, 3)
    a, b, c, d = (part.ravel() for part in (grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]))
    under = SimpleNamespace(points=points, triangles=np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]))
    under.normals = toon_tailor.normals_of(points, under.triangles)
    edge = np.stack([side[::4], -0.004 - 0.002 * np.sin(side[::4] * 300), 0 * side[::4]], axis=1)
    rows = np.stack([edge + (0, 0, 0.01 * k) for k in range(3)])
    made = toon_jackets.cut_straight(np.concatenate([rows, rows[:, ::-1] + (0, 0, 0.0)], axis=1), len(edge) - 1, under, 0.003)[0, :len(edge)]
    bend = np.diff(made[:, 1], 2)
    assert (bend > -1e-9).all() or (bend < 1e-9).all(), bend
    assert (made[1:-1, 1] < -0.002 * np.sin(made[1:-1, 0] * 300) - 0.0005).all(), made


def test_the_blouse_in_a_blazer_leaves_the_neck_bare():
    """As `toon_words` cuts it: a V in front, unless who wears it asks for a polo neck; and the fold of the collar goes round level, with no point beside the neck."""
    look, _ = worn("blazer")
    lowest = {}
    for name, more in (("open", {}), ("polo", dict(polo=(0.5, -0.046)))):
        how = {**toon_jackets.JACKETS["blazer"]["female"], **toon_words.CUTS["female"]["blazer"], **more, "colours": {}}
        cloth, m = toon_jackets.jacket(look, how)
        band = cloth.at[cloth.pieces["band"].grid]
        lowest[name] = band[..., 2].max(axis=0).min()
        fold = cloth.at[m.lapel[5]]
        side = np.degrees(np.abs(m.collar.angle(fold))) > 60
        assert np.ptp(fold[side, 2]) < 0.030, (name, np.ptp(fold[side, 2]))
    assert lowest["open"] < lowest["polo"] - 0.030, lowest


def test_a_collar_stands_behind_the_neck():
    for kind in toon_jackets.KINDS:
        _, top = worn(kind)
        grid, how = top.cut.lapel, top.how
        column = grid.shape[1] // 2
        seam, high, low = top.cloth.at[grid[-1, column]], top.cloth.at[grid[-3, column]], top.cloth.at[grid[0, column]]
        assert 0.7 * how["rise"] < high[2] - seam[2] < 1.3 * how["rise"], (kind, high - seam)
        assert low[2] < seam[2] - 0.010, (kind, "the leaf of the collar hides the seam it is sewn on by")


def test_what_is_worn_under_it_stays_under_it():
    for kind in toon_jackets.KINDS:
        look, top = worn(kind)
        cloth = top.cloth
        front = outside(cloth, "front", "back", "left", "right")
        over = standing_over(cloth.at[np.unique(cloth.pieces["bib"].grid)], front.points, front.triangles)
        assert np.nanmax(over) < -0.001, (kind, np.nanmax(over))
        # And the skin under that.
        skin = standing_over(cloth.at[np.unique(cloth.pieces["bib"].grid[:-1])], look.skin.points, look.skin.triangles)
        assert np.nanmin(skin) > 0.0015, (kind, np.nanmin(skin))


def test_beside_the_neck_it_stays_down():
    """The front of what is worn under a jacket was met from in front beside the neck too: on the back of the shoulders, or under the chin. Two points stood up to the face."""
    for kind in toon_jackets.KINDS:
        look, top = worn(kind, True)
        at = top.cloth.at[top.cloth.pieces["bib"].grid]
        assert at[..., 2].max() < at[-1, :, 2].max() + 0.004, (kind, at[..., 2].max(), at[-1, :, 2].max())
        long = max(np.linalg.norm(np.diff(at, axis=axis), axis=-1).max() for axis in (0, 1))
        assert long < 0.095, (kind, long, "a face that reaches from the chest to the chin")


def test_a_shirt_is_light_in_the_opening():
    """The shade of the jacket lies on it, and yet a white shirt is white there."""
    for kind in toon_jackets.KINDS:
        _, top = worn(kind, True)
        part = top.sheet.colour[top.sheet.part("bib").box].max(axis=-1)
        assert np.median(part) > 0.86 * np.max(INNER[kind]["colours"]["cloth"]) / 255, (kind, np.median(part))


def test_the_buttons_of_the_shirt_have_a_shade_with_no_tie_over_them():
    _, top = worn("suit", tie=False)
    sheet, cloth = top.sheet, top.cloth
    assert "tie" not in cloth.pieces
    part, buttons = sheet.part("bib"), [name for name in cloth.pieces if name.startswith("button shirt")]
    light, bib, wide = sheet.colour[part.box].mean(axis=2), cloth.pieces["bib"], top.how["shirt_button"]
    places, shades = np.zeros((len(cloth.at), 2)), []
    places[bib.grid[bib.grid >= 0]] = bib.uv[bib.grid >= 0]
    for name in buttons:
        middle = cloth.at[np.unique(cloth.triangles(name))].mean(axis=0)[None]
        corners, shares, _ = toon_tailor.near(middle, outside(cloth, "bib"))
        up = (shares[0][:, None] * places[outside(cloth, "bib").triangles[corners[0]]]).sum(axis=0)[1]
        # At its height, the cloth close beside it against that farther out on the strip: the shirt has level stripes here.
        level, aside = np.abs(part.v - up) < 0.002, np.abs(part.u)
        shades.append(light[level & (aside < wide + 0.001)].mean() / light[level & (aside > wide + 0.005) & (aside < 0.0135)].mean())
    assert len(shades) > 3 and max(shades) < 0.80, shades


def test_the_square_of_silk_is_two_soft_corners_out_of_the_pocket():
    """It was a flat strip with two teeth: now two folded corners, one before the other, each full in its middle; and none comes through the strip of the pocket."""
    look = person("male")
    look.collar, look.name = toon_clothes.neckline_of(look), "nobody"
    toon_outfits.OUTFITS["nobody"] = {"top": dict(kind="suit", pattern="plain", colours=dict(cloth=(50, 80, 220), square=(200, 40, 40)), under=INNER["suit"])}
    try:
        top = toon_clothes.cut_and_painted(look, 512)["top"]
    finally:
        del toon_outfits.OUTFITS["nobody"]
    cloth = top.cloth
    front, behind, strip = (cloth.at[cloth.pieces[name].grid] for name in ("square", "square behind", "welt"))
    mouth = strip[-2, 1:-1].mean(axis=0)
    assert front[..., 2].max() - mouth[2] > 0.012 and behind[..., 2].max() > front[..., 2].max(), "both look out, the one behind higher"
    out = cloth.normals("welt")[cloth.pieces["welt"].grid[-2, 1:-1]].mean(axis=0)
    # Its foot lies no farther out than the strip it comes from.
    assert max(((corner[0] - mouth) @ out).max() for corner in (front, behind)) < 0.0015, [((corner[0] - mouth) @ out).max() for corner in (front, behind)]
    x, y = top.sheet.plain["square"]
    light = top.sheet.colour[y:y + 12, x:x + 12].mean(axis=2)
    assert light[0].mean() < 0.80 * light[10].mean(), "dark where it comes out of the pocket"


def test_the_edge_of_a_lapel_runs_straight_up_to_its_tip():
    for kind in toon_jackets.KINDS:
        _, top = worn(kind)
        grid, long = top.cut.lapel, len(top.cut.left_edge) - top.cut.first
        line = top.cloth.at[grid[0, 1:long - 5]][:, [0, 2]]
        way = line[-1] - line[0]
        aside = (line - line[0]) @ np.array([-way[1], way[0]]) / np.linalg.norm(way)
        assert np.linalg.norm(way) > 0.08 and np.abs(aside).max() < 0.007, (kind, np.linalg.norm(way), aside.round(4))
        # And it begins as high as told.
        low, high = top.cloth.at[top.cut.front[0]][:, 2].min(), top.cloth.at[top.cut.left_edge[top.cut.first], 2]
        assert high > low + 0.10, (kind, low, high)


def test_the_slit_behind_is_one_side_over_the_other():
    """Its edge stands on the back as thick as cloth, down to the hem, and its far side goes into the back."""
    for kind in ("suit", "blazer"):
        cloth = worn(kind)[1].cloth
        grid, back = cloth.pieces["vent"].grid, SimpleNamespace(points=cloth.at, triangles=cloth.triangles("back"))
        _, _, place = toon_tailor.near(cloth.at[grid].reshape(-1, 3), back)
        far = np.linalg.norm(cloth.at[grid] - place.reshape(grid.shape + (3,)), axis=2)
        assert (far[1:4, 2] > 0.0022).all() and far[3:].max() < 0.0060, (kind, far.round(4))
        # At the hem it stands open: the corner of the side under it is lifted, by no more than told.
        hem = cloth.at[cloth.pieces["back"].grid[0]]
        middle = len(hem) // 2
        nick = hem[middle, 2] - (hem[middle - 1, 2] + hem[middle + 1, 2]) / 2
        assert 0.008 < nick < worn(kind)[1].how["opens"] + 0.003 and far[:3].max() < 0.0060 + worn(kind)[1].how["opens"], (kind, nick, far.round(4))


def test_buttons_are_darker_than_their_cloth_and_on_white_hardly():
    under = toon_clothes.inks(dict(colours=dict(cloth=(28, 40, 78)), under=dict(colours=dict(cloth=(200, 220, 240)))))
    assert all(0.80 * light < button < 0.95 * light for button, light in zip(under["under button"], (200, 220, 240))), under
    navy, white = (np.array(toon_clothes.inks(dict(colours=dict(cloth=cloth)))["button"]) / cloth for cloth in ((28, 40, 78), (240, 236, 226)))
    assert np.allclose(navy, 0.80, atol=0.02) and np.allclose(white, 0.92, atol=0.02), (navy, white)
    assert toon_clothes.inks(dict(colours=dict(cloth=(28, 40, 78), button=(1, 2, 3))))["button"] == (1, 2, 3)


def test_whole_skin_goes_in_under_what_lies_on_it():
    """The trunk under the trunk, each arm under its own sleeve, the neck under the stand of the collar; and of the head nothing."""
    for kind in toon_jackets.KINDS:
        look, top = worn(kind, True)
        cover = toon_clothes.covering({"top": top})
        pieces = {name: np.unique(piece.grid[piece.grid >= 0]) for name, piece in top.cloth.pieces.items()}
        sleeves = [any(np.isin(faces, pieces[side]).any() for side in ("left", "right")) and not np.isin(faces, pieces["front"][len(pieces["front"]) // 3:]).all() for _, faces, *_ in cover]
        assert len(cover) == (4 if kind == "suit" else 3) and sleeves[1] and sleeves[2], (kind, len(cover), sleeves)
        step = np.linalg.norm(toon_clothes.drawn_in(look, {"top": top}), axis=1)
        head = look.skin.weights[:, look.bones.index("Head")]
        assert not step[head > 0.5].any() and (step > 0.004).mean() > 0.2, (kind, step[head > 0.5].max(), (step > 0.004).mean())


def test_the_rim_of_a_collar_goes_as_the_neck_in_it():
    look, top = worn("suit", True)
    stand = top.cloth.clings
    # (Column by column: a low collar is lower in front than its seam is behind.)
    assert len(stand) == 3 and (top.cloth.at[stand[0], 2] > top.cloth.at[top.cloth.stand[-1], 2]).all(), "its rim, not all of it"
    triangle, shares, _ = toon_tailor.near(top.cloth.at[stand.ravel()], look.skin)
    own = (shares[:, :, None] * look.skin.weights[look.skin.triangles[triangle]]).sum(axis=1)
    assert np.abs(top.follow[stand.ravel()] - own).max() < 0.12, np.abs(top.follow[stand.ravel()] - own).max()


def leaf_under_the_jacket(top):
    """How far under the jacket (metres, less than 0 where it is in sight, NaN where there is nothing over it) each place of the leaf of the shirt's collar lies, and at how many degrees from the middle in front."""
    cloth, how, m = top.cloth, top.how, top.cut
    leaf = cloth.pieces["collar"].grid[: how["leaf_rows"]]
    fold = cloth.at[cloth.pieces["collar"].grid[how["leaf_rows"]]]
    out, up = fold - m.collar.origin, m.collar.axes[2]
    way = toon_tailor.unit(toon_tailor.unit(out - toon_tailor.dot(out, up)[:, None] * up) + 0.8 * up)
    under = toon_jackets.first_met(outside(cloth, "front", "back", "lapel"), cloth.at[leaf].reshape(-1, 3), np.repeat(way[None], len(leaf), axis=0).reshape(-1, 3))
    return under.reshape(leaf.shape), np.degrees(np.abs(m.collar.angle(fold)))


def tucked_in():
    """The suit with the points of the shirt's collar in the opening of the jacket and under its lapels, not over them."""
    if "in" not in MADE:
        with mock.patch.dict(MADE, clear=True), mock.patch.dict(toon_jackets.TAILORED, collar_out=False):
            made = worn("suit", True)
        MADE["in"] = made
    return MADE["in"]


def test_the_points_of_the_shirts_collar_lie_over_the_lapels():
    _, top = worn("suit", True)
    under, front = leaf_under_the_jacket(top)
    assert top.how["collar_out"] and np.nanmax(under[:3, front < 55]) < 0.0005, under[:3, front < 55].round(4)
    # It lies flat on them: its point no more than a finger's breadth over what it lies on.
    point = under[0, front < 20]
    assert np.isfinite(point).all() and point.min() > -0.012, (point.round(4), "the points reach the lapels and lie on them")
    # And its edge nowhere turns up over the leaf it belongs to.
    leaf, up = top.cloth.pieces["collar"].grid, top.cut.collar.axes[2]
    down = toon_tailor.dot(top.cloth.at[leaf[1]] - top.cloth.at[leaf[0]], up)
    assert down[1:-1].min() > -0.002, down.round(4)


def test_the_points_of_that_collar_are_even():
    _, top = worn("suit", True)
    edge = top.cloth.at[top.cut.collar_grid[0]]
    assert np.abs(edge - edge[::-1] * (-1, 1, 1)).max() < 0.003, np.abs(edge - edge[::-1] * (-1, 1, 1)).max()


def test_the_two_collars_go_as_one_at_their_folds():
    """The fold of the jacket's goes with the neck as that of the shirt in it, or a gap opens between them as the arms hang."""
    for _, top in (worn("suit", True), tucked_in()):
        fold, roll = top.cut.collar_grid[top.how["leaf_rows"]], top.cut.lapel[5]
        roll = roll[np.degrees(np.abs(top.cut.collar.angle(top.cloth.at[roll]))) > 60]
        nearest = np.linalg.norm(top.cloth.at[roll][:, None] - top.cloth.at[fold][None], axis=2).argmin(axis=1)
        apart = np.abs(top.follow[roll] - top.follow[fold[nearest]]).max()
        assert apart < 0.15, apart


def test_the_points_of_the_shirts_collar_lie_on_its_front():
    """In sight beside the button, and where the opening is narrow well under the lapels, never half through them, where it is worn in (`collar_out` False)."""
    _, top = tucked_in()
    under, front = leaf_under_the_jacket(top)
    ahead = np.nan_to_num(under[:, front < 40], nan=-1.0)
    assert not ((ahead > 0.0005) & (ahead < 0.0030)).any(), ahead.round(4)
    assert (ahead < 0.0005).mean() > 0.5, (ahead.round(4), "one sees the leaf")
    # And its edge nowhere turns up over the leaf it belongs to.
    leaf, up = top.cloth.pieces["collar"].grid, top.cut.collar.axes[2]
    down = toon_tailor.dot(top.cloth.at[leaf[1]] - top.cloth.at[leaf[0]], up)
    assert down[1:-1].min() > -0.002, down.round(4)


def test_the_collar_of_the_shirt_is_close_round_the_neck():
    for out, (look, top) in ((True, worn("suit", True)), (False, tucked_in())):
        grid, count = top.cut.collar_grid, top.how["leaf_rows"]
        # (Where its points lie out on the lapels they are as far off as these.)
        some = grid[: count + 1][:, np.degrees(np.abs(top.cut.collar.angle(top.cloth.at[grid[count]]))) > (75 if out else 0)]
        far = np.linalg.norm(toon_tailor.near(top.cloth.at[some].reshape(-1, 3), look.skin)[2] - top.cloth.at[some].reshape(-1, 3), axis=1)
        assert far.max() < 0.016 and far.min() > 0.004, (out, far.min(), far.max(), "it hugs the neck and does not lie in it")
        fold = np.linalg.norm(toon_tailor.near(top.cloth.at[grid[count]], look.skin)[2] - top.cloth.at[grid[count]], axis=1)
        assert fold.max() < 0.016, (out, fold.max(), "nor is it a funnel in front")


def test_the_first_button_holds_the_collar():
    look, top = worn("suit", True)
    buttons = [name for name in top.cloth.pieces if name.startswith("button shirt ")]
    height = [top.cloth.at[np.unique(top.cloth.pieces[f"button shirt {number}"].grid)][:, 2].mean() for number in range(len(buttons))]
    seam = top.cloth.at[top.cut.throat[:-1]][:, 2].min()
    assert height[0] > seam > height[1], (height, seam)
    apart = -np.diff(height)
    assert len(buttons) > 2 and apart.min() > 0.85 * apart.max(), (apart.round(4), "two of them stand close together")


def test_nothing_looks_out_of_an_open_collar():
    """Its edge runs into the fold of the jacket's collar and under it, without a knob; and the band and the stand under the leaves end below their fold."""
    look, top = worn("suit", True, tie=False)
    cloth, m = top.cloth, top.cut
    up, grid, n = m.collar.axes[2], m.collar_grid, top.how["leaf_rows"]
    fold = cloth.at[grid[n]]
    front = np.degrees(np.abs(m.collar.angle(fold)))
    # The first row of the leaf lies under the fold, or a slit runs along between the two.
    assert ((fold - cloth.at[grid[n - 1]]) @ up)[front < 70].min() > 0.0005, "the leaf goes up from its fold"
    band = np.unique(cloth.pieces["band"].grid[cloth.pieces["band"].grid >= 0])
    angle, folds = np.degrees(m.collar.angle(cloth.at[band])), np.degrees(m.collar.angle(fold))
    order = np.argsort(folds)
    over = cloth.at[band] @ up - np.interp(angle, folds[order], (fold @ up)[order], period=360)
    assert over[(np.abs(angle) > front.min() + 6)].max() < -0.002, "the band comes through the fold"


def test_without_a_tie_the_collar_falls_open():
    """Skin in a V under the neck, the first button under its point; and each leaf begins beside that, its point farther out and well down, or the two were a bow tie."""
    look, top = worn("suit", True, tie=False)
    cloth, m = top.cloth, top.cut
    line, tip = m.vee, m.vee[m.vee[:, 2].argmin()]
    assert "tie" not in cloth.pieces and np.ptp(line[:, 2]) > 0.035 and abs(tip[0]) < 0.003, line.round(3)
    buttons = [cloth.at[np.unique(cloth.pieces[name].grid)].mean(axis=0) for name in cloth.pieces if name.startswith("button shirt ")]
    assert max(at[2] for at in buttons) < tip[2], "the first button is open"
    leaf = cloth.at[m.collar_grid[: top.how["leaf_rows"] + 1]]
    for side in (0, -1):
        fold, point = leaf[-1, side], leaf[0, side]
        assert abs(fold[0]) > 0.018 and abs(point[0]) > abs(fold[0]) and fold[2] - point[2] > 1.2 * (abs(point[0]) - abs(fold[0])), (fold.round(3), point.round(3))
    under, front = leaf_under_the_jacket(top)
    assert np.nanmax(under[:3, front < 55]) < 0.0005, (under[:3, front < 55].round(4), "it lies out on the lapels")
    beside = cloth.at[np.unique(cloth.pieces["bib"].grid[:-1])]
    skin = standing_over(beside[beside[:, 2] > tip[2] - 0.02], look.skin.points, look.skin.triangles)
    assert np.nanmin(skin) > 0.0015, (np.nanmin(skin), "the skin beside the opening stays under the shirt")


def test_a_blouse_goes_down_into_the_trousers():
    look, top = worn("blazer", True)
    low = top.cloth.at[top.cloth.pieces["bib"].grid[0]][:, 2].min()
    assert low < toon_legs.waist_of(look) - 0.014, (low, toon_legs.waist_of(look))


def test_first_met_finds_the_outermost_layer():
    square = np.array([(-1, 0, -1), (1, 0, -1), (1, 0, 1), (-1, 0, 1)], float)
    two = SimpleNamespace(points=np.concatenate([square, square - (0, 0.01, 0)]), triangles=np.array([(0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7)]))
    out = np.array([(0.0, -1.0, 0.0)])
    assert abs(toon_jackets.first_met(two, np.array([(0.2, 0.0, 0.1)]), out)[0] - 0.01) < 1e-9 and abs(toon_jackets.first_met(two, np.array([(0.2, -0.03, 0.1)]), out)[0] + 0.02) < 1e-9
    assert np.isnan(toon_jackets.first_met(two, np.array([(3.0, 0.0, 0.0)]), out)[0])


def test_the_cuffs_of_the_shirt_come_out_of_the_sleeves():
    _, top = worn("suit")
    cloth = top.cloth
    for name, side in (("left", "Left"), ("right", "Right")):
        arm = toon_tailor.unit(JOINTS[f"{side}Hand"] - JOINTS[f"{side}ForeArm"])
        ends = [(cloth.at[cloth.pieces[piece].grid[0, :-1]] @ arm).mean() for piece in (f"{name} cuff", name)]
        assert 0.008 < ends[0] - ends[1] < 0.022, (name, ends)
        round_ = [np.linalg.norm(at - at.mean(axis=0), axis=1).mean() for at in (cloth.at[cloth.pieces[f"{name} cuff"].grid[1, :-1]], cloth.at[cloth.pieces[name].grid[0, :-1]])]
        assert round_[0] < round_[1] - 0.003, (name, round_, "a cuff is inside of the sleeve")


def test_a_lapel_moves_as_what_it_lies_on():
    for kind in toon_jackets.KINDS:
        look, top = worn(kind)
        cloth, grid = top.cloth, top.cut.lapel
        front = outside(cloth, "front", "back", "left", "right")
        triangle, shares, _ = toon_tailor.near(cloth.at[grid[0]], front)
        under = (shares[:, :, None] * top.follow[front.triangles[triangle]]).sum(axis=1)
        apart = np.abs(top.follow[grid[0]] - under).max(axis=1)
        assert apart.max() < 0.15, (kind, apart.max())
        assert np.allclose(top.follow[grid].sum(axis=-1), 1, atol=1e-6)


def test_the_shirts_collar_goes_in_under_that_of_the_jacket():
    """From the shoulders round behind the edge of the leaf is under the jacket, and a finger of the leaf is in sight over it, no more."""
    for _, top in (worn("suit", True), tucked_in()):
        under, front = leaf_under_the_jacket(top)
        behind = front > 75
        assert np.nanmin(under[0, behind]) > 0.0005 and np.isfinite(under[0, behind]).all(), under[0, behind].round(4)
        fold, lapel = top.cloth.at[top.cut.collar_grid[top.how["leaf_rows"]]], top.cloth.at[top.cut.lapel]
        seen = fold[len(fold) // 2, 2] - lapel[:, lapel.shape[1] // 2, 2].max()
        assert 0.006 < seen < 0.028, (seen, "of the shirt over the collar behind")


def test_no_belly_comes_through_the_trousers_of_a_suit():
    """The corners of a jacket leave the front of the trousers in sight: a heavy belly that hangs low stood out through them there, for by the height up to which one sees the trousers no top hung over them."""
    look = person("male", whole=True, stout=0.03)
    look.collar, look.name = toon_clothes.neckline_of(look), "nobody"
    at = look.skin.points
    at[:, 1] -= 0.085 * np.exp(-((at[:, 2] - 0.81) / 0.06) ** 2 - (at[:, 0] / 0.09) ** 2) * (at[:, 1] < 0)
    toon_outfits.OUTFITS["nobody"] = {"top": dict(kind="suit", pattern="plain", colours=dict(cloth=(50, 80, 220)), under=INNER["suit"], cut={**toon_words.CUTS["male"]["suit"], "under_hips": 0.012}),
                                      "bottom": dict(kind="suit_trousers", pattern="plain", colours=dict(cloth=(50, 80, 220)), cut=dict(toon_words.CUTS["male"]["suit_trousers"]))}
    try:
        made = toon_clothes.cut_and_painted(look, 128)
    finally:
        del toon_outfits.OUTFITS["nobody"]
    cut, legs = made["bottom"].cut, outside(made["bottom"].cloth, "left", "right")
    height = lambda places: (lambda triangle, shares, place: ((places - place) * toon_tailor.unit((shares[:, :, None] * legs.normals[legs.triangles[triangle]]).sum(axis=1))).sum(axis=1))(*toon_tailor.near(places, legs, 12))
    some = (at[:, 2] > cut.crotch[2] + 0.005) & (at[:, 2] < cut.waist) & (np.abs(at[:, 0]) < 0.12)
    assert height(at[some]).max() > 0.003, "the belly is one that stands out"
    step = toon_clothes.eased_in(look, made, toon_clothes.drawn_in(look, made))
    assert made["top"].cut.hem > toon_legs.waist_of(look, made["bottom"].how), "the trousers are seen up to over their waist"
    assert cut.under and height((at + step)[some]).max() < -0.003, height((at + step)[some]).max()


def test_trousers_go_up_to_where_one_sees_them():
    # Under an open jacket one sees where the blouse goes into what is on the legs: that has to go up to there, not to the hem of the jacket.
    for kind in toon_jackets.KINDS:
        look, top = worn(kind)
        low = top.cloth.at[top.cut.front[0]][:, 2].mean()
        assert top.cut.hem > low + 0.05, (kind, top.cut.hem, low)


if __name__ == "__main__":
    run_all(globals(), "toon_jackets")
