"""Every top there is (`KINDS` in `tools/toon_tops.py`), on the made-up person of `toon_dressed.py`: run with `python tests/test_toon_tops_kinds.py` (numpy only).

`test_toon_tops.py` looks closely at the two tops of the pilot. Here every kind is cut and every pattern painted once, as an outfit would ask for it: no face lies folded,
no skin stands over the cloth, every colour that is named is on it, and old trousers that stay are inside of it. And what one kind has and the others do not: bands on
bare skin, a skirt, long sleeves, a pen."""
import itertools
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "tools")]
import toon_clothes  # noqa: E402
import toon_outfits  # noqa: E402
import toon_prints  # noqa: E402
import toon_tailor  # noqa: E402
import toon_tops  # noqa: E402
from toon_dressed import JOINTS, come_through, far, person, reach, run_all, sewn, standing_over  # noqa: E402

# One of each: (kind, pattern, sex, `cut`).
ALL = [("jersey", "plain", "female", {}), ("jersey", "palms", "female", {}), ("jersey", "plain", "male", {}), ("jersey", "club", "male", {}), ("tank", "plain", "male", {}),
       ("sundress", "flowers", "female", dict(skirt=(0.27, 0.05, 8))), ("sundress", "diamonds", "female", dict(over_knee=0.06, fall=0.5)),
       ("camp_shirt", "lines", "male", {}), ("camp_shirt", "plain", "male", dict(long=0.86)),
       ("tee", "stripes", "female", dict(puff=0.0065, hem_at=0.530)), ("tee", "plain", "male", dict(hem_at=0.505, longer=0.045)), ("shirt", "checks", "male", {})]
# Those that `test_toon_tops.py` has.
PILOT = {("jersey", "stripes"), ("camp_shirt", "checks")}
# Those of Rio: for somebody with a whole skin, and every cloth of `toon_patterns` goes on each.
RIO = ("tee", "shirt")
# Colours one tells apart by their hue, however dark the shade makes them.
HUES = [(225, 60, 50), (60, 190, 70), (50, 80, 220), (232, 214, 60), (205, 70, 210), (60, 205, 215), (238, 238, 238)]
MADE = {}


def worn(kind, pattern, sex, cut):
    """The made-up person in this top, the rest of their clothes the old ones: (look, the top as `cut_and_painted` gives it, its colours: all it knows)."""
    if (kind, pattern, sex) not in MADE:
        about = toon_tops.KINDS[kind]
        names = [*about.colours, *about.patterns[pattern].colours, *getattr(about.patterns[pattern], "may", ())]
        look = person(sex, bare=kind in ("tank", "sundress"), whole=kind in RIO)
        # They were made as Lucia or as Carlos, and he wears a shirt.
        look.collar = toon_clothes.neckline_of(look) if getattr(about, "sewn", False) else toon_clothes.collar_of(look)
        look.name, colours = "nobody", dict(zip(names, HUES))
        toon_outfits.OUTFITS["nobody"] = {"top": dict(kind=kind, pattern=pattern, colours=colours, cut=cut)}
        try:
            MADE[kind, pattern, sex] = look, toon_clothes.cut_and_painted(look, 512)["top"], colours
        finally:
            del toon_outfits.OUTFITS["nobody"]
    return MADE[kind, pattern, sex]


def folded(at, grid):
    """How far the faces of a grid turn from one to the next, the most of all (degrees): over 90 one lies on the other."""
    there = np.stack([grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]]).min(axis=0) >= 0
    normal = toon_tailor.unit(np.cross(at[grid[1:, 1:]] - at[grid[:-1, :-1]], at[grid[1:, :-1]] - at[grid[:-1, 1:]]))
    turns = [toon_tailor.dot(normal[1:], normal[:-1])[there[1:] & there[:-1]], toon_tailor.dot(normal[:, 1:], normal[:, :-1])[there[:, 1:] & there[:, :-1]]]
    return np.degrees(np.arccos(np.clip(np.concatenate(turns), -1, 1))).max()


def test_every_kind_and_pattern_is_here():
    assert {row[:2] for row in ALL if row[0] not in RIO} | PILOT == {(kind, pattern) for kind, about in toon_tops.KINDS.items() for pattern in about.patterns if kind not in RIO}
    assert all(set(toon_tops.KINDS[kind].patterns) == set(toon_tops.ALL_OVER) and kind in {row[0] for row in ALL} for kind in RIO)


def test_every_cloth_of_the_patterns_goes_on_the_tops_of_rio():
    for row in ALL:
        if row[0] not in RIO:
            continue
        look, top, _ = worn(*row)
        cut_all = toon_clothes.cut_all
        toon_clothes.cut_all = lambda look: {"top": (top.cloth, top.cut, top.how)}
        try:
            for pattern, about in toon_tops.KINDS[row[0]].patterns.items():
                colours = {"cloth": (238, 238, 238), "button": (20, 20, 20), **{name: (20, 20, 20) for name in about.may}, **dict(zip(about.colours, HUES))}
                top.how.update(pattern=pattern, colours=colours, repeat=0.24)  # large enough for the thinnest line on a small map
                toon_outfits.OUTFITS["nobody"] = {"top": dict(kind=row[0], pattern=pattern, colours=colours)}
                seen = toon_clothes.cut_and_painted(look, 256)["top"].sheet.colour.reshape(-1, 3)
                for name in about.colours:
                    share = (toon_tailor.unit(seen) @ toon_tailor.unit(np.array(colours[name], float)) > 0.985).mean()
                    assert share > 0.001, (row[0], pattern, name, share)
        finally:
            toon_clothes.cut_all = cut_all
            del toon_outfits.OUTFITS["nobody"], MADE[row[:3]]


def test_other_colours_need_no_new_paint():
    """What a painter made is taken apart once, into how much of each colour there is at each place of the map; from then on a garment in other colours is a sum, and nobody can tell them apart."""
    for row in ALL:
        look, top, colours = worn(*row)
        own, other = (dict(kind=row[0], pattern=row[1], colours=dict(zip(colours, hues))) for hues in (HUES, HUES[::-1]))
        cut_all, toon_clothes.cut_all, toon_outfits.OUTFITS["nobody"] = toon_clothes.cut_all, lambda look: {"top": (top.cloth, top.cut, top.how)}, {"top": other}
        before = top.how["colours"] if "colours" in top.how else None
        try:
            apart = toon_clothes.taken_apart(toon_clothes.hung_on(look), "top", own, 256)
            top.how["colours"] = other["colours"]
            seen = toon_clothes.cut_and_painted(look, 256)["top"].sheet
        finally:
            toon_clothes.cut_all = cut_all
            top.how["colours"] = before
            del toon_outfits.OUTFITS["nobody"]
        mixed = toon_clothes.coloured(apart, dict(top.how, colours=other["colours"]), toon_clothes.inks(other))
        there = toon_tailor.larger(seen.there.astype(np.float32)) > 0.5
        off = 255 * np.abs(np.clip(mixed, 0, 1) - np.clip(seen.colour, 0, 1)).max(axis=-1)[there]
        assert off.max() < 3, (row, off.max().round(1), "of 255")


def test_a_tee_lies_smooth_on_the_belly():
    """It is thin: from the chest to the hem there is no fold in front or behind that a shirt may have. Two broad ones hung down a man's belly, and two his back, like curtains."""
    for (row, most), name in itertools.product(zip(ALL[9:11], (0.0025, 0.0010)), ("front", "back")):
        top = worn(*row)[1]
        part, piece, armhole = top.sheet.part(name), top.cloth.pieces[name], top.how["low"]
        belly = (np.abs(part.u) < 0.55 * np.nanmax(np.abs(piece.uv[..., 0]))) & (part.v > 0.04) & (part.v < np.nanmean(piece.uv[armhole, :, 1]))
        relief = top.sheet.relief[part.box]
        assert belly.any() and np.abs(relief[belly]).max() < most, (row, name, np.abs(relief[belly]).max().round(4))
        assert 0.0015 < np.abs(relief).max() < 0.006, (row, name, np.abs(relief).max().round(4), "but it is no sheet of tin: a few low ones at the hem and the armpits")


def test_they_can_all_be_sewn_and_painted():
    for row in ALL:
        look, top, colours = worn(*row)
        cloth = top.cloth
        used = np.unique(np.concatenate([piece.grid[piece.grid >= 0] for piece in cloth.pieces.values()]))
        assert np.isfinite(cloth.at[used]).all() and np.isfinite(top.sheet.colour).all(), row
        turned = {name: folded(cloth.at, cloth.pieces[name].grid) for name in ("front", "back", "left", "right") if name in cloth.pieces}
        assert max(turned.values()) < 90, (row, turned)
        count = len(cloth.triangles())
        assert count < 7200, (row, count)
        # The colours: those of the map by their hue. A button or a pen has a patch of its own.
        seen = top.sheet.colour.reshape(-1, 3)
        seen = seen[seen.max(axis=1) > 0.25]
        # (As near to its hue as in the test of the patterns: a line of the checks is thinner than a point of this small map and never lies there unmixed. With 0.992 it hung on how the pieces
        # happened to lie on the points: 0.9% of the map one time and nothing the next, of a line that covers 2 to 3% both times.)
        for name, colour in colours.items():
            share = (toon_tailor.unit(seen) @ toon_tailor.unit(np.array(colour, float)) > 0.985).mean()
            assert share > (0.0002 if name in ("button", "pen", "middle", "sign", "mark") else 0.002), (row, name, share)


def test_no_skin_stands_over_them():
    for row in ALL:
        look, top, _ = worn(*row)
        cover = toon_clothes.covering({"top": top})
        skin = look.skin.points + toon_tailor.tucked(cover, look.skin, gives=toon_tops.under_the_neckline(look, top.cut, top.how))
        for points, triangles, edge, *_ in cover:
            over = np.nan_to_num(standing_over(skin, points, triangles))
            inside = np.sqrt(((skin[:, None] - edge[None, ::3]) ** 2).sum(axis=2)).min(axis=1) > 0.025
            bad = (over > 0.0005) & (over < 0.02) & inside
            assert bad.sum() <= 0.005 * len(skin), (row, int(bad.sum()))


def test_old_trousers_that_stay_are_inside():
    for row in ALL:
        look, top, _ = worn(*row)
        if row[0] == "sundress":
            # Nobody wears one over trousers.
            continue
        edge, hem = look.bottom.points[:, 2].max(), top.cut.hem
        assert hem < edge - 0.01, (row, "the hem comes down over their edge")
        for height in np.arange(max(hem + 0.004, look.bottom.points[:, 2].min() + 0.01), edge - 0.004, 0.012):
            air = reach(top.cloth.at, top.cloth.triangles("front", "back"), height) - reach(look.bottom.points, look.bottom.triangles, height)
            assert air.min() > 0, (row, round(height, 3), air)


def shelved():
    """A T-shirt on somebody with a shelf at the base of the neck, as there is where the head was set back: skin that stands 9 mm out beside and behind."""
    look = person("female")
    height = toon_tops.neck_rounds(look, look.collar).height(look.skin.points)
    behind = (look.skin.points[:, 1] > 0.0) & (height > -0.022) & (height < 0.001) & (np.abs(look.skin.points[:, 0]) < 0.11)
    look.skin.points[behind] += 0.009 * toon_tailor.unit(look.skin.points[behind] * (1, 1, 0) + (0, 0, 0.03))
    assert behind.sum() > 10
    look.skin.normals = toon_tailor.normals_of(look.skin.points, look.skin.triangles, toon_tailor.places_of(look.skin.points))
    return toon_tops.tee(look, {**toon_tops.TOPS["jersey"]["female"], "neck": "high", "colours": {"cloth": (1, 2, 3)}})


def test_a_closed_band_is_round_whatever_the_skin_does():
    cloth, m = shelved()
    for row in cloth.pieces["band"].grid[:3]:
        ring = (cloth.at[row] - m.collar.origin) @ m.collar.axes.T[:, :2]
        ring = ring[np.linalg.norm(ring - np.roll(ring, 1, axis=0), axis=1) > 1e-6]
        ahead = np.roll(ring, -1, axis=0) - ring
        way = np.degrees(np.unwrap(np.arctan2(ahead[:, 1], ahead[:, 0])))
        turn = np.diff(np.append(way, way[0] + 360 * np.sign(way[-1] - way[0]))) * np.sign(way[-1] - way[0])
        # From its seam to its middle it bends one way all round: neither a corner beside the neck nor a flat patch behind one. (Its rim lies on the skin, as that is.)
        assert turn.min() > 1.0 and turn.max() < 32, turn.round(1)


def test_beside_a_closed_neckline_there_is_no_horn():
    cloth, m = shelved()
    first, last = 3 + 5, 30 - 3 - 5
    seam, one, two = (cloth.at[m.back[row, first:last + 1]] for row in (-1, -2, -4))
    share = (np.linalg.norm(one - seam, axis=1) / np.linalg.norm(two - seam, axis=1))[:, None]
    out = toon_tailor.dot(one - (1 - share) * seam - share * two, toon_tailor.unit((seam - m.collar.origin) * (1, 1, 0)))
    # At its two ends is the seam on the shoulder, round on everybody. Held up by the skin the row between them stood 6 mm out.
    assert out[2:-2].max() < 0.0025, out


def test_bands_lie_on_bare_skin():
    for row in ALL:
        look, top, _ = worn(*row)
        cloth, cut = top.cloth, top.cut
        if not cut.edges:
            continue
        for name in ({"neck": "band", "left": "band left", "right": "band right"}[word] for word in cut.edges):
            grid = cloth.pieces[name].grid
            assert far(cloth.at[grid[-1]]).max() < 0.0008, (row, name, "the edge ends in the skin")
            assert 0.0008 < far(cloth.at[grid[2]]).min() and far(cloth.at[grid[2]]).max() < 0.010, (row, name, far(cloth.at[grid[2]]).min(), far(cloth.at[grid[2]]).max())
        lips = toon_tops.lips_of(cloth, cut)
        assert len(lips) and not np.isin(toon_clothes.covering({"top": top})[0][1], lips).any(), "skin beside a band is in sight and stays"
        shoulder = cut.front[-1, top.how["under"]:top.how["under"] + top.how["seam"] + 1]
        assert far(cloth.at[shoulder]).min() > 0.001 and far(cloth.at[shoulder]).max() < 0.012, (row, "the seam on the shoulder lies on it")


def test_the_bands_of_both_arms_are_the_same():
    for row in ALL:
        _, top, _ = worn(*row)
        if "left" not in top.cut.edges:
            continue
        left, right = top.cut.edges["left"], top.cut.edges["right"]
        for free in (True, False):
            one, two = (edge.at(np.linspace(-np.pi, np.pi, 200), free=free) for edge in (left, right))
            gap = np.linalg.norm(one[:, None] - two[None] * (-1, 1, 1), axis=2).min(axis=1)
            assert gap.max() < 0.002, (row[:3], free, gap.max().round(4))


def test_sleeves_over_an_old_top_that_had_none():
    look, top, _ = worn(*ALL[2])
    old = look.top
    trunk = old.triangles[(old.part[old.triangles] == 0).all(axis=1)]
    bare = SimpleNamespace(**{**vars(look), "top": SimpleNamespace(points=old.points, triangles=trunk, weights=old.weights, part=np.zeros(len(old.points), int))})
    follow = toon_tailor.follows(top.cloth, bare, "top")
    used = np.unique(np.concatenate([top.cloth.triangles(name).ravel() for name in top.cloth.pieces]))
    assert np.abs(follow[used].sum(axis=1) - 1).max() < 1e-6
    for name, side in (("left", "Left"), ("right", "Right")):
        end = follow[top.cloth.pieces[name].grid[0]]
        assert end[:, [bone.startswith(side) and "Arm" in bone for bone in look.bones]].sum(axis=1).min() > 0.9, (name, "the end of a sleeve goes with its arm")


def test_the_cloth_beside_a_neckline_lies_down():
    # The first thread beside the band stood up behind the neck like a shelf, and from the front one saw its corners.
    for row in ALL:
        look, top, _ = worn(*row)
        if "neck" not in top.cut.edges or top.how.get("sleeve"):
            continue
        for grid in (top.cut.front, top.cut.back):
            beside = grid[-2, top.how["under"] + top.how["seam"]:-top.how["under"] - top.how["seam"]]
            _, over, there = toon_tops.over_the(look.skin, top.cloth.at[beside])
            assert not there.any() or over[there].max() < 0.0075, (row[:3], over[there].max().round(4))
        assert folded(top.cloth.at, top.cut.back) < 80, row[:3]


def test_every_part_looks_outwards():
    # The game draws a face from its front only, and `tucked` asks the faces of the cloth which side is out.
    for row in ALL:
        _, top, _ = worn(*row)
        cloth = top.cloth
        for name in ("front", "back", "left", "right", "bib", "band", "band left", "band right"):
            if name not in cloth.pieces:
                continue
            # Without the last row of a band: that is its lip, which goes down into the skin.
            grid = cloth.pieces[name].grid[:-1 if name.startswith("band") else None]
            faces = np.stack([grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]], axis=-1).reshape(-1, 4)
            corner = cloth.at[faces[(faces >= 0).all(axis=1)]]
            way, middle = np.cross(corner[:, 2] - corner[:, 0], corner[:, 3] - corner[:, 1]), corner.mean(axis=1)
            out = np.stack([far(middle + step) - far(middle - step) for step in 0.002 * np.eye(3)], axis=1)
            share = (np.linalg.norm(way, axis=1) * (toon_tailor.dot(way, out) > 0)).sum() / np.linalg.norm(way, axis=1).sum()
            assert share > 0.97, (row[:3], name, round(share, 2))


def test_a_line_goes_off_the_skin_without_a_corner():
    # A round 1 mm over a flat sheet, with a bump of 6 mm under one place of it.
    x, y = np.meshgrid(np.linspace(-0.1, 0.1, 81), np.linspace(-0.1, 0.1, 81))
    points = np.stack([x.ravel(), y.ravel(), 0.006 * np.exp(-((x.ravel() - 0.06) ** 2 + y.ravel() ** 2) / 0.006 ** 2)], axis=1)
    corner = (np.arange(80)[:, None] * 81 + np.arange(80)).ravel()
    triangles = np.concatenate([np.stack([corner, corner + 1, corner + 82], axis=1), np.stack([corner, corner + 82, corner + 81], axis=1)])
    skin = SimpleNamespace(points=points, triangles=triangles, normals=toon_tailor.normals_of(points, triangles))
    turn = np.linspace(-np.pi, np.pi, 96, endpoint=False)
    ring = np.stack([0.06 * np.cos(turn), 0.06 * np.sin(turn), np.full(96, 0.001)], axis=1)
    out = toon_tops.round_off(skin, ring, 0.003)
    assert toon_tops.over_the(skin, out)[1].min() > 0.0027
    bend = lambda line: np.abs(line[:, 2] - (np.roll(line[:, 2], 1) + np.roll(line[:, 2], -1)) / 2).max()
    assert bend(out) < 0.5 * bend(toon_tailor.off_skin(skin, ring, 0.003)), "its neighbours go up with it"


def test_the_open_side_of_a_neckline_is_up():
    # On a neck that stands straight up as on shoulders: from a ring on it the band goes up, and the cloth begins below.
    turn = np.linspace(-np.pi, np.pi, 96, endpoint=False)
    for slope in (0.0, 0.02, 0.8):
        high = np.linspace(-0.04, 0.04, 17)
        points = np.concatenate([np.stack([(0.05 - slope * up) * np.sin(turn), -(0.05 - slope * up) * np.cos(turn), np.full(96, up)], axis=1) for up in high])
        first = (np.arange(16)[:, None] * 96 + np.arange(96)).ravel()
        beside = first // 96 * 96 + (first + 1) % 96
        triangles = np.concatenate([np.stack([first, beside, beside + 96], axis=1), np.stack([first, beside + 96, first + 96], axis=1)])
        neck = SimpleNamespace(points=points, triangles=triangles, normals=toon_tailor.normals_of(points, triangles))
        look = SimpleNamespace(skin=neck, top=neck, collar=points[8 * 96:9 * 96])
        edge = toon_tops.on_the_body(look, np.array([0.15, 0.0, 0.0]), look.collar, 0.018)[0]
        assert (edge.rim[:, 2] - edge.seam[:, 2]).min() > 0.008, (slope, "the band of a tank top")
        edge = toon_tops.on_the_body(look, np.array([0.15, 0.0, 0.0]), look.collar, 0.018, out=np.full(96, 0.02), forms=3)[0]
        assert edge.rim[:, 2].max() < -0.010, (slope, "a crew neck lies lower than the round it is measured from")


def test_a_crew_neck_lies_low_and_flat_on_the_body():
    for row in ALL[:3:2]:
        look, top, _ = worn(*row)
        edge, how = top.cut.collar, top.how
        assert how["neck"] == "crew" and edge is top.cut.edges["neck"]
        turn = np.radians([0, 45, 90, 135, 180, -135, -90, -45])
        free, seam = edge.at(turn, free=True), edge.at(turn)
        closed = toon_tops.neck_rounds(look, look.collar)
        lower = closed.at(toon_tops.CLOSED, closed.angle(free))[:, 2] - free[:, 2]
        assert lower[0] > lower[2] > lower[4] > -0.001, (row, lower.round(3), "the most in front, the least behind")
        assert np.abs(lower[1:4] - lower[:4:-1]).max() < 0.004, (row, lower.round(3), "as low on both sides")
        wide = np.linalg.norm(free - seam, axis=1)
        assert np.abs(wide - how["crew"][3]).max() < 0.0025, (row, wide.round(4), "as wide all round")
        assert toon_tops.over_the(look.skin, free)[2].all(), (row, "there is skin under its edge")


def test_the_skin_in_a_neckline_stays():
    for row in ALL:
        look, top, _ = worn(*row)
        if "neck" not in top.cut.edges:
            continue
        edge, at = top.cut.edges["neck"], look.skin.points
        step = toon_tailor.tucked(toon_clothes.covering({"top": top}), look.skin, gives=toon_tops.under_the_neckline(look, top.cut, top.how))
        nearest = np.linalg.norm(at[:, None] - edge.rim[None], axis=2).argmin(axis=1)
        inside = (toon_tailor.dot(at - edge.rim[nearest], edge.off[nearest]) > 0.002) & (np.linalg.norm(at - JOINTS["Neck"], axis=1) < 0.14)
        assert inside.sum() > 10 and np.linalg.norm(step[inside], axis=1).max() < 1e-6, row
        assert not edge.past(at[inside]).any()


def test_a_dress_ends_at_the_knee():
    for row in ALL:
        look, top, _ = worn(*row)
        if "over_knee" not in top.how:
            continue
        hem = top.cloth.at[np.concatenate([top.cut.front[0], top.cut.back[0]])]
        assert np.abs(hem[:, 2] - JOINTS["LeftLeg"][2] - top.how["over_knee"]).max() < 0.006, row
        half = np.abs(hem[:, 0]).max()
        if top.how["skirt"]:
            # From the waist out by the share of its length that is told, on whoever wears it.
            flare, wave, _ = top.how["skirt"]
            told = np.abs(top.cut.body.at(top.cut.waist[1], np.pi / 2)[0]) + flare * (top.cut.waist[1] - top.cut.hem)
            assert abs(half - told) < wave * told + 0.012 and len(np.unique(np.sign(np.diff(np.hypot(*hem[:, :2].T))))) > 1, (row, half, told, "as wide as told, in waves")


def test_torn_skin_on_the_hips_goes_under_a_dress():
    look, top, _ = worn(*next(row for row in ALL if row[1] == "diamonds"))
    cover = toon_clothes.covering({"top": top})
    points, triangles, *_ = cover[0]
    # The made-up person has no skin there: a strip of it round the hips, 8 mm over the cloth, hung on the hips.
    ring = triangles[(np.abs(points[triangles][:, :, 2] - JOINTS["LeftUpLeg"][2]) < 0.05).all(axis=1)]
    used, faces = np.unique(ring, return_inverse=True)
    normal, start = toon_tailor.normals_of(points, triangles)[used], len(look.skin.points)
    weights = np.zeros((len(used), len(look.bones)))
    weights[:, look.bones.index("Hips")] = 1
    skin = SimpleNamespace(points=np.concatenate([look.skin.points, points[used] + 0.008 * normal]), triangles=np.concatenate([look.skin.triangles, faces.reshape(-1, 3) + start]),
                           normals=np.concatenate([look.skin.normals, normal]), weights=np.concatenate([look.skin.weights, weights]))
    assert len(used) > 20 and standing_over(skin.points[start:], points, triangles).min() > 0.006
    at = skin.points + toon_tailor.tucked(cover, skin, gives=toon_tops.under_the_neckline(SimpleNamespace(**{**vars(look), "skin": skin}), top.cut, top.how))
    assert np.nanmax(standing_over(at[start:], points, triangles)) < -0.003


def reshaped(sex, move):
    """The made-up person with the points of the skin and of the old top moved: `move` gives how far each of them goes (n x 3)."""
    look = person(sex)
    look.skin.points, look.top.points = (points + move(points) for points in (look.skin.points, look.top.points))
    look.skin.normals = toon_tailor.normals_of(look.skin.points, look.skin.triangles, toon_tailor.places_of(look.skin.points))
    return look


def test_the_stand_of_a_collar_is_clear_of_a_neck_that_grows_wider():
    # Towards the head the neck is up to 9 mm thicker than at its base.
    wider = lambda p: toon_tailor.eased((p[:, 2] - 1.385) / 0.03)[:, None] * 0.009 * toon_tailor.unit(p * (1, 1, 0) + 1e-9) * (np.abs(p[:, :1]) < 0.1)
    look = reshaped("male", wider)
    how = {**toon_tops.TOPS["camp_shirt"]["male"], "colours": {"cloth": (1, 2, 3)}}
    cloth, m = toon_tops.shirt(look, how)
    # (Where it is in sight, beside the open front: behind the leaf it lies on the neck.)
    stand = cloth.at[cloth.pieces["collar"].grid[how["leaf_rows"] + 1:][:, [0, 1, 2, -3, -2, -1]]].reshape(-1, 3)
    short, _ = toon_tailor.missing(look.skin, stand, 0.0030)
    assert short.max() < 0.0008, (short.max(), "no nearer to it than 2 mm anywhere")


def test_the_leaf_of_a_collar_hides_its_stand():
    # A neck that goes over into the shoulders in a wide curve, as slim ones do at the sides: the stand on it leans out more than the leaf that falls over it.
    def flare(p):
        low = toon_tailor.eased((1.405 - p[:, 2]) / 0.045) * toon_tailor.eased((p[:, 2] - 1.33) / 0.03) * (np.abs(p[:, 0]) < 0.12)
        return (0.016 * low * toon_tailor.eased(np.abs(p[:, 0]) / 0.03))[:, None] * toon_tailor.unit(p * (1, 1, 0) + 1e-9)
    look = reshaped("male", flare)
    how = {**toon_tops.TOPS["camp_shirt"]["male"], "colours": {"cloth": (1, 2, 3)}}
    cloth, m = toon_tops.shirt(look, how)
    grid, n = cloth.pieces["collar"].grid, how["leaf_rows"]
    surface = SimpleNamespace(points=cloth.at, triangles=toon_tailor.in_triangles(np.stack([grid[n:-1, :-1], grid[n:-1, 1:], grid[n + 1:, 1:], grid[n + 1:, :-1]], axis=-1).reshape(-1, 4)))
    leaf = SimpleNamespace(points=cloth.at, triangles=toon_tailor.in_triangles(np.stack([grid[1:n - 1, :-1], grid[1:n - 1, 1:], grid[2:n, 1:], grid[2:n, :-1]], axis=-1).reshape(-1, 4)))
    places = toon_tailor.samples(leaf, 3)
    over = standing_over(places, surface.points, surface.triangles[:, ::-1])
    assert np.nanmin(over) > 0.0008, (np.nanmin(over), int((over < 0.0008).sum()), "the stand comes through the leaf")


def test_a_collar_moves_as_one():
    """At rest the arms of a file are half up; in every clip they hang or go higher, and the shoulders with them: a leaf that went with the shoulders and a stand that went
    with the neck came one through the other."""
    look, made = sewn("male")
    cloth, how = made["top"].cloth, made["top"].how
    grid, n = cloth.pieces["collar"].grid, how["leaf_rows"]
    # Weights that differ from place to place, as beside an armhole: what lies before the other takes the other's all the same.
    follow = toon_tailor.follows(cloth, look, "top")
    follow[grid[n + 1:]] = np.eye(follow.shape[1])[look.bones.index("Neck")]
    follow = toon_tailor.alike(cloth, follow)
    assert np.allclose(follow.sum(axis=1), 1) and ((follow > 0).sum(axis=1) <= 4).all()
    height, leaf = cloth.at[..., 2], grid[:n + 1]
    for row in grid[n + 1:]:
        near = np.abs(height[leaf] - height[row]).argmin(axis=0)
        apart = np.abs(follow[row] - follow[leaf[near, np.arange(len(row))]]).max(axis=1)
        assert apart.max() < 0.12, (apart.max(), "the stand goes another way than the leaf before it")


def test_a_throat_stays_under_the_undershirt():
    # What stands out in front, between the collar-bones and over them: 8 mm, on a hand's breadth.
    throat = lambda p: 0.008 * np.exp(-0.5 * (p[:, 0] / 0.012) ** 2 - 0.5 * ((p[:, 2] - 1.385) / 0.018) ** 2) * (p[:, 1] < 0)
    look = reshaped("male", lambda p: throat(p)[:, None] * (0, -1, 0))
    how = {**toon_tops.TOPS["camp_shirt"]["male"], "colours": {"cloth": (1, 2, 3)}}
    cloth, m = toon_tops.shirt(look, how)
    top = SimpleNamespace(cloth=cloth, cut=m, how=how)
    (points, triangles, *_), = toon_clothes.covering({"top": top})
    skin = look.skin.points + toon_tailor.tucked([(points, triangles, np.concatenate([cloth.at[ring] for ring in m.open]), False)], look.skin,
                                                 gives=toon_tops.under_the_neckline(look, m, how))
    lip = np.isin(triangles, cloth.pieces["band"].grid[-2:]).any(axis=1)
    over = np.nan_to_num(standing_over(skin, points, triangles[~lip]))
    out = (over > 0.0005) & (over < 0.02) & (np.abs(look.skin.points[:, 0]) < 0.04) & (look.skin.points[:, 1] < 0)
    assert not out.any(), (int(out.sum()), over[out].max())


def test_a_heavy_arm_stays_in_its_sleeve():
    # An upper arm nearly twice as thick, pressed against the trunk: between the armhole and the hem it stood through the sleeve.
    shoulder, elbow = JOINTS["LeftArm"], JOINTS["LeftForeArm"]
    look = person("male", whole=True)
    along = toon_tailor.unit(elbow - shoulder)
    for some in (look.skin, look.top):
        for side in (1, -1):
            off = some.points * (side, 1, 1) - shoulder
            far_ = off @ along
            out = off - far_[:, None] * along
            on = toon_tailor.eased(far_ / 0.05) * toon_tailor.eased((0.20 - far_) / 0.05) * (np.linalg.norm(out, axis=1) < 0.075) * (some.points[:, 0] * side > 0.13)
            some.points = some.points + (0.024 * on[:, None] * toon_tailor.unit(out)) * (side, 1, 1)
    look.skin.normals = toon_tailor.normals_of(look.skin.points, look.skin.triangles, toon_tailor.places_of(look.skin.points))
    cloth, m = toon_tops.tee(look, {**toon_tops.TOPS["tee"]["male"], "colours": {"cloth": (1, 2, 3)}})
    grid = cloth.pieces["left"].grid
    gone = (look.skin.points - shoulder) @ along
    arm = (gone > 0.05) & (gone < (cloth.at[grid[1]] - shoulder).dot(along).min()) & (look.skin.points[:, 0] > 0.17)
    over = standing_over(look.skin.points[arm], cloth.at, cloth.triangles("left"))
    assert arm.sum() > 40 and np.nanmax(over) < 0.0, (int(arm.sum()), np.nanmax(over))
    assert folded(cloth.at, grid) < 70


def test_the_hem_of_a_long_shirt_goes_round_the_hips():
    # Hips that are the widest under the hem of the old top.
    low = JOINTS["LeftUpLeg"][2]
    look = person("male", whole=True)
    wide = 0.030 * np.exp(-0.5 * ((look.skin.points[:, 2] - low - 0.01) / 0.05) ** 2) * (np.abs(look.skin.points[:, 0]) < 0.24)
    look.skin.points = look.skin.points + wide[:, None] * toon_tailor.unit(look.skin.points * (1, 1, 0) + 1e-9)
    look.skin.normals = toon_tailor.normals_of(look.skin.points, look.skin.triangles, toon_tailor.places_of(look.skin.points))
    look.bottom = None
    cloth, m = toon_tops.tee(look, {**toon_tops.TOPS["tee"]["male"], "longer": 0.08, "colours": {"cloth": (1, 2, 3)}})
    body = toon_tops.without_arms(look)
    for height in np.arange(m.hem + 0.004, low + 0.08, 0.01):
        air = reach(cloth.at, cloth.triangles("front", "back"), height) - reach(body.points, body.triangles, height)
        assert air.min() > 0.001, (round(height, 3), air.round(4))


def test_the_height_of_a_hem_is_told_from_the_soles():
    look = person("male")
    look.whole = False
    was = toon_tailor.stands_at(look, 0.5)
    for some in (look.skin, look.shoes):
        some.points = some.points - (0, 0, 0.1)
    assert abs(toon_tailor.stands_at(look, 0.5) - was + 0.1) < 1e-9 and toon_tailor.stands_at(look, 1.0) == look.skin.points[:, 2].max()


def test_long_sleeves_go_to_the_wrist():
    look, top, _ = worn(*next(row for row in ALL if "long" in row[3]))
    elbow, hand, how = JOINTS["LeftForeArm"], JOINTS["LeftHand"], top.how
    grid = top.cloth.pieces["left"].grid
    end = top.cloth.at[grid[0, :-1]].mean(axis=0)
    assert np.linalg.norm(end - elbow - how["long"] * (hand - elbow)) < 0.012, end
    air = np.linalg.norm(top.cloth.at[grid[0, :-1]] - end, axis=1)
    assert 0.040 < air.min() and air.max() < 0.060, (air.min(), air.max(), "a cuff close to the arm, that is 40 mm thick to its middle")
    # The rings go up the arm one after the other and none crosses the next, at the bend of the elbow neither.
    line = top.cloth.at[grid[:, :-1]].mean(axis=1)
    way = toon_tailor.unit(np.diff(line, axis=0))
    steps = toon_tailor.dot(np.diff(top.cloth.at[grid[:, :-1]], axis=0), way[:, None])
    assert steps[:top.cut.set_rows - 1].min() > 0, steps.min(axis=1)


def test_a_womans_tee_falls_straight_to_the_waist_and_from_there_in_a_bell():
    look, top, _ = worn(*ALL[9])
    heights = np.linspace(top.cut.hem + 0.012, look.pit - 0.04, 24)
    wide = np.array([reach(top.cloth.at, top.cloth.triangles("front", "back"), height)[:2].sum() for height in heights])
    skin = np.array([reach(look.skin.points, toon_tops.without_arms(look).triangles, height)[:2].sum() for height in heights])
    begins = np.flatnonzero(wide < wide.min() + 0.004)[0]
    assert 8 < begins and np.ptp(wide[begins:]) < 0.010, (begins, wide.round(3), "from under the arms it falls straight, and the bell begins well over the hem")
    assert wide[0] > 1.15 * wide[begins] and (np.diff(wide[:begins + 1]) < 0.003).all(), (wide.round(3), "a box: from there it goes out all the way to the hem")
    steep = -np.diff(wide) / 2 / np.diff(heights)
    assert steep.max() < 0.60, (steep.round(2), "a step in its side line")
    assert (wide - skin).min() > 0.004, ((wide - skin).round(3), "clear of the skin")


def test_the_bell_of_a_womans_tee_makes_room_for_a_forearm():
    look, top, _ = worn(*ALL[9])
    hem, pit, turn, real, wide = 0.90, look.pit, np.abs(np.sin(toon_tailor.ANGLES)), toon_tops.between_the_arms, {}
    heights = np.arange(hem - 0.02, pit + 0.06, 0.01)
    body = 0.10 + 0.04 * np.clip((pit - 0.14 - heights) / 0.15, 0, 1)[:, None] * np.ones((1, len(turn)))
    arm = (heights > hem + 0.08) & (heights < pit - 0.08)
    for name, room in (("far", 0.30), ("close", 0.125)):
        toon_tops.between_the_arms = lambda *_: np.where(arm, room, 0.31)
        try:
            wide[name] = (toon_tops.swinging(look, heights, body + 0.01, body, hem, 0.0, 0.025, 0.008) * turn).max(axis=1)
        finally:
            toon_tops.between_the_arms = real
        assert (wide[name][arm] <= room + 1e-9).all() and (np.diff(wide[name][heights < pit - 0.04]) < 1e-9).all(), (name, wide[name].round(3))
    assert abs(wide["far"][2] - wide["close"][2]) < 0.002 and wide["far"][2] > 0.139, "as wide as the hips at the hem, both"
    assert 0.001 < (wide["far"] - wide["close"]).max() < 0.015, "it goes out later where the arm hangs close"


def test_no_skin_comes_through_a_tee_on_the_stout_and_the_slim():
    """At rest, and with the arms at the sides as everybody stands in a picture, from every side: the back of strong arms stood out of the sleeves behind, where nobody had looked."""
    for sex, stout in itertools.product(("female", "male"), (0.0, 0.045)):
        look = person(sex, whole=True, stout=stout)
        look.collar, look.name = toon_clothes.neckline_of(look), "nobody"
        # The skin of the arm goes with the arm alone, as on the people of Rio.
        beyond = np.abs(look.skin.points[:, 0]) - 0.145 - stout
        for side in ("Left", "Right"):
            here = (beyond > 0) & (look.skin.points[:, 0] * (1 if side == "Left" else -1) > 0) & (look.skin.points[:, 2] > 1.05)
            much = toon_tailor.eased(beyond[here] / 0.010)[:, None]
            arm = look.skin.weights[here] * [bone in (side + "ForeArm", side + "Hand") for bone in look.bones]
            arm[:, look.bones.index(side + "Arm")] = 1 - arm.sum(axis=1)
            look.skin.weights[here] = (1 - much) * look.skin.weights[here] + much * arm
        toon_outfits.OUTFITS["nobody"] = {"top": dict(kind="tee", pattern="plain", colours=dict(cloth=(200, 60, 60), trim=(240, 240, 240)))}
        hung = toon_clothes.hung_on(look)
        step = toon_clothes.drawn_in(look, hung)
        ways = toon_clothes.as_the_cloth(look, hung, step)
        cloths = [(part.cloth.at, part.cloth.triangles(), part.follow) for part in hung.values()]
        count = (np.linalg.norm(step, axis=1) > 0.006).sum()
        assert count > 300, (sex, stout, count)
        for word, at in (("at rest", lambda points, _: points), ("standing", lambda points, weights: toon_tailor.standing(points, weights, look))):
            out = come_through(look.skin, step, ways, cloths, at)
            assert len(out) <= 0.002 * count, (sex, stout, word, len(out), "of", count, look.skin.points[out[:6]].round(3))
        # What it goes with has changed under the cloth only, not beside an edge nor in sight.
        moved = np.abs(ways - look.skin.weights).max(axis=1) > 1e-6
        rims = np.concatenate([part.cloth.at[ring] for part in hung.values() for ring in part.cut.open])
        near_ = np.linalg.norm(look.skin.points[moved][:, None] - rims[None], axis=2).min(axis=1)
        sight = look.skin.weights[:, ["Hand" in bone or bone == "Head" for bone in look.bones]].sum(axis=1) > 0.6
        assert moved.any() and not moved[sight].any() and near_.min() > 0.013 and np.allclose(ways.sum(axis=1), 1), (sex, stout, moved[sight].sum(), near_.min())


def test_a_gathered_sleeve_stands_off_a_little_and_falls_straight():
    """What the gathers add to the plain sleeve of the same body: that one is no straight cone itself, and against a straight line one measured the shoulder and not the gathers."""
    row = ALL[9]
    look, top, _ = worn(*row)
    kept = MADE.pop(row[:3])
    try:
        _, plain, _ = worn(*row[:3], {word: value for word, value in row[3].items() if word != "puff"})
    finally:
        MADE[row[:3]] = kept
    for name in ("left", "right"):
        joint, elbow = (look.joints[name.capitalize() + bone] for bone in ("Arm", "ForeArm"))
        along = toon_tailor.unit(elbow - joint)
        away = []
        for one in (top, plain):
            off = one.cloth.at[one.cloth.pieces[name].grid] - joint
            away.append(np.linalg.norm(off - toon_tailor.dot(off, along)[..., None] * along, axis=-1))
        more = away[0] - away[1]
        over, under = more[:, more.shape[1] // 2], more[:, 0]
        # The first row is the hem, the last the seam at the armhole.
        assert 0.001 < over.max() < 0.012 and over[-1] < 0.004, (name, over.round(4), "gathered at the shoulder, no balloon")
        assert 0.5 * over.max() < over[0] and np.ptp(over[:len(over) // 2]) < 0.004, (name, over.round(4), "and falls from there to the hem without being drawn in")
        assert np.abs(under).max() < 0.0015, (name, under.round(4), "but not in the armpit")


def test_a_neckband_ends_as_far_aside_of_a_long_neck_as_of_a_short_one():
    """Two dolls, one whose neck goes over into the shoulders at once and one with a long slope: the seam lies equally far aside of the neck on both, so lower on the second."""
    def doll(slope):
        # Round, 60 mm wide to each side at the neck, and under 1.40 m so much wider for each metre down.
        high, around = np.arange(1.20, 1.62, 0.004), np.linspace(0, 2 * np.pi, 48, endpoint=False)
        wide = 0.060 + np.maximum(1.40 - high, 0) * slope
        points = np.stack([np.outer(wide, np.sin(around)), -np.outer(wide, np.cos(around)), np.repeat(high[:, None], 48, axis=1)], axis=2).reshape(-1, 3)
        cell = np.arange(len(points)).reshape(len(high), 48)
        a, b, c, d = cell[:-1], np.roll(cell, -1, axis=1)[:-1], np.roll(cell, -1, axis=1)[1:], cell[1:]
        return SimpleNamespace(points=points, triangles=np.concatenate([np.stack([a, b, c], 2).reshape(-1, 3), np.stack([a, c, d], 2).reshape(-1, 3)]))

    look = SimpleNamespace(joints={"LeftArm": np.array([0.15, 0, 1.24]), "Head": np.array([0, 0, 1.55])})
    for slope in (3.0, 0.8):
        # The free edge lies `wide` metres up along the outline from where that is 15 mm farther aside than the neck.
        seam, along = 1.40 - 0.015 / slope, 0.011 / np.hypot(1.0, slope)
        assert abs(toon_tops.beside_the_neck(doll(slope), look, 0.015, 0.011) - (seam + along)) < 0.004, (slope, toon_tops.beside_the_neck(doll(slope), look, 0.015, 0.011), seam + along)


def test_no_row_of_a_panel_lies_folded_back_on_the_map():
    """The seam on the shoulder was seen twice, as a wedge, where the last rows of a back lay folded under one another on the map."""
    for row in ALL[9:11]:
        look, top, _ = worn(*row)
        for name in ("front", "back"):
            grid, uv = top.cloth.pieces[name].grid, top.cloth.pieces[name].uv
            there = (grid[1:] >= 0) & (grid[:-1] >= 0)
            step = np.diff(uv[..., 1], axis=0)[there]
            long = np.linalg.norm(top.cloth.at[grid[1:]] - top.cloth.at[grid[:-1]], axis=2)[there]
            assert (step > 0.25 * long - 1e-6).all(), (row, name, (step / long).min())


def test_the_neck_of_a_tee_is_a_round_u_close_to_the_neck():
    for row in ALL[9:11]:
        look, top, _ = worn(*row)
        edge, (aside, deep, _, wide) = top.cut.collar, top.how["round"]
        line, free = (edge.at(np.radians(np.arange(-180, 180, 3)), free=free) for free in (False, True))
        half, front = np.abs(line[:, 0]).max(), line[60]
        # At the sides so far aside of the neck as the table says, on everybody, whatever their neck, and in front as far under that.
        tall = toon_tailor.stands_at(look, 1.0) - toon_tailor.stands_at(look, 0.0)
        stands = SimpleNamespace(points=toon_tailor.standing(look.skin.points, look.skin.weights, look), triangles=look.skin.triangles)
        side = toon_tops.beside_the_neck(stands, look, aside * tall, wide)
        for place, high in ((free[90], side), (free[60], side - deep * tall)):
            assert abs(place[2] - high) < 0.009, (row, place.round(3), high.round(3))
        assert abs(front[0]) < 0.002 and 0.6 * half < line[:, 2].max() - front[2], (row, line[:, 2].max() - front[2], half, "down in front")
        # Half way across it has come up by less than a third: a U, no V. And nowhere a corner.
        side = line[60:90]
        up = np.interp(half / 2, side[:, 0], side[:, 2]) - front[2]
        assert up < 0.36 * (line[:, 2].max() - front[2]), (row, up)
        step = toon_tailor.unit(np.roll(line, -1, axis=0) - line)
        assert (toon_tailor.dot(step, np.roll(step, -1, axis=0)) > 0.93).all(), (row, toon_tailor.dot(step, np.roll(step, -1, axis=0)).min())


def test_the_neckband_of_a_tee_is_thin():
    for row in ALL[9:11]:
        edge = worn(*row)[1].cut.collar
        wide = np.linalg.norm(edge.at(np.arange(0, 6.2, 0.1), free=True) - edge.at(np.arange(0, 6.2, 0.1)), axis=1)
        assert 0.007 < wide.min() and wide.max() < 0.013, (row, wide.round(4), "a centimetre")


def test_beside_a_neckline_a_top_goes_as_the_skin():
    for row in ALL[9:11]:
        look, top, _ = worn(*row)
        cloth, ring = top.cloth, top.cloth.pieces["band"].grid[0]
        some = np.unique(np.concatenate([cloth.pieces[name].grid.ravel() for name in ("front", "back")]))
        some = some[some >= 0]
        far = np.linalg.norm(cloth.at[some][:, None] - cloth.at[ring][None], axis=2).min(axis=1)
        some = some[far < 0.028]
        triangle, shares, _ = toon_tailor.near(cloth.at[some], look.skin)
        own = (shares[:, :, None] * look.skin.weights[look.skin.triangles[triangle]]).sum(axis=1)
        # (Both sides go alike, which the skin under them does not quite.)
        assert len(some) > 40 and np.abs(top.follow[some] - own).max() < 0.07, (row, np.abs(top.follow[some] - own).max())


def test_a_shirt_of_rio_has_words_but_no_pocket_and_turned_up_sleeves():
    look, top, _ = worn(*ALL[11])
    cloth, how = top.cloth, top.how
    assert "pocket" not in cloth.pieces and "left hem roll" not in cloth.pieces and "front hem roll" in cloth.pieces, list(cloth.pieces)
    assert "pocket" in worn(*ALL[7])[1].cloth.pieces
    # What is turned up is the sleeve itself: it stands off the arm by a step, all round.
    for name in ("left", "right"):
        rows = cloth.at[cloth.pieces[name].grid[1:4, :-1]]
        middle = rows.mean(axis=1, keepdims=True)
        away = np.linalg.norm(rows - middle, axis=-1).mean(axis=1)
        assert away[1] - away[2] > 0.5 * how["rolled"], (name, away.round(4), how["rolled"])
        # Its end is straight, all its rings lie alike, and none crosses the next inside the bend of the elbow, where the cloth went through itself.
        whole = cloth.at[cloth.pieces[name].grid[:top.cut.set_rows, :-1]]
        line = whole.mean(axis=1)
        steps = toon_tailor.dot(np.diff(whole, axis=0), toon_tailor.unit(np.diff(line, axis=0))[:, None])
        assert steps.min() > 0.0005, (name, steps.min(axis=1).round(4))


def test_the_hem_of_a_long_shirt_is_one():
    look, top, _ = worn(*ALL[11])
    bones, follow = look.bones, top.follow
    for name in ("front", "back"):
        row = top.cloth.pieces[name].grid[0]
        row = row[row >= 0]
        side = [follow[row][:, [number for number, bone in enumerate(bones) if bone.startswith(word) and "Leg" in bone]].sum(axis=1) for word in ("Left", "Right")]
        step = np.abs(np.diff(side[0] - side[1]))
        assert step.max() < 0.45, (name, step.round(2), "from the one leg to the other it changes over some threads")


def test_the_leaf_of_a_collar_hangs_from_what_stands_round_the_neck():
    look, top, _ = worn(*ALL[11])
    grid, n, follow = top.cut.collar_grid, top.how["leaf_rows"], top.follow
    apart = [np.abs(follow[grid[row]] - follow[grid[n]]).sum(axis=1).max() for row in range(n + 1)]
    assert (np.diff(apart) <= 0).all() and apart[n - 1] < 0.56 * apart[0] and apart[n] == 0, np.round(apart, 3)


def test_a_pen_sits_in_the_pocket():
    look, top, _ = worn(*next(row for row in ALL if row[1] == "lines"))
    cloth = top.cloth
    over = standing_over(cloth.at[cloth.pieces["pen"].grid.ravel()], cloth.at, cloth.triangles("front"))
    assert np.nanmax(over) < 0.012 and np.nanmin(over) > -0.006 and np.isfinite(over).mean() > 0.5, (np.nanmin(over), np.nanmax(over))
    place = cloth.at[cloth.pieces["pen"].grid].reshape(-1, 3)
    assert place[:, 0].min() > 0.03 and np.ptp(place[:, 2]) > 0.02, "on the heart side, upright"


def test_a_standing_collar_ends_below_the_jaw():
    look, top, _ = worn(*ALL[11])
    m, rows = top.cut, top.cloth.at[top.cut.collar_grid]
    high, turn = m.collar.height(rows), m.collar.angle(rows)
    best = high.argmax(axis=0)
    room = m.jaw(turn[best, np.arange(rows.shape[1])])
    assert (high.max(axis=0) < room).all(), (high.max(axis=0).round(3), room.round(3))


def test_a_long_shirt_ends_as_far_under_the_hips_on_everybody():
    how, hems = {**toon_tops.TOPS["tee"]["male"], "under_hips": 0.06, "colours": {"cloth": (1, 2, 3)}}, []
    for lower in (0.0, 0.02):
        look = person("male", whole=True)
        look.joints = {name: place - (0, 0, lower * name.endswith("UpLeg")) for name, place in look.joints.items()}
        hems.append(toon_tops.tee(look, how)[1].hem)
    assert abs(hems[0] - hems[1] - 0.02) < 1e-6, hems
    # And who is told where theirs ends gets it there.
    look = person("male", whole=True)
    assert abs(toon_tops.tee(look, {**how, "hem_at": 0.47})[1].hem - toon_tailor.stands_at(look, 0.47)) < 1e-6


def test_a_shirt_hangs_over_trousers_that_stand_farther_off_than_it():
    look, top, _ = worn(*ALL[11])
    cloth, m, was = top.cloth, top.cut, top.cloth.at.copy()
    # Legs that reach 15 mm out from the shirt at its hem and a hand higher are well inside of it.
    turn, heights = toon_tailor.ANGLES[::4], np.arange(m.hem - 0.10, m.hem + 0.22, 0.01)
    own = toon_tailor.rounds(SimpleNamespace(points=was, triangles=cloth.triangles("front", "back")), m.body.origin, m.body.axes, [m.hem + 0.012])[0, ::4]
    far_ = own + np.interp(heights, (m.hem + 0.02, m.hem + 0.09), (0.015, -0.060))[:, None]
    at = m.body.origin * (1, 1, 0) + np.stack([far_ * np.sin(turn), -far_ * np.cos(turn), np.broadcast_to(heights[:, None], far_.shape)], axis=-1)
    grid = np.arange(at[..., 0].size).reshape(at.shape[:2])
    one, two, three, four = (part.ravel() for part in (grid[:-1], np.roll(grid[:-1], -1, axis=1), np.roll(grid[1:], -1, axis=1), grid[1:]))
    triangles = np.concatenate([np.stack([one, two, three], axis=1), np.stack([one, three, four], axis=1)])
    try:
        toon_tops.over_the_legs(cloth, m, top.how, SimpleNamespace(at=at.reshape(-1, 3), triangles=lambda *names: triangles))
        moved = np.linalg.norm(cloth.at - was, axis=1)
        low = toon_tailor.rounds(SimpleNamespace(points=cloth.at, triangles=cloth.triangles("front", "back")), m.body.origin, m.body.axes, [m.hem + 0.012])[0, ::4]
        assert np.nanmin(low - own) > 0.015 + 0.002, ((low - own).round(4), "outside of the legs all round")
        assert moved[was[:, 2] > m.hole[0][2] - 0.02].max() < 1e-9 and not moved[cloth.pieces["left"].grid].any(), "the chest and the sleeves stay"
        grid = cloth.pieces["front"].grid
        step = np.abs(np.diff(moved[grid[:m.set_rows if hasattr(m, "set_rows") else 10]], axis=0)).max()
        assert step < 0.012, (step, "it goes out little by little")
    finally:
        cloth.at[:] = was


def test_strewn_flowers_keep_their_size_beside_the_armholes():
    drawn = {}
    for pattern in ("plain", "chintz"):
        look = person("female", whole=True)
        look.collar = toon_clothes.collar_of(look)
        cloth, m = toon_tops.tee(look, {**toon_tops.TOPS["tee"]["female"], "colours": {"cloth": (1, 2, 3)}, "pattern": pattern})
        grid, uv = cloth.pieces["front"].grid[m.set_rows if hasattr(m, "set_rows") else 14:], cloth.pieces["front"].uv[m.set_rows if hasattr(m, "set_rows") else 14:]
        there = np.stack([grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:]]).min(axis=0) >= 0
        flat = np.stack([uv[:-1, 1:] - uv[:-1, :-1], uv[1:, :-1] - uv[:-1, :-1]], axis=-1)[there]
        real = np.stack([cloth.at[grid[:-1, 1:]] - cloth.at[grid[:-1, :-1]], cloth.at[grid[1:, :-1]] - cloth.at[grid[:-1, :-1]]], axis=-1)[there]
        drawn[pattern] = np.linalg.svd(real @ np.linalg.inv(flat), compute_uv=False)
    assert np.percentile(drawn["chintz"][:, 0], 95) < 1.45 and drawn["chintz"][:, 0].max() < drawn["plain"][:, 0].max(), {name: (np.percentile(part[:, 0], 95), part.max()) for name, part in drawn.items()}


def test_a_hem_is_level_on_who_stands():
    for tail in ((0.0, 2), (0.012, 2), (0.032, 8)):
        look = person("male", whole=True)
        look.collar = toon_clothes.collar_of(look)
        cloth, m = toon_tops.tee(look, {**toon_tops.TOPS["tee"]["male"], "colours": {"cloth": (1, 2, 3)}})
        ring = np.concatenate([m.front[0], m.back[0]])
        # As the legs come together the hem goes down beside them by three centimetres, and so does all of the cloth there.
        down = lambda at: at - 0.03 * np.sin(m.body.angle(at))[:, None] ** 2 * (0, 0, 1)
        far_up = cloth.at[m.front[-1][m.front[-1] >= 0]].copy()
        toon_tops.level_hem(cloth, m, down(cloth.at), tail)
        aside = np.abs(np.sin(m.body.angle(cloth.at[ring])))
        ends = down(cloth.at)[ring, 2]
        middle, seams = ends[aside < 0.4], ends[aside > 0.985]
        assert np.ptp(middle) < 0.005 and abs(seams.mean() - middle.mean() - tail[0]) < 0.004, (tail, np.ptp(middle), seams.mean() - middle.mean())
        assert np.abs(cloth.at[m.front[-1][m.front[-1] >= 0]] - far_up).max() < 1e-9, "the shoulders stay"


def test_the_fold_of_a_bell_stays_behind_its_edge_when_the_hem_is_levelled():
    look = person("female", whole=True)
    look.collar = toon_clothes.collar_of(look)
    cloth, m = toon_tops.tee(look, {**toon_tops.TOPS["tee"]["female"], "colours": {"cloth": (1, 2, 3)}})
    # The edge is uneven by a tenth of a millimetre, as it comes out on most: higher behind, so a round right there meets the back alone.
    ring = np.concatenate([m.front[0], m.back[0, 1:-1]])
    behind = np.abs(m.body.angle(cloth.at[ring])) > np.radians(120)
    cloth.at[ring, 2] = m.hem + np.where(behind, -0.00005, 0.00005)
    grid = cloth.pieces["hem"].grid
    far = lambda at: np.linalg.norm(((at - m.body.origin) * (1, 1, 0)), axis=-1)
    before = far(cloth.at[grid])
    # On who stands the edge is 2 mm lower than in front, but there.
    toon_tops.level_hem(cloth, m, cloth.at - 0.002 * np.sin(m.body.angle(cloth.at))[:, None] ** 2 * (0, 0, 1), (0.014, 2), bell=True)
    moved = far(cloth.at[grid]) - before
    assert np.ptp(moved, axis=0).max() < 0.004, (np.ptp(moved, axis=0).max(), "the rows of the fold go together")


def test_the_open_collar_of_a_shirt_leans_apart_in_front():
    aside = {}
    for slant in (0.0, 20.0):
        look, how = person("male", whole=True), {**toon_tops.TOPS["shirt"]["male"], "slant": slant, "colours": {"cloth": (1, 2, 3)}}
        look.collar = toon_clothes.collar_of(look)
        cloth, m = toon_tops.shirt(look, how)
        roll, seam = (np.abs(np.degrees((m.collar.angle(cloth.at[row]) + np.pi) % (2 * np.pi) - np.pi)) for row in (m.collar_grid[how["leaf_rows"] + 1], m.collar_grid[-1]))
        aside[slant] = roll[[0, -1]].mean() - seam[[0, -1]].mean()
        middle = len(roll) // 2
        assert abs(roll[middle] - 180) < 2 and abs(roll[0] - roll[-1]) < 1, "both sides alike, and nothing turns behind"
        # Its two leaves do not fall alike: one is a little longer.
        long = np.linalg.norm(cloth.at[m.collar_grid[0]][[1, -2]] - cloth.at[m.collar_grid[how["leaf_rows"]]][[1, -2]], axis=1)
        assert 0.001 < abs(long[0] - long[1]) < 0.018, long
    assert 12 < aside[20.0] - aside[0.0] < 26, aside


def test_the_free_edge_of_a_band_ends_in_the_skin():
    for row in ALL[9:11]:
        look, top, _ = worn(*row)
        _, over, there = toon_tops.over_the(look.skin, top.cloth.at[top.cloth.pieces["band"].grid[-1]])
        assert there.mean() > 0.9 and over[there].max() < -0.004, (row, there.mean(), over[there].max(), "one looks at skin or at the band, never between them")


def test_skin_beside_the_neckline_goes_in_until_all_of_it_is_under_the_cloth():
    look, top, _ = worn(*ALL[10])
    step = toon_clothes.drawn_in(look, {"top": top})
    line = top.cut.collar.at(toon_tailor.ANGLES)
    away = np.linalg.norm(look.skin.points[:, None] - line[None, ::12], axis=2).min(axis=1)
    # A bump of the shoulder as large as a finger that stands out of the cloth by 6 mm. It is to be under the cloth: beside a neckline as wide as this one the neck itself is as near.
    under = standing_over(look.skin.points, top.cloth.at, top.cloth.triangles("front", "back")) < -0.002
    at = np.flatnonzero(under & (away > 0.025) & (away < 0.045) & (look.skin.points[:, 0] > 0.03) & (np.abs(look.skin.points[:, 1] - line[:, 1].mean()) < 0.03))[0]
    bump = np.exp(-0.5 * (np.linalg.norm(look.skin.points - look.skin.points[at], axis=1) / 0.012) ** 2)
    out = step + (0.016 + np.linalg.norm(step[at])) * bump[:, None] * look.skin.normals
    done, (many, far_, left) = toon_clothes.beside_the_band(look, top, out)
    assert many > 5 and 0.003 < far_ < 0.016 and left == 0, (many, far_, left)
    assert not np.abs(done - out)[away > 0.095].any(), "nothing farther away"


def test_a_print_leaves_cloth_beside_it():
    look, top, _ = worn(*ALL[10])
    asked, real, told = [], toon_prints.lay_print, toon_prints.WIDE["boteco"]
    toon_prints.lay_print = lambda *some: asked.append(some[6])
    try:
        for toon_prints.WIDE["boteco"] in (0.05, 0.9):
            toon_prints.on_the_trunk(None, top.cloth, top.cut, "front", "boteco")
    finally:
        toon_prints.lay_print, toon_prints.WIDE["boteco"] = real, told
    line = top.cloth.at[top.cut.front[top.cut.front >= 0]]
    middle, _ = toon_prints.middle_height(top.cloth, top.cut, "front", "boteco")
    broad = np.ptp(line[np.abs(line[:, 2] - middle) < 0.025, 0])
    most = toon_prints.along_the_cloth(top.cloth, "front", middle, toon_prints.MOST * broad)
    assert asked[0] < 0.6 * asked[1] and abs(asked[1] - most) < 1e-6, (asked, most)


def test_the_skin_in_the_armpits_goes_in_too():
    look, top, _ = worn(*ALL[10])
    step = np.linalg.norm(toon_clothes.in_the_armpits(look.skin, top.cloth, np.zeros(look.skin.points.shape)), axis=1)
    rows = top.cloth.at[top.cloth.pieces["left"].grid]
    count = rows.shape[1] // 4 + 1
    low = np.concatenate([rows[-1, :count], rows[-1, -count:]])
    beside = np.linalg.norm(look.skin.points[:, None] - low[None], axis=2).min(axis=1)
    hem = np.linalg.norm(look.skin.points[:, None] - rows[0][None], axis=2).min(axis=1)
    left = look.skin.points[:, 0] > 0
    assert 0.006 < step[left].max() < 0.0125 and not step[left & (beside > 0.051)].any(), (step.max(), "in the armpit and nowhere else")
    assert not step[left & (hem < 0.012)].any(), "what one sees in the hem of the sleeve stays"


if __name__ == "__main__":
    run_all(globals(), "toon_tops, every kind")
