"""Swimwear (`toon_swim`): plain Python, `python tests/test_toon_swim.py`. On two made-up persons of different build, out of the rods of `toon_dressed`: whatever holds only
for the numbers of one body fails on the other."""
import functools
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toon_dressed  # noqa: E402  (puts tools/ on the path)
import toon_clothes  # noqa: E402
import toon_patterns  # noqa: E402
import toon_swim as swim  # noqa: E402
from toon_tailor import follows, near, normals_of, tucked, unit  # noqa: E402

# How much bigger, and how much stouter, each is than the rods.
BUILDS = {"slight": (1.0, 0.0), "tall and stout": (1.12, 0.014)}
# For the cloth and what a pattern asks for besides, in its order; and what the bindings may be told to be.
INKS, EDGE = ((30, 60, 120), (250, 250, 0), (250, 120, 0), (0, 200, 120), (200, 40, 40), (250, 200, 220)), (240, 240, 240)


@functools.lru_cache(None)
def person(build):
    """A whole skin with joints and weights: the old clothes are not there, for the swimwear must not ask for them."""
    size, stout = BUILDS[build]
    chest = lambda points: np.linalg.norm(points * (0.6, 1, 1) - (0, -0.075, 1.205), axis=1) - 0.055
    field = lambda points: np.minimum(toon_dressed.far(points), chest(points)) - stout
    points, triangles = toon_dressed.surface(field, (-0.47, -0.25, -0.05), (0.47, 0.22, 1.77))
    skin = toon_dressed.worn(points, triangles, lambda middle: np.ones(len(middle), bool))
    skin.points = skin.points * size
    skin.normals = normals_of(skin.points, skin.triangles)
    return SimpleNamespace(sex="female", name="nobody", joints={name: place * size for name, place in toon_dressed.JOINTS.items()}, bones=list(toon_dressed.JOINTS), skin=skin)


@functools.lru_cache(None)
def cut(build, word):
    make, how = (swim.top, swim.SWIM_TOP) if word == "top" else (swim.bottom, swim.SWIM_SHORTS)
    return make(person(build), how)


def everywhere(test):
    """The test on each build and each of the two pieces."""
    @functools.wraps(test)
    def all_():
        for build in BUILDS:
            for word in ("top", "bottom"):
                test(build, word)
    return all_


@functools.lru_cache(None)
def worn(build, word):
    """What the clothes step makes of a piece: the faces that cover, the places of its openings, and the skin drawn in under it."""
    look, (cloth, m) = person(build), cut(build, word)
    cover = toon_clothes.covering({word: SimpleNamespace(cloth=cloth, cut=m)})
    gives = toon_clothes.giving(look, {word: SimpleNamespace(cloth=cloth, cut=m, how=swim.SWIM_TOP)})
    # Places close together on the openings: those of the cloth are three centimetres apart.
    rims = np.concatenate([np.linspace(line[:-1], line[1:], 9)[:-1].reshape(-1, 3) for line in (cloth.at[ring] for ring in m.open)])
    return cover[0][1], rims, look.skin.points + tucked(cover, look.skin, gives=gives)


def behind(points, ways, at, faces, reach=0.08):
    """Whether one who goes from each point along its way comes through one of the faces within `reach` metres."""
    least, most, out = at[faces].min(axis=1), at[faces].max(axis=1), np.zeros(len(points), bool)
    # Cube by cube of six centimetres, each with the faces its points can come to: all points with all faces took minutes.
    cube, number = np.unique(np.floor(points / 0.06).astype(int), axis=0, return_inverse=True)
    order, number = np.argsort(number, axis=None, kind="stable"), number.ravel()
    for part in np.split(order, np.flatnonzero(np.diff(number[order])) + 1):
        low, high = points[part].min(axis=0) - reach, points[part].max(axis=0) + reach
        near_ = faces[((least <= high) & (most >= low)).all(axis=1)]
        if not len(near_):
            continue
        one, side, other = at[near_[:, 0]], at[near_[:, 1]] - at[near_[:, 0]], at[near_[:, 2]] - at[near_[:, 0]]
        cross = np.cross(ways[part][:, None], other[None])
        lean = (cross * side[None]).sum(axis=2)
        lean = np.where(np.abs(lean) < 1e-12, np.nan, lean)
        away = points[part][:, None] - one[None]
        u, turned = (away * cross).sum(axis=2) / lean, np.cross(away, side[None])
        v, far = (ways[part][:, None] * turned).sum(axis=2) / lean, (other[None] * turned).sum(axis=2) / lean
        with np.errstate(invalid="ignore"):
            out[part] = ((u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (far > -1e-4) & (far < reach)).any(axis=1)
    return out


def from_the(places, points):
    """How far each point is from the nearest of some places."""
    return np.sqrt(np.maximum((points ** 2).sum(axis=1)[:, None] + (places ** 2).sum(axis=1) - 2 * points @ places.T, 0).min(axis=1))


def round_about(points, at, faces):
    """How much of all that is round each point the faces take up: nearly all of it (1) deep inside a garment, and less than half (0.5) outside of it, also right beside an opening."""
    a, b, c = (at[faces[:, k]] - points[:, None] for k in range(3))
    long_a, long_b, long_c = (np.linalg.norm(way, axis=2) for way in (a, b, c))
    over = (a * np.cross(b, c)).sum(axis=2)
    under = long_a * long_b * long_c + (a * b).sum(axis=2) * long_c + (b * c).sum(axis=2) * long_a + (c * a).sum(axis=2) * long_b
    return np.arctan2(over, under).sum(axis=1) / (2 * np.pi)


def stepping(look, points, weights, swing=25.0, closer=6.0, arms=35.0):
    """Points as they are in a long step: one leg ahead and one behind, both closer together than at rest, as they are in every clip, and the arms down."""
    def turn(axis, angle):
        c, s_ = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        return np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]]) if axis == "x" else np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])

    moves = {}
    for side, sign in (("Left", 1), ("Right", -1)):
        for root, bones, about in (("UpLeg", ("UpLeg", "Leg", "Foot", "ToeBase"), turn("x", -sign * swing) @ turn("y", sign * closer)), ("Arm", ("Arm", "ForeArm", "Hand"), turn("y", sign * arms))):
            joint = look.joints[side + root]
            moves.update({side + bone: (about, joint - about @ joint) for bone in bones})
    out = np.zeros(points.shape)
    for number, bone in enumerate(look.bones):
        about, along = moves.get(bone, (np.eye(3), np.zeros(3)))
        out += weights[:, number, None] * (points @ about.T + along)
    return out


def looks_out(cloth, m, name):
    """The share of the faces of a piece that look away from the body."""
    corners = cloth.at[cloth.triangles(name)]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    triangle = near(corners.mean(axis=1), m.form)[0]
    out = normals_of(m.form.points, m.form.triangles)[m.form.triangles[triangle]].mean(axis=1)
    return ((normal * out).sum(axis=1) > 0).mean()


@everywhere
def test_it_is_whole_and_small(build, word):
    cloth, m = cut(build, word)
    faces = cloth.triangles()
    assert np.isfinite(cloth.at[faces]).all() and len(faces) <= 2000, (build, word, len(faces))
    plain = cloth.triangles(*[name for name in cloth.pieces if not name.startswith("cord")])
    count = np.unique(np.sort(np.concatenate([plain[:, [0, 1]], plain[:, [1, 2]], plain[:, [2, 0]]]), axis=1), axis=0, return_counts=True)[1]
    assert count.max() == 2, "no edge has three faces"


@everywhere
def test_every_piece_looks_outwards(build, word):
    # The end of a binding goes down into the skin and looks aside: the rest of it, by far the most, looks out.
    cloth, m = cut(build, word)
    for name in cloth.pieces:
        if not name.startswith(("cord", "hem")):
            assert looks_out(cloth, m, name) > (0.7 if name.startswith("band") else 0.97), (build, word, name, looks_out(cloth, m, name))


@everywhere
def test_its_two_sides_are_the_same(build, word):
    cloth, m = cut(build, word)
    # Not the bow, which is tied, nor the lips (`hem`), which go down into the skin: that of these persons differs from side to side by a centimetre.
    points = cloth.at[np.unique(cloth.triangles(*[name for name in cloth.pieces if not name.startswith(("cord", "hem"))]))]
    far = np.linalg.norm(points[:, None] - (points * (-1, 1, 1))[None], axis=2).min(axis=1)
    assert far.max() < 0.004, (build, word, far.max())


@everywhere
def test_no_skin_is_seen_through_it(build, word):
    look, (cloth, m) = person(build), cut(build, word)
    covers, rims, skin = worn(build, word)
    # Next to an opening the arm, the neck or the leg comes out of it, and the skin of these persons has faces of two centimetres.
    away = from_the(rims, skin) > 0.015
    # Who goes from the skin into the body must not come through the cloth: there the skin stands over it. How near the cloth is says nothing: beside an armhole lies the arm.
    under, over = (behind(skin, way * look.skin.normals, cloth.at, covers, 0.03) & away for way in (1, -1))
    assert under.sum() > 50 and not over.any(), (build, word, under.sum(), look.skin.points[over])


@everywhere
def test_the_skin_under_it_goes_in(build, word):
    # With `edges` named in the cut the clothes step let the skin at the thighs and the shoulders where it was, and it came through in every clip.
    look, (cloth, m) = person(build), cut(build, word)
    covers, rims, skin = worn(build, word)
    under = behind(look.skin.points, look.skin.normals, cloth.at, covers, 0.03) & (from_the(rims, look.skin.points) > 0.02)
    deep = np.linalg.norm(skin - look.skin.points, axis=1)[under]
    assert under.sum() > 40 and (deep > 0.005).mean() > 0.95, (build, word, under.sum(), (deep > 0.005).mean())


@everywhere
def test_in_a_step_no_skin_comes_through(build, word):
    look, (cloth, m) = person(build), cut(build, word)
    covers, rims, skin = worn(build, word)
    faces, weights = look.skin.triangles, follows(cloth, look, word)
    middle = lambda at: at[faces].mean(axis=1)
    # Which way is out the skin tells as it was: drawn in, some of its faces look aside or back.
    out = lambda at: unit(np.cross(at[faces[:, 1]] - at[faces[:, 0]], at[faces[:, 2]] - at[faces[:, 0]]))
    # (A whole face away from an opening, and the faces are two centimetres wide: one in the armpit looks aside, past the edge of the strap, and was told to come through however far off the cloth is.)
    under = behind(middle(skin), out(look.skin.points), cloth.at, covers) & (from_the(rims, middle(skin)) > 0.023)
    body, whole, moved = (stepping(look, points, held) for points, held in ((skin, look.skin.weights), (look.skin.points, look.skin.weights), (np.nan_to_num(cloth.at), weights)))
    # By a millimetre it may: the faces of these persons are twenty wide.
    through = behind((middle(body) - 0.001 * out(whole))[under], -out(whole)[under], moved, covers, 0.03)
    assert under.sum() > 80 and not through.any(), (build, word, under.sum(), through.sum(), np.round(middle(skin)[under][through][:6], 2).tolist())


@everywhere
def test_skin_in_sight_stays_where_it_is(build, word):
    # What gives way under a neckline was asked by a plane through it, and at the nape, where the edge dips under that plane, the skin over it went in by a centimetre: a dent in sight.
    look, (cloth, m) = person(build), cut(build, word)
    covers, rims, skin = worn(build, word)
    clear = ~behind(look.skin.points, look.skin.normals, cloth.at, covers, 0.03) & ~behind(look.skin.points, -look.skin.normals, cloth.at, covers, 0.03)
    moved = np.linalg.norm(skin - look.skin.points, axis=1)
    # Between the thighs, and where the cloth goes straight from one to the other over the groin, the skin of somebody stout has no cloth before it as near as that. Nobody sees it.
    went = np.flatnonzero(clear & (moved > 0.004))
    seen = went[round_about(look.skin.points[went], cloth.at, covers) < 0.5]
    assert clear.sum() > 500 and not len(seen), (build, word, moved[seen], look.skin.points[seen])


def test_the_chest_is_held_in_one_round_form():
    # Straight from the neck to the furthest place and straight on to the band, the cloth came to a point there.
    heights, before = np.arange(0.9, 1.3, 0.006), np.maximum(np.cos(swim.ANGLES), 0)
    pointed = 0.10 + before * np.maximum(0.05 - 0.6 * np.abs(heights - 1.1), 0)[:, None]
    held = swim.rounded_off(pointed, heights, 1.0, 0.45, swim.SWIM_TOP["firm"])
    sharp = lambda line: -np.diff(line[:, before.argmax()], 2).min()
    assert sharp(held) < 0.4 * sharp(pointed), (sharp(held), sharp(pointed))
    # The skin goes in by as much as a firm cloth presses and no more; behind, and under the hem, it all stays.
    assert 0.004 < (pointed - held).max() < 0.012, (pointed - held).max()
    assert np.allclose(held[:, before == 0], pointed[:, before == 0]) and np.allclose(held[heights <= 1.0], pointed[heights <= 1.0])


def test_an_arm_beside_the_top_does_not_give_way():
    # The back of an arm looks backwards as the cloth over the back does: it went in towards that, and there was a hole in the arm.
    for build in BUILDS:
        cloth, m = cut(build, "top")
        places = cloth.at[m.back[2:5, 3:-3]].reshape(-1, 3)
        normal = cloth.normals("back")[m.back[2:5, 3:-3]].reshape(-1, 3)
        gives = lambda far, way: swim.pressed(places + far * normal, way * normal, cloth, m, swim.SWIM_TOP)
        assert gives(0.007, 1).mean() > 0.95, (build, "what stands out a little", gives(0.007, 1).mean())
        assert not gives(0.022, 1).any() and not gives(0.007, -1).any(), (build, "an arm")


def test_the_places_go_with_the_body():
    # In shares of the way from the hips to the neck, both persons wear it at the same places, though one is an eighth taller.
    places = []
    for build in BUILDS:
        (upper, top), (lower, bottom) = cut(build, "top"), cut(build, "bottom")
        body = top.measures
        neckline = upper.at[top.neck]
        share = lambda height: (height - body.hip[2]) / body.long
        # The hem goes by the fork: where the thighs touch, that is lower.
        places.append([share(neckline[:, 2].min()), share(top.low), share(bottom.waist), (body.fork - lower.at[bottom.left[0], 2].mean()) / (body.fork - body.knee[2])])
        assert body.chest < neckline[:, 2].min(), "the neckline lies over the chest"
        assert top.low < body.under and bottom.waist < top.low, "a broad band under the chest, and the waist under that"
        assert body.knee[2] < lower.at[bottom.left[0], 2].min() < body.fork, "the hem is on the thigh"
    assert np.abs(np.subtract(*places)).max() < 0.06, np.round(places, 3)


def test_the_front_of_the_shorts_is_flat():
    for build in BUILDS:
        cloth, m = cut(build, "bottom")
        body, grid = m.measures, m.left[m.low + 3:-1]
        # From thigh to thigh, over the bend under it: nothing stands out before the line across, and nothing goes in behind it.
        for row in grid:
            places = cloth.at[row[:len(row) // 2]]
            ahead = np.interp(abs(body.hip[0]), places[:, 0], -places[:, 1])
            middle = -places[places[:, 0] < 0.5 * abs(body.hip[0]), 1]
            assert np.abs(middle - ahead).max() < 0.02, (build, middle - ahead)
        # And from top to bottom no hollow and no bulge.
        seam = cloth.at[grid[:, 0]]
        line = np.interp(seam[:, 2], seam[[0, -1], 2], seam[[0, -1], 1])
        assert np.abs(seam[:, 1] - line).max() < 0.02, (build, seam[:, 1] - line)


def test_edges_have_a_thickness():
    for build in BUILDS:
        cloth, m = cut(build, "top")
        for name in ("band", "band left", "band right", "band low"):
            row = cloth.at[cloth.pieces[name].grid[2]]
            off = np.linalg.norm(row - near(row, m.form)[2], axis=1)
            assert np.median(off) > swim.AIR, (build, name, np.median(off))


def test_a_hollow_is_gone_straight_over():
    heights = np.arange(0, 1, 0.1)
    radius = np.ones((10, 4))
    radius[4:6] = 0.5
    assert np.allclose(swim.bridged(radius, heights, 0.35), 1)
    assert np.allclose(swim.bridged(radius, heights, 0.2)[4:6], 0.75), "a longer one than that is gone into"
    hill = np.ones((10, 4))
    hill[5] = 2
    assert (swim.bridged(hill, heights, 0.3) >= hill).all() and swim.bridged(hill, heights, 0.3)[5].max() == 2


def painted(word, pattern, told, repeat, size=256):
    """The map of a piece in one of its cloths, in the colours `INKS` and those `told`, and which colour is which."""
    (cloth, m), kind = cut("slight", word), (swim.TOPS if word == "top" else swim.BOTTOMS)["swim"]
    about = kind.patterns[pattern]
    colours = {**dict(zip((*kind.colours, *about.colours), INKS)), **told}
    # Nothing on the map has a colour that need not be told.
    assert {cloth.plain.get(name) for name in cloth.hidden} == {None}, word
    sheet = toon_clothes.Sheet(cloth, np.array(colours["cloth"]) / 255, size=size)
    sheet.places = sheet.stood = np.zeros((size, size, 3))
    about.paint(sheet, cloth, m, dict(kind.how["female"], repeat=repeat), colours)
    assert np.isfinite(sheet.colour).all() and np.isfinite(sheet.bump).all()
    return sheet, cloth, colours


def test_every_cloth_can_be_painted():
    """Of one colour or with a pattern: all its colours are there, and the bindings have the one that is told, or one that goes with the cloth."""
    far = lambda pixels, colour: np.abs(pixels - np.array(colour) / 255).max(axis=-1)
    for word in ("top", "bottom"):
        for pattern, about in toon_patterns.PATTERNS.items():
            for told in ({}, {"edge": EDGE}):
                # (Small patterns are lost on a small map; for the binding it is large enough.)
                sheet, cloth, colours = painted(word, pattern, told, about.repeat, 256 if told else 512)
                shown = np.concatenate([sheet.colour[sheet.part(name).box].reshape(-1, 3) for name in ("front", "back", "left", "right") if name in cloth.pieces])
                for name in () if told else ("cloth", *about.colours):
                    assert (far(shown, colours[name]) < 0.15).mean() > 0.003, (word, pattern, name)
                band = np.median(sheet.colour[sheet.part("band").box].reshape(-1, 3), axis=0)
                darkest = min((colours[name] for name in ("cloth", *about.colours)), key=lambda one: np.dot(one, (0.3, 0.59, 0.11)))
                assert far(band, told.get("edge", darkest)) < 0.12, (word, pattern, told, band * 255)
        sheet, cloth, colours = painted(word, "plain", {}, 0.03)
        band, body = (np.median(sheet.colour[sheet.part(name).box].reshape(-1, 3), axis=0) for name in ("band", "front" if word == "top" else "left"))
        assert far(body, colours["cloth"]) < 0.01 and (band < 0.8 * body).all(), "a binding of the same cloth is a darker tone of it"


def test_a_pattern_runs_on_over_the_middle_in_front():
    """Where the two legs of the shorts meet one looks at them: two places that are sewn together have the same place of the pattern, from the fork up."""
    laid, swim.woven = swim.woven, lambda *told: lambda u, v: np.stack([u, v, 0 * u], axis=-1)
    try:
        sheet, cloth, _ = painted("bottom", "tiedye", {}, 0.16, 512)
    finally:
        swim.woven = laid
    at, low = {name: (sheet.uv(name) * sheet.size).astype(int) for name in ("left", "right")}, cut("slight", "bottom")[1].low
    for row in range(low + 2, len(at["left"]) - 1):
        # Looked at two points of the map beside the seam, on either side.
        one, other = (sheet.colour[y, x] for x, y in (at["left"][row, 0] + (2, 0), at["right"][row, -1] - (2, 0)))
        assert np.abs((one - other)[:2] * sheet.scale - (4, 0)).max() < 1.6, (row, one, other)


if __name__ == "__main__":
    import time
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            start = time.time()
            test()
            print(f"ok {name} ({time.time() - start:.1f} s)", flush=True)
    print("toon_swim: all passed")
