"""Shoes (`tools/toon_shoes.py`), made for the made-up person of `toon_dressed.py`: run with `python tests/test_toon_shoes.py` (numpy only).

What must hold on any foot: they are a pair, they stand on the floor under the ball and tip over it, what lies in one place goes one way, the outline is round,
the skin a shoe covers goes in, a low shoe closes on the foot, a flip-flop hangs between the first two toes, the strap of a slide lies tight over the instep, the laces of a
sneaker cross on its upper, and who wears high heels stands on the ball and the heel."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "tools")]
import toon_shoes  # noqa: E402
import toon_tailor  # noqa: E402
import toon_whole  # noqa: E402
from toon_dressed import run_all, far, person, surface  # noqa: E402


# Shoes are made on the person as they come: nothing of the new clothes is needed for it.
LOOK = {sex: person(sex) for sex in ("female", "male")}

# One of every kind, in colours that tell their parts from each other, and on whose foot: the made-up man has no skin on his.
PLAIN = dict(shoe=(200, 40, 40), insole=(60, 60, 200), stitch=(240, 240, 240), rubber=(250, 250, 250), sole=(90, 70, 50), tab=(40, 160, 40), line=(40, 160, 160), sock=(120, 120, 120),
             lace=(230, 230, 60), gore=(40, 200, 40), inside=(160, 160, 160), bow=(40, 40, 220), strap=(220, 120, 220), detail=(40, 60, 200))
WORN = {kind: {"plimsolls": "male", "flipflops": "toed", "slides": "toed", "sandals": "toed", "sneakers": "toed", "dress_shoes": "toed", "heels": "toed"}.get(kind, "female") for kind in toon_shoes.KINDS}
MADE = {}


def shod(kind):
    """The person and a shoe of that kind on them, made once for all the tests."""
    if kind not in MADE:
        MADE[kind] = toon_shoes.shod(LOOK[WORN[kind]], dict(kind=kind, colours={word: PLAIN[word] for word in toon_shoes.KINDS[kind].colours}))
    return LOOK[WORN[kind]], MADE[kind]


# The toes of a left foot, from the big one on: where they start and end, and how thick they are; the last is the skin between the first two. The second and the third stand
# farther apart, and the gap between them is deeper: it is the wrong one.
TOES = [((0.119, -0.130, 0.024), (0.1150, -0.192, 0.0145), 0.0125), ((0.139, -0.130, 0.022), (0.1435, -0.186, 0.0105), 0.0085), ((0.158, -0.130, 0.022), (0.1700, -0.177, 0.0100), 0.0080),
        ((0.166, -0.125, 0.020), (0.1850, -0.163, 0.0095), 0.0075), ((0.130, -0.130, 0.010), (0.1305, -0.196, 0.0030), 0.0035)]


def toed_foot(points, toes=TOES):
    """How far points are from the left foot of the made-up person with these toes: negative inside."""
    out = [far(points)]
    for one, two, wide in toes:
        one, two = np.array(one), np.array(two)
        share = np.clip((points - one) @ (two - one) / ((two - one) @ (two - one)), 0, 1)
        out.append(np.linalg.norm(points - one - share[:, None] * (two - one), axis=1) - wide)
    return np.min(out, axis=0)


LOOK["toed"] = person("female")
LOOK["toed"].skin = SimpleNamespace(**dict(zip(("points", "triangles"), surface(toed_foot, (0.07, -0.22, -0.02), (0.21, 0.08, 0.26), 0.006))))
LOOK["toed"].skin.normals = toon_tailor.normals_of(LOOK["toed"].skin.points, LOOK["toed"].skin.triangles)
# The same foot with the tips of the first three toes level and skin between the first two up to them: there both gaps begin at the same place, and the wrong one is deeper from the start.
LEVEL_TOES = [(one, (two[0], -0.205 + wide, two[2]), wide) for one, two, wide in TOES[:3]] + [TOES[3], (TOES[4][0], (0.1310, -0.1985, 0.0030), 0.0065)]


def test_an_outline_is_closed_and_round():
    turn = np.linspace(0, 2 * np.pi, 500)
    foot = np.stack([0.04 * np.sin(turn) + 0.1, -0.04 * np.cos(turn) - 0.07 * np.sign(np.cos(turn)), np.zeros(500)], axis=1)
    line = toon_shoes.outlined(foot, np.array([0.0, -1.0]), 0.0, 36)
    assert np.allclose(line[0], line[-1]) and abs(np.ptp(line[:, 1]) - 0.22) < 0.004 and abs(np.ptp(line[:, 0]) - 0.08) < 0.004
    ahead = toon_tailor.unit(np.diff(line, axis=0))
    turns = np.degrees(np.arccos(np.clip((ahead * np.roll(ahead, -1, axis=0)).sum(axis=1), -1, 1)))
    assert turns.max() < 40, "no corner, at the heel or the toe"


def stands(shoe, points):
    """Places of a pair of shoes as they are when somebody stands in them: high heels are cut round a flat foot."""
    return points + toon_shoes.stood_up(shoe.cut, points, np.ones(len(points))) if hasattr(shoe.cut, "stands") else points


def on_both_legs(look):
    """Whoever has the skin of a left foot alone (`toed_foot`), with its mirror for a right one: a sock over the ankle goes with the leg inside it, and asks for that on both sides."""
    if hasattr(look.skin, "weights"):
        return look
    skin, legs = look.skin, [look.bones.index(side + "Leg") for side in ("Left", "Right")]
    both = SimpleNamespace(points=np.concatenate([skin.points, skin.points * (-1, 1, 1)]), triangles=np.concatenate([skin.triangles, skin.triangles[:, ::-1] + len(skin.points)]),
                           weights=np.eye(len(look.bones))[np.repeat(legs, len(skin.points))])
    return SimpleNamespace(**{**vars(look), "skin": both})


def test_the_laces_of_a_boot_lie_on_its_leather():
    look, shoe = shod("boots")
    cloth = shoe.cloth
    leather = SimpleNamespace(points=cloth.at, triangles=cloth.triangles("upper", "sock"))
    leather.normals = toon_tailor.normals_of(leather.points, leather.triangles)
    laces = [name for name in cloth.pieces if name.startswith("lace ")]
    assert len(laces) == 2 * toon_shoes.SHOES["boots"]["laces"] - 1 and set(laces) <= set(toon_shoes.KINDS["boots"].in_leg), "trousers keep off them too"
    for name in laces:
        # The middle of each band: its ends go into the holes.
        middle = cloth.at[cloth.pieces[name].grid[1:3, 1:-1]].reshape(-1, 3)
        triangle, shares, on_it = toon_tailor.near(middle, leather)
        out = ((middle - on_it) * leather.normals[leather.triangles[triangle]].mean(axis=1)).sum(axis=1)
        assert 0.0005 < out.min() and out.max() < 0.0080, (name, out.min(), out.max())


def test_shoes_are_a_pair_on_the_floor():
    for kind in toon_shoes.KINDS:
        look, shoe = shod(kind)
        look = on_both_legs(look)
        points, faces, uv, weights = toon_shoes.pair_of(look, shoe)
        points = stands(shoe, points)
        half = len(points) // 2
        assert np.allclose(points[:half] * (-1, 1, 1), points[half:]) and np.allclose(uv[:half], uv[half:]), kind
        assert abs(points[:, 2].min() - look.shoes.points[:, 2].min()) < 0.001 and np.allclose(weights.sum(axis=1), 1), kind
        assert np.isfinite(points).all() and shoe.sheet.colour.shape == (512, 512, 3) and len(toon_tailor.in_triangles(faces)) < 4000, kind
        # Seen from outside: the volume the faces close in has the right sign on both sides.
        for some in (faces[:len(faces) // 2], faces[len(faces) // 2:]):
            sole = toon_tailor.in_triangles([face for face in some])
            at = points[sole] - points[sole].reshape(-1, 3).mean(axis=0)
            assert np.einsum("ij,ij->i", at[:, 0], np.cross(at[:, 1], at[:, 2])).sum() > 0, kind


def test_a_shoe_tips_over_its_ball():
    for kind, sex in WORN.items():
        look = LOOK[sex]
        shoe, cut = toon_shoes.cut_shoe(look, dict(kind=kind))
        if kind in ("heels", "dress_shoes"):
            # The heel of these is a block or a pin of its own.
            continue
        used = np.unique(shoe.triangles())
        at, flat = shoe.at[used], cut.flat[used]
        share, high = (flat[:, :2] @ cut.along - cut.heel) / cut.long, at[:, 2] - cut.floor
        assert abs(high.min()) < 1e-6 and abs(high[(share > 0.4) & (share < 0.55)].min()) < 0.0002, "it stands on the floor under the ball"
        assert 0.007 < high[share > 0.985].min() < 0.022 and 0.003 < high[share < 0.015].min() < 0.015, "the tip is off the floor and so is the end of the heel"
        reach = lambda points: (points[points[:, 0] > 0][:, :2] @ cut.along).max()
        assert kind != "plimsolls" or reach(at) < reach(look.shoes.points) + 0.0005, "no longer before the toes than the old one"
        # The heel comes up by 35 degrees and the toes do not bend: the tip goes a good deal less deep than that of a flat sole.
        ball = np.append((cut.heel + 0.62 * cut.long) * cut.along, cut.floor)
        c, s = np.cos(np.radians(35)), np.sin(np.radians(35))
        deep = lambda points: ((points - ball)[:, 2] * c - ((points - ball)[:, :2] @ cut.along) * s).min()
        assert deep(at) > deep(flat) + 0.55 * toon_shoes.measures(kind, look.sex)["spring"][0], (kind, deep(at), deep(flat))


def test_what_lies_in_one_place_of_a_shoe_goes_one_way():
    # The rim along the edge of the upper, and the middle of the sole, where a round of points closes in one place.
    for kind in toon_shoes.KINDS:
        look, shoe = shod(kind)
        look = on_both_legs(look)
        points, _, _, weights = toon_shoes.pair_of(look, shoe)
        place = toon_tailor.places_of(points)
        assert np.bincount(place).max() >= toon_shoes.measures(kind, look.sex)["columns"], "there are such places"
        same = np.stack([np.bincount(place, weights=column) for column in weights.T], axis=1) / np.bincount(place)[:, None]
        assert np.abs(weights - same[place]).max() < 1e-6, kind


def test_the_skin_under_a_plimsoll_goes_in():
    look, shoe = shod("plimsolls")
    assert np.isfinite(shoe.cloth.at).all(), "no place is left without coordinates"
    # The made-up man has no skin under his trousers, a real one may: an ankle as bare as it is under a sock.
    points, triangles = surface(far, (-0.3, -0.25, 0.02), (0.3, 0.2, 0.2))
    bare = SimpleNamespace(points=points, normals=toon_tailor.normals_of(points, triangles))
    foot = toon_shoes.covered_foot(shoe)
    into = lambda cloths: np.linalg.norm(toon_tailor.tucked(cloths, bare, 0.012, -0.02, more=0.0), axis=1)
    upper, sock = (shoe.cloth.at[shoe.cloth.pieces[name].grid][..., 2] for name in ("upper", "sock"))
    ankle = (bare.points[:, 2] > upper.max()) & (bare.points[:, 2] < sock[-1].min() - 0.005)
    assert ankle.sum() > 40 and (into(foot)[ankle] > 0.005).mean() > 0.95, (int(ankle.sum()), (into(foot)[ankle] > 0.005).mean())
    stray = [(np.concatenate([points, np.full((1, 3), np.nan)]), triangles, edge) for points, triangles, edge in foot]
    assert np.allclose(into(stray), into(foot)), "a place that lies in no face changes nothing"


def bony(points):
    """How far points are from the made-up person with bones at the ankle and a heel that stand out farther than their old shoes: negative inside."""
    out = [far(points)]
    side = np.abs(points[:, :1])
    for place, wide in (((0.158, 0.005, 0.062), 0.028), ((0.103, -0.002, 0.066), 0.028), ((0.130, 0.024, 0.046), 0.031)):
        out.append(np.linalg.norm(np.concatenate([side, points[:, 1:]], axis=1) - place, axis=1) - wide)
    return np.min(out, axis=0)


def test_a_plimsoll_and_its_sock_on_a_bare_leg():
    look = person("male")
    look.bottom, points_of = None, surface(bony, (-0.3, -0.25, -0.02), (0.3, 0.2, 0.7), 0.010)
    look.skin = SimpleNamespace(points=points_of[0], triangles=points_of[1], normals=toon_tailor.normals_of(*points_of))
    shoe = toon_shoes.shod(look, dict(kind="plimsolls", colours={word: PLAIN[word] for word in toon_shoes.KINDS["plimsolls"].colours}))
    at, pieces, floor = shoe.cloth.at, shoe.cloth.pieces, shoe.cut.floor
    # No skin is seen through the shoe or the sock.
    gone = toon_tailor.tucked(toon_shoes.covered_foot(shoe), look.skin, 0.012, -0.02, more=0.0)
    left = look.skin.points[:, 0] > 0
    sock = at[pieces["sock"].grid]
    top = sock[..., 2].max()
    opening = at[pieces["upper"].grid[-1]][:, 2]
    for name, low, high in (("upper", floor + 0.035, opening.min()), ("sock", opening.max(), top - 0.004)):
        wall = SimpleNamespace(points=at, triangles=shoe.cloth.triangles(name))
        wall.normals = toon_tailor.normals_of(wall.points, wall.triangles)
        some = (look.skin.points + gone)[left & (look.skin.points[:, 2] > low) & (look.skin.points[:, 2] < high)]
        out = off_the_skin(SimpleNamespace(skin=wall), some)
        assert len(some) > 100 and out.max() < 0, (name, len(some), out.max(), some[out.argmax()])
    # Over the shoe the sock lies on the leg, up to a share of the shin, and its edge is turned in to the skin.
    over = sock[:-1][sock[:-1, 0, 2] > at[pieces["upper"].grid][..., 2].max() + 0.004]
    off = off_the_skin(look, over.reshape(-1, 3))
    assert len(over) >= 3 and 0.0020 < off.min() and off.max() < 0.0060, (len(over), off.min(), off.max())
    foot, knee = look.joints["LeftFoot"][2], look.joints["LeftLeg"][2]
    assert 0.15 < (top - foot) / (knee - foot) < 0.25, "low, and as high as the person is tall"
    assert off_the_skin(look, sock[-1]).max() < 0.0005, "nobody looks into a tube"
    # Beside that edge the skin stays where it is.
    beside = left & (np.abs(look.skin.points[:, 2] - top - 0.008) < 0.008)
    assert beside.sum() > 20 and np.linalg.norm(gone[beside], axis=1).max() < 0.0005


# The low shoes that may stand in for an old one, where a file has cut the foot away; and all of them: a sneaker is cut round a whole foot.
CUT_AWAY = ("slipons", "loafers", "flats")
LOW = (*CUT_AWAY, "sneakers")


def off_the_skin(look, places):
    """How far places stand off the skin, along its normals: negative inside of it."""
    triangle, shares, place = toon_tailor.near(places, look.skin)
    normal = toon_tailor.unit((shares[:, :, None] * look.skin.normals[look.skin.triangles[triangle]]).sum(axis=1))
    return toon_tailor.dot(places - place, normal)


def first_met(start, way, corners):
    """How far the first triangle is that a line meets, and which; (inf, None) if it meets none."""
    one, two, off = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0], start - corners[:, 0]
    across = np.cross(way, two)
    size = (one * across).sum(axis=1)
    size = np.where(np.abs(size) < 1e-15, np.inf, size)
    a, b, far = (off * across).sum(axis=1) / size, np.cross(off, one) @ way / size, (np.cross(off, one) * two).sum(axis=1) / size
    far = np.where((a >= 0) & (b >= 0) & (a + b <= 1) & (far > 1e-6), far, np.inf)
    return far.min(), int(far.argmin()) if np.isfinite(far.min()) else None


def test_a_low_shoe_closes_on_the_foot():
    for kind in LOW:
        look, shoe = shod(kind)
        grid = shoe.cloth.pieces["upper"].grid
        rim = off_the_skin(look, shoe.cloth.at[grid[-1, :-1]])
        # The padded edge of a sneaker stands off the leg, by as much as told and no more.
        most = 0.0055 if kind != "sneakers" else toon_shoes.measures(kind, look.sex)["gap"] + 0.0060
        assert 0.0010 < rim.min() and rim.max() < most, (kind, "its opening lies on the foot all round", rim.min(), rim.max())
        lip = off_the_skin(look, shoe.cloth.at[shoe.cloth.pieces["lip"].grid[-2, :-1]])
        assert lip.max() < -0.0001, (kind, "and its lip goes in under the skin: there is no gap to look into", lip.max())
        share = toon_shoes.share_of(shoe.cut, shoe.cloth.at[grid[-1]])
        assert abs(share.max() - toon_shoes.measures(kind, look.sex)["open"][0]) < 0.06 and share.min() < 0.12, (kind, share.min(), share.max())


def test_the_edge_of_a_sneaker_goes_round_the_ankle_alike_on_both_sides():
    """It stands up before the leg, is low beside the ankle and goes up again behind the heel. By the place on the foot, that is nearer the inner side, one side of it would be a peak and the other a
    gap. And where it falls and rises there are threads enough to make it round."""
    for sex, kind in (("female", "sneakers"), ("male", "sneakers"), ("female", "dress_shoes")):
        look = SimpleNamespace(**{**vars(LOOK["toed"]), "sex": sex})
        _, m = toon_shoes.cut_shoe(look, dict(kind=kind))
        how, turn, high = toon_shoes.measures(kind, sex), np.degrees(m.ring.angle(m.line[:-1])), (m.collar[:-1, 2] - m.floor) / m.long
        order = np.argsort(turn)
        at = lambda angle: float(np.interp(angle, turn[order], high[order], period=360))
        assert max(abs(at(angle) - at(-angle)) for angle in range(10, 180, 10)) < 0.045, (kind, sex, [(angle, round(at(angle), 3), round(at(-angle), 3)) for angle in range(10, 180, 20)])
        for angle, word in ((0, "front"), (90, "sides"), (180, "behind")):
            assert abs(at(angle) - how[word]) < 0.040, (kind, sex, word, at(angle), how[word])
        beside_ = [((turn * side > 45) & (turn * side < 135)).sum() for side in (1, -1)]
        assert min(beside_) >= 5, (kind, sex, "threads beside the ankle", beside_)


def test_nothing_of_the_foot_is_under_a_thick_sole():
    """The bare foot stands on the floor. Whoever wears a sole goes up by what there is no room for: else the toes come out below it."""
    look = LOOK["toed"]
    foot = look.skin.points[(look.skin.points[:, 0] > 0) & (look.skin.points[:, 2] < look.skin.points[:, 2].min() + 0.05)]
    for sex, kind in (("female", "sneakers"), ("male", "sneakers"), ("male", "dress_shoes"), ("female", "dress_shoes")):
        worn_by = SimpleNamespace(**{**vars(look), "sex": sex, "shoes": SimpleNamespace(**{**vars(look.shoes), "points": look.shoes.points + (0, 0, foot[:, 2].min() - 0.001 - look.shoes.points[:, 2].min())})})
        shoe, m = toon_shoes.cut_shoe(worn_by, dict(kind=kind))
        lift = toon_shoes.measures(kind, sex)["lift"] * m.long
        stands_ = foot + toon_shoes.stood_up(m, foot, np.ones(len(foot)))
        assert abs(stands_[:, 2].min() - worn_by.shoes.points[:, 2].min() - lift) < 0.0005, (kind, sex, "as high as its sole is thick")
        # And over the sole everywhere, also where that is hollow or curves up in front.
        sole = SimpleNamespace(points=shoe.at, triangles=shoe.triangles("sole"))
        under = sole.points[np.unique(sole.triangles)][:, 2].min()
        assert foot[:, 2].min() - under > 0.7 * lift, (kind, sex, foot[:, 2].min() - under, lift)


def test_the_instep_of_a_laced_shoe_is_straight():
    """From the box of the toes to the opening the upper rises in one line. Before, it lay low on the toes and went up steeply at the leg."""
    for sex, kind in (("male", "sneakers"), ("male", "dress_shoes")):
        look = SimpleNamespace(**{**vars(LOOK["toed"]), "sex": sex})
        shoe, m = toon_shoes.cut_shoe(look, dict(kind=kind))
        grid = shoe.pieces["upper"].grid
        line = m.flat[grid[:, int(np.argmax(toon_shoes.share_of(m, m.flat[grid[0]])))]]
        share, high = toon_shoes.share_of(m, line), line[:, 2]
        middle = m.first + 0.45 * (share[0] - m.first)
        begins = m.first + 0.86 * (share[0] - m.first)
        at = lambda place: np.interp(place, share[::-1], high[::-1])
        straight = at(begins) + (at(m.first) - at(begins)) * (begins - middle) / (begins - m.first)
        assert at(middle) > straight - 0.0045, (kind, "no hollow", at(middle) - straight)


def passes_over_the_edge(m, start, way):
    """Does somebody who looks from `start` along `way` look out over the edge of the opening? A sneaker is high behind and low at the sides."""
    one, two, aside = m.collar[:-1], m.collar[1:], np.array([-way[1], way[0]])
    left, right = ((ends[:, :2] - start[:2]) @ aside for ends in (one, two))
    crosses = left * right < 0
    at = one[crosses] + (left[crosses] / (left[crosses] - right[crosses]))[:, None] * (two - one)[crosses]
    far = (at[:, :2] - start[:2]) @ way[:2] / (way[:2] @ way[:2])
    return bool(((start[2] + far * way[2] > at[:, 2] - 0.002) & (far > 0.002)).any())


def test_a_low_shoe_is_lined_behind():
    """A leg that leans forward leaves a gap at the heel. Whoever looks in there from in front, from the side or from above sees the inside of the shoe, and not through it: of
    a face only the outer side is drawn."""
    for kind in LOW:
        _, shoe = shod(kind)
        cloth, cut = shoe.cloth, shoe.cut
        rim = cloth.at[cloth.pieces["lip"].grid[2, :-1]]
        behind = rim[toon_shoes.share_of(cut, rim) < 0.10]
        middle = np.append(cut.along * (cut.heel + 0.35 * cut.long) + cut.aside * cut.middle, 0)
        through = behind + 0.004 * toon_tailor.unit((middle - behind) * (1, 1, 0)) - (0, 0, 0.001)
        corners = cloth.at[cloth.triangles()]
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        seen = 0
        for turn in np.radians((-80, -50, -20, 0, 20, 50, 80)):
            for down in np.radians((15, 30, 50, 70)):
                way = np.append(-np.cos(down) * (np.cos(turn) * cut.along + np.sin(turn) * cut.aside), -np.sin(down))
                for start in through:
                    far, face = first_met(start, way, corners)
                    if face is None and passes_over_the_edge(cut, start, way):
                        continue
                    assert face is not None and normal[face] @ way < 0, (kind, np.degrees((turn, down)), start - (0, 0, cut.floor))
                    seen += 1
        assert seen > 100, (kind, seen)
        # And it stays well inside the upper: two sheets as good as in one place would flicker.
        grid = cloth.pieces["lip"].grid
        strip = np.concatenate([(1 - share) * cloth.at[grid[-2, :-1]] + share * cloth.at[grid[-1, :-1]] for share in (0.25, 0.5, 0.75, 1.0)])
        over = off_the_skin(SimpleNamespace(skin=SimpleNamespace(points=cloth.at, triangles=cloth.triangles("upper"), normals=cloth.normals("upper"))), strip)
        assert over.max() < -0.0010, (kind, "lining and upper touch", over.max())


def test_a_low_shoe_opens_no_lower_than_the_skin_goes_down():
    # Some files have no skin under the old shoes: past the edge where it ends one would look into the new one.
    for kind in CUT_AWAY:
        look = person("female")
        ends = lambda points: 0.052 + 0.35 * np.maximum(points[:, 1] + 0.02, 0) + 0.012 * np.cos(40 * points[:, 1])
        some = (look.skin.points[:, 2] > ends(look.skin.points))[look.skin.triangles].all(axis=1)
        look.skin.triangles = look.skin.triangles[some]
        shoe, m = toon_shoes.cut_shoe(look, dict(kind=kind))
        low = shoe.at[shoe.pieces["lip"].grid[3, :-1]]
        # From the middle of the opening, level with the lip, there is skin before it.
        centre = np.append(m.along * (m.heel + 0.5 * (m.first + 0.025) * m.long) + m.aside * m.middle, 0)
        axes = toon_tailor.axes_of(toon_tailor.UP, np.append(m.along, 0))
        left = SimpleNamespace(points=look.skin.points, triangles=look.skin.triangles[(look.skin.points[look.skin.triangles][:, :, 0] > 0).all(axis=1)])
        seen = [np.isfinite(toon_tailor.rounds(left, centre, axes, [place[2]], np.array([np.arctan2((place - centre) @ axes[0], (place - centre) @ axes[1])]))[0, 0]) for place in low]
        assert np.mean(seen) > 0.95, (kind, np.mean(seen))


def test_the_heel_of_a_low_shoe_has_no_corner():
    for kind in LOW:
        _, m = toon_shoes.cut_shoe(LOOK[WORN[kind]], dict(kind=kind))
        ahead = toon_tailor.unit(np.diff(m.line, axis=0))
        turns = np.degrees(np.arccos(np.clip((ahead * np.roll(ahead, -1, axis=0)).sum(axis=1), -1, 1)))
        # `turns` are at the ends of the steps. A toe of a sneaker is blunt on purpose and turns faster than a heel, but has no corner either.
        share = (m.line[1:, :2] @ m.along - m.heel) / m.long
        assert turns[share < 0.4].max() < 18 and turns.max() < 30, (kind, turns[share < 0.4].max(), turns.max())


def test_the_foot_fills_a_low_shoe_at_its_opening_and_does_not_come_through():
    for kind in LOW:
        look, shoe = shod(kind)
        skin, m = look.skin, shoe.cut
        step = toon_tailor.tucked(toon_shoes.covered_foot(shoe), skin, 0.012, -0.02, more=0.0)
        moved = np.linalg.norm(step, axis=1)
        mine = (skin.points[:, 0] > 0) & (skin.points[:, 2] < m.floor + 0.20)
        ring = SimpleNamespace(points=shoe.cloth.at, triangles=shoe.cloth.triangles("upper"))
        normals = toon_tailor.normals_of(ring.points, ring.triangles)
        triangle, shares, place = toon_tailor.near(skin.points, ring)
        out = toon_tailor.unit((shares[:, :, None] * normals[ring.triangles[triangle]]).sum(axis=1))
        deep = toon_shoes.from_opening(m, place[:, None])[:, 0]
        # Beside the leg, over the opening, nothing goes in; right under it the skin stays as it is, or one would look into a hole.
        # (What lies more than a finger's breadth inside a padded shoe is not at its opening, though that may be the nearest place of it.)
        off = toon_tailor.dot(skin.points - place, out)
        over = mine & (off < 0.002) & (off > -0.012) & (deep < 0.001)
        assert over.sum() > 5 and moved[over].max() < 0.0010, (kind, int(over.sum()), moved[over].max())
        # And farther down, over the sole, none of it is out of the shoe.
        under = mine & (deep > 0.016) & (place[:, 2] > m.floor + m.high + 0.006)
        after = toon_tailor.dot(skin.points + step - place, out)
        assert under.sum() > 20 and after[under].max() < -0.0010, (kind, int(under.sum()), after[under].max())


def test_a_low_shoe_is_painted_where_its_parts_are():
    def share(kind, colour, piece):
        """How much of a piece has nearly that colour, on its outer and its inner half (seen from above, by the place aside)."""
        shoe = MADE[kind] if kind in MADE else shod(kind)[1]
        part = shoe.sheet.part(piece)
        places, there = toon_tailor.spread(shoe.sheet, shoe.cut.flat, 1)
        here, off = there[part.box], places[part.box][..., :2] @ shoe.cut.aside - shoe.cut.middle
        # The shade of the shoe darkens it: compared by the hue alone.
        got = shoe.sheet.colour[part.box]
        got, want = got / np.maximum(got.max(axis=-1, keepdims=True), 1e-6), np.array(PLAIN[colour]) / max(PLAIN[colour])
        like = np.abs(got - want).max(axis=-1) < 0.12
        return [(like & here & side).sum() / (here & side).sum() for side in (off > 0, off < 0)]

    assert all(0.02 < part < 0.20 for part in share("slipons", "gore", "upper")), ("an elastic at both sides", share("slipons", "gore", "upper"))
    assert all(part > 0.55 for part in share("loafers", "shoe", "upper")) and all(part > 0.95 for part in share("loafers", "inside", "lip"))
    assert all(0.03 < part < 0.30 for part in share("flats", "bow", "upper")), ("a band round the opening", share("flats", "bow", "upper"))


def test_the_bow_of_a_flat_is_seen_from_above():
    look, shoe = shod("flats")
    for name in ("loop one", "loop two", "knot"):
        triangles = shoe.cloth.triangles(name)
        at = shoe.cloth.at[triangles]
        assert np.cross(at[:, 1] - at[:, 0], at[:, 2] - at[:, 0])[:, 2].sum() > 0, name
        upper = SimpleNamespace(points=shoe.cloth.at, triangles=shoe.cloth.triangles("upper"))
        place = toon_tailor.near(at.reshape(-1, 3), upper)[2]
        assert np.linalg.norm(at.reshape(-1, 3) - place, axis=1).max() < 0.0070, (name, "it lies on the shoe")


def shoe_cut(look, kind="flipflops"):
    return toon_shoes.bare_foot(look, toon_shoes.SHOES[kind])[1]


def test_a_flip_flop_has_a_sole_of_its_own():
    """Under a foot that stands nearly on the floor it is as thick as told, and whoever wears it stands that much higher."""
    look, told = LOOK["toed"], toon_shoes.SHOES["flipflops"]["lift"]
    low = look.skin.points[:, 2].min()
    for room in (0.004, 0.006):
        near = SimpleNamespace(**{**vars(look), "shoes": SimpleNamespace(**{**vars(look.shoes), "points": look.shoes.points + (0, 0, low - room - look.shoes.points[:, 2].min())})})
        shoe, m = toon_shoes.cut_shoe(near, dict(kind="flipflops"))
        thick, long = low - shoe.at[shoe.pieces["sole"].grid][..., 2].min(), np.ptp(m.line[:, :2] @ m.along)
        assert abs(thick - told * long) < 0.0006 and abs(m.up - (thick - room)) < 0.0006, (room, thick, told * long, m.up)
        some = np.array([[0.1, 0.0, 1.2], [0.12, -0.1, 0.02]])
        for share in (0.0, 1.0):
            assert np.allclose(toon_shoes.stood_up(m, some, np.full(2, share)), (0, 0, m.up)), "the foot goes up as the rest does"
    # A slide has one too, a finger thick: cut into the room there was it was as thin as paper.
    slide = shoe_cut(near, "slides")
    assert 0.8 * toon_shoes.SHOES["slides"]["lift"] * slide.long < slide.high - toon_shoes.SHOES["slides"]["soft"] and slide.up > 0.006, (slide.high, slide.up)


def test_a_flip_flop_hangs_between_the_first_two_toes():
    look = LOOK["toed"]
    shoe, m = toon_shoes.cut_shoe(look, dict(kind="flipflops"))
    assert 0.126 < m.post[0] < 0.137 and -0.182 < m.post[1] < -0.140, ("not between the second and the third, that stand farther apart", m.post)
    grid = {name: shoe.pieces[name].grid for name in ("strap one", "strap two", "post", "sole")}
    for name, side in (("strap one", -1), ("strap two", 1)):
        at = shoe.at[grid[name]]
        start, end = at[:, 0].mean(axis=0), at[:, -1].mean(axis=0)
        assert np.linalg.norm((start - m.post)[:2]) < 0.008 and end[2] < m.floor + m.high, (name, "from the post into the sole")
        assert ((end - m.post)[:2] @ m.aside) * side > 0.015 and (end - m.post)[:2] @ m.along < -0.06, (name, "to its own side, and back")
        # Behind the ball it lies along the flank of the foot and not over the instep, and goes into the sole beside it.
        line, (steps, crest, _), top = at.mean(axis=0), toon_shoes.ridge_of(m), m.floor + m.high
        share = toon_shoes.share_of(m, line)
        flank = share < 0.60
        over = (line[flank, 2] - top) / (np.interp(share[flank], steps, crest) - top)
        assert flank.sum() > 5 and over.max() < 0.75 and share[-1] < 0.42, (name, "along the flank", over.max(), share[-1])
        beside = toon_shoes.beside_foot(m, share[-1], side, 0.025)
        assert (end - beside)[:2] @ m.aside * side > -0.003, (name, "beside the foot, not in under it")
        above = at[at[..., 2] > m.floor + m.high + 0.004]
        off = toed_foot(above)
        assert off.min() > -0.0008 and np.median(off) < 0.0060, (name, "on the foot, not in it", off.min(), np.median(off))
    # The foot stands on the sole, all of it, and nothing of the foot is taken away.
    foot = look.skin.points[look.skin.points[:, 2] < 0.02]
    share, wide = toon_shoes.share_of(m, foot), lambda places: np.ptp(places[..., :2] @ m.aside)
    assert -0.01 < share.min() and share.max() < 1.0 and wide(shoe.at[grid["sole"]]) > wide(foot)
    assert toon_shoes.covered_foot(SimpleNamespace(cloth=shoe, cut=m)) == []
    # The first gap also where the second one begins as far in front and is wider and deeper.
    level = SimpleNamespace(**dict(zip(("points", "triangles"), surface(lambda points: toed_foot(points, LEVEL_TOES), (0.07, -0.22, -0.02), (0.21, 0.08, 0.26), 0.006))))
    level.normals = toon_tailor.normals_of(level.points, level.triangles)
    _, m = toon_shoes.bare_foot(SimpleNamespace(**{**vars(look), "skin": level}), toon_shoes.SHOES["flipflops"])
    share, aside, _ = toon_shoes.between_toes(m)
    place = m.along * (m.heel + share * m.long) + m.aside * aside
    assert 0.124 < place[0] < 0.137, ("not the wider gap behind it", place)
    # Who comes in a shoe as thick as half of its sole stands in it as in that one.
    assert not hasattr(shoe_cut(look), "up")
    # A foot without toes, as the made-up one is, still gets a post: in front, a third of the way from its inner side.
    _, m = toon_shoes.bare_foot(LOOK["female"], toon_shoes.SHOES["flipflops"])
    share, aside, _ = toon_shoes.between_toes(m)
    foot = m.points[:, :2] @ m.aside
    assert 0.2 < (aside - foot.min()) / np.ptp(foot) < 0.5 and 0.75 < share < 0.98, (share, (aside - foot.min()) / np.ptp(foot))


def like(shoe, piece, colour, where=None):
    """How much of a piece (of that part of it, told by the places) has the hue of a colour: the shade of the shoe makes it darker."""
    part = shoe.sheet.part(piece)
    places, there = toon_tailor.spread(shoe.sheet, shoe.cut.flat, 1)
    here, got = there[part.box], shoe.sheet.colour[part.box]
    here = here & where(places[part.box]) if where else here
    want = np.array(colour, float)
    away = np.abs(got / np.maximum(got.max(axis=-1, keepdims=True), 1e-6) - want / want.max()).max(axis=-1)
    return float((away < 0.12)[here].mean())


def test_the_strap_of_a_slide_lies_tight_over_the_ball():
    look, shoe = shod("slides")
    cloth, m = shoe.cloth, shoe.cut
    at, floor = m.flat[cloth.pieces["strap"].grid], m.floor
    # Off the skin all over, and never far: it goes straight over the hollows beside the tendons and down to the sole.
    off = toed_foot(at[2:-2].reshape(-1, 3))
    assert 0.0040 < off.min() and np.median(off) < 0.0110, (off.min(), np.median(off))
    # Its ends are inside the rim of the sole and deep enough in it not to be seen; no part of it stands out over the rim.
    line, way = m.line[:-1, :2], np.diff(m.line[:, :2], axis=0)
    out, gone = np.stack([way[:, 1], -way[:, 0]], axis=1) / np.linalg.norm(way, axis=1, keepdims=True), at.reshape(-1, 1, 3)[..., :2] - line
    beside = np.linalg.norm(gone - np.clip((gone * way).sum(axis=-1) / (way * way).sum(axis=-1), 0, 1)[..., None] * way, axis=-1).argmin(axis=1)
    past = (gone * out).sum(axis=-1)[np.arange(len(gone)), beside]
    assert past.max() < 0.0025 and past.reshape(at.shape[:2])[:, [0, -1]].min() > -0.0070, ("over the rim", past.max())
    assert at[:, [0, -1], 2].max() < floor + m.high - 0.002 and at[..., 2].min() > floor + 0.003, "into the sole, not through it"
    # Broad, broader at its ends than on top; it lies over the ball right behind the toes, and the instep is free.
    share = toon_shoes.share_of(m, at)
    top = at[..., 2].argmax(axis=1)
    front, back = share[1, top[1]], share[-2, top[-2]]
    ends = share[1, [0, -1]] - share[-2, [0, -1]]
    assert 0.15 < front - back < 0.22 and ends.min() > front - back and 0.72 < front < 0.80 and share.max() < 0.83, (front, back, ends)
    steps, crest, bend = toon_shoes.ridge_of(m)
    assert back > bend + 0.08 and at[..., 2].max() < np.interp(back, steps, crest) + 0.012, (bend, back, "it does not climb the instep")
    # One sees its outer side.
    faces = m.flat[cloth.triangles("strap")]
    normal = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    above = faces[..., 2].mean(axis=1) > floor + 0.75 * (at[..., 2].max() - floor)
    assert above.sum() > 40 and (normal[above][:, 2] > 0).mean() > 0.8, (above.sum(), (normal[above][:, 2] > 0).mean())
    # The rim of the sole in the colour of the strap, the footbed and the tread in their own.
    high = lambda low, up: lambda places: (places[..., 2] > floor + low * m.high) & (places[..., 2] < floor + up * m.high)
    inner = lambda places: (places[..., 2] > floor + m.high - 0.0012) & (toon_shoes.from_edge(m, places) > 0.006)
    # (Since 2026-12-31 the strap has a thread along its edges, a second layer of cloth lies over its middle, and a layer in the colour of the footbed goes round the side of the sole.)
    assert like(shoe, "strap", PLAIN["strap"]) > 0.88 and like(shoe, "sole", PLAIN["strap"], high(0.66, 0.85)) > 0.9 and like(shoe, "sole", PLAIN["insole"], high(0.46, 0.58)) > 0.9
    second = m.flat[cloth.pieces["band"].grid]
    under = SimpleNamespace(points=m.flat, triangles=cloth.triangles("strap"))
    under.normals = toon_tailor.normals_of(under.points, under.triangles)
    over = off_the_skin(SimpleNamespace(skin=under), second[2:-2, 1:-1].reshape(-1, 3))
    assert over.min() > 0.0008, ("over the strap and not in it", np.round(1000 * over.reshape(len(second) - 4, -1), 1))
    assert like(shoe, "sole", PLAIN["insole"], inner) > 0.95 and like(shoe, "sole", PLAIN["shoe"], high(0.02, 0.15)) > 0.9


def whole(sex):
    """The feet and shins of somebody whole (`toon_whole`). They bring no old shoes: what a shoe takes for them is the foot itself."""
    one, faces = toon_whole.whole_one(sex), toon_whole.base_mesh().triangles
    low = one.points[:, 2] < one.points[:, 2].min() + 0.32
    used, number = np.unique(faces[low[faces].all(axis=1)], return_inverse=True)
    skin = SimpleNamespace(points=one.points[used], triangles=number.reshape(-1, 3), weights=one.weights[used])
    skin.normals = toon_tailor.normals_of(skin.points, skin.triangles)
    return SimpleNamespace(name="whole", sex=sex, bones=one.bones, joints=dict(zip(one.bones, one.joints)), skin=skin, shoes=skin, bottom=None, turns={})


def test_the_strap_of_a_slide_is_a_tight_band_on_a_foot_with_hollows():
    for sex in ("female", "male"):
        cloth, m = toon_shoes.cut_shoe(whole(sex), dict(kind="slides"))
        at = m.flat[cloth.pieces["strap"].grid]
        # A cut that leans back meets the shin above the foot: the strap must not run up there.
        steps, high, bend = toon_shoes.ridge_of(m)
        assert at[..., 2].max() < np.interp(bend, steps, high) + 0.012, (sex, "it does not climb the leg")
        # Beside the tendons and before the ankle a foot goes in; a band that is drawn tight lies straight over that.
        for row in at:
            middle = (row[0] + row[-1]) / 2
            for one, place, two in zip(row[:-8], row[4:-4], row[8:]):
                chord = one + (place - one) @ (two - one) / ((two - one) @ (two - one)) * (two - one)
                assert (chord - place) @ toon_tailor.unit(place - middle) < 0.0015, (sex, "it goes in there")


def test_of_a_sandal_one_strap_lies_over_the_other():
    deep = {}
    for kind in ("slides", "sandals"):
        _, shoe = shod(kind)
        part, uv = shoe.sheet.part("strap"), shoe.cloth.pieces["strap"].uv
        column = np.abs(part.u - uv[len(uv) // 2, uv.shape[1] // 2, 0]) < 0.002
        within = (part.v > uv[3, 0, 1] + 0.006) & (part.v < uv[-4, 0, 1] - 0.006)
        deep[kind] = np.ptp(shoe.sheet.bump[part.box][column & within])
    assert deep["sandals"] > 0.0009 and deep["slides"] < 0.0002, deep


def test_slides_and_sneakers_are_cut_round_the_foot_alone():
    # The old shoes were made for another pair, or for nobody: they say where the floor is and no more.
    look = whole("male")
    size = lambda kind: (lambda m: (m.long, np.ptp(m.line[:, 0])))(toon_shoes.cut_shoe(look, dict(kind=kind))[1])
    own = {kind: size(kind) for kind in ("slides", "sneakers")}
    ankle = look.joints["LeftFoot"] * (1, 1, 0)
    side = np.where(look.shoes.points[:, :1] > 0, 1, -1) * (1, 0, 0) + (0, 1, 1)
    look.shoes = SimpleNamespace(points=(look.shoes.points - ankle * side) * (1.25, 1.15, 1) + ankle * side, triangles=look.shoes.triangles, weights=look.shoes.weights)
    for kind, was in own.items():
        assert np.allclose(size(kind), was, atol=1e-6), (kind, size(kind), was)


def test_who_wears_heels_stands_on_ball_and_heel():
    for look in (LOOK["toed"], whole("female")):
        cloth, m = toon_shoes.cut_shoe(look, dict(kind="heels"))
        how, used = toon_shoes.SHOES["heels"], np.unique(cloth.triangles())
        step = toon_shoes.stood_up(m, cloth.at, np.ones(len(cloth.at)))
        at, share = cloth.at + step, toon_shoes.share_of(m, m.flat)
        assert np.isfinite(at[used]).all() and abs(at[used, 2].min() - m.floor) < 0.0005, "it stands on the floor"
        pin, sole = cloth.pieces["heel"].grid, cloth.pieces["sole"].grid
        assert np.abs(at[pin[:2], 2] - m.floor).max() < 0.0005 and np.ptp(at[pin[1], 1]) < 0.016, "with a small tip"
        # (The first three rows of the sole close it from below, a middle and two rounds; its edge begins with the next.)
        tread = sole[3:5]
        ball = tread[0][(share[tread[0]] > 0.60) & (share[tread[0]] < 0.80)]
        assert at[ball, 2].min() - m.floor < 0.0030, "and under the ball of the foot"
        # The heel is as high as told; the top of its pin is in the sole, all round.
        end = np.unique(tread)[share[np.unique(tread)].argmin()]
        assert 0.90 * how["heel"] * m.long < at[end, 2] - m.floor < 1.06 * how["heel"] * m.long, (at[end, 2] - m.floor, how["heel"] * m.long)
        within = m.flat[pin[-1], 2] - m.floor
        assert 0 < within.min() and within.max() < m.high, "the pin is fixed in the sole"
        # The toes stay level, the heel turns as one piece: what was a length is one still.
        toes = used[share[used] > how["bend"][0] + how["bend"][1] / 2 + 0.01]
        assert np.abs(step[toes] - step[toes[0]]).max() < 1e-9 and abs(step[toes[0], 2]) < 1e-9
        behind = used[share[used] < how["seat"] - 0.01]
        lengths = lambda points: np.linalg.norm(points[behind[1:]] - points[behind[:-1]], axis=1)
        assert np.allclose(lengths(at), lengths(cloth.at), atol=1e-6)
        # It is steepest in the arch and a good deal flatter under the heel: so the ankle stands higher than on a straight ramp.
        line = np.append(m.along, 0) * (m.heel + np.linspace(0.02, how["bend"][0], 60) * m.long)[:, None] + (0, 0, m.floor)
        rises = np.diff(m.stands(line), axis=0)
        steep = np.degrees(np.arctan2(-rises[:, 2], rises @ np.append(m.along, 0)))
        assert steep.max() > steep[:5].mean() + 12 and steep.max() < 72, (steep.max(), steep[:5].mean())
        # The ankle goes straight up, and with it all of the body: whatever is not of the foot.
        ankle, head = look.joints["LeftFoot"], np.array([[0.01, 0.0, 1.5], [-0.30, 0.1, 1.0]])
        assert np.allclose(toon_shoes.stood_up(m, ankle[None], np.ones(1)), [[0, 0, m.up]], atol=1e-9) and np.allclose(toon_shoes.stood_up(m, head, np.zeros(2)), [[0, 0, m.up]] * 2)
        assert 0.3 * how["heel"] * m.long < m.up < how["heel"] * m.long
        # The other foot is the mirror of this one.
        other = toon_shoes.stood_up(m, cloth.at * (-1, 1, 1), np.ones(len(cloth.at)))
        assert np.allclose(other[used], step[used] * (-1, 1, 1))


def test_a_pump_ends_in_a_point_round_all_the_toes():
    turn = np.linspace(0, 2 * np.pi, 241)
    foot = np.stack([0.04 * np.sin(turn) + 0.1, -0.04 * np.cos(turn) - 0.07 * np.sign(np.cos(turn)), np.zeros(241)], axis=1)
    along = np.array([0.0, -1.0])
    for line in (foot[::-1], foot):
        # From the heel round, by one side or the other.
        line = np.roll(line[:-1], -int(line[:-1, 1].argmax()), axis=0)
        made = toon_shoes.pointed(np.concatenate([line, line[:1]]), along, 0.08)
        assert np.allclose(made[0], made[-1]) and 0.225 < np.ptp(made[:, 1]) < 0.240, np.ptp(made[:, 1])
        way = np.diff(made[:, :2], axis=0)
        # Which side of each of its steps a place lies on: of something that turns one way all round, what is in it lies on the same side of all of them.
        beside = lambda x, y: (way[:, 0] * (y - made[:-1, 1]) - way[:, 1] * (x - made[:-1, 0])) / np.linalg.norm(way, axis=1)
        side = np.sign(np.median(beside(0.1, 0.0)))
        assert min((side * beside(x, y)).min() for x, y in foot[:, :2]) > -0.0010, "all of the foot is in it, and it turns one way"
        wide = lambda back: np.ptp(made[np.abs(made[:, 1] - made[:, 1].min() - back) < 0.004][:, 0])
        assert wide(0.012) < 0.042 and wide(0.060) > 0.065, (wide(0.012), wide(0.060))


def test_the_opening_of_a_pump_ends_before_the_toes():
    """Also on a foot whose toes are as thick as what is behind them, and round under their tips: where the opening ends in front is a place on the foot, and not a height."""
    for thick in (0.0, 0.018):
        look = whole("female")
        points, foot, toe = look.skin.points, look.joints["LeftFoot"], look.joints["LeftToeBase"]
        along = toon_tailor.unit((toe - foot)[:2])
        far = points[:, :2] * np.where(points[:, :1] < 0, (-1, 1), 1) @ along
        share, high = (far - far[points[:, 2] < points[:, 2].min() + 0.03].min()) / np.ptp(far[points[:, 2] < points[:, 2].min() + 0.03]), points[:, 2] - points[:, 2].min()
        toes = toon_tailor.eased((share - 0.62) / 0.10)
        # The big toe stands higher than the foot does behind it, and under all of them there is a hollow, from the ball on.
        big = toon_tailor.eased((foot[0] + 0.004 - np.abs(points[:, 0])) / 0.008)
        points[:, 2] += thick * toes * big * (high > 0.014) * (high < 0.07) + 0.9 * thick * toon_tailor.eased((share - 0.60) / 0.04) * (high <= 0.014)
        look.skin.normals = toon_tailor.normals_of(points, look.skin.triangles)
        _, m = toon_shoes.cut_shoe(look, dict(kind="heels"))
        at = toon_shoes.share_of(m, m.collar[:-1])
        front = m.collar[:-1][at > m.first - 0.02]
        assert m.first - 0.03 < at.max() < m.first + 0.045, (thick, "where told", at.max(), m.first)
        assert np.ptp(front @ np.append(m.aside, 0)) > 0.030, (thick, "straight across, not round one toe", np.ptp(front @ np.append(m.aside, 0)))


def test_the_heel_of_a_laced_shoe_ends_upright():
    """Behind the arch the sole stands on the floor as the block of a heel, and right before it is off it: spread over a finger's width that was a wave."""
    look = SimpleNamespace(**{**vars(LOOK["toed"]), "sex": "male"})
    cloth, m = toon_shoes.cut_shoe(look, dict(kind="dress_shoes"))
    side = cloth.pieces["sole"].grid[2]
    share, high = toon_shoes.share_of(m, m.flat[side]), (cloth.at[side, 2] - m.flat[side, 2])
    at, _, up = toon_shoes.SHOES["dress_shoes"]["arch"]
    assert high[(share > 0.05) & (share < at + 0.003)].max() < 0.0010 and high[(share > at + 0.012) & (share < 0.42)].min() > 0.8 * up, high


def test_no_toe_comes_out_beside_a_pump():
    """The point of a high heel is narrower than the foot. Whatever stands out of the wall in front goes in under it, also right beside the edge of the opening; only what comes out of the opening stays."""
    look = LOOK["toed"]
    shoe = toon_shoes.shod(look, dict(kind="heels", colours=dict(shoe=PLAIN["shoe"])))
    m, grid = shoe.cut, shoe.cloth.pieces["upper"].grid
    front = (toon_shoes.share_of(m, shoe.cloth.at) > 0.5)[shoe.cloth.triangles("upper")].all(axis=1)
    wall = SimpleNamespace(skin=SimpleNamespace(points=shoe.cloth.at, triangles=shoe.cloth.triangles("upper")[front], normals=shoe.cloth.normals("upper")))
    # What a wide foot has there: places a little out of the wall, near the edge and away from it, and a toe that stands far out.
    rows = grid[2:-1]
    places = shoe.cloth.at[rows[(toon_shoes.share_of(m, shoe.cloth.at[rows]) > 0.62)]]
    away = toon_shoes.from_opening(m, places[:, None])[:, 0]
    places = places[(away > 0.0008) & ~toon_shoes.over_opening(m, places)]
    triangle, shares, at = toon_tailor.near(places, wall.skin)
    out = toon_tailor.unit((shares[:, :, None] * wall.skin.normals[wall.skin.triangles[triangle]]).sum(axis=1))
    for far in (0.002, 0.011):
        stand = places + far * out
        stand = stand[~toon_shoes.over_opening(m, stand)]
        moved = stand + toon_shoes.toes_in(shoe, stand)
        assert off_the_skin(wall, moved).max() < 0.0005, (far, "nothing is left outside", off_the_skin(wall, moved).max())
    # Inside of the opening the foot rises from under the edge, and the sole of it stays over that of the shoe.
    edge = m.collar[:-1][toon_shoes.share_of(m, m.collar[:-1]) > 0.62]
    inwards = toon_tailor.unit((m.collar[:-1].mean(axis=0) - edge) * (1, 1, 0))
    for far in (0.0010, 0.0030):
        stand = edge + far * inwards + (0, 0, 0.006)
        stand = stand[toon_shoes.over_opening(m, stand)]
        moved = stand + toon_shoes.toes_in(shoe, stand)
        assert len(stand) > 4 and (moved[:, 2] < toon_shoes.on_opening(m, stand)[:, 2] + 1.4 * far).all(), (far, "it bulges over the edge")
    ball = m.line[:-1].mean(axis=0) * (1, 1, 0) + (0, 0, m.floor - 0.001) + 0.20 * m.long * np.append(m.along, 0)
    assert (ball + toon_shoes.toes_in(shoe, ball[None])[0])[2] > m.floor + 0.5 * m.high, "a toe that is pressed down does not come out below"
    # In the middle of the opening, over the foot, nothing moves.
    middle = m.collar[:-1].mean(axis=0) + np.array([(0, 0, 0.004), (0.004, 0, 0.01)])
    assert toon_shoes.over_opening(m, middle).all() and np.abs(toon_shoes.toes_in(shoe, middle)).max() == 0


def test_dark_leather_is_painted_darker_than_told():
    """The top of a shoe looks up into the lights: black leather painted as told comes out grey. White stays nearly as it is.
    (Those that go with a suit are painted paler than told since 2026-12-31: so near to black one saw neither cap nor seam nor heel of them, only a lump.)"""
    for kind, sex, (least, most) in (("dress_shoes", "male", (1.0, 1.8)), ("sneakers", "male", (0.60, 0.80))):
        look = SimpleNamespace(**{**vars(LOOK["toed"]), "sex": sex})
        top = {}
        for word, colour in (("dark", (34, 28, 26)), ("white", (240, 238, 232))):
            told = {name: colour for name in toon_shoes.KINDS[kind].colours}
            shoe = toon_shoes.shod(look, dict(kind=kind, colours=told))
            part = shoe.sheet.part("upper")
            top[word] = np.percentile(shoe.sheet.colour[part.box].max(axis=-1), 90) * 255 / colour[0]
        assert least < top["dark"] < most and 0.86 < top["white"] < 1.02, (kind, top)
    assert np.allclose(toon_shoes.toned(np.float32((0.2, 0.3, 0.4)), (1.0, 1.0)), (0.2, 0.3, 0.4)), "whoever says nothing of it gets the colour told"


def test_black_leather_does_not_shine_grey():
    """What is cut round the foot alone has no shine at all: from as flat as one looks along the top of a shoe, a little of it is the colour of the sky."""
    for kind in ("dress_shoes", "heels", "sandals", "slides", "flipflops", "sneakers"):
        assert toon_shoes.KINDS[kind].shine == 0, kind


def test_a_dress_shoe_has_a_heel_and_a_sock():
    for sex in ("female", "male"):
        look = whole(sex)
        shoe = toon_shoes.shod(look, dict(kind="dress_shoes", colours=dict(shoe=(200, 40, 40))))
        cloth, m = shoe.cloth, shoe.cut
        sole = toon_tailor.samples(SimpleNamespace(points=cloth.at, triangles=cloth.triangles("sole")), 5)
        share, high = toon_shoes.share_of(m, sole), sole[:, 2] - m.floor
        lowest = lambda one, two: high[(share > one) & (share < two)].min()
        assert max(lowest(0.05, 0.10), lowest(0.10, 0.18), lowest(0.60, 0.68)) < 0.0010, (sex, "heel and ball are on the floor")
        assert lowest(0.44, 0.52) > 0.0025, (sex, "between them the sole stands off", lowest(0.44, 0.52))
        rim, sock = cloth.at[cloth.pieces["upper"].grid[-1]], cloth.at[cloth.pieces["sock"].grid[:-1, :-1]]
        assert sock[-1, :, 2].min() > rim[:, 2].max() + 0.020, (sex, "a sock comes up out of it")
        # It begins a centimetre under the edge all round, that is higher before the leg than beside it, and just under the edge it is out of the skin.
        round_ = lambda places: np.arctan2(*((places - look.joints["LeftFoot"])[:, :2] @ np.stack([m.aside, m.along], axis=1)).T)
        order = np.argsort(round_(rim))
        under = np.interp(round_(sock[0]), round_(rim)[order], rim[order, 2], period=2 * np.pi) - sock[0, :, 2]
        assert 0.006 < under.min() and under.max() < 0.014, (sex, under.min(), under.max())
        off = off_the_skin(look, sock[1:].reshape(-1, 3))
        assert 0.0010 < off.min() and off.max() < 0.0060, (sex, off.min(), off.max())
        # An outfit names one colour: the others are darker ones of it.
        assert like(shoe, "sole", (200, 40, 40)) > 0.9 and shoe.sheet.colour[shoe.sheet.part("sole").box].mean() < 0.8 * shoe.sheet.colour[shoe.sheet.part("upper").box].mean()


def test_all_of_somebody_goes_up_on_heels():
    look = whole("female")
    points, count = look.skin.points, len(look.skin.points)
    for kind, much in (("heels", True), ("cross_straps", False), ("slides", True), ("flipflops", True), ("sneakers", True)):
        shoe = SimpleNamespace(**dict(zip(("cloth", "cut"), toon_shoes.cut_shoe(look, dict(kind=kind)))))
        body, hair, shoes = (SimpleNamespace(name=name) for name in ("Body", "Hair", "Footwear"))
        at, moved, joints = {"Body": points, "Hair": np.array([[0.0, 0.0, 1.5], [0.1, 0.1, 1.6]]), "Footwear": points[points[:, 2] < points[:, 2].min() + 0.05]}, {}, {}
        feet = look.skin.weights[:, [bone.startswith(("LeftFoot", "LeftToe")) for bone in look.bones]].sum(axis=1)
        bones = [SimpleNamespace(name=name, parent=None if name == "Hips" else look) for name in look.joints]
        scene = SimpleNamespace(meshes=[body, hair, shoes], points=lambda obj: at[obj.name], move=lambda obj, step: moved.update({obj.name: step}), joints=lambda: look.joints, say=print,
                                share=lambda obj, bone: (feet if bone == "LeftFoot" else 0 * feet) if obj is body else np.zeros(len(at[obj.name])), move_joints=joints.update,
                                rig=SimpleNamespace(data=SimpleNamespace(bones=bones)))
        toon_shoes.raised(scene, shoe)
        if not much:
            assert not moved and not joints, "a flat shoe lifts nobody"
            continue
        up = np.array([0, 0, shoe.cut.up])
        if kind != "heels":
            assert 0.010 < up[2] < 0.025 and all(np.allclose(step, up) for step in moved.values()) and all(np.allclose(joints[name], look.joints[name] + up) for name in joints), up
            continue
        # The toes in it went straight under its wall, and nothing else: whatever they do in the clips, they do together.
        full = points + 0.0025 * look.skin.normals
        within = toon_shoes.toes_in(shoe, full)
        wall = SimpleNamespace(points=shoe.cloth.at, triangles=shoe.cloth.triangles("upper"))
        wall.normals = toon_tailor.normals_of(wall.points, wall.triangles)
        front = (points[:, 0] > 0) & (points[:, 2] < shoe.cut.floor + 0.09) & (toon_shoes.share_of(shoe.cut, points) > shoe.cut.first + 0.04)
        before, after = (off_the_skin(SimpleNamespace(skin=wall), places[front]) for places in (full, full + within))
        assert (before > 0.0005).sum() > 10 and after.max() < 0.0003, ("the toes are in the shoe", (before > 0.0005).sum(), after.max())
        assert not within[(points[:, 2] > shoe.cut.floor + 0.12) | (toon_shoes.share_of(shoe.cut, points) < 0.5)].any()
        assert np.allclose(moved["Hair"], up) and np.allclose(moved["Body"][feet == 0], up) and len(moved["Body"]) == count
        assert np.allclose(joints["Hips"], look.joints["Hips"] + up) and set(joints) == {"Hips", "LeftToeBase", "RightToeBase"}
        toe = look.joints["LeftToeBase"]
        assert np.allclose(joints["LeftToeBase"], toe + toon_shoes.stood_up(shoe.cut, toe[None], np.ones(1))[0]) and joints["LeftToeBase"][2] < toe[2] + 0.6 * up[2], "the toes stay down"
        assert abs((at["Footwear"] + moved["Footwear"])[:, 2].min() - at["Footwear"][:, 2].min()) < 0.004, "and the shoes on the floor"


def test_laces_stand_out_from_the_shoe():
    """Laces and the tab at the heel told nearly in the colour of the shoe are painted as its rubber is, or at least paler or darker."""
    far = lambda one, two: float(np.linalg.norm(one - two))
    for shoe, detail, sole in (((120, 78, 50), (140, 94, 62), (230, 222, 206)), ((40, 40, 46), (40, 40, 46), (60, 60, 66)), ((250, 250, 250), (250, 250, 250), (250, 250, 250))):
        inks = toon_shoes.inks(dict(kind="sneakers", colours=dict(shoe=shoe, detail=detail, sole=sole)), "male")
        assert min(far(inks["lace"], inks["shoe"]), far(inks["tab"], inks["shoe"])) > toon_shoes.APART, (shoe, inks)


def test_the_laces_of_a_sneaker_cross_on_its_upper():
    for sex in ("female", "male"):
        look = SimpleNamespace(**{**vars(LOOK["toed"]), "sex": sex})
        shoe = toon_shoes.shod(look, dict(kind="sneakers", colours={word: PLAIN[word] for word in ("shoe", "detail", "sole")}))
        cloth, m = shoe.cloth, shoe.cut
        upper = SimpleNamespace(skin=SimpleNamespace(points=cloth.at, triangles=cloth.triangles("upper"), normals=cloth.normals("upper")))
        names = sorted(name for name in cloth.pieces if name.startswith("lace "))
        count = toon_shoes.measures("sneakers", sex)["laces"]
        assert count >= 5 and len(names) == 2 * count - 1, "one straight across in front, and two that cross at each step up"
        crossed = 0
        for name in names:
            grid = cloth.pieces[name].grid
            over = off_the_skin(upper, cloth.at[grid[1:-1, 1:-1]].reshape(-1, 3))
            assert 0.0010 < over.min() and over.max() < 0.0060, (name, over.min(), over.max())
            assert off_the_skin(upper, cloth.at[grid[:, [0, -1]]].reshape(-1, 3)).max() < 0.0010, (name, "its ends go into the holes")
            ends = m.flat[grid[1:3, [0, -1]]].mean(axis=0)
            crossed += abs(np.ptp(toon_shoes.share_of(m, ends))) > 0.03
        assert crossed == 2 * count - 2
        assert {"bow loop one", "bow loop two", "bow knot"} <= set(cloth.pieces), "and they are tied"
        # From one pair of holes to the next there is room for the two that cross and for what lies under them: else all of it is one white field.
        how = toon_shoes.measures("sneakers", sex)
        broad = max(np.linalg.norm(cloth.at[cloth.pieces[name].grid[-1, 2]] - cloth.at[cloth.pieces[name].grid[0, 2]]) for name in names)
        assert broad < 0.36 * np.ptp(how["lacing"]) * m.long / (how["laces"] - 1), (sex, broad)
        # The foot is inside: a sneaker is cut round it, whatever the old shoe was.
        foot = SimpleNamespace(skin=SimpleNamespace(points=look.skin.points, triangles=look.skin.triangles, normals=look.skin.normals))
        assert off_the_skin(foot, cloth.at[cloth.pieces["upper"].grid[1:]].reshape(-1, 3)).min() > 0.0020
        # The colours: on a woman's the net shows between the pieces and the laces are white, on a man's the laces have the other colour and the upper is of one cloth.
        lace = like(shoe, "lace 3", PLAIN["detail"])
        around = lambda places: (toon_shoes.share_of(m, places) < 0.10) & (toon_shoes.from_opening(m, places) < 0.012) & (np.abs(places[..., :2] @ m.aside - m.middle) < 0.010)
        assert like(shoe, "sole", PLAIN["sole"]) > 0.9 and like(shoe, "upper", PLAIN["detail"], around) > 0.8, sex
        net = like(shoe, "upper", toon_shoes.NET)
        # (Padded as they are the pieces leave a seventh of it free.)
        assert (net > 0.12 and lace < 0.1) if sex == "female" else (net < 0.02 and lace > 0.9 and like(shoe, "upper", PLAIN["shoe"]) > 0.75), (sex, net, lace)


def test_the_paint_is_a_sum_of_the_colours():
    # Who tries one colour after the other has the map at once: it is what the painter paints, to a point of 255, whatever the colours are.
    for kind in toon_shoes.KINDS:
        # On whose foot each is made: what is cut round the foot itself needs one with skin.
        look = LOOK[WORN[kind]]
        garment = {"kind": kind, "colours": {word: (90 + 9 * number, 140 - 11 * number, 60 + 17 * number) for number, word in enumerate(toon_shoes.KINDS[kind].colours)}}
        shoe = toon_shoes.hung(look, garment)
        apart = toon_shoes.taken_apart(shoe, garment, 256)
        for colours in (garment["colours"], {word: tuple(255 - part for part in colour) for word, colour in garment["colours"].items()}):
            told = {**garment, "colours": colours}
            inks = toon_shoes.inks(told, look.sex)
            sheet = toon_shoes.in_the_light(toon_shoes.painted(shoe, told, inks, 256))
            off = 255 * np.abs(toon_shoes.coloured(apart, inks) - sheet.colour)
            assert off.max() < 1.0, (kind, off.max())
            assert np.abs(apart.sheet.bump - sheet.bump).max() < 1e-6, kind


if __name__ == "__main__":
    run_all(globals(), "toon_shoes")
