"""The short hair in broad locks without Blender (`tools/toon_hair_short.py`): `python tests/test_toon_hair_short.py`.

What a player would see at once if it broke: the scalp between two locks, hair over an eye or through an ear, locks inside the head,
sky under a curl. It is grown here on a made-up head, an egg with two ears whose measures are written down, on the same head made
bigger, as the body step of the pilot leaves it, and from other seeds: a style must not stand on one lucky throw."""
import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent / "tools")]
import toon_hair_base as base  # noqa: E402
import toon_hair_short as short  # noqa: E402
from toon_egg import APART, BROW, CROWN, EAR, EAR_HALF, EAR_OUT, EGG, EYES, MIDDLE, fan, last_hit, over_the_egg, person  # noqa: E402

STYLE = short.PEOPLE["carlos"]


def grow(times=1.0, seed=None, **other):
    points, faces, eyes, apart, brow = person(times)
    style = {**copy.deepcopy(STYLE), **other}
    style["seed"] = style["seed"] if seed is None else seed
    return short.grow(points, faces, (eyes, apart), brow, style)


HAIR = grow()
HEAD, POINTS, FACES, TAG = HAIR.head, HAIR.made.points, fan(HAIR.made.faces), HAIR.made.tag


def test_the_ears_are_found():
    found = np.array([HEAD.ear_front, HEAD.ear_back, HEAD.ear_low, HEAD.ear_top])
    wanted = np.array([EAR[0] - EAR_HALF[0], EAR[0] + EAR_HALF[0], EAR[1] - EAR_HALF[1], EAR[1] + EAR_HALF[1]])
    assert np.abs(found - wanted).max() < 0.007, (found, wanted)


def test_a_lobe_close_to_the_head_is_of_the_ear():
    """Ears as the body step makes them: a wedge that stands well off the head at the top and hardly at the lobe. They end where the lobe
    does, with a fold of the neck not far under them."""
    points, faces, eyes, apart, brow = person()
    away = np.linalg.norm((points[:, 1:] - EAR) / EAR_HALF, axis=1)
    side, high = np.sign(points[:, 0]) * (np.abs(points[:, 0]) > 0.04), (points[:, 2] - EAR[1] + EAR_HALF[1]) / (2 * EAR_HALF[1])
    points[:, 0] -= side * EAR_OUT * np.clip((1 - away) / 0.25, 0, 1)
    points[:, 0] -= side * 0.003 * np.exp(-((points[:, 2] - 1.437) / 0.002) ** 2)
    points[:, 0] += side * EAR_OUT * np.interp(high, (0, 0.14, 0.30, 1), (0.08, 0.24, 0.38, 0.85)) * np.clip((1 - away) / 0.08, 0, 1)
    ear, front, back, low, top = short.ears(points, faces, eyes, apart)
    assert abs(low - (EAR[1] - EAR_HALF[1])) < 0.004, (low, EAR[1] - EAR_HALF[1])
    assert np.abs(np.array([front, back, top]) - (EAR[0] - EAR_HALF[0], EAR[0] + EAR_HALF[0], EAR[1] + EAR_HALF[1])).max() < 0.007, (front, back, top)
    # Its points are the ear's, down there too, and none of them of the cheek.
    lobe = (away < 0.9) & (high < 0.25) & (side != 0)
    assert lobe.sum() > 20 and ear[lobe].all() and not ear[away > 1.6].any(), (lobe.sum(), (~ear[lobe]).sum(), ear[away > 1.6].sum())


def test_the_skull_goes_on_under_the_ears():
    """What the hair lies on is the side of the head, as if there were no ear."""
    side = np.array([[side * EGG[0], y, z] for side in (-1, 1) for y in EAR[0] + np.array([-0.005, 0, 0.005]) for z in EAR[1] + np.array([-0.02, 0, 0.02])])
    skin = HEAD.skull.at(HEAD.skull.disc(side))
    assert np.abs(over_the_egg(skin)).max() < 0.05 * APART, np.abs(over_the_egg(skin)).max()


def test_a_head_without_ears_is_refused():
    points, faces, eyes, apart, brow = person()
    egg = points[:, :] - [0, 0, 0]
    out = np.linalg.norm((points[:, 1:] - EAR) / EAR_HALF, axis=1) < 1
    egg[out, 0] -= np.sign(egg[out, 0]) * EAR_OUT * np.clip((1 - np.linalg.norm((points[out, 1:] - EAR) / EAR_HALF, axis=1)) / 0.25, 0, 1)
    try:
        short.Head(egg, faces, (eyes, apart), brow, STYLE)
    except ValueError:
        return
    raise AssertionError("it made ears up")


def test_no_scalp_shows():
    """From the middle of the head out, everywhere within the edge of the hair, the last thing met is hair, over the skin."""
    x, y = np.meshgrid(np.linspace(-2, 2, 41), np.linspace(-2, 2, 41))
    spots = np.stack([x, y], axis=-1).reshape(-1, 2)
    spots = spots[np.linalg.norm(spots, axis=1) < 2.2]
    spots = spots[HEAD.within(spots) > 0.05 * APART]
    far = last_hit(HEAD.skull.middle, HEAD.skull.way(spots), POINTS, FACES)
    bare = far < HEAD.skull.radius(spots)
    assert len(spots) > 400 and not bare.any(), (len(spots), spots[bare])


def test_the_edge_is_clean():
    """The cover comes down to the skin on the edge of the hair, all along it, and only goes in beyond it: one line, no holes behind."""
    rows = short.cap(HEAD, HAIR.ground)[0][:-1].reshape(-1, short.cap.__defaults__[0], 3)
    out = np.array([over_the_egg(row) for row in rows])
    assert np.abs(HEAD.within(HEAD.skull.disc(rows[-2]))).max() < 0.03 * APART, "the last row but one is not on the edge"
    assert 0.0003 < out[-2].min() and out[-2].max() < 0.003, (out[-2].min(), out[-2].max())
    assert out[:-1].min() > 0.0003 and out[-1].max() < -0.0003, (out[:-1].min(), out[-1].max())


def test_the_long_hair_goes_down_into_the_short():
    """No step between them, at the sides or behind: along the skin the mass of the hair loses height at an even pace. (At the front the
    long hair ends at the edge.)"""
    far = np.linspace(0, 1.9, 60)
    for turn in np.radians((0, 30, 60, 90, 120, 150, 180)):
        height = HEAD.height(far[:, None] * np.array([np.cos(turn), np.sin(turn)])) / APART
        assert np.diff(height).min() / (far[1] - far[0]) > -0.85, (np.degrees(turn), np.diff(height).min() / (far[1] - far[0]))


def pieces(kind, hair=HAIR):
    """The points of each lock of a kind, those that nobody sees too."""
    return [hair.whole.points[hair.whole.tag == number] for number, one in enumerate(hair.locks, 1) if one.kind == kind]


def test_the_front_falls_over_the_forehead():
    """Two curls or more, not to one line, all of them short of the brows. (The cut the others are made of; Carlos's leads up.)"""
    low = np.sort([points[points[:, 1] < MIDDLE[1] - 0.5 * EGG[1], 2].min(initial=np.inf) for points in pieces("curl", grow(**short.CUT))[:len(short.CUT["front"])]])
    edge = HEAD.edge[np.abs(HEAD.edge[:, 0]) < 0.4 * APART]
    edge = edge[edge[:, 1] < MIDDLE[1], 2].min()
    assert low[1] < edge - 0.04 * APART and low[0] > BROW + 0.1 * APART, (low, edge)
    assert low[2] - low[0] > 0.004, f"they end in one line: {low}"


def test_the_quiff_leads_forward():
    """The two large clumps in the middle of its first row go out before the forehead, those beside them close it; none comes down to the
    brows, and no two of them end at one place."""
    edge = HEAD.edge[np.abs(HEAD.edge[:, 0]) < 0.4 * APART]
    edge = edge[edge[:, 1] < MIDDLE[1]]
    first = pieces("curl")[:4]
    out = np.array([edge[:, 1].min() - points[:, 1].min() for points in first]) / APART
    ends = np.array([points[-1] for points in first])
    apart = np.linalg.norm(ends[:, None] - ends[None], axis=2)[np.triu_indices(4, 1)].min() / APART
    print("   quiff", out.round(2), ((ends[:, 2] - edge[:, 2].mean()) / APART).round(2), round(float(apart), 2))
    assert np.sum(out > 0.25) >= 2 and out.min() > 0 and ends[:, 2].min() > BROW + 0.4 * APART and apart > 0.12, (out, ends, apart)


def test_it_is_a_few_broad_shapes():
    """From afar broad locks read as hair, and many small ones as crumbs."""
    broad = 2 * np.array([one.wide for one in HAIR.locks if one.kind == "curl"]) / APART
    assert 18 <= len(broad) <= 45 and np.median(broad) > 0.30, (len(broad), np.median(broad))
    assert sum(one.kind == "leaf" for one in HAIR.locks) <= 105 and HAIR.whole.piece.max() < 230, (len(HAIR.locks), HAIR.whole.piece.max())


def test_a_point_is_drawn_to_nothing():
    """Full for nearly half its length and then ever thinner to nothing; and no two alike, or a head of them is a row of pegs."""
    x = np.linspace(0, 1, 101)
    for long in (1.0, 2.0, 3.0):
        rows = np.array([short.pointed(x, long * APART, APART, seed) for seed in (0, 0.25, 0.5, 0.75, 1)])
        assert np.diff(rows, axis=1).max() < 1e-9 and rows[:, :45].min() > 0.97 and rows[:, -1].max() < 0.02, rows.round(2)
        assert rows[:, 90].max() < 0.9 * np.interp(0.9, *zip(*short.TAPER)) and np.ptp(rows[:, 75]) > 0.15, (rows[:, 90], rows[:, 75])


def ends(hair):
    """How broad each piece of the big clumps is where a seventh of its length is left, next to its broadest."""
    found = []
    for number, one in enumerate(hair.locks, 1):
        if one.kind == "curl" and one.wide > 0.25 * APART:
            for piece in np.unique(hair.whole.piece[hair.whole.tag == number]):
                points = hair.whole.points[hair.whole.piece == piece][:-4]
                broad = np.array([np.linalg.norm(ring[:, None] - ring[None], axis=2).max() for ring in points.reshape(len(one.at) - 1, -1, 3)])
                found.append(np.interp(0.86, np.linspace(0, 1, len(broad)), broad) / broad.max())
    return np.array(found)


def test_the_clumps_end_in_points():
    """From afar the points tell hair from clay. The cut they are drawn for has them, and one without the law ends as blunt as before."""
    points, blunt = ends(HAIR), ends(grow(tips=None))
    assert len(points) >= 10 and np.median(points) < 0.45 and np.median(blunt) > np.median(points) + 0.12, (len(points), np.median(points), np.median(blunt))


def test_the_light_edge_lies_up():
    """Each clump is light along one edge: the upper one, where the light falls, or beside the one before it nothing parts them."""
    made, first = HAIR.whole, np.concatenate([[0], np.cumsum([len(face) for face in HAIR.whole.faces])])
    corner = np.concatenate([np.array(face) for face in made.faces])
    right = []
    for number, one in enumerate(HAIR.locks, 1):
        if one.kind == "curl":
            mine = made.tag[corner] == number
            u, high = made.uv[mine, 0], made.points[corner[mine]] @ (0, 0.5, 1)
            top = u < 0.955
            low, up = np.percentile(u[top], (25, 75))
            right.append(high[top & (u >= up)].mean() > high[top & (u <= low)].mean())
    assert np.mean(right) > 0.7, (np.mean(right), len(right))


def test_no_lock_goes_into_the_head():
    out = over_the_egg(HAIR.whole.points[HAIR.whole.tag > 0])
    assert out.min() > -0.0005, 1000 * out.min()


def test_the_face_and_the_ears_are_free():
    u, points = APART, POINTS
    ahead = points[points[:, 1] < MIDDLE[1]]
    face = (ahead[:, 2] < BROW + 0.25 * u) & (np.abs(ahead[:, 0]) < 0.85 * u)
    assert not face.any(), f"{int(face.sum())} points of the hair before the face"
    # Nothing within the ear, but for what grows over its top.
    ear = (np.linalg.norm((points[:, 1:] - EAR) / (EAR_HALF * 0.75), axis=1) < 1) & (over_the_egg(points) > 0.002)
    assert not ear.any(), f"{int(ear.sum())} points of the hair in the ears"


def test_it_is_high_enough_and_not_heavy():
    high = (POINTS[:, 2].max() - CROWN) / APART
    assert 0.6 < high < 1.0, high
    assert HAIR.made.triangles == len(FACES) <= 18000 < HAIR.whole.triangles, (HAIR.made.triangles, HAIR.whole.triangles)
    # One round shape: the highest place is near the middle, and before the middle of the head and not behind.
    top = POINTS[POINTS[:, 2] > POINTS[:, 2].max() - 0.004]
    assert np.abs(top[:, 0]).min() < 0.03 and top[:, 1].min() < MIDDLE[1] + 0.02, top.mean(axis=0)


def test_the_short_hair_gets_shorter_to_the_nape():
    """As a barber leaves it."""
    behind = [points for points in pieces("leaf") if points[:, 1].mean() > MIDDLE[1] + 0.5 * EGG[1]]
    long, height = np.array([np.linalg.norm(np.ptp(points, axis=0)) for points in behind]) / APART, np.array([points[:, 2].mean() for points in behind])
    low, high = height < np.percentile(height, 33), height > np.percentile(height, 67)
    assert len(behind) > 15 and long[low].mean() < 0.85 * long[high].mean(), (len(behind), long[low].mean(), long[high].mean())


def test_the_nape_ends_in_points():
    """Seen from behind the hair ends in points, some long and some short, and not in a line."""
    corners = POINTS[FACES]
    places = np.concatenate([corners.reshape(-1, 3), corners.mean(axis=1), (corners + np.roll(corners, 1, axis=1)).reshape(-1, 3) / 2])
    places = places[(places[:, 1] > MIDDLE[1] + 0.3 * APART) & (np.abs(places[:, 0]) < 0.9 * APART)]
    # How far the hair goes over its edge, step by step from side to side.
    over, step = -HEAD.within(HEAD.skull.disc(places)) / APART, np.floor((places[:, 0] / APART + 0.9) / 0.06).astype(int)
    line = np.array([over[step == number].max() for number in range(30)])
    ends = line[1:-1][(line[1:-1] > line[:-2]) & (line[1:-1] > line[2:])]
    assert len(ends) >= 5 and np.ptp(ends) > 0.06 and np.std(line) > 0.03, (np.round(ends, 2), np.std(line), np.round(line, 2))


def test_the_sideburn_ends_in_a_point():
    """In front of the ear, on both sides: narrow at its foot and wider up to the ear."""
    for hand in (1, -1):
        points = POINTS[FACES].reshape(-1, 3)
        points = points[(points[:, 0] * hand > 0.5 * EGG[0]) & (points[:, 1] < EAR[0] - 0.6 * EAR_HALF[0]) & (points[:, 2] < EYES[2] + 0.4 * APART)]
        foot = points[:, 2].min()
        wide = [np.ptp(points[(points[:, 2] >= foot) & (points[:, 2] < foot + up * APART), 1]) / APART for up in (0.08, 0.5)]
        assert foot < EYES[2] - 0.19 * APART and wide[0] < 0.16 and wide[1] > 1.8 * wide[0], (hand, (foot - EYES[2]) / APART, wide)


def test_no_sky_under_the_curls():
    """Every lock begins in the mass of the hair: seen from any side, nothing lies between it and the cover there."""
    for kind in ("under", "curl"):
        for number, points in enumerate(pieces(kind)):
            over = np.linalg.norm(points - HAIR.ground.middle, axis=1) - HAIR.ground.radius(HAIR.ground.disc(points))
            assert over.min() < 0.03 * APART, (kind, number, over.min() / APART)


def test_the_same_seed_the_same_hair():
    again = grow().made
    assert np.array_equal(again.points, POINTS) and again.faces == HAIR.made.faces and np.array_equal(again.uv, HAIR.made.uv)


def test_other_seeds_hold_too():
    for seed in (1, 2):
        made = grow(seed=seed).made
        assert made.triangles <= 18000 and over_the_egg(made.points[made.tag > 0]).min() > -0.0005, (seed, made.triangles)
        assert 0.6 < (made.points[:, 2].max() - CROWN) / APART < 1.05, (seed, (made.points[:, 2].max() - CROWN) / APART)
        ahead = made.points[made.points[:, 1] < MIDDLE[1]]
        assert not ((ahead[:, 2] < BROW + 0.25 * APART) & (np.abs(ahead[:, 0]) < 0.85 * APART)).any(), seed


def test_a_bigger_head_gets_bigger_hair():
    big = grow(1.2).whole
    share = np.ptp(big.points, axis=0) / np.ptp(HAIR.whole.points, axis=0)
    assert np.abs(share - 1.2).max() < 0.03 and abs(big.triangles / HAIR.whole.triangles - 1) < 0.03, (share, big.triangles, HAIR.whole.triangles)


def test_every_head_gets_its_hair():
    """A horseshoe ends low over the brows and has no curl in front. With brows a little higher no place of its edge was far enough over
    them any more, and the hair of the Banhista stopped on the first head that was set anew."""
    points, faces, eyes, apart, brow = person()
    low = 0
    for higher in np.arange(0.0, 0.65, 0.1):
        head = short.Head(points, faces, (eyes, apart), brow + higher * apart, short.PEOPLE["banhista"])
        low += not ((head.line[:, 1] < 0) & (head.edge[:, 2] > head.brow + 0.35 * apart)).any()
        assert head.behind(np.zeros(0), np.zeros(0)).shape == (0, 2)
    assert low, "none of these heads asks the question"
    # And where curls are asked for, a low edge gives them their places close behind it, not on a line between the temples.
    for forehead in (0.1, 0.3, 0.8):
        head = short.Head(points, faces, (eyes, apart), brow, {**STYLE, "forehead": forehead, "temples": 0.0})
        places = head.within(head.behind(np.array([-0.4, 0.0, 0.4]), np.full(3, 0.3))) / apart
        assert 0.1 < places.min() and places.max() < 0.5, (forehead, places)


def test_the_layout_outlives_a_change_of_the_head():
    """The steps before this one may still be tuned: most curls stay where they were chosen by eye when the head gets a little wider."""
    other = grow((1.03, 1, 1.01))
    middles = [np.array([points.mean(axis=0) for points in pieces("curl", hair)]) / times for hair, times in ((HAIR, 1), (other, (1.03, 1, 1)))]
    near = np.linalg.norm(middles[0][:, None] - middles[1][None], axis=2).min(axis=1) / APART
    assert (near < 0.15).mean() > 0.6, (near < 0.15).mean()


def test_a_lock_is_closed_and_faces_out():
    guides = [(one, guide) for one, guide in short.curls(HEAD, short.dome(HEAD))][:6]
    for one, guide in guides:
        for points, faces, maps, beneath in short.broad(HAIR.ground, guide, one, np.random.default_rng(1), HEAD):
            _, same = np.unique(np.round(points, 7), axis=0, return_inverse=True)
            same = same.ravel()
            edges = [(same[face[k]], same[face[(k + 1) % len(face)]]) for face in faces for k in range(len(face))]
            edges = [edge for edge in edges if edge[0] != edge[1]]
            assert set(edges) == {(b, a) for a, b in edges}, "it is open somewhere"
            corners = points[fan(faces)] - points.mean(axis=0)
            assert np.einsum("ij,ij->i", np.cross(corners[:, 0], corners[:, 1]), corners[:, 2]).sum() > 0, "it shows its inside"
            assert len(maps) == len(beneath) == len(faces)


def ball(radius, count=24):
    turn, fall = np.meshgrid(np.arange(count) * 2 * np.pi / count, np.linspace(0.05, np.pi - 0.05, count // 2))
    points = radius * np.stack([np.sin(fall) * np.cos(turn), np.sin(fall) * np.sin(turn), np.cos(fall)], axis=-1).reshape(-1, 3)
    row, column = np.meshgrid(np.arange(count // 2 - 1), np.arange(count), indexing="ij")
    a, b = row * count + column, row * count + (column + 1) % count
    return points, np.concatenate([np.stack([a, a + count, b + count], -1).reshape(-1, 3), np.stack([a, b + count, b], -1).reshape(-1, 3)])


def test_only_what_nobody_sees_is_dropped():
    """A ball within a ball: none of the inner one shows, and all of the outer one but what lies at its foot."""
    outer, faces = ball(0.05)
    inner, _ = ball(0.03)
    seen, places, owner = short.shown(np.concatenate([outer, inner]), np.concatenate([faces, faces + len(outer)]), 0.002)
    # (Here and there one place slips through the grain. It does no harm: a triangle too many stays.)
    assert (seen[owner >= len(faces)] == 0).mean() > 0.985, f"{(seen[owner >= len(faces)] > 0).mean():.3f} of the inner ball shows"
    upper = (owner < len(faces)) & (places[:, 2] > -0.03)
    assert (seen[upper] > 2).all(), f"{int((seen[upper] <= 2).sum())} places of the outer ball do not show"


def test_one_looks_into_every_gap():
    """The game does not draw the back of a face: where one looks into a gap and its end was left out for not being seen, one looks through
    the hair. The end of a tunnel eight times as deep as it is wide shows, to whichever side that opens."""
    wide, deep, wall = 0.003, 0.048, 0.002
    ring = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)])
    walls = np.array([(k, (k + 1) % 4, (k + 1) % 4 + 4, k, (k + 1) % 4 + 4, k + 4) for k in range(4)]).reshape(-1, 3)
    points, faces, ends = [], [], []
    for turn in np.radians(np.arange(2, 360, 10)):
        out, across = np.array([np.cos(turn), np.sin(turn), 0]), np.array([-np.sin(turn), np.cos(turn), 0])
        place = lambda half, far: (0.3 + far) * out + half * (ring[:, :1] * across + ring[:, 1:] * (0, 0, 1))
        start = 32 * len(ends)
        # The walls from outside, and the end, which looks out of it.
        points += [*(place(wide + wall, far) for far in np.linspace(0, deep, 7)), place(wide, 0)]
        faces += [*(start + 4 * row + walls for row in range(6)), start + np.array([28, 29, 30, 28, 30, 31]).reshape(-1, 3)]
        ends.append(np.arange(sum(map(len, faces)) - 2, sum(map(len, faces))))
    points, faces = np.concatenate(points), np.concatenate(faces)
    seen, _, owner = short.shown(points, faces, 0.002)
    blind = [10 * number + 2 for number, end in enumerate(ends) if not seen[np.isin(owner, end)].any()]
    assert not blind, f"nobody looks into the tunnels that open towards {blind} degrees"


def test_the_cover_stays_whole():
    """No gap goes through it, seen or not: with nothing of it dropped it closes every hole."""
    assert (np.bincount(HAIR.made.tag)[0], np.bincount(HAIR.whole.tag)[0]) == (len(short.cap(HEAD, HAIR.ground)[0]),) * 2


def test_a_place_on_a_triangle_is_made_of_its_corners():
    corners = np.random.default_rng(2).normal(size=(50, 3, 3))
    wanted = np.random.default_rng(3).dirichlet((1, 1, 1), 50)
    assert np.allclose(short.between(np.einsum("nc,ncx->nx", wanted, corners), corners), wanted, atol=1e-9)


def test_the_hair_is_carried_as_the_skin_under_it():
    """Halfway between a point of the head and one of the neck it goes half with each, and what a bone barely holds is left out."""
    group = lambda bone, weight: SimpleNamespace(group=bone, weight=weight)
    held = [[group(0, 1.0)], [group(1, 0.5), group(0, 0.5)], [group(1, 0.8), group(2, 0.001)]]
    body = SimpleNamespace(vertex_groups=[SimpleNamespace(name=name) for name in ("Head", "Neck", "Hips")], data=SimpleNamespace(vertices=[SimpleNamespace(groups=groups) for groups in held]))
    shares = short.carried(body, np.array([[0, 1, 2], [2, 0, 1]]), np.array([[0.5, 0.5, 0.0], [1.0, 0.0, 0.0]]))
    assert set(shares) == {"Head", "Neck"} and np.allclose(shares["Head"], (0.75, 0)) and np.allclose(shares["Neck"], (0.25, 1)), shares


def lab(colour):
    """L*, a* and b* of a colour (sRGB)."""
    line = np.where(colour <= 0.04045, colour / 12.92, ((colour + 0.055) / 1.055) ** 2.4)
    x, y, z = (line @ row for row in ((0.4339, 0.3762, 0.1899), (0.2126, 0.7152, 0.0722), (0.0177, 0.1095, 0.8728)))
    bent = lambda t: np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16 / 116)
    return np.array([116 * bent(y) - 16, 500 * (bent(x) - bent(y)), 200 * (bent(y) - bent(z))])


def test_the_maps():
    colour, normal = short.maps(STYLE, 512)
    # From the root to the tip lighter and warmer, by enough to tell the locks apart from afar, and dark brown all over: no darker, for in
    # the light of the game a mean of 15 was a black cap, no lighter, for 28 was a redhead.
    root, middle, tip = (lab(colour[int(512 * a):int(512 * b), :480].mean(axis=(0, 1))) for a, b in ((0.8, 1.0), (0.4, 0.6), (0.0, 0.2)))
    assert root[0] + 5 < middle[0] < tip[0] - 4 and tip[2] > root[2] + 2, (root, middle, tip)
    assert 16 < lab(colour.mean(axis=(0, 1)))[0] < 25, lab(colour.mean(axis=(0, 1)))
    # Along its upper edge a lock is lighter than along the lower one, and its under side is not black.
    sides = (512 * base.Mass.sides(np.ones(len(STYLE["tones"])))).astype(int)
    low, up = (lab(np.mean([colour[100:400, slice(*np.interp(part, (0, 1), (a, b)).astype(int))].mean(axis=(0, 1)) for a, b in zip(sides, sides[1:])], axis=0))[0] for part in ((0.02, 0.15), (0.85, 0.98)))
    under = lab(colour[:, sides[-1] + 2:].mean(axis=(0, 1)))[0]
    assert low + 6 < up and 18 < under < 25, (low, up, under)


def test_every_lock_wears_one_strip():
    """And no corner of it reaches into the next one, or into the dark one of the cover, but for its under side."""
    made, edges = HAIR.made, base.Mass.sides(np.ones(len(STYLE["tones"])))
    start = np.concatenate([[0], np.cumsum([len(face) for face in made.faces])])
    assert made.uv.min() >= 0 and made.uv.max() <= 1 and len(made.uv) == start[-1]
    for face, first in zip(made.faces[::7], start[::7]):
        lock = made.tag[face[0]]
        strip = np.searchsorted(edges, made.uv[first:first + len(face), 0]) - 1
        assert (strip == strip[0]).all() and strip[0] in (range(len(STYLE["tones"])) if lock == 0 else (len(STYLE["tones"]), HAIR.locks[lock - 1].tone)), (lock, strip)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    print("test_toon_hair_short: ok")
