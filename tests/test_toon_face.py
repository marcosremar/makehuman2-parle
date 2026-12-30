"""A face by measures (`tools/toon_face.py`), on made-up heads: run with `python tests/test_toon_face.py` (numpy only).

What must hold whoever is asked for: a head that starts from another one comes to the measures of its person, and with them to that person's shape where nothing was
measured; two people are as far apart afterwards as they were; both sides stay the same, the eyes stay where they are, nothing turns inside out and the chest under the
neck does not move; a place that lies too far is not run after; a line meets what it should; between the lips there is a groove; an ear is drawn round and as large as it was asked for; a skull made finer is
rounder; and somebody without measures is left alone."""
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import toon_face as face  # noqa: E402

AROUND, STEPS = 72, 90
# The levels a made-up head is told by, from the top down to the chest, and how much of its rings lies over each of them.
LEVELS = ("top", "brow", "eyes", "nose", "mouth", "chin", "under", "chest")
SHARES = (0.0, 0.22, 0.34, 0.50, 0.62, 0.76, 0.82, 1.0)
# Where the named places lie: degrees round from the front, and the level (between two of LEVELS by a fraction).
SPOTS = {
    "root of the nose": (0, 2.0), "bridge of the nose": (0, 2.45), "tip of the nose": (0, 2.8), "foot of the tip": (0, 2.92), "under the nose": (0, 3.1),
    "edge of the upper lip": (0, 3.6), "front of the upper lip": (0, 3.8), "where the lips meet": (0, 4.0), "front of the lower lip": (0, 4.2), "edge of the lower lip": (0, 4.35),
    "fold under the lip": (0, 4.5), "chin": (0, 4.75), "foot of the chin": (0, 5.0), "under the chin": (0, 5.5), "throat": (0, 6.0),
    "inner corner of the eye": (15, 2.05), "outer corner of the eye": (45, 2.0), "top of the eye": (30, 1.85), "foot of the eye": (30, 2.2),
    "top of the wing": (10, 2.7), "wing of the nose": (10, 2.85), "foot of the wing": (10, 3.0), "corner of the mouth": (20, 4.0), "peak of the upper lip": (5, 3.6),
    "side of the upper lip": (10, 3.7), "side of the lower lip": (10, 4.3), "corner of the chin": (15, 5.0), "jaw beside the chin": (35, 4.85), "jaw under the cheek": (50, 4.6),
    "jaw before the ear": (65, 4.3), "corner of the jaw": (80, 3.9)}


def head(nose=-0.62, mouth=-0.95, chin=-1.5, cheek=0.98, jaw=0.78, chin_wide=0.45, tip=0.28, brow=0.98, neck=0.55, front=-0.35):
    """A head as rings one over the other about an upright line behind the eyes (points, triangles), the same points for everybody: `nose`, `mouth` and `chin` are levels, `cheek`, `jaw`,
    `chin_wide`, `brow` and `neck` half widths, `tip` how far the nose stands out, `front` how far the face does."""
    heights = np.array([1.55, 0.45, 0.0, nose, mouth, chin, chin - 0.12, -3.6])
    wide = np.array([0.02, brow, 1.0, cheek, jaw, chin_wide, neck, neck + 0.5])
    ahead = np.array([0.7, front, front + 0.08, front, front - 0.02, front + 0.02, 0.35, 0.1])
    behind = np.array([0.8, 1.85, 1.9, 1.75, 1.55, 1.40, 1.35, 1.45])
    down = np.linspace(0, 1, STEPS)
    at = lambda values: np.interp(down, SHARES, values)
    turn = np.radians(np.arange(AROUND) * 360 / AROUND)
    z, half, near, far = (at(values)[:, None] for values in (heights, wide, ahead, behind))
    # A ring is rounder at its back than a plain oval, and its middle is that of the skull.
    x, y = half * np.sin(turn), 0.75 - np.where(np.cos(turn) > 0, 0.75 - near, far - 0.75) * np.cos(turn)
    level = np.interp(down, SHARES, np.arange(8))[:, None]
    y = y - tip * np.interp(level, (1.9, 2.8, 3.05), (0, 1, 0)) * np.exp(-(np.degrees(np.minimum(turn, 2 * np.pi - turn)) / 9) ** 2)
    points = np.stack([x, y, np.broadcast_to(z, x.shape)], axis=-1).reshape(-1, 3)
    a = (np.arange(STEPS - 1)[:, None] * AROUND + np.arange(AROUND)).ravel()
    b = (np.arange(STEPS - 1)[:, None] * AROUND + (np.arange(AROUND) + 1) % AROUND).ravel()
    # The two halves are cut into triangles as in a mirror.
    left = a % AROUND < AROUND // 2
    one, two = np.where(left, b, b + AROUND), np.where(left, a + AROUND, a)
    return points, np.concatenate([np.stack([a, a + AROUND, one], axis=1), np.stack([b, two, b + AROUND], axis=1)])


def at_spot(turn, level):
    ring = int(np.abs(np.interp(np.linspace(0, 1, STEPS), SHARES, np.arange(8)) - level).argmin())
    return np.array([ring * AROUND + round(turn * AROUND / 360) % AROUND]), np.ones(1)


PLACES = {name: (at_spot(turn, level),) if turn == 0 else (at_spot(turn, level), at_spot(-turn, level)) for name, (turn, level) in SPOTS.items()}
# An ear for each side: a round plate that stands off, and the skin round it.
PLATE = np.array([(0.02 + 0.16 * far, 1.0 + 0.2 * far * np.cos(way), -0.25 + 0.32 * far * np.sin(way)) for far in np.linspace(0.4, 1, 5) for way in np.linspace(0, 2 * np.pi, 12, endpoint=False)])


def somebody(**person):
    """A `Face` of a made-up person, with ears."""
    points, faces = head(**person)
    ears, count = [], len(points)
    for side in (1, -1):
        middle = np.array([side, 1.0, -0.25])
        ring = np.flatnonzero((points[:, 0] * side > 0.3) & (np.hypot(points[:, 1] - 1.0, points[:, 2] + 0.25) > 0.35) & (np.hypot(points[:, 1] - 1.0, points[:, 2] + 0.25) < 0.7))
        root = points[ring][np.abs(points[ring] - middle).sum(axis=1).argmin(), 0]
        ears.append((np.arange(count, count + len(PLATE)), ring))
        points, count = np.concatenate([points, PLATE * (side, 1, 1) + (root, 0, 0)]), count + len(PLATE)
    return face.Face(points, faces, PLACES, ears)


ROUND = dict(chin=-1.35, cheek=1.12, jaw=1.0, chin_wide=0.55, tip=0.20, nose=-0.50, mouth=-0.82, neck=0.65)
LONG = dict(chin=-1.72, cheek=0.90, jaw=0.66, chin_wide=0.36, tip=0.36, nose=-0.72, mouth=-1.10, brow=0.92)
SKIN = AROUND * STEPS


def reach(some):
    """How far a head reaches from its middle line on heights and in directions of which the module measures none."""
    spots = [(high, turn) for high in np.arange(-1.12, 1.1, 0.17) for turn in np.arange(-171, 180, 18)]
    starts, ways = np.array([(0, 0.75, high) for high, _ in spots]), np.array([face.heading(turn, 0) for _, turn in spots])
    return face.met(some.points, some.faces, starts, ways, np.zeros(len(spots), bool))


def test_every_place_is_told():
    """The heads made up here have all the places the module asks for, and of each there are as many as the map tells: one on the middle line, two beside it."""
    assert set(SPOTS) == set(face.PLACES), set(SPOTS) ^ set(face.PLACES)
    assert all(len(PLACES[name]) == len(sides) for name, sides in face.PLACES.items())
    assert set(face.LIPS) <= set(face.PLACES) and all(len(face.LIPS[name]) == len(face.PLACES[name]) for name in face.LIPS)
    assert set(face.JAWS) <= set(face.PLACES)
    names = [line[0] for line in somebody().lines]
    assert len(names) == len(set(names)) and 40 < len(names) + len(face.PLACES) + len(face.EDGE) + len(face.MEETS) <= 145, "measures, not the whole of a face"


def test_a_head_comes_to_its_person():
    """What is measured is met, what lies between is nearer to the person than it was, and nothing is torn or turned for it."""
    for person in (ROUND, LONG):
        start, mine, want = somebody(), somebody(), somebody(**person)
        face.to_measures(mine, want.measures())
        left = face.left_over(mine, want.measures())
        assert left["named"][0] < 0.012 and left["named"][1] < 0.05, left["named"]
        assert left["far"][0] < 0.02, left["far"]
        before, after = (np.abs(reach(some) - reach(want)) for some in (start, mine))
        assert after.mean() < 0.45 * before.mean(), f"{before.mean():.3f} -> {after.mean():.3f}"
        way = lambda points: np.cross(points[mine.faces[:, 1]] - points[mine.faces[:, 0]], points[mine.faces[:, 2]] - points[mine.faces[:, 0]])
        shown = (start.points[mine.faces][:, :, 2] > -1.3).all(axis=1) & (np.linalg.norm(way(start.points), axis=1) > 1e-6)
        assert ((way(start.points) * way(mine.points)).sum(axis=1)[shown] > 0).all()


def test_both_sides_stay_the_same():
    mine = somebody()
    face.to_measures(mine, somebody(**LONG).measures())
    skin = mine.points[:SKIN].reshape(STEPS, AROUND, 3)
    other = skin[:, -np.arange(AROUND) % AROUND] * (-1, 1, 1)
    assert np.abs(skin - other).max() < 1e-6


def test_the_eyes_and_the_chest_stay():
    """The globes are the measure of all the rest: what is at their middle goes nowhere. And under the neck the figure begins, which is not the business of a face."""
    mine, want = somebody(), somebody(**ROUND)
    rule = face.to_measures(mine, want.measures())
    eyes, chest = np.array([[0.5, 0, 0], [-0.5, 0, 0]]), np.array([[0.4, 0.2, -2.8], [0, 1.4, -3.4]])
    assert np.abs(rule(eyes) - eyes).max() < 0.005 and np.abs(rule(chest) - chest).max() < 1e-9
    assert np.abs(rule(somebody().points) - mine.points).max() < 1e-9, "it is one rule for all that belongs to the head"


def test_a_rule_that_spares():
    """Asked about one shape after the other it gives what the rule gives, and works out only what is new in them."""
    asked = []

    def rule(places):
        asked.append(len(places))
        return places * 2 + 1
    spare, first = face.sparing(rule), np.random.default_rng(3).normal(size=(50, 3))
    second = first.copy()
    second[7:11] += 0.3
    assert np.allclose(spare(first), first * 2 + 1) and np.allclose(spare(second), second * 2 + 1) and np.allclose(spare(first), first * 2 + 1)
    assert asked == [50, 4], asked
    assert np.allclose(spare(first[:20]), first[:20] * 2 + 1), "another mesh"


def test_two_people_stay_apart():
    """Made of one and the same head, two people are as far from each other as their measures are."""
    people = [dict(ROUND), dict(LONG), dict(ROUND, tip=0.34, jaw=0.86), dict(LONG, cheek=1.05)]
    ours = []
    for person in people:
        mine = somebody()
        face.to_measures(mine, somebody(**person).measures())
        ours.append(face.row(mine.measures()))
    wanted, got = face.apart([face.row(somebody(**person).measures()) for person in people]), face.apart(ours)
    pair = np.triu_indices(len(people), 1)
    assert (np.abs(got[pair] / wanted[pair] - 1) < 0.15).all(), (wanted[pair].round(3), got[pair].round(3))
    assert np.allclose(np.diag(got), 0)


def test_a_place_too_far_is_not_run_after():
    """A measure that is wrong, or a face as no face is: a place goes as far as a head holds and no further, however many rounds there are."""
    mine, want = somebody(), somebody().measures()
    was = mine.named["chin"].copy()
    want["named"]["chin"] = was + (0, 0, -5.0)
    held = face.within_reach(mine.measures(), want)
    assert np.isclose(np.linalg.norm(held["named"]["chin"] - was), face.REACH["named"]) and np.allclose(held["named"]["tip of the nose"], want["named"]["tip of the nose"])
    face.to_measures(mine, want)
    assert np.linalg.norm(mine.named["chin"] - was) < face.REACH["named"] + 0.02
    want = somebody().measures()
    want["far"]["cheek 0.5 1.5"] += 3.0
    assert np.isclose(face.within_reach(somebody().measures(), want)["far"]["cheek 0.5 1.5"], somebody().measures()["far"]["cheek 0.5 1.5"] + face.REACH["far"])


def test_a_line_meets_the_skin():
    """From outside the first of the skin counts, from within the last, as long as it is no further than a head is large; what meets nothing has no length."""
    points = np.array([(x, y, z) for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)])
    faces = np.array([(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)])
    starts, ways = np.array([(0, -3, 0.2), (0, 0, 0.2), (0, 0.5, 0.2), (3.0, -3, 0)], float), np.array([(0, 1, 0), (0, 1, 0), (1, 0, 0), (0, 1, 0)], float)
    far = face.met(points, faces, starts, ways, np.array([True, False, False, True]))
    assert np.allclose(far[:3], (2, 1, 1)) and np.isnan(far[3])
    assert np.isnan(face.met(2 * points, faces, starts[1:2], ways[1:2], np.array([False]))[0]), "two eye distances from within are no head any more"


def test_a_place_of_the_map():
    """Inside a face a place is shared among its three corners; in a gap of the map it is at the nearest corner; two places give the middle of both."""
    corners = np.array([[(0, 0), (1, 0), (0, 1)], [(2, 0), (3, 0), (2, 1)]], float)
    triangles = np.array([(4, 7, 9), (1, 2, 3)])
    numbers, shares = face.on_the_map([(0.25, 0.25)], triangles, corners)
    assert numbers.tolist() == [4, 7, 9] and np.allclose(shares, (0.5, 0.25, 0.25))
    numbers, shares = face.on_the_map([(1.9, -0.3)], triangles, corners)
    assert numbers.tolist() == [1] and np.allclose(shares, 1)
    numbers, shares = face.on_the_map([(0.0, 0.0), (3.0, 0.0)], triangles, corners)
    assert np.isclose(shares.sum(), 1) and np.isclose(shares[list(numbers).index(4)], 0.5) and np.isclose(shares[list(numbers).index(2)], 0.5)


def test_the_places_of_the_lips():
    """Where the lips have a patch of the map to themselves their places are told by that, and all the others by the map they share."""
    import parle_lips

    spots = [spot for sides in face.PLACES.values() for side in sides for spot in side]
    tiny = np.array([(-1, -1), (1, -1), (0, 1)]) * 1e-4
    corners = np.array([np.add(spot, tiny) for spot in spots])
    triangles = np.arange(3 * len(corners)).reshape(-1, 3)
    plain = face.places_on(triangles, corners)
    assert set(plain) == set(face.PLACES)
    whole = lambda found, name: sorted({int(number) // 3 for numbers, _ in found[name] for number in numbers})
    assert whole(plain, "tip of the nose") == [spots.index((0.87319, 0.48317))]
    patch = np.array([[parle_lips.patch_uv(across, up) for across, up in ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0))], [parle_lips.patch_uv(across, up) for across, up in ((0.0, 0.0), (1.0, 1.0), (0.0, 1.0))]])
    lips = face.places_on(np.arange(3 * len(corners) + 6).reshape(-1, 3), np.concatenate([corners, patch]))
    assert all(min(whole(lips, name)) >= len(corners) for name in face.LIPS), "the lips are on their patch"
    assert all(whole(lips, name) == whole(plain, name) for name in face.PLACES if name not in face.LIPS)


def test_over_the_lip():
    """The pad between the nose and the lip is evened out, and only that: not the tip of the nose, not an eye, not the chin; the lips a little, as far as their corners."""
    mine = somebody()
    over, lips = face.over_the_lip(mine)
    number = lambda name: PLACES[name][0][0][0]
    between = at_spot(0, 3.35)[0][0]
    assert over[between] > 0.9 and lips[number("where the lips meet")] > 0.95
    assert max(over[number(name)] for name in ("tip of the nose", "chin", "outer corner of the eye", "corner of the jaw")) == 0
    assert max(lips[number(name)] for name in ("tip of the nose", "chin", "foot of the eye", "jaw before the ear")) == 0
    assert 0 < lips[number("side of the upper lip")] < 1


def test_a_groove_between_the_lips():
    """The line where the lips meet is found where one sees the upper one end, though the named places lie beside it and though there is a deeper hollow over it. Along it the skin goes back, as far on the way as in the middle, nothing at the corner and
    beyond, nor far behind the skin. What of a lip runs on past the line, into the mouth, goes back as a whole, though it lies in front of the other lip's skin at that height; and what
    lay at one place still does, so a mouth that was shut is shut."""
    line = lambda aside: -0.94 - 0.05 * (np.abs(aside) / 0.3) ** 2
    across, rows = np.linspace(-0.45, 0.45, 61), np.concatenate([np.linspace(0.30, 0.02, 20), [0.0, -0.015, -0.03]])
    spot = np.arange(61 * 23).reshape(23, 61)
    a, b, c, d = spot[:-1, :-1].ravel(), spot[:-1, 1:].ravel(), spot[1:, 1:].ravel(), spot[1:, :-1].ravel()
    cut = np.concatenate([np.stack([a, c, b], axis=1), np.stack([a, d, c], axis=1)])
    sheets = []
    for side in (1, -1):
        x, off = (grid.ravel() for grid in np.meshgrid(across, rows))
        # Both sheets bend back to the line, where they touch without being one skin; past it each lies a little behind the front of the other.
        sheets.append(np.stack([x, -0.5 + 0.3 * x ** 2 + 0.03 * np.exp(-(off / 0.03) ** 2) + 0.4 * np.maximum(-off, 0) + 0.0005 * (1 - side), line(x) + side * off], axis=1))
    skin, count = np.concatenate(sheets), len(sheets[0])
    # The lining of the mouth: a second skin half an eye distance behind the first.
    points = np.concatenate([skin, skin + (0, 0.5, 0)])
    mouth = SimpleNamespace(points=points, faces=np.concatenate([cut, cut + count]), named={"corner of the mouth": np.array([0.3, -0.47, -0.99]), "where the lips meet": np.array([0, -0.5, -0.955]),
                                                                                                         "under the nose": np.array([0, -0.5, -0.5]), "edge of the lower lip": np.array([0, -0.5, -1.4])})
    shares, heights, _ = face.meeting(mouth)
    assert np.abs(heights - line(0.3 * shares)).max() < 0.012, np.abs(heights - line(0.3 * shares)).max()
    hollow = points.copy()
    hollow[:count, 1] += 0.05 * np.exp(-((points[:count, 2] - line(points[:count, 0]) - 0.06) / 0.01) ** 2)
    found = face.meeting(SimpleNamespace(points=hollow, faces=mouth.faces, named=mouth.named))[1]
    assert np.abs(found - line(0.3 * shares)).max() < 0.012, (found - line(0.3 * shares)).round(3)
    step = face.groove(mouth)
    back = step[:, 1]
    assert not step[:, 0].any() and not step[len(skin):, 2].any()
    # What is taken off or given besides is what the lips are evened out by across: here, where they have no folds, next to nothing.
    even = 0.004
    assert 0.8 * face.GROOVE < back.max() <= face.GROOVE + even and back.min() >= -even and not back[len(skin):].any()
    x, over = skin[:, 0], skin[:, 2] - line(skin[:, 0])
    into = back[:len(skin)] > even
    assert np.abs(x[into]).max() <= 0.3 * face.GROOVE_LEFT[-1][0] and over[:count][into[:count]].max() < face.GROOVE_REACH[0] + 0.012 and over[count:][into[count:]].min() > -face.GROOVE_REACH[1] - 0.012
    past, middle = np.concatenate([over[:count] < -0.01, over[count:] > 0.01]), np.abs(x) < 0.1
    assert back[:len(skin)][past & middle].min() > 0.8 * face.GROOVE, back[:len(skin)][past & middle].min()
    deepest = np.array([back[:len(skin)][np.abs(np.abs(x) - aside) < 0.008].max() for aside in (0, 0.15, 0.285)])
    assert (np.diff(deepest) < 1e-4).all() and deepest[1] > 0.9 * face.GROOVE and deepest[2] < 0.5 * face.GROOVE, deepest
    twice = SimpleNamespace(**{**vars(mouth), "points": np.concatenate([points, skin])})
    assert np.array_equal(face.groove(twice)[len(points):], step[:len(skin)])
    # The points where the front of a lip ends go up and down in the meshes: every other one of a row is a little higher here. The groove turns them in at one height.
    torn, row = points.copy(), np.flatnonzero(np.abs(over[:count]) < 1e-6)
    torn[row[::2], 2] += 0.012
    step = face.groove(SimpleNamespace(**{**vars(mouth), "points": torn}))
    high = lambda some: (some[row, 2] - line(x[row]))[np.abs(x[row]) < 0.2]
    assert np.abs(np.diff(high(torn))).max() > 0.007 and np.abs(np.diff(high(torn + step))).max() < 0.002, (high(torn).round(4), high(torn + step).round(4))
    # Folds that run up and down over a lip go, and the roll of the lip stays.
    front = (over[:count] > 0.03) & (over[:count] < 0.2) & (np.abs(x[:count]) < 0.2)
    folded, wave = points.copy(), 0.008 * np.sin(2 * np.pi * x[:count] / 0.07)
    folded[:count, 1] += wave
    left = (folded + face.groove(SimpleNamespace(**{**vars(mouth), "points": folded})) - points - step_plain(mouth, points))[:count, 1]
    assert np.abs(left[front]).max() < 0.35 * np.abs(wave[front]).max(), f"of folds {np.abs(wave[front]).max():.4f} deep {np.abs(left[front]).max():.4f} are left"


def step_plain(mouth, points):
    return face.groove(SimpleNamespace(**{**vars(mouth), "points": points}))


def lip_sheets(line, over, under):
    """Two plain sheets that end near the height `line`: the front of an upper lip and that of a lower one, .02 behind it. `over`, `under`: from where to where each goes, against the line.
    Gives their points and the triangles of each."""
    across, count = np.linspace(-0.4, 0.4, 21), 21
    points, lips = [], []
    for (first, last), back in ((over, 0.0), (under, 0.02)):
        x, up = (grid.ravel() for grid in np.meshgrid(across, np.arange(first, last + 1e-9, 0.02)))
        spot = sum(map(len, points)) + np.arange(len(x)).reshape(-1, count)
        a, b, c, d = spot[:-1, :-1].ravel(), spot[:-1, 1:].ravel(), spot[1:, 1:].ravel(), spot[1:, :-1].ravel()
        points.append(np.stack([x, np.full(len(x), back - 0.5), line + up], axis=1))
        lips.append(np.concatenate([np.stack([a, c, b], axis=1), np.stack([a, d, c], axis=1)]))
    return np.concatenate(points), lips


def test_the_end_of_the_upper_lip():
    """It is found as the lowest place where one sees the upper lip from in front: also where the thin top of the lower one comes through it higher up. Where the upper lip goes on down
    past where it is looked for, or there is none, nothing is told."""
    skin, lips = lip_sheets(-0.95, (0.0, 0.3), (-0.3, 0.04))
    spots, high = np.array([0.0, 0.11, 0.25, 0.6]), np.array([-0.94, -0.955, -0.95, -0.95])
    found = face.seen_between(skin, lips, spots, high)
    assert np.abs(found[:3, 2] + 0.95).max() < 1.1 * face.RIM_SEEN[1] and np.isnan(found[3]).all(), found
    through = skin.copy()
    top = np.unique(lips[1])
    top = top[(np.abs(skin[top, 0]) < 0.05) & (skin[top, 2] > -0.93 + 1e-6)]
    through[top, 1] -= 0.04
    assert np.abs(face.seen_between(through, lips, spots, high)[:3, 2] + 0.95).max() < 1.1 * face.RIM_SEEN[1]
    assert np.isnan(face.seen_between(skin, lips, spots[:1], np.array([-0.8]))).all()


def test_the_inner_side_of_a_lip_stays_behind_it():
    """What lies a little behind the front of its own lip is told to go back until the lip is as thick as it has to be; the front itself, the edge where the lips meet and the wall of the
    mouth far behind are not."""
    skin, lips = lip_sheets(-0.95, (0.0, 0.3), (-0.3, 0.0))
    count, sides = len(skin), []
    for lip in lips:
        sides.append(np.concatenate([lip, lip + count, lip + 2 * count]))
    points = np.concatenate([skin, skin + (0, 0.01, 0), skin + (0, 0.3, 0)])
    lying, corners, shares, more = face.lined_by(points, sides, lambda aside: np.full_like(aside, -0.95))
    assert len(lying) and (lying >= count).all() and (lying < 2 * count).all()
    front = (points[corners] * shares[:, :, None]).sum(axis=1)
    assert np.abs(front - points[lying] + (0, 0.01, 0)).max() < 1e-6
    off = np.abs(points[lying, 2] + 0.95)
    assert np.abs(more[off > face.LIP_THICK[2] + 1e-6] - (face.LIP_THICK[0] - 0.01)).max() < 1e-6 and not more[off < face.LIP_THICK[1] - 1e-6].any() and more.min() >= 0


def test_nostrils_are_drawn():
    """Under a nose that is closed there are two places for the nostrils first, flat on the skin, and then two holes, as deep and as far out as they were asked for, one the mirror of the
    other; the skin round them is not folded, beyond it nothing moves, and to be opened moves nothing but what lies within the rim."""
    rings, turns = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.3, 1.6, 2.0, 2.4, 2.8]) * face.NOSTRIL_RIM, np.radians(np.arange(0, 360, 20))
    named = {"foot of the wing": np.array([0.2, -0.55, -0.6]), "under the nose": np.array([0, -0.6, -0.62]), "tip of the nose": np.array([0, -0.8, -0.5])}
    points, spots, cut, ends = [], [], [], []
    on_map, on_rim, end = zip(*face.NOSTRIL_ROUND)
    for (u, v), side, up in zip(face.NOSTRILS, (1, -1), (1, -1)):
        first = len(points)
        for far in rings:
            for turn in turns:
                spots.append((u - far * np.cos(turn), v + up * far * np.sin(turn)))
                # Where the map's directions lie under the nose: the front, the side of the wing, the back, the middle.
                degrees = np.degrees(turn) if np.degrees(turn) < on_map[-1] else np.degrees(turn) - 360
                way = np.radians(np.interp(degrees, on_map, on_rim))
                ends.append(np.interp(degrees, on_map, end) / face.NOSTRIL_RIM)
                points.append((side * (0.1 + 12 * far * np.sin(way)), -0.61 - 14 * far * np.cos(way), -0.6 - 0.1 * (0.1 + 12 * far * np.sin(way))))
        for ring in range(len(rings) - 1):
            a = first + ring * len(turns) + np.arange(len(turns))
            b = first + ring * len(turns) + (np.arange(len(turns)) + 1) % len(turns)
            cut += [np.stack([a, a + len(turns), b], axis=1), np.stack([b, a + len(turns), b + len(turns)], axis=1)]
    points, spots, cut = np.array(points), np.array(spots), np.concatenate(cut)
    flat = points + face.new_nostrils(points, spots, named)
    now = flat + face.holes(flat, spots, named)
    half, far = len(points) // 2, np.hypot(*(spots - np.repeat(face.NOSTRILS, len(points) // 2, axis=0)).T) / face.NOSTRIL_RIM
    within = flat[far < 0.99]
    assert np.abs(within[:, 2] + 0.6 + 0.1 * np.abs(within[:, 0])).max() < 0.01, "flat on the skin until it is opened"
    assert (now == flat)[far > 0.999].all() and (now[:, :2] == flat[:, :2]).all()
    assert np.allclose(now[:half] * (-1, 1, 1), now[half:], atol=1e-6)
    roof, rim = now[:half][far[:half] < 0.3], now[:half][np.abs(far[:half] - 1) < 0.01]
    long = 0.2
    assert abs((roof[:, 2].min() - rim[:, 2].max()) - face.NOSTRIL_DEEP * long) < 0.03, "as deep as asked for"
    assert abs(rim[:, 0].mean() - face.NOSTRIL_AT[0] * 0.2) < 0.01 and abs(np.ptp(rim[:, 1]) - 2 * face.NOSTRIL_SIZE[1] * long) < 0.01 and abs(np.ptp(rim[:, 0]) - 2 * face.NOSTRIL_SIZE[0] * 0.2) < 0.012, rim.round(3)
    assert (far >= ends).sum() > 40 and np.abs(now - points)[far >= ends].max() < 1e-9
    area = lambda some: np.linalg.det(np.stack([some[cut[:, 1], :2] - some[cut[:, 0], :2], some[cut[:, 2], :2] - some[cut[:, 0], :2]], axis=1))
    skin = (far[cut].min(axis=1) > 0.99) & (np.abs(area(points)) > 1e-9)
    assert (area(points)[skin] * area(now)[skin] > 0).all(), "the skin round a nostril is not folded"


def test_the_two_sides_of_a_seam_are_one():
    """Points at one place get one number whatever the last figure of theirs is, and others their own."""
    rng = np.random.default_rng(3)
    points = np.array([(a, b, c) for a in range(6) for b in range(6) for c in range(6)]) * 0.013 + 1e-4 * 2
    twice = np.concatenate([points, points + rng.uniform(-2e-6, 2e-6, points.shape)])
    place = face.as_one(twice)
    assert (place[:len(points)] == place[len(points):]).all() and len(np.unique(place)) == len(points)


def test_a_sheet_bends_as_little_as_it_can():
    """A skin as a thin sheet: a step that is the same everywhere or grows evenly costs nothing but at the border; pushed at one point it goes along softly, most of all there, and the
    border and its slope stay."""
    side = 15
    points = np.array([(x, y, 0.0) for y in range(side) for x in range(side)]) * 0.1
    corner = np.array([y * side + x for y in range(side - 1) for x in range(side - 1)])
    faces = np.concatenate([np.stack([corner, corner + 1, corner + side], axis=1), np.stack([corner + 1, corner + side + 1, corner + side], axis=1)])
    inner = (points[:, :2] > 0.15).all(axis=1) & (points[:, :2] < 1.25).all(axis=1)
    free = np.flatnonzero(inner)
    rows, slope, lies = face.bending(points, faces, free)
    deep = np.isin(rows, np.flatnonzero((points[:, :2] > 0.35).all(axis=1) & (points[:, :2] < 1.05).all(axis=1)))
    for step in (np.ones(len(points)), points[:, 0], points[:, 1] - 2 * points[:, 0]):
        assert np.abs((slope @ step[free])[deep]).max() < 1e-6 * max(np.abs(slope).max(), 1)
    assert np.abs(lies[deep]).max() < 1e-9, "a flat skin has no bend of its own"
    push = np.zeros(len(free))
    push[np.flatnonzero(free == side * 7 + 7)] = 1.0
    step = np.zeros(len(points))
    step[free] = np.linalg.solve(slope.T @ slope, push)
    step = (step / step.max()).reshape(side, side)
    assert step.argmax() == side * 7 + 7 and (np.diff(step[7, 7:]) <= 1e-9).all() and step[7, 8] > 0.8, step[7].round(2)
    assert step[7, 2] < 0.6 * (step[7, 3] - step[7, 2]) and np.allclose(step, step[::-1, ::-1], atol=1e-4), (step[7].round(3), "the slope along the border stays")


def with_a_fine_nose(some, middle=(0, -0.45, -0.6), wide=(0.42, 0.45, 0.45)):
    """The same face with the triangles about its nose (or another place) cut in four, twice, as fine as a head is there. The points it had keep their numbers."""
    points, faces = some.points, some.faces
    for _ in range(2):
        near = (np.abs(points[faces].mean(axis=1) - middle) < wide).all(axis=1)
        corners = faces[near]
        pairs, which = np.unique(np.sort(np.concatenate([corners[:, (0, 1)], corners[:, (1, 2)], corners[:, (2, 0)]]), axis=1), axis=0, return_inverse=True)
        (one, two, three), (a, b, c) = len(points) + which.reshape(3, -1), corners.T
        points = np.concatenate([points, face.halved(points, face.upright(points, faces), pairs)])
        faces = np.concatenate([faces[~near], *(np.stack(cut, axis=1) for cut in ((a, one, three), (one, b, two), (three, two, c), (one, two, three)))])
    return face.Face(points, faces, PLACES, some.ears)


def test_the_small_forms_of_the_nose():
    """A nose that is fuller at its wings and flatter on its ridge than ours is met by the rule that has the nose alone; nothing beyond it moves, both sides stay the same, and no triangle
    is turned over."""
    mine, other = (with_a_fine_nose(somebody(tip=0.40, nose=-0.75, mouth=-1.12, chin=-1.72)) for _ in range(2))
    out = face.upright(other.points, other.faces)
    for name, much in (("wing of the nose", 0.03), ("bridge of the nose", -0.02)):
        for spot in other.at[name]:
            other.points = other.points + out * (much * np.exp(-((other.points - spot) ** 2).sum(axis=1) / 0.1 ** 2))[:, None]
    other.read()
    want = other.measures()
    before, was = mine.points.copy(), mine.measures()
    step = face.fine(mine, want)
    now, names = mine.measures(), [name for name, *_ in mine.lines if name.startswith(("fine", "nose", "ridge of the nose"))]
    off = lambda has: np.array([min(abs(has["far"][name] - want["far"][name]), 0.05) for name in names if all(np.isfinite(some["far"][name]) for some in (was, now, want))])
    assert len(off(now)) > 12 and off(was).mean() > 0.005 and off(now).mean() < 0.35 * off(was).mean(), (off(was).round(3), off(now).round(3))
    assert max(np.linalg.norm(now["named"][name] - want["named"][name]) for name in ("wing of the nose", "tip of the nose", "bridge of the nose")) < 0.006
    assert np.allclose(mine.points, before + step)
    foot, bridge = mine.named["foot of the wing"], mine.named["bridge of the nose"]
    beyond = (np.abs(before[:, 0]) > foot[0] + face.FINE_PIECE[0] + 0.02) | (before[:, 2] > bridge[2] + face.FINE_PIECE[3] + 0.02) | (before[:, 2] < mine.named["edge of the upper lip"][2])
    assert beyond.sum() > 1000 and np.abs(step[beyond]).max() < 1e-9 and 0.001 < np.abs(step).max() < 0.12
    ring = mine.points[:SKIN].reshape(STEPS, AROUND, 3)
    assert np.allclose(ring[:, 1:], ring[:, 1:][:, ::-1] * (-1, 1, 1), atol=2e-3)
    way = lambda points: np.cross(points[mine.faces[:, 1]] - points[mine.faces[:, 0]], points[mine.faces[:, 2]] - points[mine.faces[:, 0]])
    assert ((way(before) * way(mine.points)).sum(axis=1) >= 0).all()


def with_lips(some):
    """The same face with a mouth: cut open along the line where the lips meet, and what is over and under the cut goes on into the mouth, a hair apart. Gives it and the pairs of points
    along the cut (over it, under it), from one corner to the other."""
    meet, corner = some.named["where the lips meet"], some.named["corner of the mouth"]
    fine = with_a_fine_nose(some, meet, (corner[0] + 0.25, 0.5, 0.3))
    points, faces = fine.points, fine.faces.copy()
    cut = np.flatnonzero((np.abs(points[:, 2] - meet[2]) < 2e-3) & (np.abs(points[:, 0]) < corner[0] - 0.01) & (points[:, 1] < 0.3))
    cut = cut[points[cut, 0].argsort()]
    twin = np.arange(len(points))
    twin[cut] = len(points) + np.arange(len(cut))
    under = points[faces][:, :, 2].mean(axis=1) < meet[2]
    faces[under] = twin[faces[under]]
    points = np.concatenate([points, points[cut]])
    hair = np.array([0, 0, 0.002])
    for lip, side in ((cut, 1), (twin[cut], -1)):
        points[lip] += side * hair
        before = lip
        for _ in range(3):
            lining = len(points) + np.arange(len(lip))
            points = np.concatenate([points, points[before] + (0, 0.05, 0)])
            faces = np.concatenate([faces, np.stack([before[:-1], before[1:], lining[:-1]], axis=1), np.stack([before[1:], lining[1:], lining[:-1]], axis=1)])
            before = lining
    return face.Face(points, faces, PLACES, some.ears), np.stack([cut, twin[cut]], axis=1)


def test_the_small_forms_of_the_mouth():
    """Lips that are fuller than ours and meet in another bow are met by the rule that has the mouth alone. What lay on each other still does, the line where the lips meet is even though its
    points went up and down, nothing beyond the mouth moves, both sides stay the same, and no triangle is turned over."""
    person = dict(tip=0.40, nose=-0.75, mouth=-1.12, chin=-1.72)
    (mine, pairs), (other, _) = (with_lips(somebody(**person)) for _ in range(2))
    corner, low = other.named["corner of the mouth"], other.named["front of the lower lip"]
    front = other.points[:, 1] < 0.1
    fuller = np.exp(-(((other.points - low) / (0.25, 0.3, 0.08)) ** 2).sum(axis=1))
    bow = 0.02 * np.cos(np.pi / 2 * np.clip(other.points[:, 0] / corner[0], -1, 1)) ** 2 * np.exp(-((other.points[:, 2] - corner[2]) / 0.12) ** 2)
    other.points = other.points + front[:, None] * np.stack([0 * bow, -0.03 * fuller, bow], axis=1)
    other.read()
    # Along the line the points go up and down, from one to the next as far apart as those of the cast are.
    mine.points[pairs] += 0.006 * (1 + np.cos(np.pi * mine.points[pairs[:, 0], 0] / 0.05))[:, None, None] * (0, 0, 1.0)
    mine.read()
    want = other.measures()
    want["meets"] = corner[2] + 0.02 * np.cos(np.pi / 2 * np.array(face.MEETS)) ** 2
    before, was = mine.points.copy(), mine.measures()
    step = face.fine(mine, want, "mouth")
    now, names = mine.measures(), [name for name, *_ in mine.lines if name.startswith(("fine lip", "lip", "over the lip"))]
    off = lambda has: np.array([min(abs(has["far"][name] - want["far"][name]), 0.05) for name in names if all(np.isfinite(some["far"][name]) for some in (was, now, want))])
    assert len(off(now)) > 9 and off(was).mean() > 0.004 and off(now).mean() < 0.35 * off(was).mean(), (off(was).round(4), off(now).round(4))
    assert np.allclose(mine.points, before + step)
    apart = lambda points: np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)
    assert np.abs(apart(mine.points) - apart(before)).max() < 0.002, "a mouth that was shut is shut"
    # Even is the line one sees: the lower end of the upper lip, from in front.
    spots = np.linspace(-0.9, 0.9, 37) * corner[0]
    line = face.meets_at(want)(np.abs(spots) / corner[0])
    off_it = lambda points: face.seen_between(points, mine.lips, spots, line)[:, 2] - line
    # Told from the middle to seven tenths of the way to the corner, to a step or two of what one looks in (RIM_SEEN). The skin beyond the cut holds the last bit: there it comes nearer and no more.
    inner = np.abs(spots) < 0.72 * corner[0]
    uneven = lambda points, some: np.ptp(off_it(points)[some & np.isfinite(off_it(points))])
    assert np.isfinite(off_it(mine.points)).mean() > 0.9 and uneven(before, inner) > 0.01 and uneven(mine.points, inner) < 0.0055, (uneven(before, inner), uneven(mine.points, inner))
    ends = lambda points: np.nanmax(np.abs(off_it(points)[~inner]))
    assert ends(mine.points) < 0.8 * ends(before), (ends(before), ends(mine.points))
    aside, back, over, below = face.FINE_MOUTH
    beyond = (np.abs(before[:, 0]) > corner[0] + aside + 0.02) | (before[:, 2] > mine.named["under the nose"][2] - over + 0.02) | (before[:, 2] < mine.named["fold under the lip"][2] - below - 0.02)
    assert beyond.sum() > 1000 and np.abs(step[beyond]).max() < 1e-9 and 0.005 < np.abs(step).max() < 0.08
    ring = mine.points[:SKIN].reshape(STEPS, AROUND, 3)
    assert np.allclose(ring[:, 1:], ring[:, 1:][:, ::-1] * (-1, 1, 1), atol=2e-3)
    way = lambda points: np.cross(points[mine.faces[:, 1]] - points[mine.faces[:, 0]], points[mine.faces[:, 2]] - points[mine.faces[:, 0]])
    assert ((way(before) * way(mine.points)).sum(axis=1) >= 0).all()


EAR = np.array([0.10, -0.52, 0.80, 1.24, 0.95, 0.30, 0.14, 0.17, 0.21, 0.28, 0.30, 0.27, 0.24, 0.23])


def skin_for_an_ear():
    """The skin an ear is drawn on, plain: rings about the middle of the ear on the map, out to where the head stays (spots on the map, places, triangles, how far out the head is)."""
    far, count = np.linspace(0.05, 2.7, 60), 48
    turn = np.radians(np.arange(count) * 360 / count)
    spots = np.stack([np.outer(far, np.cos(turn)), np.outer(far, np.sin(turn))], axis=2).reshape(-1, 2)
    places = np.array([(EAR[2] + EAR[3]) / 2, (EAR[0] + EAR[1]) / 2]) + spots * (0.22, 0.30)
    side = lambda some: 0.95 - 0.2 * (some[:, 0] - 1.0) - 0.05 * some[:, 1]
    ring, step = (np.arange(len(far) - 1)[:, None] * count + np.arange(count)).ravel(), (np.arange(len(far) - 1)[:, None] * count + (np.arange(count) + 1) % count).ravel()
    return spots, np.column_stack([side(places), places]), np.concatenate([np.stack([ring, ring + count, step], axis=1), np.stack([step, ring + count, step + count], axis=1)]), side


def test_an_ear_is_drawn_round():
    """The new ear is as high, as wide and as far off the head as it was asked for, whatever lay there; nothing of it is inside the head, seen from the side its front does not fold, and the
    skin beyond it stays."""
    spots, skin, faces, side = skin_for_an_ear()
    drawn, far = face.drawn_ear(skin, spots, side, EAR), np.hypot(*spots.T)
    assert np.isfinite(drawn).all() and np.array_equal(drawn[far >= 2], skin[far >= 2])
    off = drawn[:, 0] - side(drawn[:, 1:])
    assert off.min() > -1e-9 and off[far > 1.85].max() < 1e-6
    stands, out = drawn[off > face.EAR_OFF], off[off > face.EAR_OFF]
    assert np.allclose([stands[:, 2].max(), stands[:, 2].min(), stands[:, 1].min(), stands[:, 1].max()], EAR[:4], atol=0.03)
    level = (stands[:, 2] - EAR[1]) / (EAR[0] - EAR[1])
    for asked, wanted in zip(face.EAR_LEVELS, EAR[6:]):
        assert abs(out[np.abs(level - asked) < 0.04].max() - wanted) < 0.03, asked
    inside = faces[far[faces].max(axis=1) < 0.5]
    one, two = (drawn[inside[:, corner], 1:] - drawn[inside[:, 0], 1:] for corner in (1, 2))
    turned = one[:, 0] * two[:, 1] - one[:, 1] * two[:, 0]
    assert (turned > 0).all() or (turned < 0).all()


def test_both_ears_or_none():
    """The right ear is the left one in a mirror; a head with no ears on its map is left as it is."""
    spots, skin, _, _ = skin_for_an_ear()
    # More of the head round it, to tell how far out it is there.
    turn, far = (some.ravel() for some in np.meshgrid(np.radians(np.arange(0, 360, 6)), np.linspace(2.75, 3.9, 9)))
    more = np.column_stack([far * np.cos(turn), far * np.sin(turn)])
    spots, middle = np.concatenate([spots, more]), skin[:, 1:].mean(axis=0)
    places = np.concatenate([skin[:, 1:], middle + more * (0.22, 0.30)])
    left = np.column_stack([0.95 - 0.2 * (places[:, 0] - 1.0) - 0.05 * places[:, 1], places])
    none = np.full_like(spots, 9.0)
    points = np.concatenate([left, left * (-1, 1, 1)])
    step, count = face.new_ears(points, [np.concatenate([spots, none]), np.concatenate([none, spots])], EAR)
    assert count == 2 and np.abs(step).max() > 0.1
    assert np.allclose(step[len(left):], step[:len(left)] * (-1, 1, 1), atol=1e-9)
    assert face.new_ears(points, [np.concatenate([none, none])] * 2, EAR)[1] == 0


def test_where_an_ear_lies_on_the_map():
    """Of the corners of one place the one nearest to the ear counts, and on both sides back is back."""
    import toon_body

    (left, right), reach = np.array(toon_body.EARS), toon_body.EAR_REACH
    corners = np.array([left + (0, reach), left + (0.5, 0), left - (reach, 0), right - (0, reach)])
    assert np.allclose(face.on_the_ear(3, np.array([0, 0, 1, 2]), corners, 0)[:2], [(1, 0), (0, 1)], atol=1e-6)
    assert np.allclose(face.on_the_ear(3, np.array([0, 0, 1, 2]), corners, 1)[2], (1, 0), atol=1e-6)


def test_an_edge_is_halved_on_the_round():
    """The new point of an edge lies on the ball its ends lie on, and on a plane where the skin is one."""
    rng = np.random.default_rng(4)
    normals = rng.normal(size=(40, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    near = normals + 0.2 * np.cross(normals, rng.normal(size=(40, 3)))
    normals = np.concatenate([normals, near / np.linalg.norm(near, axis=1, keepdims=True)])
    ends = np.column_stack([np.arange(40), np.arange(40, 80)])
    chord = np.linalg.norm(normals[ends].mean(axis=1), axis=1)
    found = np.linalg.norm(face.halved(normals * 1.3, normals, ends), axis=1) / 1.3
    assert np.abs(found - 1).max() < 0.1 * np.abs(chord - 1).max() and np.abs(chord - 1).max() > 0.02
    # And what is taken for upright on a ball of triangles is upright on it.
    points, faces = head()
    ball = points - points.mean(axis=0)
    ball /= np.linalg.norm(ball, axis=1, keepdims=True)
    used = np.unique(faces)
    assert np.percentile((np.abs(face.upright(ball, faces)) * np.abs(ball)).sum(axis=1)[used], 5) > 0.99
    flat = rng.normal(size=(6, 3)) * (1, 1, 0)
    assert np.allclose(face.halved(flat, np.tile([0.0, 0.0, 1.0], (6, 1)), np.array([(0, 1), (2, 5)])), flat[[[0, 1], [2, 5]]].mean(axis=1))


def test_the_jaw_is_made_finer():
    """Chin, jaw and cheeks get new points where their edges cut a corner off the round, and those lie on it. The places of the jaw are wholly of it; nose, lips, eyes and throat are not at all.
    On the skull every long edge is halved, however flat it lies."""
    some = somebody()
    much = lambda name: face.jaw_share(some.named, some.named[name][None])[0]
    assert all(much(name) > 0.99 for name in face.JAW_LINE), {name: much(name) for name in face.JAW_LINE}
    others = "tip of the nose", "where the lips meet", "front of the lower lip", "corner of the mouth", "top of the eye", "outer corner of the eye", "throat"
    assert not any(much(name) for name in others), {name: much(name) for name in others}
    points, faces = head()
    ball = points - points.mean(axis=0)
    ball /= np.linalg.norm(ball, axis=1, keepdims=True)
    ends = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    ends = ends[np.linalg.norm(ball[ends[:, 0]] - ball[ends[:, 1]], axis=1) > 1e-6]
    none, jaw = np.zeros(len(ball)), np.where(ball[:, 2] < -0.3, 1.0, 0.0)
    chosen, places = face.coarse(1.2 * ball, ball, ends, none, jaw)
    middles = 1.2 * ball[ends].mean(axis=1)
    off = 1.2 - np.linalg.norm(middles, axis=1)
    assert (jaw[ends[chosen]] == 1).all() and off[chosen].min() > 0.8 * face.JAW_OFF
    left = np.setdiff1d(np.flatnonzero((jaw[ends] == 1).all(axis=1)), chosen)
    assert len(chosen) > 20 and off[left].max(initial=0) < 1.2 * face.JAW_OFF, (len(chosen), off[left].max(initial=0))
    assert np.abs(np.linalg.norm(places, axis=1) - 1.2).max() < 0.15 * off[chosen].max()
    # Half of the jaw, half of the rest: only half as far out.
    half, between = face.coarse(1.2 * ball, ball, ends, none, 0.5 * jaw)
    assert np.array_equal(half, chosen) and np.allclose(between - middles[chosen], (places - middles[chosen]) / 2)
    long = np.linalg.norm(1.2 * (ball[ends[:, 0]] - ball[ends[:, 1]]), axis=1) > face.ROUND_EDGE
    assert np.array_equal(face.coarse(1.2 * ball, ball, ends, none + 1, none)[0], np.flatnonzero(long)) and long.any() and not long.all()


def test_the_roll_of_a_lip():
    """The upright folds where the upper lip rolls in go, what lines it goes along under it, and what lies at the line where the lips meet, or belongs to the lower one, stays."""
    aside, turns = np.linspace(-0.24, 0.24, 41), np.radians(np.arange(-70, 141, 7.0))
    x, turn = (some.ravel() for some in np.meshgrid(aside, turns, indexing="ij"))
    plain = 0.05 + 0.01 * np.cos(turn) - 0.1 * x ** 2
    folds = 0.005 * np.sin(60 * x)
    axis = np.array(face.ROLL_AXIS)
    points = np.concatenate([np.stack([x, axis[1] - far * np.cos(turn), axis[0] - far * np.sin(turn)], axis=1) for far in (plain + folds, plain + folds - 0.02)])
    corner = lambda row, column: row * len(turns) + column
    faces = np.array([some for row in range(len(aside) - 1) for column in range(len(turns) - 1) for some in (
        (corner(row, column), corner(row, column + 1), corner(row + 1, column)), (corner(row + 1, column), corner(row, column + 1), corner(row + 1, column + 1)))])
    if face.upright(points, faces)[corner(20, 10)] @ (points[corner(20, 10)] - (0, axis[1], axis[0])) < 0:
        faces = faces[:, ::-1]
    faces, place, share = np.concatenate([faces, faces + len(x)]), np.arange(len(points)), np.abs(points[:, 0]) / 0.3
    even = np.concatenate([np.stack([x, axis[1] - far * np.cos(turn), axis[0] - far * np.sin(turn)], axis=1) for far in (plain, plain - 0.02)])
    assert np.abs(face.rolled(even, faces, np.ones(len(even), int), even[:, 2], even[:, 1], share, place)).max() < 0.002, "a lip without folds keeps its form"
    step = face.rolled(points, faces, np.ones(len(points), int), points[:, 2], points[:, 1], share, place)
    far = np.hypot(*(points + step - (0, axis[1], axis[0]))[:, 1:].T)
    whole = (np.degrees(turn) > -10) & (np.degrees(turn) < 95) & (share[:len(x)] < 0.6) & (points[:len(x), 2] > 0.02)
    assert whole.sum() > 100 and np.abs(far[:len(x)] - plain)[whole].max() < 0.0015 < 0.004 < np.abs(folds[whole]).max()
    assert np.allclose(step[:, 0], 0) and (far[:len(x)] - far[len(x):])[whole].min() > 0.012, "the lining stays under the skin"
    assert np.abs(step).max() <= face.ROLL_MOST + 1e-9 and np.allclose(step[points[:, 2] < face.ROLL_FROM[0]][:, 1:], 0, atol=0.004)
    assert not face.rolled(points, faces, -np.ones(len(points), int), points[:, 2], points[:, 1], share, place).any()


def test_who_has_no_measures():
    """Without the table, or for somebody who is not in it, there is nothing to go to and the eyes keep their look; with it the opening is that of the person."""
    look, scene = {"inner": (-0.2, 0.0), "outer": (0.3, 0.0), "top": (0.1, 0.0), "foot": (-0.1, 0.0), "brow": 1}, SimpleNamespace(name="rio-nobody", person="rio-nobody")
    kept = sys.modules.get("toon_shape_rio")
    try:
        sys.modules["toon_shape_rio"] = None
        assert face.wanted_of("rio-nobody") is None and face.table_of("BODIES", "rio-nobody") is None and face.eyes_of(scene, look) is look
        table = sys.modules["toon_shape_rio"] = ModuleType("toon_shape_rio")
        measures = somebody().measures()
        table.FACES = {"rio-nobody": {"named": {name: tuple(spot) for name, spot in measures["named"].items()}, "far": measures["far"], "meets": tuple(measures["meets"]), "edge": tuple(measures["edge"]), "ear": tuple(measures["ear"])}}
        assert face.wanted_of("rio-somebody-else") is None and face.table_of("BODIES", "rio-nobody") is None
        got, spot = face.eyes_of(scene, look), measures["named"]["inner corner of the eye"]
        assert np.allclose(got["inner"], (spot[0] - 0.5, spot[2]), atol=1e-4) and got["brow"] == 1 and look["inner"] == (-0.2, 0.0)
        assert np.isclose(got["top"][0], measures["named"]["top of the eye"][2]) and got["top"][1:] == look["top"][1:]
        assert np.allclose(face.wanted_of("rio-nobody")["edge"], measures["edge"]) and "fold" not in got
        # The fold of the lid as it was measured, but no higher than a lid is laid.
        look["fold"] = (0.046, 0.007, 0.044, 0.0012)
        assert face.eyes_of(scene, look)["fold"] == look["fold"]
        for told, laid in ((0.06, 0.06), (0.14, face.FOLD_MOST)):
            table.FACES["rio-nobody"]["fold"] = told
            assert face.eyes_of(scene, look)["fold"] == (laid, *look["fold"][1:])
    finally:
        sys.modules.pop("toon_shape_rio", None)
        if kept is not None:
            sys.modules["toon_shape_rio"] = kept


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            if len(sys.argv) < 2 or name in sys.argv[1:]:
                test()
                print("ok", name, flush=True)
