"""The smile of the pilot (`tools/toon_smile.py`): run with `python tests/test_toon_smile.py`, no Blender needed.

On a made-up face whose mouth is known, for it is written here: two lips that meet on a bow, their lining behind them, two rows of teeth,
two eyes. The mouth is found; a smile takes its corners out, up and back by the table on a face of any size; each side is the mirror of
the other and leaves it alone; the lips stay shut and nothing folds, crosses or comes through; the lower lid slides on its globe and the
upper one stays; a squint leaves the mouth alone. The shapes of speech do what the tables say: a round hole, lips that stay closed, a sad
mouth with no fold; a lining cut from the lips is sewn to them; the lips close in the middle; the teeth are one even band of one light
colour, behind the lips in every key and in the sums of keys speech is made of. The same in Blender, on a whole character, is in
`test_toon_smile_scene.py`."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
import toon_smile  # noqa: E402

# In eye distances: half the mouth, how high it is in the middle and how much its corners are higher, the chin, the tip of the nose, a globe.
HALF, HIGH, BOW, CHIN, NOSE, RADIUS = 0.32, -0.80, 0.30, -1.30, -0.45, 0.30
CELL = 0.04
BOTH = ("mouthSmileRight", "mouthSmileLeft")


def line(x):
    return HIGH + BOW * np.minimum(np.abs(x), HALF) ** 2


def front(x, z):
    """The face: round from side to side, a little from the brow to the chin."""
    return -0.45 + 0.5 * x ** 2 + 0.08 * (z + 0.7) ** 2


def made_face(unit=0.08, middle=(0.01, -0.02, 1.5), groove=0.0):
    """A face in metres. The skin is one sheet, cut from corner to corner of the mouth; behind each lip a sheet of lining goes up or down inside. `groove` is
    how deep a short tuck beside each corner is."""
    across = np.arange(-27, 28) * CELL
    rows_over = [(HIGH + 0.02 + CELL * step) for step in range(32, 0, -1)]
    rows_under = [(HIGH - 0.02 - CELL * step) for step in range(1, 13)]
    points, skin_rows = [], []

    def row(heights, lining=False):
        start = len(points)
        points.extend(np.stack([across, front(across, heights) + 0.07 * lining, heights], axis=1))
        return np.arange(start, start + len(across))

    bend = line(across) - HIGH
    fade = lambda z: np.clip(1 - abs(z - HIGH) / 0.4, 0, 1)  # the rows over and under the mouth bend with it, less and less
    for z in rows_over:
        skin_rows.append(row(z + bend * fade(z)))
    upper = row(line(across))
    lower = row(line(across) - 0.002)
    outside = np.abs(across) >= HALF
    lower[outside] = upper[outside]
    under = [row(z + bend * fade(z)) for z in rows_under]
    faces = []

    def sheet(one, two, keep=None, turn=False):
        for k in range(len(one) - 1):
            if keep is None or (keep[k] and keep[k + 1]):
                quad = [one[k], two[k], two[k + 1], one[k + 1]]
                quad = quad[::-1] if turn else quad
                faces.extend([(quad[0], quad[1], quad[2]), (quad[0], quad[2], quad[3])])

    skin = skin_rows + [upper]
    for one, two in zip(skin[:-1], skin[1:]):
        sheet(one, two)
    for one, two in zip([lower] + under[:-1], under):
        sheet(one, two)
    first_lining, inside = len(points), np.abs(across) < HALF + 1e-9
    for lip, way in ((upper, 1), (lower, -1)):
        before = lip
        for step in range(1, 6):
            here = row(line(across) + way * CELL * step, lining=True)
            sheet(before, here, inside, turn=way > 0)
            before = here
    points = np.array(points)
    count = len(points)
    lining = np.arange(count) >= first_lining
    if groove:
        beside = np.abs(np.abs(points[:, 0]) - HALF - 0.02)
        points[:, 1] += groove * np.clip(1 - beside / 0.05, 0, 1) * np.exp(-((points[:, 2] - line(HALF)) / 0.03) ** 2) * ~lining
    # Only what a face stands on.
    used, faces = np.unique(np.array(faces), return_inverse=True)
    faces = faces.reshape(-1, 3)
    points, lining = points[used], lining[used]
    is_lower = np.isin(used, lower[~outside]) | (points[:, 2] < line(points[:, 0]) - 0.001)
    beyond = np.abs(points[:, 0]) >= HALF
    share = np.where(beyond, np.clip((line(points[:, 0]) + 0.1 - points[:, 2]) / 0.5, 0, 1), is_lower * np.maximum(np.sqrt(np.clip(1 - (points[:, 0] / HALF) ** 2, 0, 1)), np.clip((line(points[:, 0]) + 0.1 - points[:, 2]) / 0.5, 0, 1)))
    jaw = np.stack([0 * share, 0.02 * share, -0.2 * share], axis=1)
    edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    world = lambda places: np.asarray(places, float) * unit + np.asarray(middle, float)
    balls = [(world((side * 0.5, -0.5 * RADIUS, 0.0)), RADIUS * unit) for side in (-1, 1)]
    return SimpleNamespace(points=world(points), moves={"jawOpen": jaw * unit}, lining=lining, triangles=faces, edges=edges, balls=balls, middle=np.array(middle, float), unit=unit,
                           nose=world((0, -0.62, NOSE)), chin=world((0, -0.40, CHIN)))


def made_teeth(face, gap=0.016):
    """Two rows of teeth behind the lips of that face, boxes that stand `gap` apart, each row with its gum: (points in metres, triangles, what the jaw does, what each point is
    of: the number of its tooth, the lower row from 100 on, and the gums -1 and -2)."""
    points, faces, kind = [], [], []
    for low, (top, bottom) in enumerate(((HIGH + 0.09, HIGH - 0.03), (HIGH - 0.04, HIGH - 0.16))):
        for number in range(14):
            x = (number - 6.5) * 0.075
            y, start = -0.32 + 1.4 * x ** 2, len(points)
            points += [(x + a * (0.075 - gap) / 2, y + b * 0.02 + 2.8 * x * a * (0.075 - gap) / 2, z) for z in (bottom, top) for b in (-1, 1) for a in (-1, 1)]
            faces += [[start + corner for corner in face] for face in ((0, 1, 5), (0, 5, 4), (2, 6, 7), (2, 7, 3), (0, 4, 6), (0, 6, 2), (1, 3, 7), (1, 7, 5), (4, 5, 7), (4, 7, 6), (0, 2, 3), (0, 3, 1))]
            kind += [number + 100 * low] * 8
        root, start = (top if not low else bottom), len(points)
        across = np.linspace(-0.52, 0.52, 53)
        points += [(x, -0.325 + 1.4 * x ** 2, root + way) for way in (-0.02, 0.05) for x in across] if not low else [(x, -0.325 + 1.4 * x ** 2, root + way) for way in (-0.05, 0.02) for x in across]
        faces += [[start + corner for corner in face] for n in range(52) for face in ((n, n + 1, n + 54), (n, n + 54, n + 53))]
        kind += [-1 - low] * 106
    points, kind = np.array(points), np.array(kind)
    jaw = np.outer((kind >= 100) | (kind == -2), (0, 0.02, -0.18))
    return points * face.unit + face.middle, np.array(faces), jaw * face.unit, kind


FACE = made_face()
SPEECH = tuple(toon_smile.ROUND) + tuple(name + side for name in toon_smile.PULLED for side in (("Left", "Right") if name in ("mouthFrown", "mouthPress", "mouthStretch") else ("",)))
MOUTH, MOVES = toon_smile.renewed(FACE, BOTH + ("cheekSquintLeft", "cheekSquintRight") + SPEECH)


def at(face, points=None):
    return (np.asarray(face.points if points is None else points) - face.middle) / face.unit


def corner(face, side):
    """The place of the corner of the mouth on one side."""
    far = np.linalg.norm(at(face)[:, [0, 2]] - (side * HALF, line(HALF)), axis=1) + 9 * face.lining
    return int(far.argmin())


def lips(face):
    """The pairs of the places of the two lips that lie together."""
    here = at(face)
    upper = np.flatnonzero((np.abs(here[:, 2] - line(here[:, 0])) < 1e-6) & (np.abs(here[:, 0]) < HALF - 1e-6) & ~face.lining)
    lower = np.flatnonzero((np.abs(here[:, 2] - line(here[:, 0]) + 0.002) < 1e-6) & (np.abs(here[:, 0]) < HALF - 1e-6) & ~face.lining)
    assert len(upper) == len(lower) > 10
    return upper[np.argsort(here[upper, 0])], lower[np.argsort(here[lower, 0])]


def flat(points, triangles):
    a, b, c = points[triangles].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    size = np.linalg.norm(normal, axis=1)
    return normal / size[:, None], size / 2


def test_a_line_through_stops():
    stops = ((-1.0, 0.0), (0.0, 0.2), (0.5, 0.3), (1.0, 1.0), (1.5, 0.4), (2.0, 0.4))
    where, much = np.array(stops).T
    assert np.allclose(toon_smile.through(stops, where), much)
    assert np.allclose(toon_smile.through(stops, [-9.0, 9.0]), [0.0, 0.4])
    fine = np.linspace(-1, 2, 3001)
    drawn = toon_smile.through(stops, fine)
    for left, right, low, high in zip(where[:-1], where[1:], much[:-1], much[1:]):
        part = drawn[(fine >= left) & (fine <= right)]
        assert part.min() >= min(low, high) - 1e-9 and part.max() <= max(low, high) + 1e-9
    assert np.abs(np.diff(drawn, 2)).max() < 2e-5, "a line with a corner"


def test_the_mouth_is_found():
    for unit, middle in ((0.08, (0.01, -0.02, 1.5)), (0.05, (0, 0, 0)), (0.11, (0.2, 1.0, 1.7))):
        face = made_face(unit, middle)
        mouth = toon_smile.Mouth(face.points, face.moves["jawOpen"], face.lining, face.balls, face.middle, face.unit, face.nose, face.chin)
        assert HALF - 1.1 * CELL < mouth.half < HALF + 0.01, mouth.half  # the last point of a lip lies a cell from the corner
        assert abs(mouth.height(0) - HIGH) < 0.02 and abs(mouth.height(9.0) - line(9.0)) < 0.02
        assert abs(mouth.room - (-HIGH - RADIUS)) < 0.02 and abs(mouth.low - (HIGH - CHIN)) < 0.02
    still = {**FACE.moves, "jawOpen": np.tile((0.0, 0.0, -0.01), (len(FACE.points), 1))}
    try:
        toon_smile.renewed(SimpleNamespace(**{**vars(FACE), "moves": still}), BOTH)
    except ValueError:
        return
    raise AssertionError("a mouth was found where nothing opens")


def test_the_corners_go_out_up_and_back():
    for sex in ("female", "male"):
        out, back, up = toon_smile.PULL[sex]
        for unit in (0.06, 0.09):
            face = made_face(unit)
            moves = toon_smile.renewed(face, BOTH, sex)[1]
            for side, name in ((-1, "mouthSmileRight"), (1, "mouthSmileLeft")):
                step = moves[name][corner(face, side)] / unit
                assert abs(side * step[0] - out) < 0.25 * out, (sex, unit, step)
                assert abs(step[2] - up) < 0.25 * up, (sex, unit, step)
                assert 0.5 * back < step[1] < 2.0 * back, (sex, unit, step)


def test_each_side_by_itself():
    right, left = MOVES["mouthSmileRight"], MOVES["mouthSmileLeft"]
    here = at(FACE)
    assert np.abs(left[here[:, 0] < -0.7 * HALF]).max() < 1e-9, "the left half of the smile moves the right cheek"
    # The mirror of each place, by where it is.
    turned = here * (-1, 1, 1)
    twin = np.array([np.linalg.norm(here - place, axis=1).argmin() for place in turned])
    assert np.allclose(here[twin], turned, atol=1e-9)
    assert np.allclose(left[twin] * (-1, 1, 1), right, atol=1e-9)


def test_both_sides_add_up_in_one_bow():
    upper = lips(FACE)[0]
    line_now = (FACE.points + MOVES["mouthSmileRight"] + MOVES["mouthSmileLeft"])[upper]
    across, high = line_now[:, 0], line_now[:, 2]
    slope = np.diff(high) / np.diff(across)
    assert (np.diff(across) > 0).all()
    assert (np.diff(slope) > -1e-6).all(), "the line of a smile bends one way, from corner to corner"
    assert np.diff(slope).max() < 0.35, "a corner in the line of the mouth"


def test_the_lips_stay_shut_and_grow_thin():
    upper, lower = lips(FACE)
    both = MOVES["mouthSmileRight"] + MOVES["mouthSmileLeft"]
    for much in (0.4, 0.8, 1.0):
        gap = np.linalg.norm((FACE.points + much * both)[upper] - (FACE.points + much * both)[lower], axis=1) / FACE.unit
        assert gap.max() < 0.004, f"the lips part by {gap.max():.4f} of an eye distance"
    here, now = at(FACE), at(FACE, FACE.points + both)
    middle = np.abs(here[:, 0]) < 1e-9
    tall = lambda places: places[middle & ~FACE.lining & (np.abs(here[:, 2] - HIGH - 0.06) < 0.021), 2].max() - places[middle & ~FACE.lining & (np.abs(here[:, 2] - HIGH + 0.06) < 0.021), 2].min()
    assert 0.80 < tall(now) / tall(here) < 0.97, "the lips are not thinner"


def test_nothing_folds_and_the_lining_stays_behind():
    skin = ~FACE.lining[FACE.triangles].any(axis=1)
    normal, size = flat(FACE.points, FACE.triangles)
    for much, squint, most in ((0.4, 0, 25), (0.8, 0.4, 45), (1.0, 0, 60), (1.0, 1.0, 60)):  # the kit's turned faces beside the nose by over 110
        now = FACE.points + much * sum(MOVES[name] for name in BOTH) + squint * (MOVES["cheekSquintLeft"] + MOVES["cheekSquintRight"])
        after, tall = flat(now, FACE.triangles)
        turned = np.degrees(np.arccos(np.clip((normal * after).sum(axis=1), -1, 1)))[skin]
        assert turned.max() < most, f"a face of the skin turned by {turned.max():.0f} degrees at {much}, {squint}"
        assert (tall / size)[skin].min() > 0.33, "the skin is crushed"
        here = at(FACE, now)
        for one in np.flatnonzero(FACE.lining):
            off = here[~FACE.lining] - here[one]
            close = np.hypot(off[:, 0], off[:, 2]) < 0.06
            assert here[one, 1] > here[~FACE.lining][close, 1].min() + 0.02, "the lining came through"


def test_the_skin_slides_over_the_cheekbone():
    """Drawn straight up under a cheekbone that stays, the hollow of the cheek deepened into a band of shade. With no cheek pushed out and no dent, the skin over the lip
    lies after a smile where the face was before it."""
    bone = lambda x, z: front(x, z) - 0.25 * np.exp(-((np.abs(x) - 0.45) / 0.80) ** 2 - ((z - HIGH - 0.75) / 0.40) ** 2)
    face, places = made_face(), at(FACE)
    face.points = face.points + np.stack([0 * places[:, 0], bone(places[:, 0], places[:, 2]) - front(places[:, 0], places[:, 2]), 0 * places[:, 0]], axis=1) * face.unit
    off, still = {}, {"cheek": {"much": 0.0}, "dent": {"much": 0.0}, "lid": 0.0}
    for slides in (0.0, 1.0):
        was, toon_smile.SLIDES = toon_smile.SLIDES, slides
        try:
            moved = toon_smile.renewed(face, BOTH, look=still)[1]
        finally:
            toon_smile.SLIDES = was
        now = at(face, face.points + sum(moved.values()))
        cheek = ~face.lining & (places[:, 2] - line(places[:, 0]) > toon_smile.OFF_LIP[1]) & (np.abs(now - at(face)).max(axis=1) > 0.02)
        off[slides] = np.abs(now[cheek, 1] - bone(now[cheek, 0], now[cheek, 2])).max()
    assert off[1.0] < 0.006 and off[1.0] < 0.5 * off[0.0], f"the cheek stands {off} of an eye distance off the face it was"


def test_the_lower_lid_slides_on_its_globe():
    centre, radius = FACE.balls[1]
    turn = np.radians(np.arange(-70, 71, 5))
    lid = np.stack([0 * turn, -np.cos(turn), np.sin(turn)], axis=1) * 1.06 * radius + centre
    step = toon_smile.lid_up(MOUTH, lid, FACE.balls, 1, 0.03) * FACE.unit
    assert np.abs(step[turn > 0]).max() < 1e-12, "the upper lid moves"
    edge = np.argmin(np.abs(turn + np.radians(35)))
    assert 0.015 * FACE.unit < step[edge, 2] < 0.03 * FACE.unit
    far = np.linalg.norm(lid + step - centre, axis=1) / radius
    assert far.min() > 1.03 and far.max() < 1.062, "a lid that leaves its globe or goes into it"
    assert np.abs(toon_smile.lid_up(MOUTH, lid, FACE.balls, -1, 0.03)).max() == 0, "the squint of the other side"
    # And what lifts the cheek does not push the lids.
    whole = toon_smile.smile(MOUTH, lid, np.zeros(len(lid), bool), FACE.balls, 1, look={"lid": 0.0}) / FACE.unit
    assert np.abs(whole).max() < 0.01


def test_a_squint_lifts_the_cheek_and_leaves_the_mouth():
    left = MOVES["cheekSquintLeft"] / FACE.unit
    assert np.linalg.norm(left[corner(FACE, 1)]) < 0.02 and np.linalg.norm(left[corner(FACE, -1)]) < 1e-9
    here = at(FACE)
    cheek = np.linalg.norm(here[:, [0, 2]] - (0.6, 0.5 * HIGH), axis=1).argmin()
    assert left[cheek, 2] > 0.02 and left[cheek, 1] < -0.01


def plain(name, **more):
    """A shape of speech with nothing of the jaw in it, on the made-up face: how far each point goes, in eye distances."""
    return toon_smile.renewed(FACE, (name,), look={name.removesuffix("Left").removesuffix("Right"): {"jaw": 0.0, **more}})[1][name] / FACE.unit


def test_a_round_mouth_has_a_round_hole():
    here, (upper, lower) = at(FACE), lips(FACE)
    middle = len(upper) // 2
    for name, shape in toon_smile.ROUND.items():
        now = here + plain(name)
        level, wide = HIGH, shape["wide"] * MOUTH.half
        assert abs(now[upper[middle], 2] - level - shape["up"]) < 0.004 and abs(now[lower[middle], 2] - level + shape["down"]) < 0.006, name
        assert abs(np.abs(now[upper, 0]).max() - wide) < 0.012 and abs(np.abs(now[lower, 0]).max() - wide) < 0.012, (name, now[upper, 0], wide)
        ahead = here[upper[middle], 1] - now[upper[middle], 1], here[lower[middle], 1] - now[lower[middle], 1]
        assert np.allclose(ahead, shape["forward"], atol=0.004) and ahead[0] >= ahead[1], f"{name}: the lower lip is a shovel"
        hole = wide * shape.get("hole", 1.0)
        for lip, tall in ((upper, shape["up"]), (lower, shape["down"])):
            inside = lip[np.abs(now[lip, 0]) < 0.99 * hole] if tall else lip[:0]
            assert np.abs(np.hypot(now[inside, 0] / hole, (now[inside, 2] - level) / max(tall, 1e-9)) - 1).max(initial=0) < 0.16, f"{name}: the hole is not round"
            assert np.abs(now[np.setdiff1d(lip, inside), 2] - level).max(initial=0) < 0.012, f"{name}: the lips part beside the hole"


def test_an_open_mouth_ends_in_two_corners():
    """The kit's jaw parts the lips beside the corners half as far as in the middle: the hole had two upright sides, as a letter box."""
    here, (upper, lower) = at(FACE), lips(FACE)
    x, over = np.abs(here[:, 0]) / HALF, here[:, 2] - line(here[:, 0])
    share = np.where(over < -0.001, 1 - 0.5 * np.minimum(x, 1), 0.2 * np.minimum(x, 1)) * np.clip(1 - over / 0.4, 0, 1)
    share[x >= 1 - 1e-6] = (0.35 * np.clip(1 - over / 0.4, 0, 1.4))[x >= 1 - 1e-6]
    kit = np.outer(share, (0, 0.02, -0.2)) * FACE.unit
    closed = np.clip(1.6 - np.abs(over) / 0.1, 0, 1)[:, None]  # the lips are taken back whole, and from 0.16 on nothing is
    face = SimpleNamespace(**{**vars(FACE), "moves": {"jawOpen": kit, "mouthClose": -closed * kit, "viseme_DD": 0.5 * kit, "viseme_PP": 0 * kit}})
    mouth, keys = toon_smile.renewed(face, tuple(face.moves))
    gap = lambda step: ((step[upper] - step[lower])[:, 2] / FACE.unit)
    before, after, along = gap(kit), gap(keys["jawOpen"]), np.abs(here[upper, 0]) / mouth.end
    assert (after[along < 0.1] > 0.97 * before.max()).all(), "the mouth opens less than it did"
    assert before[along > 0.85].min() > 0.38 * before.max() and after[along > 0.85].max() < 0.35 * before.max(), (before.round(3), after.round(3))
    assert (after < before + 1e-9).all() and (np.diff(after[here[upper, 0] >= 0]) < 1e-3).all(), "narrower and narrower towards the corners"
    # What had half of the jaw has half of the cure, and the shape that takes the jaw's opening back still does, by as much of it as it did at each place: in
    # none does it go further than the jaw.
    cure = keys["jawOpen"] - kit
    assert np.allclose(keys["viseme_DD"], 0.5 * kit + 0.5 * cure, atol=1e-9)
    assert np.abs(cure[closed[:, 0] == 0]).max() > 0.01 * FACE.unit and np.allclose(keys["mouthClose"], -closed * keys["jawOpen"], atol=1e-5), "the chin goes down with the lips that close"
    still = (over > 0.45) | (over < -0.45) | (here[:, 1] > 0.4)
    assert np.abs(cure[still]).max() < 0.004 * FACE.unit, "the nose or the chin goes with the corners"
    turned = [(np.arccos(np.clip((flat(FACE.points, FACE.triangles)[0] * flat(FACE.points + step, FACE.triangles)[0]).sum(axis=1), -1, 1)))[~FACE.lining[FACE.triangles].any(axis=1)] for step in (kit, keys["jawOpen"])]
    assert np.degrees(turned[1].max()) < max(np.degrees(turned[0].max()), 60), "the corners fold"


def test_a_shape_that_pulls_goes_where_the_table_says():
    here, (upper, lower) = at(FACE), lips(FACE)
    middle = len(upper) // 2
    for name, shape in toon_smile.PULLED.items():
        sided = name + "Left" in MOVES
        step = plain(name + "Left") + plain(name + "Right") if sided else plain(name)
        out, back, up = shape.get("corner", (0, 0, 0))
        for side in (-1, 1):
            assert np.allclose(step[corner(FACE, side)] * (side, 1, 1), (out, back, up), atol=0.006 + 0.1 * max(map(abs, (out, back, up)))), (name, step[corner(FACE, side)])
        for lip, word in ((upper, "upper"), (lower, "lower")):
            own = np.array(shape.get(word, (0, 0))) + 2 * np.array((toon_smile.BACK_LIP[1][1] * back, toon_smile.UP_LIP[1][1] * up))  # with the little the two corners pull there
            assert np.allclose(step[lip[middle], 1:], own, atol=0.003), (name, word, step[lip[middle]], own)
        if sided:
            assert np.abs(plain(name + "Left")[here[:, 0] < -0.7 * HALF]).max() < 0.004, f"{name}: the left half moves the right cheek"


def test_what_is_said_with_closed_lips_keeps_them_closed():
    upper, lower = lips(FACE)
    for names in (("viseme_PP",), ("mouthPucker",), ("mouthPressLeft", "mouthPressRight"), ("mouthFrownLeft", "mouthFrownRight"), ("mouthStretchLeft", "mouthStretchRight")):
        now = at(FACE, FACE.points + sum(MOVES[name] for name in names))
        # The upper edge may come down over the lower one, not leave it.
        assert (now[upper, 2] - now[lower, 2]).max() < 0.012, (names, (now[upper, 2] - now[lower, 2]).max())
    corners = [np.linalg.norm(MOVES["viseme_PP"][corner(FACE, side)]) / FACE.unit for side in (-1, 1)]
    assert max(corners) < 0.01, "the corners leave their place on a P: that is a grin"


def test_a_sad_mouth_hangs_at_its_corners():
    """Where the corners lie a little high at rest, the kit's own way down only brought them level with the middle, and the face looked earnest and not sad."""
    upper = lips(FACE)[0]
    now = at(FACE, FACE.points + 0.8 * (MOVES["mouthFrownLeft"] + MOVES["mouthFrownRight"]))
    for side in (-1, 1):
        hangs = now[upper[len(upper) // 2], 2] - now[corner(FACE, side), 2]
        assert hangs > 0.055, f"the corner hangs only {hangs:.3f} under the middle of the lips"


def test_an_f_opens_in_the_middle_and_not_at_the_corners():
    """By the corners a lip is thin: parted there too, an F had a slit with a splinter of tooth in it at each end of the mouth."""
    upper, lower = lips(FACE)
    now, along = at(FACE, FACE.points + MOVES["viseme_FF"]), np.abs(at(FACE)[upper, 0]) / MOUTH.half
    gap = now[upper, 2] - now[lower, 2]
    assert gap[along < 0.2].min() > 0.05, f"no room for the teeth in the middle: {gap[along < 0.2].min():.3f}"
    assert gap[along > toon_smile.PARTS[0]].max() < 0.006, f"parted by {gap[along > toon_smile.PARTS[0]].max():.3f} beside the corners"


def test_the_nape_stays_while_the_mouth_speaks():
    """The nape is as high as the mouth: with each round shape it went up and down by four millimetres. And under the jaw, on the way there,
    nothing gets thinner that is not as high as the lips."""
    x, back, up = (part.ravel() for part in np.meshgrid(np.linspace(-0.5, 0.5, 11), (0.4, 0.65, 0.9, 1.6), np.linspace(-0.9, 0.5, 15)))
    more = np.stack([x, back, line(x) + up], axis=1) * FACE.unit + FACE.middle
    points = np.concatenate([FACE.points, more])
    lining, jaw = np.r_[FACE.lining, np.zeros(len(more), bool)], np.concatenate([FACE.moves["jawOpen"], np.zeros_like(more)])
    lower, sides = np.r_[MOUTH.lower(at(FACE), FACE.moves["jawOpen"]), (up < 0).astype(float)], toon_smile.SIDES
    for name, look in {**toon_smile.ROUND, **toon_smile.PULLED}.items():
        for side in (-1, 0, 1):
            step = toon_smile.shaped(MOUTH, points, lining, jaw, look, side, lower)[len(FACE.points):]
            assert np.abs(step[back > 1]).max() < 1e-6, f"{name}: the nape goes {1000 * np.abs(step[back > 1]).max():.2f} mm"
            try:
                toon_smile.SIDES = 0.0
                plain = toon_smile.shaped(MOUTH, points, lining, jaw, {**look, "thin": 0.0}, side, lower)[len(FACE.points):]
            finally:
                toon_smile.SIDES = sides
            off = np.abs(step - plain)[np.abs(up) > toon_smile.SIDES_TALL + 0.02, 2].max()
            assert off < 1e-6, f"{name}: under the jaw {1000 * off:.2f} mm by what makes the lips thinner"


def test_no_shape_of_speech_folds_the_skin():
    """The kit's sad mouth turned 38 faces of a cheek over by more than 75 degrees, its o 80."""
    skin = ~FACE.lining[FACE.triangles].any(axis=1)
    normal, size = flat(FACE.points, FACE.triangles)
    pairs = [(name, name.replace("Left", "Right")) for name in SPEECH if name.endswith("Left")] + [(name,) for name in SPEECH if not name.endswith(("Left", "Right"))]
    for names in pairs:
        after, tall = flat(FACE.points + sum(MOVES[name] for name in names), FACE.triangles)
        turned = np.degrees(np.arccos(np.clip((normal * after).sum(axis=1), -1, 1)))[skin]
        most = 75 if names[0] in toon_smile.ROUND else 45
        assert turned.max() < most, f"{names}: a face of the skin turned by {turned.max():.0f} degrees"
        assert names[0] in toon_smile.ROUND or (tall / size)[skin].min() > 0.5, f"{names}: the skin is crushed"


def socked(face, apart=0.05):
    """That face with its lining as one sock, cut from the lips and drawn away from them, the most at the corners: (points, triangles, lining, the ring of the lips)."""
    here, (upper, lower) = at(face), lips(face)
    ring = np.r_[corner(face, -1), upper, corner(face, 1), lower[::-1]]
    side = np.abs(here[ring, 0]) / HALF
    first = here[ring] + np.stack([0.4 * apart * np.sign(here[ring, 0]) * side ** 2, apart * side ** 2, 0.5 * apart * side ** 2], axis=1)
    rows = [first] + [first * (0.9, 1, 1) + (0, 0.12 * step, -0.02 * step) for step in range(1, 6)]
    count, start = len(ring), len(here)
    faces = [face.triangles[~face.lining[face.triangles].any(axis=1)]]
    for row in range(5):
        a = start + row * count + np.arange(count)
        b = start + row * count + (np.arange(count) + 1) % count
        faces += [np.stack([a, b, b + count], axis=1), np.stack([a, b + count, a + count], axis=1)]
    return np.concatenate([here, *rows]) * face.unit + face.middle, np.concatenate(faces), np.r_[np.zeros(start, bool), np.ones(6 * count, bool)], ring


def test_the_lining_is_sewn_to_the_lips():
    points, triangles, lining, ring = socked(FACE)
    first = len(FACE.points)
    mine, theirs = thread = toon_smile.seam(MOUTH, points, triangles, lining)
    assert np.array_equal(theirs[np.argsort(mine)], ring) and np.array_equal(np.sort(mine), first + np.arange(len(ring))), "each place of the border has its own place of the lips"
    now = points + toon_smile.sewn(points, thread, FACE.unit)
    far = np.linalg.norm(now[mine] - now[theirs], axis=1) / FACE.unit
    assert np.allclose(far, toon_smile.HAIR) and 0 < toon_smile.HAIR < 0.001
    assert np.abs(now - points)[np.setdiff1d(np.arange(len(points)), mine)].max() == 0
    # A lining that is one with the lips has nothing to sew.
    assert len(toon_smile.seam(MOUTH, FACE.points, FACE.triangles, FACE.lining)[0]) == 0


def stray(step, edges):
    """How far each point's move is from the mean of those beside it: what the test of the game measures."""
    beside, count = np.zeros_like(step), np.maximum(np.bincount(edges.ravel(), minlength=len(step)), 1)[:, None]
    np.add.at(beside, edges[:, 0], step[edges[:, 1]])
    np.add.at(beside, edges[:, 1], step[edges[:, 0]])
    return np.linalg.norm(step - beside / count, axis=1) * (count[:, 0] > 1)


def test_the_lining_goes_along_evenly():
    """The game takes no point of a mouth shape that goes 1.5 mm another way than those beside it: such a one folds the corner of a round mouth inside."""
    points, triangles, lining, ring = socked(FACE, apart=0.0)
    edges, free = toon_smile.net(triangles, lining)
    assert not free[~lining].any() and not free[len(FACE.points):len(FACE.points) + len(ring)].any() and not free[-len(ring):].any() and free.sum() == 4 * len(ring), "all of the sock but its two borders"
    jaw = np.concatenate([FACE.moves["jawOpen"], np.zeros((len(points) - len(FACE.points), 3))])
    lower = np.concatenate([MOUTH.lower(at(FACE), FACE.moves["jawOpen"]), np.tile(np.r_[0, np.zeros(len(lips(FACE)[0])), 0, np.ones(len(lips(FACE)[1]))], 6)])
    for name in ("mouthPucker", "mouthFunnel", "viseme_O", "viseme_U"):
        step = toon_smile.shaped(MOUTH, points, lining, jaw, toon_smile.ROUND[name], lower=lower)
        even = toon_smile.evened(step, edges, free)
        assert np.array_equal(even[~free], step[~free]), "the lips and the borders go as they went"
        was, now = stray(step, edges)[free].max(), stray(even, edges)[free].max()
        assert now < 0.4 * was and now < 0.0015, f"{name}: a place of the lining goes {1000 * now:.2f} mm off those beside it, before {1000 * was:.2f}"


def test_the_soft_palate_hangs_over_the_throat():
    """The women's lining has the middle of its border at the back up in the roof, and through an o one saw out of the back of the head."""
    points, triangles, lining, ring = socked(FACE)
    assert np.abs(toon_smile.palate(MOUTH, points, triangles, lining)).max() == 0, "a border with nothing out of line stays"
    here = at(FACE, points)
    last = np.arange(len(points) - len(ring), len(points))
    peak = last[len(ring) // 4]
    raised = here.copy()
    raised[last, 1] += 0.6
    raised[peak] += (0, -0.15, 0.2)
    step = toon_smile.palate(MOUTH, raised * FACE.unit + FACE.middle, triangles, lining) / FACE.unit
    assert np.flatnonzero(np.abs(step).max(axis=1) > 0).tolist() == [peak]
    assert np.allclose((raised + step)[peak], raised[[peak - 1, peak + 1]].mean(axis=0), atol=1e-9)


def test_the_lips_close_in_the_middle():
    here, jaw = at(FACE), FACE.moves["jawOpen"]
    lower = MOUTH.lower(here, jaw)
    step, rise = toon_smile.closed_middle(MOUTH, here, FACE.triangles, lower, FACE.lining)
    assert rise < 0 and np.abs(step).max() == 0, "a mouth whose line hangs in the middle is closed as it is"
    wedge = here + np.outer(0.022 * toon_smile.bump(here[:, 0] / 0.12) * (np.abs(here[:, 2] - HIGH) < 0.15) * ~FACE.lining, (0, 0, 1))
    step, rise = toon_smile.closed_middle(MOUTH, wedge, FACE.triangles, lower, FACE.lining)
    after = toon_smile.closed_middle(MOUTH, wedge + step, FACE.triangles, lower, FACE.lining)[1]
    assert rise > 0.012 and after < rise - 0.010, (rise, after)
    upper, under = lips(FACE)
    middle = len(upper) // 2
    assert step[upper[middle], 1] < 0 < step[under[middle], 1], "the upper lip comes over the lower one"
    # And in a shape that parts the lips it is up again.
    down = SimpleNamespace(**vars(FACE), hung=step * (1 - lower)[:, None] * FACE.unit)
    names = ("viseme_O", "viseme_PP")
    more = {name: move - MOVES[name] for name, move in toon_smile.renewed(down, names)[1].items()}
    assert more["viseme_O"][upper[middle], 2] > 0.3 * -down.hung[upper[middle], 2] and np.abs(more["viseme_PP"]).max() == 0


def before_the_skin(face, points, teeth):
    """How far the furthest of the points of the teeth stands before the skin, looked at from the front, in eye distances: below 0 all of them lie behind it."""
    skin, tooth = at(face, points)[face.triangles[~face.lining[face.triangles].any(axis=1)]], at(face, teeth)
    a, b, c = skin.transpose(1, 0, 2)
    x, z = tooth[:, 0, None], tooth[:, 2, None]
    area = (b[:, 0] - a[:, 0]) * (c[:, 2] - a[:, 2]) - (b[:, 2] - a[:, 2]) * (c[:, 0] - a[:, 0])
    area = np.where(np.abs(area) < 1e-12, np.inf, area)
    one = ((x - a[:, 0]) * (c[:, 2] - a[:, 2]) - (z - a[:, 2]) * (c[:, 0] - a[:, 0])) / area
    two = ((b[:, 0] - a[:, 0]) * (z - a[:, 2]) - (b[:, 2] - a[:, 2]) * (x - a[:, 0])) / area
    depth = np.where((one >= 0) & (two >= 0) & (one + two <= 1), a[:, 1] + one * (b[:, 1] - a[:, 1]) + two * (c[:, 1] - a[:, 1]), np.inf).min(axis=1)
    covered = np.isfinite(depth)
    return (depth - tooth[:, 1])[covered].max(initial=-np.inf)


def test_no_tooth_comes_through_a_lip():
    points, triangles, jaw, _ = made_teeth(FACE)
    placed = points + toon_smile.teeth_set(MOUTH, points, triangles, jaw)
    moves = {"jawOpen": jaw, **toon_smile.teeth_moves(points, triangles, jaw, SPEECH + ("jawOpen",), FACE.unit)}
    body = {**MOVES, "jawOpen": FACE.moves["jawOpen"]}
    smiling = {name: 0.8 for name in BOTH}
    # Every key alone, and what is said together: the open mouth in a smile, and each shape of speech with the jaw a game gives it, serious and smiling.
    sums = [{name: 1.0} for name in body] + [{**smiling, name: 1.0} for name in ("viseme_aa", "jawOpen")]
    sums += [{**mood, "jawOpen": open_, name: much} for mood in ({}, {name: 0.4 for name in BOTH}, {"mouthFrownLeft": 0.2, "mouthFrownRight": 0.2}) for name, open_, much in (
        ("viseme_aa", 0.4, 0.3), ("viseme_I", 0.5, 0.68), ("viseme_SS", 0.35, 0.75), ("viseme_FF", 0.28, 0.71), ("viseme_CH", 0.26, 0.5), ("viseme_O", 0.26, 0.5), ("viseme_U", 0.26, 0.5), ("viseme_RR", 0.53, 0.49))]
    now = lambda rest, keys, mix: rest + sum(much * keys[name] for name, much in mix.items() if name in keys)
    for mix in sums:
        far = before_the_skin(FACE, now(FACE.points, body, mix), now(placed, moves, mix))
        assert far < -0.01, f"{mix}: a tooth {1000 * FACE.unit * far:.1f} mm before the skin"
    assert before_the_skin(FACE, FACE.points, placed - (0, 0.2 * FACE.unit, 0)) > 0.02, "the measure sees a tooth that does come through"


def test_the_teeth_are_one_band():
    for sex in ("female", "male"):
        for unit in (0.06, 0.09):
            face = made_face(unit)
            mouth = toon_smile.renewed(face, ())[0]
            points, triangles, jaw, kind = made_teeth(face)
            rows = toon_smile.tooth_rows(points, triangles, jaw)
            assert [len(teeth) for teeth, _ in rows] == [14, 14] and [int(gum.sum()) for _, gum in rows] == [106, 106]
            for (teeth, gum), first, own in zip(rows, (0, 100), (-1, -2)):
                assert [kind[tooth][0] for tooth in teeth] == list(range(first, first + 14)) and (kind[gum] == own).all(), "from one end of the row to the other"
            here, now = at(face, points), at(face, points + toon_smile.teeth_set(mouth, points, triangles, jaw, sex))
            for (teeth, _), way in zip(rows, (-1, 1)):
                for one, other in zip(teeth[2:-3], teeth[3:-2]):
                    assert now[other, 0].min() - now[one, 0].max() < 0.1 * (here[other, 0].min() - here[one, 0].max()), "the dark of the mouth between two teeth"
                edge = np.array([way * (way * now[tooth, 2]).max() for tooth in teeth[3:-3]])
                assert np.ptp(edge) < 0.012, "an uneven edge"
            level, middle = mouth.height(0), [teeth[6] | teeth[7] for teeth, _ in rows]
            assert abs(now[middle[0], 2].min() - level - toon_smile.UPPER_ROW[sex]) < 0.012 and now[middle[1], 2].max() < level + toon_smile.LOWER_ROW + 0.012
            assert now[rows[0][1], 2].min() > here[rows[0][1], 2].min() + 0.02 + toon_smile.UPPER_ROW[sex] + 0.03, "the gum shows"
            assert np.abs(now[~np.isin(kind, (-1, -2)), 0]).max() <= max(toon_smile.ARCH * mouth.half, np.abs(now[np.abs(points[:, 1] - points[:, 1].min()) < 0.05 * unit, 0]).max()) + 0.05, "the arch is wider than the mouth"


def test_what_the_teeth_do_in_the_shapes_written_anew():
    points, triangles, jaw, kind = made_teeth(FACE)
    moves = toon_smile.teeth_moves(points, triangles, jaw, ("viseme_aa", "viseme_O", "jawOpen", "mouthFrownLeft"), FACE.unit)
    assert set(moves) == {"viseme_aa"} | set(toon_smile.TEETH_AWAY), "only what it has, and the shapes with a small hole"
    assert np.allclose(moves["viseme_aa"], toon_smile.ROUND["viseme_aa"]["jaw"] * jaw)
    up, down = ((kind >= 0) & (kind < 100)) | (kind == -1), (kind >= 100) | (kind == -2)
    for name, (above, under) in toon_smile.TEETH_AWAY.items():
        step = (moves[name] - toon_smile.ROUND[name]["jaw"] * jaw)[:, 2] / FACE.unit
        assert np.allclose(step[up], above) and np.allclose(step[down], under)


def test_teeth_gum_and_tongue_have_clean_colours():
    points, triangles, jaw, kind = made_teeth(FACE)
    here = MOUTH.at(points)
    colours = toon_smile.teeth_colours(here, toon_smile.tooth_rows(points, triangles, jaw))
    front = np.isin(kind % 100, (5, 6, 7, 8)) & (kind >= 0)
    assert np.allclose(colours[front], toon_smile.TOOTH, atol=0.02), "the front teeth are one colour, with nothing dark between them"
    red, green, blue = toon_smile.TOOTH
    assert min(toon_smile.TOOTH) > 0.8 and red >= green > blue > 0.85 * red, "a light and warm white"
    ends = np.isin(kind, (0, 13))
    assert (colours[ends] < colours[front].min(axis=0)).all() and colours.min() > 0.15, "darker the further back, and never black"
    for number in range(13):
        assert np.abs(colours[kind == number].mean(axis=0) - colours[kind == number + 1].mean(axis=0)).max() < 0.2, "a step from one tooth to the next"
    gum = colours[(kind == -1) & (np.abs(here[:, 0]) < 0.1)]
    assert np.allclose(gum, toon_smile.GUM, atol=0.03) and (gum[:, 0] > gum[:, 1] + 0.2).all()
    tongue = toon_smile.tongue_colours(np.stack(np.meshgrid(np.linspace(-0.2, 0.2, 9), np.linspace(-0.2, 0.5, 9), [HIGH]), axis=-1).reshape(-1, 3))
    assert (tongue[:, 0] > 1.4 * tongue[:, 1]).all() and tongue.max() > 0.75 and tongue.min() > 0.1, "a light red"


def test_a_sliver_does_not_turn_over():
    points = np.array([(0, 0, 0), (1, 0, 0), (0.4, 0, 0.001), (0.5, 0, 1), (0.5, 0, -1)], float)
    triangles = np.array([(0, 1, 2), (0, 2, 3), (2, 1, 3), (0, 4, 1)])
    thin = toon_smile.slivers(points, triangles, 1.0)
    assert [int(found[0]) for found in thin[:3]] in ([2, 0, 1], [2, 1, 0]) and len(thin[0]) == 1
    # The move bends the side the sliver lies on.
    bend = np.stack([0 * points[:, 0], 0 * points[:, 0], -points[:, 0] * (1 - points[:, 0])], axis=1)
    before = flat(points, triangles)[0]
    assert (flat(points + bend, triangles)[0] * before).sum(axis=1).min() < 0, "the case is not one"
    assert (flat(points + toon_smile.held(bend, thin), triangles)[0] * before).sum(axis=1).min() > 0.9


def test_only_the_keys_it_has_and_no_other():
    assert set(MOVES) == set(BOTH + SPEECH) | {"cheekSquintLeft", "cheekSquintRight"}
    assert set(toon_smile.renewed(FACE, ("mouthSmileLeft", "viseme_aa", "jawOpen", "viseme_kk", "eyeBlinkLeft"))[1]) == {"mouthSmileLeft", "viseme_aa", "jawOpen"}, "and no shape whose move is not told"


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
