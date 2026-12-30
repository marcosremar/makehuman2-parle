"""The skin of the pilot (`tools/toon_skin.py`), on made-up colours and a made-up head: run with `python tests/test_toon_skin.py` (numpy only).

What must hold whatever the person: nobody is lighter or darker than they were, a light skin is a little rosier and never stronger, a dark one is shaded and
not blackened, no colour jumps where the map is cut, what is laid on a face stays where it belongs (the first lids of 2026-12-22 were a
red mask as far as the temples), and what makes the person stays: the painted beard, the hair, the age."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import parle_lips  # noqa: E402
import toon_skin as skin  # noqa: E402

LIGHT, BROWN, DARK = np.array([0.925, 0.752, 0.561]), np.array([0.757, 0.560, 0.390]), np.array([0.330, 0.221, 0.160])
# All of the cast as their files came: lightness, strength and angle (`skin.lch`) of the front of the face, and how light its forehead and the flat of its cheek are.
WOMEN = {
    "bia": (54.0, 32.3, 57.6, 53.9, 55.2), "carioca-m12": (57.8, 35.6, 59.6, 59.6, 59.1), "carioca-m13": (72.5, 33.9, 62.1, 74.6, 73.4),
    "carioca-m14": (78.3, 31.8, 67.1, 80.0, 80.4), "carioca-m15": (50.4, 26.8, 57.7, 51.8, 51.4), "carioca-m16": (63.3, 38.3, 61.8, 65.2, 64.0),
    "claudia": (35.6, 24.3, 51.8, 36.4, 36.6), "dona-marta": (61.6, 34.6, 59.3, 62.0, 62.8), "dona-rosa": (81.7, 37.3, 68.0, 84.2, 82.8),
    "helena": (74.6, 33.4, 68.4, 76.7, 75.4), "ivone": (51.8, 27.1, 60.0, 51.9, 53.3), "juliana": (78.0, 32.9, 67.6, 80.1, 79.4),
    "lia": (61.3, 36.0, 62.9, 64.1, 62.0), "lucia": (74.4, 32.6, 63.7, 75.7, 75.6), "mariana": (82.5, 24.0, 71.6, 87.4, 84.8),
    "renata": (73.2, 31.9, 60.2, 75.4, 74.5), "sandra": (76.4, 33.5, 63.3, 78.0, 78.6)}
MEN = {
    "andre": (52.7, 30.9, 57.1, 56.4, 52.9), "artista": (47.7, 38.0, 55.6, 51.5, 47.9), "banhista": (68.1, 38.9, 58.6, 71.0, 68.4),
    "carioca-h05": (60.5, 38.9, 63.4, 60.8, 61.2), "carioca-h19": (76.7, 41.3, 58.8, 76.4, 77.7), "carioca-h20": (68.9, 29.4, 58.1, 71.9, 69.3),
    "carioca-h21": (50.6, 31.6, 55.4, 53.2, 50.7), "carioca-h22": (71.1, 38.5, 60.6, 77.3, 71.4), "carioca-h24": (64.2, 36.1, 56.3, 66.5, 64.6),
    "carlos": (60.9, 33.5, 57.4, 64.8, 61.1), "fabio": (49.6, 24.6, 53.7, 50.9, 50.5), "guia": (66.2, 38.8, 56.2, 66.2, 68.0),
    "heitor": (60.8, 43.5, 62.6, 62.3, 61.3), "leo": (71.1, 29.9, 59.6, 73.3, 71.4), "marcelo": (71.6, 39.5, 58.5, 73.7, 71.9),
    "paulo": (79.5, 43.4, 67.4, 81.7, 80.0), "peladeiro": (73.1, 34.8, 58.7, 75.4, 73.7), "roberto": (72.3, 41.6, 65.1, 74.2, 72.9),
    "seu-jorge": (61.8, 31.9, 60.5, 63.5, 61.8), "seu-manoel": (73.6, 36.6, 59.6, 75.3, 73.9), "seu-nelson": (45.5, 30.1, 55.5, 46.9, 46.0),
    "seu-ze": (60.8, 43.5, 62.6, 62.3, 61.3), "surfista": (74.4, 40.3, 62.7, 77.1, 75.2), "tiao": (81.2, 31.3, 60.1, 84.3, 81.9),
    "vendedor-mate": (80.4, 32.2, 62.4, 81.0, 81.7)}
CAST = {**{name: ("female", tone) for name, tone in WOMEN.items()}, **{name: ("male", tone) for name, tone in MEN.items()}}


def head(sex="female", colour=LIGHT, rows=60, columns=90, open_all=True):
    """A made-up head with its map: an egg cut open along its back, where the map has its seam, looking to -y. Its eyes are 6.4 cm apart. The last two of its
    faces, on the top of it, lie on the patch of the map for what a shut mouth hides."""
    up, turn = np.meshgrid(np.linspace(0.02, 0.98, rows), np.linspace(0, 1, columns), indexing="ij")
    height, around = np.pi * (up.ravel() - 0.5), 2 * np.pi * turn.ravel() + np.pi / 2
    way = np.stack([np.cos(height) * np.cos(around), np.cos(height) * np.sin(around), np.sin(height)], axis=1)
    points = way * (0.075, 0.09, 0.12) + (0, 0, 1.6)
    normals = way / (0.075, 0.09, 0.12)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    number = np.arange(rows * columns).reshape(rows, columns)
    a, b, c, d = number[:-1, :-1].ravel(), number[:-1, 1:].ravel(), number[1:, 1:].ravel(), number[1:, :-1].ravel()
    triangles = np.concatenate([np.stack([a, b, c], axis=1), np.stack([a, c, d], axis=1)])
    at = np.stack([0.18 + 0.42 * turn.ravel(), 0.25 + 0.6 * up.ravel()], axis=1)
    place = number.copy()
    place[:, -1] = place[:, 0]
    _, place = np.unique(place, return_inverse=True)
    place = place.reshape(-1)
    first = np.full(place.max() + 1, -1)
    first[place[::-1]] = np.arange(len(place))[::-1]
    corner = place[triangles]
    edges = np.unique(np.sort(np.concatenate([corner[:, [0, 1]], corner[:, [1, 2]], corner[:, [2, 0]]]), axis=1), axis=0)
    right, left = np.array([-0.032, -0.075, 1.615]), np.array([0.032, -0.075, 1.615])
    turns = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    rims = [middle + np.stack([0.013 * np.cos(turns), np.zeros(24), 0.007 * np.sin(turns)], axis=1) for middle in (right, left)]
    image = np.broadcast_to(np.append(colour, 1.0), (256, 256, 4)).copy()
    nothing = np.zeros(len(points))
    uv, (low, bottom, wide, tall) = at[triangles.ravel()], skin.POCKET
    uv[-6:] = np.array([(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)]) * (wide - 0.001, tall - 0.001) + (low + 0.0005, bottom + 0.0005)
    return SimpleNamespace(sex=sex, may_beard=sex != "female", points=points, normals=normals, triangles=triangles, loops=np.arange(3 * len(triangles)).reshape(-1, 3), uv=uv, at=at, place=place, first=first,
                           edges=edges, right=right, left=left, nose=np.array([0, -0.09, 1.58]), mouth=np.array([0, -0.085, 1.55]), chin=np.array([0, -0.06, 1.52]), lip_line=None, rims=rims, share_head=np.ones(len(points)), lining=nothing > 1, open=np.ones(len(points)), came=at[triangles.ravel()], old=False, nose_half=0.22, mouth_half=0.31, brow=None, old_hair="all", hair=None, lip_side=nothing, joint_blush=nothing, palm=nothing, map=image)


PLAIN = {}


def plain(sex, colour):
    """A made-up head with nothing special about it and its paint, painted once for all the tests that look at it."""
    if sex not in PLAIN:
        look = head(sex, colour)
        PLAIN[sex] = look, *skin.painted(look)
    return PLAIN[sex]


def read(image, uv):
    size = image.shape[0]
    return image[np.clip((uv[:, 1] * size).astype(int), 0, size - 1), np.clip((uv[:, 0] * size).astype(int), 0, size - 1)]


def test_a_colour_goes_and_comes_back():
    some = np.random.default_rng(1).uniform(0.02, 0.98, (400, 3))
    assert np.abs(skin.rgb(skin.lch(some)) - some).max() < 1e-6
    assert np.allclose(skin.lch([1.0, 1.0, 1.0])[:2], (100, 0), atol=1e-3) and np.allclose(skin.lch([0.0, 0.0, 0.0])[:2], (0, 0), atol=1e-3)
    assert abs(skin.hue((1.0, 0.5, 0.0)) - 30) < 1e-9 and abs(skin.hue((1.0, 0.0, 0.0))) < 1e-9


def test_everybody_keeps_their_own_skin():
    """How light somebody is stays theirs, and a part of the rest. The old maps are grey and olive, and two versions of the rule erred: in the first Dona Rosa and
    Tião had the pink of a doll and Carlos was orange in the light of the game, in the second nobody could be stronger than the old map."""
    new = {}
    for name, (sex, tone) in CAST.items():
        new[name] = light, strength, angle = skin.drawn_tone(skin.rgb(tone[:3]), sex)
        assert abs(light - tone[0]) < 0.1, (name, "as light as it was", light, tone[0])
        assert angle < tone[2] + 0.05, (name, "never yellower", angle, tone[2])
        weak, strong, red, yellow = (29, 35, 48, 51) if light < 55 else (28, 34, 51, 55) if light > 80.5 else (33, 39.5, 46, 49) if sex == "female" else (33, 39.5, 49, 52)
        assert weak < strength < strong and red < angle < yellow, (name, "neither grey nor orange nor the pink of a doll", new[name])
    assert new["fabio"][1] > MEN["fabio"][1] + 4 and new["lucia"][1] > WOMEN["lucia"][1] + 2, ("stronger than a grey map", new["fabio"], new["lucia"])
    assert skin.drawn_tone(skin.rgb(WOMEN["lucia"][:3]), "male")[2] > new["lucia"][2] + 2, "a man as fair as she less rosy"


def test_nobody_is_lighter_or_darker():
    """How dark somebody is, is theirs: for all of the cast the forehead and the cheek stay within three points of what they were, with all that is laid on them."""
    laid = {}
    for sex, colour in (("female", LIGHT), ("male", BROWN)):
        look, image, _, tone = plain(sex, colour)
        places, seen = skin.on_face(look.points, look.right, look.left), lambda uv: read(image, uv)
        laid[sex] = [(skin.lch(skin.shown_colour(look, some, seen))[0] - skin.lch(skin.own_colour(look, places, seen))[0]) / tone[0] for some in skin.face_spots(look, places)]
        assert 0.005 < laid[sex][0] < 0.05 and -0.05 < laid[sex][1] < 0, (sex, "a light on the forehead, some shade and blush on the cheek", laid[sex])
    for name, (sex, tone) in CAST.items():
        off = [tone[0] * (1 + share) - was for share, was in zip(laid[sex], tone[3:])]
        moved = skin.light_to_keep(off)
        assert max(abs(one + moved) for one in off) < 3 and abs(moved) < 2.6, (name, "forehead and cheek as light as they were", off, moved)
        assert moved == 0 or max(abs(one) for one in off) > skin.KEPT, (name, "and no more moved than it takes")
    # On the map too, for a man with a forehead as much lighter than the rest of his face as the lightest one of the cast has (carioca-h22).
    look = head("male", BROWN)
    places, on = on_map(look)
    tone = skin.lch(BROWN)
    look.map = look.map.copy()
    look.map[on & (places[:, :, 2] > 0.25), :3] = skin.rgb(tone + (7, 0, 4))
    image, _, _ = skin.painted(look)
    for some in skin.face_spots(look, skin.on_face(look.points, look.right, look.left)):
        now, was = (skin.lch(skin.shown_colour(look, some, lambda uv: read(one, uv)[:, :3], uv))[0] for one, uv in ((image, look.uv), (look.map, look.came)))
        assert some.any() and abs(now - was) < 3, (now, was)


def test_a_dark_skin_is_shaded_not_blackened():
    whole = np.ones(1)
    for thing in (skin.SHADE, skin.DEEP, skin.BLUSH, skin.AGED):
        lost = [1 - skin.laid(tone, [(thing, whole)])[0, 0] / tone[0] for tone in (skin.drawn_tone(colour, "female") for colour in (LIGHT, BROWN, DARK))]
        assert max(lost) - min(lost) < 1e-9 and 0 < lost[0] < 0.45, ("the same share of its lightness from each", lost)
    assert np.allclose(skin.laid((60, 30, 50), [(skin.SHADE, np.zeros(2))]), (60, 30, 50)), "no share, nothing laid"


def test_spots_do_not_add_up():
    table = (("one", (0.5, 0, 0), (0.3, 0.3, 0.3), 0.4, 0.2), ("next to it", (0.6, 0, 0), (0.3, 0.3, 0.3), 0.3, 0.1))
    places = skin.on_face(np.array([[-0.03, 0, 1.0], [0.03, 0, 1.0], [0.3, 0, 1.0]]), (-0.03, 0, 1.0), (0.03, 0, 1.0))
    share = skin.spots(places, table, "female")
    assert abs(share[0] - share[1]) < 1e-12 and abs(share[0] - 0.4) < 1e-9, "both sides alike, the stronger of the two and no more"
    assert share[2] < 1e-9 and np.allclose(skin.spots(places, table, "male"), share / 2, atol=1e-9), "a man has numbers of his own"


def test_a_face_is_measured_by_its_own_marks():
    """The chin of Carlos is 1.68 eye distances under his eyes and that of Lúcia 1.37: counted in those alone, the light of her chin sat on her lip."""
    for nose, mouth, chin in ((-0.534, -0.93, -1.373), (-0.621, -1.06, -1.681)):
        places = np.array([[0.1, -0.3, up] for up in (0.5, 0.0, nose, mouth, (mouth + chin) / 2, chin, chin - (mouth - chin))])
        out = skin.by_marks(places, nose, mouth, chin)
        assert np.allclose(out[:, 2], (0.5, 0, -1, -2, -2.5, -3, -4)) and np.allclose(out[:, :2], places[:, :2])


def test_the_edge_of_the_lids_is_found():
    """On a flat skin with a hole in it, and on one where the opening goes on into the lining of the socket."""
    side = np.arange(41)
    x, z = np.meshgrid((side - 20) * 0.002, (side - 20) * 0.002, indexing="xy")
    points = np.stack([x.ravel(), np.zeros(x.size), z.ravel()], axis=1)
    number = np.arange(x.size).reshape(41, 41)
    a, b, c, d = number[:-1, :-1].ravel(), number[:-1, 1:].ravel(), number[1:, 1:].ravel(), number[1:, :-1].ravel()
    triangles = np.concatenate([np.stack([a, b, c], axis=1), np.stack([a, c, d], axis=1)])
    middle = points[triangles].mean(axis=1)
    hole = np.hypot(middle[:, 0] / 0.014, middle[:, 2] / 0.008) < 1
    face, ball = np.full((len(points), 2), (0.8, 0.4)), [((0.0, 0.012, 0.0), 0.012)]
    (rim,) = skin.openings(points, np.arange(len(points)), np.arange(len(points)), triangles[~hole], face, ball, 0.06)
    assert len(rim) > 15 and np.abs(np.hypot(rim[:, 0] / 0.014, rim[:, 2] / 0.008) - 1).max() < 0.35, "the edge of the hole and not that of the sheet"
    turn = np.unwrap(np.arctan2(rim[:, 2], rim[:, 0]))
    assert (np.diff(turn) > 0).all(), "in turn round the opening"
    # The same opening closed by a lining of its own on the map: its points stand twice, once on each piece.
    inside = np.unique(triangles[hole])
    lining = np.full(len(points), -1)
    lining[inside] = len(points) + np.arange(len(inside))
    both = np.concatenate([points, points[inside]])
    face[np.setdiff1d(inside, triangles[~hole])] = (0.08, 0.59)  # what the hole took with it is no face any more
    at = np.concatenate([face, np.full((len(inside), 2), (0.08, 0.59))])
    place = np.concatenate([np.arange(len(points)), inside])
    (again,) = skin.openings(both, np.arange(len(points)), place, np.concatenate([triangles[~hole], lining[triangles[hole]]]), at, ball, 0.06)
    assert len(again) > 15 and np.abs(np.hypot(again[:, 0] / 0.014, again[:, 2] / 0.008) - 1).max() < 0.35
    # A face with no opening at all is painted without one.
    none = skin.openings(points, np.arange(len(points)), np.arange(len(points)), triangles, np.full((len(points), 2), (0.8, 0.4)), ball, 0.06)
    assert len(none) == 1 and none[0].shape == (0, 3) and skin.lid_share(points, none, 0.06).max() == 0


def test_the_lids_stay_on_the_lids():
    look, unit = head(), 0.064
    along = lambda dx, dz: np.array([[0.032 + dx, -0.075, 1.615 + dz], [-0.032 - dx, -0.075, 1.615 + dz]])
    share = lambda dx, dz: skin.lid_share(along(dx, dz), look.rims, unit)
    assert np.allclose(share(0, 0.0072)[0], share(0, 0.0072)[1]) and share(0.006, 0.007)[0] > 0.8, "whole at the edge, both eyes alike"
    assert share(0.008, 0.007)[0] > share(-0.008, 0.007)[0], "more towards the temple than the nose"
    assert share(0, -0.0075)[0] < 0.5 * share(0, 0.0075)[0], "the lower lid takes less"
    for dx, dz in ((0.036, 0.0), (0.030, 0.018), (0, 0.007 + skin.LID_UP * unit + 0.001), (0, -0.007 - skin.LID_DOWN * unit - 0.001)):
        assert share(dx, dz).max() < 1e-9, (dx, dz, "the temple, the brow and the cheek take none")


def test_a_hollow_sees_less_of_the_sky():
    points, normals = np.array([[0, 0, 0.0], [0, 0, 0.0]]), np.array([[0, 0, 1.0], [1.0, 0, 0]])
    floor = lambda start, way, reach: -start[2] / way[2] if way[2] < 0 and -start[2] / way[2] < reach else None
    flat, wall = skin.openness(points, normals, floor, 0.1)
    assert flat == 1.0 and 0.35 < wall < 0.75, (flat, wall, "a wall on a floor sees about half")
    values = skin.evened(np.array([0.0, 0, 1, 0, 0]), np.array([[0, 1], [1, 2], [2, 3], [3, 4]]), 1)
    assert values[2] == 0.5 and values[1] == values[3] == 0.25 and values[0] == 0, "along the edges only"


def test_every_texel_of_a_piece_has_its_face():
    corner = np.array([[[0.25, 0.25], [0.75, 0.25], [0.75, 0.75]], [[0.25, 0.25], [0.75, 0.75], [0.25, 0.75]]])
    texel, face, share = skin.texels(corner, 64)
    column, row = texel % 64, texel // 64
    inside = (column >= 16) & (column < 48) & (row >= 16) & (row < 48)
    assert len(texel) == len(np.unique(texel)) and inside.sum() == 32 * 32, "each once, the diagonal too"
    assert min(column.min(), row.min()) >= 15 and max(column.max(), row.max()) <= 48, "and no more than a row round it"
    assert np.allclose(share.sum(axis=1), 1) and share.min() >= 0 and set(face) == {0, 1}
    middle = np.stack([(column + 0.5) / 64, (row + 0.5) / 64], axis=1)
    assert np.abs((corner[face] * share[..., None]).sum(axis=1) - middle)[inside].max() < 1e-9, "the shares lead back to the texel"
    for near, far in ((1.0, 2.0), (2.0, 1.0)):
        face = skin.texels(np.concatenate([corner, corner]), 64, np.repeat([[near], [near], [far], [far]], 3, axis=1))[1]
        assert set(face) == ({0, 1} if near < far else {2, 3}), "of two, one behind the other, the one in front"


def test_the_empty_map_is_skin_too():
    image, covered = np.zeros((256, 256, 3)), np.zeros((256, 256), bool)
    covered[100:140, 100:140] = True
    image[covered] = (0.9, 0.2, 0.1)
    out = skin.filled(image, covered, (0.5, 0.6, 0.7))
    assert np.allclose(out[covered], (0.9, 0.2, 0.1)), "what is painted stays"
    assert np.allclose(out[98, 120], (0.9, 0.2, 0.1), atol=0.02), "round it the same colour"
    assert np.allclose(out[10, 10], (0.5, 0.6, 0.7)), "far from it the plain one"


def test_lips():
    for sex in skin.LIPS:
        added = lambda x, y: skin.lip_tone(np.array([float(x)]), np.array([float(y)]), sex)[0][0]
        assert np.abs(added(0.5, 0)).max() < 0.6 and np.abs(added(0.5, 1)).max() < 0.6 and np.abs(added(0, 0.25)).max() < 0.6, "their border is not drawn: they come in softly"
        assert added(0.5, 0.75)[0] < added(0.5, 0.25)[0] < 0, "the upper one darker, both darker than the skin"
        assert added(0.5, 0.5)[0] < added(0.5, 0.75)[0] - 8, "the line where they meet the darkest"
    dark = lambda y: skin.lip_tone(np.array([0.95]), np.array([y]), "female")[0][0, 0]
    assert dark(0.5) > dark(0.3) - 2.5, "no whisker past the corner of a woman's mouth"
    strong = lambda sex: skin.lip_tone(np.array([0.5]), np.array([0.25]), sex)[0][0, 1]
    assert strong("male") < 0.5 * strong("female"), "no lipstick on a man"


def test_lips_are_told_by_their_place():
    """Symmetrical, nothing past the corners, nothing behind the teeth, a woman's fuller than a man's and full almost to the corners."""
    unit, at = 0.07, lambda x, z, back=0.0: np.array([[x, -0.08 + back, 1.55 + z]])
    lines = {sex: {"middle": 0.0, "half": 0.027, "medians": None, "centres": np.array([-0.025, 0.025]), "curve": np.array([1.55]), "depth": np.array([-0.08]), "tall": tall}
             for sex, tall in skin.LIPS_TALL.items()}
    for sex, line in lines.items():
        low, high = (share * unit for share in line["tall"][:2])
        there, across, up = skin.lips_in_place(line, np.concatenate([at(0, -low / 2), at(0, 0), at(0, high / 2), at(0.05, 0), at(0, 0, 0.02), at(0, -3 * low)]), unit)
        assert there.tolist() == [True, True, True, False, False, False] and np.allclose(across[:3], 0.5), sex
        assert np.allclose(up[:2], (0.25, 0.5)) and 0.6 < up[2] < 0.9, sex
        one, other = (skin.lips_in_place(line, at(x, -0.002), unit) for x in (0.012, -0.012))
        assert np.allclose(one[2], other[2]) and np.allclose(one[1] + other[1], 1), sex
    woman, man = (skin.lips_in_place(lines[sex], np.concatenate([at(x, -0.0045) for x in (0, 0.012, 0.018)]), unit)[2] for sex in ("female", "male"))
    assert (woman > man + (0.05, 0.1, 0.1)).all() and woman[2] > 0.1, ("on the lower lip, where the mesh has it", woman, man)
    line, look = lines["male"], head("male", BROWN)
    look.lip_line = {**line, "half": 0.02, "centres": np.array([-0.018, 0.018]), "depth": np.array([-0.082])}
    with_lips, _, tone = skin.painted(look)
    _, bare, _, _ = plain("male", BROWN)
    down = lambda image: skin.lch(read(image, np.stack([np.full(400, 0.18 + 0.42 * 0.5), np.linspace(0.30, 0.80, 400)], axis=1)))[:, 0]
    changed = down(with_lips) - down(bare)
    assert changed.min() < -0.15 * tone[0] and (np.abs(changed) > 1).mean() < 0.12, ("a thin dark line on the middle of the face and the rest as it was", changed.min(), (np.abs(changed) > 1).mean())


def test_the_lips_of_a_woman_are_whole():
    """Of Helena's a quarter did not lie on the patch of the map the fork put them on, and came out as squares of skin: the lips are where the face has them."""
    look = head("female", LIGHT)
    assert skin.where_they_meet(look.points, look.triangles, "female") is None, "an egg has no mouth"
    mouth = a_mouth()
    mouth.points[(np.abs(mouth.points[:, 0]) < 0.004) & (np.abs(mouth.points[:, 2] - 1.578) < 0.002), 1] -= 0.02  # the tip of a nose: the mouth is looked for under it
    for sex, tall in skin.LIPS_TALL.items():
        line = skin.where_they_meet(mouth.points, mouth.triangles, sex)
        assert line["tall"] == tall and abs(line["middle"]) < 1e-3 and abs(np.polyval(line["curve"], 0) - 1.55) < 0.002, (sex, line["middle"], np.polyval(line["curve"], 0))
    look.lip_line = {"middle": 0.0, "half": 0.02, "medians": None, "centres": np.array([-0.018, 0.018]), "curve": np.array([1.55]), "depth": np.array([-0.082]), "tall": skin.LIPS_TALL["female"]}
    middle = look.points[look.triangles].mean(axis=1)
    lips = (np.abs(middle[:, 0]) < 0.011) & (np.abs(middle[:, 2] - 1.5465) < 0.0025) & (middle[:, 1] < 0)
    left, top, wide, tall = parle_lips.LIP_PATCH_PX
    for some, u, up in zip(np.flatnonzero(lips)[::2], np.tile(np.linspace(0, 1, 6), 20), np.repeat(np.linspace(0, 1, 20), 6)):  # every other one on the old patch
        look.uv[look.loops[some]] = ((left + (0.05 + 0.85 * u) * wide) / skin.SIZE, 1 - (top + (0.05 + 0.9 * up) * tall) / skin.SIZE) + np.array([(0, 0), (0.008, 0), (0, 0.0015)])
    image, _, tone = skin.painted(look)
    seen = skin.lch(read(image, look.uv[look.loops[lips]].mean(axis=1)))
    assert lips.sum() > 8 and np.ptp(seen[::2, 0]) < 14 and seen[:, 0].max() < tone[0] - 6 and seen[:, 1].min() > tone[1] + 3, ("lips on all of them", lips.sum(), seen, tone)


def test_nails():
    """Five on each hand and each foot, and nothing but them."""
    for both, nails in skin.NAILS:
        nails = np.array(nails)
        left, right = nails[:, :2], np.stack([both - nails[:, 0], nails[:, 1]], axis=1)
        assert len(nails) == 5 and skin.nail_share(left).min() == skin.nail_share(right).min() == 1.0
        low, high = np.minimum(left.min(axis=0), right.min(axis=0)) - 0.012, np.maximum(left.max(axis=0), right.max(axis=0)) + 0.012
        steps = ((high - low) / 0.0003).astype(int)
        uv = np.stack(np.meshgrid(np.linspace(low[0], high[0], steps[0]), np.linspace(low[1], high[1], steps[1]), indexing="xy"), axis=-1).reshape(-1, 2)
        painted = skin.nail_share(uv).mean() * np.prod(high - low)
        assert 0.75 < painted / (2 * np.pi * (nails[:, 2] ** 2).sum()) < 1.25, (both, painted)
    assert skin.nail_share(np.array([[0.46, 0.10], [0.67, 0.10]])).max() == 0, "none on the back of the hand"


def test_a_painted_head():
    for sex, colour in (("female", LIGHT), ("male", BROWN), ("male", DARK)):
        look = head(sex, colour)
        look.open = 1 - (look.points[:, 1] > 0) * (0.35 + 0.25 * np.sin(look.points[:, 2] * 400))  # hollows across the cut in the map
        image, rough, tone = skin.painted(look)
        assert image.shape == (skin.SIZE, skin.SIZE, 3) and rough.shape == (skin.ROUGH_SIZE, skin.ROUGH_SIZE, 1) and 0 <= image.min() and image.max() <= 1
        places = skin.on_face(look.points, look.right, look.left)
        seen = skin.own_colour(look, places, lambda uv: read(image, uv))
        aim = skin.drawn_tone(colour, sex)
        off = np.abs(skin.lch(seen) - aim)
        assert off[1:].max() < 0.15, (sex, "the front of the face, blush and shade and all, is of the tone it should be", skin.lch(seen), aim)
        assert off[0] < 1.0, (sex, "and as light, but for what its forehead and cheek ask (`light_to_keep`)", skin.lch(seen), aim)
        # The back of the head, where the map is cut: the two sides of the cut are one skin.
        rows = np.arange(5, 55) * 90
        one, other = read(image, look.at[rows] + (0.001, 0)), read(image, look.at[rows + 89] - (0.001, 0))
        assert np.ptp(one[:, 0]) > 0.05 * one[:, 0].max() and np.abs(one - other).max() < 0.012, ("no seam", np.abs(one - other).max())
        middle = np.median(rough)
        assert 0.4 < rough.min() < middle <= skin.ROUGH + 1e-9 and abs(middle - skin.ROUGH) < 0.02, "one roughness, a little less where it shines"


def test_the_blush_is_a_blush():
    """Carlos looked drunk under the first one and Lúcia's cheeks were a doll's: the reddest place of a face stays near its tone."""
    red = lambda tones: tones[..., 1] * np.cos(np.radians(tones[..., 2]))
    for sex, colour in (("female", LIGHT), ("male", BROWN)):
        look, image, _, tone = plain(sex, colour)
        front = look.normals[:, 1] < -0.3
        face = skin.lch(read(image, look.at[front]))
        assert face[:, 2].min() > tone[2] - 4 and face[:, 1].max() < tone[1] * 1.11, (sex, face.min(axis=0), face.max(axis=0), tone)
        assert 1 < red(face).max() - red(tone) < 3.5, (sex, "some points redder than the skin round it, and no more", red(face).max(), red(tone))
        assert face[:, 0].min() > tone[0] * 0.88, (sex, "no dark patch on an open face", face[:, 0].min(), tone[0])


def test_a_palm_is_light_and_a_throat_is_dark():
    look = head()
    look.palm = (look.points[:, 2] < 1.55).astype(float)
    height, across = look.points[:, 2], look.points[:, 0]
    look.lining = (np.abs(height - 1.62) < 0.03) & (across > 0)  # one side of this head, from its face to its nape, as if it were the inside of a mouth
    image, _, tone = skin.painted(look)
    low = skin.lch(read(image, look.at[(height < 1.53) & (look.normals[:, 1] > 0.5)]))
    assert np.median(low[:, 0]) > tone[0] + 2 and np.median(low[:, 1]) < tone[1]
    inside = (np.abs(height - 1.62) < 0.02) & (across > 0.01)
    deep, seen = (look.points[inside, 1] - look.mouth[1]) / 0.064, skin.lch(read(image, look.at[inside]))
    assert np.abs(seen[:, 2] - 27.5).max() < 3, ("a warm red", seen[:, 2].min(), seen[:, 2].max())
    front, end = seen[deep < 0.3, 0], seen[deep > skin.THROAT[1] + 0.05, 0]
    assert len(end) and max(np.ptp(front), np.ptp(end)) < 2 and abs(np.median(front) / np.median(end) - skin.INSIDE[0][0] / skin.INSIDE[1][0]) < 0.05, ("each as light as the other asks", np.median(front), np.median(end))
    assert np.diff(seen[np.argsort(deep), 0]).max() < 0.8, "softly"
    assert seen[deep < 0.3, 0].min() > seen[deep > skin.THROAT[1], 0].max() + 8, "darker towards the throat"
    skinned = (np.abs(height - 1.62) < 0.02) & (across < -0.01)
    assert skin.lch(read(image, look.at[skinned]))[:, 0].min() > 0.8 * tone[0], "and nothing of it on the skin"


def test_the_inside_of_a_mouth_is_no_lighter_than_it_was():
    """The game holds each of the cast to the lightness their file had there, and ours was a fifth over it: no more than that, and no black hole."""
    for was in ((0.30, 0.16, 0.16), (0.80, 0.45, 0.45)):
        look = head()
        look.lining = (np.abs(look.points[:, 2] - 1.62) < 0.03) & (look.points[:, 0] > 0)
        places, there = on_map(look)
        look.map[there & (np.abs(places[..., 2]) < 1.2) & (places[..., 0] > 0), :3] = was
        image, _, _ = skin.painted(look)
        faces = look.lining[look.triangles].all(axis=1)
        seen = skin.lch(read(image, look.uv[look.loops[faces]].mean(axis=1)))
        whole = np.median(skin.INSIDE[0][0] + (skin.INSIDE[1][0] - skin.INSIDE[0][0]) * skin.smooth(*skin.THROAT, (look.points[look.triangles[faces], 1].mean(axis=1) - look.mouth[1]) / 0.064))
        assert abs(np.median(seen[:, 0]) - min(skin.lch(np.array(was))[0], whole, 26.0)) < 0.7, (was, np.median(seen[:, 0]), skin.lch(np.array(was))[0], whole)
        assert seen[:, 0].min() > 7 and np.median(seen[:, 1]) > 0.5 * np.median(seen[:, 0]), ("dark red, not black", seen[:, 0].min(), np.median(seen[:, 1]))


def test_teeth():
    """As the game wants them, in lightness of 255: over 150 in front, under 75 behind, and nowhere a hole; from the dark ones of the old maps and from a row
    that is as light at its end as in front."""
    back, down = np.meshgrid(np.linspace(0, 0.9, 91), np.arange(40), indexing="xy")
    tooth, gum = np.array([0.87, 0.76, 0.61]), np.array([0.46, 0.22, 0.215])
    for fall, one, two in ((0.35, tooth, gum), (1.0, np.array([0.965, 0.935, 0.87]), np.array([0.85, 0.53, 0.50]))):
        old = np.where((down < 20)[..., None], one, two) * (1 - (1 - fall) * np.clip(back / 0.5, 0, 1))[..., None]
        new = np.clip(skin.lit_teeth(old, back), 0, 1)
        luma = 255 * new @ (0.2126, 0.7152, 0.0722)
        rows, first, last = (down < 20), back < 0.06, back > 0.475
        assert luma[rows & first].min() > 190 and luma[~rows & first].min() > 115 and luma[first].mean() > 150, (fall, "light in front", luma[rows & first].min(), luma[~rows & first].min())
        assert luma[last].max() < 100 and luma[last].mean() < 72 and luma.min() > 12, (fall, "dark behind and no hole", luma[last].max(), luma[last].mean(), luma.min())
        assert np.abs(np.diff(luma[0])).max() < 8 and (np.diff(luma[0]) < 1).all(), (fall, "one soft fall", np.abs(np.diff(luma[0])).max())
        assert abs(np.median(skin.lch(new[rows & first])[:, 2]) - skin.lch(one)[2]) < 3 and np.median(skin.lch(new[~rows & first])[:, 2]) < 40, "ivory, and a pink gum"
    # Two pieces of the gum on the same texels: the one further back decides.
    square = np.array([[[0.1, 0.1], [0.9, 0.1], [0.9, 0.9]], [[0.1, 0.1], [0.9, 0.9], [0.1, 0.9]]])
    for order in ((0, 1), (1, 0)):
        values = np.repeat(np.array([0.1, 0.7])[list(order)], 2)[:, None] * np.ones(3)
        told = skin.how_far_back(np.concatenate([square, square]), values, 32)
        assert np.allclose(told[8:24, 8:24], 0.7) and told[0, 31] >= 0.7, ("the deeper one", order, told[16, 16])


def test_a_shut_lid_is_no_smudge():
    """What is laid at the edge of the lids comes down over the globe when they shut: in the game it was a dark patch with an edge."""
    def over_the_lid(image, tone, across):
        """The lightness (share of the tone's) from under an eye to over it, `across` metres from the middle of the face."""
        turn = 0.5 + np.arcsin(across / 0.075 / np.cos(np.arcsin(0.015 / 0.12))) / (2 * np.pi)
        return skin.lch(read(image, np.stack([np.full(300, 0.18 + 0.42 * turn), np.linspace(0.25 + 0.6 * 0.45, 0.25 + 0.6 * 0.72, 300)], axis=1)))[:, 0] / tone[0]

    for sex, colour in (("female", LIGHT), ("male", BROWN)):
        _, image, _, tone = plain(sex, colour)
        for across in (0.032, 0.040):
            down = over_the_lid(image, tone, across)
            assert 0.95 < down.min() < 0.985 and np.abs(np.diff(down)).max() < 0.004, (sex, across, "a soft line at the lashes and no more", down.min(), np.abs(np.diff(down)).max())
    look = head("female", LIGHT)  # the crease of the lid is a hollow, and its shade would come down with it
    look.open = 1 - 0.65 * (skin.lid_share(look.points, look.rims, 0.064) > 0.2)
    image, _, tone = skin.painted(look)
    down = over_the_lid(image, tone, 0.036)
    assert down.min() > 0.87, ("nor the shade of the crease", down.min())


def on_map(look, size=256):
    """The places on the made-up face (as `skin.by_marks` counts them, the side with its sign) of all texels of its old map, and which of them are its."""
    u, v = np.meshgrid((np.arange(size) + 0.5) / size, (np.arange(size) + 0.5) / size, indexing="xy")
    turn, up = (u - 0.18) / 0.42, (v - 0.25) / 0.6
    height, around = np.pi * (up - 0.5), 2 * np.pi * turn + np.pi / 2
    points = np.stack([np.cos(height) * np.cos(around) * 0.075, np.cos(height) * np.sin(around) * 0.09, np.sin(height) * 0.12 + 1.6], axis=-1).reshape(-1, 3)
    marks = skin.on_face([look.nose, look.mouth, look.chin], look.right, look.left)
    places = skin.by_marks(skin.on_face(points, look.right, look.left), *marks[:, 2])
    places[:, 0] *= np.sign(points[:, 0])
    return places.reshape(size, size, 3), (turn > 0) & (turn < 1) & (up > 0) & (up < 1)


def bearded():
    """The made-up head with a beard as the old maps have it: a flat green mask with teeth along its edge, and the old lips in it."""
    look = head("male", LIGHT)
    look.lip_line = {"middle": 0.0, "half": 0.02, "medians": None, "centres": np.array([-0.018, 0.018]), "curve": np.array([1.55]), "depth": np.array([-0.082]), "tall": skin.LIPS_TALL["male"]}
    look.hair = np.array([27.0, 14.0, 60.0])
    places, there = on_map(look)
    side, back, up = np.moveaxis(places, 2, 0)
    look.map[there & (up < -1.35 + 0.16 * np.sign(np.sin(side * 60))) & (up > -3.9) & (back < 0.7), :3] = (0.36, 0.33, 0.20)
    look.map[there & (np.abs(side) < 0.25) & (np.abs(up + 2) < 0.25), :3] = (0.85, 0.45, 0.42)  # the old lips, bigger than the new
    return look


BEARD = {}


def shaved(across, up):
    """What is painted at places of the front of the bearded face, by the marks (n x 3: lightness, strength, angle), and its tone. Painted once."""
    if not BEARD:
        look = bearded()
        BEARD["look"], (BEARD["image"], _, BEARD["tone"]) = look, skin.painted(look)
    look, across, up = BEARD["look"], np.asarray(across, float), np.asarray(up, float)
    marks = skin.on_face([look.nose, look.mouth, look.chin], look.right, look.left)
    height = np.arcsin((0.064 * np.interp(up, (-3, -2, -1, 0, 1), (*marks[::-1, 2], 0, 1)) + 0.015) / 0.12)
    turn = 0.5 + np.arcsin(across * 0.064 / 0.075 / np.cos(height)) / (2 * np.pi)
    return skin.lch(read(BEARD["image"], np.stack([0.18 + 0.42 * turn, 0.25 + 0.6 * (height / np.pi + 0.5)], axis=-1).reshape(-1, 2))).reshape(*np.broadcast_shapes(across.shape, up.shape), 3), BEARD["tone"]


def test_a_painted_beard():
    """Tião lost his: only what is dark behind the ears was kept as hair, and two smudges at the jaw. It stays where it was, and the lips stay free."""
    for across, height in ((0.0, -2.8), (0.4, -2.0), (-0.4, -2.0), (0.6, -2.6)):
        hair, tone = shaved(across + np.linspace(-0.05, 0.05, 9), np.full(9, height))
        assert np.median(hair[:, 0]) < 0.5 * tone[0] and hair[:, 0].max() < 0.62 * tone[0], ("beard and chin whole", across, height, hair[:, 0])
    for across, height in ((0.0, 0.7), (0.5, -0.9), (-0.5, -0.9), (0.0, -0.9)):
        assert shaved(across, height)[0][0] > 0.85 * tone[0], ("the rest of the face is skin", across, height, shaved(across, height)[0])
    assert shaved(0.0, -2.12)[0][0] > 0.72 * tone[0], ("the lips are free", shaved(0.0, -2.12)[0])


def test_a_beard_has_the_colour_of_the_hair():
    """The old paints had a green one and a red one, and none that of the hair on the head."""
    across, up = np.meshgrid(np.linspace(-0.5, 0.5, 60), np.linspace(-2.9, -2.45, 40))
    seen = np.median(shaved(across, up)[0].reshape(-1, 3), axis=0)
    assert np.abs(seen - BEARD["look"].hair)[0] < 2.5 and np.abs(seen - BEARD["look"].hair)[1] < 2 and np.abs(seen - BEARD["look"].hair)[2] < 4, ("one colour with the hair", seen)
    look = bearded()
    look.hair = None
    image, _, tone = skin.painted(look)
    seen = skin.lch(read(image, look.at[np.abs(look.points[:, 2] - 1.527) < 0.004]))
    seen = np.median(seen[seen[:, 0] < 0.5 * tone[0]], axis=0)
    assert seen[1] < 18 and 43 < seen[2] < 69, ("without hair on the head the old colour, no green in it", seen)


def test_a_beard_is_drawn_in_strokes():
    """It was a flat grey mask with a cut edge."""
    places = np.array([(0.0, -0.3, -2.8), (0.8, 0.2, -1.6), (0.8, 0.2, -1.6), (0.2, -0.4, -1.5), (0.2, -0.4, -1.5)])
    way = skin.growth(places, np.array([1, 1, -1, 1, -1]))
    assert np.allclose(np.linalg.norm(way, axis=1), 1) and way[0, 1] < -0.99, ("down on the chin", way[0])
    assert way[1, 1] < -0.8 and -0.6 < way[1, 0] < -0.2 and np.allclose(way[2], way[1] * (-1, 1)), ("down the cheek and forward, both sides alike", way[1:3])
    assert way[3, 0] > 0.8 and way[4, 0] < -0.8, ("on the lip out from the middle", way[3:])
    flow = np.zeros((90, 120, 2))
    flow[..., 1] = -1
    drawn = skin.strokes(flow, 3.0, 20, np.random.default_rng(1), np.ones((90, 120), bool))
    steps = [np.abs(np.diff(drawn, axis=axis)).mean() for axis in (0, 1)]
    assert abs(drawn.mean()) < 1e-6 and abs(drawn.std() - 1) < 1e-6 and steps[1] > 2.5 * steps[0], ("drawn out along the way", steps)
    # On the chin, where a texel is a millimetre: lighter and darker strokes, up and down.
    across, up = np.meshgrid(np.linspace(-0.4, 0.4, 52), np.linspace(-2.95, -2.5, 20))
    light = shaved(across, up)[0][..., 0]
    assert 3.5 < light.std() < 9 and np.ptp(np.percentile(light, (5, 95))) > 11, ("seen at the distance of a talk", light.std(), np.percentile(light, (5, 95)))
    assert np.abs(np.diff(light, axis=1)).mean() > 1.5 * np.abs(np.diff(light, axis=0)).mean(), ("along the way it grows", np.abs(np.diff(light, axis=1)).mean(), np.abs(np.diff(light, axis=0)).mean())


def test_a_beard_thins_out():
    """Its edge on the cheek: the teeth of the old one gone, and no cut line in their place: it goes in and out by some millimetres, softly."""
    shaved(0, 0)
    turns, heights = np.concatenate([np.linspace(0.36, 0.44, 70), np.linspace(0.56, 0.64, 70)]), np.linspace(0.05, 0.75, 700)
    light = skin.lch(read(BEARD["image"], np.stack(np.meshgrid(0.18 + 0.42 * turns, 0.25 + 0.6 * heights, indexing="ij"), axis=-1).reshape(-1, 2)))[:, 0].reshape(140, 700) / BEARD["tone"][0]
    metres = np.pi * 0.10 * (heights[1] - heights[0])
    edge = np.array([np.flatnonzero(column < 0.66)[-1] for column in light]) * metres
    for one in (edge[:70], edge[70:]):
        even = np.convolve(one, np.ones(17) / 17, mode="valid")
        ragged = one[8:-8] - even
        assert np.abs(np.diff(even, 2)).max() < 0.0008 and np.ptp(even) < 0.022, ("one line", np.abs(np.diff(even, 2)).max(), np.ptp(even))
        assert 0.0007 < ragged.std() < 0.003 and np.ptp(ragged) > 0.003, ("in strokes", ragged.std(), np.ptp(ragged))
    soft = np.array([np.count_nonzero((column[at - 40:at + 40] > 0.52) & (column[at - 40:at + 40] < 0.82)) for column, at in zip(light, (edge / metres).round().astype(int))]) * metres
    assert 0.0012 < np.median(soft) < 0.006, ("no cut", np.median(soft))


def test_a_moustache_is_its_own():
    """Whatever the old map had on the lip: one form from under the nose round the corners of the mouth, with a line between it and the beard."""
    whole, tone = shaved(np.linspace(-0.3, 0.3, 40), np.interp(np.abs(np.linspace(-0.3, 0.3, 40)), *np.transpose(skin.MOUSTACHE)))
    assert np.median(whole[:, 0]) < 0.5 * tone[0] and whole[:, 0].max() < 0.7 * tone[0], ("whole along its middle", whole[:, 0].max())
    assert shaved(np.zeros(1), np.full(1, -1.15))[0][0, 0] > 0.8 * tone[0], "bare under the nose"
    marks = skin.on_face([BEARD["look"].nose, BEARD["look"].mouth, BEARD["look"].chin], BEARD["look"].right, BEARD["look"].left)
    across, up = np.meshgrid(np.linspace(0.3, 0.8, 200), np.linspace(-2.6, -2.1, 60))
    inside = skin.on_moustache(np.stack([across, np.full(across.shape, -0.3), up], axis=-1).reshape(-1, 3), marks).reshape(across.shape)
    light = np.concatenate([shaved(side * across, up)[0][..., 0] for side in (1, -1)])
    inside = np.concatenate([inside, inside])
    assert light[np.abs(inside + 0.18) < 0.08].mean() < light[(inside < -0.6) & (inside > -1.6)].mean() - 3, ("a line between the two", light[np.abs(inside + 0.18) < 0.08].mean(), light[(inside < -0.6) & (inside > -1.6)].mean())


def test_a_beard_stands_off_the_skin():
    """In the side view it was paint on a bare chin. Lifted alike in every shape, by nothing at its edge and at the lips, or it would tear there."""
    shaved(0, 0)
    look = BEARD["look"]
    # Evened over some texels: a light stroke in the middle of a beard is not skin beside it.
    light = skin.blurred(skin.lch(BEARD["image"])[..., 0], np.ones((skin.SIZE, skin.SIZE)), 3.0)
    cover = read(light, look.at) < 0.6 * BEARD["tone"][0]
    step = skin.lifted(look)
    far = np.linalg.norm(step, axis=1)
    assert 0.002 < far.max() <= skin.THICK + 1e-12 and far[~cover].max() < 0.0004, ("two or three millimetres, nothing beside it", far.max(), far[~cover].max())
    assert np.allclose(step[far > 0.001], far[far > 0.001][:, None] * look.normals[far > 0.001], atol=1e-6), "straight out"
    inside = parle_lips.lip_place(look.lip_line, look.points, *(share * 0.064 for share in skin.LIPS_TALL["male"][:2]))[0]
    assert (inside > 0).sum() > 6 and far[inside > 0].max() < 0.0002, ("the lips close as they did", far[inside > 0].max())
    beside = (inside < 0) & (inside > -0.05 * 0.064)
    assert beside.any() and far[beside].max() < 0.0015, ("and no step at their border", far[beside].max())
    marks = skin.on_face([look.nose, look.mouth, look.chin], look.right, look.left)
    across, back, up = skin.by_marks(skin.on_face(look.points, look.right, look.left), *marks[:, 2]).T
    assert far[(across < 0.25) & (back < 0.2) & (np.abs(up + 2.75) < 0.15)].min() > 0.002, "the chin stands off"
    assert far[(across < 0.2) & (back < 0.2) & (np.abs(up + 1.6) < 0.16)].max() > 0.001, "and the moustache"
    a, b = look.first[look.edges].T
    rise = np.abs(far[a] - far[b]) / np.maximum(np.linalg.norm(look.points[a] - look.points[b], axis=1), 1e-6)
    assert rise.max() < 0.75, ("a slope and no step", rise.max())
    # Two points of one place go as one, and every shape goes along.
    pair = SimpleNamespace(thick=np.array([1.0, 0.4]), normals=np.array([[0, -1.0, 0], [0, 0, -1.0]]), first=np.array([0]), place=np.array([0, 0]))
    assert np.allclose(skin.lifted(pair)[0], skin.lifted(pair)[1])
    moved = []
    skin.stand_off(SimpleNamespace(body="body", move=lambda obj, step, only=None: moved.append((obj, step, only))), look)
    skin.stand_off(SimpleNamespace(body="body", move=lambda *any: moved.append(any)), plain("female", LIGHT)[0])
    assert len(moved) == 1 and moved[0][0] == "body" and moved[0][2] is None and np.allclose(moved[0][1], step), "all the shapes alike, and nobody without a beard"


def test_the_hair_somebody_wears():
    maps = {"cap": np.full((8, 8, 4), 0.9), "curls": np.broadcast_to(np.array([0.30, 0.22, 0.15, 1.0]), (8, 8, 4))}
    scene = SimpleNamespace(name="nobody", who=None, hair=["curls"], image=lambda obj: obj in maps, read_map=lambda obj: maps[obj])
    own = skin.worn_hair(scene)
    assert np.allclose(own, skin.lch(np.array([0.30, 0.22, 0.15])), atol=0.5), ("the hair they came with", own)
    for name, light in (("tiao", (20, 32)), ("lucia", (22, 36)), ("seu-jorge", (45, 60))):
        scene.name = name
        new = skin.worn_hair(scene)
        assert light[0] < new[0] < light[1] and np.abs(new - own).max() > 0.5, (name, "that of the new hair", new)
    scene.name, scene.hair = "nobody", []
    assert skin.worn_hair(scene) is None, "none on a bald head"
    # A style laid out in another way than the others would stop the skin step of whoever wears it.
    for name, style in skin.toon_hair.STYLE_OF.items():
        if (Path(skin.toon_hair.__file__).parent / f"toon_hair_{style}.py").exists():
            colour = np.array(skin.toon_hair.colour_of(name))
            assert colour.shape == (3,) and colour.min() > 0.01 and colour.max() < 0.95, (name, style, colour)


def test_a_woman_has_no_beard():
    """The shade round the mouth of a woman drawn by `toon_start` was read as one, and came out in the colour of her hair: a moustache at the corners."""
    look = bearded()
    look.may_beard = False
    image, _, tone = skin.painted(look)
    seen = skin.lch(read(image, look.at[(np.abs(look.points[:, 2] - 1.527) < 0.004) & (look.points[:, 1] < -0.04)]))
    assert not look.thick.any() and np.median(seen[:, 0]) > 0.85 * tone[0], ("skin where a man has his beard", seen[:, 0], tone)


def test_a_shadow_is_no_beard():
    """The women's maps have two dark smudges behind the chin: those go. The hair painted on a head stays, but under hair grown anew none of it."""
    look = head("female", LIGHT)
    places, there = on_map(look)
    side, back, up = np.moveaxis(places, 2, 0)
    look.map[there & (up < -3.1) & (back > 0.2) & (back < 0.9) & (np.abs(np.abs(side) - 0.3) < 0.2), :3] = (0.4, 0.3, 0.2)
    look.map[there & (up > 0.3) | there & (back > 1.3) & (up > -1), :3] = (0.2, 0.15, 0.1)  # with a fringe
    marks = skin.on_face([look.nose, look.mouth, look.chin], look.right, look.left)
    across, depth, height = skin.by_marks(skin.on_face(look.points, look.right, look.left), *marks[:, 2]).T
    inner = np.arange(len(look.points)) // 90
    whole, _, tone = skin.painted(look)
    light = skin.lch(read(whole, look.at))[:, 0] / tone[0]
    assert light[(height < -3.2) & (inner > 2)].min() > 0.8, ("no smudge under the chin", light[(height < -3.2) & (inner > 2)].min())
    fringe, behind = (height > 0.58) & (depth < 0.0), (depth > 1.5) & (height > -0.8) & (height < 1)
    assert fringe.any() and light[fringe].max() < 0.5 and light[(height > 1.2) & (inner < 57)].max() < 0.5 and light[behind].max() < 0.5, "the hair stays where it was"
    assert light[(depth < 0) & (height < 0.1) & (height > -0.3)].min() > 0.85, "and does not grow over the face"
    look.old_hair = "none"
    light = skin.lch(read(skin.painted(look)[0], look.at))[:, 0] / tone[0]
    assert light[fringe | behind].min() > 0.7, ("none of it under hair that closes on the skin", light[fringe | behind].min())


def test_the_scalp_under_hanging_hair():
    """Lúcia's old hairline showed under her new one, a grey strip with steps in it. Under hair that hangs free only what lies behind the ears is painted: softly,
    in the colour of that hair, whatever the old map had there, and not below the ears: Dona Rosa's hair is tucked behind hers."""
    for old in (True, False):
        look = head("female", LIGHT)
        look.old_hair, look.hair = "behind", np.array([28.0, 24.0, 57.0])
        places, there = on_map(look)
        _, back, up = np.moveaxis(places, 2, 0)
        if old:
            look.map[there & ((up > 0.3) | (back > -0.05) & (up > -0.9)), :3] = (0.36, 0.35, 0.30)
        image, _, tone = skin.painted(look)
        marks = skin.on_face([look.nose, look.mouth, look.chin], look.right, look.left)
        across, depth, height = skin.by_marks(skin.on_face(look.points, look.right, look.left), *marks[:, 2]).T
        inner, seen = np.arange(len(look.points)) // 90 < 57, skin.lch(read(image, look.at))
        for said, bare in (("nothing of it in front, nor of the old hairline, nor beside a tucked ear", depth < 1.45), ("the neck bare", height < -1.7), ("nor below the ears", (depth < 1.6) & (height < -0.65)), ("nor on the side of the neck", (across > 0.72) & (height < -1.0))):
            assert (bare & inner).sum() > 20 and seen[bare & inner, 0].min() > 0.75 * tone[0], (old, said, seen[bare & inner, 0].min())
        behind = (depth > 2.05) & (height > 0.1) & inner
        assert (np.abs(seen[behind] - look.hair).max(axis=0) < (3, 3, 4)).all(), (old, "the colour of the hair behind", np.abs(seen[behind] - look.hair).max(axis=0))
        nape = (depth > 2.25) & (height > -0.7) & inner
        assert nape.sum() > 20 and seen[nape, 0].max() < 34, (old, "down to the nape", seen[nape, 0].max())
        # The game's own test looks at a nape so: a face there with less than 0.6 of the light of those within three centimetres is a fault. With some room, for
        # hair darker than this.
        faces = np.flatnonzero((depth[look.triangles].min(axis=1) > 1.6) & inner[look.triangles].all(axis=1) & (height[look.triangles].max(axis=1) < 0.4))
        middle, luma = look.points[look.triangles[faces]].mean(axis=1), read(image, look.uv[look.loops[faces]].mean(axis=1)) @ (0.2126, 0.7152, 0.0722)
        share = min(one / np.median(luma[np.linalg.norm(middle - at, axis=1) < 0.03]) for one, at in zip(luma, middle))
        assert share > 0.7, (old, "no face of the nape much darker than those beside it", share)
        ring = skin.lch(read(image, np.stack([0.18 + 0.42 * np.linspace(0.5, 0.98, 206), np.full(206, 0.25 + 0.6 * 0.58)], axis=1)))[:, 0]
        assert ring.min() < 32 and np.abs(np.diff(ring)).max() < 5, (old, "softly, a texel to the next", np.abs(np.diff(ring)).max())


def test_a_neck_as_dark_as_it_was():
    """The five of the cast whose neck was much darker than their face came out four to six points lighter there."""
    for darker in (0.0, 10.0):
        look = head("female", LIGHT)
        neck = look.points[:, 2] < 1.518
        look.share_head = 1.0 - neck
        places, there = on_map(look)
        look.map[there & (places[..., 2] < -3.03), :3] = skin.rgb(skin.lch(LIGHT) - (darker, 0, 0))
        image, _, tone = skin.painted(look)
        some = skin.neck_spot(look, skin.on_face(look.points, look.right, look.left))
        now, was = (skin.lch(skin.shown_colour(look, some, lambda uv: read(one, uv)[:, :3], uv))[0] for one, uv in ((image, look.uv), (look.map, look.came)))
        assert some.sum() > 40 and abs(was - (skin.lch(LIGHT)[0] - darker)) < 0.5 and abs(now - was) < 3, (darker, "within three points of what it was", some.sum(), now, was)


def test_a_dent_under_the_chin_is_no_patch():
    look = head("female", LIGHT)
    look.chin = np.array([0, -0.06, 1.5])  # the lowest part of the egg is the under side of the chin
    under = look.points - look.chin
    look.open = 1 - 0.6 * np.exp(-(under[:, 0] / 0.012) ** 2 - ((under[:, 1] - 0.014) / 0.02) ** 2) * (under[:, 2] < 0.004)
    image, _, tone = skin.painted(look)
    seen, dent = skin.lch(read(image, look.at))[:, 0], look.open < 0.6
    ring = (look.open > 0.97) & (np.abs(under[:, 0]) < 0.04) & (np.abs(under[:, 1] - 0.014) < 0.04) & (under[:, 2] < 0.004)
    assert dent.any() and ring.any() and seen[dent].min() > np.median(seen[ring]) - 3, ("some have one there, and it came out red", seen[dent].min(), np.median(seen[ring]))


def test_an_old_face_keeps_its_lines():
    line = ((0.0, 0.0), (1.0, 0.0))
    share = skin.stroke(np.array([[0.5, 0.0], [0.5, 0.05], [0.5, -0.05], [0.02, 0.0], [0.98, 0.0], [0.5, 0.5]]), line, (0.02, 0.06))
    assert share[0] > 0.99 and share[1] < 0.01 < 0.4 < share[2] and max(share[3:]) < 0.1, ("sharp on one side, soft on the other, gone at its ends", share)
    lost = {}
    for sex, colour in (("female", LIGHT), ("male", BROWN)):
        _, young, _, tone = plain(sex, colour)
        look = head(sex, colour)
        look.old = True
        old, _, tone_old = skin.painted(look)
        assert np.abs(tone - tone_old).max() < 1.5, "the tone is the same"
        change = (skin.lch(read(old, look.at))[:, 0] - skin.lch(read(young, look.at))[:, 0]) / tone[0]
        places = skin.on_face(look.points, look.right, look.left)
        front = look.normals[:, 1] < -0.3
        cheek = front & (places[:, 0] > 0.2) & (places[:, 0] < 0.75) & (places[:, 2] < -0.35) & (places[:, 2] > -1.1)
        brow = front & (places[:, 0] < 0.5) & (places[:, 2] > 0.45) & (places[:, 2] < 1.1)
        lost[sex] = -change[cheek].min(), -change[brow].min()
        assert 0.05 < lost[sex][0] < 0.17 and 0.02 < lost[sex][1] < 0.12, (sex, "folds beside the mouth, lines on the forehead: seen, and no scars", lost[sex])
        assert (change[front] < -0.02).mean() < 0.30 and np.abs(change[places[:, 1] > 1.0]).max() < 0.03, (sex, "and the rest of the head as it was", (change[front] < -0.02).mean())
    assert lost["female"][1] < lost["male"][1], "a woman's forehead has less of them"


def a_mouth(sex="male"):
    """A flat face with a mouth: a sheet slit from corner to corner, the upper lip hanging 2 mm over the lower one."""
    x, z = np.meshgrid(np.linspace(-0.045, 0.045, 61), np.linspace(-0.03, 0.03, 41), indexing="xy")
    number, columns = np.arange(x.size).reshape(41, 61), np.abs(x[0]) < 0.0205
    upper = number.copy()
    upper[20, columns] = x.size + np.arange(columns.sum())
    points = np.stack([x.ravel(), np.full(x.size, -0.08), z.ravel()], axis=1)
    over = 1 - (x[0][columns] / 0.0205) ** 2
    points = np.concatenate([points, points[number[20, columns]] + np.stack([0 * over, -0.002 * over, -0.002 * over], axis=1)])
    points[number[20, columns]] += np.stack([0 * over, 0.001 * over, 0.001 * over], axis=1)
    points[:, 2] += 1.55
    low = lambda rows: np.concatenate([np.stack([rows[0][:-1], rows[0][1:], rows[1][1:]], axis=1), np.stack([rows[0][:-1], rows[1][1:], rows[1][:-1]], axis=1)])
    triangles = np.concatenate([low((number if row < 20 else upper)[row:row + 2]) for row in range(40)])
    at = np.stack([0.7 + points[:, 0], 0.4 + points[:, 2] - 1.55], axis=1)
    line = {"middle": 0.0, "half": 0.017, "medians": None, "centres": np.array([-0.015, 0.015]), "curve": np.array([1.55]), "depth": np.array([-0.08]), "tall": skin.LIPS_TALL[sex]}
    return SimpleNamespace(points=points, triangles=triangles, loops=np.arange(3 * len(triangles)).reshape(-1, 3), uv=at[triangles.ravel()], place=np.arange(len(points)), first=np.arange(len(points)),
                           lining=np.zeros(len(points), bool), right=np.array([-0.032, -0.08, 1.615]), left=np.array([0.032, -0.08, 1.615]), mouth=np.array([0, -0.082, 1.55]), lip_line=line)


def test_neither_lip_goes_past_the_line():
    there, across, up = skin.held(np.array([1.0, 1.0, -1.0, -1.0, 0.0]), np.ones(5, bool), np.full(5, 0.5), np.array([0.8, 0.3, 0.2, 0.7, 0.3]))
    assert there.all() and np.allclose(up, (0.8, 0.5, 0.2, 0.5, 0.3)), up


def test_each_lip_is_told_apart():
    """Dona Marta's mouth is half a millimetre off the middle: one corner held her lips together, both were upper ones, and the lower was painted as its inside."""
    for off in (0.0, 0.0009, -0.0015):
        look = a_mouth()
        look.lip_line["middle"] = look.mouth[0] = off
        half = skin.half_mouth(look, off, 1.55)
        assert abs(half - 0.021 - abs(off)) < 1e-6, ("the opening, from its middle to the end that is further", half)
        near, side = skin.lip_pieces(look, off, 1.55, half)
        middle, high = np.abs(look.points[:, 0]) < 0.012, look.points[:, 2] - 1.55
        slit = np.arange(len(side)) >= len(side) - 27  # the edge of the upper lip, which hangs over the lower one
        assert near.any() and (side[middle & (high > 0.0012) & (high < 0.006)] == 1).all() and (side[middle & slit] == 1).all(), (off, "the upper lip")
        assert (side[middle & ~slit & (high < 0.0011) & (high > -0.006)] == -1).all(), (off, "the lower lip")


def test_the_inside_of_the_lips():
    """A dark red that begins with the tone a lip has where it goes under the other, the lower one lighter than the upper one: a face of Tião's upper lip that
    began as the lower one does was a light speck in it. Past the corner of the mouth it is the skin of the cheek, or an opening mouth has claws there."""
    ways, same = np.linspace(0, 1, 40), np.ones(40)
    for sex, colour, upper in (("female", LIGHT, False), ("female", LIGHT, True), ("male", BROWN, False), ("male", BROWN, True)):
        _, image, _, tone = plain(sex, colour)
        seen = lambda inward, aside: skin.lch(read(image, skin.pocket_uv(inward, aside, upper)))
        inwards, outwards, cheek = seen(ways, 0.2 * same), seen(0.85 * same, 1.25 * ways), seen(ways, 1.22 * same)
        lip = tone + skin.lip_tone(np.array([0.6]), np.array([0.75 if upper else 0.25]), sex)[0][0] * (tone[0] / 75, tone[1] / 32, 1)
        assert np.abs(inwards[0] - lip).max() < 2, (sex, "the tone of the lip", inwards[0], lip)
        assert np.abs(inwards[-1] - skin.INSIDE[0]).max() < 1.5 and np.abs(np.diff(inwards[:, 0])).max() < 0.1 * tone[0], (sex, "dark red inside, and softly", inwards[-1])
        assert np.diff(outwards[:, 0]).min() > -0.5 and np.abs(cheek[:, 0] - tone[0]).max() < 0.08 * tone[0] and np.abs(cheek[:, 2] - tone[2]).max() < 5, (sex, "skin past the corner", cheek[:, 0].min(), tone)


def test_a_shut_mouth_hides_the_inside_of_the_lips():
    """It was plain skin, a texel or two wide: with the mouth open a strip of it stood inside Lúcia's lower lip, and the corners of Carlos's were a hatch."""
    look = a_mouth()
    look.lip_side = np.zeros(len(look.points))
    deep, hidden = skin.hidden_lips(look)
    middle = look.points[look.triangles].mean(axis=1)
    under = (middle[:, 1] > -0.0805) & (np.abs(middle[:, 0]) < 0.010) & (np.abs(middle[:, 2] - 1.55) < 0.002)
    assert hidden.any() and np.abs(middle[hidden, 2] - 1.55).max() < 0.0015 and np.abs(middle[hidden, 0]).max() < 0.0205, "only what the upper lip hangs over, and no face of which more than a little is seen"
    assert (hidden & under).any() and deep[look.triangles[hidden]].max() * 0.064 < 0.0025, ("as deep as the one lies behind the other", deep.max() * 0.064)
    look.mouth_half = 0.33
    uv = skin.mouth_pocket(look, deep, hidden)
    moved = (uv != look.uv).any(axis=1).reshape(-1, 3)
    there, inward, aside, upper = skin.in_pocket(uv)
    assert not upper[there].any(), "and none of the upper lip if there is none"
    assert (moved.any(axis=1) == hidden).all() and (there.reshape(-1, 3).all(axis=1) == hidden).all(), "those on their patch and no other face"
    lies, goes, shown = deep[look.triangles[hidden]].ravel(), inward[there], np.isin(look.triangles[hidden].ravel(), look.triangles[~hidden])
    assert shown.any() and goes[shown].max() < skin.POCKET_LINE + 0.01, "where a lip goes under it is the lip it was"
    assert goes[~shown].min() > skin.POCKET_LINE and np.diff(goes[~shown][np.argsort(lies[~shown])]).min() > -1e-6, "and from there the deeper the further in"
    assert np.allclose(aside[there], np.abs(look.points[look.triangles[hidden]].reshape(-1, 3)[:, 0]) / 0.064 / 0.33, atol=0.02), "and as far aside as they are"
    taken = a_mouth()
    left, bottom = skin.POCKET[:2]
    taken.uv[-3:] = (left + 0.01, bottom + 0.05), (left + 0.02, bottom + 0.05), (left + 0.02, bottom + 0.06)
    taken.mouth_half, taken.lip_side = 0.33, look.lip_side
    assert skin.mouth_pocket(taken, deep, hidden) is None, "nothing is laid over what is there"


def test_the_mouth_has_room_of_its_own():
    """The line of a man's lips ran over the lower one, where the edge of the mesh is rolled in, and on the face a lip is five texels tall."""
    look = a_mouth("female")
    came = look.uv.copy()
    assert skin.with_mouth(look) is None
    line = look.lip_line
    assert abs(look.mouth_half * 0.064 - 0.021) < 1e-6, ("as wide as the opening, from corner to corner", look.mouth_half * 0.064)
    assert abs(np.polyval(line["curve"], 0) - 1.548) < 0.0004 and abs(np.polyval(line["curve"], 0.016) - 1.5492) < 0.0005, ("the lips meet where they are seen to", np.polyval(line["curve"], (0, 0.016)))
    apart = skin.in_pocket(look.uv)[0]
    assert apart.any() and (apart.reshape(-1, 3).sum(axis=1) % 3 == 0).all(), "what is hidden has its patch"
    moved = (look.uv != came).any(axis=1) & ~apart
    left, bottom, wide, tall = skin.ROOM
    inside = lambda uv: (uv[:, 0] > left) & (uv[:, 0] < left + wide) & (uv[:, 1] > bottom) & (uv[:, 1] < bottom + tall)
    assert moved.any() and inside(look.uv[moved]).all() and not inside(look.uv[~moved]).any()
    middle = look.points[look.triangles].mean(axis=1)
    near = (np.abs(middle[:, 0]) < 0.02) & (np.abs(middle[:, 2] - 1.55) < 0.002)
    assert (moved | apart).reshape(-1, 3)[near].all(), "all of the lips went"
    assert (look.lip_side[np.abs(look.points[:, 0]) < 0.015][look.points[np.abs(look.points[:, 0]) < 0.015, 2] > 1.553] >= 0).all() and set(look.lip_side) == {-1, 0, 1}, "which lip is which"
    corner = look.uv.reshape(-1, 3, 2)[moved.reshape(-1, 3)[:, 0]] * skin.SIZE
    covers = lambda corner: np.abs((corner[:, 1, 0] - corner[:, 0, 0]) * (corner[:, 2, 1] - corner[:, 0, 1]) - (corner[:, 1, 1] - corner[:, 0, 1]) * (corner[:, 2, 0] - corner[:, 0, 0])).sum() / 2
    area = covers(corner)
    held = len(skin.texels(corner / skin.SIZE, skin.SIZE)[0])
    assert area / held < 1.03, ("no two faces on one texel", area, held)
    upper, lower = (np.unique(skin.texels(look.uv.reshape(-1, 3, 2)[moved.reshape(-1, 3)[:, 0] & (look.lip_side[look.triangles] == one).all(axis=1)], skin.SIZE)[0]) for one in (1, -1))
    assert len(upper) and len(lower) and not np.intersect1d(upper, lower).size, "nor a texel of both lips"
    was = came.reshape(-1, 3, 2)[moved.reshape(-1, 3)[:, 0]] * skin.SIZE
    assert area > 8 * covers(was), "and many times finer"
    taken = a_mouth()
    taken.uv[-3:] = (left + 0.1, bottom + 0.05), (left + 0.11, bottom + 0.05), (left + 0.11, bottom + 0.06)
    came = taken.uv.copy()
    assert "room" in skin.with_mouth(taken), "it says so if something lies there already"
    assert ((taken.uv == came).all(axis=1) | skin.in_pocket(taken.uv)[0]).all(), "and the lips stay on the face"


def test_what_lies_where_the_pocket_would_be_is_no_lip():
    """The cheek of the people of `toon_start` lies on that patch of the map: their mouth got no pocket, and a red streak beside it."""
    look = a_mouth("female")
    left, bottom, wide, tall = skin.POCKET
    look.uv[-3:] = (left + 0.3 * wide, bottom + 0.3 * tall), (left + 0.6 * wide, bottom + 0.3 * tall), (left + 0.6 * wide, bottom + 0.6 * tall)
    assert "inside of the lips" in skin.with_mouth(look) and look.has_pocket is False
    assert skin.in_pocket(look.uv)[0].any() and not skin.in_pocket(look.uv, look)[0].any(), "it is skin like any other"
    given = a_mouth("female")
    assert skin.with_mouth(given) is None and np.array_equal(skin.in_pocket(given.uv, given)[0], skin.in_pocket(given.uv)[0]) and skin.in_pocket(given.uv, given)[0].any()


for name, test in list(globals().items()):
    if name.startswith("test_"):
        test()
        print("ok", name, flush=True)
print("test_toon_skin: ok")
