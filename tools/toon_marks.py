"""
    License information: data/licenses/makehuman_license.txt

    The marks of a face, a step of the pilot (`toon_pilot`) between `body` and the rest: `--steps body,marks,clothes,eyes,smile,skin,worn,hair`. The strokes of `toon_body` are wide
    pushes that are evened out afterwards, so a face comes out soft, and its shade is one tone made darker. This step comes after the evening and draws what a face is told by: the nose
    as planes, an edge on the jaw with a hollow under it, a flat chin, the cheekbone, one line for the mouth. The same lines are drawn in the paint, for a face is seen from its front,
    where a form alone hardly shows: skin in the shade gets redder and stronger, not only darker (`tints`).

    How much of it somebody gets is one number (`much_for`), told by their kind or for them alone, and by TOON_MARKS for a run: "0" for nobody, "0.5" for everybody, "carlos=0.6,lucia=0"
    for some. Nobody gets the whole: 1 is more than a face should have. At 0 nothing is touched, and the result is the file the chain makes without this step. Who has a face by
    measures of their own (`toon_face`) has their marks in them, and gets none.

    The lids, the lashes, the eyebrows, the lips and the skin are drawn by the steps that follow, so for a character with marks this step has them read other numbers and adds its tones to
    the finished map (`drawn_by`). No other character sees any of it.

    The rule of the jaw, the way a stroke fades (`exp(-d)` of the squares) and the first sizes of the strokes follow `src/head/anatomy.js` and `src/portrait/accents.js` of Humanoit,
    Copyright (c) 2026 Avetis Zakharyan and Humanoit contributors, MIT License (data/licenses/humanoit_license.txt). Nothing of its meshes or its lists of points is here: where the jaw
    and the nose of somebody are is read off their own skin (`jaw_line`, `nose_plan`).

    The first half has no bpy: `tests/test_toon_marks.py`.
"""
import importlib
import os
from contextlib import contextmanager

import numpy as np

# How much of the marks each kind of person gets, and those who get a number of their own.
MUCH, OWN = {"male": 0.5, "male-old": 0.4, "female": 0.35, "female-old": 0.25}, {}

# Heights as the table below tells them, and what they are on the face of somebody: 0.6 under the chin, the chin, where the lips meet, the tip of the nose, the eyes, 1 over them.
LEVELS = (-2.43, -1.83, -1.1125, -0.5625, 0.0, 1.0)
# (name, middle, reach, push, how much on a man, on a woman): each across (both sides get it), back (the front is less than 0) and up, in eye distances from the middle between the
# eyes; a push goes away from the middle line, to the back and up. The whole of it is more than any face should have: about half is meant.
MARKS = (
    ("bone of the brow", (0.55, -0.16, 0.22), (0.42, 0.375, 0.22), (0.0, -0.060, 0.0), 1.2, 0.0),
    ("cheekbone, out", (0.83, -0.03, -0.47), (0.27, 0.33, 0.30), (0.053, -0.022, 0.0), 1.0, 0.60),
    ("cheekbone, up", (0.73, -0.08, -0.53), (0.375, 0.44, 0.33), (0.0, 0.0, 0.070), 1.0, 0.60),
    ("hollow of the cheek", (0.80, 0.11, -0.89), (0.31, 0.375, 0.36), (-0.047, 0.056, 0.0), 1.1, 0.15),
    ("corner of the jaw", (0.84, 0.67, -1.375), (0.25, 0.375, 0.22), (0.072, 0.0, -0.030), 0.9, 0.0),
    ("shelf of the lower lip", (0.0, -0.40, -1.21), (0.26, 0.20, 0.10), (0.0, -0.022, 0.0), 0.6, 0.50),
    ("under the lower lip", (0.0, -0.33, -1.38), (0.30, 0.22, 0.12), (0.0, 0.030, 0.0), 0.45, 0.40),
    ("ball of the chin", (0.0, -0.33, -1.58), (0.31, 0.25, 0.16), (0.0, -0.034, 0.0), 1.0, 0.60),
    # Two corners make the chin flat from below, where one round went from cheek to cheek.
    ("corner of the chin", (0.31, -0.22, -1.74), (0.15, 0.26, 0.17), (0.022, -0.022, -0.062), 1.0, 0.25),
    # The skin beside the corner of the mouth lies in a dent, and that was a grey stain from the front. Wide and shallow: a smile folds the skin there.
    ("beside the mouth", (0.46, -0.22, -1.06), (0.18, 0.26, 0.18), (0.0, -0.020, 0.0), 1.0, 0.50),
)
# The edge of the jaw: how much, how wide the edge and the hollow are and how far the hollow lies under it, and what they push (out, back, up).
JAW = {"male": 1.3, "female": 0.2}
RIM, UNDER, UNDER_AT = 0.156, 0.172, 0.234
RIM_PUSH, UNDER_PUSH = (0.0375, -0.0125, -0.014), (-0.048, 0.0, 0.0375)
# Where the skin of a jaw turns downwards: the height at which its normal goes under TURNS, looked for between these depths.
TURNS, JAW_FROM, JAW_TO = -0.62, -0.10, 0.70
# The nose as planes. Along it, 0 is the eyes and 1 the tip: half the width of its flat top and how far its sides take to come down to the cheek (eye distances), how straight its
# back runs from the brow to the tip, and how much of the planes it takes. A woman's is small and round, and stays so.
ALONG = (-0.40, 0.0, 0.5, 1.0)
NOSE = {"male": {"top": (0.135, 0.105, 0.110, 0.140), "side": (0.10, 0.10, 0.11, 0.13), "straight": 0.90, "much": 1.0},
        "female": {"top": (0.10, 0.075, 0.070, 0.090), "side": (0.10, 0.10, 0.11, 0.12), "straight": 0.30, "much": 0.40}}

# What the paint of the skin gets on the same lines: (name, middle, reach, change, man, woman). Heights by the marks of the face (`toon_skin.by_marks`: 0 the eyes, -1 the tip of the
# nose, -2 the mouth, -3 the chin). A change is lightness, strength of the colour and its angle (less is redder). Skin in the shade gains colour, for light goes through it: shade that
# only darkens is a grey stain.
TINTS = (
    ("socket, by the nose", (0.27, -0.15, 0.15), (0.14, 0.40, 0.13), (-20.0, 8.0, -5.0), 1.0, 0.6), ("socket, over the lid", (0.54, -0.15, 0.24), (0.27, 0.40, 0.09), (-9.0, 8.0, -5.0), 1.0, 1.0),
    ("under the inner corner", (0.26, -0.15, -0.30), (0.10, 0.40, 0.24), (-16.0, 11.0, -3.0), 1.0, 0.4), ("under the eye", (0.56, -0.10, -0.48), (0.30, 0.50, 0.16), (-1.0, 11.0, -3.0), 1.0, 0.7),
    ("beside the nose", (0.34, -0.20, -0.80), (0.10, 0.40, 0.30), (-9.0, 8.0, -2.0), 1.0, 0.5), ("foot of the nose", (0.30, -0.20, -1.08), (0.10, 0.40, 0.14), (-9.0, 9.0, 0.0), 1.0, 0.6),
    ("under the tip", (0.0, -0.35, -1.20), (0.22, 0.40, 0.10), (-13.0, 14.0, -4.0), 1.0, 0.8), ("apple of the cheek", (0.62, -0.10, -0.95), (0.26, 0.60, 0.36), (-2.0, 9.0, -3.0), 1.0, 1.0),
    ("outer cheek", (0.96, 0.15, -0.85), (0.24, 0.70, 0.50), (-12.0, 7.0, -9.0), 1.0, 0.4), ("hollow of the cheek", (0.84, 0.15, -1.50), (0.23, 0.70, 0.42), (-9.0, 7.0, -13.0), 1.0, 0.2),
    ("side by the mouth", (0.72, 0.20, -2.05), (0.21, 0.70, 0.36), (-7.0, 8.0, -9.0), 1.0, 0.2), ("beside the mouth", (0.46, -0.10, -1.95), (0.13, 0.40, 0.22), (3.0, 10.0, -1.0), 1.0, 0.8),
    ("over the lip", (0.10, -0.35, -1.55), (0.20, 0.40, 0.15), (-6.0, 5.0, 0.0), 1.0, 0.4), ("under the lip", (0.0, -0.30, -2.30), (0.24, 0.40, 0.15), (13.0, 11.0, 0.0), 1.0, 0.6),
    ("side of the chin", (0.36, -0.10, -2.66), (0.13, 0.40, 0.22), (-6.0, 9.0, 0.0), 1.0, 0.6))
NOSE_SIDE, NOSE_TOP, JAW_EDGE, UNDER_JAW = (-15.0, 8.0, -2.0), (2.5, 0.0, 0.0), (-12.0, 24.0, -6.0), (-5.0, 17.0, -4.0)
SIDE_PART, EDGE_PART = {"male": 1.0, "female": 0.35}, {"male": 1.0, "female": 0.35}
# The fold over the lid as a line: so far over the edge of the opening, half as wide as this (eye distances), and its change.
CREASE_AT, CREASE_WIDE, CREASE = 0.088, 0.020, (-14.0, 9.0, -5.0)
# The lips: what their tone, the light on the lower one, the line between them, its width and its ends come to (from the values of `toon_skin`), all at the whole of the marks.
LIPS_TO = {"male": {"tone": (-3.0, 6.0, -8.0), "upper": -4.0, "lower": 7.0, "line": -36.0}, "female": {"tone": (-13.0, 12.0, -16.0), "upper": -5.0, "lower": 6.0, "line": -30.0}}
LINE_WIDE_TO, LINE_ENDS_TO = {"male": 0.060, "female": 0.065}, {"male": (0.96, 0.80), "female": (0.88, 0.62)}
# The line of the upper lashes gets so many times as tall, and the inner ends of the eyebrows come down so far (eye distances).
LASHES, BROWS = {"male": 2.2, "female": 1.35}, {"male": (-0.060, -0.030, 0.0, 0.004, 0.0), "female": (0.0, 0.0, 0.0, 0.0, 0.0)}


def smooth(low, high, value):
    share = np.clip((np.asarray(value, float) - low) / (high - low), 0, 1)
    return share * share * (3 - 2 * share)


def bell(value):
    return np.exp(-np.square(value))


def told(places, nose, mouth, chin):
    """Places of a face (n x 3: across, back, up in eye distances from the middle between the eyes) with their heights as the table tells them. `nose`, `mouth` and `chin` are the
    heights of those on this face."""
    out = np.array(places, float)
    out[:, 2] = np.interp(out[:, 2], (chin - 0.6, chin, mouth, nose, 0.0, 1.0), LEVELS) + np.maximum(out[:, 2] - 1, 0)
    return out


def outwards(points, triangles):
    """The normal of each point (n x 3) as the surface has it now, one for all the points of a place: those a file brings along are of the shape it had."""
    place = np.unique(np.round(np.asarray(points) * 2e4).astype(np.int64), axis=0, return_inverse=True)[1].ravel()
    total, flat = np.zeros((place.max() + 1, 3)), np.cross(points[triangles[:, 1]] - points[triangles[:, 0]], points[triangles[:, 2]] - points[triangles[:, 0]])
    for corner in range(3):
        np.add.at(total, place[triangles[:, corner]], flat)
    return (total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-12))[place]


def jaw_line(places, normals, chin):
    """The edge of the jaw of somebody as a line: its height at the depth of the eyes and how much it rises to the back (heights in eye distances), from the places of the skin and
    its normals. Slice by slice from beside the chin to under the ear, it is where the skin turns from the side to below; None when fewer than five slices show it."""
    found = []
    across, back, up = np.abs(places[:, 0]), places[:, 1], places[:, 2]
    for depth in np.arange(JAW_FROM, JAW_TO, 0.05):
        mine = (np.abs(back - depth) < 0.08) & (across > 0.15) & (up < chin + 0.75) & (up > chin - 0.1) & (normals[:, 0] * np.sign(places[:, 0]) > -0.2) & (normals[:, 1] < 0.6)
        if mine.sum() < 8:
            continue
        levels = np.arange(chin + 0.70, chin - 0.06, -0.02)
        near = np.exp(-(((levels[:, None] - up[mine]) / 0.05) ** 2))
        turn = (near * normals[mine, 2]).sum(axis=1) / np.maximum(near.sum(axis=1), 1e-9)
        below = (turn < TURNS) & (near.sum(axis=1) > 0.3)
        # The last way down that ends under it: a dent of the cheek higher up is no jaw.
        last = np.flatnonzero(below[1:] & ~below[:-1])
        if len(last):
            k = last[-1]
            found.append((depth, levels[k] - 0.02 * (turn[k] - TURNS) / max(turn[k] - turn[k + 1], 1e-9)))
    if len(found) < 5:
        return None
    depth, level = np.array(found).T
    keep = np.ones(len(depth), bool)
    for _ in range(3):
        rise, height = np.polyfit(depth[keep], level[keep], 1)
        off = np.abs(level - height - rise * depth)
        keep = off <= max(2 * np.median(off), 0.03)
    return float(height), float(np.clip(rise, 0.2, 0.7))


def from_jaw(places, line):
    """How far under the edge of the jaw each place is (eye distances, less than 0 over it)."""
    return line[0] + line[1] * places[:, 1] - places[:, 2]


def steps(places, sex, levels, line, much, eyes):
    """How far each place of a face goes (n x 3, eye distances). `levels`: the heights of nose, mouth and chin; `line`: `jaw_line`; `eyes`: how much each belongs to an eye (0..1),
    which stays, or it would no longer shut on its globe."""
    side, here = np.sign(places[:, 0]), told(places, *levels)
    here[:, 0] = np.abs(here[:, 0])
    out = np.zeros_like(here)
    for _, middle, reach, push, man, woman in MARKS:
        out += (man if sex == "male" else woman) * np.exp(-(((here - middle) / reach) ** 2).sum(axis=1))[:, None] * push
    if line is not None:
        across, back, far = here[:, 0], here[:, 1], from_jaw(places, line)
        part = JAW[sex] * smooth(1.125, 0.735, back) * smooth(-0.20, 0.11, back) * smooth(0.19, 0.47, across)
        out += (part * bell(far / RIM))[:, None] * RIM_PUSH + (part * bell((far - UNDER_AT) / UNDER))[:, None] * UNDER_PUSH
    out[:, 0] *= side * np.tanh(16 * here[:, 0])
    return much * (1 - np.asarray(eyes, float))[:, None] * out


def nose_plan(places, normals, tip):
    """The nose of somebody as `nose_step` needs it: heights along it (eye distances), how far back its ridge lies there and how far back the cheek beside it does."""
    across, back, up = np.abs(places[:, 0]), places[:, 1], places[:, 2]
    heights, out = np.arange(tip - 0.16, 0.40, 0.02), []
    # Only what looks to the front: in the nostrils and behind the lids there is skin as well, far back.
    front = (back < -0.12) & (normals[:, 1] < -0.25)
    for mine in (front & (across < 0.06), front & (across > 0.27) & (across < 0.40)):
        near = np.exp(-(((heights[:, None] - up[mine]) / 0.045) ** 2)) + 1e-9 * np.exp(-np.abs(heights[:, None] - up[mine]))
        out.append((near * back[mine]).sum(axis=1) / near.sum(axis=1))
    return heights, out[0], out[1]


def nose_top(up, tip, sex):
    """Half the width of the flat top of a nose at these heights."""
    return np.interp(up / tip, ALONG, NOSE[sex]["top"])


def nose_step(places, sex, plan, tip):
    """How far back each place goes (eye distances) for the nose to be a flat top, two edges and two sides, its ridge straighter from the brow to the tip. It only comes forward on the
    ridge: a hump is somebody's own."""
    look, (heights, ridge, cheek) = NOSE[sex], plan
    across, back, up = np.abs(places[:, 0]), places[:, 1], places[:, 2]
    brow, end = 0.20, tip + 0.05
    read = lambda values, at: np.interp(at, heights, values)
    share = np.clip((brow - up) / (brow - end), 0, 1)
    straight = read(ridge, brow) + (read(ridge, end) - read(ridge, brow)) * share
    top = read(ridge, up)
    top = top + look["straight"] * np.minimum(straight - top, 0) * smooth(brow + 0.10, brow - 0.06, up)
    down = np.clip((across - nose_top(up, tip, sex)) / np.interp(up / tip, ALONG, look["side"]), 0, 1)
    aim = top + (read(cheek, up) - top) * down
    # The top goes on to the tip, the sides end before the wings: those are somebody's own, and the rim of a nostril is too fine to be pushed from one side.
    beside = smooth(-0.02, 0.07, across - nose_top(up, tip, sex))
    part = smooth(0.33, 0.24, across) * smooth(0.30, 0.10, up) * ((1 - beside) * smooth(tip - 0.03, tip + 0.06, up) + beside * smooth(tip + 0.01, tip + 0.16, up))
    # What lies behind the skin (the nostrils, the lining of the sockets) goes along with the skin before it: how far a place goes is told by where the skin is, not by where it is.
    skin = read(ridge, up) + (read(cheek, up) - read(ridge, up)) * smooth(0.10, 0.30, across)
    behind = smooth(0.02, 0.10, back - skin)
    go = np.clip(aim - back + (back - skin) * behind, -0.12, 0.08)
    # On the top nothing goes back: the line of the ridge is an evened one, and the tip would be blunted by it.
    sides = smooth(-0.03, 0.02, across - nose_top(up, tip, sex))
    return look["much"] * part * (sides * go + (1 - sides) * np.minimum(go, 0)) * smooth(0.10, -0.02, back)


def tints(places, by_marks, sex, tip, line, much):
    """What the marks do to the tone of each place of the skin (n x 3: lightness, strength of the colour, angle). `places`: across (to either side), back and up in eye distances;
    `by_marks`: the same with their heights by the marks. Where two meet they share the place, so they do not add to a stain."""
    man = sex == "male"
    parts = [((m if man else w) * np.exp(-(((by_marks - middle) / reach) ** 2).sum(axis=1)), change) for _, middle, reach, change, m, w in TINTS]
    across, back, up = places.T
    edge = nose_top(up, tip, sex)
    along = smooth(0.24, 0.08, up) * smooth(tip - 0.05, tip + 0.03, up) * (back < 0.1)
    parts.append((SIDE_PART[sex] * 1.6 * along * smooth(edge - 0.012, edge + 0.035, across) * smooth(edge + 0.19, edge + 0.08, across), NOSE_SIDE))
    parts.append((0.8 * along * smooth(edge, edge - 0.04, across), NOSE_TOP))
    if line is not None:
        far, ends = from_jaw(places, line), smooth(1.10, 0.75, back)
        parts.append((EDGE_PART[sex] * 1.6 * ends * smooth(-0.07, 0.05, far) * smooth(0.36, 0.12, far), JAW_EDGE))
        parts.append((EDGE_PART[sex] * ends * smooth(0.10, 0.30, far) * smooth(1.0, 0.45, far), UNDER_JAW))
    shares, changes = np.array([part for part, _ in parts]), np.array([change for _, change in parts], float)
    return much * (shares.T @ changes) / np.maximum(shares.sum(axis=0), 1)[:, None]


def crease(spots, rims):
    """How much of the line of the fold over an eye each place takes: `spots` (n x 2: to the side and up) and the edges of the openings, all in eye distances seen from the front."""
    out = np.zeros(len(spots))
    for rim in rims:
        near = np.flatnonzero(np.abs(spots - rim.mean(axis=0)).max(axis=1) < 0.6)
        inner, outer = rim[np.argmin(np.abs(rim[:, 0]))], rim[np.argmax(np.abs(rim[:, 0]))]
        way = np.roll(rim, -1, axis=0) - rim
        off = spots[near][:, None] - rim[None]
        along = np.clip((off * way).sum(axis=2) / np.maximum((way ** 2).sum(axis=1), 1e-12), 0, 1)
        far = np.linalg.norm(off - along[..., None] * way, axis=2).min(axis=1)
        across = (spots[near, 0] - inner[0]) / (outer[0] - inner[0])
        over = spots[near, 1] > inner[1] + (outer[1] - inner[1]) * np.clip(across, 0, 1) + 0.03
        out[near] = np.maximum(out[near], over * bell((far - CREASE_AT) / CREASE_WIDE) * smooth(-0.02, 0.22, across) * smooth(1.06, 0.86, across))
    return out


def turned_over(before, after, triangles):
    """How many triangles of a mesh a step turns over: their normal points the other way than it did."""
    normal = lambda points: np.cross(points[triangles[:, 1]] - points[triangles[:, 0]], points[triangles[:, 2]] - points[triangles[:, 0]])
    return int(((normal(before) * normal(after)).sum(axis=1) < 0).sum())


def much_for(name, kind, asked=None, measured=False):
    """How much of the marks somebody gets (0 to 1): what `asked` (TOON_MARKS) says of them or of everybody, or nothing for a face that is `measured`, or their own number, or that
    of their kind."""
    words = {}
    for word in filter(None, (word.strip() for word in (asked or "").split(","))):
        who, _, number = word.rpartition("=")
        words[who.strip()] = float(number)
    much = words.get(name, words.get("", 0.0 if measured else OWN.get(name, MUCH[kind])))
    if not 0 <= much <= 1:
        raise ValueError(f"marks of {name}: {much} is not from 0 to 1")
    return much


def between(value, whole, much):
    """The way from a value to what it is at the whole of the marks."""
    return tuple(a + (b - a) * much for a, b in zip(value, whole)) if isinstance(value, tuple) else value + (whole - value) * much


def marked_eyes(look, sex, much):
    """The numbers of `toon_eyes.look_of` for a face with marks: the line of the upper lashes taller, the inner ends of a man's eyebrows lower."""
    first, most, past = look["lash"]
    times = between(1.0, LASHES[sex], much)
    return {**look, "lash": (first * times, most * times, past), "brow": tuple((aside, up + much * down) for (aside, up), down in zip(look["brow"], BROWS[sex]))}


def marked_lips(skin, sex, much):
    """The numbers of `toon_skin` for the lips of a face with marks: one thin dark line and a light lower lip."""
    lips = {name: between(value, LIPS_TO[sex][name], much) if name in LIPS_TO[sex] else value for name, value in skin.LIPS[sex].items()}
    return {"LIPS": {**skin.LIPS, sex: lips}, "LINE_WIDE": {**skin.LINE_WIDE, sex: between(skin.LINE_WIDE[sex], LINE_WIDE_TO[sex], much)},
            "LINE_ENDS": {**skin.LINE_ENDS, sex: between(skin.LINE_ENDS[sex], LINE_ENDS_TO[sex], much)}}


@contextmanager
def in_place(module, **values):
    """Puts values in the place of some of a module's own, for as long as it lasts."""
    had = {name: getattr(module, name) for name in values}
    try:
        for name, value in values.items():
            setattr(module, name, value)
        yield
    finally:
        for name, value in had.items():
            setattr(module, name, value)


def drawn_by(module, values):
    """Has a step draw the marks of a character that has them (`scene.face_marks`), and run as it is written for any other. `values(scene, much)`: what it reads instead."""
    if hasattr(module.apply, "without_marks"):
        return
    plain = module.apply

    def apply(scene):
        much = getattr(scene, "face_marks", 0)
        if not much:
            return plain(scene)
        with in_place(module, **values(scene, much)):
            return plain(scene)

    apply.without_marks = plain
    module.apply = apply


def toned(skin, look, made, much):
    """The maps of a skin (as `toon_skin.painted` gives them) with the tones of the marks on them. Texel by texel, not from point to point of the mesh: an edge is sharper than the ten
    millimetres between two points of a cheek."""
    image, rough, tone = made
    texel, face, share = skin.texels(look.uv[look.loops], skin.SIZE)
    of = lambda values: (np.asarray(values, float)[look.triangles[face]] * share).sum(axis=1)
    here = (look.points[look.triangles[face]] * share[..., None]).sum(axis=1)
    right, left = np.asarray(look.right, float), np.asarray(look.left, float)
    unit, middle = float(np.linalg.norm(left - right)), (right + left) / 2
    marks, whole, places = (skin.on_face(points, right, left) for points in ([look.nose, look.mouth, look.chin], look.points, here))
    seen = (look.share_head > 0.3) & (whole[:, 2] < 0) & ~look.lining
    aside = (look.points[:, 0] - middle[0]) / unit
    line = jaw_line(np.column_stack([aside, whole[:, 1:]])[seen], outwards(look.points, look.triangles)[seen], marks[2, 2])
    change = tints(places, skin.by_marks(places, *marks[:, 2]), look.sex, marks[0, 2], line, much)
    rims = [(rim[:, [0, 2]] - middle[[0, 2]]) / unit for rim in look.rims if len(rim) >= 5]
    fold = (crease((here[:, [0, 2]] - middle[[0, 2]]) / unit, rims) * (places[:, 1] < 0.2))[:, None]
    change = change * (1 - 0.5 * fold) + much * fold * CREASE
    # Not on the lips, in the mouth, on hair that is painted, nor on the body.
    where = np.stack([(texel % skin.SIZE + 0.5) / skin.SIZE, (texel // skin.SIZE + 0.5) / skin.SIZE], axis=1)
    free = (of(look.lining.astype(float)) < 0.5) & ~skin.in_pocket(where, look)[0]
    if look.lip_line is not None:
        lip, across, up = skin.held(of(look.lip_side), *skin.lips_in_place(look.lip_line, here, unit))
        free = free * (1 - skin.lip_tone(across, up, look.sex)[1] * lip)
    near = smooth(marks[2, 2] - 1.1, marks[2, 2] - 0.6, places[:, 2]) * smooth(1.3, 1.0, places[:, 1])
    change *= (free * near * (1 - np.clip(of(look.thick), 0, 1)))[:, None]
    flat, some = np.array(image, float).reshape(-1, image.shape[-1]), np.abs(change).max(axis=1) > 0.05
    got = skin.lch(flat[texel[some]])
    # By the share of the person's own, as `toon_skin.laid` does: a dark skin is not blackened.
    got += change[some] * np.column_stack([got[:, 0] / 75, got[:, 1] / 32, np.ones(some.sum())])
    got[:, 0], got[:, 1] = np.clip(got[:, 0], 3, 98), np.maximum(got[:, 1], 0)
    flat[texel[some]] = skin.rgb(got)
    covered = np.zeros(skin.SIZE ** 2, bool)
    covered[texel] = True
    return skin.filled(flat.reshape(skin.SIZE, skin.SIZE, -1), covered.reshape(skin.SIZE, skin.SIZE), skin.rgb(tone)), rough, tone


# ---- in Blender

def form(scene, much):
    """The marks in the shape of a face. The brows go with the skin under them; every shape key keeps the move it makes. It comes before the step of the eyes, which lays the lids on
    the skin it finds."""
    import toon_body

    at, body = scene.marks(), scene.body
    there, _ = toon_body.frame(at)
    mouth = toon_body.mouth_level(scene, at)
    tip = there(at.nose)[2]
    levels = tip, -1.0 if mouth is None else mouth, there(at.chin)[2]
    points, faces = scene.points(body), scene.triangles(body)[0]
    places, normals = there(points), outwards(points, faces)
    outside = ~scene.lining()
    seen = (scene.share(body, "Head") * outside > 0.3)
    line = jaw_line(places[seen & (places[:, 2] < 0)], normals[seen & (places[:, 2] < 0)], levels[2])
    plan = nose_plan(places[seen], normals[seen], tip)

    def step_of(places):
        step = steps(places, scene.sex, levels, line, much, toon_body.lids(places))
        step[:, 1] += much * nose_step(places, scene.sex, plan, tip)
        return float(at.unit) * step

    step = step_of(places) * outside[:, None]
    keys = {key: scene.points(body, key) for key in scene.keys(body)}
    over = {key or "at rest": turned_over(had, had + step, faces) for key, had in {None: points, **keys}.items()}
    scene.move(body, step)
    scene.move(scene.brows, step_of(there(scene.points(scene.brows))))
    worst = max(over, key=over.get)
    scene.say(f"marks of the face, {much:.2f} of them: up to {1000 * np.linalg.norm(step, axis=1).max():.1f} mm; edge of the jaw",
              "not found" if line is None else f"{line[0]:+.2f} at the depth of the eyes, rising {line[1]:.2f}", f"; {over[worst]} triangles turned over ({worst})")


def apply(scene):
    """The step: the shape of the marks now, and their drawing by the steps of the eyes and of the skin when they come."""
    measured = importlib.import_module("toon_face").wanted_of(getattr(scene, "person", scene.name)) is not None
    much = scene.face_marks = much_for(scene.name, scene.kind, os.environ.get("TOON_MARKS"), measured)
    if not much:
        scene.say("no marks for this face")
        return
    form(scene, much)
    eyes, skin = importlib.import_module("toon_eyes"), importlib.import_module("toon_skin")
    look_of, painted = eyes.look_of, skin.painted
    drawn_by(eyes, lambda scene, much: {"look_of": lambda kind: marked_eyes(look_of(kind), scene.sex, much)})
    drawn_by(skin, lambda scene, much: {**marked_lips(skin, scene.sex, much), "painted": lambda look: toned(skin, look, painted(look), much)})
