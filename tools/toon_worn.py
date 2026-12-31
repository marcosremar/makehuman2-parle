"""
    License information: data/licenses/makehuman_license.txt

    What people wear on the head, for the pilot (`toon_pilot`): glasses, caps, straw hats, a turban band and a stud in the nose, made anew by
    this code on the head as it stands in the scene. What the cast came with goes, with its materials: it was made for the old bodies, which
    came out of the Character Creator, or nobody can say who made it. Necklaces and earrings are in `toon_jewels`,
    a towel in `toon_towel`; `apply` puts them on too.

    How they are made:
      - Everything is a set of closed pieces (`Pieces`): each looks outwards all round, so none needs a second side, and where one sees the
        inside of a thing (under a brim, through the opening of a cap) there is a face for it.
      - Everything is counted in distances between the eyes, from the point between them (`Face`), and heights from the brows and the ears
        (`Face.round`): a head of another shape gets the same thing in its own place. No number here is one of a body.
      - Glasses (`glasses`): `seat` finds how near the face the lenses may stand. The skin and the brows are given in every shape the face
        takes, and the frame keeps clear of all of them, shut lids and lashes too. An arm leaves the rim by a hinge, goes round the temple and
        over the root of the ear, and down behind it. Clear ones sit with their upper rim at the brow, wherever a face has it.
      - Every pair has glass in it, a mesh of its own that lets what is behind it through (`parted`, `glass_map`): a clear one a breath of blue, with a small slanting light beside the eye and
        not over it; a dark one so dark that one just sees the hair or the eye behind. (Asked for by the owner of the game on 2026-12-25: before that a clear pair was a wire.)
      - Sunglasses pushed up are the same glasses with other arms: `glasses_on` lays the lenses on the hair over the forehead, and leads each
        arm over the locks towards the ear, till its end goes in under them. The hair has to be there: the step that grows it asks for this
        at its end (`lay_on_hair`); till then they stand turned up over the bare head.
      - A cap (`cap`): `Crown` grows till the head has room under it everywhere, then come the seams of its panels; `Brim` is a flat sheet bent
        as its seam bends it, with an upper side, an under side and a round edge, and the cap sits as high as leaves the brows free to see. The
        hair that is short enough lies flat under it (`toon_hair_short.Hat`).
      - The opening of a cap is straight behind over its strap, and a ponytail may come out there: its middle 0.42 over the top of the ears, 0.36
        tall and about 1.1 wide, in distances between the eyes. `opening_of(scene)` gives the place in metres.
      - The straw hat (`hat`) has the same crown with a flat top, and a brim all round. A boater is stiff: its walls are as tall all round, and it is tipped back
        as one thing (`back`, `tall`), from an edge that lies over the hairline. The band (`band`) is laid on the skull from over the brows
        down to the nape, folded along its length, with a knot. The stud goes with the skin of the nose in every shape (`go_with_the_skin`).
      - The maps are painted from the same rules (`glasses_map`, `cap_map`, `hat_map`, `band_map`): the light on a round bar, the glint of a
        lens, stitches along the seams, rows of plaited straw, folds.

    PEOPLE has one entry a person: what it is, and its sizes and colours. The new people of Rio are not in it: `styles_of` asks `scene.who` first, and
    `of_rio` makes styles like those of what their table says (`worn`, see `toon_people`): glasses round or square, clear, or dark and pushed up; a boater or
    a straw hat with a broad brim; a cap that is closed behind. Metres, z up, the face to -y, the character's right at -x.
    Only numpy above `shapes_of_the_front`: the shapes can be tested without Blender.
"""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toon_hair_base as base  # noqa: E402
import toon_hair_short as short  # noqa: E402
from toon_hair import STYLE_OF  # noqa: E402
from toon_hair_base import smooth_step, unit  # noqa: E402

UP = np.array([0.0, 0.0, 1.0])

# ---- who wears what

# The middle line of a rim, seen from the front, for the character's left eye: places it goes through, across (outwards) and up from the
# middle of the lens, in distances between the eyes.
OUTLINES = {
    "round": tuple((np.cos(turn), np.sin(turn)) for turn in np.arange(12) * np.pi / 6),
    # A little broader than tall, as all clear glasses are on the pictures of the owner, the round ones and those with corners (`box`): 0.88 to 0.90 with their rims.
    "ring": tuple((np.cos(turn), 0.88 * np.sin(turn)) for turn in np.arange(12) * np.pi / 6),
    # Round below, a little flatter above, as an old pair of reading glasses.
    "panto": ((1.0, 0.18), (0.92, 0.62), (0.52, 0.86), (0.0, 0.92), (-0.52, 0.86), (-0.92, 0.58), (-0.98, 0.10), (-0.80, -0.46), (-0.40, -0.84), (0.05, -0.94), (0.50, -0.80), (0.86, -0.40)),
    "square": ((1.06, 0.10), (1.02, 0.52), (0.72, 0.72), (0.0, 0.76), (-0.72, 0.70), (-0.98, 0.46), (-1.00, 0.0), (-0.88, -0.46), (-0.52, -0.72), (0.05, -0.76), (0.60, -0.70), (0.95, -0.40)),
    "oval": ((1.08, 0.04), (0.94, 0.46), (0.52, 0.70), (0.0, 0.76), (-0.52, 0.70), (-0.94, 0.46), (-1.06, 0.0), (-0.94, -0.44), (-0.52, -0.68), (0.0, -0.74), (0.52, -0.68), (0.94, -0.42)),
    # Four straight sides and round corners, a little wider than tall.
    "box": tuple((np.sign(x) * abs(x) ** 0.55, 0.88 * np.sign(y) * abs(y) ** 0.55) for x, y in ((np.cos(turn), np.sin(turn)) for turn in np.arange(16) * np.pi / 8)),
    # The outer corner goes up to a point.
    "cat": ((1.12, 0.30), (1.24, 0.74), (0.92, 0.72), (0.42, 0.62), (-0.10, 0.56), (-0.62, 0.48), (-0.96, 0.26), (-0.98, -0.12), (-0.66, -0.46), (-0.14, -0.62), (0.42, -0.54), (0.86, -0.20)),
}
# What is not cloth says by `shine` how much light it throws back as a mirror does (0.5 as most things do that are smooth): cloth throws none, or its colour comes out
# paler than it was told.
# A clear pane: its tint above and below, and how much of what is behind it that hides there (`veil`, 0 to 1).
PANE = {"lens": "clear", "glass": ((0.50, 0.68, 0.84), (0.60, 0.76, 0.88)), "veil": (0.085, 0.020)}
# Thin metal on the nose.
WIRE = {"kind": "glasses", "outline": "panto", "size": 0.375, "apart": 1.02, "drop": -0.02, "wrap": 5.0, "tilt": 7.0, "rim": 0.026, "arm": (0.026, 0.020), **PANE, "pads": True, "bridge": (152.0, 0.085, 0.024), "hinge": 24.0,
        "frame": (0.47, 0.32, 0.165), "tip": (0.24, 0.16, 0.11), "pushed": None, "roughness": 0.38, "shine": 0.5}
# Thick and dark, pushed up on the hair.
SUN = {**WIRE, "outline": "round", "size": 0.345, "apart": 0.98, "wrap": 7.0, "tilt": 6.0, "rim": 0.032, "arm": (0.036, 0.022), "lens": True, "pads": False, "bridge": (158.0, 0.045, 0.030), "hinge": 22.0,
       "frame": (0.150, 0.105, 0.085), "tip": (0.150, 0.105, 0.085), "glass": ((0.085, 0.066, 0.062), (0.235, 0.175, 0.145)), "veil": (0.92, 0.78), "pushed": (43.0, 50.0), "reach": 1.62, "roughness": 0.32}
# A cap of six panels, a size too big. The heights of its edge go by azimuth (degrees, 0 the face), over the brows or over the ears (`Face.round`);
# `free` is how much over the brows its brim leaves to see.
CAP = {"kind": "cap", "edge": ((0, "brow", 0.46), (30, "brow", 0.38), (62, "brow", 0.18), (None, "ear", 0.30), (140, "ear", 0.14), (180, "ear", 0.06)), "free": 0.07, "room": 0.075, "above": 0.30, "thick": 0.040, "upright": (2.9, 2.25), "round": 2.1, "panels": (0.022, 0.026, 0.045), "open": (28.0, 0.54), "band": 0.30,
       "strap": 0.17, "button": 0.085, "brim": (62.0, 0.88, 11.0, 0.13, 2.5, 0.050), "cloth": (0.80, 0.72, 0.58), "thread": (0.90, 0.84, 0.72), "under": (0.70, 0.62, 0.49), "lining": (0.62, 0.55, 0.44), "roughness": 0.85}
WHITE = {**CAP, "cloth": (0.90, 0.90, 0.885), "thread": (0.66, 0.67, 0.67), "under": (0.80, 0.80, 0.77), "lining": (0.72, 0.72, 0.70)}
# A straw hat with a flat top; its brim: how wide, how much it hangs before and behind and rolls up at the sides, how thick.
HAT = {"kind": "hat", "edge": ((0, "brow", 0.36), (None, "ear", 0.44), (180, "ear", 0.24)), "room": 0.09, "above": 0.36, "thick": 0.045, "upright": (5.0, 5.0), "round": 5.0, "lean": 0.07, "panels": (0.0, 0.0, 1.0), "brim": (0.92, -0.10, 0.17, 0.050),
       "ribbon": (0.30, 0.022), "bow": (78.0, 0.62), "cloth": (0.92, 0.78, 0.51), "band": (0.070, 0.105, 0.270), "roughness": 0.80, "shine": 0.15}
# Cloth round the head: the heights its middle line goes by (azimuth, height), how tall it is, how far off the skull and how thick, where the
# knot sits and how big it is, how its two ends lean (degrees off upright) and how long they are.
BAND = {"kind": "band", "way": ((0, "brow", 0.52), (30, "brow", 0.48), (60, "brow", 0.29), (None, "ear", 0.30), (120, "ear", 0.02), (150, "ear", -0.42), (180, "ear", -0.64)), "tall": 0.48, "room": 0.05, "deep": 0.13, "knot": (36.0, 0.24), "ends": ((28.0, 0.52), (46.0, 0.46)),
        "cloth": (0.93, 0.42, 0.085), "roughness": 0.85}
STUD = {"kind": "stud", "behind": 0.20, "above": 0.01, "size": 0.032, "cloth": (0.95, 0.72, 0.27), "roughness": 0.25, "shine": 0.5}
# How a cap is over the hair a person came with, till they get a hair of ours (`style_of`): with no opening, for under it the scalp is cut away and one
# would look into the head and see the eyes from behind; and lower behind the ears, where that hair ends.
OLD_HAIR = {"open": None, "edge": (*CAP["edge"][:3], (None, "ear", 0.27), (125, "ear", 0.0), (145, "ear", -0.06), (180, "ear", -0.10))}
BLACK = {**CAP, "cloth": (0.125, 0.125, 0.135), "thread": (0.30, 0.30, 0.32), "under": (0.105, 0.105, 0.115), "lining": (0.09, 0.09, 0.10)}
# The people of Rio have what they wear in the table that has all of them (`toon_people`): `of_rio` makes these of it, in their colours.
# Their glasses are one wire all round, as thick as `thick` says. They sit high, as on the pictures of the owner, where the upper rim is half the distance between
# the eyes over the pupils and the lower one a quarter of it under them: `brow` is how far over the brow the upper rim goes, whatever face it is, `drop` how low they
# are at the lowest and `rise` how much higher than that at the highest. An arm of theirs is one straight bar as thick as the rim, without a hinge: it rises by
# `slant` degrees and ends in the head, `ends` before the ear, where the hair has begun. On who has no hair there one would see it end in the air: theirs go over the
# ears (`glasses_with`).
CLEAR = {**WIRE, "outline": "ring", "size": 0.362, "apart": 1.0, "drop": -0.11, "rise": 0.26, "brow": 0.025, "wrap": 4.0, "tilt": 5.0, "rim": 0.024, "arm": (0.024, 0.022), "pads": False,
         "bridge": (173.0, 0.030, 0.024), "hinge": 12.0, "slant": 19.0, "ends": 0.12, "gain": 0.35, "roughness": 0.60, "shine": 0.1}
# Dark ones pushed up lie flat near the top of the head, over the locks: on the pictures of the owner they are one black shape, with next to no sky in them.
DARK = {**SUN, "size": 0.355, "apart": 1.0, "rim": 0.025, "arm": (0.030, 0.020), "pushed": (29.0, 60.0), "over": True, "glint": 0.35, "gain": 0.35, "roughness": 0.45, "shine": 0.1}
# A cap that is whole behind: what hair there is comes out under its edge.
WHOLE = {**CAP, "edge": (*CAP["edge"][:3], (None, "ear", 0.30), (140, "ear", 0.10), (180, "ear", -0.02)), "open": None}
# Close to the head of our own people: its front stands nearly upright under a high flat crown, and its seams (`seams`: how much of them one sees) hardly show.
CLOSE = {"edge": ((0, "brow", 0.42), (30, "brow", 0.36), (62, "brow", 0.20), (None, "ear", 0.38), (140, "ear", 0.32), (180, "ear", 0.28)), "seams": 0.25, "panels": (0.008, 0.008, 0.030), "round": 2.6, "least": (0.70, 0.70, 0.40), "rises": 0.45, "room": 0.045, "above": 0.24, "upright": (4.2, 2.9), "brim": (62.0, 0.76, 11.0, 0.09, 2.5, 0.045)}
# A boater and a straw hat: walls that stand straight, a flat top, a stiff flat brim, a band round it and no bow. It is one stiff thing, whatever head is in it: its
# walls are as `tall` all round, and the whole of it is tipped `back` by so many degrees. As on the pictures of the owner it sits high, the band just over the edge of
# the hair: a hat put on, not pulled down.
BOATER = {**HAT, "edge": ((0, "brow", 0.56),), "back": 9.0, "tall": 0.94, "room": 0.055, "thick": 0.036, "upright": (7.0, 7.0), "round": 7.0, "lean": 0.035, "brim": (0.51, 0.0, 0.0, 0.036), "under": 1.0,
          "ribbon": (0.24, 0.014), "bow": None}
PEOPLE = {
    "lucia": SUN,
    "sandra": {**SUN, "outline": "cat", "size": 0.36, "apart": 1.0, "rim": 0.030, "frame": (0.120, 0.098, 0.096), "tip": (0.120, 0.098, 0.096), "glass": ((0.080, 0.064, 0.060), (0.260, 0.200, 0.170)), "hinge": 40.0},
    "seu-jorge": WIRE,
    "paulo": {**WIRE, "outline": "square", "size": 0.38, "frame": (0.80, 0.60, 0.24), "tip": (0.40, 0.27, 0.13)},
    "seu-manoel": {**WIRE, "outline": "oval", "size": 0.36, "frame": (0.80, 0.60, 0.24), "tip": (0.40, 0.27, 0.13)},
    "tiao": CAP, "artista": CAP, "guia": WHITE, "bia": WHITE, "peladeiro": BLACK, "seu-nelson": BLACK,
    "mariana": HAT, "dona-marta": BAND, "ivone": STUD,
}
NAMES = {"glasses": "Acc_Glasses", "cap": "Acc_Cap", "hat": "Acc_Straw_Hat", "band": "Acc_Turban_Band", "stud": "Acc_Nose_Stud"}
# What the panes of glasses are called after their frame.
LENS = "+Lens"
# What the cast came with that ours takes the place of: every mesh whose name begins so.
OLD = {"glasses": "Acc_Glasses", "cap": "Acc_Cap", "hat": "Acc_Straw", "band": "Acc_Turban_Band", "stud": "Acc_Nose_Stud"}
TRIANGLES_MOST = {"glasses": 1700, "cap": 2600, "hat": 2600, "band": 2000, "stud": 120}


# ---- the tools

def crossed(a, b):
    return short.crossed(np.asarray(a, float), np.asarray(b, float))


def first_hit(points, faces, start, way):
    """How far along `way` (3, or n x 3) from each start (n x 3) the first face of a mesh is met (n), either side of it; no end where none is."""
    start = np.atleast_2d(np.asarray(start, float))
    way = np.broadcast_to(np.asarray(way, float), start.shape)
    a, b, c = (points[faces[:, corner]] for corner in range(3))
    one, two = b - a, c - a
    out = np.full(len(start), np.inf)
    for number, (place, ahead) in enumerate(zip(start, way)):
        side = crossed(np.broadcast_to(ahead, two.shape), two)
        scale = (one * side).sum(axis=1)
        flat = np.abs(scale) < 1e-15
        scale = np.where(flat, 1.0, scale)
        off = place - a
        u = (off * side).sum(axis=1) / scale
        turned = crossed(off, one)
        v = turned @ ahead / scale
        far = (two * turned).sum(axis=1) / scale
        met = ~flat & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (far > 0)
        if met.any():
            out[number] = far[met].min()
    return out


def ring_through(marks, count):
    """A smooth closed curve through its marks (k x 2), as `count` points evenly apart, the first at the first mark."""
    marks = np.asarray(marks, float)
    before, here, after, later = (np.roll(marks, step, axis=0)[:, None] for step in (1, 0, -1, -2))
    t = np.linspace(0, 1, 40, endpoint=False)[None, :, None]
    curve = 0.5 * (2 * here + (after - before) * t + (2 * before - 5 * here + 4 * after - later) * t ** 2 + (3 * here - before - 3 * after + later) * t ** 3)
    curve = curve.reshape(-1, 2)
    return base.even(np.concatenate([curve, curve[:1]]), count + 1)[:-1]


def smooth_path(marks, count, bends=0.0):
    """A smooth path through its marks (k x 3), `count` points, closer where it turns."""
    marks = np.asarray(marks, float)
    far = np.concatenate([[0], np.cumsum(np.sqrt(np.linalg.norm(np.diff(marks, axis=0), axis=1)))])
    return base.even(base.through(far, marks, np.linspace(0, far[-1], 300)), count, bends=bends)


class Pieces:
    """Closed pieces made one mesh. Each is given with its map, a corner of a face at a time, and is turned so that it looks outwards."""

    def __init__(self):
        self.points, self.faces, self.uv, self.piece, self.count = [], [], [], [], 0

    def add(self, points, faces, uv):
        points = np.asarray(points, float)
        if volume(points, faces) < 0:
            faces, uv = [face[::-1] for face in faces], [corners[::-1] for corners in uv]
        self.points.append(points)
        self.faces += [tuple(self.count + number for number in face) for face in faces]
        self.uv += [tuple(map(tuple, corners)) for corners in uv]
        self.piece.append(np.full(len(points), len(self.piece)))
        self.count += len(points)

    def add_pair(self, points, faces, uv):
        """A piece of the character's left side, and the same on the right, counted from the middle of the face."""
        self.add(points, faces, uv)
        self.add(np.asarray(points, float) * (-1, 1, 1), faces, uv)

    def made(self):
        """`points` (n x 3), `faces`, `uv` (one row per corner of the faces), the number of the `piece` of each point, `triangles` (how many)."""
        return SimpleNamespace(points=np.concatenate(self.points), faces=self.faces, uv=np.array([corner for corners in self.uv for corner in corners]), piece=np.concatenate(self.piece),
                               triangles=sum(len(face) - 2 for face in self.faces))


def volume(points, faces):
    """What a closed mesh holds: less than none if it looks inwards."""
    corners = np.array([(face[0], face[k], face[k + 1]) for face in faces for k in range(1, len(face) - 1)])
    a, b, c = (points[corners[:, k]] - points.mean(axis=0) for k in range(3))
    return float((a * crossed(b, c)).sum() / 6)


def in_cell(cell, u, v):
    """A place on the map: `u` and `v` (0..1) of a cell (left, bottom, right, top), a little within its edge."""
    left, bottom, right, top = cell
    return left + (right - left) * (0.02 + 0.96 * u), bottom + (top - bottom) * (0.04 + 0.92 * v)


def tube(path, up, tall, wide, cell, sides=7, closed=False, dome=0.5, boxy=2.0):
    """A round bar along a path (n x 3): `tall` its half measure along `up` (3, or n x 3) and `wide` the one across (one number, or n). A closed
    one is a ring; an open one ends in low domes, `dome` of its half measure high. The more `boxy`, the more it is a flat bar. On the map, along
    its cell and round it, a quarter of the way up its cell for the side `up` points to. Gives points, faces, the map of each corner."""
    path = np.asarray(path, float)
    count = len(path)
    ahead = unit(np.roll(path, -1, axis=0) - np.roll(path, 1, axis=0) if closed else np.gradient(path, axis=0))
    side = unit(crossed(ahead, np.broadcast_to(np.asarray(up, float), path.shape)))
    over = crossed(side, ahead)
    turn = 2 * np.pi * (np.arange(sides) / sides + (0.5 / sides if boxy > 2 else 0))
    across, upward = (np.sign(part) * np.abs(part) ** (2 / boxy) for part in (np.cos(turn), np.sin(turn)))
    tall, wide = (np.broadcast_to(np.asarray(half, float), count)[:, None, None] for half in (tall, wide))
    rings = path[:, None] + side[:, None] * across[None, :, None] * wide + over[:, None] * upward[None, :, None] * tall
    points = rings.reshape(-1, 3)
    along = np.arange(count + 1) / count if closed else np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    along = along / along[-1]
    faces, uv = [], []
    for i in range(count if closed else count - 1):
        k = (i + 1) % count
        for j in range(sides):
            m = (j + 1) % sides
            faces.append((i * sides + j, k * sides + j, k * sides + m, i * sides + m))
            uv.append([in_cell(cell, along[i], j / sides), in_cell(cell, along[i + 1], j / sides), in_cell(cell, along[i + 1], (j + 1) / sides), in_cell(cell, along[i], (j + 1) / sides)])
    if not closed:
        ends = [(0, -1, 0.0), (count - 1, 1, 1.0)]
        points = np.concatenate([points] + [(path[i] + way * dome * ahead[i] * float(min(tall[i, 0, 0], wide[i, 0, 0])))[None] for i, way, _ in ends])
        for number, (i, way, at) in enumerate(ends):
            tip = len(points) - 2 + number
            for j in range(sides):
                m = (j + 1) % sides
                face, corners = (i * sides + j, i * sides + m, tip), [in_cell(cell, at, j / sides), in_cell(cell, at, (j + 1) / sides), in_cell(cell, at, (j + 0.5) / sides)]
                faces.append(face if way < 0 else face[::-1])
                uv.append(corners if way < 0 else corners[::-1])
    return points, faces, uv


def pebble(middle, axes, halves, cell, turns=6, rows=3, laid=False):
    """A flattened ball: `axes` (3 x 3, one a row) and how far it goes along each. On the map it is one place in the middle of its cell, or `laid`
    round it: along the cell round its third axis, and up the cell from one end of that to the other."""
    down = np.pi * np.arange(1, rows) / rows
    turn = 2 * np.pi * np.arange(turns) / turns
    rings = np.stack([np.outer(np.sin(down), np.cos(turn)), np.outer(np.sin(down), np.sin(turn)), np.outer(np.cos(down), np.ones(turns))], axis=-1).reshape(-1, 3)
    points = np.asarray(middle) + (np.concatenate([rings, [(0, 0, 1), (0, 0, -1)]]) * np.asarray(halves)) @ np.asarray(axes)
    top, bottom = len(points) - 2, len(points) - 1
    faces = [(top, j, (j + 1) % turns) for j in range(turns)] + [((rows - 2) * turns + j, bottom, (rows - 2) * turns + (j + 1) % turns) for j in range(turns)]
    faces += [(r * turns + j, (r + 1) * turns + j, (r + 1) * turns + (j + 1) % turns, r * turns + (j + 1) % turns) for r in range(rows - 2) for j in range(turns)]
    if not laid:
        return points, faces, [[in_cell(cell, 0.5, 0.5)] * len(face) for face in faces]
    at = lambda number, j: (j / turns, 1.0 if number == top else 0.0 if number == bottom else 1 - (number // turns + 1) / rows)
    # The ends of the last column are those of the first once more.
    uv = [[at(number, (j + (0.5 if number in (top, bottom) else (number - j) % turns))) for number in face] for face, j in zip(faces, [*range(turns)] * rows)]
    return points, faces, [[in_cell(cell, *place) for place in corners] for corners in uv]


def wrapped(rings, places, strips, ends):
    """A closed piece that goes from ring to ring (each n x 3), closed at both ends over a point. `strips` names the cell each strip lies in:
    the first one closes the first ring, the last one the last. `places` says for each ring where it lies on those cells, {cell: (n + 1) x 2},
    with its first corner once more at the end; `ends` are the two points, each with its place on the map."""
    count, last = len(rings[0]), len(rings) - 1
    points = np.concatenate([*rings, np.array([point for point, _ in ends])])
    faces, uv = [], []
    for number, cell in enumerate(strips[1:-1]):
        low, high = places[number][cell], places[number + 1][cell]
        for k in range(count):
            m = (k + 1) % count
            faces.append((number * count + k, number * count + m, (number + 1) * count + m, (number + 1) * count + k))
            uv.append([low[k], low[k + 1], high[k + 1], high[k]])
    for tip, line, cell in ((0, 0, strips[0]), (1, last, strips[-1])):
        for k in range(count):
            face, corners = (line * count + k, line * count + (k + 1) % count, len(points) - 2 + tip), [places[line][cell][k], places[line][cell][k + 1], ends[tip][1]]
            faces.append(face if tip else face[::-1])
            uv.append(corners if tip else corners[::-1])
    return points, faces, uv


def round_cell(cell, count, v):
    """The places of a ring that lies along a cell, at the height `v` of it: (count + 1) x 2."""
    return np.array([in_cell(cell, k / count, v) for k in range(count + 1)])


# ---- glasses

# Where each part lies on the map (left, bottom, right, top).
GLASSES_CELLS = {"rim": (0.0, 0.0, 1.0, 0.14), "arm": (0.0, 0.16, 1.0, 0.30), "bridge": (0.0, 0.32, 0.5, 0.42), "pad": (0.52, 0.32, 0.62, 0.42), "metal": (0.64, 0.32, 0.74, 0.42), "lens": (0.0, 0.5, 0.5, 1.0)}
# From how much of the length of an arm on it is the tip that goes behind the ear.
TIP_FROM = 0.70
# How far above the eyes the middle is from which the skull is measured: about the brows.
SKULL_UP = 0.45


class Face:
    """What the things people wear ask of a head, counted in distances between the eyes from the point between them: `front`, the places glasses may
    not touch (the skin and the brows near the eyes in every shape the face takes, both sides laid on one, the left, x more than none), the skin
    itself, the `brows`, the ears, the `skull` under those and what a hat has to go over (`covered`: the skull with the hair that stays on it)."""

    def __init__(self, points, faces, middle, apart, front, brows, tip, hair=None):
        """`points` and `faces` of the skin; `middle` between the eyes, `apart` how far apart they are; `front` (n x 3) as above; `brows` (n x 3) at
        rest; the `tip` of the nose; `hair` (points, faces) that stays on the head under what is worn."""
        self.middle, self.apart = np.asarray(middle, float), float(apart)
        self.tip, self.brows = (np.asarray(tip, float) - middle) / apart, (np.asarray(brows, float) - middle) / apart
        self.brow_top = float(self.brows[:, 2].max())
        # `near`: which of the points of the skin those of the head are.
        self.near = near = np.linalg.norm(points - middle, axis=1) < 3.6 * apart
        number = np.cumsum(near) - 1
        self.points, self.faces = (points[near] - middle) / apart, number[faces[near[faces].all(axis=1)]]
        front = (np.asarray(front, float) - middle) / apart
        self.front = np.abs(front) * (1, 0, 0) + front * (0, 1, 1)
        self.ear, self.ear_front, self.ear_back, self.ear_low, self.ear_top = short.ears(self.points, self.faces, np.zeros(3), 1.0)
        depth = self.points[(np.abs(self.points[:, 2] - SKULL_UP) < 0.12) & (np.abs(self.points[:, 0]) < 0.4), 1]
        self.skull = self.covered = short.Skull(self.points, self.faces, (0.0, (depth.min() + depth.max()) / 2, SKULL_UP), self.ear)
        if hair is not None:
            cell, met = self.skull.met(((np.asarray(hair[0], float) - middle) / apart)[np.asarray(hair[1])])
            most = np.zeros(self.skull.away.size)
            np.maximum.at(most, cell, met)
            self.covered = self.skull.raised(np.maximum(most.reshape(self.skull.away.shape) - self.skull.away, 0))

    def brow(self, x):
        """How high the brows go so far (n) from the middle; -inf where there is none."""
        near = np.abs(np.abs(self.brows[:, 0]) - np.asarray(x, float)[:, None]) < 0.06
        return np.where(near, self.brows[:, 2], -np.inf).max(axis=1)

    def round(self, marks, lift=0.0):
        """The heights of a line round the head, as a function of the azimuth (radians, 0 the face, the same on both sides). `marks` are (azimuth in
        degrees, what from, how far over it): over the top of the "brow", and `lift` more, or over that of the "ear"; None for its azimuth, and
        there no other mark may crowd it, wherever on the head the ears sit."""
        beside, over = (self.ear_front + self.ear_back) / 2, {"brow": self.brow_top + lift, "ear": self.ear_top}
        ear = np.degrees(np.arctan2(self.temple(beside, self.ear_top)[0], self.skull.middle[1] - beside))
        knots = np.array(sorted((ear if turn is None else turn, over[what] + height) for turn, what, height in marks if turn is None or abs(turn - ear) > 12))
        line = np.concatenate([knots[:0:-1] * (-1, 1), knots, knots[-2::-1] * (-1, 1) + (360, 0)]).T
        return lambda turn: base.through(*line, ((np.degrees(np.asarray(turn, float)) + 180) % 360 - 180).ravel()).reshape(np.shape(turn))

    def side(self, y, z):
        """How far out the skin goes at depths and heights (n), on the side where it goes further."""
        y, z = np.broadcast_arrays(np.atleast_1d(np.asarray(y, float)), np.asarray(z, float))
        found = [first_hit(self.points, self.faces, np.stack([np.full(len(y), hand * 4.0), y, z], axis=1), (-hand, 0, 0)) for hand in (-1, 1)]
        return 4.0 - np.minimum(*found)

    def temple(self, y, z):
        """The same of the skull alone, as if it had no ears."""
        y, z = np.broadcast_arrays(np.atleast_1d(np.asarray(y, float)), np.asarray(z, float))
        return np.array([max(abs(self.skull.reach((0.0, one, two), (hand, 0, 0))[0]) for hand in (-1, 1)) for one, two in zip(y, z)])

    def ahead(self, x, z):
        """How far forward the skin is (y, the less the further) at places seen from the front."""
        x, z = np.broadcast_arrays(np.atleast_1d(np.asarray(x, float)), np.asarray(z, float))
        found = [first_hit(self.points, self.faces, np.stack([hand * x, np.full(len(x), -4.0), z], axis=1), (0, 1, 0)) for hand in (-1, 1)]
        return np.minimum(*found) - 4.0

    def root(self, y, low, high):
        """How high the ear stands at a depth, between two distances from the middle of the head: what an arm that goes there lies on; -inf: no ear."""
        faces = self.faces[self.ear[self.faces].all(axis=1)]
        start = np.array([(hand * x, y, 4.0) for hand in (-1, 1) for x in np.linspace(low, high, 6)])
        return 4.0 - first_hit(self.points, faces, start, (0, 0, -1)).min()

    def wing(self, y, z):
        """How far out the nose is on the character's left at a depth and height."""
        return 4.0 - float(first_hit(self.points, self.faces, [(4.0, y, z)], (-1, 0, 0))[0])

    def nose(self, y, z):
        """How far from the middle the side of the nose is at a depth and height."""
        found = [first_hit(self.points, self.faces, [(0.0, y, z)], (hand, 0, 0))[0] for hand in (-1, 1)]
        return min([far for far in found if far < 0.5], default=0.12)


def lens_axes(style):
    """The axes of the left lens: outwards, up and to the front. Its outer side goes back round the face, its lower edge in to the cheek."""
    wrap, tilt = np.radians(style["wrap"]), np.radians(style["tilt"])
    front = np.array([np.sin(wrap) * np.cos(tilt), -np.cos(wrap) * np.cos(tilt), -np.sin(tilt)])
    up = unit(UP - front * front[2])
    return np.stack([crossed(up, front), up, front])


def seat(face, style, outline):
    """Where the middle of the left lens stands (3): as near to the face as the rim may come, clear of the skin in every shape it takes, and
    with room for the lashes behind the glass."""
    axes, rim = lens_axes(style), style["rim"]
    drop = style["drop"]
    if "brow" in style:
        # The upper rim on the brow, wherever a face has it; but the eye stays well within the glass.
        drop = float(np.clip(face.brow([style["apart"] / 2])[0] + style["brow"] - outline[:, 1].max(), drop, drop + style["rise"]))
    # The outline as how far it is from the middle of the lens in every direction.
    turn = np.arctan2(outline[:, 1], outline[:, 0])
    order = np.argsort(turn)

    def ahead_of(middle):
        across, up, ahead = ((face.front - middle) @ axes.T).T
        far = np.interp(np.arctan2(up, across), turn[order], np.linalg.norm(outline, axis=1)[order], period=2 * np.pi)
        off = np.hypot(across, up) - far
        room = np.where(np.abs(off) < 1.25 * rim, 1.2 * rim, 0.030)
        met = off < 1.25 * rim
        return middle + axes[2] * float((ahead + room)[met].max())

    middle = np.array([style["apart"] / 2, 0.0, drop])
    place = ahead_of(middle)
    for _ in range(2 if "brow" in style else 0):
        # A lens leans, and sinks on its way to the front: where it comes to stand is what counts.
        middle[2] += drop - place[2]
        place = ahead_of(middle)
    return place


def straight_arm(face, style, start):
    """The marks of an arm that is one straight bar (`slant`): from the rim back and up, clear of the temple, and in under the skin at its end."""
    wide, share = style["arm"][1], np.linspace(0, 1, 5)
    y = start[1] + share * (face.ear_front - style["ends"] - start[1])
    z = start[2] + np.tan(np.radians(style["slant"])) * (y - start[1])
    side = face.side(y, z)
    x = start[0] + share * (side[-1] - 1.3 * wide - start[0])
    # Whose temples are round has it bent round them.
    x[1:-1] = np.maximum(x[1:-1], side[1:-1] + wide + 0.010)
    return np.stack([x, y, z], axis=1)


def arm_path(face, style, start, out):
    """The way of the left arm: from the rim (`start`), out by the hinge, back along the temple, over the root of the ear and down behind it.
    Gives the marks the path goes through and the number of the one on the ear."""
    if "slant" in style:
        return straight_arm(face, style, start), 4
    tall, wide = style["arm"]
    # How far the arm keeps from the skin: over the short hair of the sides, a little.
    hold = wide + style.get("hold", 0.020)
    corner = start + out * (style["rim"] + 0.050)
    back = np.linspace(face.ear_front, face.ear_back, 9)
    skull = face.temple(back, face.ear_top)
    roots = np.array([face.root(y, x - 0.02, x + 2 * hold) for y, x in zip(back, skull)])
    there = np.flatnonzero(np.isfinite(roots))
    last = there[-1] if len(there) else 4
    top = roots[there].max() if len(there) else face.ear_top - 0.1
    ear = np.array([skull[last] + hold, back[last] - 0.04, top + 1.05 * tall])
    marks = [start, start + out * (style["rim"] + 0.020), corner + (0.016, 0.030, 0)]
    for share in (0.12, 0.40, 0.70):
        y, z = corner[1] + 0.03 + share * (ear[1] - corner[1] - 0.03), corner[2] + float(smooth_step(share)) * (ear[2] - corner[2])
        line = corner[0] + 0.016 + share * (ear[0] - corner[0] - 0.016)
        marks.append(np.array([max(line, float(face.side(y, z)[0]) + hold), y, z]))
    marks.append(ear)
    number = len(marks) - 1
    # Behind the ear it bends down and follows the skull.
    for y, z in ((0.10, -0.045), (0.19, -0.155), (0.235, -0.30), (0.25, -0.42)):
        place = np.array([0.0, ear[1] + y, ear[2] + z])
        place[0] = float(face.temple(place[1], place[2])[0]) + 0.9 * wide
        marks.append(place)
    return np.array(marks), number


class Front:
    """The front of a pair of glasses as it stands on the nose: rims, lenses and bridge, counted as `Face` counts. `turn` and `place` say how the
    whole of it is turned and moved from there, for glasses pushed up."""

    def __init__(self, face, style):
        self.face, self.style = face, style
        self.outline = style["size"] * ring_through(OUTLINES[style["outline"]], 28)
        self.axes, self.middle = lens_axes(style), seat(face, style, self.outline)
        self.ring = self.middle + self.outline[:, :1] * self.axes[0] + self.outline[:, 1:] * self.axes[1]
        self.turn, self.about, self.place = np.eye(3), np.zeros(3), np.zeros(3)

    def at_turn(self, angle):
        """The place of the left rim in a direction from the middle of its lens: degrees, 0 outwards and 90 up."""
        turns = np.degrees(np.arctan2(self.outline[:, 1], self.outline[:, 0]))
        return self.ring[np.argmin(np.abs((turns - angle + 180) % 360 - 180))]

    def set(self, points):
        """Points of the front where it stands now."""
        return (np.asarray(points, float) - self.about) @ self.turn.T + self.about + self.place

    def add(self, pieces):
        """Puts the front into `pieces`; gives which of them are lenses."""
        style, cells, rim, axes, ring, outline = self.style, GLASSES_CELLS, self.style["rim"], self.axes, self.ring, self.outline
        lenses = []
        points, faces, uv = tube(ring, axes[2], rim, rim, cells["rim"], sides=style.get("sides", 7), closed=True)
        for hand in (1, -1):
            pieces.add(self.set(points * (hand, 1, 1)), faces, uv)
        if style["lens"]:
            # Swollen to the front, a clear one less, flat behind.
            swell = 0.045 if style["lens"] is True else 0.032
            reach, count = np.abs(outline).max() * 1.02, len(outline)
            half = self.middle + 0.55 * (ring - self.middle) + axes[2] * 0.70 * swell
            points = np.concatenate([ring, half, (self.middle + axes[2] * swell)[None], (self.middle - axes[2] * 0.006)[None]])
            on_map = np.concatenate([outline, 0.55 * outline, np.zeros((2, 2))]) / reach / 2 + 0.5
            faces = []
            for j in range(count):
                m = (j + 1) % count
                faces += [(j, m, count + m, count + j), (count + j, count + m, 2 * count), (m, j, 2 * count + 1)]
            for hand in (1, -1):
                lenses.append(len(pieces.points))
                # The glint falls on both from one side: it is not a picture and its mirror.
                pieces.add(self.set(points * (hand, 1, 1)), faces, [[in_cell(cells["lens"], 0.5 + hand * (on_map[k, 0] - 0.5), on_map[k, 1]) for k in one] for one in faces])
        # The bridge leaves the rims upwards and goes over the nose.
        angle, rise, thick = style["bridge"]
        foot, turn = self.at_turn(angle), np.linspace(0, np.pi, 9)
        arch = np.stack([foot[0] * np.cos(turn), np.full(9, foot[1]), foot[2] + rise * np.sin(turn)], axis=1)
        skin = self.face.ahead(arch[:, 0], arch[:, 2])
        lack = (arch[:, 1] - (skin - thick - 0.008))[np.abs(arch[:, 0]) < 0.8 * foot[0]].max()
        arch[:, 1] -= max(lack, 0.0) * np.sin(turn) ** 0.7
        points, faces, uv = tube(arch, (0, -1, 0), thick, thick, cells["bridge"], sides=7)
        pieces.add(self.set(points), faces, uv)
        if style["pads"]:
            # Two small pads on the sides of the nose, each on a wire from its rim.
            low = self.at_turn(200.0)
            y, z = low[1] + 0.085, low[2] + 0.015
            pad = np.array([self.face.nose(y, z) + 0.020, y, z])
            across = unit(np.array([1.0, -0.45, 0.25]))
            upward = unit(UP - across * across[2])
            pieces.add_pair(*pebble(pad, np.stack([across, crossed(upward, across), upward]), (0.015, 0.034, 0.060), cells["pad"]))
            pieces.add_pair(*tube(smooth_path([low, low + (-0.012, 0.045, 0.02), pad + across * 0.004], 4), UP, 0.010, 0.010, cells["metal"], sides=4))
        return lenses


def parted(made):
    """What `put_together` made as two meshes: the frame, and the panes as one sees them from the front (None without any), which have the whole of a map for themselves. `which`: the numbers their
    points have in `made`."""
    # (The last point of a pane is the middle of its flat back: of a pane one sees the front, or there would be two veils over an eye.)
    last = np.flatnonzero(made.lens & (np.append(made.piece[1:], -1) != made.piece))
    ends, left, bottom, right, top = np.cumsum([len(face) for face in made.faces]), *GLASSES_CELLS["lens"]

    def some(kept):
        faces = [made.faces[k] for k in kept]
        which, number = np.unique(np.concatenate(faces), return_inverse=True)
        corners, start = [], 0
        for face in faces:
            corners.append(tuple(int(one) for one in number.ravel()[start:start + len(face)]))
            start += len(face)
        return SimpleNamespace(points=made.points[which], faces=corners, uv=np.concatenate([made.uv[ends[k] - len(made.faces[k]):ends[k]] for k in kept]), which=which)

    frame = some([k for k, face in enumerate(made.faces) if not made.lens[face[0]]])
    if not made.lens.any():
        return frame, None
    glass = some([k for k, face in enumerate(made.faces) if made.lens[face[0]] and not np.isin(face, last).any()])
    glass.uv = (glass.uv - (left, bottom)) / (right - left, top - bottom)
    return frame, glass


def arm(style, marks, up):
    """An arm of the left side along the smooth way through its marks: (its bar, the pin of its hinge), as `tube` gives them; a straight one has no hinge.
    `up` is which way it is tall."""
    tall, wide = style["arm"]
    path = smooth_path(marks, 16, bends=2.5)
    if "slant" in style:
        return [tube(path, up, tall, wide, GLASSES_CELLS["arm"], sides=6)]
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    along /= along[-1]
    # Thicker where it leaves the rim, and at its tip, which is of another stuff.
    swell = 1 + 0.25 * (1 - smooth_step(along, 0.02, 0.30)) + 0.42 * smooth_step(along, TIP_FROM - 0.02, TIP_FROM + 0.05)
    ahead = unit(marks[3] - marks[2])
    up = unit(up - ahead * (up @ ahead))
    bar = tube(path, up + 0.6 * ahead * smooth_step(along, 0.75, 0.95)[:, None], tall * swell, wide * swell, GLASSES_CELLS["arm"], sides=6)
    # In the bend, on its inner side, upright.
    pin = marks[2] - 1.1 * wide * crossed(ahead, up)
    return bar, tube(np.stack([pin - up * 1.45 * tall, pin + up * 1.45 * tall]), ahead, 0.62 * tall, 0.62 * tall, GLASSES_CELLS["metal"], sides=6, dome=0.4)


def put_together(face, style, front, ways, up):
    """The front and its two arms made one mesh, in metres: `ways` are the marks of the arms, the left one's and the right one's as if it were a
    left one, `up` which way they are tall. As `Pieces.made` gives it, with `lens`, which points are of a lens."""
    pieces = Pieces()
    lenses = front.add(pieces)
    for hand, marks in zip((1, -1), ways):
        for points, faces, uv in arm(style, marks, up):
            pieces.add(points * (hand, 1, 1), faces, uv)
    made = pieces.made()
    made.points, made.lens = face.middle + face.apart * made.points, np.isin(made.piece, lenses)
    return made


def glasses(face, style):
    """A pair of glasses on the nose of a face (`Face`), as `put_together` gives it, with `middle` (of the left lens) and `ear` (where the arm lies
    on the root of the ear), both counted as `Face` does."""
    front = Front(face, style)
    marks, number = arm_path(face, style, front.at_turn(style["hinge"]), front.axes[0])
    made = put_together(face, style, front, (marks, marks), UP)
    made.middle, made.ear = front.middle, marks[number]
    made.found = f"the lenses {-1000 * face.apart * front.middle[1]:.0f} mm before the eyes"
    return made


def hides_the_ends(face, style, points, faces):
    """Whether hair (`points` and `faces` of it, in metres) lies over the ends of both straight arms of glasses, or begins next to them: 0.07, some 5 mm, from there."""
    _, y, z = straight_arm(face, style, Front(face, style).at_turn(style["hinge"]))[-1]
    hair, places = (np.asarray(points, float) - face.middle) / face.apart, np.array([(y, z), (y + 0.07, z), (y - 0.07, z), (y, z + 0.07), (y, z - 0.07)])
    skin = face.side(*places.T)
    met = lambda hand: 4.0 - first_hit(hair, np.asarray(faces), np.column_stack([np.full(len(places), hand * 4.0), places]), (-hand, 0, 0))
    return all((met(hand) > skin).any() for hand in (1, -1))


def glasses_with(face, style, hair=None):
    """Glasses as they sit with the hair a person has (points and triangles, in metres; None: there is none, or none yet). Those that are pushed up lie on it, and straight
    arms are for who has hair over their ends: on anybody else they go over the ears."""
    if style.get("pushed"):
        if hair:
            return glasses_on(face, style, *hair)
        made = glasses(face, style)
        made.points = pushed_up(made.points, face, made.ear, style["pushed"][1])
        return made
    if "slant" in style and not (hair and hides_the_ends(face, style, *hair)):
        style = {word: told for word, told in style.items() if word not in ("slant", "ends")}
    return glasses(face, style)


def pushed_up(points, face, ear, degrees):
    """Glasses turned up about the ears (`ear` as `glasses` gives it), on to the head: where they wait for the hair."""
    pivot = face.middle + face.apart * ear * (0, 1, 1)
    return pivot + (points - pivot) @ turned_up(degrees).T


def turned_up(degrees):
    """The turn that takes what looks to the front up by so many degrees: from -y to +z."""
    turn = np.radians(degrees)
    return np.array([[1, 0, 0], [0, np.cos(turn), np.sin(turn)], [0, -np.sin(turn), np.cos(turn)]])


def glasses_on(face, style, points, faces):
    """The same glasses on the hair (`points` and `faces` of it, in metres), point for point. The lenses lie over the forehead, so many degrees
    down from the top of the head, on the locks that stand out most there; each arm goes from its hinge towards the ear over what hair there
    is on its way, and its end goes in under it. With `tilt`, how far the front is turned up (degrees)."""
    hair, faces = (np.asarray(points, float) - face.middle) / face.apart, np.asarray(faces)
    front = Front(face, style)
    fall, tilt = style["pushed"]
    # The rims lie in among the locks. Whether a lock comes through a lens is another thing: `over` says that none may.
    under = [front.middle, *(front.middle + share * (front.ring[::2] - front.middle) for share in (0.42, 0.80))] if style.get("over") else []
    # From the middle of the skull towards where the lenses lie.
    way = np.array([0.0, -np.sin(np.radians(fall)), np.cos(np.radians(fall))])
    front.about = front.middle * (0, 1, 1)
    rims = np.concatenate([front.ring * (hand, 1, 1) for hand in (1, -1)])
    for _ in range(3):
        front.turn = turned_up(tilt)
        out = front.turn @ np.array([0.0, -1.0, 0.0])
        front.place = face.skull.middle + way * 3.0 - front.about
        gap = first_hit(hair, faces, front.set(rims), -out) - style["rim"]
        there = np.isfinite(gap)
        near = np.percentile(gap[there], 12)
        if under:
            room = first_hit(hair, faces, front.set(np.concatenate([np.atleast_2d(some) * (hand, 1, 1) for some in under for hand in (1, -1)])), -out) - 0.012
            near = min(near, room.min())
        front.place = front.place - out * near
        # They lean till the hair is as near to their upper edge as to their lower one.
        slope = np.polyfit((rims - front.about)[there, 2], gap[there], 1)[0]
        tilt += 0.7 * float(np.clip(np.degrees(np.arctan(slope)), -12, 12))
    ways = [arm_on(face, style, front, hand, hair, faces) for hand in (1, -1)]
    made = put_together(face, style, front, ways, front.turn @ UP)
    made.tilt = tilt
    return made


def arm_on(face, style, front, hand, hair, faces):
    """The marks of an arm of glasses that lie on the hair, of one side (`hand` 1 the left, -1 the right), given as if it were the left one."""
    wide, out = style["arm"][1], front.turn @ front.axes[0]
    start = front.set(front.at_turn(style["hinge"]))
    corner = start + out * (style["rim"] + 0.050)
    y = (face.ear_front + face.ear_back) / 2
    ear = np.array([face.temple(y, face.ear_top)[0], y, face.ear_top])
    share = np.linspace(0, 1, 15)
    line = corner + (ear - corner) * share[:, None] * min(1.0, style["reach"] / np.linalg.norm(ear - corner))
    # How far out the hair is at each place of the way: an arm spans the hollow between two locks.
    met = first_hit(hair, faces, np.stack([np.full(15, hand * 4.0), line[:, 1], line[:, 2]], axis=1), (-hand, 0, 0))
    side = np.maximum(np.where(np.isfinite(met), 4.0 - met, 0.0) + 1.15 * wide, line[:, 0])
    for _ in range(3):
        side = np.maximum(side, np.convolve(np.pad(side, 1, mode="edge"), (0.5, 0.0, 0.5), "valid"))
    for _ in range(3):
        side = np.convolve(np.pad(side, 1, mode="edge"), (0.25, 0.5, 0.25), "valid")
    # From the hinge out to the hair, and at the end in under the locks.
    line[:, 0] = corner[0] + (side - corner[0]) * smooth_step(share, 0.0, 0.22) - 0.16 * smooth_step(share, 0.72, 1.0)
    return np.concatenate([[start, start + out * (style["rim"] + 0.020), corner + (line[1] - corner) * 0.35], line[2::2]])


def cell_grid(size, cell):
    """The pixels of a cell of the map: (rows, columns, u, v), u and v from 0 to 1 across what `in_cell` uses."""
    left, bottom, right, top = (int(round(edge * size)) for edge in cell)
    u, v = np.meshgrid((np.arange(left, right) + 0.5 - left) / (right - left), (np.arange(bottom, top) + 0.5 - bottom) / (top - bottom))
    return slice(bottom, top), slice(left, right), np.clip((u - 0.02) / 0.96, 0, 1), np.clip((v - 0.04) / 0.92, 0, 1)


def polished(colour, v, at, gain, wide=0.11, light=1.0):
    """A round bar painted as if it shone a little along one line, `at` round it: light there, darker opposite. It is white, or of the colour `light`."""
    gap = np.abs((v - at + 0.5) % 1 - 0.5)
    lit = np.exp(-(gap / wide) ** 2)[..., None]
    body = np.asarray(colour) * (1.0 - 0.28 * smooth_step(gap, 0.12, 0.5))[..., None]
    return body + (np.asarray(light) - body) * gain * lit


def glasses_map(made, style, size=512):
    """The colour map of a pair of glasses (size x size x 3, sRGB, rows from the bottom)."""
    out = np.zeros((size, size, 3)) + np.asarray(style["frame"])
    gain, light = style.get("gain", 0.38 if style["pads"] else 0.16), style.get("light", 1.0)
    for name in ("rim", "arm", "bridge", "metal", "pad"):
        rows, columns, u, v = cell_grid(size, GLASSES_CELLS[name])
        colour = np.broadcast_to(np.asarray(style["frame"], float), u.shape + (3,))
        if name == "arm":
            tip = smooth_step(u, TIP_FROM - 0.012, TIP_FROM + 0.012)[..., None]
            out[rows, columns] = polished(colour * (1 - tip) + np.asarray(style["tip"]) * tip, v, 0.10, gain * (1 - 0.6 * tip), light=light)
        elif name == "pad":
            out[rows, columns] = (0.86, 0.80, 0.70)
        elif name == "metal":
            out[rows, columns] = np.asarray(style["frame"]) * 0.78 + 0.10
        else:
            out[rows, columns] = polished(colour, v, 0.25, gain, light=light)
    return np.clip(out, 0, 1)


def glass_map(style, size=256):
    """The panes of a pair of glasses (size x size x 4, rows from the bottom): the colour of the glass, and how much of what is behind it hides."""
    _, _, u, v = cell_grid(size, (0.0, 0.0, 1.0, 1.0))
    far, slant = np.hypot(u - 0.5, v - 0.5), (u - 0.5) * 0.80 + (v - 0.5) * 0.60
    share = smooth_step(1 - v, 0.15, 0.95)
    (top, bottom), (more, less) = (np.asarray(colour, float) for colour in style["glass"]), style["veil"]
    glass, veil = top + (bottom - top) * share[..., None], more + (less - more) * share
    if style["lens"] is True:
        # A slanting soft band of sky, and a thin one beside it; darker towards the rim.
        band = np.exp(-((slant - 0.13) / 0.055) ** 2) * 0.34 + np.exp(-((slant - 0.255) / 0.020) ** 2) * 0.22
        band = style.get("glint", 1.0) * band * smooth_step(v, 0.22, 0.62) * smooth_step(0.5 - far, 0.0, 0.10)
        glass = glass * (1 - 0.35 * smooth_step(far, 0.36, 0.49))[..., None]
    else:
        # Two short strokes of light by the upper outer edge and a faint one across from them: the eye between them stays as it is. A thicker veil at the rim, as a pane has it.
        within = smooth_step(0.5 - far, 0.035, 0.075)
        band = within * (0.62 * np.exp(-((slant - 0.315) / 0.026) ** 2) + 0.42 * np.exp(-((slant - 0.385) / 0.010) ** 2) + 0.22 * np.exp(-((slant + 0.36) / 0.020) ** 2))
        veil = veil + 0.10 * smooth_step(far, 0.38, 0.49)
    light = np.array([0.80, 0.86, 0.92]) if style["lens"] is True else np.ones(3)
    glass, veil = glass + (light - glass) * band[..., None], veil + (1 - veil) * band
    return np.clip(np.dstack([glass, veil]), 0, 1)


# ---- caps

# Where each part lies on the map of a cap: its crown seen from above, the brim from above and from below, and the rest.
CAP_CELLS = {"crown": (0.0, 0.32, 0.68, 1.0), "brim": (0.0, 0.0, 0.68, 0.31), "under": (0.69, 0.0, 1.0, 0.31), "band": (0.69, 0.33, 1.0, 0.42), "strap": (0.69, 0.44, 1.0, 0.54), "edge": (0.69, 0.56, 1.0, 0.59), "button": (0.69, 0.61, 0.79, 0.71), "inside": (0.81, 0.61, 0.91, 0.71)}
PANELS = 6
# Where the columns of a panel stand, in degrees from its seam: close to it, where the cloth goes down into it.
IN_PANEL = (0.0, 3.0, 11.0, 21.0, 30.0, 39.0, 49.0, 57.0)
CROWN_ROWS = 9


class Crown:
    """The round of a cap over a head (`Face.covered`), counted as `Face` counts: where it is at an azimuth (`turn`, radians: 0 the face, more to
    the character's left) and at a `rise` (0 its edge, 1 the button). It is as narrow and as low as the room it has to leave lets it be. `lift`:
    how much higher than its style says it stands over the brows."""

    def __init__(self, face, style, lift=0.0):
        self.skull, self.style, self.middle = face.covered, style, face.covered.middle[1]
        # Half its breadth, and how far it goes to the front and to the back.
        self.halves = np.array(style.get("least", (0.8, 0.8, 0.8)))
        # How much it falls for so far to the back: none of what is soft, which follows the brows, the ears and the skull. A stiff one is flat, below and above.
        self.slope = float(np.tan(np.radians(style.get("back", 0.0))))
        if "tall" in style:
            front = face.brow_top + lift + style["edge"][0][2]
            self.edge = lambda turn: front + self.slope * (self.reach(turn) * np.cos(turn) - self.reach(0.0))
            self.top = front + style["tall"] - self.slope * 1.15
        else:
            self.edge, self.top = face.round(style["edge"], lift), float(self.skull.at(np.zeros((1, 2)))[0, 2]) + style["above"]
        turn, rise = np.meshgrid(np.linspace(0, 2 * np.pi, 72, endpoint=False), np.linspace(0, 1, 16)[:None if "tall" in style else -1], indexing="ij")
        for _ in range(400):
            lack = style["room"] + style["thick"] - self.room(turn, rise)
            worst = np.unravel_index(np.argmax(lack), lack.shape)
            if lack[worst] <= 0.001:
                break
            if rise[worst] > style.get("rises", 0.8):
                self.top += 0.5 * lack[worst]
            else:
                x, y = np.sin(turn[worst]), np.cos(turn[worst])
                self.halves += 0.6 * lack[worst] * np.array([x * x, y * y * (y > 0), y * y * (y < 0)])
        self.table()

    def room(self, turn, rise):
        """How far out of the skull the crown is at places of it, seen from the middle of the skull."""
        points = self.smooth(turn, rise)
        return np.linalg.norm(points - self.skull.middle, axis=-1) - self.skull.radius(self.skull.disc(points))

    def reach(self, turn):
        """How far from its axis it goes at azimuths, at its widest: round, a little squarer than an ellipse."""
        x, y = np.abs(np.sin(turn)), np.cos(turn)
        n = 2.25
        return ((x / self.halves[0]) ** n + (np.abs(y) / np.where(y > 0, self.halves[1], self.halves[2])) ** n) ** (-1 / n)

    def power(self, turn):
        """How upright it stands before it goes round to the top: the front panels are stiff, the back is soft."""
        front, back = self.style["upright"]
        return back + (front - back) * (0.5 + 0.5 * np.cos(turn)) ** 1.5

    def smooth(self, turn, rise):
        """The places (... x 3) without the panels."""
        turn, rise = np.broadcast_arrays(np.asarray(turn, float), np.asarray(rise, float))
        angle = np.clip(rise, 0, 1) * np.pi / 2
        low = self.edge(turn)
        far = self.reach(turn) * np.cos(angle) ** (2 / self.style["round"]) * (1 - self.style.get("lean", 0.0) * np.sin(angle) ** 2)
        high = low + (self.top + self.slope * far * np.cos(turn) - low) * np.sin(angle) ** (2 / self.power(turn))
        return np.stack([far * np.sin(turn), self.middle - far * np.cos(turn), high], axis=-1)

    def rise_at(self, turn, height):
        """The rise at which it is so high over the point between the eyes, at azimuths."""
        low = self.edge(turn)
        share = np.clip((height - low) / (self.top + self.slope * self.reach(turn) * np.cos(turn) - low), 0, 1)
        return np.arcsin(share ** (self.power(turn) / 2)) * 2 / np.pi

    def table(self):
        """How far every place is from the button, over the cloth: what its map is laid by."""
        self.turns, self.rises = np.linspace(-np.pi, np.pi, 145), np.linspace(0, 1, 81)
        points = self.smooth(self.turns[:, None], self.rises[None])
        step = np.linalg.norm(np.diff(points, axis=1), axis=2)
        self.down = np.concatenate([np.cumsum(step[:, ::-1], axis=1)[:, ::-1], np.zeros((len(self.turns), 1))], axis=1)
        self.most = float(self.down.max())
        # How far from the axis the cloth is, by how far it is from the button: the mean all round.
        far = np.hypot(points[..., 0], points[..., 1] - self.middle)
        self.stops = np.linspace(0, self.most, 60)
        self.round = np.mean([np.interp(self.stops, line[::-1], out[::-1]) for line, out in zip(self.down, far)], axis=0)

    def from_button(self, turn, rise):
        turn, rise = np.broadcast_arrays((np.asarray(turn, float) + np.pi) % (2 * np.pi) - np.pi, np.asarray(rise, float))
        x, y = (turn + np.pi) / (2 * np.pi) * 144, np.clip(rise, 0, 1) * 80
        i, j = np.minimum(x.astype(int), 143), np.minimum(y.astype(int), 79)
        x, y = x - i, y - j
        return (self.down[i, j] * (1 - x) + self.down[i + 1, j] * x) * (1 - y) + (self.down[i, j + 1] * (1 - x) + self.down[i + 1, j + 1] * x) * y

    def hole(self):
        """The opening behind, over the strap: its middle, the way out of it, half its breadth there and half its height."""
        half, high = np.radians(self.style["open"][0]), self.style["open"][1]
        low, back = float(self.edge(np.pi)), np.array([np.pi])
        first, last = low + 1.05 * self.style["strap"], low + high
        rise = self.rise_at(back, (first + last) / 2)
        wide = half * np.sqrt(1 - ((first + last) / 2 - low) ** 2 / high ** 2)
        place = self.smooth(back, rise)[0]
        return place, self.out(back, rise)[0], float((place[1] - self.middle) * np.sin(wide)), (last - first) / 2

    def out(self, turn, rise):
        """The way out of the cloth at places of it."""
        turn, rise = np.broadcast_arrays(np.asarray(turn, float), np.clip(np.asarray(rise, float), 0.0, 0.985))
        across = self.smooth(turn + 0.01, rise) - self.smooth(turn - 0.01, rise)
        along = self.smooth(turn, np.minimum(rise + 0.01, 1)) - self.smooth(turn, np.maximum(rise - 0.01, 0))
        found = unit(crossed(across, along))
        centre = np.array([0.0, self.middle, self.skull.middle[2]])
        return found * np.sign((found * (self.smooth(turn, rise) - centre)).sum(axis=-1, keepdims=True))

    def at(self, turn, rise):
        """The places with the panels: each a little swollen, and sunk to its seams."""
        points, out = self.smooth(turn, rise), self.out(turn, rise)
        within = (np.degrees(turn) % (360 / PANELS)) / (360 / PANELS)
        from_seam = np.minimum(within, 1 - within)
        gap = np.radians(from_seam * 360 / PANELS) * np.hypot(points[..., 0], points[..., 1] - self.middle)
        swell, sunk, wide = self.style["panels"]
        off = swell * (1 - (1 - 2 * from_seam) ** 2) * np.sin(np.pi * np.clip(rise, 0, 1)) ** 0.6 - sunk * np.exp(-(gap / wide) ** 2) * (1 - smooth_step(rise, 0.90, 1.0))
        return points + out * off[..., None]


def columns_of(crown, style):
    """Where the columns of the crown begin at its lower edge: (azimuth each has farther up, azimuth and rise it begins at). Those over the
    opening behind begin on its arch, square to it at both of its ends."""
    turn = np.radians(np.concatenate([360 / PANELS * panel + np.array(IN_PANEL) for panel in range(PANELS)]))
    start, rise = turn.copy(), np.zeros(len(turn))
    if style["open"]:
        half, high = np.radians(style["open"][0]), style["open"][1]
        over = np.flatnonzero(np.abs(turn - np.pi) <= np.radians(30.0) + 1e-9)
        way = np.linspace(-np.pi / 2, np.pi / 2, len(over))
        start[over] = np.pi + half * np.sin(way)
        rise[over] = crown.rise_at(start[over], crown.edge(start[over]) + high * np.cos(way))
    return turn, start, rise


def crown_sheet(crown, style):
    """The cloth of the crown: outside, rolled in at its lower edge, inside with a band, closed under the button. Points, faces, map."""
    cells, thick = CAP_CELLS, style["thick"]
    turn, start, first = columns_of(crown, style)
    count = len(turn)
    # Each column is walked from the edge to the button, and its rows stand evenly on it.
    share = np.linspace(0, 1, 61)
    turns = turn[:, None] + (start - turn)[:, None] * (1 - smooth_step(share, 0.0, 0.75))
    rises = first[:, None] + (1 - first[:, None]) * share
    way = np.concatenate([np.zeros((count, 1)), np.cumsum(np.linalg.norm(np.diff(crown.smooth(turns, rises), axis=1), axis=2), axis=1)], axis=1)

    def row(far=None, part=None):
        """Azimuth and rise of a place of every column: `far` from its lower end, or a `part` of its length."""
        at = np.minimum(far, 0.9 * way[:, -1]) if far is not None else part * way[:, -1]
        return np.array([np.interp(one, line, turns[k]) for k, (one, line) in enumerate(zip(at, way))]), np.array([np.interp(one, line, rises[k]) for k, (one, line) in enumerate(zip(at, way))])

    def on_map(place):
        """A ring of the outside on the map, as one sees the crown from above."""
        turn_at, far = np.append(place[0], place[0][0]), crown.from_button(*place) / crown.most * 0.5 * 0.97
        far = np.append(far, far[0])
        return np.array([in_cell(cells["crown"], x, y) for x, y in zip(0.5 + far * np.sin(turn_at), 0.5 - far * np.cos(turn_at))])

    within = lambda place, depth: crown.at(*place) - crown.out(*place) * depth
    outer = [row(part=np.full(count, k / CROWN_ROWS)) for k in range(CROWN_ROWS)]
    halfway, band = row(part=np.full(count, 0.62)), row(far=np.full(count, style["band"]))
    down = unit(crown.at(*outer[0]) - crown.at(*outer[1]))
    disc = [on_map(place) for place in outer]
    dark, light = in_cell(cells["inside"], 0.5, 0.5), in_cell(cells["crown"], 0.5, 0.5)
    # From under the button down the inside, over the band that lies against the head, round the edge and up the outside.
    rings = [within(halfway, thick), within(band, thick), within(outer[0], thick), within(outer[0], 0.5 * thick) + down * 0.55 * thick, *(crown.at(*place) for place in outer)]
    places = [{"inside": [dark] * (count + 1)}, {"inside": [dark] * (count + 1), "band": round_cell(cells["band"], count, 1.0)}, {"band": round_cell(cells["band"], count, 0.0), "edge": round_cell(cells["edge"], count, 0.0)},
              {"edge": round_cell(cells["edge"], count, 1.0), "crown": disc[0]}, *({"crown": one} for one in disc)]
    top = crown.at(np.zeros(1), np.ones(1))[0]
    return wrapped(rings, places, ["inside", "inside", "band", "edge", *["crown"] * (CROWN_ROWS + 1)], [(top - (0, 0, thick), dark), (top, light)])


class Brim:
    """The brim of a cap: places of its middle layer at `side` (-1 its right corner, 1 its left one) and `far` (0 where it is sewn to the crown, 1 its
    outer edge)."""

    def __init__(self, crown, style):
        self.crown, self.style = crown, style
        self.half, self.long, self.drop, self.arch = np.radians(style["brim"][0]), *style["brim"][1:4]
        self.corner = self.sewn(np.array([1.0]))[0]
        seam = self.sewn(np.linspace(0, 1, 40))
        # How high the seam lies by how far to the side it is: a brim is a flat sheet, bent as the seam bends it.
        self.bent = lambda x: np.interp(np.abs(x), seam[:, 0], seam[:, 2])

    def sewn(self, side):
        """Where it goes into the edge of the crown: inside its cloth, a little over its lower end."""
        turn = np.asarray(side, float) * self.half
        return self.crown.smooth(turn, np.zeros_like(turn)) - self.crown.out(turn, np.zeros_like(turn)) * 0.6 * self.style["thick"] + UP * 0.35 * self.style["thick"]

    def at(self, side, far):
        side, far = np.broadcast_arrays(np.asarray(side, float), np.asarray(far, float))
        inner = self.sewn(side)
        turn, square = side * np.pi / 2, self.style["brim"][4]
        x = (self.corner[0] + 0.02) * np.sign(turn) * np.abs(np.sin(turn)) ** (2 / square)
        y = self.corner[1] - 0.02 - (self.corner[1] - self.sewn(np.zeros(1))[0, 1] + self.long) * np.cos(turn) ** (2 / square)
        out = inner[..., :2] + (np.stack([x, y], axis=-1) - inner[..., :2]) * far[..., None]
        gone = np.linalg.norm(out - inner[..., :2], axis=-1)
        # It hangs a little to the front, and its sides more so where it is long: at its corners it runs out into the edge of the crown.
        height = self.bent(out[..., 0]) - np.tan(np.radians(self.drop)) * gone - self.arch * smooth_step(gone, 0.0, 0.6 * self.long) * np.abs(out[..., 0] / self.corner[0]) ** 2.2
        return np.concatenate([out, height[..., None]], axis=-1)

    def out(self, side, far):
        """The way up out of it."""
        side, far = np.broadcast_arrays(np.clip(np.asarray(side, float), -0.97, 0.97), np.asarray(far, float))
        found = unit(crossed(self.at(side + 0.02, far) - self.at(side - 0.02, far), self.at(side, np.minimum(far + 0.02, 1)) - self.at(side, np.maximum(far - 0.02, 0))))
        return found * np.sign(found[..., 2:])

    def hides(self, face):
        """How far it hangs before what one has to see of a face from the front, at the height of the eyes: the brows, and a little over them."""
        side, far = np.meshgrid(np.linspace(-1, 1, 61), np.linspace(0.1, 1, 10))
        places = self.at(side, far) - self.out(side, far) * self.style["brim"][5] / 2
        x = np.arange(0.05, 1.0, 0.05)
        near = np.abs(np.abs(places[..., 0].ravel()) - x[:, None]) < 0.05
        return float((face.brow(x) + self.style["free"] - np.where(near, places[..., 2].ravel(), np.inf).min(axis=1)).max())

    def length(self, side):
        """How long it is from the crown to its outer edge."""
        points = self.at(np.asarray(side, float)[:, None], np.linspace(0, 1, 12)[None])
        return np.linalg.norm(np.diff(points, axis=1), axis=2).sum(axis=1)


def brim_sheet(brim, style, count=28):
    """The brim: its upper side, an edge that goes round, its under side, and the side that is sewn into the crown. Points, faces, map."""
    side = np.sin(np.linspace(-1, 1, count + 1) * np.pi / 2 * 0.82) / np.sin(np.pi / 2 * 0.82)
    half = style["brim"][5] / 2
    lines = []
    for far in (0.0, 0.34, 0.68, 0.95):
        lines.append((brim.at(side, far) + brim.out(side, far) * half, "brim", far))
    edge, up = brim.at(side, 1.0), brim.out(side, 1.0)
    away = unit(edge - brim.at(side, 0.9))
    lines += [(edge + up * half * 0.62 + away * half * 0.5, "brim", 1.0), (edge - up * half * 0.62 + away * half * 0.5, "under", 1.0)]
    for far in (0.95, 0.5, 0.0):
        lines.append((brim.at(side, far) - brim.out(side, far) * half, "under", far))
    points = np.concatenate([line[0] for line in lines])
    wide, faces, uv = count + 1, [], []
    corner = lambda line, k, cell: in_cell(CAP_CELLS[cell], (side[k] + 1) / 2, lines[line][2])
    for line in range(len(lines)):
        then = (line + 1) % len(lines)
        cell = "brim" if line < 5 else "under"
        for k in range(count):
            faces.append((line * wide + k, line * wide + k + 1, then * wide + k + 1, then * wide + k))
            uv.append([corner(line, k, cell), corner(line, k + 1, cell), corner(then, k + 1, cell), corner(then, k, cell)])
    for k, turned in ((0, 1), (count, -1)):
        faces.append(tuple(line * wide + k for line in range(len(lines)))[::turned])
        uv.append([in_cell(CAP_CELLS["under"], 0.5, 0.5)] * len(lines))
    return points, faces, uv


def strap(crown, style):
    """The strap that closes the opening behind: a flat bar whose ends lie in the cloth of the crown."""
    half, tall, thick = np.radians(style["open"][0]), style["strap"], style["thick"]
    turn = np.linspace(np.pi - half - 0.10, np.pi + half + 0.10, 11)
    rise = crown.rise_at(turn, crown.edge(turn) + 0.55 * tall)
    path = crown.smooth(turn, rise) - crown.out(turn, rise) * 0.62 * thick
    return tube(path, UP, 0.5 * tall, 0.30 * thick, CAP_CELLS["strap"], sides=8, dome=0.0, boxy=5.0)


def cap(face, style):
    """A cap on a head (`Face`), in metres, as `Pieces.made` gives it, with its `crown` and its `brim`."""
    lift, pieces = 0.0, Pieces()
    for _ in range(5):
        crown = Crown(face, style, lift)
        brim = Brim(crown, style)
        low = brim.hides(face)
        if low < 0.002:
            break
        lift += low
    pieces.add(*crown_sheet(crown, style))
    pieces.add(*brim_sheet(brim, style))
    if style["open"]:
        pieces.add(*strap(crown, style))
    wide = style["button"]
    pieces.add(*pebble((0.0, crown.middle, crown.top), np.eye(3), (wide, wide, 0.55 * wide), CAP_CELLS["button"], turns=10, rows=4))
    made = pieces.made()
    made.points, made.crown, made.brim = face.middle + face.apart * made.points, crown, brim
    made.found = f"{2000 * face.apart * crown.halves[0]:.0f} mm wide, its top {1000 * face.apart * crown.top:.0f} mm over the eyes"
    return made


def stitches(across, along, wide=0.0075, long=0.052):
    """How much thread shows (0..1) where a row of stitches runs: `across` it, how far from the row; `along` it, how far on."""
    across, along = np.broadcast_arrays(across, along)
    out, near = np.zeros(across.shape), np.abs(across) < 2.6 * wide
    step = (along[near] / long) % 1
    out[near] = np.exp(-(across[near] / wide) ** 2) * smooth_step(step, 0.0, 0.14) * (1 - smooth_step(step, 0.60, 0.74))
    return out


def cap_map(made, style, size=1024):
    """The colour map of a cap (size x size x 3, sRGB, rows from the bottom): the cloth, darker where it goes down into a seam, with a row of
    stitches at each side of it and two over the edge, an eyelet in each panel, and rows of stitches along the brim."""
    crown, brim = made.crown, made.brim
    cloth, thread, under = (np.asarray(style[name], float) for name in ("cloth", "thread", "under"))
    out = np.zeros((size, size, 3)) + cloth

    def painted(cell, colour, dark, sewn):
        rows, columns = cell
        shown = colour * np.clip(dark, 0, 1.3)[..., None]
        out[rows, columns] = shown + (thread - shown) * np.clip(sewn, 0, 1)[..., None]

    # The crown, seen from above: how far a place is from the button, from its edge and from the next seam.
    rows, columns, u, v = cell_grid(size, CAP_CELLS["crown"])
    turn, far = np.arctan2(u - 0.5, 0.5 - v), np.hypot(u - 0.5, v - 0.5) / (0.5 * 0.97) * crown.most
    over = np.interp(turn, crown.turns, crown.down[:, 0]) - far
    round_it = np.interp(far, crown.stops, crown.round)
    panel = 2 * np.pi / PANELS
    from_middle = (turn % panel - panel / 2) * round_it
    seam = np.minimum(turn % panel, panel - turn % panel) * round_it
    seen = style.get("seams", 1.0)
    dark = (1 - seen * (0.30 * np.exp(-(seam / 0.011) ** 2) + 0.10 * np.exp(-(seam / 0.045) ** 2))) * (1 - 0.16 * np.exp(-np.maximum(over, 0) / 0.07))
    sewn = np.where(over > 0.10, stitches(seam - 0.040, far), 0) * smooth_step(far, 0.10, 0.16)
    for high in (0.045, 0.090):
        sewn = np.maximum(sewn, stitches(over - high, turn * 1.0))
    if style["open"]:
        # Over the opening behind, along its arch.
        half, high = np.radians(style["open"][0]), style["open"][1]
        way = np.linspace(-np.pi / 2, np.pi / 2, 60)
        at = np.pi + half * np.sin(way)
        rise = crown.rise_at(at, crown.edge(at) + high * np.cos(way))
        down = crown.from_button(at, rise)
        arch = np.stack([half * np.sin(way) * np.interp(down, crown.stops, crown.round), down], axis=1)
        behind = np.abs(np.abs(turn) - np.pi) < half + 0.25
        flat = np.stack([(turn[behind] % (2 * np.pi) - np.pi) * round_it[behind], far[behind]], axis=1)
        gap = np.linalg.norm(flat[:, None] - arch[None], axis=2)
        near, number = gap.min(axis=1), gap.argmin(axis=1)
        length = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(arch, axis=0), axis=1))])
        dark[behind] *= 1 - 0.16 * np.exp(-near / 0.05)
        sewn[behind] = np.maximum(np.where(near < 0.075, 0, sewn[behind]), stitches(near - 0.045, length[number]))
    eyelet = np.hypot(far - 0.40 * crown.most, from_middle)
    dark = dark * (1 - 0.72 * seen * (1 - smooth_step(eyelet, 0.014, 0.022)))
    sewn = seen * np.maximum(sewn * (eyelet > 0.05), 0.85 * np.exp(-((eyelet - 0.031) / 0.009) ** 2))
    painted((rows, columns), cloth, dark, sewn)
    # The brim, above and below: rows of stitches that follow its outer edge.
    knots = np.linspace(-1, 1, 41)
    lengths = brim.length(knots)
    for name, colour in (("brim", cloth), ("under", under)):
        rows, columns, u, v = cell_grid(size, CAP_CELLS[name])
        side, long = 2 * u - 1, np.interp(2 * u - 1, knots, lengths)
        from_edge = (1 - v) * long
        sewn = np.zeros_like(u)
        for number in range(6):
            sewn = np.maximum(sewn, stitches(from_edge - 0.055 - 0.115 * number, side * 1.25) * (v * long > 0.03))
        painted((rows, columns), colour, 1 - 0.30 * np.exp(-v * long / 0.05), sewn * (0.8 if name == "brim" else 0.35))
    rows, columns, u, v = cell_grid(size, CAP_CELLS["band"])
    painted((rows, columns), np.asarray(style["lining"], float), 1 - 0.25 * smooth_step(v, 0.4, 1.0), stitches(v - 0.90, u * 6.0, 0.03))
    rows, columns, u, v = cell_grid(size, CAP_CELLS["strap"])
    # The strap has a row of holes, and one end lies over the other.
    holes = np.hypot(((u * 14) % 1 - 0.5) * 0.10, np.minimum(np.abs(v - 0.5), np.minimum(v, 1 - v)) * 0.55)
    painted((rows, columns), cloth * 0.93, (1 - 0.60 * (1 - smooth_step(holes, 0.013, 0.022))) * (1 - 0.45 * np.exp(-((u - 0.62) / 0.006) ** 2)), 0 * u)
    for name, colour, light in (("edge", cloth, 0.90), ("button", np.asarray(style.get("knob", cloth), float), 0.94), ("inside", cloth, 0.55)):
        rows, columns, u, v = cell_grid(size, CAP_CELLS[name])
        painted((rows, columns), colour * light, 1 + 0 * u, 0 * u)
    return np.clip(out, 0, 1)


# ---- a straw hat

# On the map: the upper side as one sees it from above, from the middle of the top out to the end of the brim; the under side of the brim, the ribbon
# and its bow round the hat; and the inside.
HAT_CELLS = {"upper": (0.0, 0.28, 0.72, 1.0), "under": (0.0, 0.0, 1.0, 0.13), "ribbon": (0.0, 0.14, 1.0, 0.20), "bow": (0.0, 0.21, 0.70, 0.27), "inside": (0.74, 0.90, 0.84, 1.0)}
HAT_COLUMNS = 48


def hat(face, style):
    """A straw hat with a ribbon, in metres, as `Pieces.made` gives it: a stiff upright crown with a flat top and a broad brim, the ends of the ribbon
    laid flat over each other on the character's left. With `far` and `round`: how far out from its middle the rows of its upper side lie, over
    the straw, and how far from the axis they are; `foot` is where its brim begins."""
    crown, pieces, cells = Crown(face, style), Pieces(), HAT_CELLS
    turn, thick, count = 2 * np.pi * np.arange(HAT_COLUMNS) / HAT_COLUMNS, style["thick"], HAT_COLUMNS
    wide, front, sides, edge = style["brim"]
    tall, proud = style["ribbon"]
    ways = np.stack([np.sin(turn), -np.cos(turn), 0 * turn], axis=1)
    foot = crown.smooth(turn, 0 * turn)

    def brim(far, over):
        """A ring of the brim, `far` (0 the crown, 1 its end) and so much `over` its middle layer: it hangs a little before and behind, and its
        sides roll up. That of a stiff hat lies in the plane of its edge."""
        bend = front + (sides - front) * np.sin(turn) ** 2
        return foot + ways * (wide * far) + UP * (bend * far ** 2 + over + crown.slope * wide * far * np.cos(turn))[:, None]

    wall = lambda height, out: (lambda rise: crown.smooth(turn, rise) + crown.out(turn, rise) * out)(crown.rise_at(turn, foot[:, 2] + height))
    rows = lambda rise, depth: crown.smooth(turn, np.full(count, rise)) - crown.out(turn, np.full(count, rise)) * depth
    half = edge / 2
    middle = np.array([0.0, crown.middle, crown.top])
    # From under the top down the inside, out under the brim, round its end, back over it, up the ribbon and the straw to the top.
    inner = [rows(0.45, thick), wall(0.5 * half, -thick)]
    under = [brim(0.05, -half), brim(0.50, -half), brim(0.965, -half)]
    upper = [brim(1.0, -0.45 * half), brim(1.0, 0.45 * half), brim(0.965, half), brim(0.66, half), brim(0.33, half), brim(0.03, half)]
    ribbon = [wall(half + 0.01, proud), wall(tall, proud)]
    top = [wall(tall + 0.02, 0.0), rows(0.42, 0), rows(0.55, 0), rows(0.67, 0), rows(0.79, 0), rows(0.91, 0)]
    outside = top[::-1] + ribbon[::-1] + upper[::-1]
    # How far each ring lies from the middle of the top, over the straw: the mean all round, so that the rows of straw are the rings themselves.
    steps = [np.linalg.norm(a - b, axis=1).mean() for a, b in zip([np.tile(middle, (count, 1))] + outside[:-1], outside)]
    far = np.cumsum(steps)
    most, on = far[-1], {}
    closed_turn = np.append(turn, 0.0)
    for number, ring in enumerate(outside):
        at = far[number] / most * 0.5 * 0.98
        on[id(ring)] = np.array([in_cell(cells["upper"], x, y) for x, y in zip(0.5 + at * np.sin(closed_turn), 0.5 - at * np.cos(closed_turn))])
    dark, light = in_cell(cells["inside"], 0.5, 0.5), in_cell(cells["upper"], 0.5, 0.5)
    rings, places = inner + under + upper + ribbon + top, []
    for number, ring in enumerate(rings):
        place = {"inside": [dark] * (count + 1)}
        if id(ring) in on:
            place["upper"] = on[id(ring)]
        if number in (2, 3, 4, 5):
            place["under"] = round_cell(cells["under"], count, (0.05, 0.5, 0.965, 1.0)[number - 2])
        if ring is ribbon[0] or ring is ribbon[1]:
            place["ribbon"] = round_cell(cells["ribbon"], count, float(ring is ribbon[1]))
        places.append(place)
    strips = ["inside"] * 3 + ["under"] * 3 + ["upper"] * 6 + ["ribbon"] + ["upper"] * 7
    pieces.add(*wrapped(rings, places, strips, [(middle - (0, 0, thick), dark), (middle, light)]))
    if style["bow"]:
        # The ribbon laid flat to both sides, drawn in where its end goes round it.
        at = np.radians(style["bow"][0]) + np.linspace(-1, 1, 9) * style["bow"][1] / 2 / float(np.hypot(*(foot[count // 4, :2] - (0, crown.middle))))
        waist = 1 - 0.38 * np.exp(-(np.linspace(-1, 1, 9) / 0.28) ** 2)
        high = crown.edge(at) + 0.52 * tall
        place = lambda out: (lambda rise: crown.smooth(at, rise) + crown.out(at, rise) * out)(crown.rise_at(at, high))
        pieces.add(*tube(place(proud + 0.030), UP, 0.56 * tall * waist, 0.024, cells["bow"], sides=8, dome=0.0, boxy=5.0))
        knot = place(proud + 0.036)[3:6]
        pieces.add(*tube(knot[1] + (knot - knot[1]) * 0.55, UP, 0.50 * tall, 0.036, cells["ribbon"], sides=8, dome=0.0, boxy=4.0))
    made = pieces.made()
    made.points, made.crown = face.middle + face.apart * made.points, crown
    made.found = f"{2000 * face.apart * (crown.halves[0] + wide):.0f} mm wide with its brim, its top {1000 * face.apart * crown.top:.0f} mm over the eyes"
    made.far, made.round = np.append(0, far), np.append(0, [np.hypot(ring[:, 0], ring[:, 1] - crown.middle).mean() for ring in outside])
    made.most, made.foot = most, far[len(top) + len(ribbon)]
    return made


def straw(far, turn, round_it, row=0.085, long=0.060, much=1.0):
    """How light (about 1) plaited straw is: rows round the middle, `far` from it, each a plait of slanted blades, and a dark line between two. `much`: how
    strongly it shows, less on fine white straw."""
    number = np.floor(far / row)
    within = far / row - number
    # As many blades in a row as go round it there.
    blades = np.maximum(np.round(2 * np.pi * np.interp((number + 0.5) * row, *round_it) / long), 8)
    phase = turn / (2 * np.pi) * blades + np.abs(within - 0.5) * 1.5 + 0.5 * (number % 2)
    blade = np.floor(phase)
    tint = np.sin(12.9898 * (blade % blades) + 78.233 * number + 37.7 * (within > 0.5)) * 43758.5453
    tint = tint - np.floor(tint)
    light = (1 - 0.30 * np.exp(-(np.minimum(within, 1 - within) / 0.09) ** 2)) * (1 - 0.16 * np.exp(-(np.minimum(phase - blade, 1 - phase + blade) / 0.11) ** 2)) * (0.93 + 0.12 * tint)
    return 1 + much * (light - 1)


def hat_map(made, style, size=1024):
    """The colour map of a straw hat (size x size x 3, sRGB, rows from the bottom)."""
    blades, cloth, much = np.asarray(style["cloth"], float), np.asarray(style["band"], float), style.get("plait", 1.0)
    out = np.zeros((size, size, 3)) + blades
    rows, columns, u, v = cell_grid(size, HAT_CELLS["upper"])
    turn, far = np.arctan2(u - 0.5, 0.5 - v), np.hypot(u - 0.5, v - 0.5) / (0.5 * 0.98) * made.most
    # Darker in the corner between the crown and its brim.
    foot = made.foot
    shade = 1 - 0.30 * np.exp(-np.maximum(far - foot, 0) / 0.10) * (far > foot - 0.02)
    out[rows, columns] = blades * (straw(far, turn, (made.far, made.round), much=much) * shade)[..., None]
    rows, columns, u, v = cell_grid(size, HAT_CELLS["under"])
    out[rows, columns] = blades * (style.get("under", 0.86) * straw(foot + v * (made.most - foot), 2 * np.pi * u, (made.far, made.round), much=much) * (1 - 0.35 * np.exp(-v / 0.12)))[..., None]
    for name, ribs in (("ribbon", 340), ("bow", 60)):
        rows, columns, u, v = cell_grid(size, HAT_CELLS[name])
        # Ribbed silk, a little lighter at its selvedge.
        light = 1 + 0.10 * np.cos(2 * np.pi * ribs * u) + 0.35 * np.exp(-(np.minimum(v, 1 - v) / 0.10) ** 2)
        out[rows, columns] = cloth * light[..., None]
    rows, columns, u, v = cell_grid(size, HAT_CELLS["inside"])
    out[rows, columns] = blades * 0.55
    return np.clip(out, 0, 1)


# ---- a turban band

BAND_CELLS = {"band": (0.0, 0.42, 1.0, 1.0), "knot": (0.0, 0.0, 0.36, 0.40), "end": (0.38, 0.0, 1.0, 0.40)}
BAND_COLUMNS = 60
# Round the band, a place at a time: how far up it is (-1 its lower edge, 1 its upper one) and how far out, as a share of its depth.
BAND_ROUND = ((0.0, 0.0), (-0.62, 0.0), (-0.97, 0.22), (-0.86, 0.72), (-0.50, 0.96), (-0.16, 1.0), (0.18, 1.0), (0.52, 0.96), (0.86, 0.72), (0.97, 0.22), (0.62, 0.0))


def folds(turn, up, knot):
    """How deep the cloth of a band lies in a fold (0..1) at azimuths and heights (-1..1) of it: a few that run along it, wander, and come together at
    the knot."""
    near = np.exp(-(np.abs((turn - knot + np.pi) % (2 * np.pi) - np.pi) / 0.35) ** 2)
    lines = 0.5 + 0.5 * np.cos(2 * np.pi * (1.35 * up + 0.16 * np.sin(2 * turn + 0.7) + 0.10 * np.sin(5 * turn)))
    return lines ** 6 * (0.75 + 0.25 * near)


def band(face, style):
    """A band of cloth round the head, in metres, as `Pieces.made` gives it: over the forehead, over the ears and down to the nape, folded along its
    length, with a knot whose two ends stand up."""
    pieces, cells, deep, half = Pieces(), BAND_CELLS, style["deep"], style["tall"] / 2
    turn = 2 * np.pi * np.arange(BAND_COLUMNS) / BAND_COLUMNS - np.pi
    height = face.round(style["way"])(turn)
    knot = np.radians(style["knot"][0])
    drawn = 1 - 0.38 * np.exp(-(np.abs((turn - knot + np.pi) % (2 * np.pi) - np.pi) / 0.20) ** 2)
    axis = np.array([0.0, face.skull.middle[1], 0.0])
    ways = np.stack([np.sin(turn), -np.cos(turn), 0 * turn], axis=1)
    # Where the skull is at both edges and in the middle of the band: it is laid on the cone that touches it there.
    reach = lambda high: np.array([np.linalg.norm((face.covered.reach((0.0, axis[1], one), way) - axis)[:2]) for one, way in zip(high, ways)])
    low, middle, top = (reach(height + part * half * drawn) for part in (-1, 0, 1))
    lean = np.clip((top - low) / (2 * half), -0.9, 0.9)
    lie = np.maximum(middle, (top + low) / 2) + style["room"]
    for _ in range(3):
        lie, lean = (0.5 * line + 0.25 * (np.roll(line, 1) + np.roll(line, -1)) for line in (lie, lean))
    out = unit(ways - UP * lean[:, None])
    up = unit(UP + ways * lean[:, None])
    rows = []
    for high, far in BAND_ROUND:
        sunk = 0.24 * folds(turn, high, knot) * (far > 0.5)
        rows.append(axis + ways * lie[:, None] + UP * height[:, None] + up * (high * half * drawn)[:, None] + out * (deep * (far - sunk))[:, None])
    points, count, sides = np.stack(rows, axis=1).reshape(-1, 3), len(turn), len(BAND_ROUND)
    faces, uv, way = [], [], np.concatenate([[0], np.cumsum([np.hypot(b[0] - a[0], (b[1] - a[1]) * 0.3) for a, b in zip(BAND_ROUND, BAND_ROUND[1:] + BAND_ROUND[:1])])])
    for i in range(count):
        k = (i + 1) % count
        for j in range(sides):
            m = (j + 1) % sides
            # On the map by how far up a place is: the hidden side lies where the outside of the same height does.
            one, two = (BAND_ROUND[n][0] / 2 + 0.5 for n in (j, m))
            faces.append((i * sides + j, k * sides + j, k * sides + m, i * sides + m))
            uv.append([in_cell(cells["band"], a, b) for a, b in ((i / count, one), ((i + 1) / count, one), ((i + 1) / count, two), (i / count, two))])
    pieces.add(points, faces, uv)
    # The knot: a turn of cloth over the band, and the ends that come out of it.
    at = int(np.argmin(np.abs(turn - knot)))
    place, side, rise = rows[5][at], unit(crossed(up[at], out[at])), up[at]
    size = style["knot"][1]
    pieces.add(*pebble(place + out[at] * 0.10 * size + rise * 0.10 * size, np.stack([side, rise, out[at]]), (0.62 * size, 0.92 * size, 0.62 * size), cells["knot"], turns=10, rows=6, laid=True))
    for hand, (tilt, long) in zip((1, -1), style["ends"]):
        ahead = np.cos(np.radians(tilt)) * rise + hand * np.sin(np.radians(tilt)) * side
        flat = unit(crossed(ahead, out[at]))
        share = np.linspace(0, 1, 9)
        path = place + out[at] * (0.25 * size + 0.35 * size * np.sin(share * np.pi * 0.8))[:, None] + ahead * (share * long)[:, None] + flat * (hand * 0.10 * long * share ** 2)[:, None]
        wide = np.interp(share, (0, 0.25, 0.55, 0.80, 0.93, 1.0), (0.34, 0.62, 0.92, 0.78, 0.46, 0.14)) * size
        pieces.add(*tube(path, flat, wide, 0.30 * size * np.interp(share, (0, 0.4, 1), (1.0, 0.75, 0.35)), cells["end"], sides=8, dome=0.6))
    made = pieces.made()
    made.points, made.knot = face.middle + face.apart * made.points, knot
    made.found = f"{2000 * face.apart * style['tall'] / 2:.0f} mm tall"
    return made


def band_map(made, style, size=512):
    """The colour map of the band (size x size x 3, sRGB, rows from the bottom): cloth, darker in its folds."""
    cloth = np.asarray(style["cloth"], float)
    out = np.zeros((size, size, 3)) + cloth
    weave = lambda u, v, across, up: 1 + 0.025 * np.sign(np.sin(2 * np.pi * across * u) * np.sin(2 * np.pi * up * v))
    rows, columns, u, v = cell_grid(size, BAND_CELLS["band"])
    high = 2 * v - 1
    out[rows, columns] = cloth * ((1 - 0.42 * folds(2 * np.pi * u - np.pi, high, made.knot) - 0.22 * np.abs(high) ** 6) * weave(u, v, 128, 74))[..., None]
    rows, columns, u, v = cell_grid(size, BAND_CELLS["knot"])
    # The cloth goes round the knot from the top to the bottom.
    out[rows, columns] = cloth * ((1 - 0.36 * (0.5 + 0.5 * np.cos(2 * np.pi * (5 * u + 0.25 * np.sin(3 * v)))) ** 5) * weave(u, v, 46, 50))[..., None]
    rows, columns, u, v = cell_grid(size, BAND_CELLS["end"])
    # Out of the knot the folds open like a fan.
    out[rows, columns] = cloth * ((1 - 0.40 * (0.5 + 0.5 * np.cos(2 * np.pi * 4 * v)) ** 6 * (1 - smooth_step(u, 0.35, 0.95)) - 0.35 * (1 - smooth_step(u, 0.0, 0.22))) * weave(u, v, 80, 50))[..., None]
    return np.clip(out, 0, 1)


# ---- a stud in the nose

def stud(face, style):
    """A small ball in the wing of the nose, on the character's left, in metres, as `Pieces.made` gives it. `at` is where it sits on the skin."""
    tip = face.tip
    heights = tip[2] + np.linspace(-0.22, 0.06, 15)
    depth = tip[1] + style["behind"]
    wide = [face.wing(depth, height) for height in heights]
    height = heights[int(np.argmax(wide))] + style["above"]
    place = np.array([face.wing(depth, height), depth, height])
    ahead = np.array([face.wing(depth + 0.02, height) - face.wing(depth - 0.02, height), 0.04, 0.0])
    up = np.array([face.wing(depth, height + 0.02) - face.wing(depth, height - 0.02), 0.0, 0.04])
    out = unit(crossed(ahead, up))
    out = out * np.sign(out[0])
    side = unit(up - out * (up @ out))
    pieces, size = Pieces(), style["size"]
    pieces.add(*pebble(place + out * 0.35 * size, np.stack([side, crossed(out, side), out]), (size, size, 0.8 * size), (0, 0, 1, 1), turns=10, rows=6))
    made = pieces.made()
    made.points, made.at = face.middle + face.apart * made.points, face.middle + face.apart * place
    made.found = f"{2000 * face.apart * size:.1f} mm across"
    return made


# How each kind is made, from a `Face` and its style, and how it is painted, from what was made and the style; one with no map is of one colour.
KINDS = {"glasses": (glasses, glasses_map), "cap": (cap, cap_map), "hat": (hat, hat_map), "band": (band, band_map), "stud": (stud, None)}


# ---- in the scene

def shapes_of_the_front(scene, at):
    """Where the skin and the brows near the eyes go in every shape key at full weight, and in both blinks together (n x 3)."""
    found = []
    for obj in (scene.body, scene.brows):
        rest = scene.points(obj)
        near = (np.abs(rest[:, 2] - at.middle[2]) < 0.9 * at.unit) & (rest[:, 1] < at.middle[1] + 0.8 * at.unit)
        found.append(rest[near])
        moved = {key: scene.points(obj, key)[near] for key in scene.keys(obj)}
        found += [places[np.linalg.norm(places - rest[near], axis=1) > 1e-5] for places in moved.values()]
    return np.concatenate(found)


def of_rio(told, cm):
    """What somebody of Rio wears on the head, as styles like those above, from what the table of them says (`worn`, in the words of `toon_people`; besides
    those, `thick` makes a wire finer or thicker, 1 the usual). `cm`: what a centimetre of that table is on this head, in distances between the eyes."""
    part = lambda colour, light=1.0: tuple(min(1.0, light * one / 255) for one in colour)
    found = []
    if "glasses" in told:
        one = told["glasses"]
        dark = one.get("lens")
        # Those that are pushed up have dark lenses, whatever is said: a clear one on the hair would be a wire in it.
        style = {**(DARK if one.get("up") else CLEAR), "outline": {"round": "ring", "square": "box"}[one["shape"]]}
        # Painted darker than told, for the lamps make a round bar lighter: the told red (150, 58, 52) is (123, 43, 40) on the picture of its owner, and was (164, 73, 73)
        # on ours. The light on it is a lighter tone of its own: with white on it gold looked like brass that has faded.
        frame, thick = part(one.get("colour") or dark or (34, 26, 24), 0.77), one.get("thick", 1.0)
        style.update(frame=frame, tip=frame, light=tuple(min(1.0, 1.4 * one) for one in frame), rim=thick * style["rim"], arm=tuple(thick * half for half in style["arm"]))
        if one["shape"] == "square":
            style["size"] = 1.03 * style["size"]
            if not dark:
                # The arms leave them near their upper corners, and rise less.
                style.update(hinge=28.0, slant=13.8)
        if dark or one.get("up"):
            style.update(lens=True, glass=(part(dark, 0.8), part(dark, 1.3)) if dark else DARK["glass"], veil=DARK["veil"])
        found.append(style)
    if "hat" in told:
        one = told["hat"]
        brim, plait, under = {"boater": (4.2, 0.12, 1.0), "straw": (6.4, 0.27, 0.74), "toque": (0.25, 0.0, 1.0)}[one["shape"]]
        # The cap of a cook is a hat all the same: hardly a brim, a band as high as a hand is broad, and more than twice as tall.
        tall = {"ribbon": (0.42, 0.016), "roughness": 0.95, "shine": 0.0} if one["shape"] == "toque" else {}
        # On the pictures of the owner straw is nearly plain, and a twelfth nearer to white than told.
        light = tuple(tone + (1 - tone) / 12 for tone in part(one["colour"]))
        found.append({**BOATER, **tall, "tall": BOATER["tall"] * one.get("tall", 1.0) * (2.0 if tall else 1.0), "brim": (brim * one.get("wide", 1.0) * cm, 0.0, 0.05 if one.get("low") else 0.0, 0.036),
                      # (`low`: its band right on the edge of the hair, and room in it for the hair.)
                      **({"edge": ((0, "brow", 0.25),), "back": 7.0, "room": 0.065, "upright": (5.0, 5.0), "round": 4.6} if one.get("low") else {}),
                      # (`slim`: straight walls close to the head, for who has no hair under it.)
                      **({"edge": ((0, "brow", 0.33),), "room": 0.010, "upright": (9.0, 9.0), "round": 9.0, "lean": 0.0} if one.get("slim") else {}), "plait": plait, "under": under, "cloth": light, "band": part(one["band"])})
    if "cap" in told:
        cloth = told["cap"]["colour"]
        tones = {word: part(cloth, light) for word, light in (("cloth", 1.0), ("thread", 0.80), ("under", 0.88), ("lining", 0.72))}
        # `close`: no balloon, its crown flat and near the head, its peak short.
        found.append({**WHOLE, **(CLOSE if told["cap"].get("close") else {}), **tones, "knob": part(told["cap"].get("button", cloth))})
    return found


def table_cm(at):
    """What a centimetre of the table of the people of Rio is on a head (`at`, the landmarks of a scene), in distances between the eyes: its heads are 23 cm
    from the chin to the crown."""
    return at.head / 23 / at.unit


def styles_of(scene):
    """What a person wears on the head: of somebody of Rio what their entry says (`scene.who`), of the cast of before what PEOPLE does. A list of styles."""
    if getattr(scene, "who", None):
        # (Their turbans are hair: `toon_hair_rio`.)
        return of_rio(scene.who.get("worn", {}), table_cm(scene.marks()))
    style = style_of(scene.name)
    return [style] if style else []


def style_of(name):
    """What one of the cast of before wears, from PEOPLE, as it is over the hair they have; None if nothing."""
    style = PEOPLE.get(name)
    return {**style, **OLD_HAIR} if style and style["kind"] == "cap" and STYLE_OF.get(name) is None else style


def face_of(scene, at):
    """The head as `Face` has it: with the hair on it if that stays, for a person who has no new one yet."""
    hair = [obj for obj in scene.hair if STYLE_OF.get(scene.name) is None]
    return Face(scene.points(scene.body), scene.triangles(scene.body)[0], at.middle, at.unit, shapes_of_the_front(scene, at), scene.points(scene.brows), at.nose, joined(scene, hair) if hair else None)


def joined(scene, objects):
    """Meshes as one: points (metres) and triangles."""
    points = [scene.points(obj) for obj in objects]
    starts = np.cumsum([0] + [len(some) for some in points])
    return np.concatenate(points), np.concatenate([scene.triangles(obj)[0] + start for obj, start in zip(objects, starts)])


def apply(scene):
    """The step `worn`: what a person came with on the head and for a jewel (`toon_jewels`) or over the shoulder (`toon_towel`) goes, and the same of ours comes."""
    import toon_beanie
    import toon_berets
    import toon_jewels
    import toon_scarves
    import toon_towel

    if not (getattr(scene, "who", None) or {}).get("worn") and scene.name not in {*PEOPLE, *toon_jewels.JEWELS, *toon_towel.TOWELS}:
        scene.say("nothing of ours for this person to wear")
    on_the_head(scene)
    toon_berets.apply(scene)
    toon_beanie.apply(scene)
    toon_jewels.apply(scene)
    toon_towel.apply(scene)
    toon_scarves.apply(scene)


def on_the_head(scene):
    """One mesh by the name the game knows for each thing, that hangs whole from the head, in the place of the old one; the panes of glasses are one of their own."""
    from toon_hair_locks import take_off

    for style in styles_of(scene):
        start, at = time.time(), scene.marks()
        face = face_of(scene, at)
        made = glasses_with(face, style) if style["kind"] == "glasses" else KINDS[style["kind"]][0](face, style)
        take_off(scene, [obj for obj in scene.worn if obj.name.startswith(OLD[style["kind"]])])
        obj = hang(scene, style, made)
        if style["kind"] == "stud":
            go_with_the_skin(scene, obj, made.at)
        scene.say(f"{style['kind']}: {made.triangles} triangles, {made.found} ({time.time() - start:.1f} s)")


def hang(scene, style, made):
    """What was made as a mesh of the character, in its colours."""
    name, paint = NAMES[style["kind"]], KINDS[style["kind"]][1]
    light = tuple(np.asarray(style.get("cloth", (0.8, 0.8, 0.8))) ** 2.2)
    whole, glass = parted(made) if style["kind"] == "glasses" else (made, None)
    obj = scene.add_mesh(name, whole.points, whole.faces, whole.uv, scene.material(name.replace("Acc_", "Toon_"), light, style["roughness"], two_sided=False, shine=style.get("shine", 0.0)))
    if paint:
        scene.write_map(obj, paint(made, style), name=f"{style['kind']}-colour")
    if glass:
        # (By this name the game and the editor know it for a part of the glasses.)
        pane = scene.add_mesh(name + LENS, glass.points, glass.faces, glass.uv, scene.material(name.replace("Acc_", "Toon_") + LENS, (0.8, 0.9, 1.0), 0.35, two_sided=False, shine=0.1))
        scene.write_map(pane, glass_map(style), name="glasses-lens", seen_through="BLEND")
    return obj


def pane_of(scene):
    """The panes of the glasses this module made, or None."""
    return next((obj for obj in scene.worn if obj.name == NAMES["glasses"] + LENS), None)


def go_with_the_skin(scene, obj, at, of=0):
    """What sits in the skin goes where the skin goes: `obj` gets the shape keys of the body, by the same names, that move the places `at` (k x 3,
    metres), and in each the points that sit in a place (`of`: which one, n) go with it as one. The nose of a smile is 3 mm wider than the one at
    rest: the stud sank into it."""
    points, at, of = scene.points(scene.body), np.atleast_2d(at), np.broadcast_to(of, len(obj.data.vertices))
    far = np.linalg.norm(points - at[:, None], axis=2)
    near = np.argsort(far, axis=1)[:, :4]
    share = 1 / (np.take_along_axis(far, near, axis=1) + 1e-4)
    share /= share.sum(axis=1, keepdims=True)
    for key in scene.keys(scene.body):
        step = (scene.shape(scene.body, key)[near] * share[..., None]).sum(axis=1)
        if np.linalg.norm(step, axis=1).max() > 0.0002:
            if not obj.data.shape_keys:
                obj.shape_key_add(name="Basis", from_mix=False)
            obj.shape_key_add(name=key, from_mix=False)
            scene.reshape(obj, key, step[of])


def style_worn(scene, kind):
    """The style of the thing of that kind a person wears; {} if none."""
    return next((style for style in styles_of(scene) if style["kind"] == kind), {})


def made_here(scene, kind):
    """The thing of that kind a person wears if this module made it, else None: what the cast came with has the same name, but not our material."""
    return next((obj for obj in scene.worn if obj.name == NAMES[kind] and any(one and one.name.startswith(NAMES[kind].replace("Acc_", "Toon_")) for one in obj.data.materials)), None)


def lay_on_hair(scene, *hair):
    """For the step that grows the hair, once it is there (`hair`, the new meshes): lays glasses that are pushed up on it, and gives those on the nose straight arms if it hides
    their ends. Those a person came with stay as they are: the hair is tried without the step before it too."""
    from toon_hair_locks import take_off

    style, worn = style_worn(scene, "glasses"), made_here(scene, "glasses")
    if worn is None or not (style.get("pushed") or "slant" in style):
        return
    face, there = face_of(scene, scene.marks()), joined(scene, hair)
    if style.get("pushed"):
        made = glasses_on(face, style, *there)
        for obj, part in zip((worn, pane_of(scene)), parted(made)):
            if obj and part:
                scene.move(obj, part.points - scene.points(obj))
        scene.say(f"glasses laid on the hair, turned up by {made.tilt:.0f} degrees")
        return
    hidden = hides_the_ends(face, style, *there)
    if hidden:
        take_off(scene, [obj for obj in (worn, pane_of(scene)) if obj])
        hang(scene, style, glasses(face, style))
    scene.say("glasses: the hair hides the ends of their arms" if hidden else "glasses: no hair over the ends of straight arms, so theirs go over the ears")


def opening_of(scene):
    """Where a ponytail may come out of the cap a person wears, on the head as it stands: `middle` (metres), the way `out` of the head there, and
    half as `wide` and half as `tall` as the opening is. None if they wear no cap of ours with an opening."""
    style = style_worn(scene, "cap")
    if not style.get("open") or not made_here(scene, "cap"):
        return None
    face = face_of(scene, scene.marks())
    middle, out, wide, tall = cap(face, style).crown.hole()
    return SimpleNamespace(middle=face.middle + face.apart * middle, out=out, wide=face.apart * wide, tall=face.apart * tall)
