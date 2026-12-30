"""
    License information: data/licenses/makehuman_license.txt

    The scalp the styles of `toon_hair_rio` grow on, and what they are made of, in plain numpy: no Blender here, so it is tested without
    it, and no scipy, which the Python of Blender has not got.

    Everything is made on the MakeHuman head that is in the scene (`Scalp`), measured each time by its own marks: brows, ears, crown. The
    numbers of a style count on a common head in centimetres, whoever wears it: `Scalp.common` says where a place of this head is on that
    one, `Scalp.own` the other way about. The styles work in those centimetres too, laid out as on the head that wears them: a bigger head
    gets a bigger hair. z up, the face to -y, the character's left is +x, the origin the middle of the head between the ears.

    What a style is made of: `cloud`, one surface over many balls (curly hair near the head); `tubes` along the ways of `fall` (braids,
    curls, locks); `shell`, hair combed close to the head; `ring` (bands, beads). All of them are closed and look outwards, for the game
    draws the front of a face only. `Sheet` keeps the mesh and paints the one picture it wears.

    The way of building is that of the owner's own generator of the cast of Rio, written anew for a head of our own.
"""
from functools import lru_cache
from itertools import combinations
from types import SimpleNamespace

import numpy as np

import toon_hair_short as short
from toon_hair_base import unit

# The common head, a grown-up's that stands on the floor: heights of the lobe and of the top of the ear, of the edge of a man's hair over
# the forehead and of the crown; depths of the forehead, of the middle of the ear and of the back of the head; half the breadth of the
# skull; and the middle, from which the ways are counted.
HEIGHTS, DEPTHS, HALF, MIDDLE = (151.5, 157.6, 163.0, 168.5), (-7.0, 5.2, 12.3), 7.5, np.array([0.0, 4.0, 157.0])
# How far down a way may point (the sine) that can still meet hair: straight down there is only the inside of the neck.
STEEP = -0.87
# The edges of the hair, as they go down from the middle of the forehead to the sideburn and round its point up again: `over` places over the
# face (how far aside of the middle, how high over the eyes), `beside` places at the side (how far behind the eyes, as a share of the way to
# the front of the ear, how high over the eyes). Told in distances between the eyes, as they are on a head of the usual proportions (`USUAL`); on every other head they are the
# same shares of it: of the way up from the eyes to the crown, of that down to the lobe of the ear, and of half its breadth.
LINES = {
    "straight": {"over": ((0, 0.92), (0.33, 0.92), (0.62, 0.90), (0.80, 0.82)),
                 "beside": ((0.28, 0.735), (0.385, 0.62), (0.48, 0.48), (0.585, 0.34), (0.68, 0.12), (0.715, -0.09), (0.78, -0.18), (0.86, -0.17), (0.93, -0.06), (1.00, 0.12))},
    "soft": {"over": ((0, 0.97), (0.33, 0.96), (0.64, 0.92), (0.80, 0.84)), "beside": ((0.21, 0.70), (0.38, 0.49), (0.62, 0.31), (0.82, 0.16), (0.94, 0.00), (1.03, 0.11))},
    # One round bow from temple to temple, without the corner over the end of the brow, and down in a soft curve to a point before the ear: hair combed up tight.
    "round": {"over": ((0, 0.99), (0.25, 0.98), (0.45, 0.94), (0.62, 0.87)), "beside": ((0.30, 0.71), (0.42, 0.55), (0.55, 0.38), (0.68, 0.24), (0.80, 0.09), (0.89, -0.06), (0.95, -0.14), (1.00, -0.04), (1.04, 0.11))},
    # Long hair that rises from the forehead: level and broad, round the corner of the forehead, and down close before the temple.
    "level": {"over": ((0, 1.00), (0.30, 1.00), (0.55, 0.985), (0.70, 0.94)), "beside": ((0.17, 0.83), (0.27, 0.68), (0.34, 0.50), (0.42, 0.32), (0.54, 0.15), (0.70, 0.00), (0.86, -0.10), (0.95, -0.14), (1.00, -0.04), (1.04, 0.11))},
    # An arch with a small peak in the middle, that comes down over the corners of the forehead to the outer end of the brow: long hair that falls to both sides.
    "bow": {"over": ((0, 1.03), (0.16, 0.99), (0.36, 0.90), (0.54, 0.76), (0.68, 0.60)), "beside": ((0.10, 0.45), (0.17, 0.32), (0.28, 0.18), (0.44, 0.05), (0.62, -0.05), (0.84, -0.12), (0.95, -0.14), (1.00, -0.04), (1.04, 0.11))},
    # Under long locks that run level over the forehead from a parting and turn down outside of the face; and the edge of a cap of fine hair under big curls: level, round the corner of the forehead, straight down beside the face.
    "parted": {"over": ((0, 0.95), (0.08, 0.93), (0.20, 0.88), (0.38, 0.91), (0.58, 0.92), (0.76, 0.89)), "beside": ((0.22, 0.80), (0.29, 0.64), (0.34, 0.48), (0.42, 0.32), (0.54, 0.15), (0.70, 0.00), (0.86, -0.10), (0.95, -0.14), (1.00, -0.04), (1.04, 0.11))},
    "parted open": {"over": ((0, 1.14), (0.07, 1.04), (0.16, 0.93), (0.34, 0.93), (0.55, 0.92), (0.76, 0.89)), "beside": ((0.22, 0.80), (0.29, 0.64), (0.34, 0.48), (0.42, 0.32), (0.54, 0.15), (0.70, 0.00), (0.86, -0.10), (0.95, -0.14), (1.00, -0.04), (1.04, 0.11))},
    "capped": {"over": ((0, 0.93), (0.16, 0.96), (0.40, 0.92), (0.58, 0.94), (0.76, 0.86)), "beside": ((0.19, 0.70), (0.27, 0.57), (0.32, 0.42), (0.37, 0.28), (0.45, 0.13), (0.60, 0.00), (0.80, -0.10), (0.94, -0.14), (1.00, -0.04), (1.04, 0.11))},
    # `arch`: how high over the ear the bare skin goes, to a point; `free`: the same as a round arch from the sideburn over the whole ear; `open`: that notch stays, for one sees it where the sides are shaved or the hair is drawn up.
    "cut": {"over": ((0, 1.00), (0.33, 1.00), (0.62, 0.96), (0.80, 0.86)), "free": 0.20, "open": True,
            "beside": ((0.34, 0.77), (0.43, 0.66), (0.50, 0.50), (0.55, 0.32), (0.585, 0.14), (0.615, -0.02), (0.655, -0.15), (0.72, -0.21), (0.79, -0.17), (0.835, -0.05), (0.855, 0.09))},
    # The same with the forehead a finger lower, and one for white hair over sides shaved close: broader before the ear.
    "faded": {"over": ((0, 0.86), (0.33, 0.86), (0.62, 0.83), (0.80, 0.76)), "free": 0.20, "open": True,
              "beside": ((0.34, 0.69), (0.42, 0.61), (0.49, 0.48), (0.55, 0.32), (0.585, 0.14), (0.615, -0.02), (0.655, -0.15), (0.72, -0.21), (0.79, -0.17), (0.835, -0.05), (0.855, 0.09))},
    "silver": {"over": ((0, 1.21), (0.30, 1.21), (0.55, 1.16), (0.70, 1.05)), "free": 0.20, "open": True,
               "beside": ((0.42, 0.78), (0.52, 0.58), (0.55, 0.38), (0.575, 0.18), (0.595, 0.00), (0.635, -0.15), (0.71, -0.21), (0.79, -0.17), (0.835, -0.05), (0.855, 0.09))},
    # Short all round, that ends over the ear and leaves all of it free.
    "trim": {"over": ((0, 0.99), (0.25, 0.98), (0.45, 0.94), (0.62, 0.87)), "arch": 0.24, "open": True, "beside": ((0.32, 0.71), (0.45, 0.55), (0.58, 0.40), (0.74, 0.28), (0.88, 0.20), (0.97, 0.21))},
    # Hair combed back: nearly straight with round corners, and a broad sideburn before the ear down to half its height, cut level.
    "combed": {"over": ((0, 0.99), (0.33, 0.985), (0.62, 0.94), (0.78, 0.86)), "free": 0.14, "open": True,
               "beside": ((0.34, 0.76), (0.44, 0.64), (0.52, 0.45), (0.56, 0.22), (0.58, 0.00), (0.60, -0.17), (0.65, -0.23), (0.76, -0.22), (0.87, -0.23), (0.92, -0.14), (0.93, -0.02), (0.94, 0.09))},
    # The same of somebody whose forehead has grown higher.
    "combed high": {"over": ((0, 1.21), (0.33, 1.20), (0.60, 1.12), (0.74, 1.01)), "free": 0.14, "open": True,
               "beside": ((0.36, 0.83), (0.45, 0.65), (0.52, 0.45), (0.56, 0.22), (0.58, 0.00), (0.60, -0.17), (0.65, -0.23), (0.76, -0.22), (0.87, -0.23), (0.92, -0.14), (0.93, -0.02), (0.94, 0.09))},
    "tight": {"over": ((0, 0.99), (0.25, 0.98), (0.45, 0.94), (0.62, 0.87)), "arch": 0.24, "open": True,
              "beside": ((0.32, 0.71), (0.45, 0.56), (0.60, 0.39), (0.73, 0.24), (0.84, 0.10), (0.90, 0.06), (0.96, 0.15))},
    # The round bow a finger lower, and a receding edge that leaves less of a tower.
    "low": {"over": ((0, 0.84), (0.25, 0.83), (0.45, 0.80), (0.62, 0.74)), "beside": ((0.30, 0.61), (0.41, 0.50), (0.55, 0.38), (0.68, 0.24), (0.80, 0.09), (0.89, -0.06), (0.95, -0.14), (1.00, -0.04), (1.04, 0.11))},
    "high": {"over": ((0, 1.00), (0.30, 1.00), (0.55, 0.97), (0.72, 0.89)),
             "beside": ((0.42, 0.74), (0.58, 0.56), (0.69, 0.39), (0.75, 0.12), (0.77, -0.09), (0.82, -0.17), (0.88, -0.16), (0.94, -0.06), (1.01, 0.12))},
    "receding": {"over": ((0, 1.18), (0.30, 1.17), (0.55, 1.11), (0.72, 1.00)),
                 "beside": ((0.45, 0.78), (0.62, 0.58), (0.71, 0.40), (0.76, 0.12), (0.77, -0.09), (0.82, -0.17), (0.88, -0.16), (0.94, -0.06), (1.01, 0.12))},
}
# How far the crown is over the eyes, the lobe of the ear under them, and how broad half the skull is, on those: in distances between the eyes.
USUAL = SimpleNamespace(crown=1.49, lobe=0.58, half=0.98)
# So far over the eyes is what the heights of the common head call the edge of the hair, whatever line a person has.
EDGE = 0.94
UP = np.array([0.0, 0.0, 1.0])


def ramp(start, end, x):
    """0 up to `start`, 1 from `end` on, smooth between them (also when `end` is the lower one)."""
    t = np.clip((np.asarray(x, float) - start) / (end - start), 0, 1)
    return t * t * (3 - 2 * t)


def cross(a, b):
    """np.cross for rows of ways, several times as fast."""
    return np.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2], a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], axis=-1)


def nearest(among, asked, count=1):
    """For each of the points `asked` the numbers of the `count` nearest `among` others and how far they are (n x count each), the nearest
    one first."""
    among, asked = np.asarray(among, np.float32), np.asarray(asked, np.float32)
    size, numbers, gaps = (among ** 2).sum(axis=1), [], []
    for start in range(0, len(asked), 2048):
        some = asked[start:start + 2048]
        gap = (some ** 2).sum(axis=1)[:, None] + size - 2 * some @ among.T
        if count == 1:
            number = gap.argmin(axis=1)[:, None]
        else:
            number = np.argpartition(gap, count - 1, axis=1)[:, :count]
            number = np.take_along_axis(number, np.take_along_axis(gap, number, axis=1).argsort(axis=1), axis=1)
        numbers.append(number)
        gaps.append(np.sqrt(np.maximum(np.take_along_axis(gap, number, axis=1), 0)))
    return np.concatenate(numbers), np.concatenate(gaps).astype(float)


def thinned(points, apart, most=None):
    """The numbers of those points, in their order, that keep at least `apart` from each other, `most` of them at the most."""
    kept, free = [], np.ones(len(points), bool)
    while free.any() and len(kept) < (most or len(points)):
        first = int(free.argmax())
        kept.append(first)
        free &= ((points - points[first]) ** 2).sum(axis=1) > apart ** 2
        free[first] = False
    return np.array(kept, int)


def outwards(points, faces):
    """The way out of a mesh at each of its points; points that lie on one another share it."""
    corners = points[faces]
    way = cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    _, same = np.unique(np.round(points, 3), axis=0, return_inverse=True)
    same = same.ravel()
    total = np.zeros((same.max() + 1, 3))
    for k in range(3):
        np.add.at(total, same[faces[:, k]], way)
    return unit(total[same])



def line_of(told):
    """The line of that name; "cut, 0.06 lower" (or higher) is the same with its edge over the forehead by so much of a gap between the eyes lower, and the corner beside the brow with it."""
    name, _, change = told.partition(", ")
    line = LINES[name]
    if change:
        much, way = change.split()
        step = float(much) * {"higher": 1, "lower": -1}[way]
        line = {**line, "over": tuple((aside, up + step) for aside, up in line["over"]), "beside": tuple((share, up + step * min(max((up - 0.25) / 0.5, 0), 1)) for share, up in line["beside"])}
    return line


class Head(short.Head):
    """A head with one of the LINES for the edge of its hair."""

    def ears(self, points, faces):
        return short.ears(points, faces, self.eyes, self.unit, alone=True)

    def over_eyes(self, up):
        """The height of a place that is so far over the eyes on a head of the usual proportions."""
        return self.eyes[2] + up * ((self.crown - self.eyes[2]) / USUAL.crown if up > 0 else (self.eyes[2] - self.ear_low) / USUAL.lobe)

    def marks(self):
        (x, y, z), u, skull = self.eyes, self.unit, self.skull
        way, ear, wide = self.ear_front - y, (self.ear_front + self.ear_back) / 2, [self.ear_top, self.ear_top + 0.3 * u]
        half = np.mean([skull.reach((x, ear, up), (1, 0, 0))[0] - x for up in wide]) / USUAL.half
        front = lambda aside, up: skull.reach((x + aside * half, skull.middle[1], self.over_eyes(up)), (0, -1, 0))
        side = lambda at, up: skull.reach((x, at, up), (1, 0, 0))
        back = lambda aside, up: skull.reach((x + aside * u, skull.middle[1], up), (0, 1, 0))
        line, top, low, deep = line_of(self.style["line"]), self.ear_top, self.ear_low, self.ear_back - self.ear_front
        # Behind the sideburn the bare skin goes up before the ear and over the front of it. From there the edge goes round the ear, close behind it to half its
        # height, and on to the nape in a flat bow that ends a finger's breadth lower than the lobes.
        if "free" in line:
            high = line["free"] * u
            over = [side(self.ear_front + 0.02 * deep, top + 0.62 * high), side(self.ear_front + 0.36 * deep, top + high), side(self.ear_front + 0.76 * deep, top + 0.74 * high), side(self.ear_back + 0.02 * u, top + 0.05 * u)]
        else:
            over = [side(self.ear_front + 0.52 * deep, top + line.get("arch", 0.18) * u), side(self.ear_back - 0.02 * u, top + line.get("arch", 0.18) / 3 * u), side(self.ear_back + 0.08 * u, top - 0.22 * u)]
        return np.array([*(front(*one) for one in line["over"]), *(side(y + share * way, self.over_eyes(up)) for share, up in line["beside"]), *over,
                         side(self.ear_back + 0.11 * u, (top + low) / 2), side(self.ear_back + 0.20 * u, low + 0.15 * u),
                         back(0.60, low - 0.01 * u), back(0.31, low - 0.10 * u), back(0, low - 0.12 * u)])


class Scalp:
    """The head of one person as the styles see it. `points`, `faces` (triangles) its skin in metres, `eyes` the point between the globes
    and how far apart they are, `brow` the height of the top of the eyebrows, `line` one of LINES. `body` what hair may not go through,
    skin and clothes, as (points, faces): the skin alone if it is not given. `arms` more of that, open sheets: the arms as they are held
    otherwise than in the scene."""

    def __init__(self, points, faces, eyes, brow, line="soft", body=None, arms=()):
        points, faces = np.asarray(points, float), np.asarray(faces)
        self.head = head = Head(points, faces, eyes, brow, {**short.CUT, "line": line})
        u, skull, x0 = head.unit, head.skull, head.eyes[0]
        ear = (head.ear_front + head.ear_back) / 2
        reach = lambda y, z, way: skull.reach((x0, y, z), way)
        self.half = np.mean([reach(ear, z, (1, 0, 0))[0] - x0 for z in (head.ear_top, head.ear_top + 0.3 * u)])
        front = reach(ear, head.brow + 0.4 * u, (0, -1, 0))[1]
        back = max(reach(ear, z, (0, 1, 0))[1] for z in np.linspace(head.ear_top - 0.5 * u, head.ear_top + 0.8 * u, 7))
        edge = head.over_eyes(EDGE)
        self.heights, self.depths, self.x0 = (head.ear_low, head.ear_top, edge, head.crown), (front, ear, back), x0
        # How many metres a centimetre of the common head is on this one.
        self.cm = float(np.mean([self.half / HALF, (back - front) / (DEPTHS[2] - DEPTHS[0]), (head.crown - head.ear_top) / (HEIGHTS[3] - HEIGHTS[1])]))
        self.middle = np.array([x0, np.interp(MIDDLE[1], DEPTHS, self.depths), np.interp(MIDDLE[2], HEIGHTS, self.heights)])
        # The skin of the head and the neck by ways from that middle. The shoulders lie in the same ways, farther out: not they.
        solid, facets = head.solid
        aside = np.linalg.norm(solid[:, :2] - self.middle[:2], axis=1)
        mine = (solid[:, 2] > head.ear_low) | (aside < 0.85 * self.half)
        self.skull = short.Skull(solid, facets, self.middle, head.ear | ~mine)
        places = self.skull.places()
        on_it = self.skull.at(places)
        # No hair below the nape: straight under the head, in the throat, nothing is known of the edge.
        low = self.common((on_it - self.middle) / self.cm)[..., 2] < 149.0
        self.far = head.within(skull.disc(on_it)) / self.cm
        self.far = np.where(low, np.minimum(self.far, -2.0), self.far)
        self.body, self.body_out = self.solid_points(*((points, faces) if body is None else body))
        self.arms = [self.solid_points(*one) for one in arms if len(one[1])]
        # As high as the shoulders are: what is farther aside than the head is broad.
        wide = np.abs(self.body[:, 0]) > 1.3 * self.half / self.cm
        lobe = (head.ear_low - self.middle[2]) / self.cm
        beside = self.body[wide & (self.body[:, 2] < lobe - 3), 2]
        self.shoulders = self.middle[2] + self.cm * (beside.max() if len(beside) else lobe - 14)

    def close_over_ear(self):
        """And the bare skin over the ear, which goes up there in a point: on heads whose ears are small and sit high it looked like the tip of an elf's."""
        if line_of(self.head.style["line"]).get("open"):
            return
        head, u = self.head, self.head.unit
        on_it = self.skull.at(self.skull.places())
        across, back, high = np.moveaxis(on_it, -1, 0)
        block = np.minimum(np.minimum(back - head.ear_front + 0.25 * u, head.ear_back + 0.10 * u - back), np.minimum(high - head.ear_top + 0.07 * u, head.ear_top + 0.60 * u - high)) / self.cm
        self.far = np.where((np.abs(across - self.x0) > 0.6 * self.half) & (block > 0), np.maximum(self.far, np.minimum(block * 3, 1.0)), self.far)

    def close_notch(self):
        """Hair that is grown lies over the bare notch between the sideburn and the ear: from here on that is hair as well, down to the point
        of the sideburn. (Where the sides are shaved one sees the notch.)"""
        if line_of(self.head.style["line"]).get("open"):
            return
        head, u = self.head, self.head.unit
        on_it = self.skull.at(self.skull.places())
        across, back, high = np.moveaxis(on_it, -1, 0)
        share, over = np.array(line_of(head.style["line"])["beside"]).T
        end = over.argmin()
        ahead = head.eyes[1] + (head.ear_front - head.eyes[1]) * np.interp(high, [head.over_eyes(up) for up in over[end::-1]], share[end::-1])
        # (Down to a point right before the ear: cut level there it was a square step.)
        point = (high - head.over_eyes(over[end]) - 1.5 * np.maximum(head.ear_front - 0.03 * u - back, 0)) / 1.8
        block = np.minimum(np.minimum(back - ahead, head.ear_front + 0.06 * u - back), point) / self.cm
        beside = (np.abs(across - self.x0) > 0.6 * self.half) & (high < head.ear_top + 0.25 * u)
        self.far = np.where(beside, np.maximum(self.far, np.maximum(block, -2.0)), self.far)

    def solid_points(self, points, faces):
        """What hair may not go through, as a point about every centimetre of the surface, and the way out there: points of the mesh alone
        would leave a back of a few large faces open."""
        here, faces = (np.asarray(points, float) - self.middle) / self.cm, np.asarray(faces)
        faces = faces[((np.abs(here[:, 0]) < 28) & (here[:, 2] > -42))[faces].all(axis=1)]
        out, corners = outwards(here, faces), here[faces]
        parts = np.ceil(np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).max(axis=1) / 1.2).astype(int).clip(1, 24)
        found, ways = [], []
        for count in np.unique(parts):
            i, j = np.array([(i, j) for i in range(count + 1) for j in range(count + 1 - i)]).T
            share, mine = np.stack([count - i - j, i, j], axis=1) / count, faces[parts == count]
            found.append(np.einsum("pk,tkx->tpx", share, here[mine]).reshape(-1, 3))
            ways.append(np.einsum("pk,tkx->tpx", share, out[mine]).reshape(-1, 3))
        found, ways = np.concatenate(found), np.concatenate(ways)
        pick = np.unique(np.round(found / 0.9).astype(int), axis=0, return_index=True)[1]
        pick = pick[np.linalg.norm(ways[pick], axis=1) > 0.2]
        return found[pick], unit(ways[pick])

    # ---- this head and the common one

    def common(self, places):
        """Where places of this head (... x 3, centimetres from its middle) are on the common one."""
        own = self.middle + np.asarray(places, float) * self.cm
        def by(values, mine, theirs):
            return np.interp(values, mine, theirs) + (np.minimum(values - mine[0], 0) + np.maximum(values - mine[-1], 0)) / self.cm
        return np.stack([(own[..., 0] - self.x0) / self.half * HALF, by(own[..., 1], self.depths, DEPTHS), by(own[..., 2], self.heights, HEIGHTS)], axis=-1)

    def own(self, places):
        """Where places of the common head (... x 3) are on this one, in centimetres from its middle."""
        places = np.asarray(places, float)
        def by(values, theirs, mine):
            return np.interp(values, theirs, mine) + (np.minimum(values - theirs[0], 0) + np.maximum(values - theirs[-1], 0)) * self.cm
        own = np.stack([self.x0 + places[..., 0] / HALF * self.half, by(places[..., 1], DEPTHS, self.depths), by(places[..., 2], HEIGHTS, self.heights)], axis=-1)
        return (own - self.middle) / self.cm

    # ---- the skin

    def skin(self, ways):
        """How far the skin is from the middle along ways (... x 3), and how deep in the hair it lies there: centimetres from the edge of
        the hair, less than none outside of it."""
        spots = self.skull.disc(self.middle + ways)
        return self.skull.radius(spots) / self.cm, self.skull.read(self.far, spots)

    def out(self, ways):
        """The way out of the skin where those ways meet it."""
        return self.skull.normal(self.skull.disc(self.middle + ways))

    def depth(self, places):
        """How far places of the scene (n x 3, metres) lie within the edge of the hair, over the skin, in centimetres of the common head:
        less than none outside of it. The ears, and whatever stands off the head, are outside: -1."""
        here = (np.asarray(places, float) - self.middle) / self.cm
        far = np.maximum(np.linalg.norm(here, axis=1), 1e-9)
        skin, depth = self.skin(here / far[:, None])
        on_it = (np.abs(far - skin) < 0.55) & (self.far_down(places) | (depth > 0))
        return np.where(on_it, depth, np.minimum(depth, -1.0))

    def far_down(self, places):
        """Which places are of the head and not of the shoulders, that lie in the same ways."""
        return np.asarray(places, float)[:, 2] > self.head.ear_low - 1.2 * self.head.unit

    def on_common(self, places):
        """Where places of the scene (n x 3, metres) are on the common head: the numbers a fade counts by."""
        return self.common((np.asarray(places, float) - self.middle) / self.cm)

    def hangs(self, points):
        """What carries hair that hangs free, at points of the scene (n x 3, metres): the head, the neck and what lies under it (n x 3 shares,
        together one). All of it is the head's down to the lobes of the ears, and all the body's from the shoulders down."""
        free = ramp(self.shoulders, self.head.ear_low, points[:, 2])
        return np.stack([free ** 2, 2 * free * (1 - free), (1 - free) ** 2], axis=1)

    def _at(self, spots):
        """What a style asks of places on the disc of the skull: points, ways out, depth in the hair, places on the common head."""
        points = (self.skull.at(spots) - self.middle) / self.cm
        return SimpleNamespace(points=points, out=self.skull.normal(spots), depth=self.skull.read(self.far, spots), common=self.common(points))

    def sample(self, most, apart, least=0.0, seed=1, keep=None):
        """Places on the scalp more than `least` within the edge of the hair and `apart` from each other, where `keep` says of them that
        hair is wanted: as many as there is room for, `most` at the most."""
        random = np.random.default_rng(seed)
        spots, luck = random.uniform(-2.5, 2.5, (26000, 2)), random.uniform(size=26000)
        spots = spots[luck < np.sinc(np.minimum(np.linalg.norm(spots, axis=1), 2.7) / np.pi)]
        spots = spots[self.skull.read(self.far, spots) > least]
        found = self._at(spots)
        return self.only(found, keep(found) if keep else np.ones(len(spots), bool), apart, most)

    def edge(self, apart, deep=0.35, keep=None):
        """A neat row of places `apart` from each other, `deep` within the edge of the hair, from the middle of the forehead round."""
        line, inward = self.head.line, self.head.inward
        flat = line + inward * 0.01
        step = np.linalg.norm(self.head.skull.at(flat) - self.head.skull.at(line), axis=1)
        spots = self.skull.disc(self.head.skull.at(line + inward * (0.01 * deep * self.cm / np.maximum(step, 1e-9))[:, None]))
        found = self._at(spots)
        return self.only(found, keep(found) if keep else np.ones(len(spots), bool), apart, None)

    @staticmethod
    def only(found, chosen, apart=0.0, most=None):
        """Those of the places that are `chosen`, no two nearer to each other than `apart`."""
        number = np.flatnonzero(chosen)
        number = number[thinned(found.points[number], apart, most)] if apart else number
        return SimpleNamespace(**{name: value[number] for name, value in vars(found).items()})

    @staticmethod
    def both(*several):
        """Several of those as one."""
        return SimpleNamespace(**{name: np.concatenate([vars(one)[name] for one in several]) for name in vars(several[0])})

    # ---- the ways of strands

    def off(self, places, room):
        """Those places (n x 3), none nearer to the body than `room` (n), nor to the arms."""
        for sheet, (body, ways) in enumerate([(self.body, self.body_out), *self.arms]):
            number, gap = nearest(body, places, 3)
            share = 1 / np.maximum(gap, 1e-3)
            share = share / share.sum(axis=1, keepdims=True)
            out, skin = unit((ways[number] * share[..., None]).sum(axis=1)), (body[number] * share[..., None]).sum(axis=1)
            over = ((places - skin) * out).sum(axis=1)
            near = gap[:, 0] < 6
            if sheet:   # Beside the edge of an open sheet nothing is within it.
                near &= np.linalg.norm(places - skin - over[:, None] * out, axis=1) < 1.5
            places = places + out * (np.clip(room - over, 0, 2.5) * near)[:, None]
        return places

    def combed(self, roots, way, parting=0.0):
        """Which way hair is combed at its roots: "middle", to both sides of a parting so far to the left of the middle; "back"; or not at
        all ("")."""
        x, y = roots.common[:, 0] - parting, roots.common[:, 1]
        if way == "middle":
            behind = ramp(-6, 6, y)
            flow = np.stack([np.tanh(x / 1.2) * (1 - 0.90 * behind), 0.30 + 0.70 * behind, np.full(len(x), -0.25)], axis=1)
        elif way == "back":
            flow = np.stack([0.25 * np.tanh(x / 4), np.ones(len(x)), np.full(len(x), -0.15)], axis=1)
        else:
            return np.zeros_like(roots.points)
        return unit(flow - roots.out * (flow * roots.out).sum(axis=1, keepdims=True))

    def fall(self, start, out, long, steps, rise=0.6, weight=0.10, flow=None, push=0.5, fade=0.25, room=0.6, gate=(4.6, 2.2), back=0.35, face=True, within=None):
        """The ways of strands (n x steps x 3) from their roots, each so `long`. They leave the skin along its way out (`rise`) and the way
        they are combed (`push`, which wears off by `fade`). Over the forehead they follow the head to the side; past the temples (`gate`:
        how far aside that begins, and over how much) their `weight` takes them down. They keep `room` from the body, and leave the eyes
        and the cheeks free (`face`). `within`: so far aside at the most they come down, and go behind the shoulder rather than off it."""
        count = len(start)
        full = lambda value: np.broadcast_to(np.asarray(value, float), (count,))
        step, rise, push, room = full(long) / (steps - 1), full(rise)[:, None], full(push), full(room)
        flow = np.zeros_like(start) if flow is None else flow
        side = np.sign(flow[:, 0] + 1e-6 * start[:, 0] + 1e-12)
        way = unit(out * rise + flow * push[:, None] + 1e-3 * UP)
        place, found = start.copy(), [start.copy()]
        for i in range(1, steps):
            here = self.common(place) - MIDDLE
            free = np.clip(np.maximum((np.abs(here[:, 0]) - gate[0]) / gate[1], (here[:, 1] + 1.2) / 3.0), 0, 1)
            skin = self.body_out[nearest(self.body, place)[0][:, 0]]
            along = np.stack([side, np.full(count, back), np.zeros(count)], axis=1)
            along = unit(along - skin * (along * skin).sum(axis=1, keepdims=True))
            pull = (1 - np.exp(-step * weight * (1 + 0.6 * i / steps))) * free
            led = (1 - free) * 0.75
            way = unit(way * ((1 - pull) * (1 - led))[:, None] - UP * pull[:, None] + along * led[:, None] + flow * (0.30 * push * np.exp(-i * step * fade) * free)[:, None])
            there = place + way * step[:, None]
            if within is not None:
                x, _, z = self.common(there).T
                low = ramp(153.0, 147.0, z)
                over = np.maximum(np.abs(x) - within, 0) * low
                there[:, 0] -= 0.8 * np.sign(x) * over
                there[:, 1] += (0.40 * low * (over > 0) + 0.12 * low) * step
            for _ in range(2):
                there = self.off(there, np.minimum(room, 0.15 + 0.55 * i * step))
            if face:
                x, y, z = (self.common(there) - MIDDLE).T
                least = 6.3 + 0.35 * np.clip(y + 6, -2, 6)
                before = (y < -1.8) & (z < 5.2) & (z > -13) & (np.abs(x) < least)
                there[:, 0] += np.where(before, (least - np.abs(x)) * 0.6 * side, 0)
            way = unit(there - place)
            place = place + way * step[:, None]
            found.append(place)
        return np.stack(found, axis=1)


# ---- nets of ways all round

@lru_cache(None)
def ball(parts):
    """Ways evenly all round (n x 3), and the triangles between them, which look outwards: an icosahedron, each edge in so many `parts`."""
    golden = (1 + 5 ** 0.5) / 2
    corners = np.array([np.roll((0, one, other * golden), turn) for turn in range(3) for one in (1, -1) for other in (1, -1)])
    near = np.linalg.norm(corners[:, None] - corners[None], axis=2) < 2.1
    sides = [three for three in combinations(range(12), 3) if near[three[0], three[1]] and near[three[1], three[2]] and near[three[0], three[2]]]
    sides = np.array([three if np.linalg.det(corners[list(three)]) > 0 else three[::-1] for three in sides])
    i, j = np.array([(i, j) for i in range(parts + 1) for j in range(parts + 1 - i)]).T
    share = np.stack([parts - i - j, i, j], axis=1) / parts
    place = {(a, b): number for number, (a, b) in enumerate(zip(i.tolist(), j.tolist()))}
    small = [(place[a, b], place[a + 1, b], place[a, b + 1]) for a, b in place if a + b < parts]
    small += [(place[a + 1, b], place[a + 1, b + 1], place[a, b + 1]) for a, b in place if a + b < parts - 1]
    ways = unit(np.einsum("pk,skx->spx", share, corners[sides]).reshape(-1, 3))
    faces = (np.array(small)[None] + (np.arange(20) * len(share))[:, None, None]).reshape(-1, 3)
    _, first, same = np.unique(np.round(ways, 6), axis=0, return_index=True, return_inverse=True)
    return ways[first], same.ravel()[faces]


@lru_cache(None)
def beside(parts):
    """The edges of that net, both ways (n x 2), and how many begin at each of its points."""
    faces = ball(parts)[1]
    edges = np.unique(np.sort(np.concatenate([faces[:, (0, 1)], faces[:, (1, 2)], faces[:, (2, 0)]]), axis=1), axis=0)
    edges = np.concatenate([edges, edges[:, ::-1]])
    return edges, np.bincount(edges[:, 0])


def evened(values, parts):
    """The mean of what lies round each point of the net."""
    edges, count = beside(parts)
    return np.bincount(edges[:, 0], values[edges[:, 1]], len(count)) / count


def outermost(ways, start, balls, sizes):
    """How far out ways from `start` last meet one of the balls (middles, radii), less than none where they meet no one; and which."""
    far, which = np.full(len(ways), -1.0), np.zeros(len(ways), int)
    away = np.asarray(balls - start, np.float32)
    rest = np.asarray(sizes ** 2 - (away ** 2).sum(axis=1), np.float32)
    for first in range(0, len(ways), 1024):
        along = np.asarray(ways[first:first + 1024], np.float32) @ away.T
        inside = along ** 2 + rest
        met = np.where(inside > 0, along + np.sqrt(np.maximum(inside, 0)), -1)
        which[first:first + 1024] = met.argmax(axis=1)
        far[first:first + 1024] = met.max(axis=1)
    return far, which


# ---- the mesh and its picture

def light(colour):
    """The light of a colour (sRGB, 0..255)."""
    colour = np.asarray(colour, float) / 255
    return np.where(colour <= 0.04045, colour / 12.92, ((colour + 0.055) / 1.055) ** 2.4)


def dyed(colour, sheen=1.0):
    """The light of hair of a colour (sRGB, 0..255), as the owner's studio shows it: dark hair under a thin sheen without any colour, which
    is what makes it look black and not brown. With less `sheen` it stays as warm as its colour is."""
    value = light(colour)
    much = value @ (0.2126, 0.7152, 0.0722)
    return value * (1 - sheen + sheen * max(1 - 1.7 * np.exp(-much / 0.015), 0.35)) + 0.013 * sheen * np.exp(-much / 0.048)


def deepened(bright):
    """How light the places of hair are against its colour (1), with more between dark and light than the numbers of a style say: in the
    owner's pictures the hollows are nearly black and the backs of the curls shine."""
    return 1.03 * np.maximum(bright, 0.02) ** 1.25


def shown(value):
    """The colour (sRGB, 0..1) of light."""
    value = np.clip(value, 0, 1)
    return np.where(value <= 0.0031308, value * 12.92, 1.055 * value ** (1 / 2.4) - 0.055)


def grain(random, shape, *reach):
    """Even noise, blurred over so many dots down and across, that goes on round the edges: mean 0, spread 1."""
    down, across = (np.fft.fftfreq(size) for size in shape)
    soft = np.exp(-2 * np.pi ** 2 * ((reach[0] * down[:, None]) ** 2 + (reach[1] * across[None]) ** 2))
    noise = np.fft.ifft2(np.fft.fft2(random.standard_normal(shape)) * soft).real
    return noise / noise.std()


# The hair that has turned grey, whatever colour the rest has.
GREY = (176, 172, 168)


def ink(look, word, first=None):
    """The light of an ink of the picture (`Sheet.inks`), by the word it is called: "colour", "tip" (without one of its own the `first` ink of the same field), "grey"; with something
    beside it ("colour", 0.9), so much as dark; ("streak_colours", which, 0 or 1), at the root or at the tip; ("beads", which) and ("tie", what it is if nobody says it), which are
    no hair; and "red", "green" and "blue" for what is painted in colours of its own, as a cloth is."""
    name, *more = word if isinstance(word, tuple) else (word,)
    if name in ("red", "green", "blue"):
        return np.eye(3)[("red", "green", "blue").index(name)]
    if name == "grey":
        return dyed(GREY)
    if name == "tip":
        return first if look.get("tip") is None else dyed(look["tip"], look.get("sheen", 1.0))
    if name == "streak_colours":
        return dyed(look[name][more[0] % len(look[name])][more[1]])
    if name == "beads":
        return light(look[name][more[0] % len(look[name])])
    if name == "colour":
        return dyed(np.asarray(look[name], float) * (more[0] if more else 1), look.get("sheen", 1.0))
    return light(look.get(name) or more[0])


def fields(size):
    """The parts of a picture so large, each with inks of its own: four strips, the round map and the three plain ones."""
    strip, at, low = size // 16, size // 4, size * 3 // 4
    return {**{number: np.s_[:, number * strip:(number + 1) * strip] for number in range(4)}, "round": np.s_[:low, at:],
            **{f"plain {number}": np.s_[low:, at * (number + 1):at * (number + 2)] for number in range(3)}}


def coloured(shares, inks, look):
    """The picture (sRGB, 0..1, rows from the top) in the colours of a look: at each dot the sum of the inks of its field, as much of each as was painted there."""
    picture = np.zeros_like(shares)
    for field, place in fields(len(shares)).items():
        first = ink(look, inks[field][0])
        picture[place] = shares[place] @ np.stack([ink(look, word, first) if word else 0 * first for word in inks[field]]).astype(shares.dtype)
    return shown(picture)


class Sheet:
    """A head of hair in the making: its mesh, and the one picture all of it wears. In that at the left four upright strips of strands, the
    roots up; beside them a round map of the head for what is one surface on it; under that three plain fields.

    What is painted is no colour yet but how much of each of the three inks of its field a dot has (`shares`); which these are tell the `inks`,
    by words of the look. So the same hair in other colours is only another sum (`coloured`). `look`: a dict, or nothing but a colour."""
    SIZE, STRIP, ROUND, WIDEST = 1024, 64, 768, np.radians(156.0)

    def __init__(self, look, seed=3):
        self.look = look = look if isinstance(look, dict) else {"colour": look}
        self.points, self.faces, self.uv, self.count = [], [], [], 0
        self.random = np.random.default_rng(seed)
        self.SIZE = look.get("map", self.SIZE)
        self.STRIP, self.ROUND = self.SIZE // 16, self.SIZE * 3 // 4
        self.shares = np.zeros((self.SIZE, self.SIZE, 3), np.float32)
        self.shares[..., 0] = 1
        self.inks = dict.fromkeys(fields(self.SIZE), ("colour", "tip", None))

    def add(self, points, faces, uv):
        self.points.append(points)
        self.faces.append(np.asarray(faces) + self.count)
        self.uv.append(np.broadcast_to(uv, (len(points), 2)))
        self.count += len(points)

    def triangles(self):
        return sum(len(faces) for faces in self.faces)

    def plain(self, number, word):
        """Gives one of the three plain fields an ink: its place on the map."""
        self.inks[f"plain {number}"] = word, None, None
        return np.array([(256 * (number + 1) + 128) / 1024, 1 - (768 + 128) / 1024])

    def round(self, ways, part=(0, 0, 1)):
        """The places of ways on the round map, or on a `part` of it (left, top, size: shares of it), as shares of the picture."""
        fall = np.arccos(np.clip(ways[..., 2], -1, 1))
        far = np.clip(np.sin(fall / 2) / np.sin(self.WIDEST / 2), 0, 0.995)
        turn = np.arctan2(ways[..., 1], ways[..., 0])
        x, y = 0.5 + 0.5 * far * np.cos(turn), 0.5 - 0.5 * far * np.sin(turn)
        return np.stack([0.25 + 0.75 * (part[0] + part[2] * x), 1 - 0.75 * (part[1] + part[2] * y)], axis=-1)

    def spread(self, uv, faces, values):
        """What the points of a mesh have (n x m), at each dot of the picture its triangles cover: (rows, columns, numbers of the triangles,
        values). None of them larger than some dots."""
        x, y = uv[:, 0] * self.SIZE - 0.5, (1 - uv[:, 1]) * self.SIZE - 0.5
        a, b, c = (np.stack([x[faces[:, k]], y[faces[:, k]]], axis=1) for k in range(3))
        low = np.floor(np.minimum(np.minimum(a, b), c)).astype(int)
        size = np.ceil(np.maximum(np.maximum(a, b), c)).astype(int) - low + 1
        turn = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        rows, columns, which, shares = [], [], [], []
        for wide in np.unique(np.minimum(size.max(axis=1), 160)):
            some = np.flatnonzero((np.minimum(size.max(axis=1), 160) == wide) & (np.abs(turn) > 1e-9))
            for start in range(0, len(some), max(1, 400000 // wide ** 2)):
                pick = some[start:start + max(1, 400000 // wide ** 2)]
                step = np.arange(wide)
                px, py = (low[pick, 0, None, None] + step[None, None]), (low[pick, 1, None, None] + step[None, :, None])
                dx, dy = px - a[pick, 0, None, None], py - a[pick, 1, None, None]
                second = (dx * (c[pick, 1] - a[pick, 1])[:, None, None] - dy * (c[pick, 0] - a[pick, 0])[:, None, None]) / turn[pick, None, None]
                third = (dy * (b[pick, 0] - a[pick, 0])[:, None, None] - dx * (b[pick, 1] - a[pick, 1])[:, None, None]) / turn[pick, None, None]
                inside = (second > -0.02) & (third > -0.02) & (second + third < 1.02)
                one, row, column = np.nonzero(inside)
                rows.append(low[pick[one], 1] + row), columns.append(low[pick[one], 0] + column), which.append(pick[one])
                shares.append(np.stack([1 - second[inside] - third[inside], second[inside], third[inside]], axis=1))
        rows, columns, which, shares = (np.concatenate(part) for part in (rows, columns, which, shares))
        good = (rows >= 0) & (rows < self.SIZE) & (columns >= 0) & (columns < self.SIZE)
        rows, columns, which, shares = rows[good], columns[good], which[good], shares[good]
        return rows, columns, which, np.einsum("nk,nkm->nm", shares, values[faces[which]])

    def paint(self, rows, columns, shares, around=3):
        """Dots of the picture, and some more round them, so that no edge of the mesh shows what lies beside. `shares`: of the first ink, the second and so on (n each)."""
        self.shares[rows, columns] = 0
        for number, share in enumerate(shares):
            self.shares[rows, columns, number] = share
        has = np.zeros((self.SIZE, self.SIZE), bool)
        has[rows, columns] = True
        for _ in range(around):
            for step, axis in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
                new = np.roll(has, step, axis) & ~has
                self.shares[new] = np.roll(self.shares, step, axis)[new]
                has |= new

    def strands(self, kind, times=26, streaks=None):
        """Paints the four strips: "braid", so many `times` over the length, "lock" (matted, for dreads) or "curl". From the roots to the
        tips each goes from the colour of the hair to that of its tips; the last two are for light locks, if there are `streaks`: their
        colours at the root and at the tip."""
        # (On a smaller map they are the same strands, seen from farther away.)
        high, wide, random, less, begin = Sheet.SIZE, Sheet.STRIP, self.random, Sheet.SIZE // self.SIZE, self.look.get("tip_from", 0.25)
        y, x = np.meshgrid((np.arange(high) + 0.5) / high, (np.arange(wide) + 0.5) / wide, indexing="ij")
        for strip in range(4):
            streak = bool(streaks) and strip > 1
            self.inks[strip] = *((("streak_colours", strip, end) for end in (0, 1)) if streak else ("colour", "tip")), None
            much = ramp(*self.look.get("streak_from", (0.04, 0.52)), y) if streak else ramp(begin, begin + 0.70, y)
            if kind == "braid":
                # Two rows of strands side by side, laid slanting over each other.
                half = 2 * x % 1
                aside = np.abs(2 * half - 1)
                bright = 0.16 + 1.5 * np.sin(np.pi * ((y * times + 0.9 * aside) % 1)) ** 0.8
                bright *= (0.80 + 0.35 * np.sin(np.pi * half)) * (1 + 0.10 * np.sin(2 * np.pi * (7 * y * times + 9 * aside)))
            elif kind == "lock":
                bright = 0.80 + 0.20 * grain(random, (high, wide), 5, 1.2) + 0.18 * grain(random, (high, wide), 16, 6)
            else:
                along = np.fft.ifft(np.fft.fft(random.standard_normal(wide)) * np.exp(-2 * (np.pi * np.fft.fftfreq(wide)) ** 2)).real
                # (`soft`: broad smooth locks have fewer grooves than strands, and these are less deep.)
                soft = self.look.get("soft", 1.0)
                if soft < 1:
                    along = np.fft.ifft(np.fft.fft(along) * np.exp(-2 * (np.pi * 2.6 * np.fft.fftfreq(wide)) ** 2)).real
                bright = 0.92 + (1 - soft) * 0.10 + soft * (0.24 * along / along.std() + 0.15 * grain(random, (high, wide), 40, 0.8 if soft == 1 else 1.8))
                bright = bright * (1 + 0.30 * np.exp(-((y - 0.30) / 0.10) ** 2) + 0.12 * np.exp(-((y - 0.68) / 0.09) ** 2))
            if kind != "braid":
                bright = deepened(bright)
            painted = np.stack([1 - much, much, 0 * much], axis=-1) * np.clip(bright, 0.12, 2.2)[..., None]
            self.shares[:, strip * self.STRIP:(strip + 1) * self.STRIP] = painted.reshape(self.SIZE, less, self.STRIP, less, 3).mean(axis=(1, 3))

    def made(self, scalp, paint=True):
        """The hair in metres on the head of the scene: `points`, `faces` (triangles), `uv` (one row a corner), `triangles` how many, `shares` and `inks` as
        `coloured` takes them, and `picture` (sRGB 0..1, rows from the bottom; None if nobody wants to `paint` it now)."""
        points, faces, uv = np.concatenate(self.points), np.concatenate(self.faces), np.concatenate(self.uv)
        # The seam of a tube is one line of points on the character, whatever it is on the map: two would show as a crease.
        _, first, same = np.unique(np.round(points, 5), axis=0, return_index=True, return_inverse=True)
        return SimpleNamespace(points=scalp.middle + points[first] * scalp.cm, faces=same.ravel()[faces], uv=uv[faces].reshape(-1, 2), triangles=len(faces), shares=self.shares, inks=self.inks,
                               picture=coloured(self.shares, self.inks, self.look)[::-1] if paint else None)


# ---- what the styles are made of

def cloud(sheet, start, balls, sizes, parts=28, scalp=None, round_off=1, sunk=0.6, part=(0, 0, 1), swirl=1.0, colour=None, tips=None, shadow=None, lines=None, deep=1.0, whole=False, cover=None, fine=False):
    """One surface over many balls, seen from `start`: curly hair near the head. With `scalp` it lies on the head and ends under the skin.
    `swirl` how much of a curl is painted on each ball, `tips` says of places how much of the colour of the tips they have, `shadow` how
    light they are, `lines` the same for strands; `deep` how dark it is between the balls; `colour` how much of the colour of the hair it has, if not all.
    `fine`: thin lines of strands along each curl in the place of one broad spiral.
    `cover` how thick it lies on the scalp at places of it (n x 3, and how deep they are in the hair) where there is no ball: so that no skin shows."""
    ways, faces = ball(parts)
    far, which = outermost(ways, start, balls, sizes)
    met = far > 0
    if scalp is not None:
        skin, depth = scalp.skin(ways)
        under = skin - sunk
        met &= (far > under + 0.75 * sunk) & (ways[:, 2] > STEEP)
        if cover:
            thick = np.where(ways[:, 2] > STEEP, cover(ways * skin[:, None], depth), 0)
            far, met = np.where(thick > 0, np.maximum(np.where(met, far, 0), skin + thick), far), met | (thick > 0)
        far = np.where(met, np.maximum(far, under), under)
    else:
        far = np.where(met, far, 0)
    for _ in range(round_off):
        far = np.where(met, 0.55 * far + 0.45 * evened(far, parts), far)
    # Between two balls it is darker than on them.
    mean = far
    for _ in range(7):
        mean = 0.4 * mean + 0.6 * evened(mean, parts)
    hollow = (far - mean) / (2 * np.abs(far - mean)[met].mean() + 1e-6)
    places = start + ways * far[:, None]
    bright = np.clip(0.98 + 0.60 * np.clip(hollow, -1.5, 1.7) * deep, 0.18, 2.3)
    if shadow is not None:
        bright = bright * shadow(places)
    kept = faces if whole else faces[met[faces].any(axis=1)]
    used, number = np.unique(kept, return_inverse=True)
    uv = sheet.round(ways, part)
    sheet.add(places[used], number.reshape(-1, 3), uv[used])

    much = np.zeros(len(ways)) if tips is None else np.clip(tips(places), 0, 1)
    # (The faces at the foot of a whole ball lie across all of the map, and would wipe out what is painted there.)
    kept = kept[np.ptp(uv[kept], axis=1).max(axis=1) < 0.05]
    rows, columns, face, values = sheet.spread(uv, kept, np.column_stack([places, bright, much]))
    spots, bright, much = values[:, :3], values[:, 3], values[:, 4, None]
    if swirl:
        # The ball a dot is on: one of the three its corners are on.
        three = which[kept[face]]
        gap = np.linalg.norm(spots[:, None] - balls[three], axis=2)
        one = three[np.arange(len(three)), gap.argmin(axis=1)]
        away, out = spots - balls[one], unit(balls[one] - start)
        right = unit(cross(out, np.array([[0.31, 0.95, 0.05]])))
        turn = np.arctan2((away * cross(out, right)).sum(axis=1), (away * right).sum(axis=1))
        far = np.clip(gap.min(axis=1) / sizes[one], 0, 1.4)
        curl = 0.5 + 0.5 * np.sin(turn * np.where(one % 2, 1, -1) + 8.5 * far + 1.7 * one)
        if fine:
            curl = 0.5 + 0.30 * np.sin(turn * np.where(one % 2, 1, -1) + 5.0 * far + 1.7 * one) + 0.20 * np.sin(2 * turn * np.where(one % 2, 1, -1) + 21.0 * far + 2.9 * one)
        bright = bright * (1 - 0.28 * swirl + 0.62 * swirl * curl * (1 - 0.35 * far))
    if lines is not None:
        bright = bright * lines(spots)
    sheet.inks["round"] = ("colour", colour) if colour else "colour", "tip", None
    bright = np.clip(deepened(bright) * (1 + 0.05 * grain(sheet.random, (256, 256), 1.1, 1.1)[rows % 256, columns % 256]), 0.10, 2.6)
    sheet.paint(rows, columns, ((1 - much[:, 0]) * bright, much[:, 0] * bright))


def shell(sheet, scalp, height, parts=26, part=(0, 0, 1), lines=None, bright=1.0, least=0.05, tips=None):
    """Hair combed close to the head: a surface over the scalp, `height` (of the ways and the places of the skin there) over it, down into the skin at its edge.
    `lines` how light its places are, `bright` the same for its points, `tips` how much of the colour of the tips places have."""
    ways, faces = ball(parts)
    far, depth = scalp.skin(ways)
    met = (depth > least) & (ways[:, 2] > STEEP)
    over = height(ways, ways * far[:, None], depth)
    far = np.where(met, far + over, far - 0.45)
    places = ways * far[:, None]
    kept = faces[met[faces].any(axis=1)]
    used, number = np.unique(kept, return_inverse=True)
    uv = sheet.round(ways, part)
    sheet.add(places[used], number.reshape(-1, 3), uv[used])
    much = np.zeros(len(ways)) if tips is None else np.clip(tips(places), 0, 1)
    rows, columns, _, values = sheet.spread(uv, kept, np.column_stack([places, np.broadcast_to(bright, len(ways)), much]))
    value = values[:, 3] * (1 if lines is None else lines(values[:, :3]))
    value = np.clip(deepened(value) * (1 + 0.05 * grain(sheet.random, (256, 256), 1.1, 1.1)[rows % 256, columns % 256]), 0.10, 2.6)
    sheet.paint(rows, columns, ((1 - values[:, 4]) * value, values[:, 4] * value))
    return far


def frames(ways, first):
    """Along ways (n x steps x 3) two ways across, square to them and to each other, that turn no more than they have to: the first as
    near to `first` (n x 3) as it can be. (along, across, other), each n x steps x 3."""
    along = unit(np.gradient(ways, axis=1))
    across = np.empty_like(ways)
    way = first
    for i in range(ways.shape[1]):
        way = unit(way - along[:, i] * (way * along[:, i]).sum(axis=1, keepdims=True))
        across[:, i] = way
    return along, across, cross(along, across)


def tubes(sheet, ways, wide, high, first, sides=5, strip=0, down=None, flat=False, kept=None):
    """A closed tube along each of the ways (n x steps x 3), half as wide and half as high as that (n x steps). `strip` (n) which strip of
    strands each wears, `down` (n x steps) how far down the strip it goes: from top to bottom if not given. A `flat` one has one side
    for all that lies under it, and the others for the round of its outside. `first` is a way across at the start of each, or (n x steps x
    3) where their outside looks all along. `kept` moves its points in the end, out of what they must not touch."""
    count, steps = ways.shape[:2]
    if first.ndim == 3:
        along = unit(np.gradient(ways, axis=1))
        across = unit(cross(first, along))
        other = cross(along, across)
    else:
        _, across, other = frames(ways, first)
    turn, over = 2 * np.pi * np.arange(sides + 1) / sides, np.arange(sides + 1) / sides
    if flat:
        turn, over = (np.append(row, 0) for row in (np.pi * np.arange(sides) / (sides - 1), np.arange(sides) / (sides - 1)))
    # The first and the last ring are drawn to a point: one never looks into a tube.
    wide, high = (np.broadcast_to(size, (count, steps)).copy() for size in (wide, high))
    for size in (wide, high):
        size[:, 0] = 0
        size[:, -1] = 0
    ring = (np.cos(turn) * wide[..., None])[..., None] * across[:, :, None] + (np.sin(turn) * high[..., None])[..., None] * other[:, :, None]
    down = np.linspace(0, 1, steps)[None] if down is None else down
    uv = np.empty((count, steps, sides + 1, 2))
    uv[..., 0] = (np.broadcast_to(strip, count)[:, None, None] * Sheet.STRIP + 2 + 60 * over) / Sheet.SIZE
    uv[..., 1] = 1 - np.clip(down, 0.002, 0.998)[..., None]
    corner = (np.arange(count)[:, None, None] * steps + np.arange(steps - 1)[:, None]) * (sides + 1) + np.arange(sides)
    first, last = corner[:, 0].ravel(), corner[:, -1].ravel()
    middle, more = corner[:, 1:-1].ravel(), sides + 1
    faces = [np.stack([first, first + more + 1, first + more], axis=1), np.stack([last, last + 1, last + more], axis=1)]
    faces += [np.stack([middle, middle + 1, middle + more + 1], axis=1), np.stack([middle, middle + more + 1, middle + more], axis=1)]
    points = (ways[:, :, None] + ring).reshape(-1, 3)
    sheet.add(points if kept is None else kept(points), np.concatenate(faces), uv.reshape(-1, 2))


def ring(sheet, middle, axis, radius, thick, uv, around=20, sides=7, wave=0.0):
    """A ring round an axis (a band, a bead): `radius` to the middle of its body, `thick` half the breadth of that; `wave` for folds."""
    axis = unit(np.asarray(axis, float))
    right = unit(np.cross(axis, (0.3, 0.8, 0.5)))
    ahead = np.cross(axis, right)
    turn, tilt = np.meshgrid(2 * np.pi * np.arange(around) / around, 2 * np.pi * np.arange(sides) / sides, indexing="ij")
    body = thick * (1 + wave * np.sin(turn * around / 2))
    away = np.cos(turn)[..., None] * right + np.sin(turn)[..., None] * ahead
    points = middle + away * (radius + body * np.cos(tilt))[..., None] + axis * (body * np.sin(tilt))[..., None]
    a, b = np.meshgrid(np.arange(around), np.arange(sides), indexing="ij")
    here, there = a * sides + b, (a + 1) % around * sides + b
    here_up, there_up = a * sides + (b + 1) % sides, (a + 1) % around * sides + (b + 1) % sides
    faces = np.concatenate([np.stack([here, there, there_up], axis=-1).reshape(-1, 3), np.stack([here, there_up, here_up], axis=-1).reshape(-1, 3)])
    sheet.add(points.reshape(-1, 3), faces, uv)


# ---- for the skin

def painted(scalp, places, fade=None, strength=None):
    """How much of the colour of the hair the skin has at places of the scene (n x 3, metres), 0..1: what makes short hair look grown and
    not worn. A `fade` (from, to) shaves the sides: none at the first height and all of it at the second, which count from 153.3 on the
    common head, and from 149.8 at the nape. None: all of it up to the edge of the hair. The ears stay bare. Where it is shaved the skin shines through a little everywhere,
    and it thins out in grains as stubble does, not as a shadow."""
    import toon_whiskers

    strength = (0.955 if fade is None else 0.88) if strength is None else strength
    share = strength * ramp(0, 0.16, scalp.depth(places))
    if fade is not None:
        _, y, z = scalp.on_common(places).T
        low = 153.3 - 3.5 * ramp(4, 9, y)
        grown = ramp(low + fade[0], low + fade[1], z)
        fine = toon_whiskers.grain((np.asarray(places, float) - scalp.head.eyes) / scalp.head.unit, 0.009, 0.015) - 0.5
        share = share * np.clip(grown + fine * (0.08 + 1.4 * grown * (1 - grown)), 0, 1)
    return share
