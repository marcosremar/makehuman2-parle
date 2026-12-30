"""
    License information: data/licenses/makehuman_license.txt

    Hair gathered at one place, for the pilot (`toon_pilot`, by `toon_hair`): swept from its edge all round to a tie, and what comes out of
    the tie. It is grown on the head as it stands in the scene and takes nothing from the hair the character came with, some of which is
    not ours to build on: that goes with its materials and images.

    How it is built:
      - The skull, the edge of the hair and what is worn over it are those of the short hair (`toon_hair_short`: `Head`, `Hat`), and so is
        the dark cover that closes the scalp under everything.
      - `rows` run from the edge of the hair to the tie, side by side: each as wide as the room between its neighbours leaves it, so that
        they close over the scalp at the forehead and still go into the tie together.
      - `tie` is a band round the root of the tail, in a colour of its own on the same map.
      - `tail` hangs from the tie by its weight (`hang`) and stays out of the head, the neck and the back.
      - What runs in the rows and hangs in the tail is a tube (`tube`) with the outline of a plait of three strands that change places
        (`plaited`) or of a matted rope (`roped`). What is finer than its rings, the strands, their hairs and the shade where one goes
        under the next, is painted from the same sums (`paint`).
      - Triangles nobody can see are left out (`toon_hair_short.seen`).

    The numbers of a person are in PEOPLE; lengths there count in the distance between the eyes, so that a head made bigger gets hair made
    bigger. Only numpy above `apply`: the shape can be tested without Blender.
"""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toon_hair_base as base  # noqa: E402
import toon_hair_curls as curls  # noqa: E402
import toon_hair_short as short  # noqa: E402
from toon_hair_base import unit  # noqa: E402

# A plait of three strands, in shares of its breadth: how far each swings to the sides and to the front, half its breadth and half its
# thickness, and how long the plait is until every strand is back at its place.
ASIDE, OVER, HALF, THICK, BEAT = 0.245, 0.115, 0.265, 0.185, 2.3
# The lumps of a rope: how much, how many times round it, how many times along the map (whole numbers: that goes on where it begins), from where.
ROPE = ((0.050, 0, 5, 0.4), (0.040, 0, 8, 2.1), (0.045, 1, 3, 1.0), (0.030, 1, -7, 4.0), (0.030, 2, 6, 5.2), (0.020, 2, -11, 0.9), (0.018, 0, 17, 3.3))
# How many rings the tube of a plait or a rope has to a beat, and how many beats the map holds before it starts again.
RINGS, BEATS = 6, 4
PEOPLE = {
    # Many plaits drawn up to the top of the head, held by a yellow band, that fall down the back.
    "ivone": {
        "seed": 5,
        # The edge of the hair, as in the short cuts: how far above the brows, and how much further back at the temples; and how long it is
        # before the ears, as a share of a man's sideburn.
        "forehead": 0.66, "temples": 0.0, "sideburn": 0.35,
        # The tie: how far behind the top of the head it sits (radians), how high over the skin, how wide the hair is in it, which way that
        # leaves it (radians from straight up to the back), and its colour (none if it is of hair).
        "tie": (0.42, 0.24, 0.27, 0.55), "band": (1.0, 0.80, 0.03),
        # The rows: how many, how wide at the most, how high they lie over the skin at the edge of the hair and by the tie.
        "rows": (20, 0.48, 0.07, 0.13),
        # The plaits of the tail: for each, how far to the side of its middle it hangs, how near to the outside, how long it is, and how wide.
        "tail": ((-0.50, 0.10, 5.7, 0.29), (-0.21, 0.18, 6.3, 0.31), (0.09, 0.20, 5.9, 0.31), (0.41, 0.14, 6.5, 0.30), (-0.30, -0.09, 5.2, 0.30), (0.18, -0.09, 5.5, 0.30),
                 (-0.74, 0.0, 4.8, 0.26), (0.71, 0.0, 5.4, 0.27)),
        # How soon it gives in to its weight (the less the sooner); how far it swings in to the neck and out again, and each of it by itself.
        "stiff": 0.24, "swing": (0.26, 0.07),
        "palette": short.shades((0.092, 0.076, 0.068), (0.352, 0.298, 0.268)), "tones": (0.86, 0.93, 1.0, 1.07), "roughness": 0.66, "bump": 0.45, "contrast": 0.8,
    },
    # Fewer and thicker plaits, a longer tail and a band the yellow of an egg.
    "lia": {
        "seed": 12, "forehead": 0.74, "temples": 0.06, "sideburn": 0.35, "tie": (0.28, 0.24, 0.27, 0.45), "band": (1.0, 0.58, 0.05), "rows": (17, 0.56, 0.07, 0.13),
        "tail": ((-0.42, 0.12, 6.6, 0.35), (-0.10, 0.20, 7.2, 0.37), (0.23, 0.18, 6.8, 0.36), (0.54, 0.06, 6.2, 0.33), (-0.24, -0.11, 6.0, 0.35), (0.12, -0.11, 6.4, 0.35), (-0.72, 0.0, 5.6, 0.31)),
        "stiff": 0.24, "swing": (0.30, 0.08), "palette": short.shades((0.092, 0.076, 0.068), (0.352, 0.298, 0.268)), "tones": (0.86, 0.93, 1.0, 1.07), "roughness": 0.66, "bump": 0.45, "contrast": 0.8,
    },
    # Thick matted ropes that stand up out of the skin over the forehead (`arch`: how high), lie back over the head and go into a red band
    # low at the nape.
    "fabio": {
        "seed": 8, "kind": "rope", "forehead": 0.72, "temples": 0.10, "arch": 0.22, "tie": (1.66, 0.34, 0.33, 2.02), "band": (0.62, 0.10, 0.09), "rows": (21, 0.47, 0.09, 0.16),
        "tail": ((-0.46, 0.06, 4.3, 0.31), (-0.17, 0.16, 4.8, 0.33), (0.14, 0.17, 4.5, 0.33), (0.44, 0.08, 4.9, 0.31), (-0.30, -0.12, 4.0, 0.31), (0.02, -0.12, 4.6, 0.32), (0.31, -0.11, 4.2, 0.31)),
        "stiff": 0.24, "swing": (0.20, 0.06), "palette": short.shades((0.106, 0.086, 0.074), (0.400, 0.318, 0.264)), "tones": (0.86, 0.93, 1.0, 1.07), "roughness": 0.80, "bump": 0.45, "contrast": 0.8,
    },
    "leo": {
        "seed": 15, "kind": "rope", "forehead": 0.66, "temples": 0.06, "arch": 0.20, "tie": (1.62, 0.34, 0.33, 2.02), "band": (0.62, 0.10, 0.09), "rows": (20, 0.48, 0.09, 0.16),
        "tail": ((-0.45, 0.07, 4.6, 0.32), (-0.15, 0.17, 4.2, 0.33), (0.16, 0.16, 4.9, 0.33), (0.45, 0.07, 4.4, 0.32), (-0.29, -0.12, 4.7, 0.31), (0.03, -0.12, 4.1, 0.32), (0.32, -0.11, 4.5, 0.31)),
        "stiff": 0.24, "swing": (0.20, 0.06), "palette": short.shades((0.122, 0.094, 0.070), (0.450, 0.352, 0.268)), "tones": (0.86, 0.93, 1.0, 1.07), "roughness": 0.80, "bump": 0.45, "contrast": 0.8,
    },
}


# ---- plaits

# The poses that bring a tail nearest to the back, out of the clips of the game in which people sit, stand, talk or walk: the big laugh on a
# chair, the head back and turned, and turned as far as it goes. How far the neck is turned against the chest, and the head against the neck
# (degrees: back, and round to the character's left).
POSES = (((16, 0), (45, 0)), ((0, 5), (27, 34)), ((0, -5), (27, -34)), ((-5, 11), (0, 52)), ((-5, -11), (0, -52)))
# How much the end of a tail follows the neck, at the least and at the most.
NECK = (0.5, 1.0)


def strands(turn, beat):
    """How far from the middle of a plait the skin of each of its three strands is (... x 3, in shares of its breadth), `turn` radians from
    its left edge over its face, at `beat` (1: all three have changed places once round); nothing where a strand is not in that
    direction. And how far round each strand that place is, in radians."""
    phase = 2 * np.pi * (np.asarray(beat, float)[..., None] + np.arange(3) / 3)
    middle = np.stack([ASIDE * np.sin(phase), OVER * np.sin(2 * phase)], axis=-1) / (HALF, THICK)
    way = np.stack([np.cos(turn), np.sin(turn)], axis=-1)[..., None, :] / (HALF, THICK)
    a, b, c = (way * way).sum(axis=-1), (way * middle).sum(axis=-1), (middle * middle).sum(axis=-1) - 1
    met = b * b - a * c
    far = np.where(met > 0, (b + np.sqrt(np.maximum(met, 0))) / a, 0.0)
    round_it = far[..., None] * way - middle
    return np.maximum(far, 0), np.arctan2(round_it[..., 1], round_it[..., 0])


def plaited(turn, beat):
    """A plait `turn` radians round from its left edge over its face, at `beat`: how far its outside is from its middle there (shares of its
    breadth), how light it is, and where on its strand that is: how far along (0 to 1, the length of the map) and how far round (0 to 1)."""
    far, round_it = strands(turn, beat)
    order = np.argsort(far, axis=-1)
    top, second = (np.take_along_axis(far, order[..., k:k + 1], axis=-1)[..., 0] for k in (2, 1))
    own = np.take_along_axis(round_it, order[..., 2:], axis=-1)[..., 0]
    # Dark where one strand goes under the next.
    return np.maximum(top, 0.12), 0.34 + 0.66 * base.smooth_step(top - second, 0.0, 0.085), (beat + order[..., 2] / 3) / BEATS % 1, own / (2 * np.pi) % 1


def roped(turn, beat):
    """The same of a matted rope of hair: round, thicker here and thinner there, wound a little."""
    along = 2 * np.pi * np.asarray(beat, float) / BEATS
    lump = sum(much * np.cos(sides * turn + times * along + start) for much, sides, times, start in ROPE)
    return 0.46 * (1 + lump), 0.78 + 0.22 * base.smooth_step(lump, -0.10, 0.06), along / (2 * np.pi) % 1, (turn + 2 * along) / (2 * np.pi) % 1


# Of each kind its outline, how many sides its tube has, how dark it is where it lies under what stands out most, how much wider than its room
# it is on the head (a rope is thin here and there, and one looked between two of them), and its ends: a plait ends in the skin or in a
# band, a rope round, so it has one ring more there (how wide, how far out) and a tip (how far out, in its breadth).
KINDS = {"plait": SimpleNamespace(outline=plaited, sides=8, shade=0.45, close=1.04, ring=None, tip=0.0),
         "rope": SimpleNamespace(outline=roped, sides=10, shade=0.18, close=1.16, ring=(0.66, 0.17), tip=0.25)}


def tube(kind, path, facing, wide, first=0):
    """A plait or a rope (of KINDS) along a path (n x 3), its face to `facing` (n x 3) and `wide` at each point of the path: a closed tube,
    as `base.lock` gives a lock. The rings of a plait are where its strands stand out most at the sides; `first` moves them on by so
    many rings, so that two beside each other are not in step."""
    look = KINDS[kind]
    step = np.linalg.norm(np.diff(path, axis=0), axis=1)
    beats = np.concatenate([[0], np.cumsum(step / (BEAT * (wide[1:] + wide[:-1]) / 2))])
    count = max(int(round(beats[-1] * RINGS)), 3)
    at = np.linspace(0, beats[-1], count + 1)
    pick = lambda rows: np.stack([np.interp(at, beats, column) for column in np.asarray(rows, float).reshape(len(path), -1).T], axis=1)
    middle, up, wide = pick(path), pick(facing), pick(wide)[:, 0]
    ahead = unit(np.gradient(middle, axis=0))
    up = unit(up - ahead * (up * ahead).sum(axis=1, keepdims=True))
    beat, ends = (np.arange(count + 1) + first) / RINGS + 0.5 / RINGS, middle[[0, -1]] + ahead[[0, -1]] * (look.tip * wide[[0, -1]] * (-1, 1))[:, None]
    if look.ring:
        thin, out = look.ring
        more = lambda rows, before, after: np.concatenate([[before], rows, [after]])
        middle = more(middle, middle[0] - ahead[0] * out * wide[0], middle[-1] + ahead[-1] * out * wide[-1])
        ahead, up = (more(rows, rows[0], rows[-1]) for rows in (ahead, up))
        beat, wide = more(beat, beat[0] - out / BEAT, beat[-1] + out / BEAT), more(wide, thin * wide[0], thin * wide[-1])
    side, turn, sides = np.cross(ahead, up), np.arange(look.sides) * 2 * np.pi / look.sides, look.sides
    far = look.outline(*np.broadcast_arrays(turn, beat[:, None]))[0] * wide[:, None]
    ring = middle[:, None] - side[:, None] * (far * np.cos(turn))[:, :, None] + up[:, None] * (far * np.sin(turn))[:, :, None]
    points = np.concatenate([ring.reshape(-1, 3), ends])
    v, u, last, faces, maps = 1 - beat / BEATS, np.arange(sides + 1) / sides, len(beat) - 1, [], []
    for row in range(last):
        for k in range(sides):
            a, b, n = row * sides + k, (row + 1) * sides + k, (k + 1) % sides
            faces.append((a, row * sides + n, (row + 1) * sides + n, b))
            maps.append(((u[k], v[row]), (u[k + 1], v[row]), (u[k + 1], v[row + 1]), (u[k], v[row + 1])))
    for k in range(sides):
        n = (k + 1) % sides
        faces.append((n, k, len(points) - 2))
        maps.append(((u[k + 1], v[0]), (u[k], v[0]), (u[k], v[0])))
        faces.append((last * sides + k, last * sides + n, len(points) - 1))
        maps.append(((u[k], v[-1]), (u[k + 1], v[-1]), (u[k], v[-1])))
    return points, faces, maps, [False] * len(faces)


def paint(kind, colour, normal, left, right, margin, shade, random):
    """Paints the strip of the plaits or ropes (columns `left` to `right` of the maps, whose rows go from the bottom up): every strand with
    its own hairs along it, dark where it goes under the next, and in the normal map what the `tube` is too plain to show."""
    size, width = len(colour), right - left
    beat = np.repeat((1 - (np.arange(size) + 0.5) / size)[:, None] * BEATS, width, axis=1)
    turn = np.repeat(((np.arange(width) + 0.5 - margin) / (width - 2 * margin))[None] * 2 * np.pi, size, axis=0)
    look = KINDS[kind]
    top, light, along, around = look.outline(turn, beat)
    # The hairs of the strands: one field, read along each strand and round it; its two ends meet, for the map goes on where it begins.
    field = sum(much * base.streaks(1200, 160, long, broad, random) for much, long, broad in ((0.6, 260, 26), (0.6, 180, 9), (0.4, 120, 3.5)))
    fade = base.smooth_step(np.arange(200) / 200)[:, None]
    field = np.concatenate([field[:200] * fade + field[1000:] * (1 - fade), field[200:1000]])
    hairs = field[(along * 1000).astype(int) % 1000, (around * 159).astype(int)]
    light = light * (1 - look.shade * (1 - base.smooth_step(1 - (top.max(axis=0, keepdims=True) - top) / 0.16, 0.0, 1.0)))
    colour[:, left:right] = np.clip(np.asarray(shade) * (light * (1 + 0.10 * hairs))[..., None], 0, 1)
    # The skin of the plait and the one its tube has between the rings, each as a surface: how the one leans against the other.
    ring = np.arange(-1, RINGS * BEATS + 2)
    knots = look.outline(*np.broadcast_arrays(np.arange(look.sides) * 2 * np.pi / look.sides, (ring / RINGS + 0.5 / RINGS)[:, None]))[0]
    rows, columns = beat[:, 0] * RINGS - 0.5 + 1, turn[0] / (2 * np.pi) * look.sides
    mix = lambda table, at, wrap: base.through(np.arange(-1, len(table) + 1), np.concatenate([table[-1:], table, table[:1]]) if wrap else np.concatenate([2 * table[:1] - table[1:2], table, 2 * table[-1:] - table[-2:-1]]), at)
    plain = mix(mix(knots, rows, False).T, columns % look.sides, True).T

    def frame(radius):
        spot = np.stack([radius * np.cos(turn), radius * np.sin(turn), -beat * BEAT], axis=-1)
        across, up = np.gradient(spot, axis=1), np.gradient(spot, axis=0)
        out = unit(short.crossed(across, up))
        return unit(across - out * (across * out).sum(axis=-1, keepdims=True)), out
    (_, fine), (across, out) = frame(top + 0.004 * hairs), frame(plain)
    # A map that repeats has no edge: its last rows lean as the ones before them.
    lean = np.stack([(fine * way).sum(axis=-1) for way in (across, short.crossed(out, across), out)], axis=-1)
    lean[..., 2] = np.maximum(lean[..., 2], 0.35)
    normal[:, left:right] = unit(lean) * 0.5 + 0.5


# ---- where things lie

class Back:
    """How far back the neck, the shoulders and the back reach, across and down: what hangs from the head stays behind that."""
    STEP = 0.008

    def __init__(self, points, faces, low, high, wide=0.16):
        self.low, self.wide = low, wide
        corners = points[faces]
        corners = corners[(np.abs(corners[:, :, 0]).min(axis=1) < wide) & (corners[:, :, 2].max(axis=1) > low) & (corners[:, :, 2].min(axis=1) < high)]
        first, second = np.meshgrid(*[(np.arange(9) + 0.33) / 9] * 2)
        inner = first + second < 1
        spots = np.einsum("sk,tkx->tsx", np.stack([1 - first[inner] - second[inner], first[inner], second[inner]], axis=1), corners).reshape(-1, 3)
        columns, rows = int(2 * wide / self.STEP) + 1, int((high - low) / self.STEP) + 1
        column, row = (spots[:, 0] + wide) / self.STEP, (spots[:, 2] - low) / self.STEP
        good = (column >= 0) & (column < columns - 1) & (row >= 0) & (row < rows - 1)
        self.most = np.full((rows, columns), -np.inf)
        np.maximum.at(self.most, (np.round(row[good]).astype(int), np.round(column[good]).astype(int)), spots[good, 1])
        for _ in range(max(rows, columns)):
            if np.isfinite(self.most).all():
                break
            wide_grid = np.pad(self.most, 1, constant_values=-np.inf)
            near = np.maximum.reduce([wide_grid[:-2, 1:-1], wide_grid[2:, 1:-1], wide_grid[1:-1, :-2], wide_grid[1:-1, 2:]])
            self.most = np.where(np.isfinite(self.most), self.most, near)
        self.most = base.evened(self.most, 1) if len(self.most) > 2 else self.most

    def at(self, points):
        """How far back the skin is beside the points (n x 3); for one above what was measured, the highest row."""
        column, row = np.clip((points[:, 0] + self.wide) / self.STEP, 0, self.most.shape[1] - 1.001), np.clip((points[:, 2] - self.low) / self.STEP, 0, self.most.shape[0] - 1.001)
        i, j = row.astype(int), column.astype(int)
        x, y = column - j, row - i
        return (self.most[i, j] * (1 - x) + self.most[i, j + 1] * x) * (1 - y) + (self.most[i + 1, j] * (1 - x) + self.most[i + 1, j + 1] * x) * y


def tie_of(head, ground, style):
    """The place of the tie: its middle, the way the tail leaves it, the breadth of the hair in it, and its place on the disc of the skull."""
    behind, over, wide, lean = style["tie"]
    spot = np.array([[0.0, behind]])
    middle = ground.at(spot)[0] + ground.normal(spot)[0] * over * head.unit
    return SimpleNamespace(spot=spot[0], middle=middle, way=np.array([0, np.sin(lean), np.cos(lean)]), ring=wide * head.unit)


def swept(head, ground, tie, count, low, high, steps=36):
    """The ways of `count` rows from the edge of the hair to the tie: points and ways out (count x steps x 3) and the room each has between
    its neighbours (count x steps). They leave the edge square to it and lie `low` over the skin there, `high` by the tie, where they
    turn up into it."""
    pick = (np.arange(count) + 0.5) * len(head.line) / count
    at = lambda table: np.stack([np.interp(pick, np.arange(len(table) + 1), np.append(table[:, k], table[0, k])) for k in range(table.shape[1])], axis=1)
    start = at(head.line)
    start = start + unit(start) * 0.035
    # One that would come out of an ear begins so much higher.
    for _ in range(12):
        start = np.where(head.on_ear(ground.at(start))[:, None], start * 0.975, start)
    goal = tie.spot + unit(start - tie.spot) * 0.6 * tie.ring / np.linalg.norm(tie.middle - head.skull.middle)
    x = np.linspace(0, 1, steps)
    inward = unit(-start)
    long = np.linalg.norm(goal - start, axis=1, keepdims=True)
    ahead = start + (0.7 * inward + 0.3 * unit(goal - start)) * 0.35 * long
    flat = ((1 - x) ** 2)[None, :, None] * start[:, None] + (2 * x * (1 - x))[None, :, None] * ahead[:, None] + (x * x)[None, :, None] * goal[:, None]
    out = ground.normal(flat)
    points = ground.at(flat) + out * (low + (high - low) * base.smooth_step(x, 0.0, 0.8))[None, :, None]
    # The last stretch leaves the head for the ring of the tie.
    side = points[:, -1] - tie.middle
    side = unit(side - tie.way * (side @ tie.way)[:, None])
    into = tie.middle + side * tie.ring * 0.62 + tie.way * 0.25 * tie.ring
    lift = base.smooth_step(x, 0.80, 1.0)[None, :, None]
    points = points * (1 - lift) + (points + (into - points[:, -1])[:, None]) * lift
    room = np.linalg.norm(np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0), axis=2) / 2
    return points, out, room


def arched(way, out, high):
    """The way of a rope that stands up out of the skin, `high` over where it would lie, before it lies down on the head."""
    x = np.linspace(0, 1, len(way))
    return way + out * (high * np.sin(np.pi * np.clip(x / 0.34, 0, 1)) ** 0.8)[:, None]


def hang(start, way, length, stiff, clear, steps=70):
    """The way of what hangs from `start` (3): it leaves along `way` and gives in to its weight, the sooner the less `stiff` (metres) it is;
    `clear` keeps a point out of the body."""
    points, step = [np.asarray(start, float)], length / (steps - 1)
    way = unit(np.asarray(way, float))
    for _ in range(steps - 1):
        way = unit(way + np.array([0, 0, -1.0]) * step / stiff)
        there = clear(points[-1] + way * step)
        way = unit(0.5 * way + 0.5 * unit(there - points[-1]))
        points.append(there)
    return np.array(points)


def eased(path, rounds=6):
    """The path without its small kinks, its ends where they were."""
    for _ in range(rounds):
        path = np.concatenate([path[:1], (path[:-2] + 2 * path[1:-1] + path[2:]) / 4, path[-1:]])
    return path


def tail(head, ground, tie, back, style):
    """The ways of the plaits of the tail: each its points, the way its face looks and how wide it is at each point."""
    u = head.unit

    def clear(point, room):
        """Out of the hair of the head, and behind the neck and the back."""
        away = point - head.skull.middle
        far, least = np.linalg.norm(away), ground.radius(head.skull.disc(point[None]))[0] + room
        if far < least:
            point = head.skull.middle + away * least / far
        if point[2] < head.skull.middle[2]:
            point = np.array([point[0], max(point[1], back.at(point[None])[0] + room), point[2]])
        return point

    longest, (bend, own) = max(row[2] for row in style["tail"]) * u, style["swing"]
    middle = hang(tie.middle, tie.way, longest, style["stiff"] * u, lambda point: clear(point, 0.36 * u))
    x = np.linspace(0, 1, len(middle))
    # Below the head it swings in to the neck, and out again a little at its end: hair that hangs as a plumb line looks like wire.
    swing = np.sin(1.4 * np.pi * np.clip((x - 0.32) / 0.68, 0, 1))
    middle[:, 1] -= bend * u * np.where(swing > 0, swing, 0.55 * swing)
    middle = eased(np.array([middle[0], *(clear(point, 0.36 * u) for point in middle[1:])]))
    ahead = unit(np.gradient(middle, axis=0))
    side = np.tile((1.0, 0.0, 0.0), (len(middle), 1))
    out = np.cross(side, ahead)
    # Together in the tie, then side by side.
    spread = (0.30 + 0.70 * base.smooth_step(x, 0.02, 0.30))[:, None]
    for number, (across, over, long, wide) in enumerate(style["tail"]):
        random = np.random.default_rng((style["seed"], 21, number))
        sway = own * u * np.sin(2 * np.pi * (random.uniform(0.7, 1.2) * x + random.random())) * base.smooth_step(x, 0.15, 0.6)
        path = middle + side * (across * u * spread + (0.10 * across * u * base.smooth_step(x, 0.3, 1.0) + sway)[:, None]) + out * over * u * spread
        keep = x <= long * u / longest + 1e-9
        path = path[keep]
        for index in range(len(path)):
            path[index] = clear(path[index], 0.40 * wide * u)
        path = eased(path, 3)
        share = np.linspace(0, 1, len(path))
        yield path, out[keep] + 0.35 * across * side[keep], wide * u * (0.72 + 0.28 * base.smooth_step(share, 0.0, 0.14)) * (1 - 0.32 * base.smooth_step(share, 0.55, 1.0)), random


def tuft(path, facing, wide, long):
    """What is left loose at the end of a plait: a short brush of hair that goes on the way the plait was going, and a band round where it
    begins. Both as `base.lock` gives a piece."""
    ahead = unit(path[-1] - path[-4])
    x = np.linspace(-0.12, 1, 12)[:, None]
    line = path[-1] + ahead * long * x
    brush = base.lock(line, np.tile(facing[-1], (12, 1)), 0.50 * wide, 0.42 * wide, stations=6, across=4, under=2, grooves=1, widths=((0, 0.62), (0.35, 1.0), (0.70, 0.82), (1.0, 0.05)))
    side = unit(np.cross(ahead, facing[-1]))
    other, turn = np.cross(ahead, side), np.arange(8) * np.pi / 4
    ring = np.cos(turn)[:, None] * side + np.sin(turn)[:, None] * other * 0.8
    points = np.concatenate([path[-1] + ahead * wide * at + ring * wide * half for at, half in ((-0.30, 0.44), (-0.18, 0.56), (0.06, 0.56), (0.18, 0.44))])
    faces = [(row * 8 + k, row * 8 + (k + 1) % 8, row * 8 + 8 + (k + 1) % 8, row * 8 + 8 + k) for row in range(3) for k in range(8)]
    return brush, (points, faces, [((k / 8, row / 3), ((k + 1) / 8, row / 3), ((k + 1) / 8, (row + 1) / 3), (k / 8, (row + 1) / 3)) for row in range(3) for k in range(8)], [False] * len(faces))


def band(tie, random, around=22, across=6):
    """The tie: a thick ring of cloth, drawn together in small folds."""
    side = np.array([1.0, 0, 0])
    other = np.cross(tie.way, side)
    turn, round_it = np.arange(around) * 2 * np.pi / around, np.arange(across) * 2 * np.pi / across
    fold = 1 + 0.10 * np.sin(5 * turn + random.uniform(0, 6)) + 0.06 * np.sin(9 * turn + random.uniform(0, 6))
    away = np.cos(turn)[:, None] * side + np.sin(turn)[:, None] * other
    thick, high = 0.30 * tie.ring * fold, 0.36 * tie.ring * fold
    points = (tie.middle + away[:, None] * (tie.ring * 1.02 + thick[:, None] * np.cos(round_it))[:, :, None] + tie.way * (high[:, None] * np.sin(round_it))[:, :, None]).reshape(-1, 3)
    faces, maps = [], []
    for i in range(around):
        for k in range(across):
            n, m = (i + 1) % around, (k + 1) % across
            faces.append((i * across + k, n * across + k, n * across + m, i * across + m))
            maps.append(((k / across, i / around), (k / across, (i + 1) / around), ((k + 1) / across, (i + 1) / around), ((k + 1) / across, i / around)))
    return points, faces, maps, [False] * len(faces)


def plug(tie, ways, outs, deep):
    """What fills the hollow under the tie, where the rows leave the head: a dark funnel that follows them close below, from under the
    scalp up into the ring, as `toon_hair_short.cap` gives the cover it is part of. Without it one looks between the rows and through the
    head. `ways` and `outs` as `swept` gives them; it lies `deep` under them."""
    count, last = len(ways), ways.shape[1] - 1
    rings = []
    for at, down in ((0.66, 2.4), (0.76, 1.0), (0.84, 1.0), (0.92, 1.0), (1.0, 1.0)):
        here, out = ways[:, round(at * last)], outs[:, round(at * last)]
        # On the head "below" is into the head, at the ring it is to its middle.
        away = here - tie.middle
        away = unit(away - tie.way * (away @ tie.way)[:, None])
        turned = base.smooth_step(at, 0.80, 1.0)
        rings.append(here - unit(out * (1 - turned) + away * turned) * down * deep)
    top = tie.middle + away * 0.40 * tie.ring + tie.way * 0.45 * tie.ring
    points = np.concatenate([*rings, top, [tie.middle + tie.way * 0.55 * tie.ring]])
    rows = len(rings) + 1
    faces = [(row * count + k, row * count + (k + 1) % count, (row + 1) * count + (k + 1) % count, (row + 1) * count + k) for row in range(rows - 1) for k in range(count)]
    faces += [((rows - 1) * count + k, (rows - 1) * count + (k + 1) % count, rows * count) for k in range(count)]
    # Outwards, whichever way round the rows are counted.
    first = points[list(faces[0])]
    if np.cross(first[1] - first[0], first[2] - first[0]) @ outs[0, round(0.66 * last)] < 0:
        faces = [face[::-1] for face in faces]
    return points, faces, [((0.4, 0.5), (0.6, 0.5), (0.6, 0.4), (0.4, 0.4))[:len(face)] for face in faces], [True] * len(faces)


# The strips of the map: the plaits first, then one for each tone of the locks, the tie last. So the dark strip of `base.Mass` lies on both
# sides of the tie or of the plaits, and from afar, where a map is read coarsely, no yellow comes into the hair.
PLAITS, CLOTH = 0, -1


def strips(style):
    """How light each strip of the map is and how wide next to the others."""
    return (1.0, *style["tones"], 1.0), np.array([2.6] + [1.0] * len(style["tones"]) + [0.9])


def grow(points, faces, eyes, brow, style, hat=None, trunk=None):
    """The hair of a head, as `toon_hair_short.grow` gives it and from the same: the skin (points in metres, triangles), the point
    between the eyes and how far apart they are, the height of the brows, and the points and triangles of what is worn over the hair. The
    `trunk` is what the tail hangs behind, as `trunk_of` gives it; none: the skin."""
    points, faces = np.asarray(points, float), np.asarray(faces)
    head = curls.head_of(points, faces, eyes, brow, style)
    u, random = head.unit, np.random.default_rng((style["seed"], 1))
    ground, mass, last = head.skull, base.Mass(strips(style)[1]), len(style["tones"]) + 1
    tie = tie_of(head, ground, style)
    count, wide, low, high = style["rows"]
    ways, outs, room = swept(head, ground, tie, count, low * u, high * u)
    # The cover lies well over the skin: its triangles are bigger than those of the head, and between two rows a player saw scalp come
    # through it.
    cover, stump = short.cap(head, ground.raised(0.07 * u)), plug(tie, ways, outs, 0.08 * u)
    mass.add(cover, dark=True)
    mass.add(stump, dark=True)
    locks = []
    kind, x = style.get("kind", "plait"), np.linspace(0, 1, ways.shape[1])
    for way, out, free in zip(ways, outs, room):
        locks.append(SimpleNamespace(kind="row"))
        # Each comes out of the skin narrow: a blunt end would stand there like a cut rope. Beside an ear it is so narrow that it does not
        # hang over that.
        free = np.minimum(KINDS[kind].close * free, 2 * short.room_by_the_ears(head, way))
        breadth = np.clip(free, 0.12 * u, wide * u) * (0.60 + 0.40 * base.smooth_step(x, 0.0, 0.10))
        if "arch" in style:
            way = arched(way, out, style["arch"] * u * base.smooth_step((head.skull.middle[1] - way[0, 1]) / u, 0.4, 1.1) * random.uniform(0.7, 1.2))
        mass.add(tube(kind, way, out, breadth, int(random.integers(RINGS))), PLAITS, tag=len(locks))
    if style["band"]:
        locks.append(SimpleNamespace(kind="tie"))
        mass.add(band(tie, random), last, tag=len(locks))
    lowest = tie.middle[2] - max(row[2] for row in style["tail"]) * u
    back = Back(*(trunk or (points, faces)), lowest - 0.05, head.skull.middle[2])
    for path, facing, breadth, own in tail(head, ground.raised(0.20 * u), tie, back, style):
        locks.append(SimpleNamespace(kind="tail"))
        if kind == "rope":
            breadth = breadth * (1 - 0.62 * base.smooth_step(np.linspace(0, 1, len(path)), 0.95, 1.0))
        mass.add(tube(kind, path, facing, breadth, int(own.integers(RINGS))), PLAITS, tag=len(locks))
        if kind == "plait":
            brush, ring = tuft(path, facing, breadth[-1], 0.30 * u * own.uniform(0.8, 1.2))
            mass.add(brush, int(own.integers(1, last)), tag=len(locks))
            mass.add(ring, last, tag=len(locks))
    whole = mass.made()
    return SimpleNamespace(made=short.seen(whole, len(cover[1]) + len(stump[1]), 0.042 * u, head.solid), whole=whole, locks=locks, head=head, ground=ground, tie=tie, back=back)


def maps(style, size=1024):
    """The colour and the normal map of a style, as `base.strand_maps` gives them."""
    (tones, wide), random = strips(style), np.random.default_rng((style["seed"], 2))
    colour, normal = base.strand_maps(style["palette"], tones, size=size, seed=style["seed"], contrast=style["contrast"], bump=style["bump"], strips=wide)
    edges = base.Mass.sides(wide)
    margin = base.Mass.MARGIN * (edges[1:] - edges[:-1]).min() * size
    (left, right), (first, last) = (np.round(edges[at] * size).astype(int) for at in ([PLAITS, PLAITS + 1], [CLOTH - 1, CLOTH]))
    middle = np.array([np.interp(0.6, [at for at, _ in style["palette"]], [shade[k] for _, shade in style["palette"]]) for k in range(3)])
    paint(style.get("kind", "plait"), colour, normal, left, right, margin, 1.25 * middle, random)
    if style["band"]:
        folds = 1 + 0.10 * base.streaks(size, last - first, size / 26, (last - first) / 1.5, random)
        colour[:, first:last] = np.clip(np.asarray(style["band"]) * folds[:, :, None], 0, 1)
        normal[:, first:last] = (0.5, 0.5, 1.0)
    return colour, normal


def turned(points, joint, angles):
    """Points turned about a `joint` (3): round, to the character's left, and then back, by the `angles` (degrees: back, round)."""
    (x, y, z), (back, round_) = (points - joint).T, np.radians(angles)
    x, y = np.cos(round_) * x - np.sin(round_) * y, np.sin(round_) * x + np.cos(round_) * y
    return joint + np.stack([x, np.cos(back) * y + np.sin(back) * z, np.cos(back) * z - np.sin(back) * y], axis=1)


def posed(points, neck, joints, pose):
    """Where points that hang on the neck by the shares `neck`, and on the head by the rest, are in one of the POSES. The chest stays as it is."""
    of_neck, of_head = pose
    by_neck = turned(points, joints["Neck"], of_neck)
    by_head = turned(turned(points, joints["Head"], of_head), joints["Neck"], of_neck)
    return by_head + neck[:, None] * (by_neck - by_head)


def hold(points, way, joints, back):
    """How much the end of a tail follows the neck, between the two of NECK: the least with which its `points` stay out of this `back` in
    each of the POSES. With less it goes into the back when somebody laughs, and with more it stands off that in the air; how much that is
    depends on the back, on how round it is and how far behind the neck. `way`: how far down the tail each point is, 0 where it leaves the
    head, 1 at the shoulders."""
    for most in np.linspace(*NECK, 11):
        there = [posed(points, most * way, joints, pose) for pose in POSES]
        below = [some[some[:, 2] < joints["Neck"][2]] for some in there]
        # A few points may touch it.
        if all(np.quantile(some[:, 1] - back.at(some), 0.01) > 0 for some in below if len(some)):
            return most
    return NECK[1]


def shares(hair, skin_weights, joints):
    """The bones that carry each point, {bone: shares}: `skin_weights` for what lies on the head, all of the head for the tie and the top
    of the tail; further down the tail is held by the neck, more and more, so that it trails when the head turns and hangs down when
    somebody throws the head back to laugh. `joints`: where the bones "Neck" and "Head" turn (metres)."""
    points, tail = hair.made.points, np.array([False] + [one.kind != "row" for one in hair.locks])[hair.made.tag]
    # With what fills a tail, or that comes out of it when the head goes back.
    tail = tail | np.isin(hair.made.piece, getattr(hair, "inner", ()))
    # Over a shorter way it would bend like a hinge.
    top, low = min(hair.head.brow, hair.tie.middle[2] - 1.4 * hair.tie.ring), hair.head.eyes[2] - 3.0 * hair.head.unit
    way = base.smooth_step(top - points[:, 2], 0.0, top - low)
    neck = way * hold(points[tail], way[tail], joints, hair.back)
    found = {bone: np.where(tail, 0.0, share) for bone, share in skin_weights.items()}
    for bone, share in (("Head", 1 - neck), ("Neck", neck)):
        found[bone] = found.get(bone, np.zeros(len(points))) + np.where(tail, share, 0.0)
    # The skin nearest to the end of a tail is that of the back: no bone stays for that alone.
    return {bone: share for bone, share in found.items() if share.any()}


# ---- in the scene

def trunk_of(scene):
    """The skin and the clothes as one mesh (points, triangles): under a top the skin is cut away, and a tail would find no back there."""
    points, faces = [], []
    for obj in (scene.body, *scene.garments):
        faces.append(scene.triangles(obj)[0] + sum(len(some) for some in points))
        points.append(scene.points(obj))
    return np.concatenate(points), np.concatenate(faces)


def apply(scene):
    start, style = time.time(), PEOPLE[scene.name]
    body, hat = curls.asked(scene)
    hair = grow(*body, style, hat, trunk_of(scene))
    weights = shares(hair, curls.carried(scene, hair.head, hair.made.points), scene.joints())
    curls.put_on(scene, "tied", style, hair, weights, maps(style))
    scene.say("tied hair:", len(hair.locks), "pieces,", hair.made.triangles, "triangles; moves with", ", ".join(weights), f"({time.time() - start:.1f} s)")
