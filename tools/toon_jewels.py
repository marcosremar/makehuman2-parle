"""
    License information: data/licenses/makehuman_license.txt

    Jewels, for the pilot (`toon_pilot`): a string of pearls, pearl studs and hoops for the ears, made anew by this code on the body as it
    stands in the scene. The ones the cast came with (a necklace and pearl earrings by "toigo", hoops by "elvs") go, with their materials and
    images: nothing of theirs is in the file any more, so their licence is no question for it. The necklace alone had 56,064 triangles.

    How they are made:
      - Every pearl is a closed ball of its own. The string of them (`strung`) lies on what is there (`Surface`: the skin, and the clothes over it)
        round the base of the neck (`Neck`): at the sides where the neck goes over into the shoulders, before it lower, at the pit of the throat, and
        behind it higher, at the nape. That place is found on the surface, looked at from outside, and not by the joints: on one body the neck
        bends between the shoulders and on another halfway up. A string that sank from a ring in the air caught on the chin there.
      - A pearl goes whole with what it lies on, by the weights of the skin or of the cloth at that place, made even along the string: when the
        chest rises with a breath it does not sink in, and the ones beside it go with it. A skin stretches where a string slips: at rest, with
        the arms held out, the pearls lie where they have to for the string to be even as one sees it, in the clips (`worn`). Where two of
        them part all the same, in a shrug, one sees the thread they are strung on.
      - Studs and hoops hang on the lobes of the ears (`lobe`), wherever on the head the ears sit and however big they are. A hoop turns out of the
        way of the jaw and the neck; the big ones of Rio (`RINGS`) lean on the jaw instead, for turned away they are a line from the front.

    JEWELS has one entry a person; the new people of Rio have theirs in the table of them (`styles_of`, `of_rio`; see `toon_people`). Metres, z
    up, the face to -y, the character's right at -x; what is on the ears is counted in distances between the eyes, as `toon_worn.Face` counts.
    Only numpy above `SEEN`: the shapes can be tested without Blender.
"""
import sys
import time
from pathlib import Path

import numpy as np

try:
    from scipy.spatial import cKDTree
except ImportError:
    # Blender's own Python has none: there every face is looked at.
    cKDTree = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parle_mouth import connected  # noqa: E402
from toon_hair_base import smooth_step, unit  # noqa: E402
from toon_worn import Face, Pieces, UP, cell_grid, crossed, first_hit, go_with_the_skin, joined, pebble, polished, table_cm, tube  # noqa: E402

# ---- who wears what

# How `low` the string lies before, under where it lies on the shoulders, in distances between the eyes. How many `pearls` it has, of how many `sides`, and how
# much bigger the one before is than the mean (the one at the nape is as much smaller): together they are as long as the way round.
PEARL = {"cloth": (0.94, 0.905, 0.84), "sheen": (0.80, 0.74, 0.76), "glint": 0.9, "roughness": 0.28, "shine": 0.5}
STRING = {"kind": "string", "low": 0.40, "pearls": 40, "sides": 7, "bigger": 0.24, **PEARL}
# The surfer's string: the same thing of dark wood, one bead as big as the next, `every` so many of them a light one.
BEADS = {"kind": "string", "low": 0.45, "pearls": 36, "sides": 6, "bigger": 0.0, "cloth": (0.37, 0.26, 0.18), "sheen": (0.47, 0.34, 0.24), "glint": 0.35,
         "every": 6, "other": (0.88, 0.80, 0.66), "roughness": 0.55, "shine": 0.3}
PEARLS = {"kind": "pearls", "size": 0.056, **PEARL}
# How big round a hoop is and how thick (half of both), and how far its front edge is turned outwards (degrees): a lobe looks to the side and to the
# front, and the ring goes through it, so that from the front one sees a ring and from the side one too. It turns less where it would come nearer
# than `room` to the jaw or the neck: when the head turns or leans they come 3 mm nearer still.
HOOPS = {"kind": "hoops", "size": 0.255, "thick": 0.021, "turn": 55.0, "room": 0.045, "cloth": (0.93, 0.69, 0.27), "roughness": 0.30, "shine": 0.5}
# The people of Rio have theirs in the table that has all of them (`toon_people`): `of_rio` makes these of it.
# Those of Rio look to the front, so that one sees a ring from there and from between, and lean on the jaw where it is in the way: they swing out from the
# lobe by up to `swing` degrees, and on a ring nobody sees by how much. Where that is not enough they are turned less: `turn` has the ways in their order.
# What leans on something may be nearer to it than what hangs free.
RINGS = {**HOOPS, "thick": 0.0175, "turn": (66, 52, 38, 24), "swing": 52, "room": 0.032, "steps": 24, "sides": 6, "twist": 0}
JEWELS = {"ivone": STRING, "helena": STRING, "lia": STRING, "surfista": BEADS, "bia": PEARLS, "dona-marta": HOOPS, "claudia": HOOPS}
NAMES = {"string": "Acc_Necklace", "pearls": "Acc_Earrings", "hoops": "Acc_Earrings"}
# What the cast came with that ours takes the place of.
OLD = {"string": "toigo_pearl_necklace", "pearls": "toigo_pearl_earrings", "hoops": "elvs_twisty_hoops1"}
TRIANGLES_MOST = {"string": 2000, "pearls": 300, "hoops": 600}
# Half as thick as the thread is that the pearls are strung on, in metres.
THREAD_M = 0.0008


def of_rio(told, cm):
    """What somebody of Rio wears in the ears, as styles like those above, from what the table of them says (`worn`, in the words of `toon_people`). `cm`: what a
    centimetre of that table is on this head, in distances between the eyes (`toon_worn.table_cm`)."""
    part = lambda colour, light=1.0: tuple(min(1.0, light * one / 255) for one in colour)
    found = []
    if "hoops" in told:
        # Measured on the pictures of the owner a ring is a little larger than the table says.
        found.append({**RINGS, "size": 1.05 * told["hoops"]["size"] * cm, "cloth": part(told["hoops"]["colour"])})
    if "studs" in told:
        colour = told["studs"]["colour"]
        # A white one is a pearl, with its cool sheen; one of gold has the light of gold.
        gold = max(colour) - min(colour) > 60
        light = {"sheen": part(colour, 0.70), "roughness": HOOPS["roughness"]} if gold else {}
        found.append({**PEARLS, "size": 0.27 * cm, "ahead": 0.5, "cloth": part(colour), **light})
    return found


def styles_of(scene):
    """What a person wears of these: of somebody of Rio what their entry says (`scene.who`), of the cast of before what JEWELS does. A list of styles."""
    if getattr(scene, "who", None):
        return of_rio(scene.who.get("worn", {}), table_cm(scene.marks()))
    return [JEWELS[scene.name]] if scene.name in JEWELS else []


# ---- what they lie on

dot = lambda one, two: np.einsum("...k,...k->...", one, two)


class Surface:
    """A mesh one lays things on: which place of it is the nearest to another, and the way out of it there."""

    def __init__(self, points, faces):
        self.points, self.faces = np.asarray(points, float), np.asarray(faces)
        a, b, c = (self.points[self.faces[:, corner]] for corner in range(3))
        turned = np.zeros_like(self.points)
        for corner in range(3):
            np.add.at(turned, self.faces[:, corner], crossed(b - a, c - a))
        self.turned = unit(turned)
        self.centres = (a + b + c) / 3
        self.reach = np.sqrt(np.max([dot(one - self.centres, one - self.centres) for one in (a, b, c)], axis=0))
        # What the nearest place of a face is found by: its corner a, its sides, and their products.
        never = lambda some: np.where(np.abs(some) < 1e-18, 1e-18, some)
        self.sides = a, b - a, c - a, c - b
        one, both, two = dot(b - a, b - a), dot(b - a, c - a), dot(c - a, c - a)
        self.products = one, both, two, never(one * two - both ** 2), never(one), never(two), never(dot(c - b, c - b))
        self.sorted = None

    def candidates(self, places, count=32):
        """For each place (n x 3) the faces that may be the nearest one (n x count)."""
        places = np.asarray(places, float)
        if count >= len(self.faces):
            return np.tile(np.arange(len(self.faces)), (len(places), 1))
        found, sure = self.by_the_tree(places, count) if cKDTree and len(self.faces) > 1000 else (np.zeros((len(places), count), int), np.zeros(len(places), bool))
        for number in np.flatnonzero(~sure):
            far = np.sqrt(dot(self.centres - places[number], self.centres - places[number])) - self.reach
            found[number] = np.argpartition(far, count - 1)[:count]
        return found

    def by_the_tree(self, places, count):
        """The same, twenty times as fast; and for which places that is sure. Those with the nearest middles come out of a tree. A big face may be near with its middle far
        away: the few big ones are all looked at."""
        if self.sorted is None:
            small = self.reach <= 3 * np.median(self.reach)
            self.sorted = cKDTree(self.centres[small]), np.flatnonzero(small), np.flatnonzero(~small), self.reach[small].max()
        tree, small, big, reach = self.sorted
        away, near = tree.query(places, k=min(4 * count, len(small)))
        faces = np.concatenate([small[near], np.tile(big, (len(places), 1))], axis=1)
        far = np.concatenate([away, np.linalg.norm(places[:, None] - self.centres[big], axis=2)], axis=1) - self.reach[faces]
        pick = np.argpartition(far, count - 1, axis=1)[:, :count]
        return np.take_along_axis(faces, pick, axis=1), np.take_along_axis(far, pick, axis=1).max(axis=1) + reach <= away[:, -1]

    def nearest(self, places, among=None):
        """The nearest place of the surface to each place (n x 3), the way out there, how far out the place is (less than none inside), which face it is
        on and the shares of its corners. `among`: the faces to look at, as `candidates` gives them."""
        places = np.asarray(places, float)
        among = self.candidates(places) if among is None else among
        a, ab, ac, bc = (side[among] for side in self.sides)
        one, both, two, flat, long_ab, long_ac, long_bc = (product[among] for product in self.products)
        off = places[:, None] - a
        p, q = dot(off, ab), dot(off, ac)
        v, w = (two * p - both * q) / flat, (one * q - both * p) / flat
        s, t, r = np.clip(p / long_ab, 0, 1), np.clip(q / long_ac, 0, 1), np.clip(dot(off - ab, bc) / long_bc, 0, 1)
        # Seen from the corner a, how far along ab and ac: in the face, on each of its two sides from a, on the third.
        ways = np.stack([np.stack([v, w], -1), np.stack([s, 0 * s], -1), np.stack([0 * t, t], -1), np.stack([1 - r, r], -1)])
        gone = off - ways[..., :1] * ab - ways[..., 1:] * ac
        far = dot(gone, gone)
        far[0][(v < 0) | (w < 0) | (v + w > 1)] = np.inf
        rows, best = np.arange(len(places)), far.transpose(1, 0, 2).reshape(len(places), -1).argmin(axis=1)
        kind, number = np.divmod(best, among.shape[1])
        away, way, face = gone[kind, rows, number], ways[kind, rows, number], among[rows, number]
        share = np.stack([1 - way.sum(axis=1), way[:, 0], way[:, 1]], axis=1)
        out = unit((self.turned[self.faces[face]] * share[..., None]).sum(axis=1))
        return places - away, out, np.sqrt(dot(away, away)) * np.where(dot(away, out) < 0, -1, 1), face, share


# So near the joint at the foot of the neck is all a string of pearls can come to lie on, and from so far away one looks at it from outside, in metres.
ABOUT_M, AWAY_M = 0.18, 0.20
# A piece of cloth no longer than this, the loop of a bow or its end, carries no string.
SMALL_M = 0.09
# So many times as wide as where it is thinnest is the neck where it goes over into the shoulders.
FLARE = 1.4
# How square the oval is that a string keeps within: 2 is an ellipse, and with that it came to a point in front.
OVAL = 2.4


class Neck:
    """What a string of pearls asks of a body, in metres: what it lies on, and the `base` of the neck, its middle where it goes over into the shoulders."""

    def __init__(self, points, faces, foot, head, apart, cloth=None):
        """`points` and `faces` of the skin; the joints at the `foot` of the neck and at the `head`; how far `apart` the eyes are; `cloth` (points,
        faces) that lies on the skin."""
        points, faces = np.asarray(points, float), np.asarray(faces)
        self.foot, self.head, self.apart = np.asarray(foot, float), np.asarray(head, float), float(apart)
        about = lambda some: np.linalg.norm(some - self.foot, axis=1) < ABOUT_M
        self.skin = self.lies_on = Surface(points, faces[about(points)[faces].all(axis=1)])
        self.small, self.stands = np.zeros((0, 3)), np.zeros(0)
        if cloth is not None and len(cloth[1]):
            some, sheet = np.asarray(cloth[0], float), np.asarray(cloth[1])
            # The file splits the points along the seams of the map: a piece is what hangs together by its places.
            _, place = np.unique(np.round(some, 5), axis=0, return_inverse=True)
            piece = connected(place.max() + 1, place.ravel()[sheet])[place.ravel()]
            low, high = np.full((piece.max() + 1, 3), np.inf), np.full((piece.max() + 1, 3), -np.inf)
            np.minimum.at(low, piece, some)
            np.maximum.at(high, piece, some)
            small = ((high - low).max(axis=1) < SMALL_M)[piece]
            sheet = sheet[(about(some) & ~small)[sheet].all(axis=1)]
            self.lies_on = Surface(np.concatenate([points, some]), np.concatenate([self.skin.faces, sheet + len(points)]))
            if (small & about(some)).any():
                self.small, _, self.stands, _, _ = self.lies_on.nearest(some[small & about(some)])
        self.base = self.over_into_the_shoulders()
        self.drops, self.leans = self.before()

    def round(self, middle, turn, lean=0.0):
        """The places (n x 3) where what the string lies on is met from outside, at the angles `turn` round a place in the neck (0 to the front, more to the
        character's left), on a level plane, or on one that goes up `lean` metres a metre from the front to the back. From outside: in there is the mouth,
        too."""
        ways = unit(np.stack([np.sin(turn), -np.cos(turn), -lean * np.cos(turn)], axis=1))
        # They all lie in one plane, and only what that cuts can be met: a fiftieth of the faces.
        over = ((self.lies_on.points - middle) @ (0, -lean, 1.0))[self.lies_on.faces]
        cut = self.lies_on.faces[(over.min(axis=1) < 1e-6) & (over.max(axis=1) > -1e-6)]
        far = first_hit(self.lies_on.points, cut, middle + AWAY_M * ways, -ways)
        return middle + np.where(np.isfinite(far) & (far < AWAY_M), AWAY_M - far, np.nan)[:, None] * ways

    def over_into_the_shoulders(self):
        """The middle of the neck where it goes over into the shoulders, going down from the head: `FLARE` times as wide as where it is thinnest."""
        axis, turn, rows = self.head - self.foot, 2 * np.pi * np.arange(24) / 24, []
        for high in self.head[2] - self.apart * np.arange(0, 2.8, 0.06):
            middle = self.foot + (high - self.foot[2]) / axis[2] * axis
            for _ in range(3):
                ring = self.round(middle, turn)
                middle = middle + (0, (ring[0, 1] + ring[12, 1]) / 2 - middle[1], 0)
            if np.isfinite(ring).all():
                rows.append((*middle, np.linalg.norm(ring - np.roll(ring, 1, axis=0), axis=1).sum(), (ring[6, 0] - ring[18, 0]) / 2))
            elif rows and high < self.foot[2]:
                break
        # Over where it is the least way round begins the jaw.
        rows = np.array(rows)
        rows = rows[rows[:, 3].argmin():]
        rows = rows[rows[:, 4].argmin():]
        wide = rows[:, 4] / rows[0, 4]
        after = max(int(np.argmax(wide >= FLARE)) if (wide >= FLARE).any() else len(rows) - 1, 1)
        share = np.clip((FLARE - wide[after - 1]) / max(wide[after] - wide[after - 1], 1e-9), 0, 1)
        return ((1 - share) * rows[after - 1] + share * rows[after])[:3]

    def before(self):
        """How much lower than its base (m) a plane through that meets the front, for each lean it may have: the drops and the leans."""
        leans, drops = np.linspace(0, 1.6, 17), []
        for lean in leans:
            # Several rays, for one alone may go through a gap in the torn edge of the skin, or between two faces.
            met = self.round(self.base, np.radians(np.linspace(-20, 20, 7)), lean)[:, 2]
            if not np.isfinite(met).any():
                break
            drops.append(self.base[2] - np.median(met[np.isfinite(met)]))
        return np.maximum.accumulate(drops), leans[:len(drops)]

    def over_the_small(self, places, sizes):
        """How much farther out balls have to lie so as to go over a bow and not through it: rising to it and falling from it little by little."""
        lift = np.zeros(len(places))
        if len(self.small):
            under = self.lies_on.nearest(places)[0]
            near = np.linalg.norm(under[:, None] - self.small, axis=2) < sizes[:, None] + 0.002
            lift = np.where(near, self.stands, 0).max(axis=1)
        return np.max([np.roll(lift, step) * (1 - abs(step) / 6) for step in range(-5, 6)], axis=0)


# ---- a string of pearls

def strain(places, apart, rounds):
    """Pulls the balls of a closed string together, or pushes them off each other, till each is `apart` from the next: two and two, in turns."""
    count = len(places)
    for _ in range(rounds):
        for first in (0, 1):
            one = np.arange(first, count, 2)
            two = (one + 1) % count
            step = places[two] - places[one]
            step *= 0.5 * (1 - apart[one] / np.sqrt(dot(step, step)))[:, None]
            places[one] += step
            places[two] -= step


def way_round(neck, low, count=72):
    """The line a string lies on (n x 3), from the front to the character's left and round: where the plane through the base of the neck at its sides and a
    place `low` metres under that in front meets the skin and the clothes. But no farther out than an oval through the front, the sides and the nape: over low
    shoulders the plane runs out on the flat beside the collar bones, and the string had corners there."""
    turn = 2 * np.pi * np.arange(count) / count
    # Under a neck that widens slowly the base lies low, and a steeper plane through it runs on inside of the chest: there the line lies lower as a whole.
    middle = neck.base - UP * max(0.0, low - neck.drops[-1])
    line = neck.round(middle, turn, np.interp(low, neck.drops, neck.leans))
    there = np.isfinite(line).all(axis=1)
    off = np.stack([np.interp(turn, turn[there], line[there, axis], period=2 * np.pi) for axis in range(3)], axis=1) - middle
    far, quarter = np.linalg.norm(off[:, :2], axis=1), count // 4
    before, behind, side = far[0], far[2 * quarter], min(far[quarter], far[3 * quarter])
    oval = ((np.abs(np.sin(turn)) / side) ** OVAL + (np.abs(np.cos(turn)) / np.where(np.cos(turn) > 0, before, behind)) ** OVAL) ** (-1 / OVAL)
    # In the plane, towards the middle: that is into the body, and what puts the balls on it lifts it out there, higher up on the slope.
    return middle + np.minimum(1, oval / far)[:, None] * off


def strung(neck, shares, low):
    """How a closed string of balls lies round the base of a neck: their middles (n x 3), the first one before, and their radii. `shares`: how big each of them
    is, of the sum of all (their sum is a half); they get as big as the way round asks for, each as far from the next as both are thick."""
    count, more, among = len(shares), 0.0, None
    sizes, lift, before = 0.4 * shares, np.zeros(count), 2 * np.pi * np.arange(count) / count
    for _ in range(7):
        path = way_round(neck, low + more)
        off = np.interp(2 * np.pi * np.arange(len(path)) / len(path), before, sizes + lift, period=2 * np.pi)
        # A little taut: it goes straight over a hollow beside a collar bone or a cord of the neck, and over what is smaller than its balls.
        for number in range(12):
            path = 0.5 * path + 0.25 * (np.roll(path, 1, axis=0) + np.roll(path, -1, axis=0))
            among = neck.lies_on.candidates(path) if number % 4 == 0 else among
            _, out, far, _, _ = neck.lies_on.nearest(path, among)
            path += out * (np.clip(far, off, off + 0.002) - far)[:, None]
        steps = np.linalg.norm(np.roll(path, -1, axis=0) - path, axis=1)
        gone, apart = np.concatenate([[0], np.cumsum(steps)]), shares + np.roll(shares, -1)
        at = np.concatenate([[0], np.cumsum(apart[:-1])]) * steps.sum()
        places = np.stack([np.interp(at, gone, np.append(path[:, axis], path[0, axis])) for axis in range(3)], axis=1)
        sizes = np.linalg.norm(places - np.roll(places, -1, axis=0), axis=1).sum() * shares
        lift = neck.over_the_small(places, sizes)
        # Balls lie on the line and not in it: on a flat chest that puts them higher. Half of what is missing at a time, for under the last of the planes the line sinks twice as
        # fast as it is asked to: with all of it at once Bia's went past the right place, to where her neckline cuts the chest off and lines are high again.
        more = np.clip(more + 0.5 * (low - (neck.base[2] - places[0, 2])), 0, 0.03)
    for _ in range(20):
        strain(places, sizes + np.roll(sizes, -1), 2)
        _, out, far, _, _ = neck.lies_on.nearest(places)
        places += out * np.maximum(sizes + lift - far, 0)[:, None]
    return places, sizes


def string(neck, style):
    """A string of pearls about a neck (`Neck`), in metres, as `Pieces.made` gives it, one piece a pearl. `at` is the middle of each and `size` how
    big it is, `on` the three points it lies between (their numbers, those of the cloth after those of the skin), `shares` how near it is to each and
    `off` how far it is from there. The last piece is the thread; `of` says which pearl each point goes with."""
    count = style["pearls"]
    shares = 1 + style["bigger"] * np.cos(2 * np.pi * np.arange(count) / count)
    places, sizes = strung(neck, shares / (2 * shares.sum()), style["low"] * neck.apart)
    _, out, far, face, near = neck.lies_on.nearest(places)
    pieces, cells = Pieces(), cells_of(style)
    for number, (place, size, way) in enumerate(zip(places, sizes, out)):
        # Its light is painted round one end, which looks up and away from the skin.
        light = unit(way + 0.7 * UP + (0, -0.3, 0))
        side = unit(crossed(UP, light) if abs(light[2]) < 0.98 else np.array([1.0, 0, 0]))
        cell = cells[-1 if "every" in style and number % style["every"] == 0 else 0]
        pieces.add(*pebble(place, np.stack([side, crossed(light, side), light]), (size, size, size), cell, turns=style["sides"], rows=4, laid=True))
    pieces.add(*tube(places, out, THREAD_M, THREAD_M, (0, 0, 0.06, 0.06), sides=3, closed=True))
    made = pieces.made()
    made.at, made.size, made.on, made.shares, made.off, made.of = places, sizes, neck.lies_on.faces[face], near, far, made.piece.copy()
    made.of[made.piece == count] = np.repeat(np.arange(count), 3)
    made.found = f"{count} pearls of {2000 * sizes.min():.0f} to {2000 * sizes.max():.0f} mm, {100 * 2 * sizes.sum():.0f} cm long"
    return made


# ---- a string in motion

def taken(places, held, moves):
    """Where bones take places (n x 3): `held`, how much of each place each bone holds (n x bones), and `moves`, how each bone went from its rest
    (bones x 4 x 4). And how each place turned (n x 3 x 3)."""
    went = np.einsum("nb,bij->nij", held, moves)
    return np.einsum("nij,nj->ni", went[:, :3, :3], places) + went[:, :3, 3], went[:, :3, :3]


def eased(held, reach=2, most=4):
    """What the bones hold of the balls of a closed string (n x bones), made even along it, `reach` balls each way: the skin over a shoulder goes
    with the shoulder and that beside it with the neck, and there two balls parted. Only the `most` that hold a ball most, as the file has room for."""
    held = held / held.sum(axis=1, keepdims=True)
    held = sum((reach + 1 - abs(step)) * np.roll(held, step, axis=0) for step in range(-reach, reach + 1))
    held = np.where(held < np.sort(held, axis=1)[:, -most:].min(axis=1, keepdims=True), 0, held)
    return held / held.sum(axis=1, keepdims=True)


def settled(places, sizes, surface, off, rounds=24):
    """How a string lies that the skin took along: that stretches, and a string slips over it till each ball is again as far from the next as both
    are thick, and as far `off` what it lies on as it was."""
    places, among = places.copy(), None
    for number in range(rounds):
        strain(places, sizes + np.roll(sizes, -1), 5)
        if number % 8 == 0:
            among = surface.candidates(places)
        _, out, far, _, _ = surface.nearest(places, among)
        places += out * (np.clip(far, off, off + 0.002) - far)[:, None]
    return places


def worn(made, surface, held, share, poses):
    """Puts the balls of a string (`string`) to where they have to be at rest for it to lie even in the `poses` its wearer is seen in, each (how much
    it counts, how each bone went from its rest). `surface` is what it lies on, whose points the bones hold by `held`; the balls they hold by `share`."""
    off, (used, corners) = np.minimum(made.off, made.size + 0.004), np.unique(surface.faces, return_inverse=True)
    turns, steps = np.zeros((len(made.at), 3, 3)), np.zeros((len(made.at), 3))
    for much, moves in poses:
        under = Surface(taken(surface.points[used], held[used], moves)[0], corners.reshape(-1, 3))
        there, turned = taken(made.at, share, moves)
        # How far it slipped there, turned back to the rest: the mean of that over the poses, in the sense of least squares.
        steps += much * np.einsum("nji,nj->ni", turned, settled(there, made.size, under, off) - there)
        turns += much * np.einsum("nji,njk->nik", turned, turned)
    if len(poses):
        step = np.linalg.solve(turns, steps[..., None])[..., 0]
        made.at, made.points = made.at + step, made.points + step[made.of]
    return made


# ---- on the ears

def round_about(face, place, far):
    """The skin of a head (`toon_worn.Face`) as far round a place as this and a little farther, as a `Surface`: about what lies nearest there it says the same as all of the
    head, and ten times as fast."""
    near = dot(face.points - place, face.points - place) < (far + 0.25) ** 2
    return Surface(face.points, face.faces[near[face.faces].any(axis=1)])


def lobe(face, hand, ahead=0.0):
    """The lobe of an ear of a head (`toon_worn.Face`), the character's left (`hand` 1) or right (-1): the place on its outer side where one wears
    a jewel, and the way out of it there, counted as `Face` counts. A ring goes through near the edge, a stud sits on the face of the lobe: `ahead`, how far
    from there (0) towards where the lobe grows from the cheek (1)."""
    # Both ears at once: they are found a little apart, and one jewel would hang lower than the other.
    ear = face.points[face.ear]
    low, tall = ear[:, 2].min(), np.ptp(ear[:, 2])
    near = ear[ear[:, 2] < low + 0.20 * tall]
    side = np.abs(near[:, 0])
    # What stands out farthest there is the lobe, and not the cheek it grows from. Its middle, between its lower edge and the hollow of the ear.
    outer = near[side > np.percentile(side, 40)]
    y, z = (outer[:, 1].min() + outer[:, 1].max()) / 2, low + 0.065 * tall
    y -= ahead * (y - near[:, 1].min())
    place = np.array([hand * (4.0 - first_hit(face.points, face.faces, [(hand * 4.0, y, z)], (-hand, 0, 0))[0]), y, z])
    out = round_about(face, place, 0.0).nearest(place[None])[1][0]
    return place, unit(out + np.array([hand * 0.5, 0, 0]))


def ear_by_map(spots, points):
    """Which points are of an ear, by where they lie on the map of the skin (`spots`, n x 2), on which the ears of everybody have the same places; None on
    another map. By the form of the head alone (`toon_hair_short.ears`) a small lobe that has grown to the cheek ended at the corner of the jaw, and Rosa's
    ring hung there in the air. `points` are counted from the place between the eyes, in distances between them."""
    from toon_body import EAR_REACH, EARS

    ear = np.min([np.linalg.norm(spots - middle, axis=1) for middle in EARS], axis=0) < EAR_REACH
    return ear if ear.sum() > 80 and np.abs(points[ear, 0]).min() > 0.5 else None


def on_both(face, style, one):
    """What `one` (the place on a lobe, the way out there, the hand) makes for both ears, in metres, as `Pieces.made` gives it, with `at`, the two
    places, and `of`, which of the two each point hangs on."""
    pieces, places = Pieces(), []
    for hand in (1, -1):
        place, out = lobe(face, hand, style.get("ahead", 0.0))
        pieces.add(*one(place, out, hand))
        places.append(face.middle + face.apart * place)
    made = pieces.made()
    made.points, made.at, made.of = face.middle + face.apart * made.points, np.array(places), made.piece
    return made


def pearls(face, style):
    """A pearl on each ear, sunk a little into the lobe."""
    size = style["size"]

    def one(place, out, hand):
        light = unit(out + 0.7 * UP + np.array([0, -0.7, 0]))
        side = unit(crossed(UP, light))
        return pebble(place + 0.62 * size * out, np.stack([side, crossed(light, side), light]), (size, size, size), (0, 0, 1, 1), turns=10, rows=6, laid=True)

    made = on_both(face, style, one)
    made.found = f"{2000 * face.apart * size:.0f} mm across"
    return made


def hoops(face, style):
    """A ring through each lobe, both alike. It hangs straight down, its front edge turned outwards as far as the neck leaves it room; or (`RINGS`) it swings out from
    the lobe besides, no more than it has to, and of the ways it may be turned it has the first that leaves it room."""
    size, thick, lobes = style["size"], style["thick"], [(*lobe(face, hand), hand) for hand in (1, -1)]
    # What is nearest to a place of a ring is no farther from that than the lobe is, and the lobe no farther than the ring is wide.
    skins = [round_about(face, place, 4 * size + thick) for place, _, _ in lobes]
    steps = style.get("steps", 18)
    turn = 2 * np.pi * np.arange(steps) / steps
    # Looked at closer than the ring is drawn where it may swing: what is nearest to the skin is a short piece right behind the lobe.
    finer = 2 * np.pi * np.arange(72) / 72 if "swing" in style else turn
    tried = {}

    def ring(place, out, hand, way, turn=turn):
        """The middle line of a ring, and the way its front edge looks. It goes through the middle of the lobe, whose outer side `place` is on."""
        turned, swung = np.radians(way)
        ahead = np.array([hand * np.sin(turned), -np.cos(turned), 0.0])
        down = np.cos(swung) * UP - np.sin(swung) * ahead
        return place - 0.5 * thick * out - down * size + size * (np.sin(turn)[:, None] * ahead + np.cos(turn)[:, None] * UP), ahead

    def fits(*way):
        """Whether the two have room, hanging so: how near the skin comes to what of them hangs free, away from where they go through the lobes."""
        free = np.cos(finer + np.radians(way[1])) < 0.65
        tried[way] = min(skin.nearest(ring(*one, way, finer)[0][free])[2].min() for skin, one in zip(skins, lobes)) - thick
        return tried[way] > style["room"]

    def chosen():
        if "swing" not in style:
            return next(((turned, 0) for turned in range(int(style["turn"]), -1, -5) if fits(turned, 0)), None)
        steps = range(0, int(style["swing"]) + 1, 4)
        for turned in style["turn"]:
            if fits(turned, steps[-1]):
                # The further out the more room: the least that is enough lies between one that is not and one that is.
                low, high = -1, len(steps) - 1
                while high - low > 1:
                    middle = (low + high) // 2
                    low, high = (low, middle) if fits(turned, steps[middle]) else (middle, high)
                return turned, steps[high]
        # A small one is not helped by it: along the neck it may have more room.
        return next(((turned, 0) for turned in (24, 12) if fits(turned, 0)), None)

    way = chosen() or max(tried, key=tried.get)

    def one(place, out, hand):
        path, ahead = ring(place, out, hand, way)
        return tube(path, crossed(ahead, UP), thick, thick, (0, 0, 1, 1), sides=style.get("sides", 4), closed=True)

    made = on_both(face, style, one)
    swung = f" and swung out by {way[1]}" if way[1] else ""
    made.found = f"{2000 * face.apart * (size + thick):.0f} mm across, turned {way[0]} degrees{swung}, {1000 * face.apart * tried[way]:.0f} mm off the skin"
    return made


# ---- their maps

def cells_of(style):
    """Where the colours of the pearls lie on the map: one over the whole of it, or two side by side."""
    return [(0, 0, 0.5, 1), (0.5, 0, 1, 1)] if "other" in style else [(0, 0, 1, 1)]


def pearl_map(made, style, size=128):
    """The colour map of a pearl (size x size x 3, sRGB, rows from the bottom): round the axis of the ball and up it. A soft light round its upper
    end, a cool sheen below that, and warm where the next pearl or the skin gives its light back."""
    out = np.zeros((size, size, 3))
    for cell, cloth in zip(cells_of(style), (style["cloth"], style.get("other"))):
        rows, columns, _, v = cell_grid(size, cell)
        cloth = np.asarray(cloth, float)
        sheen = np.asarray(style["sheen"], float) * (cloth / style["cloth"])
        around = np.exp(-((v - 0.46) / 0.20) ** 2)[..., None]
        light = np.exp(-((1 - v) / 0.15) ** 2)[..., None]
        ball = (cloth + (sheen - cloth) * 0.55 * around) * (1 - 0.16 * smooth_step(1 - v, 0.55, 1.0))[..., None] * (1, 0.985, 0.96)
        out[rows, columns] = ball + (1 - ball) * style["glint"] * light
    return np.clip(out, 0, 1)


def gold_map(made, style, size=128):
    """The colour map of a hoop: gold, twisted, so that the light on it runs round it (`twist` times); or smooth (0), a little lighter on both its sides."""
    _, _, u, v = cell_grid(size, (0, 0, 1, 1))
    gold, twist = np.asarray(style["cloth"], float), style.get("twist", 9)
    if not twist:
        return np.clip(gold * (1 + 0.08 * np.cos(2 * np.pi * (2 * v - 0.5)))[..., None], 0, 1)
    return np.clip(polished(gold, (v + twist * u) % 1, 0.25, 0.55, wide=0.17), 0, 1)


# How each kind is made, from a `Neck` or a `toon_worn.Face` and its style, and how it is painted, from what was made and the style.
KINDS = {"string": (string, pearl_map), "pearls": (pearls, pearl_map), "hoops": (hoops, gold_map)}


# ---- in the scene

# The moments of the clips a string has to lie even in, how far into each, and how much each counts: those one sees most of.
SEEN = {"idle": {0.0: 2}, "walk": {0.0: 1, 0.25: 1, 0.5: 1, 0.75: 1}, "talking": {0.3: 1, 0.7: 1}}
# How much a string goes along with the shoulders and the arms, against the skin it lies on: that is drawn out and pushed together there, and the string
# slips over it. All of it, and the pearls part by half of their size as somebody walks; none, and on a strong man they sink into the shoulder.
WITH_THE_ARMS = 0.6


def held_by(scene, objects, bones):
    """How much those bones hold of each point of these meshes, counted through all of them (points x bones, each of sum 1)."""
    table, start = np.zeros((sum(len(obj.data.vertices) for obj in objects), len(bones))), 0
    for obj in objects:
        column = {group.index: bones.index(group.name) for group in obj.vertex_groups if group.name in bones}
        for vertex in obj.data.vertices:
            for group in vertex.groups:
                if group.group in column:
                    table[start + vertex.index, column[group.group]] = group.weight
        start += len(obj.data.vertices)
    return table / np.maximum(table.sum(axis=1, keepdims=True), 1e-9)


def seen(scene, bones):
    """The poses of `SEEN` in the clips this character has, as `worn` asks for them."""
    import parle_clips
    from toon_body import bone_worlds

    world = np.array(scene.rig.matrix_world)
    unposed = [np.linalg.inv(world @ np.array(scene.rig.data.bones[bone].matrix_local)) for bone in bones]
    out = []
    for action in scene.actions():
        moments = SEEN.get(parle_clips.clip_name(action).lower(), {})
        first, last = action.frame_range
        worlds = bone_worlds(scene, action, first + (last - first) * np.array(list(moments)), set(bones)) if moments else {}
        out += [(much, np.stack([worlds[bone][number] @ back for bone, back in zip(bones, unposed)])) for number, much in enumerate(moments.values())]
    return out


def apply(scene):
    """The jewels a person came with go, and the same of ours come."""
    for style in styles_of(scene):
        put_on(scene, style)


def on_the_map(obj):
    """Where the points of a mesh lie on its map (n x 2; one of the places if a point has several, none is infinitely far)."""
    corner, uv = np.empty(len(obj.data.loops), np.int64), np.empty(2 * len(obj.data.loops))
    obj.data.loops.foreach_get("vertex_index", corner)
    obj.data.uv_layers.active.data.foreach_get("uv", uv)
    spots = np.full((len(obj.data.vertices), 2), np.inf)
    spots[corner] = uv.reshape(-1, 2)
    return spots


def put_on(scene, style):
    """One jewel, in the place of the old one."""
    from toon_hair_locks import take_off

    start, at, kind = time.time(), scene.marks(), style["kind"]
    make, paint = KINDS[kind]
    points, faces, weights = scene.points(scene.body), scene.triangles(scene.body)[0], None
    if kind == "string":
        joints, bones = scene.joints(), [bone.name for bone in scene.rig.data.bones]
        neck = Neck(points, faces, joints["Neck"], joints["Head"], at.unit, joined(scene, scene.garments) if scene.garments else None)
        made, held = make(neck, style), held_by(scene, [scene.body, *scene.garments], bones)
        share = (held[made.on] * made.shares[..., None]).sum(axis=1)
        share = eased(share * np.where(["Shoulder" in bone or "Arm" in bone for bone in bones], WITH_THE_ARMS, 1))
        made = worn(made, neck.lies_on, held, share, seen(scene, bones))
        weights = {bone: share[made.of, number] for number, bone in enumerate(bones) if share[:, number].any()}
    else:
        brows = scene.points(scene.brows)
        face = Face(points, faces, at.middle, at.unit, brows, brows, at.nose)
        # The ears of Rio were drawn anew by that map; those of the cast of before stay where they were found.
        ear = ear_by_map(on_the_map(scene.body), (points - at.middle) / at.unit) if getattr(scene, "who", None) else None
        if ear is not None:
            face.ear = ear[face.near]
        made = make(face, style)
    take_off(scene, [obj for obj in scene.worn if obj.name.startswith(OLD[kind])])
    name = NAMES[kind]
    obj = scene.add_mesh(name, made.points, made.faces, made.uv, scene.material(name.replace("Acc_", "Toon_"), roughness=style["roughness"], two_sided=False, shine=style["shine"]), weights)
    scene.write_map(obj, paint(made, style), name=f"{kind}-colour")
    if kind != "string":
        go_with_the_skin(scene, obj, made.at, made.of)
    scene.say(f"{name}: {made.triangles} triangles, {made.found} ({time.time() - start:.1f} s)")
