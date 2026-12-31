"""
    License information: data/licenses/makehuman_license.txt

    Cloths with a pattern all over, for the clothes step (`toon_clothes`): the waves of the promenade of Copacabana, leaves, slivers like petals or birds far
    away, the big flowers of chintz, tie-dye, stripes, checks, dots and the spots of a leopard. Numpy alone: no picture is read, all is drawn by rule.

    A pattern is one square that goes on at every side where it ends at the other. `tile` draws it, `laid` says what colour a cloth of it has at places in metres,
    and `woven` does both for who paints a garment:

        weave = woven(garment["pattern"], garment["colours"], garment.get("cut"), sheet.scale)
        sheet.colour[part.box] = weave(part.u, part.v + lifted(sheet, part))

    so that it lies level on who stands and runs on over a seam wherever the two pieces do. The colours are red, green and blue, 0..255, each under its name: `cloth`
    and those `PATTERNS` tells of.

    A colour may have any other number of values as well, if all have as many. The painters only mix colours and darken them, so with (255, 0, 0, 0) for the cloth,
    (0, 255, 0, 0) for the next and so on one gets how much of each lies where, its shade in it, and any other colours are one sum from there: `shares @ colours`.

    In `cut` may be

        repeat   how wide the square is, in metres
        seed     another throw of the leaves, the slivers, the flowers, the clouds or the spots
        order    of stripes: (name of the colour, how broad it is against the others), from the left to the right, or from below up if they lie (`level`)
        scale    of flowers: how big they are, 1 is usual
"""
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toon_tailor import cover, eased, mixed  # noqa: E402

# How many points the map of a garment has in a metre of cloth, if nobody says: a top has some 1200. The square has `OVER` times as many, so that nothing is lost
# where the points of the map fall between its own; its edges are as soft as one point of the map.
FINE, OVER = 1200, 2


class Square:
    """One repeat while it is drawn: `wide` metres, `count` points of `px` metres each way, all of the colour of the cloth at first (rows from below up)."""

    def __init__(self, wide, fine, cloth):
        self.wide, self.soft, self.count = wide, 1.0 / fine, max(int(round(wide * fine * OVER)), 32)
        self.px = wide / self.count
        middles = (np.arange(self.count) + 0.5) * self.px
        self.u, self.v = np.meshgrid(middles, middles)
        self.colour = np.broadcast_to(cloth, self.u.shape + np.shape(cloth)).astype(np.float32)

    def around(self, at, reach):
        """The points up to `reach` from a place, on over the edges of the square: which ones they are, and how far to the right of the place and up from it."""
        first = [int(np.floor((way - reach) / self.px)) for way in at]
        steps = np.arange(min(int(np.ceil(2 * reach / self.px)) + 1, self.count))
        right, up = ((start + steps + 0.5) * self.px - way for start, way in zip(first, at))
        return np.ix_((first[1] + steps) % self.count, (first[0] + steps) % self.count), right[None], up[:, None]

    def paint(self, box, share, colour):
        self.colour[box] = mixed(self.colour[box], colour, share)


def ring(along, middle, wide):
    """How far places are from `middle` and from all that repeats it every `wide`."""
    return np.abs((along - middle + wide / 2) % wide - wide / 2)


def band(far, half, soft):
    """How much of a point is within `half` of a line, from how far its middle is from the line: true also of a line thinner than the point."""
    return cover(far - half, soft) - cover(far + half, soft)


def strewn(dice, sizes, tries=30):
    """Places in a square of 1 for round things of these sizes, so that none lies on another, also over the edges: each goes where a few throws leave it the
    most room, and is left out if none leaves it enough. The places, and the sizes of those that found one."""
    places, kept = np.empty((0, 2)), []
    for size in sizes:
        throws, room = dice.random((tries, 2)), np.ones(tries)
        if len(kept):
            gap = np.abs(throws[:, None] - places[None])
            room = (np.linalg.norm(np.minimum(gap, 1 - gap), axis=2) - size - np.array(kept)).min(axis=1)
        if room.max() >= 0:
            places, kept = np.concatenate([places, throws[[room.argmax()]]]), kept + [size]
    return places, np.array(kept)


def in_turn(dice, inks, names, many):
    """A colour for each of so many things: all of them as often as the others, in no order."""
    return [inks[names[number]] for number in dice.permutation(np.arange(many) % len(names))]


# ---- what lies on a cloth

def leaf(square, at, turn, long, wide, bend, colour, vein=None):
    """A leaf with its middle at `at`, pointing `turn` away from the right: pointed at both ends, bent to one side by `bend` of its length, a line in the colour
    `vein` down its middle."""
    box, right, up = square.around(at, 0.5 * long + abs(bend) * long + 0.5 * wide)
    along, across = right * np.cos(turn) + up * np.sin(turn) + 0.5 * long, up * np.cos(turn) - right * np.sin(turn)
    share = np.clip(along / long, 0.0, 1.0)
    off, half = across - bend * long * (np.sin(np.pi * share) - 2 / np.pi), 0.5 * wide * np.sin(np.pi * share ** 0.8)
    # The sides run aslant: how far a place is from them is less than how far it is across the leaf.
    lean = bend * np.pi * np.cos(np.pi * share)
    taper = 0.4 * np.pi * wide / long * np.maximum(share, 0.02) ** -0.2 * np.cos(np.pi * share ** 0.8)
    far = np.maximum((np.abs(off) - half) / np.hypot(1.0, lean + np.sign(off) * taper), np.abs(along - 0.5 * long) - 0.5 * long)
    inside = cover(far, square.soft)
    square.paint(box, inside, colour)
    if vein is not None:
        square.paint(box, inside * band(np.abs(off) / np.hypot(1.0, lean), 0.045 * wide, square.soft), vein)


def flower(square, at, size, turn, petal, middle):
    """Six round petals, darker towards the middle, which is of another colour."""
    box, right, up = square.around(at, size)
    out, way = np.hypot(right, up), (np.arctan2(up, right) - turn + np.pi / 6) % (np.pi / 3) - np.pi / 6
    # All petals are as one, seen from the middle.
    petals = lambda far, wide: np.hypot(out * np.cos(way) - far * size, out * np.sin(way)) - wide * size
    for far, colour in ((petals(0.52, 0.42), petal), (petals(0.50, 0.16), 0.72 * petal), (out - 0.27 * size, middle)):
        square.paint(box, cover(far, square.soft), colour)


def rosette(square, at, size, turn, squash, arcs, spot, heart):
    """A spot of a leopard: a heart a little darker than the coat, in an open ring of short strokes (`arcs`: the middle of each, half its length, half its breadth)."""
    box, right, up = square.around(at, 1.4 * size)
    x, y = right * np.cos(turn) + up * np.sin(turn), (up * np.cos(turn) - right * np.sin(turn)) / squash
    square.paint(box, cover(np.hypot(x, y) - 0.86 * size, square.soft), heart)
    for middle, half, thick in arcs:
        near = middle + np.clip((np.arctan2(y, x) - middle + np.pi) % (2 * np.pi) - np.pi, -half, half)
        square.paint(box, cover(np.hypot(x - 0.96 * size * np.cos(near), y - 0.96 * size * np.sin(near)) - thick * size, square.soft), spot)


# ---- the patterns

def promenade(square, inks, cut, steep=0.155):
    """Two waves over each other, as broad as what is between them."""
    turn = 2 * np.pi * square.u / square.wide
    level = 2 * square.v / square.wide + steep * np.sin(turn)
    # In the measure of the waves, from the edge of one; then in metres, square to the edge.
    far = ring(level, 0.25, 1.0) - 0.25
    square.colour = mixed(square.colour, inks["wave"], cover(far * square.wide / np.hypot(2.0, 2 * np.pi * steep * np.cos(turn)), square.soft))


def foliage(square, inks, cut, many=46):
    """Leaves in three colours that lie every way."""
    dice = np.random.default_rng(cut.get("seed", 1))
    places, _ = strewn(dice, np.zeros(many), 12)
    for number, (at, colour) in enumerate(zip(places, in_turn(dice, inks, ("leaf", "other", "third"), many))):
        long = dice.uniform(0.16, 0.26) * square.wide
        leaf(square, at * square.wide, dice.uniform(0, 2 * np.pi), long, dice.uniform(0.22, 0.34) * long, 0.18 * (-1) ** number, colour, 0.72 * colour)


def slivers(square, inks, cut, alone=24, wings=9, birds=6):
    """Small slivers in three colours, pointed at both ends and full on one side: most of them by themselves, some in twos that spread like wings, a few a bird
    with its tail."""
    dice, names = np.random.default_rng(cut.get("seed", 1)), ("leaf", "other", "third")
    # A few throws a place and not many: here and there two of them meet, and there is bare cloth, as on one that is printed.
    places, _ = strewn(dice, np.zeros(alone + wings + birds), 6)
    # Each colour has as many of every kind.
    colours = [colour for many in (alone, wings, birds) for colour in in_turn(dice, inks, names, many)]
    for number, (at, colour) in enumerate(zip(places, colours)):
        turn, spread, first = dice.uniform(0, 2 * np.pi), dice.uniform(0.5, 1.2), dice.uniform(0.15, 0.245) * square.wide
        count = 1 + (number >= alone) + (number >= alone + wings)
        # Which way each goes from the place, on which side it is full, how long it is against the first.
        for way, side, much in ((turn - spread, 1, 1.0), (turn + spread, -1, 0.85), (turn + np.pi, 1, 0.6))[:count]:
            long = much * first
            wide = dice.uniform(0.26, 0.36) * long
            bend = side * dice.uniform(0.5, 0.8) * wide / long
            along, across = 0.5 * long, 2 / np.pi * bend * long
            middle = np.array([along * np.cos(way) - across * np.sin(way), along * np.sin(way) + across * np.cos(way)])
            leaf(square, at * square.wide + middle, way, long, wide, bend, colour)


def chintz(square, inks, cut):
    """Big flowers in three colours, as close as they can lie, and leaves between them."""
    dice, scale = np.random.default_rng(cut.get("seed", 1)), cut.get("scale", 1.0)
    # The biggest first, the small ones fill what is left.
    places, sizes = strewn(dice, np.sort(dice.uniform(0.050, 0.082, int(90 / scale ** 2)))[::-1] * scale)
    places, sizes, turns = places * square.wide, sizes * square.wide, dice.uniform(0, 2 * np.pi, len(sizes))
    for at, size, turn in zip(places, sizes, turns):
        for way in turn + 0.6 + np.pi / 2 * np.arange(4):
            leaf(square, at + 0.95 * size * np.array([np.cos(way), np.sin(way)]), way, 0.95 * size, 0.44 * size, 0.0, inks["leaf"])
    for at, size, turn, petal in zip(places, sizes, turns, in_turn(dice, inks, ("flower", "other", "third"), len(sizes))):
        flower(square, at, size, turn, petal, inks["middle"])


def tiedye(square, inks, cut, waves=4.2, most=12):
    """Clouds that go over from one colour into the next, each as much of the cloth as the others."""
    dice, steps = np.random.default_rng(cut.get("seed", 1)), np.arange(-most, most + 1)
    # A sum of waves that all go into the square whole, the short ones weak: so it has no seam, and is the same however many points there are.
    waves = (dice.standard_normal((len(steps), len(steps), 2)) @ (1, 1j)) * np.exp(-(steps[:, None] ** 2 + steps ** 2) / (2 * waves ** 2))
    every = np.zeros(square.u.shape, complex)
    every[np.ix_(steps, steps)] = waves
    height = np.fft.ifft2(every).real.ravel()
    share = np.empty(len(height))
    share[np.argsort(height, kind="stable")] = np.arange(len(height)) / len(height)
    colours = np.array([inks[name] for name in ("cloth", "leaf", "other", "third")])
    step = share.reshape(every.shape) * (len(colours) - 1)
    under = step.astype(int)
    square.colour = mixed(colours[under], colours[under + 1], eased(step - under))


def stripes(square, inks, cut):
    """In the `order` told, or all colours as broad as each other."""
    order = cut.get("order") or [(name, 1) for name in ("cloth", "stripe", "other") if name in inks]
    ends = np.cumsum([0.0] + [broad for _, broad in order])
    ends *= square.wide / ends[-1]
    along = square.v if cut.get("level") else square.u
    # What is between two of them is of these two alone, and not of the cloth under them.
    shares = np.stack([band(ring(along, (low + high) / 2, square.wide), (high - low) / 2, square.soft) for low, high in zip(ends, ends[1:])], axis=-1)
    square.colour = shares / shares.sum(axis=-1, keepdims=True) @ np.array([inks[name] for name, _ in order])


def checks(square, inks, cut):
    """Broad bands up and across, darkest or lightest where they cross, and a thin line down the middle of the cloth between them."""
    along = (square.u, square.v)
    at = lambda way, middle, half: band(ring(way, middle * square.wide, square.wide), half * square.wide, square.soft)
    square.colour = mixed(square.colour, inks["stripe"], sum(at(way, 0.25, 0.25) for way in along) / 2)
    square.colour = mixed(square.colour, inks["line"], np.maximum(*(at(way, 0.75, 1 / 64) for way in along)))


def dots(square, inks, cut):
    """Round ones, every other row moved on by half a step."""
    far = np.minimum(*(np.hypot(ring(square.u, at, square.wide), ring(square.v, at, square.wide)) for at in (0.0, square.wide / 2)))
    square.colour = mixed(square.colour, inks["dot"], cover(far - 0.17 * square.wide, square.soft))


def leopard(square, inks, cut, many=90):
    """Open rings of three strokes, none like the other."""
    dice = np.random.default_rng(cut.get("seed", 3))
    places, _ = strewn(dice, np.full(many, 0.049), 60)
    for at in places:
        arcs = [(middle + dice.uniform(-0.15, 0.15), half + dice.uniform(-0.12, 0.12), dice.uniform(0.22, 0.29))
                for middle, half in ((1.05, 0.60), (3.20, 0.58), (5.20, 0.50))]
        size, turn, squash = dice.uniform(0.034, 0.046) * square.wide, dice.uniform(0, 2 * np.pi), dice.uniform(0.72, 0.95)
        rosette(square, at * square.wide, size, turn, squash, arcs, inks["spot"], inks["heart"])


# Each by its word: what draws it, the colours it asks for besides `cloth` (stripes may have a third, `other`), and how wide it is if nobody says.
PATTERNS = {
    "promenade": SimpleNamespace(draw=promenade, colours=("wave",), repeat=0.08),
    "foliage": SimpleNamespace(draw=foliage, colours=("leaf", "other", "third"), repeat=0.14),
    "slivers": SimpleNamespace(draw=slivers, colours=("leaf", "other", "third"), repeat=0.14),
    "chintz": SimpleNamespace(draw=chintz, colours=("flower", "other", "third", "leaf", "middle"), repeat=0.10),
    "tiedye": SimpleNamespace(draw=tiedye, colours=("leaf", "other", "third"), repeat=0.16),
    "stripes": SimpleNamespace(draw=stripes, colours=("stripe",), repeat=0.07),
    "checks": SimpleNamespace(draw=checks, colours=("stripe", "line"), repeat=0.05),
    "dots": SimpleNamespace(draw=dots, colours=("dot",), repeat=0.03),
    "leopard": SimpleNamespace(draw=leopard, colours=("spot", "heart"), repeat=0.13),
}


# ---- for the clothes

def tile(pattern, colours, cut=None, fine=FINE):
    """One repeat of a pattern as a picture (points x points x 3, or as many as the colours have values, 0..1, rows from below up), for a map with `fine` points in
    a metre of cloth. It is `repeat` of the cut wide."""
    about, cut = PATTERNS[pattern], cut or {}
    missing = [name for name in ("cloth",) + about.colours if name not in colours]
    if missing:
        raise SystemExit(f"{pattern}: no colour for {', '.join(missing)}")
    inks = {name: np.array(colour, np.float32) / 255 for name, colour in colours.items()}
    square = Square(cut.get("repeat", about.repeat), fine, inks["cloth"])
    about.draw(square, inks, cut)
    return np.clip(square.colour, 0.0, 1.0).astype(np.float32)


def laid(picture, wide, u, v):
    """The colour of the cloth at places of it, metres to the right (`u`) and up (`v`), arrays of one shape: the squares, `wide` metres wide, lie side by side for
    ever."""
    count = len(picture)
    x, y = (np.asarray(way, float) / wide * count - 0.5 for way in (u, v))
    column, row = np.floor(x).astype(int), np.floor(y).astype(int)
    right, up = ((way - whole).astype(np.float32)[..., None] for way, whole in ((x, column), (y, row)))
    at = lambda one, other: picture[(row + one) % count, (column + other) % count]
    return (at(0, 0) * (1 - right) + at(0, 1) * right) * (1 - up) + (at(1, 0) * (1 - right) + at(1, 1) * right) * up


def woven(pattern, colours, cut=None, fine=FINE):
    """The cloth of a garment as its painter wants it: what gives its colour at places (u, v) in metres."""
    picture, wide = tile(pattern, colours, cut, fine), (cut or {}).get("repeat", PATTERNS[pattern].repeat)
    return lambda u, v: laid(picture, wide, u, v)


# More of them, in files of their own (`toon_cloths_<what>.py`), that put theirs into PATTERNS as they are read.
for _more in sorted(Path(__file__).resolve().parent.glob("toon_cloths_*.py")):
    importlib.import_module(_more.stem)
