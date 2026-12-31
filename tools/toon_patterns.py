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


def spread_out(dice, shapes, gap=0.010, tries=90):
    """Places and turns in a square of 1 for things that are not round, so that none lies on another and none is far from its neighbours, also over the edges. Each of `shapes` is told as a
    few round spots along it, (right, up, radius) as it lies unturned. Each goes, of a few throws, where it has the least room that is still enough: they close up like birds on a wire, and
    what is left bare is as much here as there. One that finds no room is left out. Gives (number of the shape, place, turn) of those that did."""
    held, out = np.empty((0, 3)), []
    for number, spots in enumerate(shapes):
        spots = np.asarray(spots, float)
        at, turn = dice.random((tries, 2)), dice.uniform(0, 2 * np.pi, tries)
        c, s = np.cos(turn)[:, None], np.sin(turn)[:, None]
        places = at[:, None] + np.stack([c * spots[:, 0] - s * spots[:, 1], s * spots[:, 0] + c * spots[:, 1]], axis=-1)
        room = np.ones(tries)
        if len(held):
            away = np.abs(places[:, :, None] - held[None, None, :, :2]) % 1.0
            room = (np.linalg.norm(np.minimum(away, 1 - away), axis=-1) - spots[None, :, None, 2] - held[None, None, :, 2]).min(axis=(1, 2))
        good = np.flatnonzero(room >= gap)
        if len(good):
            # (The first few far from each other, the later ones where they just go.)
            best = good[room[good].argmax()] if number < 5 else good[np.argsort(room[good])[len(good) // 3]]
            held = np.concatenate([held, np.column_stack([places[best], spots[:, 2]])])
            out.append((number, at[best], turn[best]))
    return out


def in_turn(dice, inks, names, many):
    """A colour for each of so many things: all of them as often as the others, in no order."""
    return [inks[names[number]] for number in dice.permutation(np.arange(many) % len(names))]


def set_apart(dice, inks, names, placed, sorts):
    """A colour for each thing that `spread_out` laid (`placed`), of all colours as often in each sort (`sorts`, by the number of the shape), and, of those that are left, the one whose
    nearest others are the farthest off: two of one colour side by side run into one spot."""
    at, chosen, used = np.array([place for _, place, _ in placed]), [], {}
    first = dice.permutation(len(names))
    for number, (shape, place, _) in enumerate(placed):
        count = used.setdefault(sorts[shape], np.zeros(len(names)))
        gap = np.abs(at[:number] - place)
        away = np.linalg.norm(np.minimum(gap, 1 - gap), axis=1)
        clear = [min((far for far, other in zip(away, chosen) if other == colour), default=1.0) for colour in first]
        good = [colour if count[colour] <= count.min() + (0 if number > len(placed) - 4 else 1) else -1 for colour in first]
        best = first[int(np.argmax([some if colour >= 0 else -1.0 for some, colour in zip(clear, good)]))]
        chosen.append(best)
        count[best] += 1
    return [inks[names[colour]] for colour in chosen]


# ---- what lies on a cloth

def leaf(square, at, turn, long, wide, bend, colour, vein=None, ribs=0, blunt=0.8):
    """A leaf with its middle at `at`, pointing `turn` away from the right: pointed at both ends, bent to one side by `bend` of its length, a line in the colour
    `vein` down its middle and from there `ribs` finer ones to each side. The smaller `blunt` is, the nearer to its stalk it is the broadest."""
    box, right, up = square.around(at, 0.5 * long + abs(bend) * long + 0.5 * wide)
    along, across = right * np.cos(turn) + up * np.sin(turn) + 0.5 * long, up * np.cos(turn) - right * np.sin(turn)
    share = np.clip(along / long, 0.0, 1.0)
    off, half = across - bend * long * (np.sin(np.pi * share) - 2 / np.pi), 0.5 * wide * np.sin(np.pi * share ** blunt)
    # The sides run aslant: how far a place is from them is less than how far it is across the leaf.
    lean = bend * np.pi * np.cos(np.pi * share)
    taper = 0.5 * blunt * np.pi * wide / long * np.maximum(share, 0.02) ** (blunt - 1) * np.cos(np.pi * share ** blunt)
    far = np.maximum((np.abs(off) - half) / np.hypot(1.0, lean + np.sign(off) * taper), np.abs(along - 0.5 * long) - 0.5 * long)
    inside = cover(far, square.soft)
    square.paint(box, inside, colour)
    if vein is not None:
        middle = band(np.abs(off) / np.hypot(1.0, lean), 0.030 * wide * (1.5 - share), square.soft)
        if ribs:
            # They leave the middle aslant towards the tip and bend up to it, and end before the edge.
            step = long / (ribs + 1.0)
            beside = ring(along - 0.75 * np.abs(off) - 0.5 * off ** 2 / max(wide, 1e-9), 0.55 * step, step) / 1.3
            within = cover((np.abs(off) - 0.80 * half) / 1.0, square.soft) * (share > 0.10) * (share < 0.92)
            middle = np.maximum(middle, within * band(beside, 0.016 * wide, square.soft))
        square.paint(box, inside * middle, vein)


def placed_on(at, turn, right, up):
    """A place `right` and `up` on a thing that lies at `at`, turned."""
    return np.asarray(at) + np.array([np.cos(turn) * right - np.sin(turn) * up, np.sin(turn) * right + np.cos(turn) * up])


def grown(square, root, turn, long, wide, bend, colour, **more):
    """A leaf by its stalk: it grows out of the place `root` the way `turn`, and bends off to its left (`bend` over 0) or to its right."""
    # `leaf` lies about the middle of its bend: its two ends are as far beside it as this.
    leaf(square, placed_on(root, turn, 0.5 * long, 2 / np.pi * bend * long), turn, long, wide, bend, colour, **more)


def swallow(square, at, turn, size, colour):
    """A swallow in flight, `size` from wing to wing: a slim body, two narrow wings swept back, a tail in two points."""
    leaf(square, placed_on(at, turn, -0.03 * size, 0.0), turn, 0.52 * size, 0.125 * size, 0.0, colour, blunt=1.35)
    for side in (1, -1):
        # Each wing goes out and a little ahead, and sweeps back to its tip.
        grown(square, placed_on(at, turn, 0.06 * size, 0.0), turn + side * np.radians(104), 0.56 * size, 0.150 * size, side * 0.13, colour, blunt=0.62)
        grown(square, placed_on(at, turn, -0.14 * size, 0.0), turn + np.pi - side * np.radians(13), 0.31 * size, 0.055 * size, side * 0.06, colour, blunt=0.9)


def flower(square, at, size, turn, petal, middle, petals=5):
    """A flower of round petals, each with a darker fold towards the middle, which is of another colour."""
    box, right, up = square.around(at, size)
    step = 2 * np.pi / petals
    out, way = np.hypot(right, up), (np.arctan2(up, right) - turn + step / 2) % step - step / 2
    # All petals are as one, seen from the middle.
    x, y = out * np.cos(way), out * np.sin(way)
    wide = min(0.92 * 0.58 * np.sin(step / 2) + 0.02, 0.40)
    # A petal is a little broader than it is long.
    square.paint(box, cover(np.hypot((x - 0.58 * size) * 0.96, y) - wide * size, square.soft), petal)
    fold = np.maximum(np.abs(y) - 0.045 * size * np.clip((0.74 * size - x) / (0.5 * size), 0, 1), x - 0.72 * size)
    square.paint(box, cover(fold, square.soft) * (x > 0), 0.74 * petal)
    square.paint(box, cover(out - 0.21 * size, square.soft), middle)


def rosette(square, at, size, turn, dice, spot, heart):
    """A spot of a leopard: a heart a little darker than the coat, in an uneven ring that is broad here and thin there and stays open in one or two places."""
    box, right, up = square.around(at, 1.6 * size)
    x, y = right * np.cos(turn) + up * np.sin(turn), up * np.cos(turn) - right * np.sin(turn)
    out, way = np.hypot(x, y), np.arctan2(y, x)
    a, b, c = dice.uniform(0, 2 * np.pi, 3)
    edge = size * (1 + 0.14 * np.cos(2 * way) + 0.07 * np.cos(3 * way + a))
    square.paint(box, cover(out - 0.92 * edge, square.soft), heart)
    thick = size * np.clip(0.17 + 0.17 * np.cos(2 * way + b) + 0.12 * np.cos(3 * way + c), -0.05, 0.36)
    square.paint(box, cover(np.abs(out - 0.98 * edge) - thick, square.soft), spot)


# ---- the patterns

def promenade(square, inks, cut, steep=0.155):
    """Two waves over each other, as broad as what is between them."""
    turn = 2 * np.pi * square.u / square.wide
    level = 2 * square.v / square.wide + steep * np.sin(turn)
    # In the measure of the waves, from the edge of one; then in metres, square to the edge.
    far = ring(level, 0.25, 1.0) - 0.25
    square.colour = mixed(square.colour, inks["wave"], cover(far * square.wide / np.hypot(2.0, 2 * np.pi * steep * np.cos(turn)), square.soft))


def foliage(square, inks, cut, broad=11, slim=22, small=26):
    """Leaves in three colours that lie every way: broad ones with their ribs, slim ones that bend, and small ones where there is room between them."""
    dice, names = np.random.default_rng(cut.get("seed", 1)), ("leaf", "other", "third")
    kinds = []
    for many, long, wide, bend, ribs in ((broad, (0.27, 0.35), (0.40, 0.48), 0.06, 5), (slim, (0.20, 0.27), (0.22, 0.28), 0.13, 0), (small, (0.09, 0.13), (0.36, 0.44), 0.05, 0)):
        kinds += [(dice.uniform(*long), dice.uniform(*wide), bend * (-1) ** number, ribs) for number in range(many)]
    # (A bent leaf lies a little beside the line from end to end: its spots do as well.)
    shapes = [[(way * long, bend * long * (np.cos(np.pi * way) - 2 / np.pi), 0.50 * wide * long * np.sin(np.pi * (way + 0.5) ** 0.72)) for way in (-0.46, -0.33, -0.2, -0.05, 0.1, 0.25, 0.4)]
              for long, wide, bend, _ in kinds]
    placed = spread_out(dice, shapes, 0.006, 240)
    for (number, at, turn), colour in zip(placed, set_apart(dice, inks, names, placed, [ribs + round(100 * bend ** 2) for _, _, bend, ribs in kinds])):
        long, wide, bend, ribs = kinds[number]
        long = long * square.wide
        leaf(square, at * square.wide, turn, long, wide * long, bend, colour, 0.72 * colour, ribs, 0.72)


def slivers(square, inks, cut, alone=40, wings=12, birds=6):
    """Slim leaves by themselves, sprigs of three on a stalk and swallows in flight, small and in three colours, each with a little cloth round it."""
    dice, names = np.random.default_rng(cut.get("seed", 1)), ("leaf", "other", "third")
    # The birds first, which need the most room, and the single leaves into what is left.
    kinds = ["bird"] * birds + ["sprig"] * wings + ["leaf"] * alone
    sizes = [dice.uniform(*{"bird": (0.235, 0.275), "sprig": (0.190, 0.220), "leaf": (0.160, 0.215)}[kind]) for kind in kinds]
    spots = {"bird": ((0.12, 0.0, 0.10), (-0.14, 0.0, 0.10), (-0.36, 0.0, 0.08), (0.04, 0.22, 0.10), (0.04, -0.22, 0.10), (-0.08, 0.42, 0.07), (-0.08, -0.42, 0.07)),
             "sprig": ((-0.42, 0.0, 0.05), (-0.15, 0.0, 0.12), (0.14, 0.0, 0.14), (0.40, 0.0, 0.08), (0.10, 0.24, 0.10), (0.10, -0.24, 0.10)),
             # (Bent, as they are: the one half to the left, the other to the right.)
             "leaf": tuple((way, 0.12 * (np.cos(np.pi * way) - 2 / np.pi), 0.16 * np.sin(np.pi * (way + 0.5) ** 0.72)) for way in (-0.46, -0.33, -0.2, -0.05, 0.1, 0.25, 0.4))}
    shapes = [np.array(spots[kind]) * (1, (-1) ** number, 1) * size for number, (kind, size) in enumerate(zip(kinds, sizes))]
    placed = spread_out(dice, shapes, 0.008, 300)
    for (number, at, turn), colour in zip(placed, set_apart(dice, inks, names, placed, kinds)):
        at, size, side = at * square.wide, sizes[number] * square.wide, (-1) ** number
        if kinds[number] == "bird":
            swallow(square, at, turn, size, colour)
        elif kinds[number] == "leaf":
            leaf(square, at, turn, size, dice.uniform(0.33, 0.38) * size, side * 0.12, colour, blunt=0.72)
        else:
            root = placed_on(at, turn, -0.5 * size, 0.0)
            leaf(square, placed_on(at, turn, -0.2 * size, 0.0), turn, 0.6 * size, 0.045 * size, 0.0, colour)
            grown(square, placed_on(root, turn, 0.42 * size, 0.0), turn, 0.60 * size, 0.23 * size, side * 0.05, colour, blunt=0.72)
            for way, start in ((1, 0.20), (-1, 0.27)):
                grown(square, placed_on(root, turn, start * size, 0.0), turn + way * np.radians(52), 0.46 * size, 0.18 * size, -way * 0.10, colour, blunt=0.72)


def chintz(square, inks, cut):
    """Flowers in three colours, big ones, smaller ones and buds, as close as they can lie, and leaves between them."""
    dice, scale = np.random.default_rng(cut.get("seed", 1)), cut.get("scale", 1.0)
    # The biggest first, the small ones fill what is left.
    many = 1 / scale ** 2
    sizes = np.concatenate([np.sort(dice.uniform(low, high, int(np.ceil(count * many))))[::-1] for low, high, count in ((0.098, 0.116, 9), (0.064, 0.080, 22), (0.030, 0.038, 40))]) * scale
    places, sizes = strewn(dice, sizes)
    places, sizes, turns = places * square.wide, sizes * square.wide, dice.uniform(0, 2 * np.pi, len(sizes))
    bud = 0.045 * scale * square.wide
    for at, size, turn in zip(places, sizes, turns):
        if size > bud:
            for way in turn + 0.6 + np.pi * np.arange(2):
                for aside in (-0.42, 0.42):
                    root = at + 0.62 * size * np.array([np.cos(way), np.sin(way)])
                    grown(square, root, way + aside, 0.95 * size, 0.40 * size, 0.06 * np.sign(aside), inks["leaf"], blunt=0.72)
    for at, size, turn, petal in zip(places, sizes, turns, in_turn(dice, inks, ("flower", "other", "third"), len(sizes))):
        flower(square, at, 1.02 * size, turn, petal, inks["middle"])


def tiedye(square, inks, cut, waves=2.3, most=12, knots=5):
    """Cloth tied in knots and dyed: rings of one colour after the other round each knot, ragged where the cloth was creased, that run out into soft clouds. Each colour is as much of the
    cloth as the others."""
    dice, steps = np.random.default_rng(cut.get("seed", 1)), np.arange(-most, most + 1)
    # A sum of waves that all go into the square whole, the short ones weak: so it has no seam, and is the same however many points there are.
    waves = (dice.standard_normal((len(steps), len(steps), 2)) @ (1, 1j)) * np.exp(-(steps[:, None] ** 2 + steps ** 2) / (2 * waves ** 2))
    every = np.zeros(square.u.shape, complex)
    every[np.ix_(steps, steps)] = waves
    clouds = np.fft.ifft2(every).real
    clouds /= clouds.std()
    places, sizes = strewn(dice, np.linspace(0.30, 0.17, knots), 60)
    height = clouds
    for at, size in zip(places, sizes):
        right, up = ((way / square.wide - middle + 0.5) % 1.0 - 0.5 for way, middle in ((square.u, at[0]), (square.v, at[1])))
        out, way = np.hypot(right, up), np.arctan2(up, right)
        # The creases run out from the knot, the rays of one ring as those of the next: they are what makes it look tied and not printed.
        rays = sum(much * np.sin(count * way + turn) for count, much, turn in zip(dice.integers(5, 24, 5), (0.9, 0.7, 0.5, 0.45, 0.35), dice.uniform(0, 2 * np.pi, 5)))
        here = eased((1.25 * size - out) / (0.55 * size))
        rings = 1.7 * np.cos(2 * np.pi * (out * (1 + 0.075 * rays * eased(out / (0.35 * size)))) / (0.62 * size))
        height = height * (1 - here) + here * (rings + 0.35 * clouds)
    height = height.ravel()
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


def leopard(square, inks, cut, big=20, middle=24, small=40):
    """Open uneven rings, big and small, and little full spots between them; none like the other."""
    dice = np.random.default_rng(cut.get("seed", 3))
    sizes = np.concatenate([np.sort(dice.uniform(low, high, many))[::-1] for low, high, many in ((0.078, 0.092, big), (0.054, 0.066, middle), (0.022, 0.032, small))])
    places, sizes = strewn(dice, sizes, 60)
    for at, size in zip(places, sizes):
        at, turn = at * square.wide, dice.uniform(0, 2 * np.pi)
        if size > 0.040:
            rosette(square, at, 0.72 * size * square.wide, turn, dice, inks["spot"], inks["heart"])
        else:
            leaf(square, at, turn, 2.1 * size * square.wide, 1.25 * size * square.wide, 0.10, inks["spot"], blunt=0.85)


def confetti(square, inks, cut, big=15, middle=22, small=46):
    """Round spots of three sizes thrown over the cloth, the big and the small ones of one colour and those between of another: dots for a party, where rows of them all alike look printed by a machine."""
    dice = np.random.default_rng(cut.get("seed", 5))
    sizes = np.concatenate([np.sort(dice.uniform(low, high, many))[::-1] for low, high, many in ((0.046, 0.054, big), (0.030, 0.036, middle), (0.012, 0.016, small))])
    places, sizes = strewn(dice, sizes * 1.7, 90)
    for at, size in zip(places, sizes / 1.7):
        box, right, up = square.around(at * square.wide, 1.3 * size * square.wide)
        square.paint(box, cover(np.hypot(right, up) - size * square.wide, square.soft), inks["fleck" if 0.025 < size < 0.040 else "dot"])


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
    "confetti": SimpleNamespace(draw=confetti, colours=("dot", "fleck"), repeat=0.15),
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


# By how many degrees the prints that lie strewn are turned on the cloth.
ASKEW = 27.0


def woven(pattern, colours, cut=None, fine=FINE):
    """The cloth of a garment as its painter wants it: what gives its colour at places (u, v) in metres."""
    picture, wide = tile(pattern, colours, cut, fine), (cut or {}).get("repeat", PATTERNS[pattern].repeat)
    if pattern in ("slivers", "foliage", "chintz", "leopard"):
        # Printed askew, and from no flower or bird in the middle: with its rows upright the same bird sat in a column down the middle of the chest, and both halves looked like mirrors of each other.
        turn = np.radians(ASKEW)
        return lambda u, v: laid(picture, wide, np.cos(turn) * u - np.sin(turn) * v + 0.31 * wide, np.sin(turn) * u + np.cos(turn) * v + 0.17 * wide)
    return lambda u, v: laid(picture, wide, u, v)


# More of them, in files of their own (`toon_cloths_<what>.py`), that put theirs into PATTERNS as they are read.
for _more in sorted(Path(__file__).resolve().parent.glob("toon_cloths_*.py")):
    importlib.import_module(_more.stem)
