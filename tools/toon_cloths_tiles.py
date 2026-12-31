"""
    License information: data/licenses/makehuman_license.txt

    More cloths with a pattern all over, for the looks of other cities (`toon_cities`), as `toon_patterns` has them and found by it: painted tiles, a mosaic of broken ones, the flower of a pavement, woven
    checks of three kinds, and small stitched signs on wool. All are drawn here by rule, after no picture and no maker's design.

      azulejo      a tile painted in `ink` and a paler `wash`, with a little of a `third` colour: a star of eight petals in the middle, a rosette where four tiles meet, and arcs between them
      trencadis    bits of broken tiles in four colours (`first` to `fourth`) with mortar of the colour of the cloth between them; `scale` how many there are
      panot        a flower of four round petals pressed into a square tile, lines of `ink` on the cloth
      houndstooth  the broken check of two colours, `stripe` on the cloth
      herringbone  a twill whose lines turn at every column, `stripe` on the cloth
      plaid        broad bands of `stripe` and of `other` both ways, and a thin `line`
      stitched     signs of a few crosses on plain wool, `first` and `second` by turns
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toon_patterns  # noqa: E402
from toon_tailor import cover, mixed  # noqa: E402


def ways_of(square):
    """Each place in shares of the tile, from its middle (-0.5..0.5), and how soft an edge is in that measure."""
    return square.u / square.wide - 0.5, square.v / square.wide - 0.5, square.soft / square.wide


def petals(x, y, count, far, long, broad, turn=0.0):
    """How far places are outside of `count` pointed petals round the origin, their middles `far` from it."""
    step = 2 * np.pi / count
    out, way = np.hypot(x, y), (np.arctan2(y, x) - turn + step / 2) % step - step / 2
    along, across = out * np.cos(way) - far, np.abs(out * np.sin(way))
    share = np.clip(along / long + 0.5, 0, 1)
    return np.maximum(across - broad * np.sin(np.pi * share) ** 0.8, np.abs(along) - long / 2)


def azulejo(square, inks, cut):
    x, y, soft = ways_of(square)
    lay = lambda far, colour, much=1.0: setattr(square, "colour", mixed(square.colour, inks[colour], much * cover(far, soft)))
    out = np.hypot(x, y)
    # From the nearest corner, where the quarters of four tiles make one rosette.
    a, b = 0.5 - np.abs(x), 0.5 - np.abs(y)
    corner = np.hypot(a, b)
    line = lambda far, half: np.abs(far) - half
    lay(np.maximum(corner - 0.300, 0.215 - corner), "wash")
    lay(line(corner - 0.305, 0.014), "ink")
    lay(line(corner - 0.205, 0.012), "ink")
    lay(petals(a, b, 8, 0.105, 0.150, 0.036), "ink")
    lay(corner - 0.040, "third" if "third" in inks else "wash")
    # The star in the middle: eight petals, each with a paler one in it, and a ring.
    lay(petals(x, y, 8, 0.140, 0.235, 0.050), "ink")
    lay(petals(x, y, 8, 0.145, 0.150, 0.022), "wash")
    lay(out - 0.058, "cloth")
    lay(out - 0.040, "third" if "third" in inks else "ink")
    # A bud on the middle of each side, between two rosettes.
    side = np.minimum(np.hypot(x, b), np.hypot(y, a))
    lay(side - 0.050, "ink")
    lay(side - 0.024, "cloth")
    # The joint between the tiles.
    joint = np.minimum(a, b)
    square.colour = square.colour * (1 - 0.16 * cover(joint - 0.007, soft))[..., None]


def trencadis(square, inks, cut):
    dice, many = np.random.default_rng(cut.get("seed", 5)), int(round(44 * cut.get("scale", 1.0)))
    places, _ = toon_patterns.strewn(dice, np.full(many, 0.30 / np.sqrt(many)), 60)
    x, y, soft = square.u / square.wide, square.v / square.wide, square.soft / square.wide
    first, own = np.full(x.shape, 9.0), np.zeros(x.shape, int)
    at = np.zeros((2,) + x.shape)
    beside = []
    for number, (px, py) in enumerate(places):
        right, up = (x - px + 0.5) % 1 - 0.5, (y - py + 0.5) % 1 - 0.5
        far = np.hypot(right, up)
        beside.append((far, right, up))
        near = far < first
        own, first = np.where(near, number, own), np.where(near, far, first)
        at = np.where(near, (right, up), at)
    # How far each place is from the straight edge to the next bit.
    edge = np.full(x.shape, 9.0)
    for number, (far, right, up) in enumerate(beside):
        apart = np.hypot(at[0] - right, at[1] - up)
        with np.errstate(divide="ignore", invalid="ignore"):
            there = (far ** 2 - first ** 2) / (2 * apart)
        edge = np.where(own == number, edge, np.minimum(edge, np.where(apart > 1e-9, there, 9.0)))
    names = ("first", "second", "third", "fourth")
    shares = np.array(cut.get("order") or (3, 2, 2, 1), float)
    of = np.repeat(np.arange(4), np.ceil(shares / shares.sum() * len(places)).astype(int))[:len(places)]
    colours = np.array([inks[names[one]] for one in dice.permutation(of)]) * dice.choice((0.88, 0.94, 1.0, 1.0), (len(places), 1))
    # No bit lies quite level: the half away from the light is a little darker.
    glazed = colours[own] * (1 - 0.14 * np.clip((at[0] - at[1]) * 6, 0, 1))[..., None]
    square.colour = mixed(square.colour, glazed.astype(np.float32), cover(0.0105 - edge, soft))


def panot(square, inks, cut):
    x, y, soft = ways_of(square)
    ink, line = inks["ink"], lambda far, half: cover(np.abs(far) - half, soft)
    a, b = np.abs(x), np.abs(y)
    out = np.hypot(x, y)
    # Four petals as one line round them, a ring in each, the bud in the middle, and a ring round all of it.
    flower_ = np.hypot(np.maximum(a, b) - 0.170, np.minimum(a, b)) - 0.130
    share = np.maximum.reduce([line(flower_, 0.016), line(flower_ + 0.062, 0.011), line(out - 0.392, 0.015), cover(out - 0.052, soft)])
    square.colour = mixed(square.colour, ink, share)
    square.colour = mixed(square.colour, ink, 0.45 * cover(np.minimum(0.5 - a, 0.5 - b) - 0.012, soft))


def houndstooth(square, inks, cut):
    """Four threads of one colour and four of the other both ways, in a twill of two over and two under: the check breaks into teeth."""
    many = 8
    column, row = (np.floor(way / square.wide * many).astype(int) for way in (square.u, square.v))
    over = (column + row) % 4 < 2
    dark = np.where(over, column % 8 < 4, row % 8 < 4)
    square.colour = mixed(square.colour, inks["stripe"], dark.astype(np.float32))


def herringbone(square, inks, cut):
    many, rows = 2, 8
    x, y = square.u / square.wide * many, square.v / square.wide * rows
    slant = np.abs(x % 1 - 0.5) * 2 * rows / 4
    far = np.abs((y + slant + 0.5 * (np.floor(x) % 2)) % 1 - 0.5) - 0.25
    square.colour = mixed(square.colour, inks["stripe"], cover(far * square.wide / rows, square.soft))


def plaid(square, inks, cut):
    at = lambda way, middle, half: toon_patterns.band(toon_patterns.ring(way, middle * square.wide, square.wide), half * square.wide, square.soft)
    for name, middle, half in (("stripe", 0.27, 0.17), ("other", 0.70, 0.075)):
        square.colour = mixed(square.colour, inks[name], (at(square.u, middle, half) + at(square.v, middle, half)) / 2)
    # The thin threads lie over the others, as those of `checks` do.
    for middle in (0.52, 0.88):
        square.colour = mixed(square.colour, inks["line"], np.maximum(at(square.u, middle, 0.012), at(square.v, middle, 0.012)))


# The signs, stitch by stitch: a star, an anchor, a heart, a fish, a crown over a bar.
SIGNS = ("...#...|#..#..#|.#.#.#.|..###..|#######|..###..|.#.#.#.|#..#..#|...#...", "..###..|..#.#..|..###..|...#...|.#####.|...#...|#..#..#|##.#.##|.#####.|...#...",
         ".##.##.|#######|#######|#######|.#####.|..###..|...#...", "#...###..|##.#####.|########.|#######.#|########.|##.#####.|#...###..", "#..#..#|#.###.#|#######|#######|.......|#######")


def stitched(square, inks, cut):
    """The signs stand in a grid, every other row moved on by half a step."""
    count, stitch = 4, 1 / 48
    x, y, soft = square.u / square.wide, square.v / square.wide, square.soft / square.wide
    share = {"first": np.zeros(x.shape), "second": np.zeros(x.shape)}
    for row in range(count):
        for column in range(count):
            sign = SIGNS[(column * 2 + row * 3) % len(SIGNS)].split("|")
            middle = ((column + 0.5 * (row % 2) + 0.25) / count, (row + 0.5) / count)
            name = ("first", "second")[(column + row) % 2]
            for down, line in enumerate(sign):
                for along, what in enumerate(line):
                    if what == "#":
                        right = (x - middle[0] - (along - (len(line) - 1) / 2) * stitch + 0.5) % 1 - 0.5
                        up = (y - middle[1] + (down - (len(sign) - 1) / 2) * stitch + 0.5) % 1 - 0.5
                        share[name] = np.maximum(share[name], cover(np.maximum(np.abs(right), np.abs(up)) - 0.50 * stitch, soft))
    for name, much in share.items():
        square.colour = mixed(square.colour, inks[name], much)


toon_patterns.PATTERNS.update({
    "azulejo": SimpleNamespace(draw=azulejo, colours=("ink", "wash"), repeat=0.10),
    "trencadis": SimpleNamespace(draw=trencadis, colours=("first", "second", "third", "fourth"), repeat=0.16),
    "panot": SimpleNamespace(draw=panot, colours=("ink",), repeat=0.09),
    "houndstooth": SimpleNamespace(draw=houndstooth, colours=("stripe",), repeat=0.030),
    "herringbone": SimpleNamespace(draw=herringbone, colours=("stripe",), repeat=0.030),
    "plaid": SimpleNamespace(draw=plaid, colours=("stripe", "other", "line"), repeat=0.11),
    "stitched": SimpleNamespace(draw=stitched, colours=("first", "second"), repeat=0.24),
})
