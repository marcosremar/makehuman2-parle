"""The bodice of a dress whose two sides lie one over the other from the shoulders to the waist (numpy only): the edge that runs on from the point of the neckline down to one side of the belt, and the soft pleats that
go out from there, those of each side to its own shoulder. All of it is on the map (bump and shade): the cut is that of a plain bodice with a pointed neckline. Only a cut with the word `wrapped` (how much, 1 for all) has it."""
import numpy as np

from toon_tailor import blurred, eased, larger

# Where the pleats of a side run together, as shares of half the width at the waist and how far under it (metres).
MEETS = 0.86, 0.018
# How high a pleat is (metres), and how much darker a hollow is at the most.
HIGH, SHADE = 0.0034, 0.26
# Those that fall from a knot: the same.
FALLS = (0.012, 0.040), (0.10, 0.26)
# From how near to the place where they meet on the pleats begin, and where they have run out (metres).
RUNS = (0.030, 0.075), (0.13, 0.27)


def pleats(turn, far, seed, runs=RUNS):
    """Pleats that go out from one place: `turn` (degrees above the level), `far` (metres). Fewer than one would count, no two as broad, the lower side of each the steeper one."""
    turn = turn + 1.6 * np.sin(far / 0.055 + seed)
    out = np.zeros(turn.shape)
    chance = np.random.default_rng(seed)
    where = -4.0
    while where < 96:
        broad = chance.uniform(2.6, 4.2)
        off = turn - where
        long = chance.uniform(0.75, 1.25)
        out = np.maximum(out, np.exp(-0.5 * (off / np.where(off < 0, 0.6 * broad, 1.25 * broad)) ** 2) * chance.uniform(0.6, 1.0) * (1 - eased((far / long - runs[1][0]) / (runs[1][1] - runs[1][0]))))
        where += chance.uniform(2.1, 2.9) * broad
    return out * eased((far - runs[0][0]) / (runs[0][1] - runs[0][0]))


def shown(sheet, box, form, high, much):
    """The relief `form` and the shade of the pleats `high`, with what else darkens (`much`: how strongly each place has them), on the map."""
    sheet.bump[box] += form.astype(np.float32)
    shade = high - blurred(high.astype(np.float32), 16)
    sheet.colour[box] *= (1 + much * np.clip(0.55 * shade, -SHADE, 0.10))[..., None].astype(np.float32)


def from_the_knot(sheet, part):
    """The pleats in which the front of a dress that is tied behind the neck falls from the knot before it, over the bust and out: only the map has them."""
    box = sheet.part("front").box
    x, z = (larger(np.where(sheet.there, sheet.stood[..., axis], 0))[box] for axis in (0, 2))
    top = part.cut.stood[part.cloth.pieces["front"].grid[-1]][:, 2].max()
    aside, down = x, top + 0.012 - z
    much = float(part.how["gathered"])
    high = pleats(np.degrees(np.arctan2(aside, np.maximum(down, 1e-4))) + 46, np.hypot(aside, down), int(round(1e4 * top)), FALLS)
    shown(sheet, box, much * HIGH * high, high, much)


def told_on(sheet, part, below):
    """The edge and the pleats, on the map of the front, by the places as one stands. `below`: the skirt it is sewn to, whose band is the belt."""
    cloth, cut = part.cloth, part.cut
    box = sheet.part("front")
    x, y, z = (larger(np.where(sheet.there, sheet.stood[..., axis], 0))[box.box] for axis in range(3))
    stood = cut.stood
    front = stood[np.unique(cloth.pieces["front"].grid[cloth.pieces["front"].grid >= 0])]
    band = below.cloth.pieces["band"].grid if below is not None and "band" in below.cloth.pieces else None
    waist = float(np.median(below.cut.stood[band[band >= 0], 2])) + 0.008 if band is not None else float(front[:, 2].min()) + 0.03
    near = front[np.abs(front[:, 2] - waist) < 0.02]
    half = np.abs(near[:, 0]).max()
    middle = front[(np.abs(front[:, 0]) < 0.012) & (front[:, 2] > waist)]
    point = float(middle[:, 2].max())
    from_, low = MEETS[0] * half, waist - MEETS[1]
    seed = int(round(1e4 * (half + point)))
    over = eased((z - waist - 0.002) / 0.010) * float(part.how["wrapped"])
    ways = []
    for side in (1, -1):
        aside, up = side * from_ - x if side > 0 else x + from_, z - low
        ways.append((np.degrees(np.arctan2(up, np.maximum(aside, 1e-4))), np.hypot(aside, up)))
    # The side that lies on top meets at her left; its edge goes from there to the point of the neckline.
    edge = np.degrees(np.arctan2(point - low, from_))
    off = np.radians(edge - ways[0][0]) * ways[0][1] - 0.004 * np.sin(np.pi * np.clip(ways[0][1] / np.hypot(from_, point - low), 0, 1))
    on_top = eased(off / 0.0016 + 0.5)
    high = on_top * pleats(*ways[0], seed) + (1 - on_top) * pleats(*ways[1], seed + 1)
    within = eased((point + 0.004 - z) / 0.008)
    step = np.exp(-0.5 * ((off - 0.0035) / 0.0030) ** 2) * (off > 0) * within
    shadow = np.exp(np.minimum(off, 0) / 0.0050) * (off < 0) * within
    form = over * (HIGH * high + 0.0016 * step + 0.0010 * on_top * within)
    shown(sheet, box.box, form, high, over)
    sheet.colour[box.box] *= (1 + over * (0.05 * step - 0.42 * shadow))[..., None].astype(np.float32)
