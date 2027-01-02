"""
    License information: data/licenses/makehuman_license.txt

    The hair of the people of Rio: fourteen styles, one function each, in plain numpy (no Blender here). What they are built on and of is
    in `toon_hair_scalp`.

    A look is a dict: `style` one of STYLES, `line` the edge of the hair in front (`toon_hair_scalp.LINES`: "straight", "soft" or
    "receding"), `colour` and `tip` the colours at the roots and at the ends (sRGB, 0..255), and what else the style asks for; what is
    left out is as in its function. Lengths are centimetres of the common head. Places on it (x to the left, y to the back, z up) are shares of
    the head the hair grows on, whatever that one is: at the height 151.5 are the lobes of its ears, at 157.6 their tops, at 163 the edge of
    the hair over the forehead, at 168.5 the crown.

      top         curly top over shaved sides: clump, tall, cut (the height it begins at), fringe, tip_from, lumps, by_height (from which height to which the colour goes over to that of the tips); hang (in gaps between the eyes), low: it bulges over the sides; melts: so many centimetres it goes over softly into the shaved side
      coils       short and coily all over: clump, tall, cut (without it: down to the edge)
      afro        one round mass: clump, tall, tip_from, lumps (round ones, each by itself)
                  (of these three, curled: small curls that lie flat, so many times as long as the lumps they stand for)
      curls       loose corkscrews: long, locks, apart, thick, turn (how wide they wind), pitch (a turn), points, lift, way, parting, crown,
                  hem (the height short ones hang down to), fringe; ribbons: soft flat bands in a heap without a parting (`ribbons` says its words)
      waves       broad wavy locks: long, locks, apart, thick, wave (0: straight), pitch, lift, way, parting, inward, fringe; soft (how much of its grooves a lock has); bell: each lock one arch from a parting (`long_waves` says its words)
      box_braids  long, locks, apart, thick, way, parting, rise; curtain: over a smooth cap, from both sides of a band in the middle, down beside the face and spread on the shoulders; behind (so many more down the middle of the back), trail (how far they stand off the back)
      dreads      long, locks, apart, thick, way, parting, rise, meets (a row of locks on each side of the parting)
      cornrows    locks, thick, ends (how far they hang from the nape), beads (colours), bun (its radius)
      puffs       combed close, and a ball of curls at each of the places `at`: size, clump, tie (the colour of the band); lines, line_depth, groove of what is combed to them
      ponytail    combed close to one place: kind ("waves", "curls", "braids", "straight"), long, lift, wave, tie, groove, lines, line_depth; drawn (broad strands, so high), plump (a round tail), tail_locks, lock
      bun         combed close to one place and coiled up there: size, tie, groove, lines, line_depth
      short       combed: way ("back", "side", "front"), lift, quiff, cut, fade, broad (with up, comb, waved, higher: so many gaps between the eyes in the middle), strands_behind
      turban      a cloth of `colour` with `flowers` (colours; none: it is plain): tall, border, flower (how large they are), knot_size, knot_up
      bald        nothing

    Two kinds are built lock by lock in `toon_hair_flow`, which says their words: curls that have `ribs`, and waves that have `hem_at`.

    Of all that hang: `streaks` how many of the locks are light ones (a share), `streak_colours` theirs at the root and at the tip, or
    `streak`, the one colour they go to; and `under`, the height above which none grow, for who wears a cap. `way` is "middle", to both
    sides of the parting, or "back". `fringe` is how far locks fall over the forehead, 1 to the brows. Thinner locks stand closer and are
    more, if nobody says `apart` and `locks`. Where hair is tied up says the place `at`, or `high`: -1 the nape, 0 the back of the head, 1
    the crown. Of what grows close to the head: `grey` how much of it is at the temples. `grid` says how fine a surface is: the faces
    along an edge of the ball it is made from.
"""
import copy
import re
import time
from types import SimpleNamespace

import numpy as np

import toon_hair_flow
import toon_hair_short as short_hair
from toon_hair_base import unit
from toon_hair_scalp import HEIGHTS, MIDDLE, UP, Scalp, Sheet, ball, cloud, cross, evened, frames, grain, light, nearest, outermost, ramp, ring, shell, thinned, tubes

NOWHERE = np.zeros(3)
# How the upper arms are held in what people mostly do, in degrees out from the body and ahead of it: hanging, and talking with the hands.
# Hair that fell in front of the arms of the scene, which stand off, would be in the arms then.
ARMS = ((20, 4), (43, 27))


def clipped(random, count, spread, low, high):
    """Sizes about 1 for so many, none below `low` nor over `high`."""
    return np.clip(1 + spread * random.standard_normal(count), low, high)


def over_the_skin(scalp, places):
    """How far places stand off the scalp."""
    far = np.linalg.norm(places, axis=1)
    return far - scalp.skin(places / np.maximum(far, 1e-9)[:, None])[0]


# ---- short and curly: one surface over clumps

def curled(balls, out, sizes, much, random, inside, links=6):
    """Small curls in the place of round lumps (`balls`, n x 3): each a short bow that lies flat along the head (`out`, n x 3, looks away from it), long or short, open or nearly closed, its way by chance, thinner to its end, and one end a little higher than the other,
    so that it comes to lie over its neighbour. `much` says how long they are, in sizes of the lumps. As the balls they are made of, (places, sizes), and `lines`: how light places are for strands along each curl. What would come out of the hair, where not `inside`, is cut off: else single grains of it lay beside the edge."""
    count = len(balls)
    right = unit(cross(out, np.broadcast_to((0.31, 0.95, 0.05), out.shape)))
    ahead = cross(out, right)
    bend, begin = sizes * much * random.uniform(0.60, 1.30, count), 2 * np.pi * random.random(count)
    turn = np.radians(random.uniform(130, 265, count)) * np.where(random.random(count) < 0.5, 1, -1)
    at = np.linspace(0, 1, links)
    angle = begin[:, None] + turn[:, None] * at
    away = np.stack([np.cos(angle), np.sin(angle)], axis=-1) * bend[:, None, None]
    away = away - 0.8 * away.mean(axis=1, keepdims=True)
    rise = sizes[:, None] * (random.uniform(0.10, 0.55, count)[:, None] * (at - 0.4) + random.uniform(-0.22, 0.38, count)[:, None])
    places = balls[:, None] + away[..., :1] * right[:, None] + away[..., 1:] * ahead[:, None] + rise[..., None] * out[:, None]
    thick = (sizes * random.uniform(0.50, 0.80, count))[:, None] * (1 - 0.45 * at ** 2)
    along = unit(np.gradient(places, axis=1)).reshape(-1, 3)
    bows, looks, start, thick = places.reshape(-1, 3), np.repeat(out, links, axis=0), np.repeat(random.random(count), links), thick.ravel()
    thick = np.where(inside(bows), thick, 0.02)

    def lines(spots):
        among, far = nearest(bows, spots, 3)
        one = among[np.arange(len(spots)), (far / thick[among]).argmin(axis=1)]
        aside = ((spots - bows[one]) * cross(looks[one], along[one])).sum(axis=1) / thick[one]
        # (Fine strands along it, light on its back, dark at both edges: there one tells it from the next.)
        return 1.10 + 0.16 * np.sin(9.0 * aside + 6 * start[one]) - 0.42 * ramp(0.35, 1.05, np.abs(aside))
    # Under them the lumps themselves, lower: no holes between the bows. (None right at the edge, where one of them would look out alone.)
    under = np.where(inside(balls - 0.6 * sizes[:, None] * UP), 0.95 * sizes, 0.02)
    return np.concatenate([bows, balls - 0.42 * sizes[:, None] * out]), np.concatenate([thick, under]), lines


def coils(scalp, look):
    """Small clumps close to the skin. Under `cut` the sides are shaved: what is there is painted on the skin."""
    clump, high, cut = look.get("clump", 0.92), look.get("tall", 1.0), look.get("cut")
    sheet, random = Sheet(look), np.random.default_rng(7)
    roots = scalp.sample(700, (1.30 if look.get("lumps") else 1.02) * clump, look.get("edge", 0.28), 4, lambda some: some.common[:, 2] > cut if cut else some.depth > 0)
    z = roots.common[:, 2]
    rim = ramp(0, 1.3, roots.depth) * (ramp(0, 2.2, z - cut) if cut else 1)
    over = high * (0.35 + 0.65 * rim) * (0.75 + 0.35 * ramp(158, 166, z)) - 0.55 * clump
    balls = roots.points + roots.out * over[:, None] + random.normal(0, 0.06 * clump, roots.points.shape)
    sizes = clump * (0.80 + 0.22 * rim) * clipped(random, len(balls), 0.10, 0.8, 1.25)
    begin = look.get("tip_from", 0.10)
    tips = lambda places: ramp(begin, begin + 0.65, 0.8 * (over_the_skin(scalp, places) / (high + 0.01) + 0.6))
    lines, within = None, lambda places: (scalp.skin(unit(places))[1] > 0.1) & ((scalp.common(places)[:, 2] > cut - 0.1) if cut else True)
    if look.get("curled"):
        balls, sizes, lines = curled(balls, roots.out, sizes, look["curled"], random, within)
    cloud(sheet, NOWHERE, balls, sizes, look.get("grid", 34), scalp, sunk=0.5, tips=tips, cover=cover(scalp, look, 0.25, cut), deep=look.get("deep", 1.0), swirl=0 if lines else look.get("swirl", 1.0), lines=lines)
    return sheet


def eaves(scalp, hang, low=None, broad=None):
    """How a round mass of hair hangs over the sides of the head: `low` the height its lower edge has there (just over the brows, if nobody says it), `beside(points, out)` how much a place of the scalp is of the sides, and
    `out(points, high)` how far over the skin the mass goes there: seen from the front it is `hang` gaps between the eyes broader than the temples on each side, the broadest halfway between the edge over the forehead and the brows, or at the height `broad`."""
    gap, brow = scalp.head.unit / scalp.cm, (scalp.head.brow - scalp.middle[2]) / scalp.cm
    height = lambda up: float(scalp.common(np.array([0.0, 0.0, up]))[2])
    low = height(brow + 0.05 * gap) if low is None else low
    broad = 0.45 * low + 0.55 * HEIGHTS[2] if broad is None else broad
    # The temples: how broad the skull is at the height of the brows.
    turn = np.radians(np.linspace(20, 160, 71))
    round_it = np.stack([np.sin(turn), -np.cos(turn), np.full(71, brow / (scalp.half / scalp.cm))], axis=1)
    temple = (unit(round_it) * scalp.skin(unit(round_it))[0][:, None])[:, 0].max()
    def beside(points, out):
        x, y, _ = scalp.common(points).T
        return ramp(0.30, 0.75, np.abs(out[:, 0]) / np.maximum(np.linalg.norm(out, axis=1), 1e-9)) * ramp(-6.5, -4.5, y) * ramp(11.0, 7.5, y)
    def out(points, high):
        x, y, z = scalp.common(points).T
        up = np.where(z < broad, 0.70 + 0.30 * np.sin(0.5 * np.pi * np.clip((z - low) / (broad - low), 0, 1)), np.cos(0.5 * np.pi * np.clip((z - broad) / (HEIGHTS[3] - broad + 1.0), 0, 1)) ** 0.6)
        # (At the back of the head, which is narrower, it stands off no farther than over the ear.)
        gone = np.minimum(np.maximum(temple - np.abs(points[:, 0]), 0), 0.12 * gap)
        return np.maximum((hang * gap + gone) * up, high * ramp(broad, HEIGHTS[3], z))
    return SimpleNamespace(low=low, beside=beside, out=out)


def top(scalp, look):
    """A curly top over shaved sides: larger clumps, that come a little over the forehead."""
    clump, high, cut = look.get("clump", 1.25), look.get("tall", 2.4), look.get("cut", 161.0)
    sheet, random = Sheet(look), np.random.default_rng(look.get("seed", 7))
    # (`hang`: so far, in gaps between the eyes, it bulges out over the temples and hangs over the shaved sides like the cap of a mushroom: `eaves`.)
    eave = eaves(scalp, look["hang"], look.get("low")) if look.get("hang") else None
    begins = lambda some: cut - 1.2 * ramp(6, 11, some.common[:, 1]) if eave is None else np.minimum(cut, eave.low + 0.75 * clump) + np.maximum(cut - eave.low - 0.75 * clump, 0) * (1 - eave.beside(some.points, some.out))
    lumps = look.get("lumps", False)
    roots = scalp.sample(420, (1.32 if lumps else 0.98) * clump, look.get("edge", 0.10), 4, lambda some: some.common[:, 2] > begins(some))
    # (`slim`: so much less it stands off, and so much smaller are its clumps, beside the head, where a cap of even height looks like a helmet.)
    slim = 1 - look.get("slim", 0) * ramp(3.5, 7.5, np.abs(roots.common[:, 0]))
    rim = ramp(0, 1.2, roots.depth) * (0.35 + 0.65 * ramp(0, 2.6, roots.common[:, 2] - cut)) * slim
    # (`sides`: so many times as high it stands beside the head as on top: a round mop that hangs over the shaved sides; at the back less of it.)
    beside = np.abs(roots.out[:, 0]) / np.maximum(np.linalg.norm(roots.out, axis=1), 1e-9)
    wide = 1 + (look.get("sides", 1.0) - 1) * ramp(168.5, 164.0, roots.common[:, 2]) * ramp(-6.5, -3.0, roots.common[:, 1]) * ramp(0.25, 0.80, beside)
    soft = look.get("cushions", False) or lumps
    ahead = look.get("fringe", 0.9) * ramp(-3, -8, roots.common[:, 1])
    balls = roots.points + roots.out * (high * wide * (0.30 * slim + 0.70 * rim) - 0.45 * clump)[:, None] + ahead[:, None] * np.array([0, -1, -0.25])
    balls = balls + random.normal(0, (0.07 if soft else 0.16) * clump, balls.shape)
    sizes = clump * (0.86 + 0.22 * rim) * (0.45 + 0.55 * slim) * clipped(random, len(balls), 0.15, 0.72, 1.32)
    if soft:
        # (`cushions`: soft ones that run into each other, larger on top, and along the forehead a row of one size.)
        sizes = clump * (0.98 + 0.20 * rim) * (0.45 + 0.55 * slim) * (1 + ramp(163, 168, roots.common[:, 2]) * 0.18) * clipped(random, len(balls), 0.07, 0.85, 1.2)
    if eave is not None:
        much = eave.beside(roots.points, roots.out)
        sizes = sizes * (1 - much) + clump * clipped(random, len(balls), 0.13, 0.78, 1.28) * much
        out = eave.out(roots.points, high) - sizes * 0.92
        far = ((balls - roots.points) * roots.out).sum(axis=1)
        balls = balls + (roots.out * np.maximum(out - far, 0)[:, None] * much[:, None])
        wide = 1 + 0.5 * much
    if look.get("box"):
        # (`box`: so many gaps between the eyes farther out over the corners, between the top and the sides: seen from the front as broad up there as over the ears, and no dome.)
        aside, up = np.abs(roots.out[:, 0]), np.maximum(roots.out[:, 2], 0)
        corner = (2 * aside * up / np.maximum(aside ** 2 + up ** 2, 1e-9)) ** 2 * ramp(11.0, 7.0, roots.common[:, 1])
        balls = balls + (corner * look["box"] * scalp.head.unit / scalp.cm)[:, None] * unit(roots.out * (1.3, 0, 1))
        wide = np.maximum(wide, 1 + 0.3 * corner)
    if look.get("melts"):
        # (`melts`: over so many centimetres up from its lower edge, beside and behind, it grows from flat small curls to its height: it goes over into the shaved side and does not lie on it like a cap.)
        thin = ramp(0, look["melts"], roots.common[:, 2] - begins(roots)) * ramp(-0.1, 1.0, roots.depth)
        thin = np.maximum(thin, ramp(-3.0, -6.0, roots.common[:, 1]))
        far = ((balls - roots.points) * roots.out).sum(axis=1)
        sizes = sizes * (0.62 + 0.38 * thin)
        balls = balls - (np.maximum(far - 0.10 * clump, 0) * (1 - thin) ** 1.2)[:, None] * roots.out
    lines, single = None, (balls, sizes)
    within = lambda places: scalp.skin(unit(places))[1] > -0.4
    if look.get("curled"):
        balls, sizes, lines = curled(balls, roots.out, sizes, look["curled"], random, within)
    # Where it stands off the head the room under the clumps is filled: one saw the shaved side between them.
    full = np.flatnonzero(wide > 1.12)
    inner = [(single[0][full] * part + roots.points[full] * (1 - part), single[1][full] * 1.08) for part in (0.30, 0.65)] if len(full) else []
    # Under them others, so that no skin shows between two.
    some = random.permutation(len(roots.points))[:160]
    balls = np.concatenate([balls, roots.points[some] + roots.out[some] * (0.25 * high * rim[some])[:, None]])
    sizes = np.concatenate([sizes, np.maximum(0.8 * clump * rim[some], 0.5)])
    for more, large in inner:
        balls, sizes = np.concatenate([balls, more]), np.concatenate([sizes, large])
    tips = lambda places: ramp(look.get("tip_from", 0.15), 1.0, (over_the_skin(scalp, places) - 0.2) / (high + 0.4 * clump))
    if soft:
        plain, tips = tips, lambda places: 0.72 + 0.28 * plain(places)
    if look.get("by_height"):
        # The lowest rows keep the colour of the roots, and it goes over softly to that of the tips higher up.
        tips = lambda places: ramp(*look["by_height"], scalp.common(places)[:, 2])
    cloud(sheet, NOWHERE, balls, sizes, look.get("grid", 30), scalp, sunk=0.5, swirl=0 if lines else 0.25 if lumps else 0.75 if soft else 0.95, lines=lines, tips=tips, cover=cover(scalp, look, 0.25, cut), round_off=2 if soft and not lumps else 1, deep=look.get("deep", 0.62 if soft and not lumps else 1.15), fine=soft and not lumps)
    return sheet


def afro(scalp, look):
    """One round mass of clumps all over the head, `high` over the scalp."""
    scalp.close_notch()
    # (`lumps`: round ones like popcorn, each by itself, plain, that make the edge themselves.)
    clump, high, lumps = look.get("clump", 1.5), look.get("tall", 4.5), look.get("lumps", False)
    sheet, random = Sheet(look), np.random.default_rng(5)
    ways = ball(18)[0]
    far, depth = scalp.skin(ways)
    # (`hang`: so much broader than the temples it is at each side, in gaps between the eyes, and comes down there over the ears to the height `low`.)
    eave = eaves(scalp, look["hang"], look.get("low", 154.8), look.get("broad")) if look.get("hang") else None
    inside = depth > look.get("edge", 0.02)
    if eave is not None:
        x, y, z = scalp.common(ways * far[:, None]).T
        over_ear = (z > eave.low + 0.5 * clump) & (z < 163) & (y > 3.2 - 0.45 * (z - eave.low)) & (y < 10.5) & (np.abs(x) > 4)
        inside, depth = inside | over_ear, np.where(over_ear, np.maximum(depth, 1.0), depth)
    ways, far, depth = ways[inside], far[inside], depth[inside]
    # It rises from its edge in a round shoulder, and is a little higher on top.
    over = high * np.clip((depth + 0.22) / (look.get("rises", 0.42) * high), 0, 1) ** 0.55 * (1 + look.get("crown", 0.12) * np.clip(ways[:, 2], -1, 1))
    if eave is not None:
        places = ways * far[:, None]
        much = eave.beside(places, scalp.out(ways))
        over = over * (1 - much) + much * np.maximum(over, eave.out(places, high))
    order = random.permutation(len(ways))
    pick = order[thinned((ways * (far + over)[:, None])[order], clump * look.get("close", 1.05))]
    soft = look.get("cushions", False) or lumps
    balls = ways[pick] * (far + over - 0.75 * clump)[pick, None] + random.normal(0, (0.05 if soft else 0.10) * clump, (len(pick), 3))
    sizes = clump * (clipped(random, len(pick), 0.07, 0.85, 1.2) if soft else clipped(random, len(pick), 0.16, 0.75, 1.35))
    lines, within = None, lambda places: np.ones(len(places), bool)
    if look.get("curled"):
        balls, sizes, lines = curled(balls, ways[pick], sizes, look["curled"], random, within)
    some = random.permutation(len(ways))[:260]
    balls = np.concatenate([balls, ways[some] * (far + 0.6 * np.maximum(over - 1.25 * clump, 0))[some, None]])
    sizes = np.concatenate([sizes, np.maximum((0.25 if lumps else 0.45) * over[some], 0.55)])
    tips = lambda places: ramp(look.get("tip_from", 0.35), 1.0, over_the_skin(scalp, places) / (high + 0.4 * clump))
    cloud(sheet, NOWHERE, balls, sizes, look.get("grid", 32), scalp, swirl=0 if lines else 0.25 if lumps else 0.7 if soft else 0.9, lines=lines, tips=tips, cover=cover(scalp, look, 0.25), round_off=2 if soft and not lumps else 1, deep=0.62 if soft and not lumps else 1.0, fine=soft and not lumps)
    return sheet


# ---- hanging: tubes along the ways of falling strands

def rooted(scalp, look, apart, most, bare=0.0):
    """The roots of hanging hair: a neat row along the edge, then the rest of the scalp. None within `bare` of the parting."""
    seed, under, parting = look.get("seed", 2), look.get("under"), look.get("parting", 0.0)
    def wanted(some):
        x, y, z = some.common.T
        free = (np.abs(x - parting) > bare) | (y > look.get("parting_end", 9.0))
        return free & (z < under - 0.35 * np.clip(y, -8, 12)) if under else free
    row = scalp.edge(0.82 * apart, keep=wanted)
    if look.get("way") == "back" and not under:
        # What is combed back begins at the forehead in a closer row: one looks on the skin between the roots there.
        ahead = lambda some: wanted(some) & (some.common[:, 1] < -1) & (some.common[:, 2] > 160)
        close = scalp.edge(0.52 * apart, keep=ahead)
        row = scalp.both(close, scalp.only(row, nearest(close.points, row.points)[1][:, 0] > 0.5 * apart)) if len(close.points) else row
    rest = scalp.sample(most, apart, 0.55, seed + 1, wanted)
    return scalp.both(row, scalp.only(rest, nearest(row.points, rest.points)[1][:, 0] > 0.85 * apart))


def parted(scalp, parting, apart, aside=0.42, back=8.5, deep=0.10):
    """Places in two close rows beside the parting, from the edge of the hair over the forehead on to `back`, the one row by half a step behind the other from
    the second place on: at the edge both begin together."""
    turn, found = np.linspace(-1.35, 1.0, 500), []
    for side in (1, -1):
        x = scalp.own(np.array([parting + side * aside, MIDDLE[1], MIDDLE[2]]))[0]
        some = scalp._at(scalp.skull.disc(scalp.middle + unit(np.stack([np.full(len(turn), x), 9.0 * np.sin(turn), 9.0 * np.cos(turn)], axis=1))))
        some = scalp.only(some, (some.depth > deep) & (some.common[:, 1] < back) & (some.common[:, 2] > 159))
        way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(some.points, axis=0), axis=1))])
        wanted = np.concatenate([[0], np.arange(1.0 if side > 0 else 0.5, 40) * apart])
        found.append(scalp.only(some, np.isin(np.arange(len(way)), np.searchsorted(way, wanted[wanted < way[-1]]))))
    return scalp.both(*found)


def led(way):
    """How much hair is led back over the head where it is combed to a side of the forehead: that combed back goes back from the middle too, and leaves no gap there."""
    return 3.0 if way == "back" else 0.35


def cover(scalp, look, thick=0.30, cut=None):
    """What lies on the scalp under the locks or the clumps, nearly from the edge of the hair on, or from a finger's breadth over the `cut` (`filled_from`), so that no skin shows between them."""
    under = look.get("under")
    def value(places, depth):
        there, z = depth > 0.25, scalp.common(places)[:, 2]
        if under:
            there &= z < under
        if cut:
            there &= z > cut + look.get("filled_from", 1.5)
        return np.where(there, thick, 0)
    return value


def strands_round(scalp):
    """How light places are for strands that fall all round the head, as something painted."""
    def value(places):
        x, y, z = (scalp.common(places) - MIDDLE).T
        turn = np.arctan2(x, y)
        return 0.80 + 0.30 * np.sin(38 * turn + 1.6 * np.sin(0.9 * z)) + 0.14 * np.sin(91 * turn + 2 * np.sin(0.7 * z))
    return value


def close_by(look, thick, usual, apart, locks):
    """How far apart the roots of locks so `thick` are, and how many locks at the most: as with the `usual` thickness for others in proportion, if nobody says it."""
    less = thick / usual
    return look.get("apart", apart * less), look.get("locks", int(round(locks / np.clip(less, 0.78, 1.5) ** 2)))


def strips(random, count, look, light=None):
    """Which strip of strands each lock wears: one of the first two, or, the `light` ones, a streak's. Not told which, any may be one."""
    light = random.random(count) < look.get("streaks", 0) if light is None else light
    return np.where(light, 2, 0) + random.integers(0, 2, count)


def light_ones(look, places, share=1.0):
    """Which locks are light: about as many as the look has streaks (a `share` of them), evenly round the head from one side of the face to
    the other, and of neighbours the one that hangs outermost: picked by chance most of them lie under others. `places`: where each is seen
    most, on the common head."""
    light, away = np.zeros(len(places), bool), places - MIDDLE
    far = np.linalg.norm(away * (1, 1, 0) + np.maximum(away * (0, 0, 1), 0), axis=1)
    many = int(round(share * look.get("streaks", 0) * len(places)))
    if many:
        round_it = np.arctan2(away[:, 0], away[:, 1])     # 0 at the back, so that the gap is at the face
        stretch = ((round_it - round_it.min()) / (np.ptp(round_it) + 1e-6) * many).astype(int)
        for near in (np.flatnonzero(stretch == one) for one in np.unique(stretch)):
            light[near[far[near].argmax()]] = True
    return light


def across(out):
    """A level way across, for the frames of strands that leave the skin along `out`."""
    return unit(cross(out, np.broadcast_to(UP, out.shape)) + 1e-6)


def box_braids(scalp, look):
    """Braids from square partings, all of one breadth, that hang over the shoulders; or a `curtain` of them."""
    if look.get("curtain"):
        return curtain(scalp, look)
    thick, way, rings = look.get("thick", 0.50), look.get("way", "middle"), look.get("points", 16)
    sheet, random = Sheet(look), np.random.default_rng(9)
    roots = rooted(scalp, look, *close_by(look, thick, 0.50, 1.75, 100), 0.28 if way == "middle" else 0)
    count, high = len(roots.points), ramp(156, 166, roots.common[:, 2])
    long = look.get("long", 34) * (1 + 0.05 * random.standard_normal(count))
    # Beside the parting they leave the skin along it: else they stand up there in two arcs, with a valley between.
    beside = ramp(0.2, 3.5, np.abs(roots.common[:, 0] - look.get("parting", 0.0))) if way == "middle" else 1
    ways = scalp.fall(roots.points - 0.10 * roots.out, roots.out, long, rings, look.get("rise", 0.24) * beside, look.get("weight", 0.42), scalp.combed(roots, way, look.get("parting", 0.0)), look.get("push", 1.1), 0.16,
                      thick * (1 + 1.5 * random.random(count) * (0.35 + 0.65 * high)), back=led(way), within=look.get("within"))
    along = np.linspace(0, 1, rings)
    half = thick * (1 - 0.25 * along) * (1 - 0.45 * ramp(0.94, 1.0, along))
    half[0] *= 0.75
    sheet.strands("braid", look.get("times", 26), look.get("streak_colours"))
    tubes(sheet, ways, half, 0.86 * half, across(roots.out), look.get("sides", 4), strips(random, count, look))
    return sheet


def curtain(scalp, look):
    """Braids over a smooth dark cap: they begin near the top on both sides of a narrow band in the middle that has none, fall outwards and back over each other, and hang down from the back half of the ear on like a curtain whose edge is `first` gaps between the eyes behind the pupil, `front` of them
    side by side at each side of the face, so that what hangs from the ear is seen between that and the cheek. On the shoulders they lie down and spread, `fan` times as far. `under`: only what is lower than that, for who wears a cap."""
    thick, rings, long, under = look.get("thick", 0.60), look.get("points", 21), look.get("long", 34), look.get("under")
    sheet, random, head = Sheet(look), np.random.default_rng(9), scalp.head
    to_own = lambda y: (y - scalp.middle[1]) / scalp.cm
    middle, back = to_own(head.eyes[1] + look.get("first", 0.67) * head.unit), to_own(head.ear_back)
    behind_it = look.get("behind", 0)
    level, broad = float(scalp.own(np.array([0.0, 0.0, 157.5]))[2]), scalp.half / scalp.cm
    front, begins, ends, rows, aside = look.get("front", 5), [], [], [], []
    for row, count in enumerate((look.get("locks", 13), look.get("locks", 13) - 3)):
        for side in (1, -1):
            # Where they begin, along the band from over the forehead to the back of the crown, and where they leave the skull: from the middle of the ear round to the nape.
            turn = np.linspace(-0.95 + 0.10 * row, 0.95, count) + random.normal(0, 0.03, count)
            start = np.stack([np.full(count, side * (look.get("bare", 0.95) + 0.25 * row + 0.55 * thick)), 9.0 * np.sin(turn), 9.0 * np.cos(turn)], axis=1)
            first = np.arange(count) < front
            y = np.interp(np.arange(count), (0, front - 1), (middle + 0.15 * thick, back + 1.6 * thick))
            angle = np.radians(np.interp(np.arange(count), (front - 1, count - 1), (np.degrees(np.arctan2(back + 1.6 * thick, broad)), 87)))
            far = broad / np.cos(np.arctan2(back + 1.6 * thick, broad))
            goal = np.where(first[:, None], np.stack([np.full(count, broad), y, np.full(count, level)], axis=1), np.stack([broad * np.cos(angle) / np.cos(angle[front - 1]), np.maximum(far * np.sin(angle), back), np.full(count, level)], axis=1))
            begins.append(unit(start)), ends.append(unit(goal * (side, 1, 1))), rows.append(np.full(count, row))
            # How far aside of the first one each hangs, seen from the front.
            aside.append(np.where(first, (np.arange(count) + 0.5 * row) * 1.05 * thick, front * 0.7 * thick))
            if not row:
                # The foremost are born at the temple, from the height of the brows up, and go over the ear close to the face.
                line = scalp.edge(1.75 * thick, 0.55, lambda some: (side * some.common[:, 0] > 4.5) & (some.common[:, 1] < 3.5) & (some.common[:, 2] > 157.5) & (some.common[:, 2] < 164.5))
                line = scalp.only(line, line.common[:, 2].argsort().argsort() < look.get("temple", 4))
                many = len(line.points)
                spot = np.stack([np.full(many, side * broad), middle - 0.25 * thick + 0.55 * thick * np.arange(many), np.full(many, level)], axis=1)
                begins.append(unit(line.points)), ends.append(unit(spot)), rows.append(np.full(many, -0.35)), aside.append(np.arange(many) * 0.95 * thick)
    if behind_it:
        # (`behind`: so many more that begin at the crown and fall down the middle of the back of the head, side by side: else both halves part there and one sees bare scalp and the neck between them.)
        turn = np.linspace(-1, 1, behind_it)
        far = max(broad / np.cos(np.arctan2(back + 1.6 * thick, broad)), back)
        begins.append(unit(np.stack([0.9 * thick * turn + 0.02, 5.6 + 1.1 * (np.arange(behind_it) % 2), np.full(behind_it, 7.5)], axis=1)))
        angle = np.radians(90 + 25 * turn[::-1])
        ends.append(unit(np.stack([far * np.cos(angle), far * np.sin(angle), np.full(behind_it, level)], axis=1)))
        rows.append(0.5 * (np.arange(behind_it) % 2)), aside.append(np.zeros(behind_it))
    begin, end, row, aside = (np.concatenate(some) for some in (begins, ends, rows, aside))
    count, share = len(begin), np.linspace(0, 1, 12)
    angle = np.arccos(np.clip((begin * end).sum(axis=1), -1, 1))[:, None, None]
    ways = (np.sin((1 - share[None, :, None]) * angle) * begin[:, None] + np.sin(share[None, :, None] * angle) * end[:, None]) / np.sin(angle)
    for _ in range(30):
        # None comes out over the edge of the hair.
        short = np.clip(1.15 * thick + 0.25 - scalp.skin(ways)[1], 0, 0.5) * ramp(1.0, 0.7, share) * (row >= 0)[:, None]
        ways = unit(ways + 0.05 * short[..., None] * np.array([0, 0.75, 0.65]))
        ways[:, 1:-1] = unit(0.25 * ways[:, :-2] + 0.5 * ways[:, 1:-1] + 0.25 * ways[:, 2:])
    # Each lies half on its neighbour.
    over = (0.55 + 0.80 * (1 - row) + 0.45 * (np.arange(count) % 2) * (1 - row))[:, None] * thick * ramp(-0.04, 0.30, share) + look.get("crest", 0.07) * head.unit / scalp.cm * ramp(0.0, 0.45, share) * ramp(1.0, 0.6, share) * (row >= 0)[:, None]
    line = ways * (scalp.skin(ways)[0] + over + 0.10)[..., None]
    place, found, side = line[:, -1].copy(), [line[:, k] for k in range(line.shape[1])], np.sign(line[:, -1, 0])
    way, ahead = np.tile(-UP, (count, 1)), ramp(back + 7.5, back + 5.5, place[:, 1])
    spread = random.uniform(0.2, 1.0, count)
    for k in range(int(long) + 4):
        z = scalp.common(place)[:, 2]
        low = ramp(149.0, 142.0, z)
        near = nearest(scalp.body, place)
        skin, close = scalp.body_out[near[0][:, 0]], ramp(3.0, 1.0, near[1][:, 0]) * ramp(150, 147, z)
        # Down, out to their places beside each other, and on the shoulder over it and apart, before it and behind.
        goal = -UP + 0.17 * (aside * ramp(12, 0, k) * side)[:, None] * (1, 0, 0) + (low * (0.06 + 0.62 * look.get("fan", 1.0) * ahead * (spread - (0.40 if look.get("fan", 1.0) == 1 else 0.22))) * side)[:, None] * (1, 0, 0) + (ramp(153.0, 146.0, z) * (look.get("trail", 0.9) * (1 - ahead) - 1.3 * ahead * ramp(middle - 3.0, middle + 1.5, place[:, 1])))[:, None] * (0, 1, 0)
        # None slides off over the shoulder: what comes to lie on it goes before it or behind.
        goal = goal - ((1.4 - 0.9 * ahead) * side * ramp(broad + 1.2, broad + 3.2, np.abs(place[:, 0])))[:, None] * (1, 0, 0)
        goal = goal - skin * (np.minimum((goal * skin).sum(axis=1), 0) * close)[:, None]
        way = unit(0.45 * way + 0.55 * unit(goal))
        there = scalp.off(place + way, np.full(count, 1.25 * thick) + 0.3 * (1 - row))
        way = unit(there - place)
        place = place + way
        found.append(place)
    ways = np.stack(found, axis=1)
    for _ in range(3):
        ways[:, 11:-1] = 0.25 * ways[:, 10:-2] + 0.5 * ways[:, 11:-1] + 0.25 * ways[:, 12:]
    done, lengths = [], long * (1 + 0.07 * random.standard_normal(count)) * (1 - 0.06 * row)
    for one, goal in zip(ways, lengths):
        if under:
            free = np.flatnonzero(scalp.common(one)[:, 2] < under + (2.2 if thick < 0.5 else 1.3) - 0.35 * np.clip(scalp.common(one)[:, 1], -8, 12))
            one = one[max(free[0] - 1, 0):]
        gone = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(one, axis=0), axis=1))])
        at = np.linspace(0, min(goal, gone[-1]), rings)
        done.append(np.stack([np.interp(at, gone, one[:, k]) for k in range(3)], axis=1))
    ways, along = np.array(done), np.linspace(0, 1, rings)
    if look.get("fan"):
        # Their ends turn out a little, one more and one less.
        ways[..., 0] += (0.5 + 0.9 * spread * ahead)[:, None] * np.sign(ways[:, 5, 0])[:, None] * ramp(0.80, 1.0, along) * thick * 2.2
        ways[..., 1] -= (0.6 * (spread - 0.5) * ahead)[:, None] * ramp(0.80, 1.0, along) * thick * 2.2
    half = np.broadcast_to(thick * (0.45 + 0.55 * ramp(0, 0.10, along)) * (1 - 0.15 * along) * (1 - 0.78 * ramp(0.86, 1.0, along)), (count, rings))
    # The light ones are few, each by itself, and none of them right beside the face.
    strip = random.integers(0, 2, count)
    if look.get("streaks"):
        some = np.flatnonzero((row <= 0) & (aside > 0.9 * thick))
        chosen = some[np.linspace(0, len(some) - 1, max(int(round(look["streaks"] * count)), 1)).astype(int)]
        strip[chosen] = np.where(np.arange(len(chosen)) % 2 == 1, 3, 2)
    shell(sheet, scalp, lambda ways, skin, depth: 0.32 * ramp(0.45, 1.2, depth), 20, bright=0.62, least=0.50)
    sheet.strands("braid", look.get("times", 24), look.get("streak_colours"))
    tubes(sheet, ways, half, 0.86 * half, across(unit(ways[:, 0])), look.get("sides", 5), strip)
    return sheet


def dreads(scalp, look):
    """Matted locks, each a little crooked and of its own length."""
    thick, way, rings = look.get("thick", 0.62), look.get("way", "middle"), look.get("points", 14)
    sheet, random = Sheet(look), np.random.default_rng(9)
    apart, locks = close_by(look, thick, 0.62, 2.0, 80)
    meets = look.get("meets", False)
    roots = rooted(scalp, look, apart, locks - 20 * meets)
    if meets:
        # A row on each side of the parting first: roots laid by chance leave bare skin between two locks there.
        close = parted(scalp, look.get("parting", 0.0), 0.72 * apart, aside=0.62 * thick)
        roots = scalp.both(close, scalp.only(roots, nearest(close.points, roots.points)[1][:, 0] > 0.62 * apart))
    count, high = len(roots.points), ramp(156, 166, roots.common[:, 2])
    if way == "middle":
        high = high * ramp(0.2, 6.5, np.abs(roots.common[:, 0] - look.get("parting", 0.0)))
    long = look.get("long", 15) * (1 + 0.12 * random.standard_normal(count))
    ways = scalp.fall(roots.points - 0.15 * roots.out, roots.out, long, rings, (0.15 if way == "middle" else 0.7 * look.get("rise", 0.8)) + look.get("rise", 0.8) * high, look.get("weight", 0.26), scalp.combed(roots, way, look.get("parting", 0.0)), look.get("push", 0.9), 0.16,
                      thick * (1 + 1.6 * random.random(count) * (0.4 + 0.6 * high)), back=led(way))
    along = np.linspace(0, 1, rings)
    soft = np.exp(-0.5 * ((np.arange(rings)[:, None] - np.arange(rings)) / 1.4) ** 2)
    ways = ways + 0.32 * ramp(0, 0.4, along)[:, None] * np.einsum("st,ntk->nsk", soft / soft.sum(axis=1, keepdims=True), random.standard_normal(ways.shape))
    half = thick * (1 - 0.12 * along) * (1 - 0.50 * ramp(0.88, 1.0, along)) * (1 + 0.07 * random.standard_normal((count, rings)))
    half[:, 0] *= 0.7
    sheet.strands("lock", streaks=look.get("streak_colours"))
    tubes(sheet, ways, half, 0.92 * half, across(roots.out), look.get("sides", 6), strips(random, count, look))
    return sheet


def shade_below(scalp, dark=0.42, low=153.5, high=162.5):
    """Darker beside the neck and the cheeks, where the hair over it takes the light."""
    return lambda places: dark + (1 - dark) * ramp(low, high, scalp.common(places)[:, 2])


def corkscrew(scalp, look, roots, lengths, rings, rise, flow, room, random):
    """Strands that wind round the way they fall, one to the left, the next to the right: the ways they fall, the ways they take, how
    thick they are along these, and where the outside of each looks."""
    count, along = len(lengths), np.linspace(0, 1, rings)
    ways = scalp.fall(roots.points - 0.2 * roots.out, roots.out, lengths, rings, rise, look.get("weight", 0.17), flow, look.get("push", 0.9), 0.12, room, back=led(look.get("way")))
    wide = look.get("turn", 0.62) * ramp(0, 0.16, along) * (1 - 0.30 * ramp(0.75, 1, along))
    turns = 2 * np.pi / (look.get("pitch", 4.3) * (1 + 0.10 * random.standard_normal(count))) * np.where(np.arange(count) % 2, 1, -1)
    turn = turns[:, None] * along * lengths[:, None] + 2 * np.pi * random.random(count)[:, None]
    _, right, other = frames(ways, across(roots.out))
    wound = ways + (np.cos(turn) * wide)[..., None] * right + (np.sin(turn) * wide)[..., None] * other
    half = look.get("thick", 0.82) * (0.62 + 0.48 * np.sin(np.pi * np.clip(0.90 * along + 0.08, 0, 1))) * (1 - 0.80 * ramp(0.80, 1.0, along))
    # (Where it leaves the head, what is `other` looks down; where it hangs, to the head.)
    return ways, wound, half, -other


def rings_for(look, long):
    """How many rings a corkscrew so `long` needs: with less than six a turn one sees its corners, eight keep it round. `points` at the least."""
    # (`finer`: so many times as many.)
    return int(look.get("finer", 1) * np.clip(8 * long / look.get("pitch", 4.3) + 3, look.get("points", 11), 24))


def arches(scalp, start, top, turn, stand, crest, end, rings, dip=0.0, square=0.70, leaves=0.45, over=0.10):
    """The ways of locks that are one round arch each, from the root to the tip: they begin at `start` (n x 3), rise and lean outward at once to the arch that goes from over their `top` (n x 2: places on the level, over the crown) round
    a broad shoulder to the azimuth `turn` beside the head, and hang from there down to the heights `end` (centimetres from the middle of the head). `crest`: how high over the skull the arch is; `stand(high)`: how far out of the skull it
    hangs at heights (n x steps); `dip`: how much lower it begins (hair on both sides of a parting); `square`: 1 a circle, less a broader shoulder; `leaves`: on which share of the arch it has left its root; `over`: how far over the
    skin it stays at the least."""
    count, t = len(start), np.linspace(0, 1, 30)
    eyes = (scalp.head.eyes[2] - scalp.middle[2]) / scalp.cm
    flat = np.stack([np.sin(turn), -np.cos(turn)], axis=1)
    base = scalp.skin(azimuth(turn))[0]
    level = np.full((count, 1), eyes)
    goal = flat * (base + stand(level)[:, 0])[:, None]
    # How high the skull is under the top.
    up = np.concatenate([top, np.full((count, 1), 9.0)], axis=1)
    for _ in range(4):
        up[:, 2] = np.sqrt(np.maximum(scalp.skin(unit(up))[0] ** 2 - (top ** 2).sum(axis=1), 4.0))
    high = up[:, 2] + crest - eyes
    # It comes into the arch over its root and farther out, never back to the middle.
    way = goal - top
    gone = np.clip(((start[:, :2] - top) * way).sum(axis=1) / np.maximum((way ** 2).sum(axis=1), 1e-6) + 0.06, 0, 0.93) ** (1 / square)
    angle = np.arcsin(gone)[:, None]
    angle = angle + (0.5 * np.pi - angle) * t
    aside, down = np.sin(angle) ** square, np.cos(angle) ** square
    rise = eyes + high[:, None] * down - np.broadcast_to(dip, count)[:, None] * ramp(0.55, 0.0, aside)
    arch = np.concatenate([top[:, None] + way[:, None] * aside[..., None], rise[..., None]], axis=2)
    left = ramp(0.0, leaves, t)[:, None]
    way = start[:, None] * (1 - left) + arch * left
    far = np.linalg.norm(way, axis=2)
    ways = unit(way)
    way = ways * np.maximum(far, scalp.skin(ways)[0] + np.broadcast_to(over, count)[:, None] * scalp.head.unit / scalp.cm * ramp(0.0, 0.12, t))[..., None]
    low = eyes + (np.asarray(end) - eyes)[:, None] * np.linspace(0, 1, 30)[1:]
    hang = flat[:, None] * (base[:, None] + stand(low))[..., None]
    way = np.concatenate([way, np.concatenate([hang, low[..., None]], axis=2)], axis=1)
    for _ in range(5):
        way[:, 1:-1] = 0.25 * way[:, :-2] + 0.5 * way[:, 1:-1] + 0.25 * way[:, 2:]
    return spaced(way, rings)


def facing(ways, low=0.25):
    """Where the outside of locks looks that lie on a head and hang beside it."""
    level = np.ones(ways.shape[:2])
    return unit(ways * np.stack([level, level, low + (1 - low) * ramp(1.0, 7.0, ways[..., 2])], axis=-1))


def to_the_face(scalp, share):
    """The azimuth (radians, 0 the face) of the place beside the head that is so far behind the eyes: a `share` of the way to the front of the ear."""
    head = scalp.head
    y = (head.eyes[1] + share * (head.ear_front - head.eyes[1]) - scalp.middle[1]) / scalp.cm
    turn = np.linspace(0.3, 2.6, 200)
    ways = np.stack([np.sin(turn), -np.cos(turn), 0 * turn], axis=1)
    return float(np.interp(y, (ways * scalp.skin(ways)[0][:, None])[:, 1], turn))


def azimuth(turn, up=0.0):
    """Ways at azimuths (0 the face, the character's left positive), so high over the level (radians)."""
    turn, up = np.broadcast_arrays(np.asarray(turn, float), up)
    return np.stack([np.cos(up) * np.sin(turn), -np.cos(up) * np.cos(turn), np.sin(up)], axis=-1)


def spaced(ways, rings, lengths=None):
    """The same ways in so many even steps, each no longer than its `lengths`."""
    done = []
    for number, one in enumerate(ways):
        gone = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(one, axis=0), axis=1))])
        at = np.linspace(0, gone[-1] if lengths is None else min(lengths[number], gone[-1]), rings)
        done.append(np.stack([np.interp(at, gone, one[:, k]) for k in range(3)], axis=1))
    return np.array(done)


def shingles(scalp, root, flow, height, lengths, rings, sink=0.16, lift=0.10):
    """The ways of short locks that lie over each other on a round mass: from the ways `root` (n x 3) on along `flow` (a rule for ways, n x 3), `height(ways)` over the skin. Each begins so many gaps between the eyes under the outside
    of the mass (`sink`), beneath the one before it, and its tip stands off it (`lift`)."""
    gap, step = scalp.head.unit / scalp.cm, lengths / (rings - 1)
    way, found = unit(root), []
    for k in range(rings):
        t = k / (rings - 1)
        far = scalp.skin(way)[0] + np.maximum(height(way) - sink * gap * ramp(0.45, 0.0, t), 0.05) + lift * gap * t ** 2
        found.append(way * far[:, None])
        going = flow(way)
        going = unit(going - way * (going * way).sum(axis=1, keepdims=True))
        way = unit(way + going * (step / far)[:, None])
    return np.stack(found, axis=1)


def ribbons(scalp, look):
    """Big curls: soft flat bands that bend to and fro in their own plane, no two alike, without a parting. The first ones spring from the edge over the forehead, rise and roll outward at once; on the crown short ones lie over each other
    like shingles, from the middle outward and back; the others hang beside the head and behind it, and loosen downwards into single tips. Told in gaps between the eyes: `crest`, how high the dome is over the skull, `off`, how far they
    stand out of the head at the height of the eyes, `wider`, how much more below, `breadth`, half of how broad a band is, `bend`, how long one bend is, `sway`, how far it goes aside at the tip, `uneven`, how much shorter than the `hem` (a
    height) some end, `first`: how far behind the eyes they begin, on the way to the ear (over 1: the ear is seen). `cap_of`: all of them are short, so long, a thick cap that ends at the lobes. `lights`: some whole locks are light."""
    scalp.close_notch()
    sheet, random, gap = Sheet(look), np.random.default_rng(look.get("seed", 11)), scalp.head.unit / scalp.cm
    under, short_one, crest, off, wider = look.get("under"), look.get("cap_of", 0), look.get("crest", 0.38) * gap, look.get("off", 0.78) * gap, look.get("wider", 0.32) * gap
    bend, sway, uneven = look.get("bend", 0.62) * gap, look.get("sway", 0.13) * gap, look.get("uneven", 0.55) * gap
    sheet.strands("curl", streaks=look.get("streak_colours"))
    first, eyes = to_the_face(scalp, look.get("first", 1.0)), (scalp.head.eyes[2] - scalp.middle[2]) / scalp.cm
    end, temple = float(scalp.own(np.array([0.0, 0.0, look.get("hem", 145.0)]))[2]), to_the_face(scalp, 0.72)
    broad_at = lambda ways: ramp(0.85, 0.35, np.abs(ways[:, 2]))
    sorts = []

    def laid(ways, light=None, tip=0.0):
        sorts.append((ways, np.zeros(len(ways), bool) if light is None else light, tip))

    # None but the first ones begin near the edge over the corners of the forehead: they fell over it from there.
    clear = lambda some: (some.points[:, 1] > -0.55 * gap) | (some.depth > 0.42 * gap)

    def rolled(root, much, back=0.65):
        """Which way each of these goes: from the middle of the crown to its side and back, a little aside of its neighbours, and the lower the more down. Those near the middle go to either side: no parting opens there."""
        side, turned = np.sign(root.points[:, 0] + random.uniform(-0.45, 0.45, len(root.points)) * gap), random.uniform(-much, much, len(root.points))[:, None]
        def flow(way):
            going = unit(np.stack([1.3 * side, back + 0.9 * way[:, 1], -0.2 - 2.0 * ramp(0.8, 0.2, way[:, 2])], axis=1))
            return going + turned * cross(way, going)
        return flow

    if short_one:
        # How far the cap stands off: at the sides `off`, on the crown `crest`.
        height = lambda way: (off * broad_at(way) + crest * (1 - broad_at(way))) * ramp(-0.25, 0.10, scalp.skin(way)[1] / gap + 0.5)
        low = eyes - 0.12 * gap
        root = scalp.sample(look.get("locks", 110), look.get("close", 0.23) * gap, 0.05 * gap, 7, lambda some: (some.points[:, 2] > low) & clear(some) & ((some.common[:, 2] < under) if under else True))
        long = short_one * gap * random.uniform(0.75, 1.25, len(root.points))
        laid(shingles(scalp, root.points, rolled(root, 0.55), height if not under else lambda way: 0.5 * height(way), long, look.get("points", 12), lift=look.get("tips_off", 0.10)), random.random(len(root.points)) < look.get("light_share", 0))
    if not under:
        # The first ones: up from the edge over the forehead by a third of a gap, and outward at once, those of the middle outermost.
        edge = scalp.edge(look.get("on_edge", 0.15) * gap, 0.02 * gap, lambda some: (some.common[:, 1] < 1) & (some.common[:, 2] > 158.0))
        many = len(edge.points)
        # (Those of the middle go to either side: no parting opens there.)
        side = np.sign(edge.points[:, 0] + random.uniform(-0.28, 0.28, many) * gap)
        q = np.clip(np.abs(np.arctan2(edge.points[:, 0], -edge.points[:, 1])) / 1.0, 0, 1)
        begin = edge.points - (0.08 * gap * side * (q > 0.1))[:, None] * (1, 0, 0) + (random.uniform(0.0, 0.03, many) * gap)[:, None] * (0, 0.3, 1)
        top = np.stack([edge.points[:, 0] * 0.4, edge.points[:, 1] + (0.12 + 0.30 * (1 - q) * random.uniform(0.4, 1.0, many)) * gap], axis=1)
        full, high = 0.25 + 0.75 * (1 - q) * random.uniform(0.75, 1.0, many), crest * (0.95 - 0.8 * q) * random.uniform(0.8, 1.1, many)
        turn = side * np.where(q > 0.7, temple, first + 0.04 + 0.30 * (1 - q) * random.uniform(0.0, 1.0, many))
        stand = lambda level: 0.08 * gap + (off + wider * ramp(eyes, eyes - 0.8 * gap, level)) * full[:, None]
        stop = np.where(q > 0.7, eyes + 0.1 * gap, end + uneven * random.uniform(0, 1.2, many))
        ways = arches(scalp, begin, top, turn, stand, high, stop, 60, leaves=0.4, over=0.12 + 0.08 * full)
        long = np.full(many, 99.0) if not short_one else short_one * gap * random.uniform(1.0, 1.5, many)
        laid(spaced(ways, look.get("points", 12) + 3 if short_one else look.get("points_long", 32), long), np.isin(np.arange(many), [np.flatnonzero(side == one)[np.abs(q[side == one] - 0.28).argmin()] for one in (1, -1)]))
        # And some short ones over the middle, right behind the line: a bare patch of the cap showed there.
        near = scalp.sample(9, 0.20 * gap, 0.10 * gap, 5, lambda some: (np.abs(some.points[:, 0]) < 0.40 * gap) & (some.points[:, 1] < 0) & (some.common[:, 2] > 160) & (some.depth < 0.60 * gap))
        laid(shingles(scalp, near.points, rolled(near, 0.15, 1.9), lambda way: 0.24 * gap + 0.3 * (crest - 0.24 * gap) * ramp(-0.8, -0.4, way[:, 1]), random.uniform(0.5, 0.75, len(near.points)) * gap, 12, sink=0.20))
    if not short_one:
        if not under:
            # On the crown: short ones, one over the other like shingles.
            root = scalp.sample(look.get("crown_locks", 44), look.get("on_crown", 0.25) * gap, 0.20 * gap, 7, lambda some: (some.points[:, 2] > eyes + 1.0 * gap) & clear(some))
            many = len(root.points)
            over = random.uniform(-0.05, 0.05, many) * gap
            wide = lambda way: crest * (0.72 + 0.28 * ramp(0.45, 0.10, np.abs(way[:, 0]))) - 0.04 * gap + 0.30 * gap * ramp(0.95, 0.70, way[:, 2]) * ramp(-0.75, -0.25, way[:, 1]) + over
            order = root.points[:, 0].argsort()
            light = np.zeros(many, bool)
            light[order[np.linspace(2, many - 3, look.get("lights_on_top", 5)).astype(int)]] = True
            over = over + 0.05 * gap * light
            laid(shingles(scalp, root.points, rolled(root, 0.45), wide, random.uniform(0.9, 1.4, many) * gap, 15), light)
        # Beside the head and behind it, in three layers: the outer ones come out from under those of the crown.
        locks = look.get("locks", 60)
        for many, up, part, spread in ((int(0.44 * locks), 0.95, 1.0, 0.22), (int(0.34 * locks), 0.75, 0.62, 0.2), (int(0.22 * locks), 0.40, 0.18, 0.12)):
            turn = np.concatenate([one * np.linspace(first + (0.02 if part > 0.3 else 0.08), np.radians(176), (many + (one > 0)) // 2) for one in (1, -1)])
            many = len(turn)
            turn = turn + np.sign(turn) * random.uniform(0, 0.10, many)
            begin = azimuth(turn, min(up, 0.42 if under else 2.0))
            begin = begin * scalp.skin(begin)[0][:, None]
            full = np.clip(part + random.uniform(-spread, 0.5 * spread, many), 0.05, 1.05)
            stand = lambda level: (0.08 * gap + (off + wider * ramp(eyes, eyes - 0.8 * gap, level)) * full[:, None]) * (1 - 0.22 * ramp(2.2, 3.0, np.abs(turn)))[:, None]
            stop = end + uneven * random.uniform(-0.15, 1.0, many) ** 1.0
            light = np.zeros(many, bool)
            if part > 0.9:
                full = np.minimum(full, 1.0)
                light[[np.flatnonzero(turn * one > 0)[np.abs(turn[turn * one > 0]).argsort()][k] for one in (1, -1) for k in (0, 2)]] = True
            full = full + 0.20 * light
            laid(arches(scalp, begin, 0.75 * begin[:, :2], turn, stand, np.full(many, (0.05 if under else 0.75 * part) * crest), stop, look.get("points_long", 32) - (8 if part < 0.3 else 3), leaves=0.35, over=0.12), light, 1.0)
    found = []
    # (The light ones one sees by themselves, corners and all: they have twice as many sections.)
    sorts = [part for ways, light, loose in sorts for part in ((ways[~light], light[~light], loose), (spaced(ways[light], 2 * ways.shape[1]), light[light], loose)) if len(part[0])]
    for ways, light, loose in sorts:
        count, rings = ways.shape[:2]
        gone = np.concatenate([np.zeros((count, 1)), np.cumsum(np.linalg.norm(np.diff(ways, axis=1), axis=2), axis=1)], axis=1)
        along, long = np.linspace(0, 1, rings), gone[:, -1:]
        # (Those over the forehead and beside the face look to the front as well: one sees them broad from there.)
        out = facing(ways)
        out = unit(out + (1.3 * ramp(0.60, -0.35, unit(ways)[..., 1]))[..., None] * np.array([0, -1, 0]))
        aside = unit(cross(unit(np.gradient(ways, axis=1)), out))
        # Each bends in its own plane, at its own places and by its own measure, the stronger the nearer to the tip.
        turns = np.pi * gone / (bend * random.uniform(0.85, 1.25, count))[:, None] + 2 * np.pi * random.random(count)[:, None]
        much = sway * random.uniform(0.75, 1.2, count)[:, None] * (0.35 * ramp(0.0, 0.25 * gap, gone) + 0.65 * ramp(0.15, 1.0, gone / np.minimum(long, 2.6 * gap)))
        ways = ways + (np.sin(turns) * much)[..., None] * aside + (0.35 * np.sin(turns + 1.3) * much)[..., None] * out
        # The tips turn outward, one more and one less, and stand by themselves.
        far = random.uniform(-0.05, 0.30, count) * loose
        ways = ways + (far[:, None] * gap * ramp(0.72, 1.0, along))[..., None] * unit(ways * (1, 1, 0)) + (random.uniform(-0.16, 0.16, count)[:, None] * loose * gap * ramp(0.65, 1.0, along))[..., None] * aside
        deep = ways[..., 2] < -6
        if deep.any():
            ways[deep] = scalp.off(ways[deep], 0.45)
        half = look.get("breadth", 0.155) * gap * (0.70 + 0.40 * ramp(0.0, 0.14, along)) * np.sqrt(np.maximum(1 - ramp(0.70, 1.02, along) ** 1.5, 0.02)) * clipped(random, count, 0.12, 0.8, 1.25)[:, None]
        strip = random.integers(0, 2, count) + 2 * (light & bool((look.get("lights") or look.get("light_share")) and look.get("streak_colours")))
        tubes(sheet, ways, half, 0.55 * half, out, look.get("sides", 4), strip, flat=True)
        found.append(ways[:, 2:max(int(0.70 * rings), 4):2 if light.any() else 1].reshape(-1, 3))
    # What is behind them: a matt dark mass, that comes thin to the edge over the forehead.
    mass = np.concatenate(found)
    place, depth = scalp.common(mass), scalp.skin(unit(mass))[1]
    mass = mass[((place[:, 1] > 4.5) | ((depth > 3.6) & (place[:, 2] > 160))) & (mass[:, 2] > eyes - 0.7 * gap)]
    mass = mass * (1 - (0.26 * gap + 0.6 * ramp(5.0, -4.0, mass[:, 1])) / np.linalg.norm(mass, axis=1))[:, None]
    cloud_under(sheet, scalp, look, mass, 1.0)
    return sheet


def cloud_under(sheet, scalp, look, mass, size):
    """The dark mass under loose locks, without lines and well behind the edge of the hair: a band of it with lines like the teeth of a comb showed there."""
    thick = lambda places, depth: cover(scalp, look, 0.40)(places, depth) * ramp(0.9, 2.2, depth)
    cloud(sheet, NOWHERE, mass, np.full(len(mass), size), look.get("grid", 18), scalp, round_off=3, swirl=0, colour=look.get("cap", 0.75), deep=0.25, shadow=shade_below(scalp, 0.55), cover=thick)


def long_waves(scalp, look):
    """Long hair from a thin short parting: broad parallel locks, each one of them whole from the root to the tip. They spring at the edge over the forehead or at the parting, rise and lean outward in one round arch over a soft hump, and fall
    beside the face over its rim and over the ear, broader downwards, in one long wave all are in. Told in gaps between the eyes: `off`, how much broader than the face they are at the height of the eyes, `wider`, how much more at the
    shoulders, `crest`, how high the humps are, `swing`, how far a lock swings to each side, `bends`, how long two of its bends are, `breadth`, half of how broad a lock is. `hem`: the height they end at; `inward`: how far the tips turn in;
    `first`: how far behind the eyes they begin, on the way to the ear."""
    scalp.close_notch()
    sheet, random, gap = Sheet(look), np.random.default_rng(look.get("seed", 11)), scalp.head.unit / scalp.cm
    rings, off, wider, crest, parting = look.get("points", 40), look.get("off", 0.33) * gap, look.get("wider", 0.30) * gap, look.get("crest", 0.42) * gap, look.get("parting", 0.0)
    sheet.strands("curl", streaks=look.get("streak_colours"))
    first, eyes = to_the_face(scalp, look.get("first", 0.48)), (scalp.head.eyes[2] - scalp.middle[2]) / scalp.cm
    end = float(scalp.own(np.array([0.0, 0.0, look.get("hem", 134.0)]))[2])
    jaw, chest = eyes - 1.1 * gap, eyes - 2.4 * gap
    row = parted(scalp, parting, look.get("along", 0.19) * gap, 0.30, back=look.get("back", 9.5), deep=0.34 * gap)
    # (On which side of the parting a place of those rows is: they run on a round head, and not at one breadth.)
    beside = unit(row.points)[:, 0] - unit(scalp.own(np.array([parting, MIDDLE[1], MIDDLE[2]])) * (1, 0, 0) + (0, 0, 9.0))[0]
    parts = []
    for side in (1, -1):
        # From the parting, back to the crown and over it: they fall one behind the other round to the nape.
        mine = np.flatnonzero(side * beside > 0)
        mine = mine[row.points[mine, 1].argsort()]
        q = np.linspace(0, 1, len(mine))
        begin = row.points[mine] - (0.80 * side, 0, 0)
        parts.append((begin, begin[:, :2] + 0, side * (first + 0.24 + (np.radians(176) - first - 0.24) * q ** 0.9), random.uniform(0.85, 1.0, len(mine)), crest * (1.0 - 0.2 * q), 0 * q + 0.2, 0.7 * (1 - q) ** 2))
        # Under them, over the ear and behind it: what fills the room to the head.
        for many, part, up in ((look.get("under_locks", 6), 0.12, 0.55), (look.get("under_locks", 6) - 1, 0.55, 0.75)):
            around = side * np.linspace(first + 0.12 + 0.12 * (part > 0.3), np.radians(172), many)
            begin = azimuth(around, up)
            begin = begin * scalp.skin(begin)[0][:, None]
            parts.append((begin, 0.6 * begin[:, :2], around, np.full(many, part), np.full(many, 0.1), np.full(many, 0.4), np.zeros(many)))
    # The first ones, from the front of the parting: they run outward and down along the edge, one behind the other, lying on the skin with their side, over the corner of the forehead to the end of the brow, and hang from there.
    first_ones, laps = look.get("first_ones", 8), []
    for side in (1, -1):
        for number in range(first_ones):
            share = number / (first_ones - 1)
            line = scalp.edge(0.12 * gap, (0.05 + 0.62 * share) * gap, lambda some: (side * (some.points[:, 0] - parting * (1 - ramp(0, 0.6 * gap, np.abs(some.points[:, 0] - parting)))) > 0.02 * gap) & (some.points[:, 1] < 2.0) & (some.points[:, 2] > eyes + (0.32 + 0.42 * share) * gap))
            line = line.points[np.argsort(-line.points[:, 2] + 0.35 * np.abs(line.points[:, 0]))]
            t = np.linspace(0, 1, len(line))
            laps.append((line + unit(line) * ((0.03 + (0.02 + 0.44 * share) * np.sin(0.5 * np.pi * np.clip(1.6 * t, 0, 1)) ** 0.8) * gap)[:, None], side, share))
    parts += [(np.zeros((len(laps), 3)), np.zeros((len(laps), 2)), np.array([side * (first + 0.10 * share) for _, side, share in laps]), np.array([0.05 + 0.90 * share for *_, share in laps]), np.zeros(len(laps)), np.ones(len(laps)), np.ones(len(laps)))]
    start, top, turn, full, hump, leaves, ahead = (np.concatenate(some) for some in zip(*parts))
    count, along = len(start), np.linspace(0, 1, rings)
    behind, before = 1 - 0.40 * ramp(1.9, 2.9, np.abs(turn)), ramp(2.0, 1.3, np.abs(turn))
    # The inner ones go in with the cheek, under the jaw; the outer ones farther out the lower they are.
    stand = lambda high: (0.06 * gap + (off + wider * ramp(eyes, chest, high)) * full[:, None]) * behind[:, None] - (0.48 * gap * ramp(eyes - 0.2 * gap, jaw - 0.25 * gap, high) * (1 - full[:, None]) * before[:, None])
    ends = end + random.uniform(-1.8, 2.6, count) * look.get("uneven", 1.0) + 1.2 * (1 - full)
    sorts = [np.flatnonzero(leaves == share) for share in (0.2, 0.4, 1.0)]
    ways = [arches(scalp, start[some], top[some], turn[some], lambda high, some=some: stand_of(stand, high, some, count), hump[some], ends[some], rings, dip=0.22 * gap * (share == 0.2), leaves=share, over=0.05) for share, some in zip((0.2, 0.4), sorts)]
    low = np.zeros((count, 24))
    low[sorts[2]] = eyes - 0.25 * gap + (ends[sorts[2]] - eyes + 0.25 * gap)[:, None] * np.linspace(0, 1, 24)
    far = stand(low)
    hung = []
    for number, (line, side, _) in zip(sorts[2], laps):
        flat = azimuth(turn[number])
        way = spaced([np.concatenate([line, flat * (scalp.skin(flat[None])[0] + far[number])[:, None] + UP * low[number][:, None]])], 90)[0]
        # (From the skin out to where it hangs in one soft swing, without a corner.)
        for _ in range(70):
            way[1:-1] = 0.25 * way[:-2] + 0.5 * way[1:-1] + 0.25 * way[2:]
        off_it = np.linalg.norm(way, axis=1)
        hung.append(unit(way) * np.where(way[:, 2] > eyes, np.maximum(off_it, scalp.skin(unit(way))[0] + 0.05 * gap), off_it)[:, None])
    ways = np.concatenate([*ways, spaced(hung, rings)])
    order = np.concatenate(sorts)
    turn, full, ahead, before = turn[order], full[order], ahead[order], before[order]
    # Their broad side looks out of the arch, and beside the face to the front as well.
    out = unit(unit((ways - np.array([0, 0, eyes])) * np.stack([np.ones((count, rings)), np.ones((count, rings)), ramp(eyes - 0.2 * gap, eyes + 0.4 * gap, ways[..., 2])], axis=-1)) + (1.3 * ahead)[:, None, None] * np.array([0, -1, 0]))
    # One wave for all, by the height: the locks lie side by side in it.
    high = ways[..., 2]
    wave = 2 * np.pi * high / (look.get("bends", 1.08) * gap) + random.normal(0, 0.12, count)[:, None]
    swing = look.get("swing", 0.085) * gap * ramp(eyes + 0.5 * gap, eyes - 0.3 * gap, high)
    round_it = np.stack([np.sin(turn) + 0.8 * np.abs(np.cos(turn)) * np.sign(turn), 0.8 * np.sin(np.abs(turn)) - np.cos(turn), 0 * turn], axis=1)
    tips = full * random.uniform(-0.7, 1.0, count) * look.get("inward", 0.5)
    ways = ways + (np.sin(wave) * swing)[..., None] * round_it[:, None] - (tips[:, None] * ramp(0.85, 1.0, along))[..., None] * unit(ways * (1, 1, 0))
    # On the chest and the shoulders they lie on the clothes.
    ways[..., 1] -= look.get("ahead", 0.38) * gap * ramp(jaw, chest, ways[..., 2]) * before[:, None]
    low = ways[..., 2] < -6
    for _ in range(2):
        ways[low] = scalp.off(ways[low], 0.55)
    for _ in range(3):
        ways[:, 1:-1] = np.where(low[:, 1:-1, None], 0.2 * ways[:, :-2] + 0.6 * ways[:, 1:-1] + 0.2 * ways[:, 2:], ways[:, 1:-1])
    half = look.get("breadth", 0.115) * gap * (0.70 + 0.45 * ramp(0.0, 0.10, along)) * (1 - 0.86 * ramp(0.84, 1.0, along)) * clipped(random, count, 0.10, 0.8, 1.2)[:, None]
    down = np.maximum.accumulate(np.clip(0.26 * np.clip(along / 0.3, 0, 1) + 0.72 * np.clip((eyes + 0.5 * gap - high) / (eyes + 0.5 * gap - end), 0, 1), 0, 1), axis=1)
    tubes(sheet, ways, half, (0.30 + 0.20 * ramp(0.02, 0.15, along)) * half, out, look.get("sides", 4), strips(random, count, look), down, flat=True)
    mass = (ways - 0.17 * gap * out)[:, 3:int(0.78 * rings)].reshape(-1, 3)
    place, depth = scalp.common(mass), scalp.skin(unit(mass))[1]
    mass = mass[(place[:, 1] > 2.6) | ((depth > 1.2) & (place[:, 2] > 160))]
    cloud_under(sheet, scalp, look, mass, 0.9)
    return sheet


def stand_of(stand, high, some, count):
    """What a rule for all the locks (`stand`, of heights n x steps) says of `some` of them."""
    whole = np.zeros((count, high.shape[1]))
    whole[some] = high
    return stand(whole)[some]


def curls(scalp, look):
    """Loose corkscrews. Over the parting shorter ones lie this way and that, and what is under all of them is one dark mass. Or broad bands (`ribbons`)."""
    if look.get("ribs"):
        return toon_hair_flow.crown_of_curls(scalp, look)
    if look.get("ribbons"):
        return ribbons(scalp, look)
    scalp.close_notch()
    way, parting, lift, long = look.get("way", "middle"), look.get("parting", 0.0), look.get("lift", 1.0), look.get("long", 22)
    sheet, random, seed = Sheet(look), np.random.default_rng(11), look.get("seed", 2)
    sheet.strands("curl", streaks=look.get("streak_colours"))
    roots = rooted(scalp, look, *close_by(look, look.get("thick", 0.82), 0.82, 2.05, 56), 0.12 if way == "middle" else 0)
    count, high = len(roots.points), ramp(155, 166, roots.common[:, 2])
    lengths = long * (1 + 0.08 * random.standard_normal(count)) * (0.84 + 0.22 * high)
    if long < 12:
        # Short ones are cut to one height: what grows over the ears ends there, and the nape stays clear.
        lengths = np.minimum(lengths, np.maximum(roots.common[:, 2] - look.get("hem", 152.5), 0) + 2.4)
    else:
        # Long ones end in a bow, higher behind the neck than at its sides: neck and collar show there, and none lie on the back in a point.
        x, y, z = roots.common.T
        hem = 162.4 - 0.95 * long + look.get("bow", 5.5) * ramp(6.5, 1.5, np.abs(x))
        lengths = np.where(y > 4, np.minimum(lengths, np.maximum(z - hem, 0) + 2.4), lengths)
    ways, wound, half, outside = corkscrew(scalp, look, roots, lengths, rings_for(look, long), (0.55 + 0.9 * high) * lift, scalp.combed(roots, way, parting),
                                         1.0 + 1.9 * lift * random.random(count) * (0.45 + 0.55 * high) + 0.5 * lift, random)
    # Light locks lie over the others, all round, those beside the face as well, and on top.
    strip = strips(random, count, look, light_ones(look, scalp.common(ways[:, int(0.6 * ways.shape[1])]), 0.9))
    half = half * np.where(strip > 1, 0.90, 1.0)[:, None]
    tubes(sheet, wound, 1.10 * half, 0.95 * half, outside, look.get("sides", 3), strip, flat=True)
    if look.get("fringe") and not look.get("under"):
        fringe(sheet, scalp, look, random, look.get("turn", 0.62))
    inner = ways[:, 1:int(0.66 * ways.shape[1]):2].reshape(-1, 3)
    under, sizes = [roots.points, inner - unit(inner)], [np.full(count, 0.9), np.full(len(inner), 1.35)]
    wide = look.get("crown", 3.3)
    if wide and not look.get("under"):
        short_one = np.clip(0.40 * long, 5.5, 8.5)
        beds = [(scalp.sample(260, look.get("crown_apart", 1.75), 0.18, seed + 5, lambda some: (np.abs(some.common[:, 0] - parting) < wide) & (some.common[:, 1] < 5) & (some.common[:, 2] > 162.2)), short_one)]
        if look.get("rim"):
            # Small ones all along the edge over the forehead and down before the ears, or one sees a smooth dome there.
            beds.append((scalp.edge(look["rim"], 0.5, lambda some: (some.common[:, 1] < 4.5) & (some.common[:, 2] > 157.5)), 0.62 * short_one))
        for roots, short_one in beds:
            count, turn, x = len(roots.points), 2 * np.pi * random.random(len(roots.points)), roots.common[:, 0] - parting
            flow = np.stack([0.75 * np.cos(turn) + 0.8 * np.tanh(x / 1.6) + np.where(np.arange(count) % 2, 0.35, -0.35), 0.8 * np.sin(turn) - 0.35 * (roots.common[:, 1] < 0), np.zeros(count)], axis=1)
            flow, lengths = unit(flow - roots.out * (flow * roots.out).sum(axis=1, keepdims=True)), short_one * (1 + 0.14 * random.standard_normal(count))
            ways, wound, half, outside = corkscrew(scalp, look, roots, lengths, rings_for(look, short_one), 1.25 * lift + 0.25, flow, 1.5 * lift + 1.1 * random.random(count) + 0.7, random)
            strip = strips(random, count, look, light_ones(look, scalp.common(ways[:, ways.shape[1] // 2]), 0.8))
            half = half * np.where(strip > 1, 0.90, 1.0)[:, None]
            tubes(sheet, wound, 1.10 * half, 0.95 * half, outside, look.get("sides", 3), strip, flat=True)
            inner = ways[:, 1:int(0.7 * ways.shape[1])].reshape(-1, 3)
            under += [roots.points, inner - unit(inner)]
            sizes += [np.full(count, 0.9), np.full(len(inner), 1.05)]
    cloud(sheet, NOWHERE, np.concatenate(under), np.concatenate(sizes), look.get("grid", 14), scalp, swirl=0.45, colour=0.9, deep=0.8, shadow=shade_below(scalp, 0.45), lines=strands_round(scalp), cover=cover(scalp, look))
    return sheet


def fringe(sheet, scalp, look, random, wound=0.0):
    """Locks from behind the edge of the hair down over the forehead, 1 as far as the brows: broad flat ones side by side, or `wound` so wide."""
    long, brow = look["fringe"], (scalp.head.brow - scalp.middle[2]) / scalp.cm
    curly, found = wound > 0, []
    xs = np.linspace(-5.0, 5.0, 11 if curly else 9)
    for row, deep in enumerate((0.9, 2.3)):
        for x in xs + (0 if row else 0.5 * (xs[1] - xs[0])) * (abs(xs[0]) > 0):
            if abs(x) > 5.4:
                continue
            turn = np.linspace(0.5, -1.35, 260)
            side = scalp.own(np.array([x, MIDDLE[1], MIDDLE[2]]))[0]
            ways = unit(np.stack([np.full(len(turn), side), 9.0 * np.sin(turn), 9.0 * np.cos(turn)], axis=1))
            far, depth = scalp.skin(ways)
            line = ways * far[:, None]
            inside = np.flatnonzero(depth > deep)
            if not len(inside):
                continue
            first = inside[-1]
            edge = line[np.flatnonzero(depth > 0)[-1], 2]
            goal = edge + long * (brow + 0.25 + 0.9 * (abs(x) / 5) ** 2 * (0.4 if curly else -0.6) - edge)
            last = first + max(int(np.argmax(line[first:, 2] < goal)) if (line[first:, 2] < goal).any() else len(line) - 1 - first, 6)
            found.append((line[first:last], ways[first:last], row))
    rings = 12 if curly else 8
    lines, outs, rows_ = [], [], []
    for line, ways, row in found:
        way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
        at = np.linspace(0, way[-1] * (1 + 0.05 * random.standard_normal()), rings)
        lines.append(np.stack([np.interp(at, way, line[:, k]) for k in range(3)], axis=1))
        outs.append(unit(np.stack([np.interp(at, way, ways[:, k]) for k in range(3)], axis=1)))
        rows_.append(row)
    lines, outs, rows_, along = np.array(lines), np.array(outs), np.array(rows_), np.linspace(0, 1, rings)
    lift = 0.30 + (0.55 + 0.35 * rows_)[:, None] * np.sin(np.pi * np.clip(0.75 * along + 0.12, 0, 1)) - 0.55 * ramp(0.12, 0, along)
    lines = lines + outs * lift[..., None]
    aside = unit(cross(unit(np.gradient(lines, axis=1)), outs))
    if curly:
        turn = 2 * np.pi * along * 1.6 * np.where(np.arange(len(lines)) % 2, 1, -1)[:, None] + 2 * np.pi * random.random(len(lines))[:, None]
        lines = lines + 0.55 * wound * (np.cos(turn)[..., None] * aside + (0.9 + np.sin(turn))[..., None] * outs)
    broad = (0.72 if curly else 1.02) * (0.70 + 0.35 * np.sin(np.pi * np.clip(0.85 * along + 0.1, 0, 1))) * (1 - 0.70 * ramp(0.72, 1.0, along)) * clipped(random, len(lines), 0.10, 0.8, 1.25)[:, None]
    tubes(sheet, lines, broad, (0.85 if curly else 0.34) * broad, outs, 4, strips(random, len(lines), look), np.linspace(0.12, 0.72, rings)[None], flat=True)


def waves(scalp, look):
    """Wavy or straight hair in broad locks, flat ones, that swing as one; along the parting a close row of them hides the skin. Or as `long_waves` (`bell`)."""
    if look.get("hem_at"):
        return toon_hair_flow.parted_waves(scalp, look)
    if look.get("bell"):
        return long_waves(scalp, look)
    way, parting, lift, long = look.get("way", "middle"), look.get("parting", 0.0), look.get("lift", 0.6), look.get("long", 30)
    rings = look.get("points") or int(look.get("finer", 1) * np.clip(4.6 * long / look.get("pitch", 8.5) + 4, 11, 20))
    sheet, random, seed = Sheet(look), np.random.default_rng(11), look.get("seed", 2)
    middle = way == "middle"
    roots = rooted(scalp, look, *close_by(look, look.get("thick", 1.5), 1.5, 2.25, 46), 0.12 if middle else 0)
    first = len(roots.points)
    lengths = long * (1 + 0.07 * random.standard_normal(first)) * (0.86 + 0.18 * ramp(155, 166, roots.common[:, 2]))
    if middle and not look.get("under"):
        row = parted(scalp, parting, look.get("parting_apart", 2.0))
        roots = scalp.both(roots, row)
        lengths = np.concatenate([lengths, long * (0.93 + 0.10 * random.random(len(row.points)))])
    count, high = len(roots.points), ramp(155, 166, roots.common[:, 2])
    above = np.arange(count) >= first
    # A lock begins in a point. Those of the parting do so under their neighbours of the other side, or a wedge of skin would stay open between them.
    start = roots.points - 0.25 * roots.out - (above * 0.8 * np.sign(roots.common[:, 0] - parting))[:, None] * (1, 0, 0) - 0.2 * above[:, None] * roots.out
    ways = scalp.fall(start, roots.out, lengths, rings, (0.35 + 0.5 * high) * lift, look.get("weight", 0.30), scalp.combed(roots, way, parting), look.get("push", 1.0), 0.12,
                      0.45 + 1.6 * lift * random.random(count) * (0.35 + 0.65 * high) + 0.4 * lift + 0.55 * lift * above, back=led(way))
    along = np.linspace(0, 1, rings)
    out = unit(unit(ways) * (1, 1, 0.25))
    aside = unit(cross(unit(np.gradient(ways, axis=1)), out))
    # The wave a lock is in goes by its height, so that crests run round the head from lock to lock.
    where = scalp.common(ways) - MIDDLE
    swing = look.get("wave", 0.80) * ramp(0.10, 0.50, along)
    turn = -2 * np.pi / look.get("pitch", 8.5) * where[..., 2] + random.normal(0, look.get("loose", 0.42), count)[:, None] + 0.8 * np.sin(np.arctan2(where[:, -1, 0], where[:, -1, 1]))[:, None]
    ways = ways + (np.sin(turn) * swing)[..., None] * aside + (0.5 * np.cos(turn) * swing)[..., None] * out
    ways = ways - (look.get("inward", 1.1) * ramp(0.80, 1.0, along))[:, None] * out
    # Neither the swing nor the ends, which turn in, go into the neck or the clothes.
    low = where[..., 2] < -8
    ways[low] = scalp.off(ways[low], 0.35)
    def kept(points):
        # Nor do their edges, where one lies flat across a shoulder.
        low = scalp.common(points)[:, 2] - MIDDLE[2] < -8
        points[low] = scalp.off(points[low], 0.05)
        return points
    root = np.where(above, 0.80, 0.62)[:, None]
    half = look.get("thick", 1.5) * (root + (1.05 - root) * np.sin(np.pi * np.clip(0.80 * along + 0.10, 0, 1))) * (1 - 0.72 * ramp(0.80, 1.0, along)) * clipped(random, count, 0.14, 0.75, 1.35)[:, None]
    sheet.strands("curl", streaks=look.get("streak_colours"))
    # The colour of the tips comes by height, the same all round the head: by the length of each, one from the parting is light where its neighbour is still dark.
    high = scalp.common(ways)[..., 2]
    fallen = np.maximum.accumulate(np.clip((158 - high) / (158 - min(np.median(high[:, -1]), 150)), 0, 1), axis=1)
    down = 0.36 * np.clip(along / 0.30, 0, 1) + 0.62 * fallen
    tubes(sheet, ways, half, 0.55 * half * np.clip(7 * along + 0.35, 0, 1), -aside[:, 0], look.get("sides", 4), strips(random, count, look), down, flat=True, kept=kept)
    if look.get("fringe") and not look.get("under"):
        fringe(sheet, scalp, look, random)
    # The mass under them, behind the cheeks.
    inner = ways[:, 1:int(rings * look.get("full", 0.80))].reshape(-1, 3)
    inner = inner - 0.95 * unit(inner)
    there, depth = scalp.common(inner), scalp.skin(unit(inner))[1]
    inner = inner[(there[:, 1] > look.get("mass_from", 2.6)) | ((depth > 1.5) & (there[:, 2] > 158))]
    deep = roots.depth > 1.3
    def shadow(places):
        x, y, z = scalp.common(places).T
        return 0.40 + 0.60 * np.maximum(ramp(157, 164, z), ramp(3.2, 6.5, y + 0.55 * np.clip(np.abs(x) - 6.5, 0, 5)))
    def lines(places):
        x, y, z = (scalp.common(places) - MIDDLE).T
        round_it = np.arctan2(x, y)
        return 0.62 + 0.42 * np.sin(34 * round_it + 1.1 * np.sin(0.75 * z)) + 0.16 * np.sin(83 * round_it + 2 * np.sin(0.6 * z))
    tips = lambda places: 0.75 * ramp(158, 146, scalp.common(places)[:, 2])
    cloud(sheet, NOWHERE, np.concatenate([roots.points[deep], inner]), np.concatenate([np.full(deep.sum(), 0.7), np.full(len(inner), 1.0)]), look.get("grid", 15), scalp, round_off=3, swirl=0, lines=lines,
          colour=0.92, tips=tips, deep=0.4, shadow=shadow, cover=cover(scalp, look))
    return sheet


# ---- close to the head

def tied_at(look, high=0.0):
    """The place on the common head where hair is tied up: `at`, or by how `high` it is on the back of the head."""
    if look.get("at"):
        return look["at"]
    up = np.radians(np.interp(look.get("high", high), (-1, 0, 1), (-9, 41.3, 78)))
    return tuple(MIDDLE + 10.92 * np.array([0, np.cos(up), np.sin(up)]))


def to_one_place(scalp, goal, furrow=0.16, lines=44, depth=1.0):
    """Hair combed to one place of the head: how light its lines are, and how deep its furrows, at places on it."""
    goal = unit(scalp.own(np.array(goal, float)))
    right = unit(np.cross(goal, (0.2, 0.9, 0.3)))
    ahead = np.cross(goal, right)
    def turn(places):
        ways = unit(places)
        return np.arctan2(ways @ ahead, ways @ right)
    bright = lambda places: 0.55 + 0.25 * (1 - depth) + depth * (0.38 * np.sin(lines * turn(places)) + 0.18 * np.sin(2.7 * lines * turn(places) + 1.3))
    return bright, lambda places: furrow * np.sin(0.5 * lines * turn(places))


def curly_ball(sheet, middle, radius, clump, parts, part, seed):
    """A ball of curls: a puff."""
    begin = sheet.look.get("tip_from", 0.35)
    random, ways = np.random.default_rng(seed), ball(12)[0]
    places = ways * (1, 1, 0.92) * (radius - 0.72 * clump)
    order = random.permutation(len(places))
    places = places[order[thinned(places[order], 1.08 * clump)]]
    balls = np.concatenate([places + random.normal(0, 0.12 * clump, places.shape), NOWHERE[None]]) + middle
    sizes = np.append(clump * clipped(random, len(places), 0.17, 0.72, 1.4), 0.78 * radius)
    cloud(sheet, middle, balls, sizes, parts, part=part, swirl=0.9, whole=True, tips=lambda places: ramp(begin, 1.0, np.linalg.norm(places - middle, axis=-1) / (radius + 0.4 * clump)))


def puffs(scalp, look):
    """Combed close to the head, and a ball of curls at each of the places `at`, with a band round its foot."""
    sheet, size, places = Sheet(look), look.get("size", 4.6), look.get("at", [(0, 8.6, 167.6)])
    combs, xs = [to_one_place(scalp, place, look.get("groove", 0.16), look.get("lines", 44), look.get("line_depth", 1.0)) for place in places], np.array([place[0] for place in places])
    def of_its_side(which):
        def value(points):
            if len(combs) == 1:
                return combs[0][which](points)
            return np.where(points[:, 0] > 0, combs[int(xs.argmax())][which](points), combs[int(xs.argmin())][which](points))
        return value
    furrows = of_its_side(1)
    shell(sheet, scalp, lambda ways, skin, depth: 0.30 * ramp(0.03, 0.73, depth) * (1 + furrows(skin)), look.get("shell", 24), (0, 0, 2 / 3), of_its_side(0), 0.95, 0.20)
    band = sheet.plain(0, ("tie", (240, 180, 30)))
    for number, place in enumerate(places):
        way = unit(scalp.own(np.array(place, float)))
        foot = way * scalp.skin(way[None])[0]
        curly_ball(sheet, foot + way * (0.80 * size + 0.5), size, look.get("clump", 1.35), look.get("grid", 16 if len(places) == 1 else 13), (2 / 3, number / 3, 1 / 3), 5 + number)
        ring(sheet, foot + 0.55 * way, way, 0.36 * size, 0.48, band, 22, 7, 0.22)
    return sheet


def rows(scalp, count, wide=76.0, steps=26):
    """The ways of cornrows on the scalp, from the edge over the forehead to the back of the head, where they come together (n x steps x 3). `wide` is how far down the
    sides they go at the most, in degrees: no farther than they clear the ears, for one that ends there hangs beside the neck."""
    found, turn = [], np.linspace(-1.25, 1.75, 150)
    def lane(aside):
        ways = np.cos(turn)[:, None] * np.array([np.sin(aside), 0, np.cos(aside)]) + np.sin(turn)[:, None] * np.array([0, 1.0, 0])
        far, depth = scalp.skin(ways)
        inside = np.flatnonzero(depth > 0.22)
        return ways * far[:, None], max(np.split(inside, np.flatnonzero(np.diff(inside) > 1) + 1), key=len)
    def reach(side):
        for angle in np.arange(wide, 40, -2.0):
            run = lane(np.radians(side * angle))[1]
            if len(run) and turn[run[-1]] > 1.4:
                return side * angle
        return side * 40.0
    for aside in np.radians(np.linspace(reach(-1), reach(1), count)):
        line, run = lane(aside)
        if len(run) < 12:
            continue
        line = line[run]
        way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
        found.append(np.stack([np.interp(np.linspace(0, way[-1], steps), way, line[:, k]) for k in range(3)], axis=1))
    return np.array(found)


def cornrows(scalp, look):
    """Braids close to the head, straight back. At the nape they hang free (`ends`), with `beads`, or run into a `bun`."""
    sheet, thick = Sheet(look), look.get("thick", 0.62)
    lanes = rows(scalp, look.get("locks", 12), look.get("wide", 76.0))
    count, steps, out = len(lanes), lanes.shape[1], unit(lanes)
    sheet.strands("braid", look.get("times", 24), look.get("streak_colours"))
    half = np.broadcast_to(thick * (0.55 + 0.45 * ramp(0, 0.12, np.linspace(0, 1, steps))), (count, steps))
    kinds = np.arange(count) % 2
    tubes(sheet, lanes + out * 0.28 * thick, half, 0.80 * half, unit(cross(lanes[:, 1] - lanes[:, 0], out[:, 0])), 6, kinds)
    ends, last, away = look.get("ends", 7.0), lanes[:, -1], out[:, -1]
    if look.get("bun"):
        size, way = look["bun"], unit(scalp.own(np.array(look.get("bun_at", (0, 11.6, 154.4)), float)))
        foot = way * (scalp.skin(way[None])[0] + 0.25)
        right = unit(np.cross(way, UP))
        ahead, t = np.cross(way, right), np.linspace(0, 1, 40)
        for number, start in enumerate((0, np.pi)):
            turn, near, over = 3.8 * np.pi * t + start, 0.74 * size * (1 - 0.80 * t ** 1.15), 0.80 * size * (0.25 + 0.95 * t ** 0.8)
            coil = foot + np.cos(turn)[:, None] * right * near[:, None] + np.sin(turn)[:, None] * ahead * near[:, None] + way * over[:, None]
            tubes(sheet, coil[None], 0.92 * (0.75 + 0.25 * np.sin(np.pi * np.clip(1.1 * t, 0, 1)))[None], 0.92 * (0.75 + 0.25 * np.sin(np.pi * np.clip(1.1 * t, 0, 1)))[None], way[None], 6, number)
        # The rows run on into it.
        t = np.linspace(0, 1, 6)[None, :, None]
        start, goal = last + 0.3 * thick * away, foot + 0.62 * size * unit(last - foot) + 0.35 * size * way
        run = start[:, None] * (1 - t) + goal[:, None] * t
        run = run + 0.55 * np.sin(np.pi * t) * unit(run)
        tubes(sheet, run, 0.8 * thick, 0.8 * thick, np.broadcast_to(way, (count, 3)), 5, kinds, np.linspace(0.05, 0.35, 6)[None])
    if ends > 0:
        t = np.linspace(0, 1, 8)
        room = look.get("off", 0.8)
        hanging = last[:, None] + away[:, None] * (0.3 * thick + room * np.sin(0.8 * np.pi * t))[:, None] - UP * (ends * t)[:, None]
        hanging = np.stack([scalp.off(hanging[:, k], np.full(count, 0.8 * thick)) for k in range(8)], axis=1)
        half = np.broadcast_to(0.72 * thick * (1 - 0.35 * t), (count, 8))
        tubes(sheet, hanging, half, half, unit(cross(np.broadcast_to(UP, away.shape), away)), 5, kinds, np.linspace(0.05, 0.35, 8)[None])
        if look.get("beads"):
            colours = [sheet.plain(k, ("beads", k)) for k in range(2)]
            for one in hanging:
                for k in range(2):
                    ring(sheet, one[5 + k], one[6 + k] - one[4 + k], 0.24, 0.32, colours[k], 8, 6)
    return sheet


def ponytail(scalp, look):
    """Combed back to one place and held there by a band, from which it falls."""
    sheet, random, kind, goal = Sheet(look), np.random.default_rng(6), look.get("kind", "waves"), tied_at(look)
    bright, furrow = to_one_place(scalp, goal, look.get("groove", 0.18), look.get("lines", 44), look.get("line_depth", 1.0))
    if look.get("drawn"):
        # (`drawn`: broad strands of uneven breadth drawn back to the band, so many centimetres high, with a little more height behind the forehead: no smooth helmet.)
        goal_way = unit(scalp.own(np.array(goal, float)))
        one = unit(np.cross(goal_way, (0.2, 0.9, 0.3)))
        two, dice = np.cross(goal_way, one), np.random.default_rng(16)
        breadth = dice.uniform(0.6, 1.6, 26)
        starts, tone = np.concatenate([[0], np.cumsum(breadth / breadth.sum())]) * 2 * np.pi - np.pi, dice.uniform(-0.12, 0.14, 26)
        def strand(places):
            ways = unit(places)
            angle = np.arctan2(ways @ two, ways @ one) + 0.05 * np.sin(0.5 * scalp.common(places)[:, 1])
            angle = (angle + np.pi) % (2 * np.pi) - np.pi
            number = np.clip(np.searchsorted(starts, angle) - 1, 0, 25)
            return number, np.clip((angle - starts[number]) / (starts[number + 1] - starts[number]), 0, 1)
        def bright(places):
            number, part = strand(places)
            return 0.90 + tone[number] + 0.20 * np.sin(np.pi * part) - 0.30 * ramp(0.86, 1.0, part) - 0.16 * ramp(0.12, 0.0, part) + 0.07 * np.sin(23 * part + number)
        def furrow(places):
            _, part = strand(places)
            _, y, z = scalp.common(places).T
            return look["drawn"] / 0.34 * (np.sin(np.pi * part) ** 0.6 - 0.4 + 1.3 * ramp(162.0, 167.0, z) * ramp(4.0, -2.0, y))
    shell(sheet, scalp, lambda ways, skin, depth: 0.34 * ramp(0.03, 0.73, depth) * (1 + furrow(skin)), 26 if look.get("drawn") else 24, lines=bright, bright=0.95, least=0.03)
    way = unit(scalp.own(np.array(goal, float)))
    foot = way * (scalp.skin(way[None])[0] + 0.35)
    count, rings = {"braids": look.get("locks", 26), "curls": 18}.get(kind, look.get("tail_locks", 22)), 28 if kind == "curls" else 22
    lengths = look.get("long", 26) * (1 + 0.06 * random.standard_normal(count))
    right = unit(np.cross(way, UP))
    ahead, turn, far = np.cross(way, right), 2 * np.pi * random.random(count), np.sqrt(random.random(count))
    # A fuller tail has thicker locks, and more of them stand off.
    lift = look.get("lift", 1.0)
    full = 0.35 + 0.65 * lift
    aside = (np.cos(turn) * far)[:, None] * right + (np.sin(turn) * far)[:, None] * ahead
    out = unit(way + 0.55 * lift * aside + 0.25 * UP)
    ways = scalp.fall(foot + aside, out, lengths, rings, 1.0, look.get("weight", 0.24), room=0.8 + 1.6 * lift * random.random(count), face=False, gate=(-9, 1))
    along, first = np.linspace(0, 1, rings), across(out)
    _, one, other = frames(ways, first)
    if kind == "braids":
        half = look.get("thick", 0.50) * full * (1 - 0.2 * along) * (1 - 0.5 * ramp(0.95, 1, along))
        sheet.strands("braid", 22, look.get("streak_colours"))
        tubes(sheet, ways, half, 0.86 * half, first, 5, strips(random, count, look))
    elif kind == "curls":
        wide, turn = 0.75 * ramp(0, 0.2, along) * (1 - 0.3 * ramp(0.75, 1, along)), 2 * np.pi / 4.2 * np.where(np.arange(count) % 2, 1, -1)[:, None] * along * lengths[:, None] + turn[:, None]
        half = 0.95 * full * (0.6 + 0.45 * np.sin(np.pi * along)) * (1 - 0.85 * ramp(0.8, 1, along))
        sheet.strands("curl", streaks=look.get("streak_colours"))
        tubes(sheet, ways + (np.cos(turn) * wide)[..., None] * one + (np.sin(turn) * wide)[..., None] * other, half, 0.82 * half, first, 5, strips(random, count, look))
    else:
        swing = (0.0 if kind == "straight" else look.get("wave", 0.6)) * ramp(0.1, 0.6, along)
        ways = ways + (np.sin(2 * np.pi / 8 * along * lengths[:, None] + 0.25 * turn[:, None]) * swing)[..., None] * one
        if look.get("plump"):
            # (`plump`: a round tail, so many centimetres to each side where it is the thickest, and no flat sheet: each lock keeps its place in it, and they come together again to the tip.)
            body = look["plump"] * np.interp(along, (0, 0.10, 0.38, 0.75, 1), (0.10, 0.55, 1.0, 0.72, 0.18))
            ways = ways + ((np.cos(turn) * far)[:, None] * 0.75 * body)[..., None] * right + ((np.sin(turn) * far)[:, None] * body)[..., None] * unit(np.array([0, 1.0, 0.25]))
        half = look.get("lock", 1.25) * full * (0.55 + 0.5 * np.sin(np.pi * np.clip(0.85 * along + 0.1, 0, 1))) * (1 - 0.92 * ramp(0.70, 1, along))
        sheet.strands("curl", streaks=look.get("streak_colours"))
        tubes(sheet, ways, half, 0.42 * half, first, 6, strips(random, count, look))
    ring(sheet, foot + 0.35 * way, way, 1.15, 0.42, sheet.plain(0, ("tie", (30, 140, 130))), 18, 7, 0.2)
    return sheet


def bun(scalp, look):
    """Combed back to one place and coiled up there, two strands round each other."""
    sheet, size, goal = Sheet(look), look.get("size", 3.1), tied_at(look)
    bright, furrow = to_one_place(scalp, goal, look.get("groove", 0.10), look.get("lines", 44), look.get("line_depth", 0.7))
    shell(sheet, scalp, lambda ways, skin, depth: 0.34 * ramp(0.03, 0.73, depth) * (1 + furrow(skin)), 24, lines=bright, bright=0.95, least=0.03)
    sheet.strands("curl")
    way = unit(scalp.own(np.array(goal, float)))
    foot = way * (scalp.skin(way[None])[0] + 0.15)
    right = unit(np.cross(way, UP))
    ahead, t = np.cross(way, right), np.linspace(0, 1, 44)
    # From its foot out to its full breadth, and on in over the top.
    away = size * np.interp(t, (0, 0.32, 0.60, 1), (0.66, 0.72, 0.56, 0.0))
    over, half = size * np.interp(t, (0, 0.32, 0.60, 1), (0.10, 0.52, 1.00, 1.22)), 0.36 * size * (0.80 + 0.20 * np.sin(np.pi * t))
    for number, start in enumerate((0, np.pi)):
        turn = 3.4 * np.pi * t + start
        coil = foot + np.cos(turn)[:, None] * right * away[:, None] + np.sin(turn)[:, None] * ahead * away[:, None] + way * over[:, None]
        tubes(sheet, coil[None], half[None], 0.92 * half[None], way[None], 8, number)
    if look.get("tie"):
        ring(sheet, foot + 0.12 * size * way, way, 0.98 * size, 0.30, sheet.plain(0, ("tie", (240, 180, 30))), 26, 7, 0.2)
    return sheet


def short(scalp, look):
    """Short hair combed one way, as one sculpted shell: `high` on top, more of it over the forehead (`quiff`)."""
    scalp.close_notch()
    # (`broad`: broad smooth strands with soft light on them, that end at the edge as it is painted.)
    sheet, way, soft = Sheet(look), look.get("way", "back"), look.get("broad", False)
    # (`goal`: the place on the common head all strands run to, where one of `way` lies in sight and they stand round it like a star.)
    goal = unit(scalp.own(np.array(look.get("goal") or {"back": (0, 15, 161), "side": (13, 5, 164), "front": (1, -13, 166)}[way], float)))
    right = unit(np.cross(goal, (0.2, 0.3, 1)))
    ahead, start = np.cross(goal, right), 2 * np.pi * np.random.default_rng(look.get("seed", 4)).random(4)
    def turn(places):
        ways = unit(places)
        return np.arctan2(ways @ ahead, ways @ right)
    def locks(places):
        t = turn(places)
        if soft:
            return look.get("waved", 0.60) * np.sin(8 * t + start[0] + 0.8 * np.sin(4 * t + start[1])) + 0.16 * np.sin(15 * t + start[2])
        return 0.55 * np.sin(9 * t + start[0] + 0.8 * np.sin(4 * t + start[1])) + 0.35 * np.sin(17 * t + start[2]) + 0.18 * np.sin(31 * t + start[3])
    # Combed back it lies in a few broad strands side by side, of uneven breadth, none of them with its furrow in the middle: where each begins (common centimetres to the left), and how high its back is and how dark the furrow.
    rolled, many = way == "back" and soft, look.get("rolls", 6)
    broad = np.random.default_rng(look.get("seed", 4)).uniform(0.7, 1.4, many)
    begins = np.concatenate([[0], np.cumsum(broad / broad.sum())]) * 17.0 - 8.5
    begins = begins - 0.5 * (begins[many // 2] + begins[many // 2 + 1])
    def back_of(places):
        x, y, _ = scalp.common(places).T
        x = x + 0.35 * np.sin(0.45 * y + 1.0)
        number = np.clip(np.searchsorted(begins, x) - 1, 0, many - 1)
        share = np.clip((x - begins[number]) / (begins[number + 1] - begins[number]), 0, 1)
        return np.sqrt(np.maximum(1 - (2 * share - 1) ** 2, 0)), number
    parts, cut, high, begin = look.get("grid", 30), look.get("cut", 151.0), look.get("lift", 1.7), look.get("tip_from", 0.35)
    ways, _ = ball(parts)
    far, depth = scalp.skin(ways)
    skin = ways * far[:, None]
    x, y, z = scalp.common(skin).T
    crown = ramp(156.5, 165.5, z)
    over = (0.18 + high * crown * (1 + look.get("quiff", 0.55) * ramp(1, -7, y) * ramp(161, 165, z))) * ramp(0.02, 1.0, depth) * ramp(cut, cut + look.get("fade", 3.0), z)
    wavy = locks(skin)
    over = over * (1 + 0.17 * wavy)
    if soft:
        # It goes up from the forehead, is highest right behind its edge and comes down to the back; beside the crown it stands out a little over the skull.
        over = over + ramp(0.1, 2.2, depth) * (look.get("up", 1.0) * ramp(161.5, 165.5, z) * ramp(7, -4, y) + 0.45 * ramp(159, 164, z) * np.abs(x) / 7.5)
    if rolled:
        # A low dome: next to nothing at the sides, round where the top goes over into them, and at the forehead a small roll.
        dome = np.clip(1 - (np.abs(x) / 8.2) ** 2, 0, 1) ** 0.8
        front = ramp(3.0, -5.0, y) * ramp(160.5, 164.5, z)
        over = (0.24 + look.get("full_sides", 0) * ramp(154.0, 158.5, z) + dome * ramp(158.0, 165.5, z) * (look.get("higher", 0) * scalp.head.unit / scalp.cm + 0.42 * high + 0.55 * look.get("up", 1.0) * front) + 0.42 * ramp(159.5, 163.5, z) * (back_of(skin)[0] - 0.45)) * ramp(0.02, 1.1, depth) * ramp(cut, cut + look.get("fade", 3.0), z)
    over = np.where((depth > -0.12) & (z > cut - 0.3), 0.75 * over + 0.25 * evened(over, parts) + 0.04, 0)
    # (`strands_behind`: behind the ears and up to the crown it lies in strands of uneven breadth, one over the next, that run down to the nape; so high are their backs, in centimetres.)
    behind = look.get("strands_behind", 0)
    if behind:
        dice = np.random.default_rng(look.get("seed", 4) + 5)
        breadth = dice.uniform(0.6, 1.5, 15)
        starts = np.concatenate([[0], np.cumsum(breadth / breadth.sum())]) * 2 * np.pi - np.pi
        middle_back = unit(scalp.own(np.array([0.0, 6.5, 168.0])))
        side_way = unit(np.cross(middle_back, (0, 1, 0)))
        front_way = np.cross(middle_back, side_way)
        def strand_of(places):
            """The number of the strand a place is on, how far across it (0..1), and how much of the back of the head it is."""
            ways = unit(places)
            _, back, up = scalp.common(places).T
            angle = np.arctan2(ways @ front_way, ways @ side_way) + 0.10 * np.sin(0.55 * up)
            angle = (angle + np.pi) % (2 * np.pi) - np.pi
            number = np.clip(np.searchsorted(starts, angle) - 1, 0, 14)
            return number, (angle - starts[number]) / (starts[number + 1] - starts[number]), ramp(0.5, 4.5, back) * ramp(168.5, 164.5, up)
        number, part, much = strand_of(skin)
        # (Each rises from under its neighbour and ends with a step down to the next.)
        over = over + behind * much * ramp(0.4, 1.8, depth) * (np.clip(part, 0, 1) ** 0.7 * ramp(1.0, 0.86, part) - 0.35)
    fine = look.get("strands", 70)
    def lines(places):
        light = combed_lines(places)
        if behind:
            number, part, much = strand_of(places)
            tone = np.random.default_rng(8).uniform(-0.16, 0.26, 15)[number]
            hair = 0.16 * np.sin(17 * part + 2.0 * number) + 0.09 * np.sin(41 * part + number)
            light = light * (1 + much * (tone + hair + 0.34 * part - 0.18 - 0.40 * ramp(0.88, 1.0, part)))
        return light
    def combed_lines(places):
        t = turn(places)
        if rolled:
            # Darker in the furrows, and along each strand some fine lines.
            round_it, number = back_of(places)
            x, _, z = scalp.common(places).T
            much = ramp(158.5, 163.0, z)
            return 0.90 + much * (0.22 * np.clip(round_it, 0, 1) - 0.16 + 0.05 * np.sin(2.4 * number)) + look.get("comb", 0.10) * 0.5 * np.sin(9.0 * x + 1.3 * np.sin(2.1 * x)) * much + 0.05 * np.sin(fine * t) * (1 - much)
        if soft:
            comb = look.get("comb", 0.06)
            if comb > 0.1:
                # Soft strands of uneven breadth, some lighter and some darker.
                random = np.random.default_rng(21)
                at = np.sort(random.uniform(-np.pi, np.pi, 84))
                tone = random.standard_normal(84)
                tone = np.concatenate([tone[-1:], tone, tone[:1]])
                at = np.concatenate([at[-1:] - 2 * np.pi, at, at[:1] + 2 * np.pi])
                return 0.92 + 0.08 * np.sin(8 * t + start[0]) + 0.75 * comb * np.interp(t, at, tone) + 0.25 * comb * np.sin(fine * t + 1.5 * np.sin(5 * t))
            return 0.92 + 0.10 * np.sin(8 * t + start[0] + 0.8 * np.sin(4 * t + start[1])) + comb * np.sin(fine * t + 1.5 * np.sin(5 * t)) + 0.5 * comb * np.sin(2.3 * fine * t + 1)
        return 0.86 + 0.20 * np.sin(9 * t + start[0] + 0.8 * np.sin(4 * t + start[1])) + 0.10 * np.sin(fine * t + 3 * np.sin(7 * t)) + 0.07 * np.sin(2.3 * fine * t + 1)
    shell(sheet, scalp, lambda ways, skin, depth: over, parts, lines=lines, bright=0.95 + (0 if rolled else 0.25) * crown * np.clip(wavy, -1, 1), least=0.30 if soft else -0.12,
          tips=lambda places: ramp(begin, 1.0, over_the_skin(scalp, places) / (1.25 * high + 0.2)))
    return sheet


def grey_temples(sheet, much):
    """The hair over the ears greyer, strand by strand."""
    size, at = sheet.ROUND, (np.arange(sheet.ROUND) + 0.5) / sheet.ROUND * 2 - 1
    down = np.cos(2 * np.arcsin(np.clip(np.hypot(at[None], at[:, None]) * np.sin(Sheet.WIDEST / 2), 0, 1)))
    share = np.clip(ramp(0.55, 0.05, down) * much * (1 + 0.5 * grain(np.random.default_rng(3), (size, size), 0.01, size / Sheet.ROUND)), 0, 1)
    part = sheet.shares[:size, sheet.SIZE - size:]
    bright = np.clip(part[..., 0], 0.4, 1.5)
    part *= 1 - share[..., None]
    part[..., 2] = bright * share
    sheet.inks["round"] = *sheet.inks["round"][:2], "grey"


# ---- cloth

def flowered(size, ground, colours, seed=1, large=1.0):
    """A cloth of large flowers with leaves on a strong ground (size x size x 3, light) that goes on over its edges; `large`: how large the flowers are."""
    random, cloth, placed = np.random.default_rng(seed), np.broadcast_to(light(ground), (size, size, 3)).copy(), []
    for _ in range(int(900 / large ** 2)):
        spot, reach = random.random(2) * size, size * large * random.uniform(0.050, 0.082)
        gap = lambda one: np.hypot(*np.minimum(np.abs(spot - one[0]), size - np.abs(spot - one[0])))
        if all(gap(one) > 0.98 * (reach + one[1]) for one in placed):
            placed.append((spot, reach))
    y, x = np.mgrid[0:size, 0:size]
    for spot, reach in placed if len(colours) else ():
        across, down = ((axis - at + size / 2) % size - size / 2 for axis, at in ((x, spot[0]), (y, spot[1])))
        near = np.hypot(across, down) < 1.5 * reach
        dots = np.stack([across[near], down[near]], axis=1) / reach
        paint, turn, petal = cloth[near], 2 * np.pi * random.random(), light(colours[int(random.integers(len(colours)))])
        away = lambda angle, far: np.hypot(dots[:, 0] - far * np.cos(angle), dots[:, 1] - far * np.sin(angle))
        for k in range(4):
            angle = turn + k * np.pi / 2 + 0.6
            along, aside = dots @ (np.cos(angle), np.sin(angle)), np.abs(dots @ (-np.sin(angle), np.cos(angle)))
            paint[(along > 0.5) & (aside < 0.30 * np.clip((1.42 - along) / 0.6, 0, 1))] = light((24, 122, 70))
        for k in range(6):
            paint[away(turn + k * np.pi / 3, 0.52) < 0.42] = petal
        for k in range(6):
            paint[away(turn + k * np.pi / 3, 0.50) < 0.16] = 0.5 * petal
        paint[np.hypot(*dots.T) < 0.27] = light((250, 206, 60))
        cloth[near] = paint
    return cloth


def turban(scalp, look):
    """A cloth wound round the head in folds, with a knot over the forehead."""
    sheet, parts, high = Sheet(look), look.get("grid", 24), look.get("tall", 1.7)
    ways, _ = ball(parts)
    far, depth = scalp.skin(ways)
    x, y, z = scalp.common(ways * far[:, None]).T
    border_at = lambda y: look.get("border", 162.0) - 2.6 * ramp(-6, 6, y) - 3.8 * ramp(4, 11, y)
    # The points of the net that lie near the border come to lie on it: its edge is one clean line, and no saw.
    close = np.abs(z - border_at(y)) < 0.42
    for _ in range(6):
        ways = np.where(close[:, None], unit(ways + UP * ((border_at(y) + 0.02 - z) / far)[:, None]), ways)
        far, depth = scalp.skin(ways)
        x, y, z = scalp.common(ways * far[:, None]).T
    border = border_at(y)
    rise = ramp(0, 2.4, z - border)
    fold = np.sin(2.2 * (9.0 * ways[:, 2] + 4.2 * np.abs(np.sin(0.5 * np.arctan2(ways[:, 0], -ways[:, 1]))) + 1.2 * ways[:, 0]))
    over = 0.55 + high * rise * (1 + 0.35 * np.clip(ways[:, 2], 0, 1)) + 0.20 * fold * rise
    met = (z > border) & (depth > -2.2)
    cloth = look.get("cloth")
    cloth = flowered(sheet.ROUND // 2, look["colour"], look.get("flowers", ((250, 238, 226), (248, 190, 44), (244, 120, 160))), look.get("seed", 1), look.get("flower", 1.0)) if cloth is None else cloth
    wrapped(sheet, scalp, ways, parts, np.where(met, far + over, far - 0.45), met, cloth, 0.93 + 0.24 * fold)
    # The knot: three rolls, one within the other.
    way = unit(scalp.own(np.array(look.get("knot", (0, -3.4, 167.6)), float)))
    foot, size = way * (scalp.skin(way[None])[0] + look.get("knot_up", 0.95) * high), look.get("knot_size", 2.5)
    ahead = unit(np.cross(way, (1.0, 0, 0)))
    aside = np.cross(way, ahead)
    around, sides = 22, 8
    turn, tilt = np.meshgrid(2 * np.pi * np.arange(around) / around, 2 * np.pi * np.arange(sides) / sides, indexing="ij")
    a, b = np.meshgrid(np.arange(around), np.arange(sides), indexing="ij")
    here, there = a * sides + b, (a + 1) % around * sides + b
    up, there_up = a * sides + (b + 1) % sides, (a + 1) % around * sides + (b + 1) % sides
    faces = np.concatenate([np.stack([here, there, there_up], axis=-1).reshape(-1, 3), np.stack([here, there_up, up], axis=-1).reshape(-1, 3)])
    for number, (wide, thick, over) in enumerate(((1.0, 0.42, 0.0), (0.62, 0.40, 0.55), (0.22, 0.40, 0.95))):
        body = size * thick * (1 + 0.10 * np.sin(3 * turn + number))
        away = np.cos(turn)[..., None] * ahead + np.sin(turn)[..., None] * aside
        points = foot + away * (size * wide * (1 + 0.10 * np.sin(2 * turn + 1.7 * number)) + body * np.cos(tilt))[..., None] + way * (over * size + body * np.sin(tilt) + 0.22 * size * np.sin(turn + 2.1 * number))[..., None]
        points = points.reshape(-1, 3)
        flat = (points - foot) @ np.stack([aside, ahead], axis=1) / size * 70
        right_way = faces if np.dot(np.cross(ahead, aside), way) > 0 else faces[:, ::-1]
        sheet.add(points, right_way, np.stack([(560 + flat[:, 0]) / Sheet.SIZE, 1 - (330 + flat[:, 1]) / Sheet.SIZE], axis=1))
    return sheet


def wrapped(sheet, scalp, ways, parts, far, met, cloth, bright):
    """The cloth over the head: only what is whole within its border, and that turned in under itself there."""
    faces = ball(parts)[1]
    kept = faces[met[faces].any(axis=1)]
    used, number = np.unique(kept, return_inverse=True)
    uv = sheet.round(ways)
    sheet.add((ways * far[:, None])[used], number.reshape(-1, 3), uv[used])
    size = sheet.ROUND
    tiled = np.tile(cloth, (size // len(cloth) + 1, size // len(cloth) + 1, 1))[:size, :size]
    sheet.shares[:size, sheet.SIZE - size:] = tiled
    sheet.inks["round"] = "red", "green", "blue"
    rows_, columns, _, values = sheet.spread(uv, kept, bright[:, None])
    sheet.shares[rows_, columns] = np.clip(sheet.shares[rows_, columns] * values, 0, 1)


def bald(scalp, look):
    """Nothing grows: what is left of it is painted on the skin."""
    return None


STYLES = {one.__name__: one for one in (top, coils, curls, afro, dreads, cornrows, short, bald, turban, box_braids, waves, puffs, ponytail, bun)}
# Those that are one surface on the round map of the head.
CLOSE = ("top", "coils", "afro", "short")


def on(scalp, look, paint=True):
    """The hair of a look on a scalp, as `Sheet.made` gives it; None for a bald one. The scalp stays as it was, for another look on the same head."""
    scalp, look = copy.copy(scalp), filled(look)
    sheet = STYLES[look["style"]](scalp, look)
    if look.get("grey") and look["style"] in CLOSE:
        grey_temples(sheet, look["grey"])
    return sheet and sheet.made(scalp, paint)


def filled(look):
    """A look with the colours that follow from others: light locks of which only the one colour they go to is told (`streak`), or nothing, begin near the colour of the hair,
    and every other one is a little darker. For who paints a sheet anew (`coloured`) as well."""
    if not look.get("streaks") or look.get("streak_colours"):
        return look
    colour = np.asarray(look["colour"], float)
    fair = np.asarray(look.get("streak") or colour + 0.6 * (np.array([236, 196, 140]) - colour), float)
    return {**look, "streak_colours": ((colour + 0.10 * (fair - colour), fair), (colour + 0.05 * (fair - colour), 0.87 * fair))}


def grow(points, faces, eyes, brow, look, body=None, arms=()):
    """The hair of a look on a head (`Scalp`), as `on` gives it, and that scalp: (hair, scalp). None for the hair of a bald one."""
    scalp = Scalp(points, faces, eyes, brow, look.get("line", "soft"), body, arms)
    if look.get("over_ear"):
        # Hair drawn back tight leaves no bare point over the ear.
        scalp.close_notch()
        scalp.close_over_ear()
    return on(scalp, look), scalp


def look_of(who):
    """The look of somebody of the table (`toon_people`): their hair, and the edge of it as it is painted on the skin."""
    line = (who.get("scalp") or {}).get("line") or ("soft" if who["sex"] == "female" else "straight")
    return {**who["hair"], "line": line}


# ---- on the character

def arms_as_held(points, faces, share, joints):
    """The arms of a body as they are mostly held (ARMS), for hair to keep out of: a list of (points, faces). `share` (n x 2) says how far
    each point goes with the left arm and with the right, `joints` where they begin and bend ({"LeftArm": place, "LeftForeArm": ...})."""
    found, middle = [], (joints["LeftArm"][0] + joints["RightArm"][0]) / 2
    for out, ahead in np.radians(ARMS):
        held = points.copy()
        for side, name in enumerate(("Left", "Right")):
            joint, mine = np.asarray(joints[name + "Arm"], float), share[:, side] > 0.02
            now = unit(np.asarray(joints[name + "ForeArm"], float) - joint)
            goal = unit(np.array([np.sign(joint[0] - middle) * np.tan(out), -np.tan(ahead), -1.0]))
            # The shortest turn from the one to the other.
            axis, away = np.cross(now, goal), points[mine] - joint
            turned = away * (now @ goal) + np.cross(axis, away) + axis * (away @ axis)[:, None] / (1 + now @ goal)
            held[mine] += share[mine, side, None] * (turned - away)
        found.append((held, faces[(share.max(axis=1) > 0.02)[faces].all(axis=1)]))
    return found


def of_the_trunk(bone):
    """The bone that carries hair which lies on the skin of a bone: on an arm it is the shoulder it hangs from, or the hair would go up
    with the hand."""
    side = re.match(r"(Left|Right)(.*)", bone)
    if not side:
        return bone
    return "Hips" if re.match("UpLeg|Leg|Knee|Hip|Foot|Toe", side[2]) else side[1] + "Shoulder"


def arm_of(bone):
    """Which arm a bone goes with, "Left" or "Right"; None for the shoulders, the legs and the trunk."""
    side = re.match("(Left|Right)(?!Shoulder$)", bone)
    return side[1] if side and of_the_trunk(bone) == side[1] + "Shoulder" else None


# Hair is long from so many centimetres on (not at all, wholly): shorter, as an afro or a boy's curls, it goes with the head as it always did.
LONG = (11.0, 14.0)
# The styles that hang, and are long where nobody says how long.
HANGS = {"curls", "waves", "box_braids", "dreads", "ponytail"}
# The bone of the upper back, or the next one down where a skeleton has not got it. And for `lets_go`: so many centimetres lower at the most, and for what stands so far off the skin (none of it, all of it).
# How much of the distance at which a bell of curls stands off the head is gone when it has fallen, and how many times as long it lies as it was high: it stood out in a bow.
PRESSED, LONGER = 0.65, 1.4
BACK, LETS_GO, LONG_ENOUGH, OFF = ("Spine2", "Spine1", "Spine", "Hips"), 10.0, 0.2, (1.0, 5.0)


def held(parts, free, near, long=1.0, back=BACK[0]):
    """The bones that carry each point, {bone: n shares}: what lies close to the skin or to the clothes (`near`, n) goes with them, by the
    shares `parts` ({bone: n}) they have there, and what hangs free by `free` (n x 3, `Scalp.hangs`). `long`: whether it is long hair (0..1), `back` the bone of the upper back."""
    under = {}
    for bone, share in parts.items():
        under[of_the_trunk(bone)] = under.get(of_the_trunk(bone), 0) + share
    found = {bone: share * (near + (1 - near) * free[:, 2] * (1 - long * (bone in ("Head", "Neck")))) for bone, share in under.items()}
    # What hangs free and has the skull or the neck nearest to it, as the ends of a bell of curls: under it is the back.
    above = sum(under.get(bone, 0) for bone in ("Head", "Neck"))
    for bone, share in (("Head", free[:, 0]), ("Neck", free[:, 1]), (back, long * free[:, 2] * above)):
        found[bone] = found.get(bone, 0) + (1 - near) * share
    total = sum(found.values())
    return {bone: share / total for bone, share in found.items() if share.max() > 0.004}


def without_steps(found, points, low, reach):
    """The shares of `held` without steps, for the points that are `low` (n): each takes the mean of all about it, by how near they are (`reach`). Where a braid goes from the chest on to the sleeve one point was the trunk's and the next the shoulder's, and when the arm came down it was torn there into a broad rag."""
    some = np.flatnonzero(low)
    at, shares = points[some], np.stack(list(found.values()), axis=1)
    evened = shares.copy()
    for first in range(0, len(some), 1000):
        part = at[first:first + 1000]
        much = np.exp(-((part[:, None] - at[None]) ** 2).sum(axis=2) / (2 * reach ** 2))
        evened[some[first:first + 1000]] = much @ shares[some] / much.sum(axis=1, keepdims=True)
    return dict(zip(found, evened.T))


def of_the_arms(obj):
    """How far each point of an object goes with the left arm and with the right (n x 2)."""
    count = len(obj.data.vertices)
    parts = short_hair.carried(obj, np.repeat(np.arange(count)[:, None], 3, axis=1), np.full((count, 3), 1 / 3))
    return np.stack([sum((share for bone, share in parts.items() if arm_of(bone) == side), np.zeros(count)) for side in ("Left", "Right")], axis=1)


def lets_go(scalp, points, far):
    """How much lower (n, metres) than it is hair counts for `Scalp.hangs`: what stands off the head behind the ears does not lie on the skull, and the head lets go of it higher up. Counted by its height alone
    the ends of a bell of curls were all the head's: it tipped like a helmet when somebody looked down, and the nape was bare."""
    _, ear, back = scalp.depths
    # Where it goes down past the shoulders it has the length to pass over softly below the ears.
    down = (scalp.head.ear_low - np.quantile(points[:, 2], 0.01)) / (scalp.head.ear_low - scalp.shoulders)
    much = LONG_ENOUGH + (1 - LONG_ENOUGH) * ramp(1.7, 0.9, down)
    return much * LETS_GO * scalp.cm * ramp(*OFF, far) * ramp(ear - 0.2 * (back - ear), ear + 0.5 * (back - ear), points[:, 1])


def shared(parts, scalp, points, far, evened=False, long=LONG[1], back=BACK[0]):
    """The bones that carry hair at `points` (n x 3, metres), from those of the skin or the cloth nearest to each (`parts`, {bone: n}) and how `far` that is (n, centimetres of the common head). `long`: how
    long it is by the table. The cap is the head's; what is long enough to hang passes to neck, back and shoulders, by height and by how far off the skull it is."""
    long = float(ramp(*LONG, long))
    # How much is the head's goes by the lowered height; what it lets go of is shared by neck and trunk as at the height where it is.
    free, head = scalp.hangs(points), scalp.hangs(points - np.array([0, 0, 1.0]) * long * lets_go(scalp, points, far)[:, None])[:, :1]
    rest = np.where(free[:, :1] < 1 - 1e-9, free[:, 1:] / np.maximum(1 - free[:, :1], 1e-9), (1.0, 0.0))
    free = np.concatenate([head, (1 - head) * rest], axis=1)
    found = held(parts, free, ramp(3.0, 0.8, far), long, back)
    return without_steps(found, points, free[:, 0] < 0.999, 2.5 * scalp.cm) if evened else found


def carried(scene, scalp, points, evened=False, long=LONG[1]):
    """The bones that carry the hair of a character, and how far off the skin and the clothes it is (centimetres of the common head): see `held`, and `evened`, `without_steps`."""
    from mathutils.bvhtree import BVHTree

    parts, meshes = {}, [(obj, scene.points(obj), scene.triangles(obj)[0]) for obj in (scene.body, *scene.garments)]
    corners = np.concatenate([[0], np.cumsum([len(skin) for _, skin, _ in meshes])])
    skins, sides = np.concatenate([skin for _, skin, _ in meshes]), np.concatenate([faces + first for (_, _, faces), first in zip(meshes, corners)])
    tree = BVHTree.FromPolygons(skins.tolist(), sides.tolist())
    below = [tree.find_nearest(point) for point in points.tolist()]
    number, far = np.array([one[2] for one in below]), np.array([one[3] for one in below]) / scalp.cm
    places = np.array([tuple(one[0]) for one in below])
    for (obj, skin, _), first, last in zip(meshes, corners, corners[1:]):
        mine = np.flatnonzero((sides[number][:, 0] >= first) & (sides[number][:, 0] < last))
        if len(mine):
            there = sides[number[mine]]
            for bone, share in short_hair.carried(obj, there - first, short_hair.between(places[mine], skins[there])).items():
                parts.setdefault(bone, np.zeros(len(points)))[mine] = share
    return shared(parts, scalp, points, far, evened, long, next(bone for bone in BACK if bone in scene.rig.data.bones)), far


def add_falls(scene, obj, scalp, look, points, shares, far):
    """Gives long hair its key FALLS: how much of it is there says each movement (`toon_faces`)."""
    solid, bones, count = [], {}, 0
    for one in (scene.body, *scene.garments):
        mine, faces = scene.points(one), scene.triangles(one)[0]
        every = np.repeat(np.arange(len(mine))[:, None], 3, axis=1)
        for bone, share in short_hair.carried(one, every, np.full(every.shape, 1 / 3)).items():
            bones.setdefault(bone, []).append((count, share))
        solid.append((mine, faces + count))
        count += len(mine)
    whole = {bone: np.zeros(count) for bone in bones}
    for bone, rows in bones.items():
        for first, share in rows:
            whole[bone][first:first + len(share)] = share
    step = falls(points, shares, scalp, scene.joints(), (*(np.concatenate(part) for part in zip(*solid)), whole), far, tie_of(scalp, look))
    obj.shape_key_add(name="Basis", from_mix=False)
    obj.shape_key_add(name=FALLS, from_mix=False)
    scene.reshape(obj, FALLS, step)


# ---- what it does when the head goes down

# The shape key of hair that falls, and how far the head is down (degrees) where it holds wholly.
FALLS, BOWED = "hairFalls", 45.0


def bones_bowed(joints, degrees=BOWED):
    """The turns (4 x 4) of the bones that move, {bone: turn}, when somebody looks down so far: a third of it in the neck."""
    found, turn = {}, np.eye(4)
    for bone, share in (("Neck", 1 / 3), ("Head", 2 / 3)):
        much, at, one = np.radians(degrees * share), np.asarray(joints[bone], float), np.eye(4)
        one[1:3, 1:3] = [[np.cos(much), -np.sin(much)], [np.sin(much), np.cos(much)]]
        one[:3, 3] = at - one[:3, :3] @ at
        found[bone] = turn = turn @ one
    return found


def carried_to(points, shares, turns):
    """Where points go with their bones, and by which turn (n x 4 x 4) each."""
    total = sum(shares.values())
    each = sum(((share / total)[:, None, None] * turns.get(bone, np.eye(4)) for bone, share in shares.items()), np.zeros((len(points), 4, 4)))
    return np.einsum("nij,nj->ni", each[:, :3, :3], points) + each[:, :3, 3], each


def draped(scalp, starts, lengths, down, steps=28):
    """What lies on a head and goes so far (n, metres) from places on it (n x 3) along the skin as `down` (the way of the weight) draws it, and hangs straight from where the skin turns away under it: the places it
    comes to, and the way out of the skin there."""
    skull, at, step, out = scalp.skull, starts.copy(), (lengths / steps)[:, None], None
    for _ in range(steps):
        spot = skull.disc(at)
        now = skull.normal(spot)
        # (The neck goes out again to the shoulders: there it only hangs.)
        nape = ramp(scalp.head.ear_low - 3 * scalp.cm, scalp.head.ear_low, at[:, 2])
        on_it = nape * ramp(0.15, -0.25, now @ down) * ramp(1.5 * scalp.cm, 0.0, np.linalg.norm(at - skull.middle, axis=1) - skull.radius(spot))
        out = now if out is None else unit(out + (0.5 * on_it)[:, None] * (now - out))
        way = unit(down - (on_it * np.minimum(out @ down, 0))[:, None] * out)
        at = at + step * way
        low = np.linalg.norm(at - skull.middle, axis=1, keepdims=True)
        skin = skull.radius(skull.disc(at))[:, None]
        at = np.where(low < skin, skull.middle + (at - skull.middle) * (1 + nape[:, None] * (skin / low - 1)), at)
    return at, out


def falls(points, shares, scalp, joints, solid, far, tie=None):
    """How far each point of long hair (n x 3) goes, at rest, in the shape key FALLS: as the bones `shares` carry it, it then lies on the back of a head that is bowed by BOWED and hangs from it by its weight, and does not
    stand out behind. Bones alone cannot do it: what they turn keeps its distance. `solid`: skin and clothes (points, faces, shares); `far`: how far off them the hair is, as `shared` has it; `tie`: where a tail is tied."""
    cm, skull, turns = scalp.cm, scalp.skull, bones_bowed(joints)
    went, each = carried_to(points, shares, turns)
    head = turns["Head"]
    down = head[:3, :3].T @ np.array([0, 0, -1.0])
    _, ear, back = scalp.depths
    if tie is None:
        # It lies on the head down to where that is the broadest, and from there on it hangs.
        way = points - skull.middle
        off = np.maximum(np.linalg.norm(way, axis=1) - skull.radius(skull.disc(points)), 0)
        starts = skull.at(skull.disc(skull.middle + np.stack([way[:, 0], way[:, 1], np.maximum(way[:, 2], 3 * cm)], axis=1)))
        lengths = LONGER * np.maximum(starts[:, 2] - points[:, 2], 0)
        goal, out = draped(scalp, starts, lengths, down)
        goal = goal + out * (off * (1 - PRESSED * ramp(7 * cm, -3 * cm, way[:, 2])))[:, None]
    else:
        off = np.linalg.norm(points - tie, axis=1)
        middle = np.stack([(points * much[:, None]).sum(axis=0) / much.sum() for much in (np.exp(-((off - one) / (1.5 * cm)) ** 2 / 2) * (far > 1.5) + 1e-9 for one in np.linspace(0, off.max(), 24))])
        line = np.stack([np.interp(off, np.linspace(0, off.max(), 24), middle[:, k]) for k in range(3)], axis=1)
        goal, out = draped(scalp, np.repeat(tie[None], len(points), axis=0), off, down)
        goal = goal + (points - line) + 1.6 * cm * out * ramp(0, 3 * cm, off)[:, None]
    goal = goal @ head[:3, :3].T + head[:3, 3]
    skin, faces, bones = solid
    # (A point about every centimetre: a back is of a few large faces.)
    body, ways = scalp.solid_points(carried_to(skin, bones, turns)[0], faces)
    body = scalp.middle + body * cm
    # What goes down past the shoulders lies down on the back where it is.
    way = went - body[nearest(body, went)[0][:, 0]]
    lain = went - way * (PRESSED * ramp(2 * cm, 7 * cm, np.linalg.norm(way, axis=1)))[:, None]
    goal = lain + ramp(scalp.shoulders - 3 * cm, scalp.head.ear_low - 2 * cm, points[:, 2])[:, None] * (goal - lain)
    # Not before the ears, where it would hang over the face, and not what lies on the skin.
    much = ramp(ear - 0.5 * (back - ear), ear + 0.3 * (back - ear), points[:, 1]) * ramp(0.6, 2.0, far)
    goal = went + much[:, None] * (goal - went)
    # Out of the neck and the back, as they are then.
    beside = nearest(body, goal)[0][:, 0]
    deep = ((goal - body[beside]) * ways[beside]).sum(axis=1)
    goal = goal + (much * np.maximum(1.3 * cm - deep, 0) * (np.linalg.norm(goal - body[beside], axis=1) < 6 * cm))[:, None] * ways[beside]
    return np.einsum("nij,nj->ni", np.linalg.inv(each[:, :3, :3]), goal - went)


def tie_of(scalp, look):
    """Where the tail of this hair is tied (metres), None if it has none."""
    return scalp.skull.at(scalp.skull.disc(scalp.middle + scalp.own(np.array(tied_at(look), float)))) if look["style"] == "ponytail" else None


# Hair that hangs over the ears.
OVER_THE_EARS = {"curls", "waves", "afro", "box_braids"}


def ears_laid(points, scalp):
    """How far each point of the skin goes (n x 3) for the ears to lie on the head."""
    head = scalp.head
    u, aside = head.unit, np.abs(points[:, 0] - scalp.x0)
    side = 0.94 * scalp.half
    much = (ramp(head.ear_front - 0.25 * u, head.ear_front - 0.05 * u, points[:, 1]) * ramp(head.ear_back + 0.45 * u, head.ear_back + 0.20 * u, points[:, 1])
            * ramp(head.ear_low - 0.40 * u, head.ear_low - 0.15 * u, points[:, 2]) * ramp(head.ear_top + 0.45 * u, head.ear_top + 0.20 * u, points[:, 2]))
    step = np.zeros_like(points)
    step[:, 0] = -np.sign(points[:, 0] - scalp.x0) * much * 0.95 * np.maximum(aside - side, 0)
    return step


def ears_flat(scene, scalp):
    """Lays the ears on the head under hair that hangs over them: an edge of the ear stood out of the locks at the cheek."""
    scene.move(scene.body, ears_laid(scene.points(scene.body), scalp))


def apply(scene):
    """The hair of somebody of Rio (`scene.who`) on the head as it stands in the scene, in the place of what they came with."""
    import toon_worn
    from toon_hair_locks import take_off

    start, look, at = time.time(), look_of(scene.who), scene.marks()
    skin, sides = scene.points(scene.body), scene.triangles(scene.body)[0]
    # What hangs lies on the clothes, not in them, and on a scarf.
    solid, count = [(skin, sides)], len(skin)
    clothes = [*scene.garments, *(obj for obj in scene.worn if obj.name.startswith(("Acc_Cachecol", "Acc_Xale")))]
    for obj in clothes:
        points, faces = scene.points(obj), scene.triangles(obj)[0]
        solid, count = solid + [(points, faces + count)], count + len(points)
    body = tuple(np.concatenate(part) for part in zip(*solid))
    arms = arms_as_held(*body, np.concatenate([of_the_arms(obj) for obj in (scene.body, *clothes)]), scene.joints())
    brow = scene.points(scene.brows)[:, 2].max()
    over_ears = scene.name.startswith("parle-") and look["style"] in OVER_THE_EARS
    if over_ears:
        # The locks go by the ears as they will lie: over ears that stand off they made a bump at the height of the eyes.
        first = Scalp(skin, sides, (at.middle, at.unit), brow, look.get("line", "soft"))
        body = (np.concatenate([skin + ears_laid(skin, first), body[0][len(skin):]]), body[1])
    hair, scalp = grow(skin, sides, (at.middle, at.unit), brow, look, body, arms)
    take_off(scene, scene.hair)
    if hair is None:
        scene.say("hair:", look["style"], "and nothing grows")
        return
    hat = short_hair.hat_of(scene, at.crown)
    if hat:
        hair.points = short_hair.Hat(scalp.head.skull, *hat).under(hair.points, 0.05 * at.unit)
    long = look.get("long", LONG[look["style"] in HANGS])
    weights, far = carried(scene, scalp, hair.points, evened=look["style"] == "box_braids", long=long)
    obj = scene.add_mesh("Acc_Hair_Rio", hair.points, hair.faces, hair.uv, scene.material("Hair_Rio", roughness=0.75, two_sided=False), weights)
    scene.write_map(obj, hair.picture, name="hair-rio-colour")
    if long >= LONG[1]:
        add_falls(scene, obj, scalp, look, hair.points, weights, far)
    toon_worn.lay_on_hair(scene, obj)
    if over_ears:
        ears_flat(scene, scalp)
    scene.say(f"hair: {look['style']}, {hair.triangles} triangles, {1000 * (hair.points[:, 2].max() - at.crown[2]):.0f} mm over the skull; moves with {', '.join(weights)}; {time.time() - start:.1f} s")
