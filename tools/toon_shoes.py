"""
    License information: data/licenses/makehuman_license.txt

    Shoes, for the clothes step (`toon_clothes`): cut and painted anew, on the library `toon_tailor`. Numpy alone.

    `KINDS` has every shoe by the word an outfit calls it (`toon_outfits`); the measures they are cut by are in `SHOES`. One is made, the left one, on the outline of the
    foot or of the old shoe (`outlined`), its toe and heel off the floor as a last holds them (`on_its_last`); the right one is its mirror on the same map (`pair_of`).
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toon_tailor import (  # noqa: E402
    ANGLES, UP, Cloth, Rounds, Sheet, axes_of, bent, cover, dot, eased, even_steps, evened_weights, far_from, filled, laid_on, mesh_of, mixed, mottled, near, normals_of, off_skin,
    open_sky, ridge, rolled, rounds, samples, shaded, softened, spanned, spread, stitched, unit)

# ---- the measures

# `spring`: how far the under side of the sole stands off the floor at the tip and at the end of the heel; between the shares `back` and `ball` of its
# length it lies on the floor. `last`: how much of the rise in front the upper takes part in; a sandal has none, there the foot stays where it is and only
# the `rim` comes up, before the toes and round the heel, so that the sole does not run out into a thin leaf. `edge` and `tread`: how the under side is
# rounded at the inner and the outer side, see `soled`.
# `lift`: how thick the sole is under the foot, in lengths of the shoe: with it the body goes up (`raised`). `longer`: how much farther than its `margin` a shoe goes behind the heel and before the toes
# (metres). `front`: how high its opening ends in front of the leg, in lengths of the shoe, as `sides` and `behind` are; `pad`: how thick the edge of the opening is, in times that of a plain one;
# `ramp`: how straight the instep rises from the toes to the opening (0..1). `lacing`: from where to where the laces go, in lengths of the shoe before the opening, and half as wide as they are
# (metres), `lace`: how broad one of them is: between them one sees the tongue; `tongue`: how high it stands over the opening and half its width (metres).
# `tone`: see `toned`.
TRAINER = dict(nose=0.24, columns=40, rows=9, round=0.64, open=(0.40, 0.022), low=0.26, apron=False, bare=True, last=0.75, rim=(0.0, 0.0), edge=(0.0030, 0.0040), tread=(0.80, 0.74))
# The strap of a slide by its front edge and its back one: at which share of the length it leaves the sole on the inner side and on the outer one, and where it crosses the ridge of the foot.
# It lies over the ball, right behind the toes.
SLIDE = dict(margin=0.0055, reach=0.026, soft=0.0022, edges=((0.805, 0.775, 0.760), (0.585, 0.515, 0.575)), thick=0.0056, second=0.27, lift=0.090, columns=44, spring=(0.0085, 0.0045), ball=0.57, back=0.30, last=0.0,
             rim=(0.0045, 0.0025), edge=(0.0030, 0.0045), tread=(0.80, 0.66))
SHOES = {
    "cross_straps": dict(margin=0.0035, strap=0.0160, thick=0.0034, columns=40, spring=(0.0115, 0.0070), ball=0.57, back=0.30, last=0.0,
                    rim=(0.0080, 0.0055), edge=(0.0030, 0.0055), tread=(0.78, 0.50)),
    "plimsolls": dict(margin=-0.0022, sole=0.0250, toe=0.030, columns=36, rows=8, gap=0.0040, sock=0.20, spring=(0.0155, 0.0085), ball=0.55, back=0.36, last=0.75,
                     rim=(0.0, 0.0), edge=(0.0030, 0.0040), tread=(0.78, 0.70)),
    # `lift`: how thick the sole is under the foot, in shares of its length, for whom the file has nearly standing on the floor.
    "flipflops": dict(margin=0.0065, reach=0.030, soft=0.0032, lift=0.072, strap=(0.0066, 0.0135), thick=0.0036, post=0.0030, knob=0.0050, ends=0.34, columns=44, spring=(0.0115, 0.0070),
                      ball=0.57, back=0.30, last=0.0, rim=(0.0080, 0.0055), edge=(0.0030, 0.0050), tread=(0.80, 0.60)),
    "slipons": dict(margin=0.0004, under=0.093, sole=0.088, toe=0.100, nose=0.22, columns=40, rows=10, round=0.66, open=(0.53, 0.025), low=0.40, sides=0.232, behind=0.310, gap=0.0028, apron=False,
                    spring=(0.0125, 0.0070), ball=0.55, back=0.36, last=0.75, rim=(0.0, 0.0), edge=(0.0030, 0.0040), tread=(0.80, 0.72)),
    "loafers": dict(margin=0.0048, under=0.073, sole=0.066, toe=0.105, nose=0.26, columns=40, rows=10, round=0.66, open=(0.53, 0.025), low=0.36, sides=0.215, behind=0.275, gap=0.0028, apron=True,
                    spring=(0.0145, 0.0080), ball=0.55, back=0.36, last=0.75, rim=(0.0, 0.0), edge=(0.0030, 0.0040), tread=(0.80, 0.72)),
    "flats": dict(margin=0.0010, under=0.046, sole=0.042, toe=0.095, nose=0.55, columns=40, rows=10, round=0.76, open=(0.735, 0.025), low=0.44, sides=0.150, behind=0.270, gap=0.0020, apron=False,
                  spring=(0.0090, 0.0050), ball=0.55, back=0.36, last=0.75, rim=(0.0, 0.0), edge=(0.0025, 0.0035), tread=(0.80, 0.72)),
    "slides": SLIDE,
    # The strap of a sandal is two broad ones, one laid slantwise over the other.
    "sandals": dict(SLIDE, wrap=True),
    # Sneakers with laces that cross: those of a woman are big ones on a high sole, broad up to their padded edge at the ankle, and sewn together out of several pieces (`panels`), those of a man are flat
    # and of one plain cloth.
    "sneakers": dict(female=dict(TRAINER, lift=0.084, sole=0.158, margin=0.0100, longer=(0.0050, 0.0040), toe=0.126, front=0.520, sides=0.343, behind=0.500, gap=0.0092, pad=1.8, ramp=0.6,
                                 lacing=(0.035, 0.315), holes=(0.0150, 0.0140), tongue=(0.0110, 0.0185), laces=5, lace=0.0054, bow=True, panels=True,
                                 spring=(0.0120, 0.0080), ball=0.55, back=0.36),
                     male=dict(TRAINER, lift=0.036, sole=0.108, margin=0.0044, longer=(0.0040, 0.0040), toe=0.084, front=0.450, sides=0.320, behind=0.415, gap=0.0062, pad=1.2, ramp=1.0,
                               lacing=(0.035, 0.345), holes=(0.0200, 0.0180), tongue=(0.0120, 0.0190), laces=5, lace=0.0052, bow=True, tied=0.055, panels=False, tone=(0.72, 0.92),
                               spring=(0.0080, 0.0060), ball=0.55, back=0.36)),
    # What goes with a suit. `arch`: between which shares of its length the sole stands off the floor, and how far: behind that is the block of the heel.
    # A slim last: longer before the toes, an oval in front (`slim`), and low over them. The laces cross over a tongue and reach far enough forward to come out from under the trousers.
    "dress_shoes": dict(lift=0.060, margin=0.0040, longer=(0.0050, 0.0230), sole=0.078, toe=0.074, nose=0.30, columns=38, rows=9, round=0.60, slim=(2.05, 1.95), open=(0.42, 0.022), low=0.28, front=0.350,
                        sides=0.246, ramp=0.9, behind=0.308, gap=0.0040, apron=False, bare=True, lacing=(0.040, 0.225), holes=(0.0135, 0.0110), laces=4, lace=0.0036, cap=0.800, belt=0.0036,
                        spring=(0.0075, 0.0), ball=0.66, back=0.30, last=0.75, rim=(0.0, 0.0), edge=(0.0012, 0.0012), tread=(0.93, 0.93), arch=(0.27, 0.65, 0.0058), sock=0.22, knit=(6, 5), tone=(1.25, 0.95)),
    # A heavy boot for the street and the snow, up to the calf. The trousers hang over it, and nobody looks in beside the leg, so it needs no lining (`lined`).
    "boots": dict(margin=0.0058, lift=0.062, sole=0.104, toe=0.116, nose=0.26, columns=30, rows=8, round=0.64, open=(0.40, 0.022), low=0.28, front=0.435, sides=0.400, behind=0.420, ramp=0.55, gap=0.0086, pad=0.5, lined=False, bare=True,
                  apron=False,
                  spring=(0.0110, 0.0012), ball=0.55, back=0.36, last=0.75, rim=(0.0, 0.0), edge=(0.0030, 0.0040), tread=(0.82, 0.74), sock=0.40, knit=(10, 4), arch=(0.27, 0.45, 0.0120),
                  # Its laces: from which height to which (lengths of the shoe), how far apart their holes are at both ends (half, metres), how many, how broad.
                  lacing=(0.335, 1.100), holes=(0.0125, 0.0150), laces=7, lace=0.0040, shaft=0.0060, tone=(0.80, 0.94)),
    # A rubber boot: a round foot on a thick sole, and a shaft (its "sock") up to the calf that stands off the leg by `shaft`.
    # Its foot goes up over the ankle and the shaft goes on out of it as wide as that is there: cut low like a shoe it was a slipper over a stocking. `tall`: how far up it goes, of the way from the
    # ankle to the knee, in so many `rounds`; `bead`: how far its rim stands out and how high that is. Trousers go into it (`into_a_boot`). Nobody looks in beside the leg, so it needs no
    # lining (`lined`), and the rounds that saves are in the shaft.
    "wellingtons": dict(margin=0.0050, lift=0.062, sole=0.108, toe=0.116, nose=0.22, columns=32, rows=9, round=0.68, open=(0.40, 0.022), low=0.28, front=0.435, sides=0.400, behind=0.420, ramp=0.55, gap=0.0086, pad=0.5, lined=False, bare=True,
                  apron=False,
                  spring=(0.0110, 0.0050), ball=0.55, back=0.36, last=0.75, rim=(0.0, 0.0), edge=(0.0030, 0.0040), tread=(0.82, 0.74), arch=(0.25, 0.40, 0.0140), tall=0.66, rounds=7, shaft=0.0085, bead=(0.0032, 0.0150), tone=(1.05, 0.94)),
    # A pump: it ends in a point, `point` lengths before the toes, and stands on a heel of `heel` lengths, fixed under the last `seat` of the sole; `bend`: where the toes bend and along how much.
    "heels": dict(margin=-0.0018, belt=0.0, inset=0.0006, clear=0.0012, sole=0.036, toe=0.104, nose=0.60, close=1.7, counter=(1.9, 0.80), waves=5, columns=36, rows=9, point=0.150, tip=0.0080, pad=1.8, curve=0.14, soft_edge=4, open=(0.680, 0.022), low=0.46, sides=0.130, behind=0.262, gap=0.0020,
                  apron=False, bare=True,
                  spring=(0.0050, 0.0), ball=0.62, back=0.30, last=0.75, rim=(0.0, 0.0), edge=(0.0024, 0.0024), tread=(0.86, 0.80), slope=0.0, heel=0.48, seat=0.20, bend=(0.70, 0.16), slant=0.140,
                  # How high the end of the heel stands (lengths of the shoe), how far from there the foot rests on it, where the sole bends and over how much, and how much flatter it is under the heel.
                  steep=0.45, tone=(0.95, 0.72)),
}


def measures(kind, sex):
    """The measures of a shoe for somebody of that sex: most are the same for both."""
    return SHOES[kind].get(sex, SHOES[kind])


# How high a heel is at either end of what one may choose, and how much thicker a sole gets (lengths of the shoe).
HEELS, THICKER = (0.15, 0.66), 0.105


def as_told(how):
    """The measures of a kind with what somebody chose besides: `higher`, from -1 to 1 (0: as the kind is), how high the heel is, or how thick the sole."""
    higher = float(np.clip(how.get("higher") or 0.0, -1, 1))
    if not higher:
        return how
    how = dict(how)
    if "heel" in how:
        how["heel"] += abs(higher) * (HEELS[higher > 0] - how["heel"])
    else:
        # Thinner than so much no sole gets; the side of it, that one sees, goes along.
        more = higher * (THICKER if higher > 0 else 0.55 * how.get("lift", 0.0))
        how["lift"], how["sole"] = how.get("lift", 0.0) + more, max(how.get("sole", 0.0) + more, 0.020)
        how["thicker"] = max(more, 0.0)
    return how


# ---- the sole

def sprung(share, how):
    """How far a sole stands off the floor by the place along it (0 the end of the heel, 1 the tip): in front it curves up as a last holds it, the heel is bevelled.
    In the clips the toes of a person do not bend: the whole shoe tips over its ball when the heel comes up, and a flat sole then goes into the floor with its tip."""
    front = np.clip((share - how["ball"]) / (1 - how["ball"]), 0, 1.1) ** 2
    back = np.clip((how["back"] - share) / how["back"], 0, 1.1) ** 2
    begins, ends, up = how.get("arch", (0.0, 1.0, 0.0))
    return how["spring"][0] * front, how["spring"][1] * back + up * eased((share - begins - 0.002) / 0.012) * eased((ends - share) / 0.20)


def on_its_last(cloth, m, how):
    """The shoe `cloth`, built on a flat sole, with its toe and heel off the floor; `m.flat` keeps the places on the flat sole, which the paint goes by."""
    m.flat = cloth.at.copy()
    front, back = sprung((m.flat[:, :2] @ m.along - m.heel) / m.long, how)
    up = np.clip((m.flat[:, 2] - m.floor) / m.high, 0, 1)
    cloth.at[:, 2] += (1 - up) * (front + back) + up * how["last"] * front
    # The rows of the sole that make its side, without the first and the last two: those lie under and on it.
    if any(how["rim"]):
        side = np.unique(cloth.pieces["sole"].grid[3:-2])
        cloth.at[side, 2] += (how["rim"][0] * front[side] / how["spring"][0] + how["rim"][1] * back[side] / how["spring"][1]) * up[side]


def outlined(points, along, margin, count, reach=0.016):
    """The outline of a foot or a shoe seen from above: (count + 1) places at even steps, from the heel round by its left side, seen from above, and
    closed; evened out along itself by `reach` metres and moved out by `margin`. Its height is 0."""
    aside = np.array([-along[1], along[0]])
    flat = points[:, :2]
    middle = np.array([(flat @ along).min() + (flat @ along).max(), (flat @ aside).min() + (flat @ aside).max()]) / 2
    local = np.stack([flat @ along, flat @ aside], axis=1) - middle
    # Round by round in a frame where the foot is as wide as long, so that every side has its share of the rays.
    size = np.abs(local).max(axis=0)
    turn = np.arctan2(local[:, 1] / size[1], local[:, 0] / size[0])
    bins = 60
    number = ((turn + np.pi) / (2 * np.pi) * bins).astype(int) % bins
    far = np.hypot(local[:, 0] / size[0], local[:, 1] / size[1])
    best = np.array([np.flatnonzero(number == k)[far[number == k].argmax()] if (number == k).any() else -1 for k in range(bins)])
    line = even_steps(np.concatenate([local[best[best >= 0]], local[best[best >= 0]][:1]]), 241)[:-1]
    step = np.linalg.norm(np.diff(line, axis=0), axis=1).mean()
    share = np.exp(-0.5 * (np.minimum(np.arange(240), 240 - np.arange(240)) * step / reach) ** 2)
    line = np.stack([np.fft.irfft(np.fft.rfft(line[:, k]) * np.fft.rfft(share / share.sum()).real, 240) for k in range(2)], axis=1)
    # Evening draws the line in; it goes back out to where the foot ends.
    line *= size / np.abs(line).max(axis=0)
    ahead = unit(np.roll(line, -1, axis=0) - np.roll(line, 1, axis=0))
    line = line + margin * np.stack([ahead[:, 1], -ahead[:, 0]], axis=1)
    heel = line[:, 0].argmin()
    line = even_steps(np.concatenate([np.roll(line, -heel, axis=0), line[heel:heel + 1]]), count + 1) + middle
    return np.concatenate([line[:, :1] * along + line[:, 1:] * aside, np.zeros((count + 1, 1))], axis=1)


def blunt(line, along, count, start=0.66, slim=(2.7, 2.25)):
    """An outline (closed, from the heel round) with a full round toe: from `start` of its length on it is an arch as wide as the ball of the foot; `slim`: how full that is ahead and at
    its sides (2 and 2: an ellipse)."""
    aside = np.array([-along[1], along[0]])
    flat, off = line[:, :2] @ along, line[:, :2] @ aside
    heel, long = flat.min(), np.ptp(flat)
    share, toe = (flat - heel) / long, int(flat.argmax())
    one, two = slice(0, int(np.argmax(share > start))), slice(len(share) - int(np.argmax(share[::-1] > start)), len(share))
    a, b = off[one.stop - 1], off[two.start]
    middle, wide = (a + b) / 2, (a - b) / 2
    turn = np.linspace(0, np.pi, 90)[1:-1]
    ahead = np.sin(turn) ** (2 / slim[0])
    round_ = np.stack([heel + long * (start + (1 - start) * ahead),
                       middle + 0.45 * (off[toe] - middle) * ahead + wide * np.sign(np.cos(turn)) * np.abs(np.cos(turn)) ** (2 / slim[1])], axis=1)
    whole = even_steps(np.concatenate([np.stack([flat[one], off[one]], axis=1), round_, np.stack([flat[two], off[two]], axis=1)]), count + 1)
    return np.concatenate([whole[:, :1] * along + whole[:, 1:] * aside, np.zeros((count + 1, 1))], axis=1)


def pointed(line, along, ahead, tip=0.008, room=0.0024):
    """An outline (closed, from the heel round) that runs out into a point `ahead` lengths before the toes: as a string would lie round the foot and a small round there, with a little `room` on
    either side of the toes."""
    aside = np.array([-along[1], along[0]])
    flat, off = line[:-1, :2] @ along, line[:-1, :2] @ aside
    front, long = flat.max(), np.ptp(flat)
    ball = off[flat > front - 0.38 * long]
    off = off + room * eased((flat - front + 0.48 * long) / (0.16 * long)) * np.sign(off - ball.mean())
    turn = np.linspace(np.pi / 2, -np.pi / 2, 9)
    nose = np.stack([front + ahead * long - tip + tip * np.cos(turn), 0.5 * off[flat.argmax()] + 0.25 * (ball.min() + ball.max()) + tip * np.sin(turn)], axis=1)

    def touched(side):
        """The place of the foot and that of the tip where the string leaves them, at one side."""
        steep = side * (off - nose[:, 1:]) / np.maximum(nose[:, :1] - flat, 1e-3)
        over = side * (nose[:, 1] - nose[:, 1:]) - steep.max(axis=1)[:, None] * (nose[:, :1] - nose[:, 0])
        tip_ = int(over.max(axis=1).argmin())
        return int(steep[tip_].argmax()), tip_

    (one, begins), (two, ends) = touched(1), touched(-1)
    nose = nose[begins:ends + 1]
    if one > two:
        # The outline goes round the other way.
        one, two, nose = two, one, nose[::-1]
    local = np.stack([flat, off], axis=1)
    whole = even_steps(np.concatenate([local[:one + 1], nose, local[two:], local[:1]]), len(line))
    # (Where the string leaves the ball of the foot it has a corner, that stood out at the inner side of the shoe: it is evened out over more of its length than the point is.)
    gone = (whole[:-1, 0] - whole[:, 0].min()) / np.ptp(whole[:, 0])
    ball = eased((gone - 0.42) / 0.10) * eased((0.90 - gone) / 0.08)
    for number in range(24):
        even = (np.roll(whole[:-1], 1, axis=0) + 2 * whole[:-1] + np.roll(whole[:-1], -1, axis=0)) / 4
        whole[:-1] += (1.0 if number < 6 else ball[:, None]) * (even - whole[:-1])
    whole[-1] = whole[0]
    return np.concatenate([whole[:, :1] * along + whole[:, 1:] * aside, np.zeros((len(whole), 1))], axis=1)


def ringed(cloth, name, rows, sewn=None):
    """A piece out of closed rounds of places (rows x columns x 3, the last column the first again), from below up. Its first row is the row `sewn` of places of
    another piece, if there is one, and a round that closes in one place is one: rows in one place would each get weights of their own, and part when the foot bends."""
    rows = np.asarray(rows)
    grid = np.full(rows.shape[:2], -1)
    if sewn is not None:
        grid[0] = sewn
    own = np.ones(grid.shape, bool)
    own[:, -1] = False
    own[np.ptp(rows, axis=1).max(axis=1) < 1e-9, 1:] = False
    grid = cloth.piece(name, grid, own)
    grid = cloth.piece(name, np.where(grid < 0, grid[:, :1], grid))
    cloth.at[grid] = rows
    return grid


def soled(cloth, line, aside, floor, high, how, belt=0.0):
    """A sole on the outline `line`: flat below up to a share (`tread`) of the way out, from there rounded up to its edge (`edge` metres over the floor), both given for the
    inner and the outer side of the foot, which rolls outwards; its side a soft bulge, its top a little hollow; `belt` metres it stands out in the middle."""
    middle = line[:-1].mean(axis=0)
    ahead = unit(np.gradient(np.concatenate([line[-2:-1], line, line[1:2]]), axis=0)[1:-1])
    out = np.stack([ahead[:, 1], -ahead[:, 0], np.zeros(len(line))], axis=1)
    off = (line - middle)[:, :2] @ aside
    outer = eased(0.5 + 0.5 * off / np.abs(off).max())
    edge, tread = (how[word][0] + (how[word][1] - how[word][0]) * outer for word in ("edge", "tread"))
    up = lambda height: np.outer(floor + height * np.ones(len(line)), UP)
    level = lambda height, more: line + more * out + up(height)
    inner = lambda height, share, more=0.0: middle + (share * np.ones(len(line)))[:, None] * (line + more * out - middle) + up(height)
    side = lambda share: edge + share * (high - edge)
    # A sole that bends (`tiptoe`) needs places between its middle and its edge: straight from one to the other it would go up into the foot, and the ball come out below.
    between = (0.36, 0.70) if "heel" in how else ()
    ringed(cloth, "sole", [inner(0.0, 0.0), *(inner(0.0, share * tread) for share in between), inner(0.0, tread), inner(0.45 * edge, (1 + tread) / 2), level(edge, -0.0008), level(side(0.25), belt),
                           level(side(0.65), belt * 0.8), level(high - 0.0012, -0.0004), inner(high, 0.955), *(inner(high - 0.0008, share) for share in between[::-1]), inner(high - 0.0008, 0.0)])
    return out


# ---- the shoes

def strapped(cloth, name, foot, start, end, over, how, lift, wide, sink):
    """A strap over the foot from `start` to `end` (places beside it, in the sole), by the place `over` on it: the foot is cut by planes that hold
    the three, and the strap lies `lift` metres off those cuts. Its ends go down `sink` metres below `start`."""
    middle = (start + end) / 2 + (0, 0, 0.004)
    up = unit(over - middle)
    along = unit(np.cross(end - start, up))
    axes = axes_of(along, up)
    heights = np.linspace(-0.5, 0.5, 5) * wide
    radius = softened(filled(rounds(foot, middle, axes, heights)), 7.0, 1.0, even=False)
    ring = Rounds(middle, axes, heights, radius)
    a, b = (float(ring.angle(place)) for place in (start, end))
    turn = np.linspace(a, b, 60)
    line = even_steps(ring.at(0.0, turn, lift), 17)
    turn = np.interp(np.linspace(0, 1, 17), np.linspace(0, 1, 17), ring.angle(line))
    thick, half = how["thick"], 0.5 * wide
    profile = [(-0.93, 0.0), (-1.0, 0.45), (-0.90, 0.92), (-0.45, 1.05), (0.45, 1.05), (0.90, 0.92), (1.0, 0.45), (0.93, 0.0)]
    sign = 1 if a < b else -1
    grid = cloth.piece(name, np.full((len(profile), len(turn)), -1))
    for row, (side, high) in enumerate(profile):
        cloth.at[grid[row]] = ring.at(sign * side * half, turn, lift + high * thick)
    # The foot draws in where it meets the sole; there the ends of the strap go straight down into it.
    line = ring.at(0.0, turn, lift)
    across = unit((end - start) * (1, 1, 0))
    for ends, sign in ((range(8, -1, -1), -1), (range(8, 17), 1)):
        held = ends[int(np.argmax(sign * (line[list(ends)] @ across)))]
        for column in range(held + ends.step, ends[-1] + ends.step, ends.step):
            share = (column - held) / (ends[-1] - held)
            cloth.at[grid[:, column]] = cloth.at[grid[:, held]] + (0, 0, share * (start[2] - sink - line[held, 2]))
    # The bends rounded. Where it goes down the foot may be wider under one of its edges: no part of it in the foot, and none under the sole.
    for _ in range(3):
        cloth.at[grid[:, 1:-1]] += 0.5 * ((cloth.at[grid[:, :-2]] + cloth.at[grid[:, 2:]]) / 2 - cloth.at[grid[:, 1:-1]])
        for row, (_, high) in enumerate(profile):
            cloth.at[grid[row]] = off_skin(foot, cloth.at[grid[row]], lift + high * thick)
    cloth.at[grid, 2] = np.maximum(cloth.at[grid, 2], start[2] - sink)
    return grid


# The way of the two straps of a flip-flop back from the post, on the inner side of the foot (-1) and on the outer one: at which shares of its length they have come to which angle about its middle at
# the sole (degrees from straight up). Behind the ball they are over the edge of the foot and lie along its flank; from the last mark on they turn down into the sole, to this angle.
THONGS = {-1: ((0.45, 57), (0.54, 53), (0.70, 48), (0.86, 42)), 1: ((0.45, 60), (0.62, 49), (0.70, 42), (0.78, 25), (0.86, 0))}
THONG_DOWN = 75
# Somebody is lifted onto a sole of its own thickness (`lift`) where less than this share of it has room under the foot. Whose file has a shoe as thick as that keeps standing as it does.
LIFT_UNDER = 0.5


def bare_foot(look, how):
    """The left foot as it stands in an open shoe, and the flat sole under it: (`Cloth`, its cut). `m.foot` is the skin of the foot, `m.leg` the same up to over the ankle:
    a strap leans back to there, and has to meet the leg and not run out over the cut."""
    foot_at, toe, skin = look.joints["LeftFoot"], look.joints["LeftToeBase"], look.skin

    def skin_up_to(height):
        mine = (skin.points[:, 0] > 0) & (skin.points[:, 2] < foot_at[2] + height)
        return SimpleNamespace(points=skin.points, triangles=skin.triangles[mine[skin.triangles].all(axis=1)], normals=skin.normals)

    m = SimpleNamespace(foot=skin_up_to(0.03), leg=skin_up_to(0.13), along=unit((toe - foot_at)[:2]), floor=look.shoes.points[:, 2].min())
    m.points = skin.points[np.unique(m.foot.triangles)]
    m.aside, under = np.array([-m.along[1], m.along[0]]), m.points[:, 2].min()
    spread_ = samples(m.foot, 3)
    m.line = outlined(spread_[spread_[:, 2] < under + 0.028], m.along, how["margin"], how["columns"], how.get("reach", 0.016))
    cloth, thick, room = Cloth(), how.get("lift", 0) * np.ptp(m.line[:, :2] @ m.along), under - m.floor
    if room < LIFT_UNDER * thick:
        # It is made under the foot as that stands, and goes up with the body at the end (`raised`).
        m.floor -= thick - room
        lifted(m, thick - room)
    m.high = max(under - m.floor + how.get("soft", 0.0012), 0.008)
    # How deep the straps go into the sole, and once more at their ends: never through it.
    m.sink = min(0.004, 0.3 * m.high)
    soled(cloth, m.line, m.aside, m.floor, m.high, how, 0.0010)
    flat = m.line[:, :2] @ m.along
    m.heel, m.long = flat.min(), np.ptp(flat)
    return cloth, m


def beside_foot(m, share, side, up_to=np.inf):
    """The place at the edge of the foot, `share` of the way from the heel to the toes, on its left (1) or right (-1) side seen from above, as deep in the sole as a strap goes. With `up_to` (metres) the
    edge is that of what lies no higher over the sole."""
    local = (m.points[:, :2] @ m.along - m.heel) / m.long
    some = m.points[(np.abs(local - share) < 0.04) & (m.points[:, 2] < m.floor + m.high + up_to)]
    edge = some[(some[:, :2] @ m.aside * side).argmax()]
    return np.append(m.along * (m.heel + share * m.long) + m.aside * (edge[:2] @ m.aside + 0.001 * side), m.floor + m.high - m.sink)


def sandal(look, how):
    """A flat sandal: a sole on the outline of the foot and two straps crossed over the instep."""
    cloth, m = bare_foot(look, how)

    def top(share):
        """The highest place of the foot at that share."""
        some = m.points[np.abs((m.points[:, :2] @ m.along - m.heel) / m.long - share) < 0.03]
        return some[some[:, 2].argmax()]

    # The left foot has its inner side on its right, seen from above and from behind: aside points to the outside of the body there.
    strapped(cloth, "strap one", m.leg, beside_foot(m, 0.72, -1), beside_foot(m, 0.50, 1), top(0.585), how, 0.0008, how["strap"], m.sink)
    strapped(cloth, "strap two", m.leg, beside_foot(m, 0.52, -1), beside_foot(m, 0.74, 1), top(0.60), how, 0.0008 + 0.9 * how["thick"], how["strap"], m.sink)
    on_its_last(cloth, m, how)
    return cloth, m


def on_outline(m, share, side):
    """The place on the outline of the sole at that share of its length, on its left (1) or right (-1) side seen from above, at the height 0."""
    along, off = (m.line[:, :2] @ m.along - m.heel) / m.long, m.line[:, :2] @ m.aside
    tip = int(along.argmax())
    some = np.arange(tip + 1) if (off[tip // 2] - off[(tip + len(off)) // 2]) * side > 0 else np.arange(len(along) - 1, tip - 1, -1)
    return np.stack([np.interp(share, np.maximum.accumulate(along[some]), m.line[some, axis]) for axis in range(3)])


def ridge_of(m):
    """The ridge of the foot: shares of its length from the leg to the toes, and how high the foot is there; and the share where it turns up into the leg."""
    at, steps = samples(m.leg, 3), np.arange(0.30, 0.82, 0.01)
    share = (at[:, :2] @ m.along - m.heel) / m.long
    # Between the tendons the highest place jumps from one side to the other: evened out over 2 cm.
    high = np.array([at[np.abs(share - step) < 0.015][:, 2].max() for step in steps])
    high = np.convolve(np.pad(high, 4, mode="edge"), np.ones(9) / 9, mode="valid")
    # At the toes it falls as steeply again.
    steep = np.flatnonzero((-np.diff(high) > 1.2 * 0.01 * m.long) & (steps[1:] < 0.62))
    return steps, high, steps[steep[-1] + 1] if len(steep) else steps[0]


def banded(cloth, name, m, how, lift, columns=23):
    """The strap of a slide: one broad band from the edge of the sole over the foot to the other edge. It is wider at its ends than on top of the foot, so each of its rows, from the front edge to the
    back one, is a cut of the foot by a plane of its own (`edges`). Beside the foot it goes straight down into the sole."""
    steps, crest, bend = ridge_of(m)
    # Where a cut leans back it would meet the shin over the foot: up there it is not looked for.
    low = m.leg.points[:, 2] < np.interp(bend, steps, crest) + 0.010
    foot = SimpleNamespace(points=m.leg.points, triangles=m.leg.triangles[low[m.leg.triangles].all(axis=1)])
    profile = [(-0.97, 0.0), (-1.0, 0.45), (-0.95, 0.90), (-0.70, 1.08), (-0.35, 1.10), (0.0, 1.10), (0.35, 1.10), (0.70, 1.08), (0.95, 0.90), (1.0, 0.45), (0.97, 0.0)]
    if "deep" in how:
        # (The layer on top has fewer rows: nobody sees its edges from beside.)
        profile = [(-0.97, 0.0), (-0.95, 0.90), (-0.50, 1.10), (0.0, 1.10), (0.50, 1.10), (0.95, 0.90), (0.97, 0.0)]
    sole, deep = m.floor + m.high, how.get("deep", how["thick"] + 0.0006)
    grid = cloth.piece(name, np.full((len(profile), columns), -1))
    for row, (side, high) in enumerate(profile):
        inner, outer, top = ((1 - side) / 2 * one + (1 + side) / 2 * two for one, two in zip(*how["edges"]))
        ends = []
        for place, hand in ((inner, -1), (outer, 1)):
            ends.append(on_outline(m, place, hand) - hand * deep * np.append(m.aside, 0) + (0, 0, sole - m.sink))
        middle = (ends[0] + ends[1]) / 2 + (0, 0, m.sink + 0.004)
        over = middle * (1, 1, 0) + np.append((m.heel + top * m.long - middle[:2] @ m.along) * m.along, np.interp(top, steps, crest))
        up = unit(over - middle)
        across = unit(np.cross(ends[1] - ends[0], up))
        axes, thin = axes_of(across, up), np.array([-0.001, 0.001])
        ring = Rounds(middle, axes, thin, softened(filled(rounds(foot, middle, axes, thin)), 8.0, even=False))
        a, b = (float(ring.angle(place)) for place in ends)
        # It is tight: from the sole straight up to where it meets the foot, and over that without following its hollows.
        line = np.concatenate([ends[:1], ring.at(0.0, np.linspace(a, b, 120), lift), ends[1:]])
        aside_, high_ = (line - middle) @ unit(ends[1] - ends[0]), (line - middle) @ up
        kept = [0]
        for number in range(1, len(line)):
            while len(kept) > 1 and ((aside_[kept[-1]] - aside_[kept[-2]]) * (high_[number] - high_[kept[-2]]) >= (high_[kept[-1]] - high_[kept[-2]]) * (aside_[number] - aside_[kept[-2]])):
                kept.pop()
            kept.append(number)
        line = even_steps(line[kept], columns)
        for _ in range(3):
            line[1:-1] += 0.5 * ((line[:-2] + line[2:]) / 2 - line[1:-1])
        out = unit(np.cross(np.gradient(line, axis=0), across))
        out = out * np.sign((out * (line - middle)).sum(axis=1).mean())
        cloth.at[grid[row]] = off_skin(m.leg, line + high * how["thick"] * out, lift + high * how["thick"])
        cloth.at[grid[row, [0, -1]]] = line[[0, -1]] + high * how["thick"] * out[[0, -1]] * (1, 1, 0)
    return grid


def slide(look, how):
    """A slide: a thick sole a little wider than the foot and one broad strap over the instep, and a narrower one sewn on over the middle of it; toes and heel are free."""
    cloth, m = bare_foot(look, how)
    m.wrap = how.get("wrap", False)
    banded(cloth, "strap", m, how, 0.0010)
    if not m.wrap:
        # (Its edges lie so far inside of those of the broad one, at the inner side, at the outer one and on the ridge.)
        front, back = (np.array(edge) for edge in how["edges"])
        second = dict(how, edges=(front + how["second"] * (back - front), back - how["second"] * (back - front)), thick=0.0024, deep=0.0004)
        banded(cloth, "band", m, second, 0.0010 + 1.02 * how["thick"], 14)
    on_its_last(cloth, m, how)
    return cloth, m


def between_toes(m):
    """Where the big toe and the next one part, as (share of the length, aside, height): there the post of a flip-flop stands. Across the toes the top of the foot goes up
    and down: the first hollow from the inner side is looked for at their tips, where there is air between them, and followed back to where they grow together. On its way it
    may be shallow for a little: on some feet the toes lie close. Without any, where a third of the foot is on its inner side."""
    at, count = samples(m.foot, 5), 28
    share, off = (at[:, :2] @ m.along - m.heel) / m.long, at[:, :2] @ m.aside
    edges, gap, found, shallow = np.linspace(off.min(), off.max(), count + 1), None, None, 0
    for place in np.arange(0.97, 0.70, -0.01):
        some = np.abs(share - place) < 0.009
        number = np.digitize(off[some], edges) - 1
        high = np.array([at[some][number == k, 2].max() if (number == k).any() else m.floor for k in range(count)])
        big = int(np.argmax(high[:9]))
        if gap is None:
            gap = big
            for k in range(big, 20):
                if high[k] < high[gap]:
                    gap = k
                elif high[k] - high[gap] > 0.0015:
                    break
        else:
            start = max(gap - 1, 0)
            gap = start + int(np.argmin(high[start:gap + 2]))
        # A hollow has the big toe before it and the next one behind: where the foot only goes up to its middle there is none.
        if min(high[:gap].max(initial=m.floor), high[gap:gap + 4].max()) - high[gap] > 0.0012:
            found, shallow = (place, (edges[gap] + edges[gap + 1]) / 2, max(high[gap], m.floor + m.high)), 0
        elif found is None:
            gap = None
        else:
            shallow += 1
            if shallow == 4:
                break
    return found or (0.80, off.min() + 0.33 * np.ptp(off), m.floor + m.high + 0.025)


def thonged(cloth, name, m, start, side, how, lift):
    """A strap of a flip-flop, from the post between the toes (`start`) to the edge of the foot on that side (THONGS), along its flank and down into the sole; `lift` metres off the skin, narrow at the
    post and wider and wider behind."""
    along, up, end, columns = np.append(m.along, 0), np.array(UP), beside_foot(m, how["ends"], side, 0.025), 19
    aside = m.points[:, :2] @ m.aside
    middle, axes = along * (m.heel + 0.5 * m.long) + np.append(m.aside * (aside.min() + aside.max()) / 2, m.floor + m.high), axes_of(along, up)
    steps, sign = np.arange(-0.24, 0.52, 0.02) * m.long, side * np.sign(axes[0] @ np.append(m.aside, 0))
    ring = Rounds(middle, axes, steps, softened(filled(rounds(m.leg, middle, axes, steps)), 9.0, 1.0, even=False))
    first = (start @ along - m.heel) / m.long
    knots = np.array([(how["ends"], THONG_DOWN)] + [knot for knot in THONGS[side] if knot[0] < first - 0.04] + [(first, np.degrees(ring.angle(start)) * sign)])
    # At even shares of the length, its bends rounded; from the last of the marks on it turns down.
    share = np.linspace(first, how["ends"], 90)
    turn = np.interp(share, *knots.T)
    for _ in range(12):
        turn[1:-1] = (turn[:-2] + 2 * turn[1:-1] + turn[2:]) / 4
    line = ring.at((share - 0.5) * m.long, np.radians(turn) * sign, lift)
    # Down beside the foot, and not in under it where that is round.
    down = np.clip((knots[1, 0] - share) / (knots[1, 0] - knots[0, 0]), 0, 1)
    line += np.stack([down, down, down ** 2], axis=1) * (end - line[-1])
    line = even_steps(line, columns)
    way, out = unit(np.gradient(line, axis=0)), ring.normal(ring.height(line), ring.angle(line))
    out *= np.where((out * (line - middle)).sum(axis=1) < 0, -1, 1)[:, None]
    wide, across = np.interp(np.linspace(0, 1, columns), (0, 0.25, 1), (how["strap"][0], 0.75 * how["strap"][0] + 0.25 * how["strap"][1], how["strap"][1])), unit(np.cross(out, way))
    profile = [(-0.90, 0.0), (-1.0, 0.45), (-0.86, 0.92), (-0.40, 1.08), (0.40, 1.08), (0.86, 0.92), (1.0, 0.45), (0.90, 0.0)]
    grid = cloth.piece(name, np.full((len(profile), columns), -1))
    for row, (part, high) in enumerate(profile):
        cloth.at[grid[row]] = line + (part * wide / 2)[:, None] * across + high * how["thick"] * out
    # Off the skin all across at once, by as much as the place of it needs that lies deepest, and the same a little before and behind it: pushed out point by point it went over every tendon and toe by itself, a lumpy
    # tube, and rubber is one smooth band.
    for _ in range(4):
        cloth.at[grid[:, 1:-1]] += 0.5 * ((cloth.at[grid[:, :-2]] + cloth.at[grid[:, 2:]]) / 2 - cloth.at[grid[:, 1:-1]])
        need = np.max([((off_skin(m.foot, cloth.at[grid[row]], lift + high * how["thick"]) - cloth.at[grid[row]]) * out).sum(axis=1) for row, (_, high) in enumerate(profile)], axis=0)
        wide_ = np.max([np.pad(np.maximum(need, 0), 1, mode="edge")[k:k + columns] for k in range(3)], axis=0)
        for _ in range(2):
            wide_ = np.convolve(np.pad(wide_, 1, mode="edge"), (0.25, 0.5, 0.25), mode="valid")
        cloth.at[grid] += (np.maximum(wide_, need) * eased((np.linspace(1, 0, columns)) / 0.10))[None, :, None] * out
    # Its end is in the sole, and no part of it goes through that.
    cloth.at[grid[:, -1], 2] = np.minimum(cloth.at[grid[:, -1], 2], m.floor + m.high - 0.0010)
    cloth.at[grid, 2] = np.maximum(cloth.at[grid, 2], end[2])
    return grid


def flipflop(look, how):
    """A flip-flop: a soft sole a little wider than the foot, a post between the big toe and the next one, and a strap from there to either side."""
    cloth, m = bare_foot(look, how)
    share, off, high = between_toes(m)
    m.post = np.append(m.along * (m.heel + share * m.long) + m.aside * off, high)
    lift = 0.0010
    straps = [thonged(cloth, name, m, m.post + (0, 0, lift), side, how, lift) for name, side in (("strap one", -1), ("strap two", 1))]
    # The post, thick enough to be seen between the toes, and on it a knob that holds the two straps where they begin.
    high = max(high, cloth.at[[grid[[0, -1], 0] for grid in straps], 2].mean() - lift)
    thin, knob, top = how["post"], how["knob"], high + lift + how["thick"]
    turn = np.linspace(0, 2 * np.pi, 13)
    round_ = lambda radius, height: np.append(m.post[:2], 0) + radius * np.stack([np.cos(turn), np.sin(turn), 0 * turn], axis=1) + (0, 0, height)
    rows = [round_(thin, m.floor + m.high - m.sink), round_(thin, high - 0.0050), round_(1.15 * thin, high - 0.0015), round_(knob, top - 0.0030), round_(knob, top - 0.0008), round_(0.72 * knob, top + 0.0012), round_(0.0, top + 0.0018)]
    for row in rows:
        row[-1] = row[0]
    ringed(cloth, "post", rows)
    on_its_last(cloth, m, how)
    return cloth, m


def ankle(look, floor, along, aside):
    """The left ankle over the shoe: its middle (a place at height 0) and half how long and how wide it is, from the skin or from the sock of the old shoe; and never as
    wide as the trousers that hang over it: the body step narrows their legs, and an old sock, which stays as it was, then stands out through them."""
    foot, heights = look.joints["LeftFoot"], floor + np.array([0.100, 0.108, 0.116])
    origin, axes = np.array([foot[0], foot[1], 0.0]), axes_of(UP, np.append(along, 0))
    left = lambda surface: SimpleNamespace(points=surface.points, triangles=surface.triangles[(surface.points[surface.triangles][:, :, 0] > 0).all(axis=1)])
    found = [rounds(left(surface), origin, axes, heights) for surface in (look.skin, look.shoes)]
    radius = softened(filled(np.where(np.isfinite(found[0]).mean(axis=1, keepdims=True) > 0.9, found[0], np.fmax(*found))), 5.0, even=False).mean(axis=0)
    leg = left(look.bottom) if look.bottom else None
    hem = leg.points[np.unique(leg.triangles)][:, 2].min() if leg else np.inf
    if hem < floor + 0.16:
        radius = np.minimum(radius, filled(rounds(leg, origin, axes, hem + np.linspace(0.012, 0.045, 4))).min(axis=0) - 0.0080)
    ring = origin + np.stack([radius * np.sin(ANGLES), radius * np.cos(ANGLES), 0 * ANGLES], axis=1) @ axes
    ends = [(ring[:, :2] @ way).min() for way in (along, aside)], [(ring[:, :2] @ way).max() for way in (along, aside)]
    middle = np.mean(ends, axis=0)
    return np.append(middle[0] * along + middle[1] * aside, 0), np.ptp(ends, axis=0) / 2


def risen(foot, collar, ahead, toe, count, nose=0.20, ramp=0.0, slope=0.0, close=1.45, round_=(2.3, 0.60)):
    """The rows (count + 1) of an upper from the edge of the sole (`foot`) up to its opening (`collar`), as one sheet: at the sides and behind a wall that bulges, in front
    (`ahead`, 0..1 by the column) a round box for the toes first, `toe` metres high after the share `nose` of the way, and from there a ramp up the instep, all straight with a `ramp` of 1.
    `slope`: how much of a slope instead of a wall the sides are, and `round_` how square that wall is; `close`: how much closer together the rows are at the sole, where the sheet turns most."""
    rows, rise = [], collar[:, 2] - foot[:, 2]
    for t in np.linspace(0, 1, count + 1):
        h = t ** close
        dome = (1 - (1 - h) ** round_[0]) ** round_[1]
        place = foot + h * (collar - foot)
        wall = rise * ((1 - slope) * (0.72 * dome + 0.28 * h ** 1.6) + slope * h ** 0.8)
        box = toe * np.sqrt(1 - (1 - min(h / nose, 1)) ** 2.2)
        front = box + (rise - toe) * ((1 - ramp) * eased((h - 0.12) / 0.88) ** 1.15 + ramp * np.clip((h - 0.5 * nose) / (1 - 0.5 * nose), 0, 1))
        share = eased(ahead * 1.25) ** 1.2
        place[:, 2] = foot[:, 2] + (1 - share) * wall + share * front
        rows.append(place)
    return rows


def crowded(line, count, share=0.45, about=None):
    """(count + 1) places on a closed outline, closer together where it turns: a heel is round, and at even steps it would have corners. `share` of them go by how far it turns, the rest
    by how long it is; with `about`, the middle of a high opening, half of all by how far they go round that: its edge falls and rises beside the ankle, where an outline runs straight."""
    way = np.diff(line, axis=0)
    long, heading = np.linalg.norm(way, axis=1), np.unwrap(np.arctan2(way[:, 1], way[:, 0]))
    turns = np.abs(np.append(np.diff(heading), (heading[0] - heading[-1] + np.pi) % (2 * np.pi) - np.pi))
    turns = (turns + np.roll(turns, 1)) / 2
    part = (1 - share) * long / long.sum() + share * turns / turns.sum()
    if about is not None:
        round_ = np.unwrap(np.arctan2(*(line - about)[:, :2].T))
        part = 0.5 * part + 0.5 * np.abs(np.diff(round_)) / np.abs(np.diff(round_)).sum()
    gone = np.concatenate([[0], np.cumsum(part)])
    at = np.linspace(0, gone[-1], count + 1)
    return np.stack([np.interp(at, gone, line[:, k]) for k in range(3)], axis=1)


def stepped(line, whole, along, at, wide=0.016):
    """An outline `line` with two of its places at each side moved along the outline they are cut from (`whole`) to right behind and right before the share `at` of its length: there a heel ends upright.
    At the even steps of the rest it ran out into the sole over a finger's width, and the sole was a wave."""
    line, flat = line.copy(), whole[:, :2] @ along
    heel, long = flat.min(), np.ptp(flat)
    share, tip = (flat - heel) / long, int(flat.argmax())
    own = (line[:, :2] @ along - heel) / long
    front = int(own.argmax())
    for some, mine in ((np.arange(tip + 1), np.arange(1, front)), (np.arange(len(whole) - 1, tip - 1, -1), np.arange(len(line) - 2, front, -1))):
        ahead = int(np.argmax(own[mine] > at + wide / 2))
        for number, to in ((mine[ahead - 1], at), (mine[ahead], at + wide)):
            line[number] = [np.interp(to, np.maximum.accumulate(share[some]), whole[some, axis]) for axis in range(3)]
    return line


def flowing(ring, waves):
    """A closed edge (its last place the first) as one long curve: of what it does on its way round only the `waves` longest. Laid on the foot place by place it has a corner wherever that turns."""
    gone = np.append(0, np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1)))
    even = np.linspace(0, gone[-1], 256, endpoint=False)
    told = np.fft.rfft(np.stack([np.interp(even, gone, ring[:, axis]) for axis in range(3)], axis=1), axis=0)
    told *= np.clip(waves + 1.5 - np.arange(len(told)), 0, 1)[:, None]
    long = np.fft.irfft(told, 256, axis=0)
    return np.stack([np.interp(gone, np.append(even, gone[-1]), np.append(long[:, axis], long[0, axis])) for axis in range(3)], axis=1)


def cleared(skin, sheet, gap, first=0):
    """A sheet of rounds (rows x columns x 3, the last column the first again) out of the skin by `gap` metres, from the row `first` on. What lifts it is a toe here and the bone
    of the ankle there: each time the lift is spread over the places round it, so that it does not show where the skin was."""
    sheet = sheet.copy()
    for number in range(9):
        lift = (off_skin(skin, sheet[:, :-1].reshape(-1, 3), gap) - sheet[:, :-1].reshape(-1, 3)).reshape(len(sheet), -1, 3)
        lift[:first] = 0
        if number < 8:
            for _ in range(2):
                beside_ = (np.roll(lift, 1, axis=1) + np.roll(lift, -1, axis=1)) / 2
                over = (np.concatenate([lift[:1], lift[:-1]]) + np.concatenate([lift[1:], lift[-1:]])) / 2
                lift = 0.4 * lift + 0.4 * beside_ + 0.2 * over
            lift[:first] = 0
        sheet[:, :-1] += lift
        sheet[:, -1] = sheet[:, 0]
    return sheet


def opened(ring, turn, share, line, first, heights, curve=0.10, soft=3):
    """How high the edge of a shoe lies all round (`turn`, the angles from its middle) that is cut round the foot alone: where its `line`, a height for each share of the length, meets the foot. In
    front it ends across the foot at the share `first` (one, or one for each angle), farther back at the sides by `curve`, whatever the height there: over the toes a foot falls so little that a
    height would not say where."""
    heights = np.linspace(heights[0], heights[-1], 400)
    there = share(ring.at(heights[:, None], turn[None]))
    ahead = np.cos(turn) > 0.3
    # As one sees it from above: at the ground a foot goes back again under its toes.
    there[:, ahead] = np.maximum.accumulate(there[::-1, ahead], axis=0)[::-1]
    over = np.where(ahead & (there > first - curve * np.sin(turn) ** 2), -1.0, heights[:, None] - np.interp(there, line[:, 0], line[:, 1]))
    height = heights[np.where((over >= 0).any(axis=0), (over >= 0).argmax(axis=0), len(heights) - 1)]
    # (`soft`: how often it is evened out: the more, the rounder the corners between the front and the sides.)
    for _ in range(soft):
        height[:-1] = (np.roll(height[:-1], 1) + 2 * height[:-1] + np.roll(height[:-1], -1)) / 4
    height[-1] = height[0]
    return height


def lifted(m, up):
    """The cut `m` of a shoe whose sole goes `up` metres under the floor: whoever wears it goes up by that, the feet as all the rest (`stood_up`)."""
    m.up, m.back, m.stands = up, 0.0, lambda places: places + up * UP


def brimmed(turn, how, wide=20.0, lowest=(80.0, 96.0), up=152.0):
    """How high the edge of a shoe lies that goes up before the leg (lengths of the shoe), by the angle `turn` round the middle of its opening: `front` as far as the tongue is `wide` (degrees), `lowest`
    beside the ankle, and `up` behind the heel. By the angle and not by the place on the foot: the leg stands nearer the inner side of the shoe, and by that one side would be a peak and the other a gap."""
    off = np.abs(np.degrees((turn + np.pi) % (2 * np.pi) - np.pi))
    return (how["sides"] + (how["front"] - how["sides"]) * eased((lowest[0] - off) / (lowest[0] - wide))
            + (how["behind"] - how["sides"]) * eased((off - lowest[1]) / (up - lowest[1])))


def slipped_on(look, how):
    """A low shoe without laces, cut out round the foot: a sole, an upper as one sheet up to its opening, and a lip that turns in there. The opening lies on the foot. `open`
    says where it begins in front and ends behind, as shares of the length of the shoe; in front it is as high as the foot is there, and `sides` and `behind` how high it is
    beside the arch and at the heel, in lengths of the shoe."""
    foot_at, toe, shoes, skin = look.joints["LeftFoot"], look.joints["LeftToeBase"], look.shoes, look.skin
    floor, along = shoes.points[:, 2].min(), unit((toe - foot_at)[:2])
    aside, way = np.array([-along[1], along[0]]), np.append(along, 0)
    left = lambda surface, height: SimpleNamespace(points=surface.points, triangles=surface.triangles[((surface.points[:, 0] > 0) & (surface.points[:, 2] < floor + height))
                                                                                                     [surface.triangles].all(axis=1)])
    # The outline of the old shoe, and of the foot where that comes out of it: seen from above a toe may. A shoe that is cut round the foot alone (`bare`) needs a whole one.
    low = [samples(left(shoes, 0.09), 6)] * (not how.get("bare")) + [samples(SimpleNamespace(points=skin.points + 0.0035 * skin.normals, triangles=left(skin, 0.09).triangles), 4)]
    spread_ = np.concatenate([places[places[:, 2] < floor + 0.045] for places in low])
    line = outlined(spread_, along, how["margin"], 240)
    line = pointed(line, along, how["point"], how.get("tip", 0.008)) if how.get("point") else blunt(line, along, 240, how["round"], how.get("slim", (2.7, 2.25)))
    if "longer" in how:
        flat = line[:, :2] @ along
        ends = 2 * (flat - flat.min()) / np.ptp(flat) - 1
        line = line + (how["longer"][1] * eased(ends) - how["longer"][0] * eased(-ends))[:, None] * way
    flat = line[:, :2] @ along
    about = np.append(along * (flat.min() + 0.5 * sum(how["open"]) * np.ptp(flat)) + aside * (line[:-1, :2] @ aside).mean(), 0) if "front" in how else None
    whole, line = line, crowded(line, how["columns"], about=about)
    if "arch" in how:
        line = stepped(line, whole, along, how["arch"][0])
    flat = line[:, :2] @ along
    heel, long = flat.min(), np.ptp(flat)
    # A sole thicker than there is room for goes down under the floor, and the body goes up by that at the end (`raised`).
    room = skin.points[left(skin, 0.09).triangles, 2].min() - floor
    up = max(how["lift"] * long - room, how.get("thicker", 0) * long, 0.0) if "lift" in how else 0.0
    if "under" in how:
        # So much of a thin sole is under the foot, where the file has the skin of the foot whole and standing on the floor: else the toes come out below it, where the tip is off the floor. All that is
        # told from the floor goes up with the foot.
        up = max(how["under"] * long - room, 0.0)
        how = dict(how, **{name: how[name] + much * up / long for name, much in (("toe", 0.9), ("sides", 1.0), ("behind", 1.0))})
    floor = floor - up
    cloth, high, middle = Cloth(), how["sole"] * long, (line[:-1, :2] @ aside).mean()
    out = soled(cloth, line, aside, floor, high, how, how.get("belt", 0.0018))
    share = lambda places: (places[..., :2] @ along - heel) / long
    # The foot in rounds about an upright line in the middle of the opening; where a file has cut the skin away under the old shoe, that shoe stands for it.
    first, last = how["open"]
    top = max(0.50, how.get("front", 0) + 0.12)
    centre, axes, heights = np.append(along * (heel + 0.5 * (first + last) * long) + aside * middle, 0), axes_of(UP, way), floor + long * np.linspace(0.05, top, 40)
    foot = left(skin, (top + 0.12) * long)
    own, other = (rounds(surface, centre, axes, heights) for surface in (foot, left(shoes, (top + 0.12) * long)))
    ring = Rounds(centre, axes, heights, softened(filled(np.where(np.isfinite(own), own, other)), 7.0, 1.2, even=False))
    # In front the opening goes where the foot is as high as it is there.
    ridge_ = ring.far(heights, np.zeros(len(heights)))
    ridge_ = np.maximum.accumulate(ridge_[::-1])[::-1] if how.get("bare") else np.minimum.accumulate(ridge_)
    front = float(np.interp(-0.5 * (first - last) * long, -ridge_, heights))
    if "front" in how:
        front = floor + how["front"] * long
        first = float(share(ring.at(front, 0.0)))
    turn = ring.angle(line)
    # And nowhere lower than the skin goes down, where it ends under the old shoe: past its edge one would look into the new one.
    there = np.isfinite(own)
    ends = np.where(there[0] | ~there.any(axis=0), heights[0], heights[there.argmax(axis=0)] + 0.006)
    ends = softened(np.max([np.roll(ends, k) for k in range(-3, 4)], axis=0)[None], 12.0, even=False)[0]
    least = np.interp(turn, ANGLES, ends, period=2 * np.pi)
    knots = np.array([(last, how["behind"]), (last + 0.09, how["behind"]), (0.5 * (last + 0.09) + 0.5 * how["low"], 0.5 * (how["behind"] + how["sides"])), (how["low"], how["sides"]),
                      (0.45 * how["low"] + 0.55 * first, 0.6 * how["sides"] + 0.4 * (front - floor) / long), (first, (front - floor) / long)])
    height = np.full(len(turn), floor + how["sides"] * long)
    if "front" in how:
        height = np.maximum(floor + long * brimmed(turn, how), least)
    elif how.get("bare"):
        # The little toe begins farther back than the big one, and the edge of a pump goes by the roots of the toes (`slant`).
        outer = eased(((ring.at(heights[len(heights) // 2], turn) - centre)[:, :2] @ aside) / (0.10 * long))
        height = np.maximum(opened(ring, turn, share, np.stack([knots[:, 0], floor + long * knots[:, 1]], axis=1), first - how.get("slant", 0.0) * outer, heights, how.get("curve", 0.10), how.get("soft_edge", 3)), least)
    for _ in range(0 if how.get("bare") else 8):
        at = share(ring.at(height, turn))
        wants = floor + long * np.interp(at, knots[:, 0], knots[:, 1])
        height = height + 0.6 * (wants - height)
        height[:-1] = (np.roll(height[:-1], 1) + 2 * height[:-1] + np.roll(height[:-1], -1)) / 4
        height = np.maximum(height, least)
        height[-1] = height[0]
    edge = lambda more, up: ring.at(height + up, turn, how["gap"] - more)
    bare = SimpleNamespace(points=skin.points, triangles=foot.triangles, normals=skin.normals)
    collar = edge(0.0, 0.0)
    collar[-1] = collar[0]
    collar = cleared(bare, collar[None], how["gap"])[0]
    if how.get("waves"):
        collar = cleared(bare, flowing(collar, how["waves"])[None], 0.6 * how["gap"])[0]
    rows = risen(line - how.get("inset", 0.0020) * out + (0, 0, floor + high - 0.0030), collar, np.maximum(np.cos(turn), 0), how["toe"] * long, how["rows"], how["nose"], how.get("ramp", 0.0), how.get("slope", 0.0), how.get("close", 1.45), how.get("counter", (2.3, 0.60)))
    rows, clear = np.stack(rows), 0.0030
    if how.get("clear"):
        # A shoe that is thin and low in front lies on the toes, a little in them: they go in under it, and nobody sees that (`covered_foot`).
        clear = (clear + (how["clear"] - clear) * eased((share(rows) - first) / 0.08))[:, :-1].ravel()
    rows = cleared(bare, rows, clear, first=1)
    if how.get("waves"):
        # (Where the heel of the foot pushed one row out and not the next the outline of the shoe had a notch.)
        for _ in range(4):
            rows[1:-1] = 0.5 * rows[1:-1] + 0.25 * (rows[:-2] + rows[2:])
    rows = list(rows)
    lined = np.interp(share(collar), (0.4 * first, 0.8 * first), (1, 0))[:, None]
    hem = (1 - lined) * edge(0.0050, -0.0120) + lined * (line - 0.0070 * out + (0, 0, floor + high - 0.0010))
    # The lip goes over the edge and in under the skin. Behind and at the sides it goes on down to the sole as a lining: when the person stands, the leg leans away from the heel
    # of the shoe by a few millimetres, and one looks in there. In front the foot fills the shoe.
    within = SimpleNamespace(points=bare.points, triangles=bare.triangles, normals=-bare.normals)
    pad = how.get("pad", 1.0)
    lip = [rows[-1]] + [cleared(bare, np.stack([row]), gap)[0] for row, gap in ((edge(0.0008 * pad, 0.0017 * pad), 0.0026), (edge(0.0024 * pad, 0.0016 * pad), 0.0010))] \
        + [off_skin(within, row, deep) for row, deep in ((edge(0.0040 * pad, -0.0020), 0.0010), (hem, 0.0022))[:2 if how.get("lined", True) else 1]]
    for row in rows + lip:
        row[-1] = row[0]
    upper = ringed(cloth, "upper", rows)
    ringed(cloth, "lip", lip, upper[-1])
    if how.get("sock"):
        # Between the shoe and the trousers one sees no skin, however the leg goes.
        shin = SimpleNamespace(points=skin.points, triangles=left(skin, 1.6 * long).triangles, normals=skin.normals)
        ringed(cloth, "sock", sock_on(shin, foot_at, look.joints["LeftLeg"], collar if "front" in how else collar[:, 2].min() - 0.010, how))
    m = SimpleNamespace(line=line, along=along, aside=aside, heel=heel, long=long, floor=floor, high=high, middle=middle, collar=rows[-1], first=first, ring=ring, front=front, on_toes="clear" in how,
                        up_to=rows[-1][:, 2].max())
    if up:
        lifted(m, up)
    return cloth, m


def slipon(look, how):
    """A slip-on: a rubber sole and a plain upper with an elastic at either side of the instep; or a loafer: a thinner sole, and an apron sewn in over the toes."""
    cloth, m = slipped_on(look, how)
    m.apron = how["apron"]
    on_its_last(cloth, m, how)
    return cloth, m


def boot(look, how):
    """A boot of leather with laces up the shaft, a heel of its own, and a shaft that stands off the leg, a little wider at its rim."""
    cloth, m = slipped_on(look, how)
    grid = cloth.pieces["sock"].grid
    places = cloth.at[grid[:, :-1]]
    out = unit((places - places.mean(axis=1, keepdims=True)) * (1, 1, 0))
    share = np.linspace(0, 1, len(grid) - 1)
    # As wide as the foot it comes out of from the first; fuller at the calf.
    off = how["shaft"] + 0.0035 * eased((share - 0.45) / 0.55)
    # (Its last round is the rim folded in.)
    cloth.at[grid[:, :-1]] = places + np.append(off, off[-1])[:, None, None] * out
    m.apron, m.boot, m.breast = False, grid, how["arch"][0]
    laced_up(cloth, m, how)
    on_its_last(cloth, m, how)
    return cloth, m


def laced_up(cloth, m, how):
    """The laces of a boot, from the instep up the front of its shaft: from each pair of holes they cross to the next, and one lies straight over the lowest. As flat bands on the leather, told by their height and by
    how far they lie round the leg: seen from above, as those of a shoe are laid, the shaft is a wall."""
    names, way = ("upper", "sock"), np.append(m.along, 0)
    surface = SimpleNamespace(points=cloth.at.copy(), triangles=cloth.triangles(*names))
    ring = cloth.at[cloth.pieces["sock"].grid[0, :-1]]
    origin, axes = np.append(ring[:, :2].mean(axis=0), 0), axes_of(UP, way)
    low, high = (m.floor + share * m.long for share in how["lacing"])
    high = min(high, cloth.at[cloth.pieces["sock"].grid[-2, :-1], 2].min() - 0.010)
    fine = np.arange(low - 0.015, high + 0.012, 0.003)
    m.ankle = origin[:2]
    around = Rounds(origin, axes, fine, softened(filled(rounds(surface, origin, axes, fine)), 3.0, 1.0, even=False))
    count = how["laces"]
    m.eyes = np.stack([np.linspace(low, high, count), np.linspace(*how["holes"], count)], axis=1)
    bands = [((m.eyes[0], -1), (m.eyes[0], 1), 0.0)]
    for one, two in zip(m.eyes[:-1], m.eyes[1:]):
        bands += [((one, side), (two, -side), up) for side, up in ((1, 0.0), (-1, 0.0014))]
    t, profile = np.linspace(0, 1, 5), ((-1.0, -0.0010), (-0.55, 0.0028), (0.55, 0.0028), (1.0, -0.0010))
    for number, ((one, a), (two, b), up) in enumerate(bands):
        height, aside = one[0] + (two[0] - one[0]) * t, a * one[1] + (b * two[1] - a * one[1]) * t
        turn = aside / np.maximum(around.far(height, 0 * t), 0.01)
        # (On the leather itself: over the instep the rounds, evened out, ran under it.)
        line = near(around.at(height, turn, 0.0), surface)[2]
        normal = unit(np.cross(around.at(height, turn + 0.05, 0.0) - around.at(height, turn - 0.05, 0.0), around.at(height + 0.003, turn, 0.0) - around.at(height - 0.003, turn, 0.0)))
        normal *= np.sign(dot(normal, line - origin * (1, 1, 0) - height[:, None] * UP))[:, None]
        across = unit(np.cross(normal, np.gradient(line, axis=0)))
        ends = 1 - 1.3 * eased((np.abs(2 * t - 1) - 0.74) / 0.26)
        grid = cloth.piece(f"lace {number}", np.full((len(profile), len(t)), -1))
        for row, (side, thick) in enumerate(profile):
            cloth.at[grid[row]] = line + side * 0.5 * how["lace"] * across + ((thick + up * (thick > 0)) * ends)[:, None] * normal
        seen = np.cross(cloth.at[grid[1, 3]] - cloth.at[grid[1, 2]], cloth.at[grid[2, 2]] - cloth.at[grid[1, 2]])
        if seen @ normal[2] < 0:
            cloth.at[grid] = cloth.at[grid][::-1].copy()


def wellington(look, how):
    """A rubber boot: a foot that goes up over the ankle, a heel under it, and a shaft that goes on out of that as wide as it is there, straight up over the calf and over trousers that are in it."""
    cloth, m = slipped_on(look, how)
    grid = shafted(look, cloth, m, how)
    m.apron, m.boot, m.stiff, m.breast = False, grid, True, how["arch"][0]
    on_its_last(cloth, m, how)
    return cloth, m


def shafted(look, cloth, m, how):
    """The shaft of a boot, sewn on the edge of its foot, with a rim as thick as rubber is and its wall folded in: `shaft` off the leg, `tall` of the way from the ankle to the knee. As a stocking on the shin it had
    the forms of a calf, and rubber has none of its wearer's."""
    foot, knee, ring = look.joints["LeftFoot"], look.joints["LeftLeg"], cloth.pieces["upper"].grid[-1]
    top, origin, axes, edge = foot[2] + how["tall"] * (knee[2] - foot[2]), np.array([foot[0], foot[1], 0.0]), axes_of(UP), cloth.at[ring]
    turn, begins, starts = np.arctan2(*((edge - origin) @ axes[:2].T).T), edge[:, 2], np.linalg.norm((edge - origin)[:, :2], axis=1)
    ways = np.stack([np.sin(turn), np.cos(turn), 0 * turn], axis=1) @ axes
    fine = np.linspace(begins.min(), top, 40)
    skin = look.skin
    leg = SimpleNamespace(points=skin.points, triangles=skin.triangles[((skin.points[:, 0] > 0) & (skin.points[:, 2] < knee[2]))[skin.triangles].all(axis=1)])
    wants = filled(rounds(leg, origin, axes, fine)) + how["shaft"]
    if getattr(look, "in_boot", None) is not None:
        inside = rounds(look.in_boot, origin, axes, fine)
        wants = np.maximum(wants, np.where(np.isfinite(inside), inside + 0.0070, 0))
    wants = spanned(wants)
    # From over the ankle up to the rim straight, or what the calf asks for.
    share, low = (fine - fine[0]) / np.ptp(fine), int(np.argmax(fine > begins.max() + 0.02))
    line = wants[low] + np.maximum(wants[-1] - wants[low], 0) * np.clip((share - share[low]) / (1 - share[low]), 0, 1)[:, None]
    wide = softened(np.maximum(wants, line), 6.0, 3.0, even=False)
    # (Evened out it had gone in where the leg stands out farthest, and the trousers came through behind.)
    wide = wide + np.maximum(softened(np.maximum(wants - wide, 0).max(axis=0)[None], 12.0, even=False), 0) + np.maximum(wants - wide, 0).max() * 0.5
    wide = np.stack([np.interp(turn, ANGLES, row, period=2 * np.pi) for row in wide])
    (bead, high), rows = how["bead"], []
    for t in np.linspace(0, 1, how["rounds"] + 1)[1:]:
        up = begins + t ** 1.25 * (top - high - begins)
        out = np.array([np.interp(up[k], fine, wide[:, k]) for k in range(len(turn))])
        rows.append((up, starts + (out - starts) * eased((up - begins) / 0.045)))
    last = rows[-1][1]
    rows += [(0 * turn + top - high + up, last + out) for up, out in ((0.0012, bead), (high - 0.0015, bead), (high, 0.35 * bead), (high - 0.0010, -0.0040))]
    # (The wall inside goes in with the outer one: straight down it came out behind, and was a step under the rim.)
    down = top - 0.040
    rows.append((0 * turn + down, np.minimum(last, np.array([np.interp(down, fine, line_) for line_ in wide.T])) - 0.0060))
    return ringed(cloth, "sock", np.stack([edge] + [origin + far[:, None] * ways + up[:, None] * UP for up, far in rows]), ring)


def laced_shoe(look, how):
    """A shoe for a suit: a thin sole with a block under the heel, a cap over the toes, and a few thin laces on the instep."""
    cloth, m = slipped_on(look, how)
    m.laced, m.half, m.cap = how["lacing"][1], max(how["holes"]), how["cap"]
    upper = SimpleNamespace(points=cloth.at.copy(), triangles=cloth.triangles("upper"))
    upper.normals = normals_of(upper.points, upper.triangles)
    m.breast, m.laces = how["arch"][0], (how["lacing"][0], *how["holes"])
    laced(cloth, m, upper, how)
    on_its_last(cloth, m, how)
    return cloth, m


def laced(cloth, m, upper, how):
    """The laces of a sneaker: at each pair of holes one goes over to the next hole of the other side, from either side, and one lies straight across in front; or all of them lie straight across
    (`bars`), as on a shoe for a suit. Each is a flat band laid on the upper."""
    count, columns = how["laces"], 5
    shares, half = m.first + np.linspace(*how["lacing"], count), np.linspace(*how["holes"], count)
    bands = [((shares[-1], -half[-1]), (shares[-1], half[-1]), 0.0)]
    for number in range(count - 2, -1, -1):
        if how.get("bars"):
            bands.append(((shares[number], -half[number]), (shares[number], half[number]), 0.0))
            continue
        for side, up in ((1, 0.0), (-1, 0.0013)):
            bands.append(((shares[number + 1], -side * half[number + 1]), (shares[number], side * half[number]), up))
    profile, t = ((-1.0, -0.0012), (-0.62, 0.0022), (0.62, 0.0022), (1.0, -0.0012)), np.linspace(0, 1, columns)
    for number, (one, two, up) in enumerate(bands):
        share, off = (one[k] + (two[k] - one[k]) * t for k in (0, 1))
        guess = np.concatenate([(m.heel + share * m.long)[:, None] * m.along + (m.middle + off)[:, None] * m.aside, np.full((columns, 1), m.front + 0.01)], axis=1)
        for _ in range(12):
            guess[:, 2] = laid_on(upper, guess, 0.0)[:, 2]
        normal = unit(laid_on(upper, guess, 0.01) - laid_on(upper, guess, 0.0))
        across = unit(np.cross(normal, np.gradient(guess, axis=0)))
        grid = cloth.piece(f"lace {number}", np.full((len(profile), columns), -1))
        # Its ends go into the holes.
        ends = 1 - 1.4 * eased((np.abs(2 * t - 1) - 0.72) / 0.28)
        for row, (side, high) in enumerate(profile):
            cloth.at[grid[row]] = guess + side * 0.5 * how["lace"] * across + ((high + up * (high > 0)) * ends)[:, None] * normal


def bow_on(cloth, m, upper, how):
    """The bow the laces are tied in, over the last pair of holes: two loops that fall aside and forward, and the knot between them. Laces that end in the air are a scribble from some steps off."""
    share = m.first + how["lacing"][0] + 0.012 + how.get("tied", 0.0)
    normal_of = lambda places: unit(laid_on(upper, places, 0.01) - laid_on(upper, places, 0.0))

    def put(name, along_, aside_, high):
        """A little dome laid on the instep by its places seen from above (shares forward in metres, metres aside) and how far each stands off it."""
        guess = ((m.heel + share * m.long) + along_)[..., None] * np.append(m.along, 0) + (m.middle + aside_)[..., None] * np.append(m.aside, 0) + np.array([0, 0, m.front + 0.01])
        flat = guess.reshape(-1, 3)
        for _ in range(12):
            flat[:, 2] = laid_on(upper, flat, 0.0)[:, 2]
        grid = cloth.piece(name, np.full(high.shape, -1))
        out = normal_of(flat)
        cloth.at[grid] = (flat + high.ravel()[:, None] * out).reshape(high.shape + (3,))
        one, two, three = cloth.at[grid[1, 1]], cloth.at[grid[1, 2]], cloth.at[grid[2, 1]]
        if np.cross(two - one, three - one) @ out.mean(axis=0) < 0:
            # One sees its outer side.
            cloth.at[grid] = cloth.at[grid][::-1].copy()

    t, across = np.array([0.0, 0.28, 0.62, 0.90, 1.0]), np.array([-1.0, -0.55, 0.0, 0.55, 1.0])
    wide = np.array([0.0022, 0.0052, 0.0072, 0.0050, 0.0010])
    for name, side in (("bow loop one", 1), ("bow loop two", -1)):
        out = 0.0030 + 0.0215 * t
        turn = across * side
        high = np.array([0.0002, 0.0046, 0.0026, 0.0046, 0.0002])[:, None] * np.ones(len(t)) + 0.0012
        high[:, -1], high[(0, -1), :] = 0.0006, 0.0006
        put(name, 0.45 * out[None] + turn[:, None] * wide[None], side * out[None] - 0.35 * side * turn[:, None] * wide[None], high)
    a, b = np.meshgrid(np.linspace(-1, 1, 4), np.linspace(-1, 1, 4), indexing="ij")
    put("bow knot", -0.0042 * a, -0.0040 * b, np.where((np.abs(a) < 0.9) & (np.abs(b) < 0.9), 0.0072, 0.0010))


def tongued(cloth, m, how):
    """The tongue of a sneaker: a padded flap that stands on the instep out of the opening, in front of the leg."""
    side, (high, wide) = np.linspace(-1, 1, 8), how["tongue"]
    # It stands in the opening, between the leg and the edge.
    far, off = m.ring.far(m.front, 0.0), how["gap"] - 0.0030
    top = high * (1 - 0.45 * np.abs(side) ** 3)
    rows = []
    for share, lift in ((-0.55, 0.0020), (0.20, 0.0060), (0.88, 0.0062), (1.0, 0.0042), (0.93, 0.0016), (0.50, 0.0006)):
        edge = 1 - 0.75 * eased((np.abs(side) - 0.70) / 0.30)
        rows.append(m.ring.at(m.front + share * top, side * wide / far, off + lift * edge))
    grid = cloth.piece("tongue", np.full((len(rows), len(side)), -1))
    cloth.at[grid] = np.stack(rows)


def trainer(look, how):
    """A sneaker: a thick rubber sole, an upper cut round the foot, a padded opening under the ankle, a tongue and laces that cross."""
    cloth, m = slipped_on(look, how)
    m.panels, m.laced, m.half = how["panels"], how["lacing"][1], max(how["holes"])
    m.laces = how["lacing"][0], *how["holes"]
    upper = SimpleNamespace(points=cloth.at.copy(), triangles=cloth.triangles("upper"))
    upper.normals = normals_of(upper.points, upper.triangles)
    laced(cloth, m, upper, how)
    if how.get("bow"):
        bow_on(cloth, m, upper, how)
    tongued(cloth, m, how)
    on_its_last(cloth, m, how)
    return cloth, m


def flat_shoe(look, how):
    """A ballet flat: a thin sole, an upper that covers the toes and the sides only, and a little bow where it opens."""
    cloth, m = slipped_on(look, how)
    upper = SimpleNamespace(points=cloth.at.copy(), triangles=cloth.triangles("upper"))
    upper.normals = normals_of(upper.points, upper.triangles)
    tip, ahead, off = m.collar[int(np.argmax(m.collar[:, :2] @ m.along))], np.append(m.along, 0), np.append(m.aside, 0)
    turn = np.linspace(2 * np.pi, 0, 13)
    # Two loops, narrow at the knot and wide at their ends, and the knot on them; each lies on the shoe.
    for name, side, long, wide, thick in (("loop one", -1, 0.0068, 0.0052, 0.0030), ("loop two", 1, 0.0068, 0.0052, 0.0030), ("knot", 0, 0.0026, 0.0030, 0.0046)):
        rows = []
        for size, up in ((0.92, 0.0), (1.0, 0.45), (0.80, 0.90), (0.40, 1.0), (0.0, 1.0)):
            narrow = 1 - 0.60 * eased(0.5 - 0.5 * side * np.cos(turn)) if side else 1
            flat = tip + 0.0050 * ahead + np.outer(side * (long + 0.0012) + size * long * np.cos(turn), off) + np.outer(size * wide * narrow * np.sin(turn), ahead)
            rows.append(laid_on(upper, flat, 0.0003 + up * thick))
            rows[-1][-1] = rows[-1][0]
            if not size:
                rows[-1][:] = rows[-1].mean(axis=0)
        ringed(cloth, name, rows)
    on_its_last(cloth, m, how)
    return cloth, m


def tiptoe(m, how):
    """How a left foot stands in a shoe with a high heel, as two rules of space. The first takes a place of the flat foot, or of a shoe cut round it, to where it is then: the sole bends where the
    toes do, from there back each part of it turns a little more, and under the heel back again by the share `steep`, until the end of the heel is `heel` lengths of the shoe over the floor: a foot in high
    heels is steepest in its arch, and the ankle stands so much the higher. The second takes a place under the heel back."""
    way, long = np.append(m.along, 0), m.long
    begins, soft = (how["bend"][0] + how["bend"][1] / 2) * long, how["bend"][1] * long
    far, seat = np.linspace(0, 1.6 * long, 641), begins - how["seat"] * long

    def bow(angle):
        turn = angle * (eased(far / soft) - how["steep"] * eased((far - soft) / (seat - soft)))
        gone = lambda rate: np.append(0, np.cumsum(rate[1:] + rate[:-1]) * far[1] / 2)
        return turn, gone(np.cos(turn)), gone(np.sin(turn))

    low, high = 0.0, 1.2
    for _ in range(40):
        angle = (low + high) / 2
        low, high = (angle, high) if np.interp(begins, far, bow(angle)[2]) < how["heel"] * long else (low, angle)
    turn, back, up = bow(angle)

    def moved(places, ahead, height):
        return places + (ahead - (places @ way - m.heel))[..., None] * way + (m.floor + height - places[..., 2])[..., None] * UP

    def stands(places):
        ahead, height = places @ way - m.heel, places[..., 2] - m.floor
        gone = begins - ahead
        # Only the pin of the heel is lower than the flat sole. It is one piece with the end of that, also where it comes to lie under the arch.
        held = np.where(height < -0.0015, np.maximum(gone, seat), gone)
        leans, more = np.interp(held, far, turn), gone - held
        return moved(places, np.where(gone > 0, begins - np.interp(held, far, back) - more * np.cos(leans), ahead) + height * np.sin(leans),
                     np.interp(held, far, up) + more * np.sin(leans) + height * np.cos(leans))

    def lies(places):
        ahead, height = places @ way - m.heel - begins + np.interp(seat, far, back), places[..., 2] - m.floor - np.interp(seat, far, up)
        leans = np.interp(seat, far, turn)
        return moved(places, begins - seat + ahead * np.cos(leans) - height * np.sin(leans), ahead * np.sin(leans) + height * np.cos(leans))

    return stands, lies


def heeled(cloth, m, how, lies, tip=0.0060):
    """The heel of a pump: where it is fixed as wide as the end of the sole, soon thin below that, and down to a small tip on the floor. It is cut where it stands and goes with the shoe from there."""
    share = share_of(m, m.line)
    one, two = int(np.argmin(share < how["seat"])), len(share) - int(np.argmin(share[::-1] < how["seat"]))
    ring = even_steps(np.concatenate([m.line[:one], m.line[two:]]), 17)
    ring = ring.mean(axis=0) + 0.970 * (ring - ring.mean(axis=0)) + (0, 0, m.floor + 0.40 * m.high)
    seat = m.stands(ring)
    way, centre = np.append(m.along, 0), seat[:-1].mean(axis=0)
    off, behind = seat - centre, ((seat - centre) @ way).min()
    small = tip * unit(off * (1, 1, 0))
    rows = []
    for gone in (1.0, 1.0, 0.80, 0.60, 0.42, 0.26, 0.12, 0.0):
        wide = (1 - gone) ** 2.4
        # Its line behind goes on from that of the shoe in one bow: forward under the foot at first, and straight down from there.
        place = centre + wide * off + (1 - wide) * small + (behind + 0.046 * m.long * (1 - (1 - gone) ** 2.2) - (wide * behind - (1 - wide) * tip)) * way
        place[:, 2] = m.floor + (1 - gone) * (seat[:, 2] - m.floor)
        rows.append(place)
    rows[0][:] = rows[0][:-1].mean(axis=0)
    ringed(cloth, "heel", [lies(row) for row in rows])


def pump(look, how):
    """A shoe with a high heel. It is cut round the flat foot, as every shoe; whoever wears it goes up on it at the end (`stood_up`)."""
    cloth, m = slipped_on(look, how)
    m.stands, lies = tiptoe(m, how)
    ankle = look.joints["LeftFoot"]
    # The leg stays over its place: the ankle goes straight up, and the foot back under it.
    m.up = m.stands(ankle)[2] - ankle[2]
    m.back = (ankle - m.stands(ankle)) * (1, 1, 0)
    heeled(cloth, m, how, lies)
    on_its_last(cloth, m, how)
    return cloth, m


def stood_up(m, places, share):
    """How far each place (n x 3) goes when who wears the shoes `m` stands up in them: with its `share` of the foot (0..1) as the foot does, and else straight up with the body."""
    side = np.where(places[:, :1] < 0, -1.0, 1.0) * (1, 0, 0) + (0, 1, 1)
    foot = m.stands(places * side) + m.back - places * side
    return (share[:, None] * foot + (1 - share[:, None]) * m.up * UP) * side


def toes_in(shoe, points, under=0.0030):
    """How far points of the skin go in that stand through the front of a thin shoe, left or right: straight under its wall. In a closed shoe a toe goes in along its own normals, and what is on the
    side of one may so come out of the shoe beside it. In its opening the foot rises from under the edge and not over it; and what is pressed down does not come out below."""
    at, triangles, m = shoe.cloth.at, shoe.cloth.triangles("upper"), shoe.cut
    front = share_of(m, at) > 0.5
    wall = SimpleNamespace(points=at, triangles=triangles[front[triangles].all(axis=1)])
    normals, used, step, sole = normals_of(at, wall.triangles), at[np.unique(wall.triangles)], np.zeros(points.shape), m.floor + 0.6 * m.high
    for side in (1.0, -1.0):
        mine = points * (side, 1, 1)
        close = np.flatnonzero(((mine > used.min(axis=0) - 0.012) & (mine < used.max(axis=0) + (0.012, 0.012, 0.012))).all(axis=1) & (share_of(m, mine) > 0.54))
        # A little toe stands out of so narrow a shoe by more than a finger is thick, also right at the edge of its opening.
        inside = over_opening(m, mine[close]) if len(close) else np.zeros(0, bool)
        open_, close = close[inside], close[~inside]
        for _ in range(3 if len(close) else 0):
            triangle, shares, place = near(mine[close], wall)
            out = unit((shares[:, :, None] * normals[wall.triangles[triangle]]).sum(axis=1))
            mine[close] -= np.clip(dot(mine[close] - place, out) + under, 0, 0.018)[:, None] * out
        if len(close):
            # Away from the edge nobody sees them. Between two of its threads the wall lies lower than on them, most of all in the corners of the opening: there they lie flat.
            flat = eased(from_opening(m, mine[close][:, None])[:, 0] / 0.008) * eased((share_of(m, mine[close]) - 0.54) / 0.08)
            mine[close, 2] -= 0.4 * flat * np.maximum(mine[close, 2] - sole, 0)
            mine[close] -= (0.12 * flat * (mine[close][:, :2] @ m.aside - m.middle))[:, None] * np.append(m.aside, 0)
        if len(open_):
            edge = on_opening(m, mine[open_])
            mine[open_, 2] = np.minimum(mine[open_, 2], edge[:, 2] - under / 2 + 1.4 * np.linalg.norm((mine[open_] - edge)[:, :2], axis=1))
        low = (points[:, 0] * side > 0) & (mine[:, 2] < sole) & (share_of(m, mine) > 0.5)
        mine[low, 2] = sole
        gone = np.concatenate([close, open_, np.flatnonzero(low)])
        step[gone] = (mine[gone] - points[gone] * (side, 1, 1)) * (side, 1, 1)
    return step


def raised(scene, shoe):
    """The last thing the clothes step does with somebody in high heels or on a thick sole: the whole body, and all that is on it, goes up as far as they lift the ankles, and the feet stand on them, skin,
    shoes and joints alike. The bones keep the heading they rest with, so in every clip the feet stand as they did, on the ball and the heel."""
    m = shoe.cut
    if not hasattr(m, "stands"):
        return
    joints = scene.joints()
    for obj in scene.meshes:
        points = scene.points(obj)
        worn = obj.name.startswith("Footwear")
        share = np.ones(len(points)) if worn else np.clip(scene.share(obj, "LeftFoot") + scene.share(obj, "RightFoot"), 0, 1)
        within = np.zeros(points.shape) if worn or not getattr(m, "on_toes", False) else toes_in(shoe, points) * (share > 0.5)[:, None]
        scene.move(obj, within + stood_up(m, points + within, share))
    # What hangs on the bone without a parent goes with it; the toes have gone their own way.
    ends = {bone.name: 0.0 for bone in scene.rig.data.bones if bone.parent is None} | {"LeftToeBase": 1.0, "RightToeBase": 1.0}
    places, share = np.array([joints[name] for name in ends]), np.array(list(ends.values()))
    scene.move_joints(dict(zip(ends, places + stood_up(m, places, share))))
    scene.say(f"in these shoes the body stands {1000 * m.up:.0f} mm higher")


def sock_on(skin, foot, knee, start, how):
    """The rounds of a sock on a bare left leg, from inside the shoe up to a share (`sock`) of the way from the ankle (`foot`) to the knee: it lies on the skin all the way, also over the tendon
    behind, and its edge is turned in, or one would look into a tube. `start`: the height it begins at, or the edge of the shoe (places all round), if that is higher before the leg than beside it: then it
    begins a centimetre under the edge everywhere."""
    top = foot[2] + how["sock"] * (knee[2] - foot[2])
    # `knit`: how many rounds it has, and which of the angles.
    count, step = how.get("knit", (9, 3))
    count = max(count, int(np.ceil(26 * how["sock"])))
    origin, axes, turn = np.array([foot[0], foot[1], 0.0]), axes_of(UP), np.append(ANGLES[::step], ANGLES[0])
    ways = np.stack([np.sin(turn), np.cos(turn), 0 * turn], axis=1) @ axes
    of_ = lambda heights: softened(filled(rounds(skin, origin, axes, heights)), 3.0, even=False)[:, np.append(np.arange(0, len(ANGLES), step), 0)]
    # In the shoe it goes in under the wall, which is as near to the skin.
    if np.ndim(start):
        round_ = np.arctan2(*((start - origin) @ axes[:2].T).T)
        order = np.argsort(round_)
        begins = np.interp(turn, round_[order], start[order, 2], period=2 * np.pi) - 0.010
        up = np.concatenate([[0 * begins], begins * 0 + 0.007 + np.linspace(0, 1, count - 1)[:, None] * (top - 0.007 - begins)]) + begins
        fine = np.linspace(up.min(), top, 4 * count)
        radius, deep = np.stack([np.interp(up[:, k], fine, line) for k, line in enumerate(of_(fine).T)], axis=1), np.arange(count)[:, None] == 0
    else:
        up = np.linspace(start, top, count)[:, None] + 0 * turn
        radius, deep = of_(up[:, 0]), 1 - eased((up - start - 0.004) / 0.008)
    out = cleared(skin, (radius + 0.0028)[:, :, None] * ways + origin + up[:, :, None] * UP, 0.0028) - 0.0060 * deep[:, :, None] * ways
    return np.concatenate([out, out[-1:] - 0.0045 * ways - 0.0010 * UP])


def plimsoll(look, how):
    """A plain light sneaker, for a foot that is hidden in the old shoe: a rubber sole, an upper that goes from its edge up to the ankle as one sheet, a lip, a sock into the trouser leg, laces."""
    foot_at, toe = look.joints["LeftFoot"], look.joints["LeftToeBase"]
    shoes = look.shoes
    floor, along = shoes.points[:, 2].min(), unit((toe - foot_at)[:2])
    aside = np.array([-along[1], along[0]])
    # The points of the old shoe are few at the toe: it is its faces that tell where it ends.
    spread_ = samples(shoes, 6)
    spread_ = spread_[(spread_[:, 0] > 0) & (spread_[:, 2] < floor + 0.045)]
    line = blunt(outlined(spread_, along, how["margin"], 240), along, how["columns"])
    flat = line[:, :2] @ along
    heel, long = flat.min(), np.ptp(flat)
    cloth, high = Cloth(), how["sole"]
    out = soled(cloth, line, aside, floor, high, how, 0.0022)
    # The opening round the ankle, as near to it as a padded collar: trousers that narrow to the hem go over it.
    centre, (far, off) = ankle(look, floor, along, aside)
    turn = np.arctan2((line - centre)[:, :2] @ aside, (line - centre)[:, :2] @ along)
    oval = lambda more: np.concatenate([((far + more) * np.cos(turn))[:, None] * along + ((off + more) * np.sin(turn))[:, None] * aside, np.zeros((len(turn), 1))], axis=1)
    collar = centre + oval(0.0085)
    collar[-1] = collar[0]
    ahead = np.maximum(np.cos(turn), 0)
    collar[:, 2] = floor + 0.086 + 0.012 * ahead ** 2 + 0.006 * np.maximum(-np.cos(turn), 0) ** 3
    foot = line - 0.0022 * out + (0, 0, floor + high - 0.0030)
    # Under a short leg there is a whole foot in the shoe, and its heel and the bones of the ankle may be wider than the old shoe was. The opening goes out with the wall, the sock does not.
    # Under a long leg the skin ends over the foot or a little below, and lifts nothing.
    rows = np.array(risen(foot, collar, ahead, how["toe"], how["rows"]))
    left = SimpleNamespace(points=look.skin.points, normals=look.skin.normals, triangles=look.skin.triangles[(look.skin.points[look.skin.triangles][:, :, 0] > 0).all(axis=1)])
    bare = len(left.triangles) > 0 and left.points[left.triangles][:, :, 2].min() < floor + high
    if bare:
        rows = cleared(left, rows, how["gap"], first=1)
    wider = rows[-1] - collar
    inward = lambda more, height, share=0.0: centre + oval(0.0085 - more) + collar[:, 2:] * (0, 0, 1) + (0, 0, height) + share * wider
    upper = ringed(cloth, "upper", rows)
    ringed(cloth, "lip", [rows[-1], inward(0.0014, 0.0028, 0.9), inward(0.0036, 0.0022, 0.5), inward(0.0048, -0.0060)], upper[-1])
    ringed(cloth, "sock", sock_on(left, foot_at, look.joints["LeftLeg"], collar[:, 2].min() - 0.010, how) if bare else [inward(0.0046, -0.010), inward(0.0062, 0.030), inward(0.0050, 0.070)])
    upper = SimpleNamespace(points=cloth.at.copy(), triangles=cloth.triangles("upper"))
    upper.normals = normals_of(upper.points, upper.triangles)
    middle = (line[:-1, :2] @ aside).mean()
    for number, share in enumerate((0.555, 0.615, 0.675, 0.735)):
        across = np.linspace(-1, 1, 7) * (0.0175 - 0.0012 * number)
        guess = np.concatenate([(heel + share * long + 0.0035 * np.cos(across * 90))[:, None] * along + (middle + across)[:, None] * aside, np.full((7, 1), floor + 0.12)], axis=1)
        for _ in range(12):
            place = laid_on(upper, guess, 0.0)
            guess = np.concatenate([guess[:, :2], place[:, 2:]], axis=1)
        normal = unit(laid_on(upper, guess, 0.01) - laid_on(upper, guess, 0.0))
        ways = np.append(along, 0) - (normal @ np.append(along, 0))[:, None] * normal
        profile = [(-1.0, -0.0010), (-0.95, 0.0016), (-0.40, 0.0032), (0.40, 0.0032), (0.95, 0.0016), (1.0, -0.0010)]
        grid = cloth.piece(f"lace {number}", np.full((len(profile), 7), -1))
        ends = 1 - 0.9 * eased((np.abs(np.linspace(-1, 1, 7)) - 0.80) / 0.2)
        for row, (side, up) in enumerate(profile):
            cloth.at[grid[row]] = guess + side * 0.0036 * ways + (up * ends)[:, None] * normal
    m = SimpleNamespace(line=line, along=along, aside=aside, heel=heel, long=long, floor=floor, high=high, middle=middle, bare=bare)
    on_its_last(cloth, m, how)
    return cloth, m


# ---- paint

# What an edge or a gleam goes towards. (By a share that no colour changes: the paint is a sum of its colours, see `taken_apart`.)
PALE = np.float32((0.92, 0.94, 0.98))


def paler(colour, much):
    """A part of a shoe in the same colour but nearer to the light: what tells a cap, a tongue or a welt from the leather beside it, on black most of all."""
    return mixed(colour, PALE, np.float32(much))


def overlaid(sheet, part, where, here, colour, along, px, thread=None, high=0.0011):
    """A piece of leather or cloth sewn on where `where` is negative (metres to its edge): its colour, a step up as high as it is thick, the cut edge, that is a little darker than its face, the shade that it throws
    on what lies under it, and beside the edge a row of stitches (`along`: how far along it a place is, about) in the colour `thread`. Drawn as a line alone it was no piece."""
    # (Told by the place aside or along alone it grows hardly at all where the wall is steep that way: as far as it is on the shoe itself, by how fast it grows there.)
    grows = np.hypot(*np.gradient(where)) / part.px
    far = np.where(here, where / np.clip(grows, 0.12, 1.0), 1.0)
    own = mixed(sheet.colour[part.box], colour, cover(far, px))
    own = own * (1 - 0.42 * np.where(far > 0, np.exp(-np.maximum(far, 0) / 0.0019), 0.0) - 0.20 * cover(np.abs(far + 0.0005) - 0.0005, px))[..., None].astype(np.float32)
    row = cover(np.abs(far + 0.0030) - 0.00055, px) * cover(np.abs((along % 0.0040) - 0.0020) - 0.0014, px)
    sheet.colour[part.box] = mixed(own, 0.62 * colour if thread is None else thread, 0.75 * row)
    sheet.bump[part.box] += (high * cover(far, 2.0 * px) - 0.0004 * ridge(np.abs(far + 0.0030), 0.0016)).astype(np.float32)


def eyelets(sheet, m, part, a, b, here, px, metal, count, laces, aside=0.0022):
    """The holes the laces go through, each with a ring of metal round it."""
    for number in range(count):
        gone = number / max(count - 1, 1)
        eye = np.hypot((a - m.first - laces[0] - (m.laced - laces[0]) * gone) * m.long, np.abs(b) - laces[1] - (laces[2] - laces[1]) * gone - aside)
        eye = np.where(here, eye, 1.0)
        sheet.colour[part.box] = mixed(sheet.colour[part.box], metal, cover(eye - 0.0032, px))
        sheet.colour[part.box] = mixed(sheet.colour[part.box], np.float32((0.05, 0.05, 0.05)), cover(eye - 0.0017, px))
        sheet.bump[part.box] += (0.0009 * ridge(np.abs(eye - 0.0026), 0.0012)).astype(np.float32)


def glossed(sheet, m, part, a, b, h, here, much=0.5, side=True):
    """The gleam of polished leather, painted: a soft spot on the toes and a thin line along each side, where a shoe turns from up to aside. A shine of the material itself makes all of a black shoe grey (see `KINDS`),
    and without either it is a flat dark patch. By the share of the length `a`, the place aside `b` and the height `h` (metres)."""
    spot = np.exp(-(((a - 0.905) * m.long / 0.0200) ** 2 + ((b - 0.008) / 0.0210) ** 2))
    if side:
        line = np.abs(h - m.high - (0.108 + 0.10 * eased((0.62 - a) / 0.35)) * m.long)
        spot = np.maximum(spot, 0.62 * np.exp(-(line / 0.0060) ** 2) * eased((a - 0.16) / 0.12) * eased((0.70 - a) / 0.14) * (np.abs(b) > 0.012))
    own = sheet.colour[part.box]
    sheet.colour[part.box] = mixed(own, PALE, (0.44 * much * np.where(here, spot, 0)).astype(np.float32))


def paint_sandal(sheet, cloth, m, places, there, tint):
    """The sole and the straps in one colour, the top of the sole darker, and a thread along the edges of the straps."""
    part, height = sheet.part("sole"), places[..., 2] - m.floor
    inside = np.where(there & (height > m.high - 0.0011), 1.0, 0.0)[part.box]
    sheet.colour[part.box] = mixed(sheet.colour[part.box], tint("insole"), inside)
    for name in ("strap one", "strap two"):
        part, uv = sheet.part(name), cloth.pieces[name].uv
        for row in (2, 5):
            away = np.abs(part.v - uv[row, 0, 1] - (0.0012 if row == 2 else -0.0012))
            stitched(sheet, part, away, part.u, 0.0, tint("stitch"), 0.0036, 0.0016, 0.0009)


def from_edge(m, places):
    """How far inside the outline of the sole places lie, seen from above (metres)."""
    start, way, out = m.line[:-1, :2], np.diff(m.line[:, :2], axis=0), np.empty(places.shape[:-1])
    long = np.maximum(dot(way, way), 1e-12)
    for row in range(len(places)):
        gone = places[row][:, None, :2] - start[None]
        share = np.clip((gone * way).sum(axis=-1) / long, 0, 1)
        out[row] = np.sqrt(((gone - share[..., None] * way) ** 2).sum(axis=-1).min(axis=1))
    return out


def paint_slide(sheet, cloth, m, places, there, tint, px=0.0010):
    """The strap and the rim of the sole in one colour, a dark footbed set into the rim, a dark tread, a groove along both edges of the strap."""
    part, height = sheet.part("sole"), places[..., 2] - m.floor
    h, here = height[part.box], there[part.box]
    colour = mixed(np.broadcast_to(tint("strap"), part.u.shape + (3,)), tint("shoe"), cover(h - 0.26 * m.high, px))
    deep = np.where(here & (h > m.high - 0.0014), from_edge(m, places[part.box]), 0.0)
    sheet.colour[part.box] = mixed(colour, tint("insole"), cover(0.0052 - deep, px))
    # The rim stands up round it, a step paler; in the bed the foot has a line round it and small ribs to stand on.
    sheet.colour[part.box] = mixed(sheet.colour[part.box], paler(tint("shoe"), 0.18), np.where(deep > 0, cover(np.abs(deep - 0.0030) - 0.0016, px), 0))
    bed = np.where(deep > 0.0085, 1.0, 0.0)
    sheet.colour[part.box] = mixed(sheet.colour[part.box], paler(tint("insole"), 0.16), np.where(deep > 0, 0.9 * cover(np.abs(deep - 0.0085) - 0.0007, px), 0))
    ribs = 0.5 + 0.5 * np.cos(2 * np.pi * share_of(m, places[part.box]) * m.long / 0.0062)
    sheet.bump[part.box] += (0.0006 * bed * ribs).astype(np.float32)
    sheet.colour[part.box] = mixed(sheet.colour[part.box], 0.74 * tint("insole"), 0.55 * bed * ribs ** 3)
    sheet.bump[part.box] += np.where(here, -0.0016 * cover(0.0052 - deep, 2 * px) - 0.0009 * ridge(np.abs(h - 0.27 * m.high), 0.0020) * (deep == 0), 0).astype(np.float32)
    # Round the side a paler layer lies between the one that treads and the one one stands on.
    sheet.colour[part.box] = mixed(sheet.colour[part.box], tint("insole"), np.where(deep > 0, 0, cover(np.abs(h - 0.52 * m.high) - 0.10 * m.high, px)))
    part, uv = sheet.part("strap"), cloth.pieces["strap"].uv
    sheet.colour[part.box] = tint("strap")
    for row, way in ((2, 1), (-3, -1)):
        away = np.abs(part.v - uv[row, 0, 1] - way * 0.0040)
        sheet.bump[part.box] += (-0.0011 * ridge(away, 0.0022)).astype(np.float32)
        # Its edge is bound: paler up to the groove.
        sheet.colour[part.box] = mixed(sheet.colour[part.box], paler(tint("strap"), 0.16), cover(np.abs(part.v - uv[row, 0, 1] - way * 0.0008) - 0.0030, px))
        # And sewn, with a thread one sees.
        stitched(sheet, part, np.abs(part.v - uv[row, 0, 1] - way * 0.0062), part.u, 0.0, paler(tint("strap"), 0.55), 0.0052, 0.0030, 0.0011)
    if not m.wrap:
        part, uv = sheet.part("band"), cloth.pieces["band"].uv
        sheet.colour[part.box] = 0.66 * tint("strap")
        for row, way in ((1, 1), (-2, -1)):
            stitched(sheet, part, np.abs(part.v - uv[row, 0, 1] - way * 0.0030), part.u, 0.0, paler(tint("strap"), 0.55), 0.0052, 0.0030, 0.0011)
    if m.wrap:
        # Where one strap ends on the other: from the back edge at the inner side to the front one at the outer side.
        way = np.linspace(0, 1, 40)
        row, column = 2 + (len(uv) - 5) * (1 - eased(way)), (0.16 + 0.66 * way) * (uv.shape[1] - 1)
        line = np.stack([np.interp(column, np.arange(uv.shape[1]), uv[len(uv) // 2, :, 0]), np.interp(row, np.arange(len(uv)), uv[:, uv.shape[1] // 2, 1])], axis=1)
        far = far_from(line, part, 0.012)[0]
        far = np.where(np.isfinite(far), far, 1.0)
        under = part.v < np.interp(part.u, line[:, 0], line[:, 1])
        sheet.bump[part.box] += (0.0011 * np.where(under, 0.0, eased(1 - far / 0.010)) - 0.0006 * ridge(far, 0.0016)).astype(np.float32)
        sheet.colour[part.box] = mixed(sheet.colour[part.box], 0.62 * tint("strap"), np.where(under, 0.55 * eased(1 - far / 0.0035), 0.55 * cover(far - 0.0004, px)))


def paint_flipflop(sheet, cloth, m, places, there, tint, px=0.0010):
    """The sole in one colour, lighter or darker where the foot stands, with a groove round its side and one inside its edge; the straps with a groove along both sides."""
    part, height = sheet.part("sole"), places[..., 2] - m.floor
    h, on_top = height[sheet.part("sole").box], np.where(there & (height > m.high - 0.0011), 1.0, 0.0)[part.box]
    sheet.colour[part.box] = mixed(sheet.colour[part.box], tint("insole"), on_top)
    around = np.abs(h - 0.52 * m.high)
    sheet.bump[part.box] += np.where((on_top < 0.5) & there[part.box], -0.0011 * ridge(around, 0.0022), 0).astype(np.float32)
    sheet.colour[part.box] = mixed(sheet.colour[part.box], 0.72 * tint("shoe"), 0.75 * (on_top < 0.5) * cover(around - 0.0006, px))
    for name in ("strap one", "strap two", "post"):
        sheet.colour[sheet.part(name).box] = tint("strap")
    for name in ("strap one", "strap two"):
        part, uv = sheet.part(name), cloth.pieces[name].uv
        for row in (3, 4):
            sheet.bump[part.box] += (-0.0007 * ridge(np.abs(part.v - uv[row, 0, 1]), 0.0014)).astype(np.float32)


def share_of(m, places):
    """How far along a shoe places lie: 0 the end of the heel, 1 the tip."""
    return (places[..., :2] @ m.along - m.heel) / m.long


def from_opening(m, places):
    """How far places lie from the opening of a low shoe (metres)."""
    start, way, out = m.collar[:-1], np.diff(m.collar, axis=0), np.empty(places.shape[:-1])
    long = np.maximum(dot(way, way), 1e-12)
    for row in range(len(places)):
        gone = places[row][:, None] - start[None]
        share = np.clip((gone * way).sum(axis=-1) / long, 0, 1)
        out[row] = np.sqrt(((gone - share[..., None] * way) ** 2).sum(axis=-1).min(axis=1))
    return out


def on_opening(m, places):
    """The place on the edge of the opening of a low shoe that is nearest to each of `places` (n x 3), as one looks down on it."""
    start, way = m.collar[:-1], np.diff(m.collar, axis=0)
    flat = way[:, :2]
    share = np.clip(((places[:, None, :2] - start[None, :, :2]) * flat).sum(axis=2) / np.maximum((flat ** 2).sum(axis=1), 1e-12), 0, 1)
    there = start[None] + share[..., None] * way
    return there[np.arange(len(places)), ((places[:, None, :2] - there[..., :2]) ** 2).sum(axis=2).argmin(axis=1)]


def over_opening(m, places):
    """Which places (n x 3) lie over or under the opening of a low shoe, as one looks down on it."""
    one, two, x, y = m.collar[:-1], m.collar[1:], places[:, :1], places[:, 1:2]
    rises = two[:, 1] - one[:, 1]
    crosses = (one[:, 1] > y) != (two[:, 1] > y)
    return (crosses & (x < one[:, 0] + (y - one[:, 1]) * (two[:, 0] - one[:, 0]) / np.where(rises == 0, 1, rises))).sum(axis=1) % 2 == 1


def paint_slipon(sheet, cloth, m, places, there, tint, px=0.0010):
    """The sole with a line round it. A slip-on (`gore` in its colours) has an elastic at both sides, ribbed, that comes down from the opening; a loafer an apron in a seam. Both have a
    seam round the opening."""
    share, off, height = (places[..., :2] @ m.along - m.heel) / m.long, places[..., :2] @ m.aside - m.middle, places[..., 2] - m.floor
    part, seam = sheet.part("sole"), 0.74 * tint("shoe")
    h = height[part.box]
    colour = mixed(np.broadcast_to(tint("rubber"), part.u.shape + (3,)), tint("sole"), cover(h - 0.24 * m.high, px))
    line = np.abs(h - 0.66 * m.high)
    sheet.colour[part.box] = mixed(colour, tint("sole"), 0.9 * cover(line - 0.0007, px))
    part = sheet.part("upper")
    a, b, h, here = share[part.box], off[part.box], height[part.box], there[part.box]
    around, colour, wedge = from_opening(m, places[part.box]), sheet.colour[part.box], np.ones(a.shape)
    if m.apron:
        # The apron: an arch over the toes, back to the opening at both sides. It runs along the threads of the upper, for a rule by the place aside breaks where the side is steep.
        grid, uv = cloth.pieces["upper"].grid, cloth.pieces["upper"].uv
        columns = np.flatnonzero(share_of(m, m.flat[grid[3]]) > m.first - 0.09)
        front = np.abs(np.linspace(-1, 1, len(columns)))
        low = 0.53 * (len(grid) - 1)
        rows = low + (len(grid) - 1 - low) * eased((front - 0.55) / 0.45) ** 1.4
        line = np.stack([uv[0, columns, 0], np.interp(rows, np.arange(len(grid)), uv[:, 0, 1])], axis=1)
        far = np.where(here, np.minimum(far_from(bent(line, 6), part, 0.006)[0], 1.0), 1.0)
        above = part.v > np.interp(part.u, line[:, 0], line[:, 1])
        inner = np.where(here & (part.u > line[0, 0]) & (part.u < line[-1, 0]) & above, 1.0, 0.0)
        sheet.bump[part.box] += (0.0008 * inner * eased(far / 0.0016) - 0.0013 * ridge(far, 0.0026)).astype(np.float32)
        colour = mixed(colour, seam, 0.80 * cover(far - 0.0007, px))
    else:
        line_ = m.first - 0.115
        down = around / (0.125 * m.long)
        half = 0.050 * m.long * (1 - 0.45 * np.clip(down, 0, 1) ** 1.3)
        wedge = np.where(here & (np.abs(b) > 0.10 * m.long), np.maximum(np.abs(a - line_ - 0.05 * down) * m.long - half, (down - 1) * 0.125 * m.long), 1.0)
        ribs = 0.5 + 0.5 * np.cos(2 * np.pi * (a - line_ - 0.05 * down) * m.long / 0.0042)
        colour = mixed(colour, tint("gore") * (0.86 + 0.14 * ribs)[..., None], cover(wedge, px))
        sheet.bump[part.box] += np.where(here, 0.0004 * ribs * cover(wedge, 2 * px) - 0.0010 * ridge(np.abs(wedge), 0.0022), 0).astype(np.float32)
        colour = mixed(colour, seam, 0.8 * cover(np.abs(wedge - 0.0024) - 0.0005, px))
    line = np.where(here & (wedge > 0.0022), np.abs(around - 0.0055), 1.0)
    sheet.colour[part.box] = mixed(colour, seam, 0.7 * cover(line - 0.0005, px))
    sheet.bump[part.box] += (-0.0006 * ridge(line, 0.0018)).astype(np.float32)
    sheet.colour[sheet.part("lip").box] = tint("inside")
    if "sock" in cloth.pieces:
        sheet.colour[sheet.part("sock").box] = tint("sock")


def paint_boot(sheet, cloth, m, places, there, tint, px=0.0010):
    """Leather sewn out of several pieces: a cap over the toes, the piece at the heel, two strips with holes and a tongue between them that go up from the instep; a welt with its stitches on a sole with cleats and
    a heel, creases at the ankle, and a soft collar. Of one piece and one colour it was a boot of rubber."""
    share, height = share_of(m, places), places[..., 2] - m.floor
    shoe, sole = tint("shoe"), tint("sole")
    part = sheet.part("sole")
    h, a, here = height[part.box], share[part.box], there[part.box]
    colour = np.broadcast_to(sole, part.u.shape + (3,))
    cleat = np.abs((part.u % 0.0135) - 0.00675) - 0.0045
    low = here & (h < 0.40 * m.high)
    colour = mixed(colour, 0.50 * sole, np.where(low, 0.85 * cover(-cleat, px), 0))
    # (Before the heel the sole goes up: a gap in its own shade.)
    gap = np.maximum((m.breast + 0.010 - a) * m.long, h - (0.50 - 3.0 * np.maximum(a - m.breast - 0.050, 0)) * m.high)
    colour = mixed(colour, 0.25 * sole, np.where(here & (a < 0.52), cover(np.maximum(gap, (a - 0.50) * m.long), 1.5 * px), 0))
    # The welt, a strip that stands out between the two, with the stitches that hold the sole.
    colour = mixed(colour, paler(shoe, 0.16), np.where(here, cover(0.68 * m.high - h, px), 0))
    colour = mixed(colour, 0.35 * sole, 0.9 * cover(np.abs(h - 0.66 * m.high) - 0.0008, px))
    sheet.colour[part.box] = mixed(colour, paler(shoe, 0.38), 0.9 * cover(np.abs(h - 0.86 * m.high) - 0.0007, px) * cover(np.abs((part.u % 0.0056) - 0.0028) - 0.0017, px))
    sheet.bump[part.box] += (np.where(low, -0.0016 * cover(-cleat, 2 * px), 0) - np.where(here, 0.0016 * ridge(np.abs(h - 0.66 * m.high), 0.0022), 0)).astype(np.float32)
    thread = paler(shoe, 0.20)
    for name in ("upper", "sock"):
        part = sheet.part(name)
        a, h, here, at = share[part.box], height[part.box], there[part.box], places[part.box]
        b = at[..., :2] @ m.aside - m.middle
        ahead = (at[..., :2] - m.ankle) @ m.along
        beside_ = (at[..., :2] - m.ankle) @ m.aside
        if name == "upper":
            overlaid(sheet, part, (0.770 - 0.10 * (b / (0.18 * m.long)) ** 2 - a) * m.long, here, shoe, np.abs(b), px, thread=thread, high=0.0014)
            overlaid(sheet, part, np.where(a < 0.45, np.maximum((a - 0.235 + 0.12 * np.clip((h - m.high) / (0.25 * m.long), 0, 1)) * m.long, -1.0), 1.0), here, shoe, h + np.abs(b), px, thread=thread, high=0.0012)
        # The two strips with the holes: from beside the tongue out, round below; on them the leather is double.
        wide = np.interp(at[..., 2], m.eyes[:, 0], m.eyes[:, 1])
        below = np.maximum(m.eyes[0, 0] - 0.012 - at[..., 2], 0)
        strip = np.where(here & (ahead > 0), np.hypot(np.maximum(np.abs(beside_) - wide, 0), below) - 0.0085, 1.0)
        overlaid(sheet, part, strip, here, shoe, at[..., 2] + 0.5 * np.abs(beside_), px, thread=thread, high=0.0012)
        slit = np.where(here & (ahead > 0) & (at[..., 2] > m.eyes[0, 0] - 0.001), np.abs(beside_) - (wide - 0.0052), 1.0)
        sheet.colour[part.box] = mixed(sheet.colour[part.box], 0.66 * shoe, cover(slit, px))
        sheet.colour[part.box] = mixed(sheet.colour[part.box], 0.28 * shoe, 0.9 * cover(np.abs(slit + 0.0006) - 0.0008, px))
        sheet.bump[part.box] += (-0.0016 * cover(slit, 2 * px)).astype(np.float32)
        for up, half in m.eyes:
            eye = np.where(here & (ahead > 0), np.hypot(at[..., 2] - up, np.abs(beside_) - half - 0.0012), 1.0)
            sheet.colour[part.box] = mixed(sheet.colour[part.box], 0.62 * METAL, cover(eye - 0.0026, px))
            sheet.colour[part.box] = mixed(sheet.colour[part.box], np.float32((0.05, 0.05, 0.05)), cover(eye - 0.0014, px))
        # Leather that is worn: cloudy, with a fine grain, rubbed pale over the toes and darker towards the sole at the sides and behind.
        size = a.shape
        cloudy = 0.075 * mottled(size, 5, (26, 26)) + 0.030 * mottled(size, 6, (5, 5))
        rubbed = 0.13 * eased((a - 0.80) / 0.14) - 0.13 * np.exp(-np.maximum(h - m.high, 0) / 0.016) * (1 - eased((a - 0.80) / 0.10))
        sheet.colour[part.box] *= np.clip(1 + np.where(here, cloudy + rubbed, 0), 0.6, 1.3)[..., None].astype(np.float32)
        sheet.bump[part.box] += np.where(here, 0.00013 * mottled(size, 7, (1.6, 1.6)), 0).astype(np.float32)
        # Where the wall stands on the welt it is dark.
        sheet.colour[part.box] *= (1 - 0.50 * np.where(here, np.exp(-np.maximum(h - m.high, 0) / 0.0024), 0))[..., None].astype(np.float32)
    sheet.colour[sheet.part("lip").box] = 0.86 * shoe
    part, uv = sheet.part("sock"), cloth.pieces["sock"].uv
    up, here = part.v - uv[0, 0, 1], there[part.box]
    at = places[part.box]
    ahead, beside_ = (at[..., :2] - m.ankle) @ m.along, np.abs((at[..., :2] - m.ankle) @ m.aside)
    side = eased((beside_ - 0.016) / 0.012)
    for start, slope, much in ((0.012, 0.16, 0.70), (0.027, 0.05, 0.50), (0.040, 0.20, 0.32)):
        creased_at(sheet, part, np.where(here, up - start - slope * ahead, 1.0), much * side, shoe, 0.0036)
    rim = np.where(here, uv[-2, 0, 1] - part.v, 1.0)
    overlaid(sheet, part, np.where(ahead < 0.018, rim - 0.016, 1.0), here, 0.80 * shoe, part.u, px, thread=thread, high=0.0016)
    for name in cloth.pieces:
        if name.startswith("lace "):
            sheet.colour[sheet.part(name).box] = tint("lace")


def paint_wellington(sheet, cloth, m, places, there, tint, px=0.0010):
    """Rubber of one colour over a sole of a paler one with cleats and a heel; a strip glued round the foot over that, a cap over the toes, creases at the ankle, and the rim of the shaft."""
    share, height = (places[..., :2] @ m.along - m.heel) / m.long, places[..., 2] - m.floor
    dark = 0.72 * tint("shoe")
    part = sheet.part("sole")
    h, a, here = height[part.box], share[part.box], there[part.box]
    # Cleats all round the lower half of the sole, with a groove over them.
    colour = np.broadcast_to(tint("sole"), part.u.shape + (3,))
    cleat = 0.0028 - np.abs((part.u % 0.0135) - 0.00675)
    low = here & (h < 0.46 * m.high)
    colour = mixed(colour, 0.45 * tint("sole"), np.where(low, 0.85 * cover(-cleat, px), 0))
    colour = mixed(colour, 0.55 * tint("sole"), np.where(here, 0.8 * cover(np.abs(h - 0.52 * m.high) - 0.0007, px), 0))
    # (Between the heel and the ball the sole goes up: a gap in its own shade, upright behind and running out in front.)
    gap = np.maximum((m.breast + 0.012 - a) * m.long, h - (0.56 - 3.2 * np.maximum(a - m.breast - 0.050, 0)) * m.high)
    colour = mixed(colour, 0.24 * tint("sole"), np.where(here, cover(gap, 1.5 * px), 0))
    sheet.bump[part.box] += (np.where(low, -0.0016 * cover(-cleat, 2 * px), 0) - np.where(here, 0.0010 * ridge(np.abs(h - 0.52 * m.high), 0.0024), 0)).astype(np.float32)
    sheet.colour[part.box] = colour
    part = sheet.part("upper")
    a, h, here = share[part.box], height[part.box], there[part.box]
    b = places[part.box][..., :2] @ m.aside - m.middle
    overlaid(sheet, part, (0.775 - 0.10 * (b / (0.18 * m.long)) ** 2 - a) * m.long, here, 0.86 * tint("shoe"), part.u, px, thread=0.86 * tint("shoe"), high=0.0006)
    overlaid(sheet, part, h - m.high - 0.0125 - 0.0060 * eased((a - 0.80) / 0.16), here, dark, part.u, px, thread=dark, high=0.0010)
    sheet.colour[sheet.part("lip").box] = dark
    part, uv = sheet.part("sock"), cloth.pieces["sock"].uv
    up, a, here = part.v - uv[0, 0, 1], share[part.box], there[part.box]
    ahead = eased((a - 0.10) / 0.24)
    # (Two broad ones over the ankle. With one more across the instep, and as sharp as pleats, the sheen on the rubber was torn into spots.)
    for at, much in ((0.016, 0.80), (0.040, 0.50)):
        creased_at(sheet, part, np.where(here, up - at - 0.010 * (1 - ahead), 1.0), much * (0.25 + 0.75 * ahead), tint("shoe"))
    rim = np.where(here, uv[-6, 0, 1] - part.v, 1.0)
    sheet.colour[part.box] = mixed(sheet.colour[part.box], dark, cover(rim, px))
    sheet.colour[part.box] = mixed(sheet.colour[part.box], 0.50 * tint("shoe"), 0.7 * np.exp(-(np.maximum(rim, 0) / 0.0022) ** 2) * (rim > 0))


def creased_at(sheet, part, far, much, colour, wide=0.0058):
    """A crease in thick rubber along `far` = 0 (metres to it), `much` of it: a dark hollow between two rolls."""
    hollow = np.exp(-(far / wide) ** 2) * much
    rolls = np.exp(-((np.abs(far) - 2.1 * wide) / (1.1 * wide)) ** 2) * much
    sheet.bump[part.box] += (0.0016 * rolls - 0.0026 * hollow).astype(np.float32)
    own = mixed(sheet.colour[part.box], 0.45 * colour, (0.62 * hollow).astype(np.float32))
    sheet.colour[part.box] = mixed(own, PALE, (0.10 * rolls).astype(np.float32))


def paint_flat(sheet, cloth, m, places, there, tint, px=0.0010):
    """One colour over a darker sole, a band sewn round the opening, and the bow."""
    sheet.colour[sheet.part("sole").box] = tint("sole")
    part = sheet.part("upper")
    around = np.where(there[part.box], from_opening(m, places[part.box]), 1.0)
    sheet.bump[part.box] += (0.0007 * cover(around - 0.0030, 2 * px) - 0.0008 * ridge(np.abs(around - 0.0034), 0.0016)).astype(np.float32)
    sheet.colour[part.box] = mixed(sheet.colour[part.box], tint("bow"), cover(around - 0.0030, px))
    sheet.colour[sheet.part("lip").box] = tint("bow")
    for name in ("loop one", "loop two", "knot"):
        sheet.colour[sheet.part(name).box] = tint("bow")


def paint_pump(sheet, cloth, m, places, there, tint, px=0.0010):
    """One colour, sole leather where it treads, darker inside, and a fine seam round the opening."""
    part = sheet.part("sole")
    # (Seen from behind the whole sole of a high shoe is in sight: as dark as the shoe it was one hole with the heel.)
    sheet.colour[part.box] = mixed(sheet.colour[part.box], mixed(1.05 * LEATHER, tint("sole"), np.float32(0.15)), cover(places[part.box][..., 2] - m.floor - 0.45 * m.high, px))
    # In it a line pressed round along its edge, and the piece under the heel sewn on across.
    at = places[part.box]
    below = there[part.box] & (at[..., 2] - m.floor < 0.45 * m.high)
    line = np.where(below, np.abs(from_edge(m, at) - 0.0060), 1.0)
    line = np.minimum(line, np.where(below & (from_edge(m, at) > 0.006), np.abs(share_of(m, at) - 0.40) * m.long, 1.0))
    sheet.colour[part.box] = mixed(sheet.colour[part.box], 0.45 * LEATHER, 0.8 * cover(line - 0.0008, px))
    sheet.bump[part.box] -= (0.0007 * ridge(line, 0.0018)).astype(np.float32)
    part = sheet.part("upper")
    around = np.where(there[part.box], from_opening(m, places[part.box]), 1.0)
    sheet.bump[part.box] += (0.0006 * cover(around - 0.0030, 2 * px) - 0.0009 * ridge(np.abs(around - 0.0036), 0.0018)).astype(np.float32)
    # The edge is turned in and sewn: a line a little darker than the shoe. (Bound with a paler strip it had an outline drawn round the whole foot.)
    sheet.colour[part.box] = mixed(sheet.colour[part.box], 0.72 * tint("shoe"), 0.7 * ridge(np.abs(around - 0.0038), 0.0014))
    at = places[part.box]
    # From in front one looks along the shoe and sees no point, only the ball of the foot, as wide as that is: in the shade of its sides the toe reads as the almond it is from above.
    tip = m.line[int(np.argmax(m.line[:, :2] @ m.along)), :2] @ m.aside - m.middle
    ahead = np.clip((share_of(m, at) - m.first) / (1 - m.first), 0, 1)
    beside = np.abs(at[..., :2] @ m.aside - m.middle - tip * ahead) - 0.020 * (1 - ahead) ** 0.6
    dim = np.where(there[part.box], eased(beside / 0.020) * eased((share_of(m, at) - m.first + 0.12) / 0.12), 0)
    sheet.colour[part.box] = mixed(sheet.colour[part.box], 0.45 * tint("shoe"), (0.65 * dim).astype(np.float32))
    # A cap over the tip, of the same leather and sewn on, that comes to a soft point over the toes, and a seam down each side where the front of the shoe ends: without a seam it was cast in one piece.
    a, b, h = share_of(m, at), at[..., :2] @ m.aside - m.middle, at[..., 2] - m.floor
    here = there[part.box]
    overlaid(sheet, part, (0.905 + 0.55 * np.abs(b - 0.6 * tip) - a) * m.long, here, 0.80 * tint("shoe"), np.abs(b), px)
    overlaid(sheet, part, np.where(a < 0.62, (a - 0.47) * m.long + 0.30 * (h - m.high), 1.0), here, tint("shoe"), h, px, high=0.0008)
    overlaid(sheet, part, around - 0.0042, here, 0.82 * tint("shoe"), a * m.long + np.abs(b), px, high=0.0008)
    glossed(sheet, m, part, share_of(m, at) - 0.035, at[..., :2] @ m.aside - m.middle, at[..., 2] - m.floor, there[part.box], 0.9, side=False)
    # The edge is as thick as folded leather is: its rim in the colour of the shoe, and only what lies in it is dark.
    part, uv = sheet.part("lip"), cloth.pieces["lip"].uv
    sheet.colour[part.box] = mixed(np.broadcast_to(mixed(tint("inside"), LEATHER, np.float32(0.16)), part.u.shape + (3,)), 0.82 * tint("shoe"), cover((part.v - uv[0, 0, 1]) * np.sign(uv[-1, 0, 1] - uv[0, 0, 1]) - 0.0030, px))
    part = sheet.part("heel")
    sheet.colour[part.box] = mixed(sheet.colour[part.box], 0.6 * tint("sole"), cover(part.v - cloth.pieces["heel"].uv[1, 0, 1] - 0.0045, px))


# Sole leather, as one sees it under and round the heel of a good shoe.
LEATHER = np.float32((0.60, 0.42, 0.28))
# The metal of its eyelets.
METAL = np.float32((0.74, 0.73, 0.70))
# The light net a sneaker of several pieces shows between them: the outfits do not name it.
NET = (180, 172, 158)
# How far the laces of a shoe have to be from its own colour (of three parts, 0..1 each) for one to see them from some steps off.
APART = 0.30
# And of a sock nobody told the colour of.
SOCK = (244, 242, 236)


def paint_laced(sheet, cloth, m, places, there, tint, px=0.0010):
    """A shoe for a suit: a welt over the sole a little lighter than its tread, the cap and the piece with the holes sewn on with a double seam, the slit under the laces."""
    share, off, height = share_of(m, places), places[..., :2] @ m.aside - m.middle, places[..., 2] - m.floor
    part, shoe = sheet.part("sole"), tint("shoe")
    h, a = height[part.box], share[part.box]
    # Under the foot leather, a good deal paler than what one sees of it from the side; the block of the heel is layers of it on a piece of rubber, and one tells it from the sole by its colour.
    side, leather = mixed(tint("rubber"), LEATHER, np.float32(0.07)), mixed(tint("sole"), LEATHER, np.float32(0.20))
    colour = mixed(np.broadcast_to(side, part.u.shape + (3,)), tint("sole"), cover(h - 0.10 * m.high, px))
    block, low = np.where(there[part.box], cover((a - m.breast - 0.030) * m.long, px), 0), 0.60 * m.high
    colour = mixed(colour, leather, block * cover(h - low, px))
    for up in (0.24, 0.42):
        colour = mixed(colour, 0.66 * leather, block * cover(np.abs(h - up * m.high) - 0.0005, px))
    colour = mixed(colour, 0.40 * tint("sole"), block * cover(h - 0.10 * m.high, px))
    colour = mixed(colour, 0.30 * tint("sole"), block * cover(np.abs(h - low) - 0.0008, px))
    # The welt: a pale edge with the stitches that hold the sole, and a line under it.
    # (A strip of its own, that stands out all round between the upper and the sole, a shade paler than the shoe. As brown as raw leather, under a black shoe, it was the sole of a clog.)
    colour = mixed(colour, mixed(shoe, LEATHER, np.float32(0.13)), 0.9 * np.where(there[part.box], cover(0.70 * m.high - h, px), 0))
    colour = mixed(colour, 0.30 * tint("sole"), 0.9 * cover(np.abs(h - 0.67 * m.high) - 0.0008, px))
    sheet.colour[part.box] = mixed(colour, 0.40 * shoe, 0.8 * cover(np.abs(h - 0.86 * m.high) - 0.0007, px) * cover(np.abs((part.u % 0.0056) - 0.0028) - 0.0016, px))
    sheet.bump[part.box] += np.where(there[part.box], -0.0016 * ridge(np.abs(h - 0.67 * m.high), 0.0022), 0).astype(np.float32)
    part = sheet.part("upper")
    a, b, here, high = share[part.box], off[part.box], there[part.box], height[part.box]
    around = np.where(here, from_opening(m, places[part.box]), 1.0)
    along = a * m.long + np.abs(b)
    # All of it is one leather: what tells a piece from the next is its edge, its seam and the light on it, and no other colour. (With a paler cap, pale lines and a pale strip behind it was a shoe of three.)
    up = np.clip((high - m.high) / (0.20 * m.long), 0, 1)
    end = m.line[share_of(m, m.line) < 0.06]
    middle = float((end[:, :2] @ m.aside).mean() - m.middle)
    overlaid(sheet, part, np.where(a < 0.45, (a - 0.225 + 0.10 * up) * m.long, 1.0), here, shoe, high + np.abs(b), px)
    overlaid(sheet, part, np.where(a < 0.16, np.abs(b - middle) - 0.0050, 1.0), here, shoe, high, px)
    # The cap goes back a little at both sides, as the toes do.
    cap = (m.cap - 0.10 * (b / (0.18 * m.long)) ** 2 - a) * m.long
    overlaid(sheet, part, cap, here, shoe, np.abs(b) * 1.0, px, high=0.0016)
    # A row of small holes punched along its edge, as such a cap has.
    hole = np.where(here, np.hypot(cap + 0.0062, (np.abs(b) % 0.0050) - 0.0025), 1.0)
    sheet.colour[part.box] = mixed(sheet.colour[part.box], 0.30 * shoe, cover(hole - 0.0010, px))
    sheet.bump[part.box] += (-0.0008 * ridge(hole, 0.0020)).astype(np.float32)
    # The two wings of the instep, round in front, open into the sides behind.
    ahead, wide = (a - m.first) * m.long - (m.laced + 0.028) * m.long, m.half + 0.0085
    wings = np.hypot(np.maximum(ahead + 0.012, 0), np.maximum(np.abs(b) - wide + 0.012, 0)) - 0.012
    overlaid(sheet, part, np.where(a > m.first - 0.02, wings, 1.0), here, shoe, along, px)
    # The two of them part over the tongue, wide at the ankle and to a point in front: that lies deeper, in the shade of their edges.
    gone = np.clip((a - m.first) / (m.laced + 0.012), 0, 1)
    slit = np.where(here & (a > m.first - 0.02) & (a < m.first + m.laced + 0.012), np.abs(b) - 0.0070 * (1 - gone) ** 0.6, 1.0)
    sheet.colour[part.box] = mixed(sheet.colour[part.box], 0.74 * shoe, cover(slit, px))
    sheet.colour[part.box] = mixed(sheet.colour[part.box], 0.30 * shoe, 0.9 * cover(np.abs(slit + 0.0006) - 0.0007, px))
    sheet.bump[part.box] += np.where(here, -0.0014 * cover(slit, 2 * px), 0).astype(np.float32)
    # Round the opening the edge is turned in and sewn.
    overlaid(sheet, part, np.where(a < m.first, around - 0.0062, 1.0), here, shoe, along, px, high=0.0006)
    eyelets(sheet, m, part, a, b, here, px, 0.55 * shoe, sum(name.startswith("lace ") for name in cloth.pieces) // 2 + 1, m.laces, 0.0016)
    glossed(sheet, m, part, a, b, high, here, 0.75)
    # And where the wall stands on the welt it is dark: that line is what tells the one from the other.
    sheet.colour[part.box] *= (1 - 0.55 * np.where(here, np.exp(-np.maximum(high - m.high, 0) / 0.0022), 0))[..., None].astype(np.float32)
    # Its laces are waxed: a little paler than the leather they lie on, or of a black shoe one sees none.
    for name in cloth.pieces:
        if name.startswith(("lace ", "bow ")):
            sheet.colour[sheet.part(name).box] = tint("lace")
    sheet.colour[sheet.part("lip").box] = paler(tint("inside"), 0.12)
    if "sock" in cloth.pieces:
        sheet.colour[sheet.part("sock").box] = tint("sock")


def paint_trainer(sheet, cloth, m, places, there, tint, px=0.0012):
    """A light sole with a line round it, laces and what is behind them. Of several pieces (`m.panels`): a net, a guard round the toes and a quarter from the heel to the laces in the colour of the shoe, the
    panel of the holes, the padded edge and the tab at the heel in the other. Of one cloth: only the tab and the laces in the other colour."""
    share, off, height = share_of(m, places), places[..., :2] @ m.aside - m.middle, places[..., 2] - m.floor
    part, sole = sheet.part("sole"), tint("sole")
    h, here = height[part.box], there[part.box]
    # What treads is a rubber of its own, that comes up at the toes and the heel and is notched all round: in one white the sole was a slab.
    a = share[part.box]
    tread, notch = h - (0.25 + 0.20 * eased((a - 0.74) / 0.22) + 0.12 * eased((0.14 - a) / 0.12)) * m.high, 0.0012 - np.abs((part.u % 0.0105) - 0.00525)
    rubber = (0.26 if m.panels else 0.52) * sole
    sheet.colour[part.box] = mixed(np.broadcast_to(sole, part.u.shape + (3,)), rubber, cover(tread, px))
    low = np.where(here & (tread < 0.0002), cover(-notch, px), 0)
    sheet.colour[part.box] = mixed(sheet.colour[part.box], 0.45 * rubber, 0.8 * low)
    sheet.bump[part.box] += np.where(here, 0.0007 * cover(tread, 2 * px) - 0.0012 * low, 0).astype(np.float32)
    # Round the rubber goes a line in the colour of the shoe, and over it the edge of the welt.
    line = np.abs(h - 0.74 * m.high)
    round_it = 0.55 * tint("shoe") + 0.45 * 0.80 * sole
    sheet.colour[part.box] = mixed(sheet.colour[part.box], round_it, 0.85 * cover(np.abs(h - 0.60 * m.high) - (0.0016 if m.panels else 0.0011), px))
    sheet.colour[part.box] = mixed(sheet.colour[part.box], 0.78 * sole, 0.8 * cover(line - 0.0006, px))
    sheet.bump[part.box] += np.where(here, -0.0010 * ridge(line, 0.0022), 0).astype(np.float32)
    part = sheet.part("upper")
    a, b, h, here = share[part.box], off[part.box], height[part.box], there[part.box]
    around = np.where(here, from_opening(m, places[part.box]), 1.0)
    shoe, detail = tint("shoe"), tint("detail")
    # Of one cloth what is sewn on it is of the same, a shade deeper; every piece lies on the one under it with an edge of its own (`overlaid`).
    second, along = 0.84 * shoe, a * m.long + np.abs(b)
    laid = lambda where, colour, thread=None, way=along: overlaid(sheet, part, where, here, colour, way, px, thread)
    up = np.clip((h - m.high) / (0.17 * m.long), 0, 1)
    end = m.line[share_of(m, m.line) < 0.06]
    middle = float((end[:, :2] @ m.aside).mean() - m.middle) if len(end) else 0.0
    # A tab over the middle of the heel, that is not the middle of the shoe, to pull it on by. (On the flat one a strip down to near the sole: half of a short white one looked out from under the trousers like a rag.)
    narrow = np.abs(b - middle) + 0.10 * around
    tab = np.where(a < 0.16, np.hypot(np.maximum(narrow - 0.0085, 0), np.maximum(around - (0.0230 if m.panels else 0.0420), 0)) - 0.0040, 1.0)
    # The panel of the holes: from the opening forward past the last lace, its front end round.
    long, wide, round_ = (m.laced + 0.040) * m.long, m.half + 0.0082, 0.0135 if m.panels else 0.0110
    ahead, aside = (a - m.first) * m.long - (long - round_), np.abs(b) - (wide - round_)
    holes = np.hypot(np.maximum(ahead, 0), np.maximum(aside, 0)) + np.minimum(np.maximum(ahead, aside), 0) - round_
    holes = np.maximum(holes, (m.first - 0.045 - a) * m.long)
    if m.panels:
        sheet.colour[part.box] = tint("net")
        # The net: small holes in rows.
        fine = np.hypot((part.v % 0.0044) - 0.0022, ((part.u + 0.0022 * (np.floor(part.v / 0.0044) % 2)) % 0.0044) - 0.0022)
        sheet.colour[part.box] = sheet.colour[part.box] * (1 - 0.30 * cover(fine - 0.0010, px))[..., None].astype(np.float32)
        laid(h - m.high - 0.0200 * eased((a - 0.56) / 0.24), shoe)
        laid((a - 0.345 - 0.235 * eased(up / 0.75) ** 1.1) * m.long, shoe, way=h + np.abs(b))
        # (The padded edge ends level behind, as deep as it lies beside the ankle, and a tab is sewn on it: it came down there in two points as sharp as teeth.)
        level = m.collar[:, 2].min() - m.floor - 0.0085
        laid(np.where(a < 0.24, np.minimum(around - 0.0085, level - h), around - 0.0085), detail)
        laid(tab, detail, thread=0.5 * (shoe + detail))
        laid(holes, detail)
    else:
        sheet.colour[part.box] = shoe
        # The counter round the heel, and the quarter that is sewn on before it.
        # (The seams are sewn with a thread one sees, as on canvas they are.)
        white = paler(shoe, 0.42)
        laid((a - 0.655 + 0.13 * up) * m.long, shoe, white, way=h + np.abs(b))
        laid(np.where(a < 0.40, (a - 0.235 + 0.10 * up) * m.long, 1.0), second, white, way=h + np.abs(b))
        laid(tab, tint("tab"))
        laid(holes, second, white)
        # A cap of rubber over the toes, of one piece with the band round the sole, and behind it the small holes that let air in.
        cap = (0.900 - 0.085 * (b / (0.18 * m.long)) ** 2 - a) * m.long
        foxing = h - m.high - 0.0045 - 0.0035 * eased((a - 0.60) / 0.2)
        net = np.hypot((a - 0.815) * m.long - 0.0075 * np.round((a - 0.815) * m.long / 0.0075), b - 0.0075 * np.round(b / 0.0075))
        net = np.where(here & (np.abs((a - 0.815) * m.long) < 0.011) & (np.abs(b) < 0.0185) & (holes > 0.004) & (cap > 0.004), net, 1.0)
        sheet.colour[part.box] = mixed(sheet.colour[part.box], 0.55 * shoe, 0.8 * cover(net - 0.0011, px))
        sheet.bump[part.box] += (-0.0008 * ridge(net, 0.0022)).astype(np.float32)
        laid(np.minimum(np.where(a > 0.5, cap, 1.0), foxing), tint("cap"), thread=0.80 * tint("cap"))
        # Moulded in it: two ribs along its edge, and a bumper of upright ribs round the front.
        for back in (0.0062, 0.0088):
            rib = np.where(here & (a > 0.7) & (h > m.high + 0.0125), np.abs(cap + back), 1.0)
            sheet.colour[part.box] = mixed(sheet.colour[part.box], 0.80 * tint("cap"), 0.8 * cover(rib - 0.0005, px))
            sheet.bump[part.box] += (-0.0008 * ridge(rib, 0.0016)).astype(np.float32)
        bumper = np.where(here & (a > 0.80), np.abs(h - m.high - 0.0070) - 0.0040, 1.0)
        sheet.colour[part.box] = mixed(sheet.colour[part.box], 0.90 * tint("cap"), cover(bumper, px))
        sheet.colour[part.box] = mixed(sheet.colour[part.box], 0.70 * tint("cap"), 0.8 * cover(np.abs(bumper) - 0.0005, px))
        upright = np.where(bumper < -0.0004, np.abs((part.u % 0.0044) - 0.0022), 1.0)
        sheet.colour[part.box] = mixed(sheet.colour[part.box], 0.74 * tint("cap"), 0.8 * cover(upright - 0.0005, px))
    # Each lace comes out of a hole with a ring of its own.
    eyelets(sheet, m, part, a, b, here, px, METAL, sum(name.startswith("lace ") for name in cloth.pieces) // 2 + 1, m.laces)
    # Between the holes one sees the tongue; the two sides end over it in a groove.
    slit = np.where(here & (a > m.first - 0.02) & (a < m.first + m.laced + 0.003), np.abs(b) - 0.55 * m.half, 1.0)
    sheet.colour[part.box] = mixed(sheet.colour[part.box], 0.82 * (detail if m.panels else shoe), cover(slit, px))
    sheet.bump[part.box] += np.where(here, -0.0012 * ridge(np.abs(slit), 0.0020), 0).astype(np.float32)
    sheet.colour[sheet.part("lip").box] = 0.90 * detail if m.panels else 0.80 * shoe
    sheet.colour[sheet.part("tongue").box] = detail if m.panels else 0.90 * shoe
    for name in cloth.pieces:
        if name.startswith("lace "):
            sheet.colour[sheet.part(name).box] = tint("lace")
        elif name.startswith("bow "):
            sheet.colour[sheet.part(name).box] = tint("lace")
    if "sock" in cloth.pieces:
        knitted(sheet, tint("sock"))


def knitted(sheet, colour, apart=0.0052, band=0.024):
    """A sock: plain, with ribs in the band at its upper edge (`band` metres high), so far `apart`."""
    part = sheet.part("sock")
    sheet.colour[part.box] = colour
    up = eased((part.v - part.v.max() + band) / 0.004)
    sheet.bump[part.box] += (0.0005 * up * np.cos(2 * np.pi * part.u / apart)).astype(np.float32)


def paint_plimsoll(sheet, cloth, m, places, there, tint, px=0.0012):
    """A rubber sole and cap, a line round it, a tab at the heel, the tongue between the two sides that the laces hold."""
    along = (places[..., :2] @ m.along - m.heel) / m.long
    aside, height = places[..., :2] @ m.aside, places[..., 2] - m.floor
    rubber, tab, line = tint("rubber"), tint("tab"), tint("line")
    # A light band under the upper, a line, and the sole that treads.
    part = sheet.part("sole")
    colour = mixed(np.broadcast_to(rubber, part.u.shape + (3,)), tint("sole"), cover(height[part.box] - 0.46 * m.high, px))
    sheet.colour[part.box] = mixed(colour, line, cover(np.abs(height[part.box] - 0.56 * m.high) - 0.0014, px))
    part = sheet.part("upper")
    a, b, h = along[part.box], aside[part.box] - m.middle, height[part.box]
    cap = a - 0.845 + 6.0 * b ** 2 / m.long
    colour = mixed(sheet.colour[part.box], rubber, cover(-cap * m.long, px))
    groove = np.abs(cap * m.long)
    heel = cover((a - 0.10) * m.long + 0.0, px) * cover(np.abs(b) - 0.016 + 0.10 * (h - 0.03), px)
    colour = mixed(colour, tab, heel)
    tongue = np.abs(b) - 0.0105
    inside = (a > 0.40) & (a < 0.80)
    colour = mixed(colour, 0.90 * tint("shoe"), np.where(inside, cover(tongue, px), 0))
    sheet.colour[part.box] = colour
    sheet.bump[part.box] += np.where(there[part.box], -0.0012 * ridge(groove, 0.0022) - 0.0012 * np.where(inside, ridge(np.abs(tongue), 0.0022), 0)
                                                           - 0.0008 * np.where(np.abs(b) < 0.024, ridge(np.abs((a - 0.10) * m.long), 0.002), 0), 0).astype(np.float32)
    sheet.colour[sheet.part("lip").box] = 0.94 * tint("shoe")
    sheet.colour[sheet.part("sock").box] = tint("sock")
    for number in range(4):
        sheet.colour[sheet.part(f"lace {number}").box] = tint("lace")


# ---- the words, and a pair

# Every shoe by its word: `how`, its measures; `cut` makes the left one and `paint` paints it; `colours`, the colours an outfit has to name for it; `rough` tells rubber from cloth;
# `in_leg`, the pieces a long leg goes round, none where the ankle is bare. `shine`, see `SHINE` in `toon_clothes`: one looks along the top of a shoe, and from so flat even a little of it
# throws the sky back: black leather (34, 28, 26) came out as grey (56, 48, 50).
KINDS = {
    "cross_straps": SimpleNamespace(how=SHOES["cross_straps"], cut=sandal, paint=paint_sandal, colours=("shoe", "insole", "stitch"), rough=0.48, in_leg=()),
    "sandals": SimpleNamespace(how=SHOES["sandals"], cut=slide, paint=paint_slide, colours=("strap", "shoe", "insole"), rough=0.50, shine=0.0, in_leg=()),
    "plimsolls": SimpleNamespace(how=SHOES["plimsolls"], cut=plimsoll, paint=paint_plimsoll, colours=("shoe", "rubber", "sole", "tab", "line", "sock", "lace"), rough=0.60,
                                 in_leg=("sole", "upper", "lip")),
    "sneakers": SimpleNamespace(how=SHOES["sneakers"], cut=trainer, paint=paint_trainer, colours=("shoe", "detail", "sole"), rough=0.60, shine=0.0, in_leg=("sole", "upper", "lip", "tongue")),
    "slides": SimpleNamespace(how=SHOES["slides"], cut=slide, paint=paint_slide, colours=("strap", "shoe", "insole"), rough=0.50, shine=0.0, in_leg=()),
    "slipons": SimpleNamespace(how=SHOES["slipons"], cut=slipon, paint=paint_slipon, colours=("shoe", "rubber", "sole", "gore", "inside"), rough=0.70, in_leg=("sole", "upper", "lip")),
    "loafers": SimpleNamespace(how=SHOES["loafers"], cut=slipon, paint=paint_slipon, colours=("shoe", "rubber", "sole", "inside"), rough=0.42, in_leg=("sole", "upper", "lip")),
    "flats": SimpleNamespace(how=SHOES["flats"], cut=flat_shoe, paint=paint_flat, colours=("shoe", "sole", "bow"), rough=0.42, in_leg=()),
    # What an outfit does not name of these is in the colour of the shoe, darker by so much.
    "dress_shoes": SimpleNamespace(how=SHOES["dress_shoes"], cut=laced_shoe, paint=paint_laced, colours=("shoe",), darker=dict(rubber=0.62, sole=0.46, inside=0.70, sock=0.80), rough=0.42, shine=0.0,
                                   in_leg=("sole", "upper", "lip", "sock")),
    "boots": SimpleNamespace(how=SHOES["boots"], cut=boot, paint=paint_boot, colours=("shoe",), darker=dict(rubber=0.72, sole=0.42, inside=0.70), rough=0.52, shine=0.15, in_leg=("sole", "upper", "lip", "sock", *(f"lace {number}" for number in range(2 * SHOES["boots"]["laces"] - 1)))),
    "wellingtons": SimpleNamespace(how=SHOES["wellingtons"], cut=wellington, paint=paint_wellington, colours=("shoe",), darker=dict(inside=0.70), rough=0.50, shine=0.25, in_leg=("sole", "upper", "lip", "sock")),
    "heels": SimpleNamespace(how=SHOES["heels"], cut=pump, paint=paint_pump, colours=("shoe",), darker=dict(sole=0.50, inside=0.62), rough=0.50, shine=0.0, in_leg=()),
    "flipflops": SimpleNamespace(how=SHOES["flipflops"], cut=flipflop, paint=paint_flipflop, colours=("shoe", "insole", "strap"), rough=0.55, shine=0.0, in_leg=()),
}


def cut_shoe(look, garment):
    """The left shoe (`Cloth`, its cut), by what the outfit says of the shoes."""
    kind = KINDS[garment["kind"]]
    if look.shoes is None:
        # Who came barefoot stands on the floor as they are.
        look.shoes = look.skin
    told = {**measures(garment["kind"], look.sex), **(garment.get("cut") or {})}
    # (A plimsoll has its sole in metres, and no such word.)
    return kind.cut(look, told if garment["kind"] == "plimsolls" else as_told(told))


def in_a_leg(look, garment):
    """What a long leg goes round: the left shoe as a surface with normals, or None."""
    names = KINDS[garment["kind"]].in_leg if garment else ()
    if not names:
        return None
    cloth, _ = cut_shoe(look, garment)
    shoe = SimpleNamespace(points=cloth.at, triangles=cloth.triangles(*names))
    shoe.normals = normals_of(shoe.points, shoe.triangles)
    return shoe


def toned(colour, tone):
    """The colour a piece of leather or cloth on a shoe is painted with, for the one told (0..1 each): `tone` says how much of it is left of a dark one and of a white one. The top of a shoe looks up into
    the lights, and dark leather would come out a good deal paler than told."""
    dark, pale = tone
    return colour * (dark + (pale - dark) * eased((colour @ np.float32((0.3, 0.6, 0.1)) - 0.5) / 0.4))


def hung(look, garment):
    """The left shoe of a pair, cut and rolled, before any paint: `cloth`, its `cut`, and the `light` that comes to each place (0..1). Nothing here asks what colour it has."""
    cloth, m = cut_shoe(look, garment)
    for name in cloth.pieces:
        rolled(cloth, name)
    around = np.concatenate([samples(SimpleNamespace(points=cloth.at, triangles=cloth.triangles())), samples(look.skin, 1)] + ([samples(look.bottom, 2)] if look.bottom else []))
    light = open_sky(cloth.at, cloth.normals(), around)[:, None]
    return SimpleNamespace(cloth=cloth, cut=m, light=light + 0.5 * (cloth.mean(light, cloth.edges()) - light))


def inks(garment, sex):
    """Every colour a pair is painted with, by name (0..1 each): those the outfit tells, as they are painted (`toned`), and what it does not name of a shoe of one colour. Of a sneaker the net
    and the laces, and a sock in any low shoe, have one of their own unless it is told."""
    tone = measures(garment["kind"], sex).get("tone", (1.0, 1.0))
    told = {word: np.array(colour, np.float32) / 255 for word, colour in garment["colours"].items()}
    told = {word: colour if word == "sole" else toned(colour, tone) for word, colour in told.items()}
    usual = {"sock": np.array(SOCK, np.float32) / 255} if (garment.get("cut") or {}).get("sock") else {}
    if garment["kind"] == "dress_shoes":
        usual["lace"] = paler(told["shoe"], 0.07) if float(told["shoe"].mean()) < 0.5 else 0.66 * told["shoe"]
    if garment["kind"] == "boots":
        usual["lace"] = paler(told["shoe"], 0.22) if float(told["shoe"].mean()) < 0.3 else 0.50 * told["shoe"]
    if garment["kind"] == "wellingtons":
        # (As dark as the boot, its sole and its heel were no sole and no heel but the end of a lump.)
        usual["sole"] = mixed(told["shoe"], np.float32((0.80, 0.74, 0.62)), np.float32(0.50 if float(told["shoe"].max()) < 0.45 else 0.94))[()]
    if garment["kind"] == "sneakers":
        # (Laces and a tab nearly of the colour of the shoe one would not see: they are then as the rubber is, or on a white shoe a good deal darker than it.)
        far = lambda one: float(np.linalg.norm(one - told["shoe"]))
        detail = told["detail"]
        if sex == "male" and far(detail) < APART:
            detail = told["sole"] if far(told["sole"]) > APART else paler(detail, 0.55) if float(detail.mean()) < 0.6 else 0.72 * detail
        usual.update(cap=toned(told["sole"], tone), net=np.array(NET, np.float32) / 255, tab=detail, lace=detail if sex == "male" else np.float32((0.96, 0.96, 0.95)))
    return {**usual, **{word: much * told["shoe"] for word, much in getattr(KINDS[garment["kind"]], "darker", {}).items()}, **told}


def painted(shoe, garment, colours, size=512, like=None):
    """The map of a shoe that is `hung`, `size` points wide, in the `colours` told (see `inks`), without the shade. Where each point of it lies on the shoe is taken from `like`, a map of the
    same shoe and size, if there is one."""
    sheet = Sheet(shoe.cloth, colours["shoe"], size=size)
    if like is None:
        sheet.places, sheet.there = spread(sheet, shoe.cut.flat, 1)
        lit, there = spread(sheet, shoe.light, 1)
        sheet.light = np.where(there, lit[..., 0], 1.0)
    else:
        sheet.places, sheet.there, sheet.light = like.places, like.there, like.light
    sheet.colour[:] = colours["shoe"]
    KINDS[garment["kind"]].paint(sheet, shoe.cloth, shoe.cut, sheet.places, sheet.there, colours.__getitem__)
    return sheet


def in_the_light(sheet):
    """The shade on a painted map, of the sky and of the hollows."""
    shaded(sheet, sheet.light, (1.0, 1.0, 1.0), 0.26, 0.0)
    return sheet


def shod(look, garment):
    """The left shoe of a pair, cut and painted, by what the outfit says of the shoes."""
    shoe = hung(look, garment)
    sheet = in_the_light(painted(shoe, garment, inks(garment, look.sex)))
    return SimpleNamespace(cloth=shoe.cloth, sheet=sheet, cut=shoe.cut, rough=KINDS[garment["kind"]].rough)


def taken_apart(shoe, garment, size=512):
    """The paint of a shoe that is `hung` as a sum of its colours, for who tries one after the other: `names` of the inks, how much of each lies on every point of the map (`shares`, size x
    size x inks), what has a colour of its own (`rest`), the `shade`, and the `sheet`, whose bump is that of the shoe. The painters only mix and multiply, so they are asked with every ink
    black and then with three of them at a time, one red, one green, one blue."""
    names = list(inks({**garment, "colours": {word: (0, 0, 0) for word in garment["colours"]}}, "female"))
    black = {name: np.zeros(3, np.float32) for name in names}
    sheet = first = painted(shoe, garment, black, size)
    rest, shares = sheet.colour, []
    for start in range(0, len(names), 3):
        sheet = painted(shoe, garment, {**black, **{name: np.eye(3, dtype=np.float32)[number] for number, name in enumerate(names[start:start + 3])}}, size, like=first)
        shares.append((sheet.colour - rest)[..., :len(names[start:start + 3])])
    first.colour = np.ones((size, size, 3), np.float32)
    return SimpleNamespace(names=names, shares=np.concatenate(shares, axis=-1), rest=rest, shade=in_the_light(first).colour, sheet=first)


def coloured(apart, colours):
    """The map of a shoe (size x size x 3, 0..1) in `colours` (see `inks`) out of its paint `taken_apart`: what `shod` paints."""
    return (apart.shares @ np.array([colours[name] for name in apart.names], np.float32) + apart.rest) * apart.shade


def pair_of(look, shoe):
    """Both shoes as one mesh, as `mesh_of` gives one: the right one the mirror of the left, each hung on its own foot, and a sock on the skin under it."""
    old = look.shoes if look.shoes is not None else look.skin
    old = SimpleNamespace(points=old.points, triangles=old.triangles, weights=old.weights)
    out = []
    for side in (1.0, -1.0):
        mine = old.points[:, 0] * side > 0
        foot = SimpleNamespace(points=old.points, triangles=old.triangles[mine[old.triangles].all(axis=1)], weights=old.weights)
        at = shoe.cloth.at * (side, 1, 1)
        triangle, shares, _ = near(at, foot, 8)
        follow = (shares[:, :, None] * foot.weights[foot.triangles[triangle]]).sum(axis=1)
        if "sock" in shoe.cloth.pieces and getattr(shoe.cut, "up_to", None) is not None:
            # (And with the shaft of a boot the laces on it.)
            sock = np.unique(np.concatenate([shoe.cloth.pieces[name].grid.ravel() for name in shoe.cloth.pieces if name == "sock" or name.startswith("lace ") and getattr(shoe.cut, "eyes", None) is not None]))
            own = look.skin.points[:, 0] * side > 0
            leg = SimpleNamespace(points=look.skin.points, triangles=look.skin.triangles[own[look.skin.triangles].all(axis=1)])
            triangle, shares, _ = near(at[sock], leg, 8)
            above = eased((shoe.cloth.at[sock, 2] - shoe.cut.up_to) / 0.02)[:, None]
            goes = (shares[:, :, None] * look.skin.weights[leg.triangles[triangle]]).sum(axis=1)
            if getattr(shoe.cut, "stiff", False):
                # (Rubber is stiff: with what the skin of the calf has of the thigh its rim stood in a step over the rest of the shaft.)
                goes = np.eye(len(look.bones))[np.full(len(sock), look.bones.index("LeftLeg" if side > 0 else "RightLeg"))]
            follow[sock] = (1 - above) * follow[sock] + above * goes
        follow = evened_weights(shoe.cloth, follow, 12)
        points, faces, uv, weights = mesh_of(shoe.cloth, shoe.sheet, follow)
        out.append((points * (side, 1, 1), faces if side > 0 else [face[::-1] for face in faces], uv, weights))
    count = len(out[0][0])
    return np.concatenate([out[0][0], out[1][0]]), out[0][1] + [[corner + count for corner in face] for face in out[1][1]], \
        np.concatenate([out[0][2], out[1][2]]), np.concatenate([out[0][3], out[1][3]])


def covered_foot(shoe):
    """What a shoe covers of the foot, for `tucked`, left and right: its upper and its sock, and the places of the edge the skin comes out of. A shoe without a sock is open to be looked
    into: right under its edge the foot has to fill it, so of its upper only what lies well below the opening counts."""
    names = [name for name in ("upper", "sock") if name in shoe.cloth.pieces]
    if not names:
        return []
    triangles, edge = shoe.cloth.triangles(*names), shoe.cloth.at[shoe.cloth.pieces[names[-1]].grid[-1]]
    if "sock" not in names:
        deep = from_opening(shoe.cut, shoe.cloth.at[:, None])[:, 0] > 0.009
        triangles = triangles[deep[triangles].all(axis=1)]
    # The edge of a sock on a bare leg is in sight: beside it the skin must not sink.
    bare = (True,) if getattr(shoe.cut, "bare", False) else ()
    sheets = [(shoe.cloth.at, triangles, edge, *bare)]
    if getattr(shoe.cut, "on_toes", False):
        # A thin shoe lies on the toes, and between two threads of it they stand out: what is under a sheet a little over that goes in too.
        sheets.append((shoe.cloth.at + 0.0055 * shoe.cloth.normals("upper"), triangles, edge))
        # Nor through its sole, which is as thin.
        sheets.append((shoe.cloth.at + 0.0065 * shoe.cloth.normals("sole"), shoe.cloth.triangles("sole"), edge))
    return [(points * (side, 1, 1), faces if side > 0 else faces[:, ::-1], rim * (side, 1, 1), *more) for side in (1.0, -1.0) for points, faces, rim, *more in sheets]
