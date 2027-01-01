"""
    License information: data/licenses/makehuman_license.txt

    Skirts: from the middle of the thigh down to the ankles, from one that lies round the hips to one that falls in wide folds. They are cut from the body that wears them and from nothing else.

    A skirt is drawn on who stands, for at rest the legs are apart: round every level of hips and legs lies a hull, as cloth spans what is under it, and from the waist down the cloth falls from what
    stands out farthest, straight, or out by as much as it is wide. Then each place goes back to where the thighs it hangs on have it at rest. It is two pieces, "front" and "back", with a band.
    Inside there is a lining from the hem up to the fork, for the wrong side of cloth is not drawn and one looks into a skirt from below.

    Two words of `cut` say the rest, from -1 to 1, 0 as it is drawn: `longer` and `wider`.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toon_legs  # noqa: E402
from toon_tailor import (  # noqa: E402
    ANGLES, UP, Cloth, Rounds, axes_of, cover, eased, even_steps, filled, flattened, met_from_the_front, mixed, near, rolled, rounds, seam_on, softened, spanned, spread, standing, strongest, turned_in, unit)
from toon_tops import ALL_OVER, said, weave_on  # noqa: E402

# How far under the narrowest place of the waist the belt of a dress ends (metres): it lies round that. (All of it under that place it lay on the first of the hips, a cone that stood off the bodice like a hoop.)
BELTED = -0.012
# `across`: threads round half of it; `step`: how far its rows are apart (metres); `air` off the skin at the waist and round the hips; `band`: how high the waistband is and how far it stands off;
# `folded`: how deep the hem.
SKIRTS = {"skirt": {sex: dict(across=44, step=0.024, air=(0.0022, 0.0050), thick=0.0045, folded=0.024, band=(0.032, 0.0024, 0.0), waist_in=0.03) for sex in ("female", "male")}}
# Where the hem lies: at the least `longer` over the knees, as it is drawn, and at the most over the floor (shares of the stature).
HEMS = 0.150, 0.018, 0.060
# How far the cloth goes out on its way down, metres a metre, for `wider` at -1, 0 and 1; and how far its folds stand out at the hem then (shares of the way down from the waist), how many there are.
SLOPES, FOLDS, MANY = (-0.12, 0.10, 0.30), (0.0, 0.004, 0.038), 9
# Of a dress: how far over the joints of the hips its width begins (metres), and how much steeper than those slopes it goes out at the hem.
HIP_LINE, FLARED = 0.010, 1.10
# How much less it goes out in front (a share).
AHEAD = 0.7
# Over how many metres from the joints of the hips up it begins to go with the thighs, and how often what one thread takes from each of them is evened out over those beside it.
HIPS, BETWEEN = (0.075, 0.085), 40
# How far off the skin it hangs free (metres; all of it so much farther out), how often the weights are evened out there, and how much farther off it is in front.
SPANS, FREE = 1.0, (0.018, 0.045, 140, 0.040)
# How dark the sheet is that closes a skirt from below (share of the colour of the cloth), see `floored`.
FLOOR = 0.30
# How deep the cloth of who sits falls between the thighs (what is left of half of one over their middle), and how much of what hangs beside them stays with the hips.
BETWEEN_THIGHS, BESIDE = 0.35, 0.16

# The few calm folds in which it hangs from the hips, seen as the cloth lies round who stands: (angle from the middle in front, in degrees, to the left of who wears it; the share of the way up from the hem) from above
# down, how far each stands out and how wide it is (metres). No two alike and none in the middle: cloth that hangs the same on both sides is a lampshade.
HANGS = [([(58, 0.88), (45, 0.50), (37, 0.0)], 0.0080, 0.017), ([(-74, 0.76), (-56, 0.38), (-50, 0.0)], 0.0065, 0.018), ([(-14, 0.40), (-17, 0.0)], 0.0035, 0.015),
         ([(132, 0.84), (147, 0.42), (152, 0.0)], 0.0075, 0.018), ([(-122, 0.70), (-139, 0.32), (-143, 0.0)], 0.0060, 0.017)]

# One that hangs from a belt has more cloth than the waist takes: it falls from there in soft folds, deep at the hem, none like the next: broad ones with a narrow one beside them, and here and there a wider flat between.
FALLS = [([(9, 1.0), (17, 0.5), (22, 0.0)], 0.0200, 0.031), ([(-19, 1.0), (-22, 0.5), (-21, 0.0)], 0.0110, 0.015), ([(-37, 1.0), (-47, 0.5), (-53, 0.0)], 0.0200, 0.029), ([(46, 1.0), (52, 0.5), (55, 0.0)], 0.0130, 0.016),
         ([(66, 1.0), (79, 0.5), (86, 0.0)], 0.0165, 0.029), ([(-83, 1.0), (-88, 0.5), (-91, 0.0)], 0.0130, 0.019), ([(-113, 1.0), (-122, 0.5), (-127, 0.0)], 0.0185, 0.030), ([(121, 1.0), (125, 0.5), (126, 0.0)], 0.0140, 0.018),
         ([(143, 1.0), (152, 0.5), (156, 0.0)], 0.0190, 0.029), ([(-158, 1.0), (-161, 0.5), (-162, 0.0)], 0.0140, 0.018)]
# The small tucks right under the belt, where the cloth is taken in: (which way round half of the skirt, a share; how far down it goes, metres; how strong), for the front and for the back.
TUCKS = {"front": [(0.17, 0.050, 0.7), (0.27, 0.095, 1.0), (0.345, 0.040, 0.6), (0.44, 0.075, 0.9), (0.575, 0.110, 1.0), (0.635, 0.045, 0.6), (0.74, 0.085, 0.9), (0.85, 0.055, 0.7)],
         "back": [(0.13, 0.060, 0.7), (0.24, 0.100, 1.0), (0.33, 0.050, 0.7), (0.42, 0.080, 0.8), (0.60, 0.055, 0.7), (0.68, 0.105, 1.0), (0.80, 0.060, 0.8), (0.88, 0.040, 0.5)]}


def falling(body, places, hem, waist, much=1.0):
    """How far each place of a skirt that hangs from a belt stands out in its folds, and the way: as `hanging`, but they begin right under the belt, thin and close, and open out down to the hem."""
    turn, height = body.angle(places), np.clip((places[:, 2] - hem) / (waist - hem), 0, 1)
    away = (places - body.origin) * (1, 1, 0)
    far = np.maximum(np.linalg.norm(away, axis=1), 1e-6)
    out = np.zeros(len(places))
    for line, high, wide in FALLS:
        turns, up = np.radians([turn_ for turn_, _ in line])[::-1], [share for _, share in line][::-1]
        beside = far * ((turn - np.interp(height, up, turns) + np.pi) % (2 * np.pi) - np.pi)
        full = 0.07 + 0.93 * eased((1.02 - height) / 0.95)
        spreads = wide * (1.0 - 0.62 * eased((height - 0.35) / 0.65))
        out += 0.92 * much * high * full * (np.exp(-0.5 * (beside / spreads) ** 2) - 0.27 * np.exp(-0.5 * ((np.abs(beside) - 2.1 * spreads) / (0.9 * spreads)) ** 2))
    return out * eased((waist - places[:, 2] - 0.002) / 0.05), away / far[:, None]


def calmed(body, places, grids, hem, waist, least=0.0045, most=0.022):
    """How far the hollows of the folds have to come out for the hem to be a calm line. In a hollow deeper than a trifle the edge of a hem goes out of sight behind the fold before it and comes out again a finger
    higher: beside the skirt that was a step, with a corner sticking out like a torn thorn. So a hem goes nearly straight from fold to fold, as its own weight draws it, and the hollows get deeper over that."""
    away, turn, out = np.linalg.norm((places - body.origin) * (1, 1, 0), axis=1), body.angle(places), np.zeros(len(places))
    for row in range(len(grids[0])):
        ring = np.concatenate([grid[row] for grid in grids])
        order = ring[np.argsort(turn[ring])]
        far = np.interp(ANGLES, turn[order], away[order], period=2 * np.pi)
        height = np.clip((places[ring, 2].mean() - hem) / (waist - hem), 0, 1)
        deepest = least + (most - least) * eased((height - 0.03) / 0.55)
        dent = spanned(far[None])[0] - far
        out[ring] = np.interp(turn[ring], ANGLES, dent - deepest * np.tanh(dent / deepest), period=2 * np.pi)
    return out


def hanging(body, places, hem, waist, much=1.0):
    """How far each place of the cloth stands out in its folds (metres), and the way it does so."""
    turn, height = body.angle(places), (places[:, 2] - hem) / (waist - hem)
    away = (places - body.origin) * (1, 1, 0)
    far = np.maximum(np.linalg.norm(away, axis=1), 1e-6)
    out = np.zeros(len(places))
    for line, high, wide in HANGS:
        turns, up = np.radians([turn_ for turn_, _ in line])[::-1], [share for _, share in line][::-1]
        beside = far * ((turn - np.interp(height, up, turns) + np.pi) % (2 * np.pi) - np.pi)
        # It begins at nothing at the hip, is fullest over the knee and opens out a little towards the hem; on either side of it the cloth goes in by less than it came out.
        full = eased((up[-1] - height) / (0.75 * up[-1])) * (1 - 0.15 * eased((0.25 - height) / 0.25))
        # (Only where it hangs free of the thigh: higher up a knee that is lifted came through.)
        low = eased((0.55 - height) / 0.30)
        spreads = wide * (1.25 - 0.35 * np.clip(height / up[-1], 0, 1))
        out += much * high * full * (np.exp(-0.5 * (beside / spreads) ** 2) - 0.32 * low * np.exp(-0.5 * ((np.abs(beside) - 2.5 * spreads) / spreads) ** 2))
    return out, away / far[:, None]


def between(ends, told):
    """The value for a word from -1 to 1 out of those at -1, 0 and 1."""
    return float(np.interp(np.clip(told or 0.0, -1, 1), (-1, 0, 1), ends))


def fallen(far, levels, slope):
    """How far cloth lies from the middle, by level (from below up) and angle, that lies on `far` where that stands out and falls from there: out by `slope` metres a metre (one for all, or by level and angle)."""
    slope = np.broadcast_to(slope, far.shape)
    out = far.copy()
    for row in range(len(levels) - 2, -1, -1):
        out[row] = np.maximum(far[row], out[row + 1] + slope[row] * (levels[row + 1] - levels[row]))
    return out


def drawn(look, how, waist):
    """The skirt on who stands, as rounds: (`Rounds` from the hem up to a little over the waist, the height of the hem, that of the fork)."""
    skin, tall = look.skin, np.ptp(look.skin.points[:, 2])
    lower = skin.weights[:, [not bone.startswith(("Head", "Neck")) and not any(word in bone for word in ("Arm", "Hand", "Shoulder")) for bone in look.bones]].sum(axis=1) > 0.6
    if how.get("belted"):
        # As high as the waist of a dress the side of an arm lies in the rounds, and the skirt began as wide as the elbows.
        lower &= skin.weights[:, [any(word in bone for word in ("Hips", "Spine", "Leg", "Foot", "Toe")) for bone in look.bones]].sum(axis=1) > 0.9
    points = standing(skin.points, skin.weights, look, toon_legs.INWARD)
    knee = standing(look.joints["LeftLeg"][None], np.eye(len(look.bones))[[look.bones.index("LeftLeg")]], look, toon_legs.INWARD)[0, 2]
    floor, longer = points[:, 2].min(), how.get("longer") or 0.0
    hem = between((knee + HEMS[0] * tall, knee + HEMS[1] * tall, floor + HEMS[2] * tall), longer)
    body = SimpleNamespace(points=points, triangles=skin.triangles[lower[skin.triangles].all(axis=1)])
    hips = lower & (np.abs(points[:, 2] - look.joints["LeftUpLeg"][2]) < 0.05)
    origin, axes = np.array([0.0, (points[hips, 1].min() + points[hips, 1].max()) / 2, 0.0]), axes_of(UP)
    levels = np.arange(hem, waist + 0.0125, 0.012)
    air = how["air"][0] + (how["air"][1] - how["air"][0]) * eased((waist - levels) / 0.10)
    met = filled(rounds(body, origin, axes, levels))
    # (Where the skin that is counted ends, one level may catch the edge of an arm or of a fold: no wider than those over and under it.)
    met[1:-1] = np.minimum(met[1:-1], np.maximum(met[:-2], met[2:]) + 0.004)
    far = softened(spanned(met) + air[:, None], 5.0, even=False)
    # (In front it falls nearly straight from the belly: the more it stood off the thighs there, the higher over them it stood on who sits.)
    slope = between(SLOPES, how.get("wider"))
    slope = slope * (1 - AHEAD * np.maximum(np.cos(ANGLES), 0)) if slope > 0 else slope
    if how.get("belted") and np.max(slope) > 0:
        # A dress is cut close over the hips and has its width from there down, the more the lower. As wide at once under the belt, its sides ran straight from there to the hem: a cone, with nothing in it that hangs.
        under = (look.joints["LeftUpLeg"][2] + HIP_LINE - levels) / max(look.joints["LeftUpLeg"][2] + HIP_LINE - hem, 1e-6)
        slope = np.outer(FLARED * eased(np.clip(under, 0, 1) / 0.75), np.broadcast_to(slope, len(ANGLES)))
    out = np.maximum(far, softened(fallen(far, levels, slope), 7.0, 2.0, even=False))
    # What is wider than what it hangs on falls in folds, the deeper the farther down.
    down = np.clip((waist - levels) / max(waist - hem, 1e-6), 0, 1)
    out = out + ((0.0 if how.get("belted") else between(FOLDS, how.get("wider"))) * (waist - hem) / 0.45 * down ** 1.6)[:, None] * np.cos(MANY * ANGLES)[None]
    if how.get("belted"):
        # Of a dress it comes out from under the belt: there it is no wider than what the belt lies on, or its upper edge stands out under that like the shade of a lamp.
        close = softened(spanned(met), 5.0, even=False) + 0.0045
        far, out = (np.minimum(table, np.maximum(close, close[-1] + 1.0 * np.maximum(waist - 0.004 - levels, 0)[:, None])) for table in (far, out))
    between_ = lower & (np.abs(points[:, 0]) < 0.012) & (points[:, 2] > knee)
    return Rounds(origin, axes, levels, np.maximum(out, far)), hem, points[between_, 2].min() if between_.any() else look.joints["LeftUpLeg"][2]


def skirt(look, how, top=None, shoe=None):
    """A skirt, with its hem folded in, its band and its lining."""
    waist = toon_legs.waist_of(look, how)
    if top and how.get("belted"):
        # Its band is the belt of a dress: it lies over the bodice, in the waist, right under the knot there.
        if not hasattr(top, "waist_at"):
            # The bodice is that of a T-shirt, which knows no waist: it is where the dress tied at the neck has it.
            import toon_dresses
            top.waist_at = toon_dresses.drawn_on(look, toon_dresses.DRESSES["dress"]["female"])[3]
        waist = top.waist_at - BELTED - how["band"][0]
    elif top and top.hem < waist:
        # Under a top that hangs out one sees no band: it goes on up under that.
        how = {**how, "band": None}
    body, hem, fork = drawn(look, how, waist)
    across, rows = how["across"], max(int(np.ceil((waist - hem) / how["step"])), 4)
    cloth = Cloth()
    front = cloth.piece("front", np.full((rows + 1, across + 1), -1))
    shared = np.full((rows + 1, across + 1), -1)
    shared[:, 0], shared[:, -1] = front[:, -1], front[:, 0]
    back = cloth.piece("back", shared)
    cloth.pair(front, front[:, ::-1])
    cloth.pair(back, back[:, ::-1])
    for grid, first in ((front, -np.pi / 2), (back, np.pi / 2)):
        for row in range(rows + 1):
            cloth.at[grid[row]] = even_steps(body.at(hem + (waist - hem) * row / rows, np.linspace(first, first + np.pi, 260)), across + 1)
    cloth.mirrored()
    m = SimpleNamespace(front=front, back=back, left=front, right=back, trunk=None, waist=waist, crotch=np.array([0.0, 0.0, fork]), hem=hem, skin=look.skin, body=body, short=True, whole=True, edges={},
                        lift=lambda angle: np.zeros(np.shape(angle)))
    m.stands = cloth.at.copy()
    # (The weights are what the two sides have in common, the folds are its own on either side: those only say how far the cloth has to come down.)
    m.folds, way = falling(body, m.stands, hem, waist, np.clip(0.55 + (how.get("wider") or 0.0), 0.3, 1.2)) if how.get("belted") else hanging(body, m.stands, hem, waist, 1 - 0.6 * np.clip(how.get("wider") or 0.0, 0, 1))
    m.follow = hung_on_both(cloth, look, m.stands, m.stands + m.folds[:, None] * way)
    m.stands = m.stands + m.folds[:, None] * way
    if how.get("belted"):
        m.stands += calmed(body, m.stands, (front, back), hem, waist)[:, None] * way
    if how.get("belted"):
        # Where it falls outwards it hangs a little lower: the hem is a soft line and no cut.
        m.stands[:, 2] -= 0.12 * m.folds * eased((waist - m.stands[:, 2]) / (waist - hem))
    cloth.at = at_rest(m.stands, m.follow, look, toon_legs.INWARD)
    ring, above = (np.concatenate([front[row], back[row, 1:]]) for row in (0, 1))
    turned_in(cloth, "hem", ring, above, how["thick"], how["folded"])
    if how.get("belted"):
        cloth.plain["hem"] = "hem"
    lined(cloth, m, fork)
    floored(cloth, m, look, draped=bool(how.get("draped")))
    m.follow = np.concatenate([m.follow, np.zeros((len(cloth.at) - len(m.follow), m.follow.shape[1]))])
    # (Laid flat as it hangs on who stands. As it lies at rest, its cloth is pushed together between the legs, and the squares of a check were drawn out into wedges there.)
    rest, cloth.at = cloth.at, cloth.at.copy()
    cloth.at[:len(m.stands)] = m.stands
    flattened(cloth, ("front", "back"), {"front": UP, "back": UP}, ring, {"front": across // 2, "back": across // 2})
    # (And as wide in every row as the cloth is there: threads that hang straight have no room in the walls of the folds, and one white thread was drawn out there to a wedge as wide as a finger.)
    for name in ("front", "back"):
        grid, uv = cloth.pieces[name].grid, cloth.pieces[name].uv
        along = np.concatenate([np.zeros((len(grid), 1)), np.cumsum(np.linalg.norm(np.diff(cloth.at[grid], axis=1), axis=2), axis=1)], axis=1)
        uv[..., 0] = np.sign(uv[0, -1, 0] - uv[0, 0, 0]) * (along - along[:, across // 2][:, None])
    cloth.at = rest
    m.open, m.hem_low = [ring], cloth.at[ring, 2].min()
    if how.get("band"):
        m.trunk = trunk_of(look, body, waist, how["band"][0])
        if how.get("belted"):
            # Over a belly the belt lies on the edge of the skirt and goes in to the waist from there.
            m.trunk.radius = np.maximum(m.trunk.radius, body.far(np.full(len(ANGLES), waist - 0.002), ANGLES)[None] - 0.0055 - 0.55 * np.maximum(m.trunk.heights - waist, 0)[:, None])
        m.under_edge = lambda points: waist + how["band"][0] - points[:, 2]
        m.open.append(belted(cloth, m, how) if how.get("belted") else toon_legs.banded(cloth, m, how))
    m.gives = given(look, m, how)
    return cloth, m


# The belt of a dress: how thick it is, how far it lies off the bodice (metres), and where its buckle sits (degrees from the middle in front, to the left of who wears it).
BELT = (0.0023, 0.0008)


def belted(cloth, m, how):
    """The belt of a dress: a flat strap that lies round the waist on bodice and skirt, with a buckle in front and its end led on over it. Gives its inner edge. (As an elastic it was a ring as thick as a finger that
    stood out from the waist all round.)"""
    high, (thick, air) = how["band"][0], BELT
    ring = np.concatenate([m.left[-1], m.right[-1][1:]])
    angle = m.trunk.angle(cloth.at[ring])
    # What it lies on: the waist itself, drawn in with a bodice between the two (`tucked_in` takes that along), and at the lower edge the skirt; between its edges a strap is straight, and it goes over the
    # hollows of the round. (Only the forms of a waist, no folds.)
    span = lambda far: np.interp(angle, ANGLES, softened(np.interp(ANGLES, angle, far, period=2 * np.pi)[None], 6.0)[0], period=2 * np.pi)
    waist = lambda up: m.trunk.far(np.full(len(angle), m.waist + up * high), angle) + 0.0030
    lower = np.maximum(np.linalg.norm((cloth.at[ring] - m.body.origin) * (1, 1, 0), axis=1), waist(0.0)) + air
    lower, upper = span(lower), span(np.maximum(waist(1.0), 2 * waist(0.5) - lower) + air)
    way = unit((cloth.at[ring] - m.body.origin) * (1, 1, 0))
    place = lambda up, off: m.body.origin * (1, 1, 0) + (lower + (upper - lower) * up + off)[:, None] * way + (m.waist + up * high) * UP
    rows = [place(up, off) for up, off in ((-0.02, 0.2 * thick), (0.03, 0.9 * thick), (0.14, thick), (0.86, thick), (0.97, 0.9 * thick), (1.0, 0.2 * thick), (0.97, -0.0050), (0.70, -0.0070))]
    grid = np.full((len(rows) + 1, len(ring)), -1)
    grid[0] = ring
    grid[:, :-1] = cloth.piece("band", grid[:, :-1])
    grid[:, -1] = grid[:, 0]
    cloth.piece("band", grid)
    cloth.at[grid[1:]] = np.stack(rows)
    cloth.at[grid[1:, -1]] = cloth.at[grid[1:, 0]]
    rolled(cloth, "band")
    m.strap = grid
    buckled(cloth, m, high, thick)
    return grid[6]


def buckled(cloth, m, high, thick):
    """The buckle in front: a frame that stands a little higher than the belt is, with its tongue; and the end of the belt, that comes out of it, lies over the belt and ends in a point."""
    surface = SimpleNamespace(points=cloth.at.copy(), triangles=cloth.triangles("band"))
    middle = float(np.mean(cloth.at[m.strap[3]][:, 0]))
    lie = lambda x, up, off: met_from_the_front(surface, x + middle, m.waist + np.clip(up, 0.16, 0.84) * high) * (1, 1, 0) + (m.waist + up * high)[:, None] * UP + np.stack([0 * x, -off, 0 * x], axis=1)
    # The end of the belt: to the left of who wears it.
    share = np.linspace(0, 1, 9)
    x = -0.004 + 0.066 * share
    half = 0.42 * np.minimum(1, (1.02 - share) / 0.16) ** 0.7
    rows = [lie(x, 0.5 + side * half, np.full(9, off)) for side, off in ((-1, -0.0010), (-0.97, 0.0022), (0.97, 0.0022), (1, -0.0010))]
    end = cloth.piece("band end", np.full((4, 9), -1))
    cloth.at[end] = np.stack(rows)
    if cloth.normals("band end")[end[1:3]].mean(axis=(0, 1))[1] > 0:
        cloth.at[end] = cloth.at[end][::-1]
    rolled(cloth, "band end")
    # The frame, a rounded square.
    turn = np.linspace(0, 2 * np.pi, 25)
    round_ = lambda values: np.sign(values) * np.abs(values) ** 0.45
    frame = lie(0.0195 * round_(np.cos(turn)), 0.5 + 0.60 * round_(np.sin(turn)), np.full(25, 0.0042))
    toon_legs.tube(cloth, "buckle", frame, np.tile((0.0, -1.0, 0.0), (25, 1)), 0.0024, sides=6)
    tongue = lie(np.linspace(-0.0195, 0.0200, 5), np.full(5, 0.5), np.array([0.0042, 0.0052, 0.0050, 0.0048, 0.0060]))
    toon_legs.tube(cloth, "buckle tongue", tongue, np.tile((0.0, -1.0, 0.0), (5, 1)), 0.0014, sides=5)
    for name in ("buckle", "buckle tongue"):
        cloth.plain[name] = "button"


def tucked_in(top, m, cloth, cut, high=0.040, under=0.30):
    """The bodice of a dress (its `Cloth`, its cut) goes in under the belt of its skirt (`cloth`, `cut`), and comes out of that softly: it is one dress and not a top over a skirt. Under the belt only the
    share `under` of its length is left: down to the seat it came out through the skirt."""
    band = cloth.at[np.unique(cloth.pieces["band"].grid)][:, 2]
    edge, start = band.max(), band.min() + 0.006
    top.at[:, 2] = np.where(top.at[:, 2] < start, start + under * (top.at[:, 2] - start), top.at[:, 2])
    levels = np.arange(top.at[np.unique(m.front)][:, 2].min() - 0.03, edge + high + 0.01, 0.004)
    ring = lambda surface, *names: filled(rounds(SimpleNamespace(points=surface.at, triangles=surface.triangles(*names)), m.body.origin, m.body.axes, levels))
    own, over = ring(top, "front", "back"), ring(cloth, "front", "back", "band")
    over[levels > edge - 0.004] = over[np.flatnonzero(levels <= edge - 0.004)[-1]]
    much = 1 - eased((levels - edge + 0.002) / high)[:, None]
    move = Rounds(m.body.origin, m.body.axes, levels, much * np.minimum(over - (BELT[0] + 0.0020) - own, 0))
    some = np.unique(np.concatenate([piece.grid.ravel() for name, piece in top.pieces.items()]))
    some = some[(some >= 0)]
    some = some[top.at[some, 2] < levels[-1]]
    places = top.at[some]
    top.at[some] += move.far(m.body.height(places), m.body.angle(places))[:, None] * unit((places - m.body.origin) * (1, 1, 0))


def trunk_of(look, body, waist, high):
    """The rounds of the bare waist, for the band to lie on."""
    trunk = look.skin.weights[:, [bone in ("Hips", "Spine", "Spine1", "Spine2") or bone.endswith("UpLeg") for bone in look.bones]].sum(axis=1) > 0.6
    levels = np.arange(waist - 0.03, waist + high + 0.03, 0.006)
    met = rounds(SimpleNamespace(points=look.skin.points, triangles=look.skin.triangles[trunk[look.skin.triangles].all(axis=1)]), body.origin, body.axes, levels)
    return Rounds(body.origin, body.axes, levels, spanned(softened(filled(met), 5.0, 1.0, even=False)))


def hung_on_both(cloth, look, stands, folded=None):
    """The weights of the skirt, drawn at `stands` and with its folds at `folded`: from the hips down it goes with the thighs under it, and what hangs between them half with each."""
    skin, joint = look.skin, look.joints["LeftUpLeg"][2]
    words = [bone in ("Hips", "Spine") or bone.endswith(("UpLeg", "Leg")) for bone in look.bones]
    lower = skin.weights[:, words].sum(axis=1) > 0.7
    body = SimpleNamespace(points=standing(skin.points, skin.weights, look, toon_legs.INWARD), triangles=skin.triangles[lower[skin.triangles].all(axis=1)])
    triangle, shares, foot = near(stands, body, 8)
    own = (shares[:, :, None] * (skin.weights * words)[body.triangles[triangle]]).sum(axis=1)
    own /= np.maximum(own.sum(axis=1, keepdims=True), 1e-9)
    # (The hips turn the thighs in a walk: as high as their joints the cloth is still theirs.)
    hips = np.zeros(len(look.bones))
    hips[look.bones.index("Hips")] = 1
    share = eased((joint + HIPS[0] - stands[:, 2]) / HIPS[1])[:, None]
    follow, edges = (1 - share) * hips + share * own, cloth.edges("front", "back")
    # (Less where it lies on the skin: what lies on a thigh goes with it, or the thigh of a long stride comes out through a straight skirt.)
    loose = share * (0.25 + 0.75 * eased((np.linalg.norm(stands - foot, axis=1) - 0.008) / 0.030))[:, None]
    for _ in range(BETWEEN):
        follow = follow + 0.5 * loose * (cloth.mean(follow, edges) - follow)
    # Where it hangs free of them, down at the hem, it is one sheet that the two thighs draw out between them: with each part still tied to its own thigh the hem of a long stride was drawn to a corner behind the leg.
    # (Behind them. In front the thigh that goes forward carries it: evened out there too, that thigh came through a straight skirt.)
    fore = eased((foot[:, 1] - stands[:, 1]) / 0.030)
    free = SPANS * share * eased((np.linalg.norm(stands - foot, axis=1) - FREE[0] - FREE[3] * fore) / FREE[1])[:, None]
    for _ in range(FREE[2]):
        follow = follow + 0.5 * free * (cloth.mean(follow, edges) - follow)
    follow = laid_down(follow, stands if folded is None else folded, look, body.points, share[:, 0], lambda values: cloth.mean(values, edges))
    follow = strongest(follow)
    # The right side as the left.
    mirror = [look.bones.index(bone.replace("Left", "*").replace("Right", "Left").replace("*", "Right")) for bone in look.bones]
    for name in ("front", "back"):
        grid = cloth.pieces[name].grid
        follow[grid] = (follow[grid] + follow[grid[:, ::-1]][:, :, mirror]) / 2
    return in_pairs(follow, mirror)


def laid_down(follow, stands, look, points, share, mean, evened=18):
    """The weights with which cloth that stands off the thighs comes down on them as they are lifted, and falls beside them. As stiff as the thigh it was a bell on who sat, and one looked in at its mouth: what stood
    off in front of a thigh stood as far over it. A part of it that stays with the hips lets it down, the more the farther it stands off and just so much that it lies on a thigh that is level; between the two and
    beside them it goes deeper. And the cloth behind, that hung under the seat, is held up by a part that goes with the shins."""
    names, out = look.bones, follow.copy()
    hip, knee = (standing(look.joints[bone][None], np.eye(len(names))[[names.index(bone)]], look, toon_legs.INWARD)[0] for bone in ("LeftUpLeg", "LeftLeg"))
    thigh = points[look.skin.weights[:, [names.index("LeftUpLeg"), names.index("LeftLeg")]].sum(axis=1) > 0.9]
    # The thigh as a round at every level: its middle and how thick it is.
    slices = [(level, thigh[np.abs(thigh[:, 2] - level) < 0.025]) for level in np.linspace(knee[2], hip[2], 14)]
    slices = np.array([(level, *(one.min(axis=0) + one.max(axis=0))[:2] / 2, np.ptp(one[:, 1]) / 2) for level, one in slices if len(one) > 12])
    x, y, half = (np.interp(stands[:, 2], slices[:, 0], some) for some in slices[:, 1:].T)
    aside = (np.abs(stands[:, 0]) - x) / half
    # How far before its middle the cloth may lie, by where it is: on the round of the thigh, a little deep between the two, and down to the middle of it beside.
    lies = half * np.maximum(np.sqrt(np.clip(1 - np.where(aside < 0, 0.80 * aside, aside) ** 2, 0, 1)), np.where(aside < 0, BETWEEN_THIGHS, 0.0)) + 0.014
    down, up = hip[2] - stands[:, 2], np.maximum(stands[:, 2] - knee[2], 0)
    off = y - stands[:, 1]
    fore = np.maximum(off - lies, 0) / np.maximum(np.abs(off) + down, 0.05)
    beside = BESIDE * eased((aside - 0.6) / 1.4) * eased((off + 1.2 * half) / (1.8 * half))
    behind = np.maximum(-off - lies - 0.010, 0) / np.maximum(np.abs(off) + up, 0.05)
    stay = (np.clip(np.maximum(fore, beside), 0, 0.5) * eased((down - 0.04) / 0.12) * share)[:, None]
    held = (np.clip(behind, 0, 0.55) * eased((0.95 * (hip[2] - knee[2]) - up) / 0.12) * share)[:, None]
    for _ in range(evened):
        stay, held = (some + 0.5 * (mean(some) - some) for some in (stay, held))
    # (Nothing of either where the other is all: four bones hold a place, and where a fifth had a trace of it one of the four was left out and the hem there stood out in a thorn.)
    stay, held = (some * eased((some - 0.010) / 0.050) for some in (stay, held))
    legs, hips = [names.index(side + "Leg") for side in ("Left", "Right")], names.index("Hips")
    thighs = [names.index(side + "UpLeg") for side in ("Left", "Right")]
    out = (1 - stay - held) * follow
    out[:, hips] += stay[:, 0]
    # (With the shin of that leg whose thigh it hangs on.)
    of = follow[:, thighs] + follow[:, legs] + 1e-9
    out[:, legs] += held * of / of.sum(axis=1, keepdims=True)
    # Four bones hold a place. Where both thighs do there is room for the hips or for the shins, never for both: what the two have in common goes to the thighs, so that the one ends where the other begins. (Left out
    # all at once, the one of them that was less made a thorn in the middle of the back.)
    both = eased(out[:, thighs].min(axis=1) / 0.04)
    shins = out[:, legs].sum(axis=1)
    common = np.minimum(out[:, hips], shins) * both
    out[:, hips] -= common
    out[:, legs] *= (1 - common / np.maximum(shins, 1e-9))[:, None]
    out[:, thighs] += 2 * common[:, None] * out[:, thighs] / np.maximum(out[:, thighs].sum(axis=1, keepdims=True), 1e-9)
    return out


def in_pairs(follow, mirror, most=4):
    """Of the weights of each place the strongest `most`, a bone of the left always with that of the right: in the middle both have the same, and where one of them was left out by chance the cloth between the
    legs stood a finger off to one side, a row lower to the other, and folded over itself."""
    pairs = np.array(sorted({(min(bone, twin), max(bone, twin)) for bone, twin in enumerate(mirror)}))
    held = np.where(pairs[:, 0] == pairs[:, 1], 0.5, 1.0) * (follow[:, pairs[:, 0]] + follow[:, pairs[:, 1]])
    many = (follow[:, pairs[:, 0]] > 0) * 1 + ((follow[:, pairs[:, 1]] > 0) & (pairs[:, 0] != pairs[:, 1]))
    order, out, room, every = np.argsort(-held, axis=1, kind="stable"), np.zeros(follow.shape), np.full(len(follow), most), np.arange(len(follow))
    for pair in order.T:
        taken = (many[every, pair] > 0) & (many[every, pair] <= room)
        room = room - taken * many[every, pair]
        for bone in pairs[pair].T:
            out[every[taken], bone[taken]] = follow[every[taken], bone[taken]]
    return out / np.maximum(out.sum(axis=1, keepdims=True), 1e-9)


def at_rest(places, follow, look, inward=2.5):
    """Where places have to lie at rest to be there when the person stands (`inward`: as in `standing`)."""
    out = places.copy()
    for _ in range(12):
        out += places - standing(out, follow, look, inward)
    return out


def lined(cloth, m, fork, off=0.0080, every=2):
    """The inside, from the hem up to the fork: every second thread of the cloth (in deep folds each: over one of those a longer step cut through the cloth and showed as a
    white wedge at the hem), a little farther in and seen from within."""
    rows = [row for row in range(0, len(m.front), 2) if cloth.at[m.front[row, 0], 2] < fork + 0.03]
    normals = cloth.normals("front", "back")
    for name in ("front", "back"):
        wall = cloth.pieces[name].grid[rows][:, ::-every]
        grid = cloth.piece(f"{name} inside", np.full(wall.shape, -1))
        # (Down there it stays off the hem folded in, or the one came through the other in dark teeth.)
        cloth.at[grid] = cloth.at[wall] - (off + 0.0034 * (np.arange(len(rows)) < 2)[:, None, None]) * normals[wall] + (np.arange(len(rows)) == 0)[:, None, None] * 0.0030 * UP
        cloth.hidden.add(f"{name} inside")
        cloth.plain[f"{name} inside"] = "cloth"
    m.inside = {name: (cloth.pieces[f"{name} inside"].grid, cloth.pieces[name].grid[rows][:, ::-every]) for name in ("front", "back")}


def floored(cloth, m, look, over=0.020, steps=4, draped=False):
    """A dark sheet across the inside, from the front to the back a little over the hem, that the legs go through. Of who stands nobody sees it; of who sits the front lies on the thighs and the back hangs under
    them, and between the two one looked in from the front as far as the seat: there this sheet hangs then."""
    half = m.front.shape[1] // 2
    row = int(np.argmin(np.abs(m.stands[m.front[:, half], 2] - m.stands[m.front[0, half], 2] - over)))
    ahead, behind = m.front[row], m.back[row][::-1]
    share = np.linspace(0, 1, steps + 1)[:, None, None]
    # (A trifle narrower than the skirt, that its edge does not come through that.)
    places, follow = ((1 - share) * of[ahead] + share * of[behind] for of in (m.stands, m.follow))
    middle = places.mean(axis=(0, 1))
    places = middle + (places - middle) * ((0.90, 0.89, 1) if draped else (0.94, 0.91, 1))
    follow = strongest(follow.reshape(-1, follow.shape[2]))
    grid = cloth.piece("floor inside", np.full(places.shape[:2], -1))
    cloth.at[grid] = at_rest(places.reshape(-1, 3), follow, look, toon_legs.INWARD).reshape(places.shape)
    if cloth.normals("floor inside")[grid].mean(axis=(0, 1))[2] > 0:
        # Turned about: it is seen from below.
        grid = cloth.piece("floor inside", grid[::-1])
        follow = follow.reshape(places.shape[:2] + (-1,))[::-1].reshape(follow.shape)
    cloth.hidden.add("floor inside")
    cloth.plain["floor inside"] = "floor"
    m.floor = grid.ravel(), follow


def given(look, m, how):
    """The skin that goes in under it however far it stands out: of hips and thighs from well over the hem up to the band."""
    at, words = look.skin.points, [bone in ("Hips", "Spine", "Spine1") or bone.endswith("UpLeg") for bone in look.bones]
    over = m.waist + (how["band"][0] - 0.015 if how.get("band") else 0.015)
    return (look.skin.weights[:, words].sum(axis=1) > 0.6) & (at[:, 2] > max(m.hem + 0.03, m.crotch[2] - 0.02)) & (at[:, 2] < over)


def goes(cloth, m, look, follow):
    """The weights of the skirt as it was cut by them; the folded hem, the lining and the band as the cloth they lie on."""
    # (The band is sewn on after the rest is hung, and so has no place among those weights; the edge it is sewn to it has in common with the skirt.)
    out = strongest(follow.copy())
    out[:len(m.stands)] = m.follow[:len(m.stands)]
    hem = cloth.pieces["hem"].grid
    out[hem[:3]] = out[hem[3]]
    for grid, wall in m.inside.values():
        out[grid] = out[wall]
    out[m.floor[0]] = m.floor[1]
    if hasattr(m, "strap"):
        # The belt goes as the edge it is sewn to, and the buckle does not bend.
        out[m.strap[1:]] = out[m.strap[0]]
        middle = out[m.strap[0][np.abs(cloth.at[m.strap[0]][:, 0] - cloth.at[cloth.pieces["buckle"].grid][..., 0].mean()) + 1e3 * (cloth.at[m.strap[0]][:, 1] > cloth.at[m.strap[0]][:, 1].mean()) < 0.03]].mean(axis=0)
        for name in ("buckle", "buckle tongue", "band end"):
            out[np.unique(cloth.pieces[name].grid)] = middle
        out = strongest(out)
    return out


# ---- paint

# How far up the slit behind goes, as a share of the way to the waist; and how much of the height of its folds is counted for their shade.
VENT, SHADED = 0.26, 0.30


def paint_skirt(sheet, cloth, m, how, colours, denim=False):
    """Its cloth, plain or with a pattern all over it: the side seams, the hem sewn up, the band; of denim with the paler places and the thread, a fly and two pockets in front."""
    weave = (how["pattern"], colours, how)
    for name in ("front", "back"):
        part = sheet.part(name)
        sheet.colour[part.box] = weave_on(sheet, cloth, m, part, weave)
    if denim:
        worn, thread = (np.array(colours[word], np.float32) / 255 for word in ("worn", "thread"))
    ground = said(colours, "cloth")[0]
    # How far each place is over the hem, along its thread, on who stands.
    along = np.zeros((len(cloth.at), 1))
    for grid in (m.front, m.back):
        gone = np.concatenate([np.zeros((1, grid.shape[1])), np.cumsum(np.linalg.norm(np.diff(m.stands[grid], axis=0), axis=2), axis=0)])
        along[grid.ravel(), 0] = gone.ravel()
    high, along = gone.mean(axis=1), spread(sheet, along, 1, ("front", "back"))[0][..., 0]
    # The folds are in the cloth itself; the shade in their hollows is painted from the same table.
    folds = np.concatenate([m.folds, np.zeros(len(cloth.at) - len(m.folds))])
    sheet.relief += (0.45 if how.get("belted") else 1.0) * SHADED * spread(sheet, folds[:, None], 1, ("front", "back"))[0][..., 0]
    for name in ("front", "back"):
        part, uv = sheet.part(name), cloth.pieces[name].uv
        over_hem = along[part.box]
        if denim:
            # Worn over the thighs and the seat.
            middle, half = 0.0, 0.5 * np.ptp(uv[..., 0])
            high = (part.v - uv[..., 1].min()) / max(np.ptp(uv[..., 1]), 1e-6)
            pale = 0.75 * np.exp(-0.5 * (((np.abs(part.u - middle) - 0.45 * half) / (0.30 * half)) ** 2 + ((high - 0.55) / 0.26) ** 2))
            sheet.colour[part.box] = sheet.colour[part.box] + pale[..., None] * (worn - sheet.colour[part.box])
        for share, long, much in TUCKS[name] if how.get("belted") else ():
            # (Each runs along the threads, deep at the belt and out into nothing, with a soft swell on the one side of it.)
            middle = np.interp(part.v, uv[:, 0, 1], uv[:, :, 0] @ np.maximum(1 - np.abs(np.arange(uv.shape[1]) - share * (uv.shape[1] - 1)), 0))
            fades = much * eased((long - (uv[-1, 0, 1] - part.v)) / long)
            beside = (part.u - middle) / 0.0030
            sheet.bump[part.box] += (0.0011 * fades * (0.8 * np.exp(-0.5 * ((beside - 2.0) / 1.3) ** 2) - np.exp(-0.5 * beside ** 2))).astype(np.float32)
            sheet.colour[part.box] *= (1 - 0.20 * fades * np.exp(-0.5 * (beside / 1.2) ** 2))[..., None].astype(np.float32)
        for column in (0, -1):
            seam_on(sheet, part, uv[:, column], 0.0014, 0.0028, colour_deep=0.26)
        if name == "back" and not denim:
            # It is sewn down the middle behind, and open at the foot of that seam, so that one can walk: the one side lies over the other there.
            seam_on(sheet, part, uv[:, uv.shape[1] // 2], 0.0012, 0.0026, colour_deep=0.24)
            vent = (over_hem < VENT * high[-1]) & (part.v > uv[0, :, 1].min() - 0.02)
            beside = part.u - uv[0, uv.shape[1] // 2, 0]
            sheet.bump[part.box] += (0.0014 * vent * eased(beside / 0.0015 + 0.5) * eased((0.034 - beside) / 0.030)).astype(np.float32)
            sheet.colour[part.box] *= (1 - 0.22 * vent * (beside < 0) * eased(1 + beside / 0.010))[..., None].astype(np.float32)
        # (As far over the hem everywhere, along the threads: on the map the cloth between the legs, that is drawn wide at rest, lies otherwise than beside them.)
        line = over_hem - how["folded"] + 0.003
        for apart in ((0.0, 0.006) if denim else (0.0,)):
            if how.get("belted"):
                break
            near_ = np.exp(-0.5 * ((line - apart) / (0.0010 if denim else 0.0016)) ** 2)[..., None].astype(np.float32)
            sheet.bump[part.box] -= 0.0005 * near_[..., 0]
            sheet.colour[part.box] = sheet.colour[part.box] + near_ * ((thread if denim else 0.95 * sheet.colour[part.box]) - sheet.colour[part.box]) * (0.7 if denim else 1.0)
        if how.get("belted") and how.get("blind"):
            # Of one for the evening the hem is sewn from within: one sees the step of the cloth folded in, and no thread.
            tone = 0.72 * ground
            sheet.bump[part.box] += (0.0006 * eased(-line / 0.004 + 0.5)).astype(np.float32)
            sheet.colour[part.box] *= (1 - 0.10 * np.exp(-0.5 * (line / 0.0022) ** 2))[..., None].astype(np.float32)
        elif how.get("belted"):
            # The hem of a dress: the edge is bound with a narrow strip in the tone of its belt, and over it the cloth folded in is sewn down, a step and a row of stitches one sees.
            tone = next((np.array(colours[word], np.float32) / 255 for word in ("trim", "band") if word in colours), 0.6 * ground)
            strip = over_hem - 0.0060
            sheet.colour[part.box] = mixed(sheet.colour[part.box], tone, cover(strip, 2 * part.px))
            sheet.colour[part.box] *= (1 - 0.30 * np.where(strip > 0, np.exp(-np.maximum(strip, 0) / 0.0022), 0))[..., None].astype(np.float32)
            sheet.bump[part.box] += (0.0009 * cover(strip, 3 * part.px) + 0.0007 * cover(line, 3 * part.px)).astype(np.float32)
            thread = cover(np.abs(line + 0.0016) - 0.0006, part.px) * cover(np.abs((part.u % 0.0062) - 0.0031) - 0.0022, part.px)
            sheet.colour[part.box] = mixed(sheet.colour[part.box] * (1 - 0.22 * np.exp(-0.5 * (line / 0.0016) ** 2))[..., None].astype(np.float32), tone, 0.8 * thread)
    if "hem" in sheet.plain:
        # (The strip goes round the edge: left in the cloth, the lip of it was a white line under a check.)
        x, y = sheet.plain["hem"]
        sheet.colour[y - 5:y + 20, x - 5:x + 20] = 0.9 * tone
    if denim:
        part, uv = sheet.part("front"), cloth.pieces["front"].uv
        top, column = uv[-1, :, 1].mean(), uv.shape[1] // 2
        place = uv[:, column, 0].mean()
        seam_on(sheet, part, np.array([(place, top), (place, top - 0.135)]), 0.0009, 0.0020, colour_deep=0.35)
        half = 0.5 * np.ptp(uv[-1, :, 0])
        for side in (1, -1):
            pocket = np.array([(place + side * share * half, top - down) for share, down in ((0.52, 0.0), (0.58, 0.040), (0.72, 0.062), (0.985, 0.070))])
            seam_on(sheet, part, pocket, 0.0012, 0.0022, colour_deep=0.45)
            stitch(sheet, part, pocket - (0, 0.006), thread)
    if "cloth" in sheet.plain:
        # The inside, where hardly any light comes: less and less from the hem up. (Dark all over, a black hole opened between the knees of who sits.)
        x, y = sheet.plain["cloth"]
        sheet.colour[y - 5:y + 20, x - 5:x + 20] = (np.interp(np.arange(-5, 20), (0, 5, 12), (0.66, 0.50, 0.40))[:, None, None] * ground).astype(np.float32)
    if "floor" in sheet.plain:
        # The sheet between the thighs of who sits: one dark tone, that one takes for shade and looks no farther. (As light as the lining it was the far side of a bell one looked into.)
        x, y = sheet.plain["floor"]
        sheet.colour[y - 5:y + 20, x - 5:x + 20] = (FLOOR * ground).astype(np.float32)
    if "band" in cloth.pieces:
        band = sheet.part("band")
        sheet.colour[band.box] = np.array(colours["band"], np.float32) / 255 if "band" in colours else 0.97 * ground
    if "band end" in cloth.pieces:
        for name in ("band", "band end"):
            part, uv = sheet.part(name), cloth.pieces[name].uv
            low, high = (uv[2, 0, 1], uv[5, 0, 1]) if name == "band" else (uv[0, 0, 1], uv[-1, 0, 1])
            sheet.colour[part.box] = np.array(colours["band"], np.float32) / 255 if "band" in colours else 0.80 * ground
            # Sewn along both edges, thread by thread.
            for line in (low + 0.0040, high - 0.0040):
                far = np.exp(-0.5 * ((part.v - line) / 0.0008) ** 2) * (0.55 + 0.45 * np.cos(2 * np.pi * part.u / 0.006))
                sheet.bump[part.box] -= (0.0005 * far).astype(np.float32)
                sheet.colour[part.box] *= (1 + 0.28 * far)[..., None].astype(np.float32)
        if name == "band end":
            # Its holes.
            for hole in (0.030, 0.043):
                sheet.colour[part.box] *= (1 - 0.75 * (np.hypot(part.u - hole, part.v - uv[..., 1].mean()) < 0.0016))[..., None].astype(np.float32)
    elif "band" in cloth.pieces:
        v = (band.v - band.v.min()) / max(np.ptp(band.v), 1e-6)
        edge = np.exp(-0.5 * ((v - 0.06) / 0.025) ** 2)
        sheet.bump[band.box] -= (0.0008 * edge).astype(np.float32)
        sheet.colour[band.box] *= (1 - 0.18 * edge)[..., None].astype(np.float32)


def stitch(sheet, part, line, colour, wide=0.0007):
    """A row of thread along a line on the map."""
    far = np.full(part.u.shape, 1.0)
    places = np.stack([part.u, part.v], axis=-1)
    for one, two in zip(line[:-1], line[1:]):
        way = two - one
        share = np.clip(((places - one) @ way) / (way @ way), 0, 1)
        far = np.minimum(far, np.linalg.norm(places - one - share[..., None] * way, axis=-1))
    there = (0.75 * np.exp(-0.5 * (far / wide) ** 2))[..., None].astype(np.float32)
    sheet.colour[part.box] = sheet.colour[part.box] + there * (colour - sheet.colour[part.box])


def paint_denim(sheet, cloth, m, how, colours):
    paint_skirt(sheet, cloth, m, {**how, "pattern": "plain"}, colours, denim=True)


KINDS = {
    "skirt": SimpleNamespace(how=SKIRTS["skirt"], cut=skirt, goes=goes, sewn=True, colours=("cloth",), patterns={
        **{name: SimpleNamespace(paint=paint_skirt, colours=names, may=("band", "button", "trim"), rough=0.97, hollow=0.30, back=0.4) for name, names in ALL_OVER.items()},
        "denim": SimpleNamespace(paint=paint_denim, colours=("worn", "thread"), rough=0.90, hollow=0.26, back=0.4)}),
}
