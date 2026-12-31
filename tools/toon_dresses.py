"""
    License information: data/licenses/makehuman_license.txt

    The dress the women of Rio wear at home: two broad soft bands rise from the bust, are tied before the throat and go round the neck; the bodice lies on the chest in fine upright folds; the waist is
    taken in, and a knot a little under it draws the cloth in folds up to the bust and out to the hips; and from there a straight short skirt lies on the hips and ends at the middle of the thigh. The cut comes out of the body that wears it.

    Up to under the arms it is two pieces, "front" and "back", in level rows round the trunk. From there on the front goes on alone between two edges that run up over the chest to the
    knot, and its threads are drawn together with them: the folds fall along the threads, as those of gathered cloth do. A band lies along each of the edges, a strap goes round the neck, and two knots hold it all.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toon_tailor import (  # noqa: E402
    FLIP, UP, Cloth, Rounds, axes_of, bent, cover, creased, eased, even_steps, far_from, filled, laid_on, larger, met_from_the_front, mixed, near, off_skin, over_skin, rolled, rounds, seam_on, softened,
    spanned, stands_at, strongest, turned_in, unit)
from toon_tops import ALL_OVER, all_round, hanging, lay_top, measured, neck_rounds, pressed, said, weave_on, without_arms  # noqa: E402

# The measures: `across`, `low` and `high` the threads round half of the trunk, the rows up to under the arms and those from there to the knot; `hem_at` and `knot_at` the heights of the
# hem and of the knot at the neck, `waist_in` between which the waist is looked for (shares of the height of the body); `under_arm` how far under the armpit the edge lies (metres).
# `knot_up`: how high the knot is at the least, a share of the way from under the arms to the throat.
# `edge` is the way of the upper edge on one side, from the knot down to under the arm: (aside, a share of half the chest; down, a share of the way). `air` is how far the cloth lies off
# the skin, `loose` how much of the way from the chest to the waist it falls straight, in front, at the sides and behind. `knots` are half as wide, deep and high as each is (metres);
# `flare` how far the skirt goes out on its way down from the hips, metres a metre (at rest the thighs are apart, and as they close it comes in by half of that), `waves` how many
# soft folds it falls in and how far they stand out at the hem.
# `bands`: half as wide as each of the two over the chest is at the bust and at the knot, and how thick (metres).
# `strap` how wide it is half beside the knot and round the neck, how thick, and how high it lies against the seam of a collar, at the sides and behind: under it, over the collar bones and round the root of the neck.
# (Up the neck it filled that from the chest to the jaw, as did the knot before the throat, and she had no neck.)
DRESSES = {
    "dress": {
        "female": dict(across=32, low=22, high=9, hem_at=0.408, knot_at=0.740, knot_up=0.60, waist_in=(0.590, 0.648), under_arm=0.016, air=0.0040, thick=0.0032, folded=0.018, loose=(0.25, 0.0, 0.15),
                       edge=((0.07, 0.0), (0.40, 0.18), (0.66, 0.45), (0.86, 0.76)), knots=((0.0175, 0.0125, 0.0150), (0.0230, 0.0120, 0.0205)), strap=(0.0080, 0.0088, 0.0058, -0.034, -0.040), bands=(0.0250, 0.0085, 0.0070),
                       skirt_air=0.006, flare=0.0, waves=(9, 0.0030)),
    },
}
# The folds, as `toon_tops.pressed` wants them, on the grid of the front (columns to the right, rows from the hem up to the knot): from the knot at the neck down over the chest; like rays from the one under the
# waist up to the bust and out to the hips. "pulled": tight where the knot holds them, wide and flat farther on.
GATHERS = [
    *(("front", [(u, 0.985), (u, 0.880), (u, 0.760)], 0.0044, 0.0052, "pulled") for u in (0.560, 0.640, 0.730)),
    ("front", [(0.532, 0.447), (0.555, 0.540), (0.570, 0.650)], 0.0078, 0.0062, "pulled"), ("front", [(0.543, 0.446), (0.630, 0.535), (0.665, 0.640)], 0.0081, 0.0064, "pulled"),
    ("front", [(0.551, 0.442), (0.700, 0.510), (0.770, 0.610)], 0.0076, 0.0066, "pulled"), ("front", [(0.552, 0.437), (0.740, 0.475), (0.890, 0.540)], 0.0076, 0.0070, "pulled"),
    ("front", [(0.552, 0.428), (0.740, 0.405), (0.930, 0.390)], 0.0087, 0.0076, "pulled"), ("front", [(0.548, 0.423), (0.690, 0.370), (0.850, 0.325)], 0.0081, 0.0080, "pulled"),
    ("front", [(0.536, 0.420), (0.600, 0.345), (0.670, 0.265)], 0.0065, 0.0084, "pulled"),
    ("back", [(0.030, 0.640), (0.200, 0.610), (0.420, 0.620)], 0.0062, 0.0100, "pulled"), ("back", [(0.030, 0.560), (0.170, 0.560), (0.330, 0.580)], 0.0062, 0.0100, "pulled"),
]
# How far under the waist the knot there sits (metres).
UNDER_WAIST = 0.022
# As high up the front as these have the waist.
WAIST = 0.432
# A bodice that ends at the waist has no knot there: it falls from the chest into the waistband in soft pleats, that part a little towards the bust.
PLEATS = [
    *(("front", [(u, 0.985), (u, 0.880), (u, 0.760)], 0.0042, 0.0052, "pulled") for u in (0.560, 0.640, 0.730)),
    *(("front", [(u, 0.0), (0.5 + 1.16 * (u - 0.5), 0.26), (0.5 + 1.26 * (u - 0.5), 0.46)], 0.0056, 0.0062, "pulled") for u in (0.545, 0.625, 0.705)),
    *(("back", [(u, 0.0), (0.5 + 1.10 * (u - 0.5), 0.30), (0.5 + 1.14 * (u - 0.5), 0.55)], 0.0046, 0.0070, "pulled") for u in (0.570, 0.680)),
]
FINE_PLEATS = [("front", [(u, 0.0), (0.5 + 1.14 * (u - 0.5), 0.20), (0.5 + 1.22 * (u - 0.5), 0.38)], 0.0030, 0.0034, "pulled") for u in (0.583, 0.665, 0.745)]
# Between them, finer ones that only the map has.
FINE = [
    *(("front", [(u, 0.449), (u, 0.560), (u, 0.690)], 0.0036, 0.0030, "pulled") for u in (0.565, 0.625, 0.687, 0.755, 0.828, 0.900)),
    *(("front", [(u, 0.985), (u, 0.880), (u, 0.780)], 0.0034, 0.0028, "pulled") for u in (0.525, 0.600, 0.685, 0.780)),
    *(("front", [(u, 0.420), (u, 0.370), (u, 0.310)], 0.0032, 0.0034, "pulled") for u in (0.520, 0.600, 0.710, 0.840)),
]
# What goes with an arm by more than this share is no skin the upper edge lies on: the cloth passes in front of it.
SHOULDER = 0.65
# Over how many metres from the joints of the hips up the skirt begins to go with the thighs, and how often what one thread takes from each of them is evened out over those beside it.
HIPS, BETWEEN = (0.075, 0.085), 70


# ---- the cut

def drawn_on(look, how):
    """The dress under the arms in rounds: over the skin and straight over the hollows of each round, in from the chest to the waist, and from there down over the hips and the thighs
    without coming in again. Gives them, the height of the hem, that of the edge under the arms and that of the waist."""
    body = without_arms(look)
    hem, edge = stands_at(look, how["hem_at"]), look.pit - how["under_arm"]
    heights = np.arange(hem - 0.03, edge + 0.031, 0.01)
    trunk = body.points[np.unique(body.triangles)]
    middle = np.array([0.0, float(np.mean(trunk[(trunk[:, 2] > look.joints["LeftUpLeg"][2]) & (trunk[:, 2] < edge)][:, 1])), 0.0])
    met = spanned(filled(rounds(body, middle, axes_of(UP), heights)))
    wide = (met * np.abs(np.sin(np.linspace(-np.pi, np.pi, met.shape[1], endpoint=False)))).max(axis=1)
    some = np.flatnonzero((heights > stands_at(look, how["waist_in"][0])) & (heights < stands_at(look, how["waist_in"][1])))
    waist = int(some[wide[some].argmin()])
    radius = softened(met, 8.0, 1.5) + how["air"]
    # Over the hips and the thighs, and straight on.
    # (Where the hips are widest, the most at the sides, it leaves them: over that it lies on them, under it it hangs.)
    joint = int(np.searchsorted(heights, look.joints["LeftUpLeg"][2] + 0.02))
    hung = eased((heights[joint] + 0.05 - heights[:waist + 1]) / 0.08)[:, None]
    low = hung * hanging(heights[:waist + 1], radius[:waist + 1], 1.0, hem) + (1 - hung) * hanging(heights[:waist + 1], radius[:waist + 1], 0.05, hem)
    radius[:waist + 1] = low + (how["skirt_air"] - how["air"]) * eased((heights[waist] - heights[:waist + 1]) / 0.12)[:, None]
    loose = all_round(*how["loose"])
    radius[waist:] = hanging(heights[waist:], radius[waist:], loose)
    radius = softened(radius, 9.0, 2.2)
    # From the joints of the hips on it falls as a skirt: out by its flare, in folds that grow on the way down.
    down = np.maximum(look.joints["LeftUpLeg"][2] + 0.03 - heights, 0)[:, None]
    many, deep = how["waves"]
    angle = np.linspace(-np.pi, np.pi, radius.shape[1], endpoint=False)
    radius = radius + how["flare"] * down * eased(down / 0.08) + deep * eased(down / max(down[0, 0], 0.05)) * np.cos(many * angle)
    return Rounds(middle, axes_of(UP), heights, radius), hem, edge, float(heights[waist])


def edge_of(look, how, under, knot):
    """The upper edge on the wearer's left, on the skin: from beside the knot down over the chest to `under` the arm, (n x 3)."""
    body = without_arms(look, SHOULDER)
    aside, down = np.array(how["edge"]).T
    x, z = aside * under[0], knot[2] - down * (knot[2] - under[2])
    line = met_from_the_front(body, x, z)
    line = bent(np.concatenate([line, under[None]]), 16)
    line[:-1] = off_skin(body, line[:-1], 0.0045)
    return line


def over_the_chest(skin, ends, air):
    """The front above the arms: from each of the places `ends` (n x 3) of its left edge a level line to the other side, that lies on the skin as one meets it from in front and goes
    straight over what is hollow between: (n x 161 x 3). A sheet made so cannot fold beside the arm, where the skin has a crease of its own; laid off along the normals of that it did."""
    share, x = np.linspace(-1, 1, 161), []
    x = ends[:, :1] * share
    y = np.stack([met_from_the_front(skin, one, np.full(len(one), end[2]))[:, 1] for one, end in zip(x, ends)])
    y = np.minimum((y + y[:, ::-1]) / 2, y.max())
    y[:, 0] = y[:, -1] = ends[:, 1]
    # The hull of each line, as cloth is drawn from side to side.
    for row in range(len(y)):
        kept = []
        for number in range(len(share)):
            while len(kept) > 1 and (x[row, kept[-1]] - x[row, kept[-2]]) * (y[row, number] - y[row, kept[-2]]) <= (y[row, kept[-1]] - y[row, kept[-2]]) * (x[row, number] - x[row, kept[-2]]):
                kept.pop()
            kept.append(number)
        y[row] = np.interp(x[row], x[row, kept], y[row, kept])
    for _ in range(6):
        even = y.copy()
        even[1:-1] = (y[:-2] + 2 * y[1:-1] + y[2:]) / 4
        even[:, 1:-1] = (even[:, :-2] + 2 * even[:, 1:-1] + even[:, 2:]) / 4
        y = np.minimum(even, y)
    slope = np.gradient(y, axis=1) / np.gradient(x, axis=1)
    out = np.stack([slope, -np.ones(y.shape), np.zeros(y.shape)], axis=-1) / np.sqrt(1 + slope ** 2)[..., None]
    lines = np.stack([x, y, np.broadcast_to(ends[:, 2:], x.shape)], axis=-1)
    return lines + (air * eased((1 - np.abs(share)) / 0.10))[None, :, None] * out


def shell(look, how):
    """The two pieces on the body: (cloth, what the rest asks of the cut)."""
    across, low, high = how["across"], how["low"], how["high"]
    cloth = Cloth()
    front = cloth.piece("front", np.full((low + high + 1, across + 1), -1))
    shared = np.full((low + 1, across + 1), -1)
    shared[:, 0], shared[:, -1] = front[:low + 1, -1], front[:low + 1, 0]
    back = cloth.piece("back", shared)
    cloth.pair(front, front[:, ::-1])
    cloth.pair(back, back[:, ::-1])
    body, hem, edge, waist = drawn_on(look, how)
    for grid, first in ((front, -np.pi / 2), (back, np.pi / 2)):
        for row in range(low + 1):
            cloth.at[grid[row]] = even_steps(body.at(hem + (edge - hem) * row / low, np.linspace(first, first + np.pi, 200)), across + 1)
    skin = without_arms(look, SHOULDER)
    # Before the throat, and not only so high up the body: on who has long legs and a high chest that was right over the bust, no cloth was left between the two and the chest lay bare.
    throat = min(look.collar, key=lambda place: place[1])[2]
    high_up = max(stands_at(look, how["knot_at"]), edge + how["knot_up"] * (throat - edge))
    knot = met_from_the_front(skin, np.zeros(1), np.array([high_up]))[0]
    line = even_steps(edge_of(look, how, cloth.at[front[low, -1]], knot), high + 1)[::-1]
    top = np.stack([np.linspace(-line[-1][0], line[-1][0], across + 1), np.zeros(across + 1), np.full(across + 1, line[-1][2])], axis=1)
    top = off_skin(skin, met_from_the_front(skin, top[:, 0], top[:, 2]), 0.0030)
    # (Its corners as the rest of it lies: put on the end of the edge line they lay lower and farther in than the next thread, and the cloth there was turned over.)
    top = (top + top[::-1] * FLIP) / 2
    cloth.at[front[-1]] = top
    for row, lies in zip(front[low + 1:-1], over_the_chest(skin, line[1:-1], how["air"])):
        cloth.at[row] = even_steps(lies, across + 1)
    # From the rounds under the arms into that.
    edges, free = cloth.edges("front", "back"), np.zeros(len(cloth.at))
    free[front[low + 1:-1, 1:-1]] = 0.35
    free[front[low - 3:low + 4, 1:-1]] = np.array([0.25, 0.5, 0.75, 0.9, 0.9, 0.7, 0.5])[:, None]
    chest = np.unique(front[low - 3:low + 4, 4:-4])
    for _ in range(8):
        cloth.at = cloth.at + 0.5 * free[:, None] * (cloth.mean(cloth.at, edges) - cloth.at)
        cloth.at[chest] = off_skin(skin, cloth.at[chest], how["air"])
        cloth.mirrored()
    m = SimpleNamespace(front=front, back=back, left=None, right=None, neck=None, body=body, collar=neck_rounds(look, look.collar), skin=look.skin, hem=hem, waist_at=waist, edges={},
                        hole=cloth.at[front[low:, -1]].copy(), knot=knot, bare=True)
    return cloth, m


def strapped(cloth, m, look, how):
    """The strap: from the knot up both sides of the neck and round behind it, a flat soft roll that lies on the skin; its two edges end in that."""
    beside, wide, thick, side, behind = how["strap"]
    # (The rounds of the neck end where the shoulders begin: farther down and out from there it is the skin itself that tells where it lies.)
    root = m.collar.heights[0]
    ring = [m.collar.at(root, np.radians(turn), aside) + (height - root) * UP for turn, height, aside in ((62, side - 0.004, 0.016), (90, side, 0.018), (135, 0.5 * (side + behind), 0.010), (180, behind, 0.0))]
    half = np.array([m.knot + (0.006, 0, 0.004), *ring])
    line = laid_on(look.skin, bent(np.concatenate([half, half[-2::-1] * FLIP]), 14), 0.0)
    line = even_steps(line, 45)
    line = (line + line[::-1] * FLIP) / 2
    out = unit(laid_on(look.skin, line, 0.01) - laid_on(look.skin, line, 0.0))
    for _ in range(4):
        out[1:-1] = unit(out[:-2] + 2 * out[1:-1] + out[2:])
    way = unit(np.gradient(line, axis=0))
    up = unit(np.cross(out, way))
    share = np.abs(np.linspace(-1, 1, len(line)))
    half_wide = beside + (wide - beside) * eased((1 - share) / 0.35)
    profile = ((-1.00, -0.0030), (-0.96, 0.45), (-0.55, 0.92), (0.0, 1.0), (0.55, 0.92), (0.96, 0.45), (1.00, -0.0030))
    grid = cloth.piece("strap", np.full((len(profile), len(line)), -1))
    for row, (across, high) in enumerate(profile):
        inside = row in (0, len(profile) - 1)
        places = line + across * half_wide[:, None] * up + (high if inside else high * thick) * out
        cloth.at[grid[row]] = laid_on(look.skin, places, -0.0030) if inside else off_skin(look.skin, places, 0.0030 if abs(across) > 0.9 else 0.0050)
    # Its rows run up the neck on both sides of the body.
    cloth.pair(grid, grid[:, ::-1])
    rolled(cloth, "strap")


def banded(cloth, m, look, how):
    """The two broad bands, and the binding they go over into: each comes out from under the knot at the neck, lies over the edge of the front all the way down to under the arm, narrower and narrower, and goes on
    from there as the binding of the edge behind, to the middle of the back, where the two meet. (They ended on the bust: a sash cut off in the middle of nowhere, and beside the armpit the bare edge stood off.)"""
    wide, narrow, thick = how["bands"]
    low, front, back = how["low"], m.front, m.back
    # The skin of both sides, on each of them: it is not quite the same left and right, and came through the band of one side.
    skin = without_arms(look, SHOULDER)
    triangles = np.concatenate([cloth.triangles("front", "back"), skin.triangles + len(cloth.at), skin.triangles[:, ::-1] + len(cloth.at) + len(skin.points)])
    under = SimpleNamespace(points=np.concatenate([cloth.at, skin.points, skin.points * FLIP]), triangles=triangles)
    bare = SimpleNamespace(points=np.concatenate([skin.points, skin.points * FLIP]), triangles=np.concatenate([skin.triangles, skin.triangles[:, ::-1] + len(skin.points)]))
    own = SimpleNamespace(points=cloth.at.copy(), triangles=cloth.triangles("front", "back"))
    half = back.shape[1] // 2
    behind, before = back[low, half:0:-1], front[low:, -1]
    line = np.concatenate([cloth.at[behind], cloth.at[before]])
    inner = np.concatenate([cloth.at[back[low - 2, half:0:-1]], np.where((np.arange(len(before)) < 3)[:, None], cloth.at[front[np.maximum(low - 3 + np.arange(len(before)), 0), -4]], cloth.at[front[low:, -5]])])
    way = np.linalg.norm(np.diff(line, axis=0), axis=1)
    along = np.append(0.0, np.cumsum(way))
    turn = along[len(behind)]
    # Closer together in front, where it is broad and bends.
    steps = np.concatenate([np.linspace(0, turn, 9)[:-1], np.linspace(turn, along[-1] - 0.001, 21)])
    at = lambda values: np.stack([np.interp(steps, along, values[:, axis]) for axis in range(3)], axis=1)
    line, inner = at(line), at(inner)
    for _ in range(3):
        line[1:-1] = (line[:-2] + 2 * line[1:-1] + line[2:]) / 4
    way = unit(np.gradient(line, axis=0))
    way[0] = unit(way[0] * (1, 0, 0))
    normal = unit(laid_on(own, inner, 0.01) - laid_on(own, inner, 0.0))
    aside = inner - line
    for some in (normal, aside):
        for _ in range(4):
            some[1:-1] = (some[:-2] + 2 * some[1:-1] + some[2:]) / 4
    share = (steps - turn) / (along[-1] - turn)
    # (Right at the knot the threads of the front are drawn together to a point, and say nothing of which way it goes in.)
    aside[share > 0.88] = aside[np.flatnonzero(share <= 0.88)[-1]]
    # Behind it is level, and lies on the cloth as this does.
    aside[share < 0] = -UP
    normal = unit(normal)
    normal[share < 0] = unit(normal[share < 0] * (1, 1, 0))
    aside = unit(aside - (aside * way).sum(axis=1)[:, None] * way)
    # How broad it is: a finger behind, broadest over the bust, and drawn together at the knot.
    broad = np.interp(share, (-1.0, 0.0, 0.18, 0.45, 0.72, 1.0), (0.0055, 0.0068, 0.0125, 0.92 * wide, 0.80 * wide, narrow))
    high = np.interp(share, (-1.0, 0.0, 0.30, 1.0), (0.0026, 0.0028, 0.80 * thick, thick))
    # (Its sides go straight down into the cloth: where they went in aslant, the line in which the two nets met was ragged.)
    profile = ((-1.00, -1), (-0.98, 0.45), (-0.58, 0.94), (0.0, 0.86), (0.58, 0.94), (0.960, 0.62), (0.975, -1))
    grid = cloth.piece("band left", np.full((len(profile), len(line)), -1))
    for row, (across, up) in enumerate(profile):
        # (Its outer edge lies over the edge of the cloth, on the skin.)
        out = line + ((1 + across) * broad - np.interp(share, (-0.15, 0.0, 0.08, 0.85, 1.0), (0.0058, 0.0070, 0.0090, 0.0090, 0.0050)))[:, None] * aside
        # In the middle the two come to each other, and neither goes over to the other side.
        out[:, 0] = np.maximum(out[:, 0], np.where(share > 0, 0.0008 + 0.0004 * (6 - row), 0.0))
        there = np.where((share < 0)[:, None], laid_on(own, out + 0.015 * normal, 0.0), laid_on(under, out + 0.015 * normal, 0.0))
        cloth.at[grid[row]] = there + (np.where(up > 0, 0.0012 + up * high, -0.0060))[:, None] * normal
    for _ in range(4):
        some = cloth.at[grid[1:-1]]
        some[:, 1:-1] = (some[:, :-2] + 2 * some[:, 1:-1] + some[:, 2:]) / 4
        cloth.at[grid[1:-1]] = some
    # (Off the cloth and off the skin, each asked by itself: under cloth that stands off the skin what is nearest is the skin, and there the band lay inside of the dress. And all across at once, by what the place of it
    # needs that lies deepest and the ones beside it: pushed out point by point its lower edge went over every fold by itself, as if torn.)
    for _ in range(2):
        for surface, gap in ((own, 0.0036), (under, 0.0018)):
            some = cloth.at[grid[1:-1]].reshape(-1, 3)
            out = unit(laid_on(surface, some, 0.01) - laid_on(surface, some, 0.0))
            far = ((some - near(some, surface)[2]) * out).sum(axis=1)
            # (What is far from the cloth lies beside its edge.)
            need = (np.maximum(gap - far, 0) * (far > -0.016)).reshape(len(grid) - 2, -1).max(axis=0)
            wide_ = np.pad(need, 1, mode="edge")
            wide_ = np.maximum(np.maximum(wide_[:-2], wide_[2:]), need)
            wide_ = np.maximum(np.convolve(np.pad(wide_, 1, mode="edge"), (0.25, 0.5, 0.25), mode="valid"), need)
            cloth.at[grid[1:-1]] += (wide_[:, None] * normal)[None]
    cloth.at[grid[-1]] = laid_on(own, cloth.at[grid[-2]], -0.0050)
    # Its outer side goes down to the skin: from beside one looked between the two and through the dress.
    outer = cloth.at[grid[1]]
    lies = laid_on(bare, outer, -0.0025)
    cloth.at[grid[0]] = np.where((np.linalg.norm(lies - outer, axis=1) < 0.030)[:, None], lies, cloth.at[grid[0]])
    cloth.at[grid[:, 0], 0] = 0.0
    other = cloth.piece("band right", np.full(grid.shape, -1))
    cloth.at[other] = cloth.at[grid[::-1]] * FLIP
    cloth.pair(grid, other[::-1])
    for name in ("band left", "band right"):
        rolled(cloth, name)


def knotted(cloth, name, place, out, size, rows=7, columns=11):
    """A knot: half a round of cloth that stands out of a place, `size` metres wide, deep and high from its middle, with the wraps of it a little turned."""
    aside = unit(np.cross(UP, out))
    up = np.cross(out, aside)
    rise, turn = np.radians(np.linspace(-86, 86, rows))[:, None], np.radians(np.linspace(-100, 100, columns))[None]
    swell = 1 + 0.16 * np.cos(2.6 * turn + 2.2 * rise)
    wide, deep, high = size
    # Wider than it is high, and not round: the cloth goes through it from corner to corner.
    skew = 0.22 * np.sin(rise) * wide
    places = (place + (wide * np.cos(rise) ** 0.6 * np.sin(turn) * (0.92 + 0.08 * np.cos(2 * turn)) + skew)[..., None] * aside + (high * np.sin(rise) + 0.0 * turn)[..., None] * up
              + (deep * np.cos(rise) ** 0.8 * np.cos(turn) * swell)[..., None] * out)
    grid = cloth.piece(name, np.full((rows, columns), -1))
    cloth.at[grid] = places
    cloth.pieces[name].uv = np.stack([wide * turn + 0 * rise, high * rise + 0 * turn], axis=-1)


def round_the_waist(table, share):
    """A table of folds with those that start from the waist (`WAIST`, a share of the rows of the front) moved to where it is on this body; at the hem and at the knot they stay."""
    moved = lambda v: float(np.interp(v, (0.0, WAIST, 0.72, 1.0), (0.0, share, 0.72, 1.0)))
    return [(name, [(u, moved(v)) for u, v in places], *words) for name, places, *words in table]


def dress(look, how):
    """The dress of the women of Rio."""
    cloth, m = shell(look, how)
    lay_top(cloth, m, 6.0)
    front, back, low = m.front, m.back, how["low"]
    row = int(np.abs(cloth.at[front[:, front.shape[1] // 2], 2] - m.waist_at + UNDER_WAIST).argmin())
    m.folds, m.fine, m.waist_row = (*(round_the_waist(table, row / (len(front) - 1)) for table in (GATHERS, FINE)), row)
    m.bodice = m.hem > look.joints["LeftUpLeg"][2] - 0.03
    if m.bodice:
        m.folds, m.fine = PLEATS, FINE_PLEATS + [row for row in FINE if row[1][0][1] > 0.9]
    # Down to the hem and at the edge under the arms the cloth lies still.
    pressed(cloth, m.folds, np.concatenate([front[0], back[0], back[-1]]), 0.02)
    skin, chest = without_arms(look), np.unique(np.concatenate([front[:, 1:-1].ravel(), back.ravel()]))
    cloth.at[chest] = off_skin(skin, cloth.at[chest], 0.0072)
    cloth.mirrored()
    # And no point of the skin through a face between them, for over a large bust the net of the cloth is coarser than that is round; but for what lies beside the edge, whose corners would stand up.
    trunk = skin.points[np.unique(skin.triangles)]
    rim = cloth.at[np.concatenate([front[low:, 0], back[low], front[low:, -1]])]
    trunk = trunk[(np.linalg.norm(trunk[:, None] - rim[None], axis=2).min(axis=1) > 0.022) & (trunk[:, 2] > m.hem)]
    still = np.isin(np.arange(len(cloth.at)), chest) & ~np.isin(np.arange(len(cloth.at)), np.concatenate([front[low], back[low], front[low:, :5].ravel(), front[low:, -5:].ravel()]))
    # (Evened out each time over the bust, or its sides crumple, seen from beside.)
    bust, edges = np.zeros(len(cloth.at)), cloth.edges("front", "back")
    bust[front[low - 7:low + 5, 3:-3]] = np.array([0.3, 0.5, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.6, 0.5, 0.35, 0.2])[:, None]
    # (Not beside its upper edge, that lies on the skin.)
    bust[np.concatenate([front[low + 2:, :5].ravel(), front[low + 2:, -5:].ravel()])] = 0
    bust[~np.isin(np.arange(len(cloth.at)), chest)] = 0
    for gap in (0.0090, 0.0080, 0.0070):
        cloth.evened(bust, 6, edges, volume=False)
        over_skin(cloth, trunk, still.astype(float), gap, "front", "back")
        cloth.mirrored()
    cloth.evened(bust, 6, edges)
    cloth.mirrored()
    # In the fold before the armpit the skin looks sideways, and does not go in under the cloth (`toon_tailor.tucked`): there the cloth goes out over it, all but its edge.
    edge = np.concatenate([front[low:, 0], back[low], front[low:, -1]])
    bones = [any(word in bone for word in ("Hips", "UpLeg", "Spine")) for bone in look.bones]
    fold = look.skin.points[(look.skin.weights[:, bones].sum(axis=1) > 0.4) & (look.skin.points[:, 2] > cloth.at[back[low]][:, 2].min() - 0.05) & (look.skin.points[:, 2] < m.knot[2]) & (look.skin.points[:, 1] < cloth.at[edge[0]][1] + 0.10)]
    fold = fold[np.linalg.norm(fold[:, None] - cloth.at[edge][None], axis=2).min(axis=1) > 0.014]
    beside, free = np.isin(np.arange(len(cloth.at)), chest) & ~np.isin(np.arange(len(cloth.at)), edge), np.zeros(len(cloth.at))
    free[front[low - 5:-1, 2:-2]] = 1
    for _ in range(4):
        over_skin(cloth, fold, free * beside, 0.0025, "front")
        cloth.mirrored()
        cloth.evened(0.5 * free * beside * (np.abs(cloth.at[:, 0]) > 0.55 * np.abs(cloth.at[edge][:, 0]).max()), 2, edges, volume=False)
    over_skin(cloth, fold, free * beside, 0.0015, "front")
    cloth.mirrored()
    m.inside = measured(cloth, m)
    hem, above = (np.concatenate([front[row], back[row, 1:]]) for row in (0, 1))
    turned_in(cloth, "hem", hem, above, how["thick"], how["folded"])
    low = how["low"]
    # From the knot down the right side, round behind and up the left one, the cloth on the left hand.
    ring = np.concatenate([front[:low:-1, 0], back[low, ::-1], front[low + 1:, -1]])
    inside = np.concatenate([front[:low:-1, 1], back[low - 1, ::-1], front[low + 1:, -2]])
    turned_in(cloth, "top edge", ring, inside, how["thick"], 0.012)
    out = unit(laid_on(skin, m.knot[None], 0.01) - laid_on(skin, m.knot[None], 0.0))[0] * (0, 1, 1)
    neck, waist = how["knots"]
    strapped(cloth, m, look, how)
    banded(cloth, m, look, how)
    knotted(cloth, "knot neck", m.knot + 0.0050 * unit(out), unit(out), neck)
    place = cloth.at[front[row, front.shape[1] // 2]] * (0, 1, 1)
    m.knots = {"knot neck": front[-1, front.shape[1] // 2]}
    if not m.bodice and not how.get("sewn_waist"):
        # (Over a belt the end of the knot looked like a button left there.)
        knotted(cloth, "knot waist", place + (0, 0.0025, 0), np.array([0.0, -1.0, 0.0]), waist)
        m.knots["knot waist"] = front[row, front.shape[1] // 2]
    # Under both of them lies a soft shade, that tells them from the cloth they are of.
    m.over, m.shade_over = [cloth.at[cloth.pieces[name].grid[row]] for name in ("band left", "band right") for row in (1, -2)], (0.17, 0.010)
    m.open = [ring, front[0]]
    # Under the knot it is dark; that is no shade for the cloth beside it, whose faces go on up to there.
    m.rims = [(front[-2], front[-3]), (front[-1], front[-2])]
    # How high its skirt is, which is drawn level at the hem on who stands (`toon_tops.level_hem`). And in the hollow under a knot one sees cloth, not a hole.
    m.skirt = look.joints["LeftUpLeg"][2] - m.hem
    m.lit = {"front": 0.35, **dict.fromkeys(m.knots, 0.4)}
    # The skin it hides: of the trunk and the hips, well inside of its edges.
    at, trunk = look.skin.points, [any(word in bone for word in ("Hips", "UpLeg", "Spine")) for bone in look.bones]
    m.gives = (look.skin.weights[:, trunk].sum(axis=1) > 0.6) & (at[:, 2] > m.hem + 0.03) & (at[:, 2] < m.hole[0][2] - 0.02)
    # And what of the bust is under the front over that, a finger inside of its edge.
    bust = np.flatnonzero((look.skin.weights[:, trunk].sum(axis=1) > 0.4) & (at[:, 2] >= m.hole[0][2] - 0.03) & (at[:, 2] < m.knot[2]) & (at[:, 1] < m.knot[1] + 0.06) & (np.abs(at[:, 0]) < np.abs(m.hole[0][0])))
    sheet = SimpleNamespace(points=cloth.at, triangles=cloth.triangles("front"))
    away = np.linalg.norm(near(at[bust], sheet)[2] - at[bust], axis=1)
    rim = np.linalg.norm(at[bust][:, None] - cloth.at[ring][None], axis=2).min(axis=1)
    m.gives[bust[(away < 0.03) & (rim > 0.007)]] = True
    return cloth, m


def goes(cloth, m, look, follow):
    """The weights of the dress. The skirt goes with the thighs under it, and what hangs between them half with each; the folded edges as the cloth they are folded from, and each knot
    as a whole with the cloth it holds."""
    skin, names = without_arms(look), ("front", "back")
    skin.weights = look.skin.weights
    some = np.unique(np.concatenate([cloth.pieces[name].grid.ravel() for name in names]))
    joint = look.joints["LeftUpLeg"][2]
    share = eased((joint + HIPS[0] - cloth.at[some][:, 2]) / HIPS[1])[:, None]
    triangle, shares, _ = near(cloth.at[some], skin)
    own = (shares[:, :, None] * skin.weights[skin.triangles[triangle]]).sum(axis=1)
    follow = follow.copy()
    follow[some] = (1 - share) * follow[some] + share * own
    moved, edges = np.zeros(len(cloth.at)), cloth.edges(*names)
    moved[some] = share[:, 0]
    for _ in range(BETWEEN):
        follow = follow + 0.5 * moved[:, None] * (cloth.mean(follow, edges) - follow)
    for name in ("hem", "top edge"):
        grid = cloth.pieces[name].grid
        follow[grid[:3]] = follow[grid[3]]
    # A band goes as the cloth it lies on.
    under = SimpleNamespace(points=cloth.at, triangles=cloth.triangles(*names))
    for name in ("band left", "band right"):
        some = np.unique(cloth.pieces[name].grid)
        triangle, shares, _ = near(cloth.at[some], under)
        follow[some] = (shares[:, :, None] * follow[under.triangles[triangle]]).sum(axis=1)
    # The strap goes over the collar bone, where the skin begins to go with the shoulder from one place to the next: all of its width goes one way, and that changes softly along it, or with an arm up it had a kink there.
    grid = cloth.pieces["strap"].grid
    way = follow[grid].mean(axis=0)
    for _ in range(30):
        way[1:-1] = (way[:-2] + 2 * way[1:-1] + way[2:]) / 4
    # (Four bones hold a place. Lessened all by what the fifth has, one goes out as the next comes in; the fifth left out alone was a step.)
    way = np.maximum(way - np.sort(way, axis=1)[:, -5:-4], 0)
    follow[grid] = way / way.sum(axis=1, keepdims=True)
    for name, place in m.knots.items():
        follow[cloth.pieces[name].grid] = follow[place]
    return strongest(follow)


# ---- paint

# What is a wound or gathered strip.
BANDS = ("strap", "band left", "band right")


def paint_dress(sheet, cloth, m, how, colours):
    """Its cloth, plain or with a pattern all over it, with the folds the knots pull; the line where its two sides meet in front."""
    trim, = said(colours, "trim")
    creased(sheet, cloth, m.folds, 0.55, 0.20)
    creased(sheet, cloth, m.fine, 0.8, 0.28)
    for name in ("front", "back", *BANDS, *m.knots):
        part = sheet.part(name)
        sheet.colour[part.box] = trim if trim is not None and name not in ("front", "back") else weave_on(sheet, cloth, m, part, (how["pattern"], colours, how))
    part, uv = sheet.part("front"), cloth.pieces["front"].uv
    if trim is not None:
        # The edge under a band is of its cloth too: what one sees of that from beside, where the chest falls away under it, is the band and no thread of the dress.
        rows = uv[how["low"]:]
        beside = np.full(part.u.shape, 1.0)
        for side in (0, -1):
            for u, v in bent(rows[:, side], 8):
                beside = np.minimum(beside, np.hypot(part.u - u, part.v - v))
        sheet.colour[part.box] = mixed(sheet.colour[part.box], trim, cover(np.minimum(beside - 0.0095, rows[-1, 0, 1] - 0.0105 - part.v), part.px))
        if how.get("sewn_waist") and None in sheet.plain:
            # (And so is what is folded in there. Of a dress in one piece the hem has the same colour from within.)
            x, y = sheet.plain[None]
            sheet.colour[y - 5:y + 20, x - 5:x + 20] = trim
    middle, row, low_ = uv.shape[1] // 2, m.waist_row, how["low"]
    if not how.get("sewn_waist"):
        # (Drawn from the neck to the belt of one for a party it cut its pattern in two.)
        seam_on(sheet, part, uv[0 if m.bodice else row:, middle], 0.0008, 0.0020, colour_deep=0.10)
    for name in ("front", "back"):
        part, uv = sheet.part(name), cloth.pieces[name].uv
        for column in (0, -1):
            seam_on(sheet, part, uv[:how["low"] + 1, column], 0.0008, 0.0020, colour_deep=0.10)
        # The hem is sewn up.
        line = np.abs(part.v - uv[0, :, 1].min() - how["folded"] + 0.002)
        sheet.bump[part.box] -= (0.0005 * np.exp(-0.5 * (line / 0.0014) ** 2)).astype(np.float32)
        sheet.colour[part.box] *= (1 - 0.10 * np.exp(-0.5 * (line / 0.0012) ** 2))[..., None].astype(np.float32)
    if how.get("sewn_waist"):
        # It is cut to the figure: in front a seam from the band over the bust down to the belt on either side, behind a dart on either side of a zip.
        shade = dict(deep=0.0013, wide=0.0024, colour_deep=0.34)
        # (`gathered`: in front it falls from the knot at the neck in pleats, `toon_wrap`, and has no seams there.)
        for name, top, places in (("front", low_ + 4, (0.270, 0.235, 0.300)), ("back", low_ - 5, (0.300, 0.290, 0.310)))[1 if how.get("gathered") else 0:]:
            part, uv = sheet.part(name), cloth.pieces[name].uv
            wide = uv.shape[1] - 1
            rows = np.arange(top + 1)
            for side in (1, -1):
                at_ = wide * (0.5 + side * (np.interp(rows / top, (0, 0.62, 1), places) - 0.5))
                line = np.array([[np.interp(column, np.arange(wide + 1), uv[one, :, axis]) for axis in (0, 1)] for one, column in zip(rows, at_)])
                if name == "front":
                    # On over the bust and straight up, until it goes under the band: ended below that it was a line drawn in the middle of the cloth.
                    line, edge = line[:low_ + 1], np.abs(uv[low_ + 1:, 0 if side < 0 else -1])
                    inside = edge[:, 0] > abs(line[-1, 0]) - 0.012
                    line = bent(np.concatenate([line, np.stack([line[-1, 0] * (1 - 0.10 * np.linspace(0, 1, inside.sum())), edge[inside, 1]], axis=1)]), 8)
                    pulled(sheet, part, line, float(np.sign(line[-1, 0])))
                seam_on(sheet, part, line, **shade)
        part, uv = sheet.part("back"), cloth.pieces["back"].uv
        line = uv[:low_ + 1, uv.shape[1] // 2]
        seam_on(sheet, part, line, **shade)
        for off in (-0.0050, 0.0050):
            seam_on(sheet, part, line + (off, 0), 0.0004, 0.0012, colour_deep=0.16)
    # The strap and the knots are wound cloth: a few soft ridges that run along them, a little turned.
    for name in BANDS:
        part = sheet.part(name)
        share = (part.v - part.v.min()) / max(np.ptp(part.v), 1e-6)
        sheet.bump[part.box] += (0.0011 * np.cos(2 * np.pi * (2.6 * share + part.u / 0.21)) * np.sin(np.pi * np.clip(share, 0, 1))).astype(np.float32)
    # The hint of a pocket at each hip: its slanted mouth.
    part, grid = sheet.part("front"), cloth.pieces["front"].uv
    top, wide = m.waist_row, grid.shape[1] - 1
    at = lambda row, column: grid[int(round(row * top)), int(round(column * wide))]
    for ends in ((0.80, 0.97), (0.20, 0.03)) if not m.bodice else ():
        seam_on(sheet, part, bent([at(0.80, ends[0]), at(0.70, 0.55 * ends[0] + 0.45 * ends[1]), at(0.56, ends[1])], 8), 0.0016, 0.0026, colour_deep=0.16)
    for name in m.knots:
        part = sheet.part(name)
        sheet.bump[part.box] += (0.0010 * np.cos(2 * np.pi * (part.v + 0.45 * part.u) / 0.0125)).astype(np.float32)


# Where the cloth of a bodice that lies close is drawn: from the seam over the bust (a share of the way up it) out to the side, or in to the middle; how far, how much it rises over that (metres), how high.
PULLS = [(0.66, 0.066, 0.034, 0.0042), (0.58, 0.072, 0.004, 0.0044), (0.47, 0.060, -0.030, 0.0036), (0.64, -0.056, -0.034, 0.0021), (0.50, -0.040, -0.046, 0.0019)]


def pulled(sheet, part, line, side, wide=0.0058):
    """The few soft folds in which a close bodice is drawn from the bust, deepest beside the seam and running out: without them it was a shell. No two sides alike."""
    gone = np.append(0, np.cumsum(np.hypot(*np.diff(line, axis=0).T)))
    for number, (share, far, rise, high) in enumerate(PULLS):
        share, far = share + 0.03 * side * (-1) ** number, far * (1 + 0.12 * side * (-1) ** (number // 2))
        start = np.array([np.interp(share * gone[-1], gone, line[:, axis]) for axis in (0, 1)])
        t = np.linspace(0, 1, 9)[:, None]
        way = start + t * (side * far, rise) + t * (1 - t) * (0, -0.012)
        away, along = far_from(way, part, 5 * wide)
        away = np.where(np.isfinite(away), away, 1.0)
        reach = np.clip(along / abs(far), 0, 1)
        much, broad = eased(reach / 0.18) * (1 - eased((reach - 0.35) / 0.65)), wide * (1 + 0.9 * reach)
        fold = much * (np.exp(-0.5 * (away / broad) ** 2) - 0.45 * np.exp(-0.5 * ((away - 2.1 * broad) / broad) ** 2))
        sheet.bump[part.box] += (high * fold).astype(np.float32)
        sheet.colour[part.box] *= (1 + 0.08 * np.minimum(fold, 0) / 0.45 + 0.035 * np.maximum(fold, 0))[..., None].astype(np.float32)


KINDS = {
    "dress": SimpleNamespace(how=DRESSES["dress"], cut=dress, goes=goes, sewn=True, colours=("cloth",), patterns={
        name: SimpleNamespace(paint=paint_dress, colours=names, may=("trim",), rough=0.92, hollow=0.14, back=0.4) for name, names in ALL_OVER.items()}),
}
