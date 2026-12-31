"""Long trousers with folds that are modelled and not drawn (numpy only): the two halves are laid on a much finer net, and in it stand the pulls at the fork, the stack behind the knee and the breaks over
the shoe, no two legs alike. Nothing is simulated: where each fold runs is told (`FOLDS`), and one form (`lap`) says how it hangs. (Let fall as cloth, the leg slid down as a whole, the pulls at the fork went
out and the hem rippled.) Only a cut with the word `sculpted` is treated so. A trial: no look of the tables has the word, `TOON_SCULPTED=1` gives it to all trousers."""
import os
from types import SimpleNamespace

import numpy as np

from toon_tailor import FLIP, bent, blurred, dot, eased, larger, near, normals_of, spread, standing, unit

ASKED = os.environ.get("TOON_SCULPTED") == "1"
# How many threads run round a leg, and how far they lie apart up it (metres): at the hem, the knee and the fork, and over the fork, most of which a top hides.
AROUND, APART, OVER_FORK = 60, ((0.0, 0.0048), (0.16, 0.0056), (0.5, 0.0058), (1.0, 0.0068)), 0.0100

# How much darker the hollow of a fold is, for each metre it lies lower than what is about it.
HOLLOW = 26.0


def asked(kind, how):
    """The measures of a garment, with the word if the trial is on."""
    return {**how, "sculpted": 1.0, "over": 0.034, "fabric": "drill"} if ASKED and kind == "trousers" and "over" in how else how


# ---- the finer net

def through(values, level, wanted, one_side=None, much=0.0):
    """Values (n x ...) told at `level` as a smooth line gives them at the places `wanted`. At the row `one_side` the line comes and goes by itself, by as much as `much` says of each column: there is a corner."""
    step = np.diff(level).reshape(-1, *[1] * (values.ndim - 1))
    way = np.diff(values, axis=0) / step
    lean = np.concatenate([way[:1], (way[:-1] * step[1:] + way[1:] * step[:-1]) / (step[1:] + step[:-1]), way[-1:]])
    below, above = lean.copy(), lean.copy()
    if one_side is not None:
        below[one_side] += much * (way[one_side - 1] - lean[one_side])
        above[one_side] += much * (way[one_side] - lean[one_side])
    k = np.clip(np.searchsorted(level, wanted, side="right") - 1, 0, len(level) - 2)
    shape = (-1, *[1] * (values.ndim - 1))
    t, long = ((wanted - level[k]) / (level[k + 1] - level[k])).reshape(shape), step[k]
    return (2 * t ** 3 - 3 * t ** 2 + 1) * values[k] + (t ** 3 - 2 * t ** 2 + t) * long * above[k] + (3 * t ** 2 - 2 * t ** 3) * values[k + 1] + (t ** 3 - t ** 2) * long * below[k + 1]


def rows_of(level, low):
    """How high the rounds of the finer net lie (metres, as `level` tells it of the old ones), and which of them goes through the fork."""
    apart = lambda up: np.interp(up / level[low], *zip(*APART))
    out = [0.0]
    while out[-1] < level[low]:
        out.append(out[-1] + apart(out[-1]))
    fork = len(out) - 1
    many = max(int(np.ceil((level[-1] - level[low]) / OVER_FORK)), 4)
    return np.concatenate([np.array(out) * level[low] / out[-1], np.linspace(level[low], level[-1], many + 1)[1:]]), fork


def on_a_finer_net(cloth, m, halves):
    """The two halves of long trousers, cut and nothing sewn to them yet, on a net as fine as folds ask for: (cloth, its cut)."""
    at, low, old = cloth.at[m.left], m.low, m.left.shape[1] - 1
    level = np.append(0.0, np.cumsum(np.linalg.norm(np.diff(at, axis=0), axis=2).mean(axis=1)))
    wanted, fork = rows_of(level, low)
    # The seams end in a corner at the fork, that is lost within some threads of it.
    beside = np.minimum(np.arange(old + 1), old - np.arange(old + 1))
    at = through(at, level, wanted, low, (1 - eased(beside / 5))[:, None])
    # Round the leg: under the fork it closes, over it the other half goes on.
    on = lambda column: np.where((np.arange(len(at)) <= fork)[:, None], at[:, column[0]], at[:, column[1]] * FLIP)
    more = np.concatenate([on((-3, 2))[None], on((-2, 1))[None], np.moveaxis(at, 1, 0), on((1, -2))[None], on((2, -3))[None]])
    fine = np.moveaxis(through(more, np.arange(-2.0, old + 3), np.linspace(0, old, AROUND + 1)), 0, 1)
    fresh, left, right = halves(AROUND, fork, len(wanted) - 1 - fork)
    fresh.at[left], fresh.at[right] = fine, fine[:, ::-1] * FLIP
    along = lambda told: through(told, level[:low + 1], wanted[:fork + 1])
    return fresh, SimpleNamespace(**{**vars(m), "left": left, "right": right, "low": fork, "line": along(m.line), "way": unit(along(m.way))})


# ---- the folds

# Where they run on the left leg and on the right one, both told as if it were the left: round it from the seam between the legs (0) by the front (0.25), the side (0.5) and the back (0.75), and up it, 0 the hem,
# 1 the knee, 2 the fork; how high and how wide each is (millimetres).
FOLDS = (
    [   # the pulls from the fork, up and out over the thigh, and under the seat
        ([(0.01, 1.93), (0.10, 2.06), (0.22, 2.20), (0.34, 2.30)], 10.0, 13), ([(0.01, 1.84), (0.12, 1.92), (0.27, 2.02), (0.42, 2.08)], 9.0, 15), ([(0.02, 1.70), (0.12, 1.73), (0.25, 1.80)], 5.0, 12),
        ([(0.98, 1.92), (0.86, 1.99), (0.70, 2.06), (0.58, 2.08)], 10.0, 15), ([(0.98, 1.80), (0.86, 1.79), (0.70, 1.84)], 7.0, 14),
        # the knee: before it a slack fold from either seam, behind it a stack that goes to and fro
        ([(0.98, 1.24), (1.08, 1.20), (1.20, 1.10), (1.31, 1.08)], 7.0, 14), ([(0.52, 1.00), (0.40, 0.93), (0.24, 0.88), (0.12, 0.90)], 8.0, 15),
        ([(0.46, 1.23), (0.60, 1.16), (0.78, 1.05), (0.95, 1.03)], 11.0, 15), ([(1.02, 1.06), (0.88, 0.98), (0.70, 0.93), (0.56, 0.96)], 11.0, 13), ([(0.60, 0.90), (0.74, 0.83), (0.92, 0.77)], 6.0, 14),
        # the long pull down the shin, and the breaks over the shoe
        ([(0.47, 0.80), (0.36, 0.64), (0.22, 0.52), (0.08, 0.46)], 6.0, 18),
        ([(0.58, 0.47), (0.44, 0.37), (0.26, 0.30), (0.08, 0.33)], 9.0, 14), ([(-0.06, 0.32), (0.10, 0.20), (0.26, 0.155), (0.44, 0.20)], 12.0, 14),
        ([(0.50, 0.33), (0.66, 0.24), (0.84, 0.15), (0.96, 0.15)], 10.0, 14), ([(1.00, 0.40), (0.88, 0.36), (0.76, 0.38)], 5.0, 12)],
    [
        ([(0.01, 1.90), (0.12, 2.01), (0.27, 2.11), (0.40, 2.22)], 10.0, 15), ([(0.01, 1.97), (0.08, 2.11), (0.16, 2.25)], 7.0, 12), ([(0.01, 1.78), (0.14, 1.81), (0.30, 1.92)], 8.0, 14),
        ([(0.98, 1.95), (0.84, 2.03), (0.66, 2.02)], 8.0, 14), ([(0.98, 1.85), (0.86, 1.88), (0.72, 1.94), (0.56, 1.96)], 9.0, 15), ([(0.98, 1.68), (0.86, 1.67), (0.74, 1.71)], 5.0, 13),
        ([(0.50, 1.18), (0.39, 1.12), (0.25, 1.03), (0.12, 1.02)], 8.5, 15), ([(0.01, 0.99), (0.10, 0.92), (0.22, 0.85)], 6.0, 13),
        ([(1.03, 1.20), (0.90, 1.13), (0.74, 1.04), (0.57, 1.05)], 11.0, 14), ([(0.50, 1.07), (0.64, 0.97), (0.82, 0.90), (0.98, 0.92)], 10.0, 15),
        ([(0.47, 0.70), (0.36, 0.60), (0.22, 0.55)], 4.0, 17),
        ([(-0.05, 0.46), (0.10, 0.38), (0.26, 0.27), (0.42, 0.25)], 10.0, 14), ([(0.53, 0.27), (0.40, 0.18), (0.24, 0.13), (0.06, 0.17)], 11.0, 13),
        ([(1.00, 0.33), (0.86, 0.26), (0.68, 0.17), (0.55, 0.19)], 10.0, 14), ([(0.56, 0.42), (0.70, 0.38), (0.86, 0.41)], 6.0, 13)])


def lies_at(line, u, up, round_):
    """How far each place of a leg lies from a line on it (metres, more than 0 above it), and how far along that (0..1). `line`: (share of the way round, height), `round_` the way round at each place."""
    line = bent(line, 10)
    least, high, along = np.full(u.shape, np.inf), np.zeros(u.shape), np.zeros(u.shape)
    gone = np.append(0.0, np.cumsum(np.hypot(np.diff(line[:, 0]) * round_.mean(), np.diff(line[:, 1]))))
    for k, (one, two) in enumerate(zip(line[:-1], line[1:])):
        across = ((u - one[0] + 0.5) % 1.0 - 0.5) * round_
        side, rise = (two[0] - one[0]) * round_, two[1] - one[1]
        t = np.clip((across * side + (up - one[1]) * rise) / (side ** 2 + rise ** 2), 0, 1)
        x, y = across - t * side, up - one[1] - t * rise
        far = np.hypot(x, y)
        nearer = far < least
        least[nearer], high[nearer] = far[nearer], np.sign(y[nearer])
        along[nearer] = ((gone[k] + t * (gone[k + 1] - gone[k])) / gone[-1])[nearer]
    return least * high, along


def lap(t):
    """The form of a fold that hangs: full and round on its back, below that it goes in sharply, and comes out slowly above."""
    return np.exp(-np.where(t > 0, (t / 1.25) ** 2, (t / 0.75) ** 2)) - 0.62 * np.exp(-((t + 1.25) / 0.55) ** 2) - 0.22 * np.exp(-((t - 2.1) / 0.9) ** 2)


def told(folds, u, up, round_, heights):
    """How far the folds of a table stand out, and how far they hang down (metres)."""
    out, down = np.zeros(u.shape), np.zeros(u.shape)
    for line, high, wide in folds:
        line = [(a, np.interp(b, *zip(*heights))) for a, b in line]
        far, along = lies_at(line, u, up, round_)
        much = np.sin(np.pi * np.clip(along, 0.02, 0.98) ** 0.80) ** 0.65
        t = far / (0.001 * wide * (0.75 + 0.5 * along))
        out += 0.001 * high * much * lap(t)
        down += 0.0004 * high * much * np.exp(-(t / 0.9) ** 2)
    return out, down


def sculpted(cloth, m, how, follow, look, under=np.inf):
    """The folds go into the mesh of trousers that are cut and hang; `under`: how high the hem of the top over them lies."""
    much, stood = float(how["sculpted"]), standing(cloth.at, follow, look)
    faces = cloth.triangles("left", "right")
    normals = normals_of(stood, faces)
    knee = look.joints["LeftLeg"][2]
    fork, low = stood[m.left[m.low, 0]][2], stood[m.left[0]][:, 2].min()
    heights = ((0, low), (1, knee), (2, fork), (3, fork + (fork - knee)))
    aim = stood.copy()
    for grid, folds, turned in ((m.left, FOLDS[0], False), (m.right, FOLDS[1], True)):
        own = grid[:, ::-1] if turned else grid
        places = stood[own]
        round_ = np.linalg.norm(np.diff(places, axis=1), axis=2).sum(axis=1)[:, None] + 0 * places[..., 0]
        u = np.linspace(0, 1, own.shape[1])[None] + 0 * places[..., 0]
        out, down = told(folds, u, places[..., 2], round_, heights)
        # None at the seam both halves share, none under the hem of the top, and the hem itself only moves a little.
        free = np.where((np.arange(len(own)) < m.low - 6)[:, None], 1, eased(np.abs(places[..., 0]) / 0.018))
        free = free * eased((under + 0.010 - places[..., 2]) / 0.045) * eased((places[..., 2] - low) / 0.030)
        step = (much * free * out)[..., None] * normals[own]
        step[..., 2] -= much * free * down
        aim[own] = places + step
    some = np.unique(faces)
    skin = SimpleNamespace(points=standing(look.skin.points, look.skin.weights, look), triangles=look.skin.triangles)
    ways, first, side = normals_of(skin.points, skin.triangles), stood[some], np.sign(stood[some][:, 0]) * (stood[some][:, 2] < fork - 0.01)

    def gap(places):
        triangle, shares, foot = near(places, skin)
        out = unit((shares[:, :, None] * ways[skin.triangles[triangle]]).sum(axis=1))
        return dot(places - foot, out), out

    was, _ = gap(first)
    # The skin gives way by some millimetres (it goes in under the cloth), and neither leg goes over to the other side.
    places = aim[some]
    high, out = gap(places)
    places = places + (np.clip(np.minimum(was, -0.004) - high, 0, 0.02) * (np.abs(high) < 0.03))[:, None] * out
    least = np.minimum(side * first[:, 0], 0.0008)
    places[:, 0] = np.where((side != 0) & (side * places[:, 0] < least), side * least, places[:, 0])
    step = np.zeros_like(stood)
    step[some] = places - first
    # What is sewn on goes along.
    every = np.unique(np.concatenate([piece.grid[piece.grid >= 0] for piece in cloth.pieces.values()]))
    rest = np.setdiff1d(every, some)
    if len(rest):
        triangle, shares, _ = near(stood[rest], SimpleNamespace(points=stood, triangles=faces))
        step[rest] = (shares[:, :, None] * step[faces[triangle]]).sum(axis=1)
    # The lining has few threads: it keeps well inside of the folds, or it came through in their hollows.
    for name in cloth.pieces:
        if name.endswith("inside"):
            lined = np.setdiff1d(np.unique(cloth.pieces[name].grid), np.concatenate([[-1], some]))
            own = cloth.triangles(name.split()[0])
            now = SimpleNamespace(points=stood + step, triangles=own)
            triangle, shares, foot = near(now.points[lined], now, 12)
            out = unit((shares[:, :, None] * normals_of(now.points, own)[own[triangle]]).sum(axis=1))
            step[lined] -= np.maximum(dot(now.points[lined] - foot, out) + 0.014, 0)[:, None] * out
    goal, places = stood[every] + step[every], cloth.at[every]
    for _ in range(12):
        places = places + goal - standing(places, follow[every], look)
    cloth.at[every], cloth.sculpted = places, dot(step, normals)


def told_on(sheet, cloth):
    """The hollows of these folds a breath darker on the map, once it is painted: lit from in front a fold is hardly seen."""
    high = larger(spread(sheet, cloth.sculpted[:, None])[0][..., 0])
    sheet.colour *= (1 + np.clip(HOLLOW * (high - blurred(high, 30)), -0.26, 0.07))[..., None].astype(np.float32)
