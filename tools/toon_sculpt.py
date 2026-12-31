"""Trousers and shorts with folds that are modelled and not drawn (numpy only): the two halves are laid on a finer net, and in it stand the pulls at the fork, the slack at the knee and the breaks over the shoe.
Nothing is simulated: where folds may run is told by hand (`FOLDS`), by the place they belong to and in several ways each; who wears them (`seed_of`) says which of the ways either leg has and how large each fold
is, so no two legs are alike and the same person always gets the same ones. One form (`stands`) says how a fold looks: a narrow ridge where it is pulled, that grows wide and flat. The mesh takes what its threads
can hold, the map the rest, and the finest creases are on the map alone. (Let fall as cloth, the leg slid down as a whole, the pulls at the fork went out and the hem rippled.)

Only a cut with the word `sculpted` is treated so: how much, 1 for a chino. `toon_cities` gives it to the kinds of `MUCH`."""
from types import SimpleNamespace
from zlib import crc32

import numpy as np

from toon_tailor import FLIP, bent, blurred, dot, eased, larger, near, normals_of, off_skin, spread, standing, unit

# Which garments take the word, and how much of it each: what is pressed keeps its crease and has little beside it.
MUCH = {"trousers": 1.0, "jeans": 0.85, "suit_trousers": 0.35, "shorts": 0.80, "denim_shorts": 0.55}
# Those that end over the knee, cut from the body alone (`over_knee`): they have a few soft folds of their own.
SHORT = ("shorts", "denim_shorts")
# What is cut closer than this (`wider`) lies on the leg and has no folds.
CLOSE = -0.5
# How high over the floor (share of the stature) the hem lies of those that end on the shoe, and what ends higher than `ENDS_HIGH` is meant to and stays; how thick the hem is (metres).
ON_SHOE, ENDS_HIGH, HEM = {"trousers": 0.036, "jeans": 0.037}, 0.050, 0.0058
# Plain cloth is a heavy cotton with ribs one sees, but for one as pale as this (of 255), on which they were dirt.
PALE = 205
# The strongest of the three colours of white trousers (of 255).
PALEST = 218
# How many threads run round a leg, how far they lie apart up it (metres, by the height: 0 the hem, 1 the knee, 2 the fork), over the fork, most of which a top hides, and how many there may be.
AROUND, APART, OVER_FORK, ROWS = 56, ((0.0, 0.0052), (0.42, 0.0062), (0.62, 0.0092), (0.80, 0.0074), (1.0, 0.0060), (1.20, 0.0076), (1.50, 0.0104), (1.75, 0.0072), (2.0, 0.0066)), 0.0104, 100

# How much darker the hollow of a fold is, for each metre it lies lower than what is about it.
HOLLOW = 27.0


def in_shade(look):
    """A look whose trousers with folds in their mesh are no paler than `PALEST`: white as paper they burn out in any light, and neither fold nor seam is seen. By that light they are still white."""
    below = look["outfit"].get("bottom")
    if not below or not below.get("cut", {}).get("sculpted") or max(below["colours"]["cloth"]) <= PALEST:
        return look
    cloth = below["colours"]["cloth"]
    colours = {**below["colours"], "cloth": tuple(int(round(PALEST * part * warm / max(cloth))) for part, warm in zip(cloth, (1, 0.985, 0.95)))}
    return {**look, "outfit": {**look["outfit"], "bottom": {**below, "colours": colours}}}


def asked(kind, how):
    """The measures of a garment that has the word: without it where it has no sense, and with a hem that reaches the shoe, so that there is something to break."""
    if not how.get("sculpted"):
        return how
    wider = how.get("wider") or 0.0
    if kind not in MUCH or wider <= CLOSE or kind in SHORT and "over_knee" not in how:
        return {word: much for word, much in how.items() if word != "sculpted"}
    how = {**how, "sculpted": how["sculpted"] * min(1 + wider, 1)}
    if how.get("creased"):
        # (The pressed edge is a soft one: as high as on the wide net of before it was a pale stripe down each leg.)
        how["creased"] = 0.5 * how["creased"]
    if kind in ON_SHOE and how.get("over", 1.0) < ENDS_HIGH and not how.get("cuff"):
        how["over"] = min(how["over"], ON_SHOE[kind])
    if kind == "trousers" and how.get("pattern", "plain") == "plain" and np.mean(how["colours"]["cloth"]) < PALE:
        how.setdefault("fabric", "drill")
    return how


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


def rows_of(level, low, knee):
    """How high the rounds of the finer net lie (metres, as `level` tells it of the old ones, the knee at `knee`), and which of them goes through the fork."""
    many, apart = max(int(np.ceil((level[-1] - level[low]) / OVER_FORK)), 4), lambda up: np.interp(np.interp(up, (0, knee, level[low]), (0, 1, 2)), *zip(*APART))
    up = np.linspace(0, level[low], 400)
    gone = np.append(0.0, np.cumsum(np.diff(up) / apart((up[1:] + up[:-1]) / 2)))
    fork = min(int(np.ceil(gone[-1])), ROWS - many)
    out = np.interp(np.linspace(0, gone[-1], fork + 1), gone, up)
    return np.concatenate([out, np.linspace(level[low], level[-1], many + 1)[1:]]), fork


def on_a_finer_net(cloth, m, halves, knee):
    """The two halves of long trousers, cut and nothing sewn to them yet, on a net as fine as folds ask for: (cloth, its cut). `knee`: how high that is."""
    at, low, old = cloth.at[m.left], m.low, m.left.shape[1] - 1
    level = np.append(0.0, np.cumsum(np.linalg.norm(np.diff(at, axis=0), axis=2).mean(axis=1)))
    wanted, fork = rows_of(level, low, float(np.interp(knee, at[:low + 1, :, 2].mean(axis=1), level[:low + 1])))
    # The seams end in a corner at the fork, that is lost within some threads of it.
    beside = np.minimum(np.arange(old + 1), old - np.arange(old + 1))
    at = through(at, level, wanted, low, (1 - eased(beside / 5))[:, None])
    # Round the leg: under the fork it closes, over it the other half goes on.
    on = lambda column: np.where((np.arange(len(at)) <= fork)[:, None], at[:, column[0]], at[:, column[1]] * FLIP)
    more = np.concatenate([on((-3, 2))[None], on((-2, 1))[None], np.moveaxis(at, 1, 0), on((1, -2))[None], on((2, -3))[None]])
    fine = np.moveaxis(through(more, np.arange(-2.0, old + 3), np.linspace(0, old, AROUND + 1)), 0, 1)
    fresh, left, right = halves(AROUND, fork, len(wanted) - 1 - fork)
    fresh.at[left], fresh.at[right] = fine, fine[:, ::-1] * FLIP
    if m.short:
        smooth_at_the_fork(fresh, left, right, fork)
    along = lambda told: through(told, level[:low + 1], wanted[:fork + 1])
    return fresh, SimpleNamespace(**{**vars(m), "left": left, "right": right, "low": fork, "line": along(m.line), "way": unit(along(m.way))})


def climbing(values, heavy):
    """The numbers nearest to `values` of which none is less than the one before; the first counts `heavy` times."""
    runs = []
    for number, value in enumerate(values):
        runs.append([value, heavy if number == 0 else 1.0, 1])
        while len(runs) > 1 and runs[-2][0] > runs[-1][0]:
            (one, weight, many), (two, more, others) = runs[-2:]
            runs[-2:] = [[(one * weight + two * more) / (weight + more), weight + more, many + others]]
    return np.concatenate([np.full(many, value) for value, _, many in runs])


def unfolded(cloth, name, least=0.45):
    """The map of a half goes up along every thread, by no less than `least` of the way the cloth has there. Laid flat with its hem level and its lines level over a thigh that stands out under the hip, some rounds of
    so fine a net came to lie lower than those under them: there the map was folded over itself, and what is painted on it stood in the cloth as dark wedges with teeth."""
    piece = cloth.pieces[name]
    long = np.linalg.norm(np.diff(cloth.at[piece.grid], axis=0), axis=2)
    # (Beside the seam in the middle, behind, some steps are ten times as long as the others.)
    floor = np.concatenate([np.zeros((1, long.shape[1])), np.cumsum(least * np.minimum(long, np.median(long, axis=1)[:, None]), axis=0)])
    for column in range(long.shape[1]):
        piece.uv[:, column, 1] = climbing(piece.uv[:, column, 1] - floor[:, column], 1e6) + floor[:, column]


def smooth_at_the_fork(cloth, left, right, low, across=8, along=8, times=16):
    """Where all four seams meet the few threads of the cut lie in a crumple, that finer ones showed as slivers: there, behind, the cloth finds its way from edge to edge by itself, and stays on its own side.
    (In front it was smooth already, and evened out it parted in a dark cleft.)"""
    edges, much, around = cloth.edges("left", "right"), np.zeros(len(cloth.at)), left.shape[1] - 1
    beside = around - np.arange(around + 1)
    much[left] = 0.5 * eased(1.4 * (1 - beside / across))[None] * eased(1.4 * (1 - np.abs(np.arange(len(left)) - low) / along))[:, None]
    # (The seam itself stays: evened out as well it sank in, a dark groove down the middle of the front.)
    much[left[low:][:, [0, -1]]] = 0
    for _ in range(times):
        cloth.at = cloth.at + much[:, None] * (cloth.mean(cloth.at, edges) - cloth.at)
        cloth.at[left[:, 1:-1], 0] = np.maximum(cloth.at[left[:, 1:-1], 0], 0.0006)
        cloth.at[left[:low, 0], 0] = np.maximum(cloth.at[left[:low, 0], 0], 0.0003)
        inner = right[:, 1:-1]
        cloth.at[inner] = cloth.at[left[:, ::-1][:, 1:-1]] * FLIP
        cloth.at[right[:low, 0]] = cloth.at[left[:low, 0]] * FLIP


# ---- the folds

# Where folds may run on a leg, by the place they belong to: some ways each, of which a leg gets one, both legs told as if they were the left one. Round it from the seam between the legs (0) by the front (0.25), the side
# (0.5) and the back (0.75), and up it, 0 the hem, 1 the knee, 2 the fork; how high and how wide each is (millimetres), how sharp (0 a soft roll, 1 a pinch), and whether something pulls it: then it
# begins tight at its first place and is lost at its last. The first fold of a way is the one that counts: pressed cloth has no other, stiff cloth one.
PULLED, LIES = True, False
FOLDS = {
    # From the fork up and out over the thigh.
    "fork": [
        [([(0.03, 1.94), (0.13, 2.03), (0.26, 2.12), (0.42, 2.15)], 7.5, 11, 0.85, PULLED), ([(0.02, 1.76), (0.12, 1.80), (0.23, 1.87)], 3.5, 10, 0.6, PULLED)],
        [([(0.02, 1.86), (0.14, 1.89), (0.30, 1.97), (0.45, 1.98)], 7.0, 13, 0.55, PULLED), ([(0.01, 1.98), (0.07, 2.10), (0.13, 2.24)], 3.5, 8, 0.9, PULLED)],
        [([(0.02, 1.80), (0.15, 1.79), (0.30, 1.84), (0.42, 1.84)], 6.5, 10, 0.95, PULLED), ([(0.01, 1.98), (0.12, 2.10), (0.24, 2.18)], 4.0, 14, 0.3, PULLED), ([(0.03, 1.64), (0.13, 1.63), (0.21, 1.66)], 2.5, 8, 0.8, PULLED)]],
    # Under the seat. (None up to the pockets: there they were dents that nothing explains.)
    "seat": [
        [([(0.99, 1.86), (0.88, 1.84), (0.74, 1.88), (0.62, 1.93)], 6.0, 11, 0.7, PULLED), ([(0.98, 1.70), (0.87, 1.66), (0.76, 1.67)], 3.0, 9, 0.8, PULLED)],
        [([(0.99, 1.79), (0.86, 1.80), (0.70, 1.88), (0.58, 1.92)], 6.5, 14, 0.35, PULLED)],
        [([(0.99, 1.74), (0.87, 1.76), (0.72, 1.74)], 5.5, 10, 0.9, PULLED), ([(0.99, 1.90), (0.90, 1.88), (0.80, 1.90)], 3.0, 10, 0.4, PULLED)]],
    # Before the knee, shallow and from the seams: the middle stays nearly smooth, for there the knee comes as one sits.
    "knee": [
        [([(0.55, 1.02), (0.44, 0.955), (0.31, 0.915), (0.17, 0.92)], 5.0, 12, 0.7, PULLED), ([(-0.05, 1.17), (0.05, 1.13), (0.16, 1.12)], 3.0, 10, 0.6, PULLED)],
        [([(-0.05, 1.07), (0.06, 1.00), (0.20, 0.95), (0.33, 0.94)], 5.0, 13, 0.6, PULLED), ([(0.55, 0.89), (0.44, 0.845), (0.33, 0.835)], 3.0, 9, 0.9, PULLED)],
        [([(0.55, 1.17), (0.43, 1.11), (0.28, 1.08), (0.16, 1.09)], 4.5, 14, 0.35, PULLED), ([(-0.05, 0.93), (0.07, 0.88), (0.18, 0.865)], 3.5, 9, 0.85, PULLED)]],
    # Behind it, where the cloth has too much length.
    "hollow": [
        [([(1.05, 1.10), (0.88, 1.03), (0.72, 0.985), (0.57, 1.01)], 7.0, 11, 0.7, LIES), ([(0.55, 0.96), (0.63, 0.91), (0.78, 0.885)], 5.0, 9, 0.95, PULLED), ([(1.05, 0.90), (0.90, 0.85), (0.80, 0.83)], 3.5, 10, 0.4, PULLED)],
        [([(0.55, 1.08), (0.66, 1.01), (0.84, 0.965), (0.96, 0.98)], 7.0, 13, 0.45, LIES), ([(1.05, 0.89), (0.86, 0.845), (0.71, 0.85)], 4.5, 8, 0.95, PULLED)],
        [([(1.05, 1.01), (0.84, 0.94), (0.65, 0.93)], 7.0, 10, 0.85, PULLED), ([(0.55, 1.14), (0.62, 1.08), (0.73, 1.07)], 3.0, 12, 0.3, PULLED), ([(0.55, 0.86), (0.64, 0.81), (0.77, 0.79)], 3.0, 8, 0.8, PULLED)]],
    # A slack one down the shin.
    "shin": [
        [([(0.56, 0.66), (0.44, 0.56), (0.30, 0.485), (0.18, 0.47)], 4.0, 13, 0.5, PULLED)], [([(0.54, 0.80), (0.42, 0.65), (0.26, 0.53)], 3.0, 17, 0.15, LIES)],
        [([(1.04, 0.72), (0.90, 0.58), (0.76, 0.49)], 3.0, 15, 0.3, PULLED), ([(-0.05, 0.60), (0.08, 0.54), (0.21, 0.52)], 3.0, 10, 0.75, PULLED)]],
    # Over the shoe, in front and behind.
    "break": [
        [([(0.55, 0.37), (0.41, 0.28), (0.26, 0.205), (0.10, 0.215)], 7.5, 11, 0.75, LIES), ([(-0.05, 0.17), (0.12, 0.105), (0.27, 0.085)], 4.5, 9, 0.6, PULLED)],
        [([(1.00, 0.42), (1.11, 0.32), (1.24, 0.25), (1.39, 0.27)], 6.0, 14, 0.4, LIES), ([(0.55, 0.21), (0.39, 0.14), (0.25, 0.105), (0.13, 0.12)], 6.5, 9, 0.95, PULLED)],
        [([(0.55, 0.27), (0.39, 0.175), (0.22, 0.14), (0.05, 0.19)], 8.5, 12, 0.65, LIES), ([(-0.05, 0.42), (0.10, 0.365), (0.20, 0.35)], 2.5, 9, 0.85, PULLED)]],
    "heel": [
        [([(1.05, 0.31), (0.86, 0.22), (0.70, 0.165), (0.57, 0.19)], 6.5, 11, 0.6, LIES)],
        [([(0.55, 0.36), (0.66, 0.27), (0.84, 0.23)], 4.5, 10, 0.85, PULLED), ([(1.05, 0.17), (0.84, 0.115), (0.70, 0.11)], 4.5, 9, 0.5, PULLED)],
        [([(1.05, 0.23), (0.84, 0.15), (0.64, 0.13)], 6.5, 12, 0.4, PULLED), ([(0.55, 0.40), (0.60, 0.35), (0.71, 0.34)], 2.5, 8, 0.8, PULLED)]],
}
# Short legs hang from the hips and end in the air: 1 is their hem, 2 the fork. A soft pull from the fork, one that falls from the hip to the hem, and one under the seat.
SHORT_FOLDS = {
    "fork": [
        [([(0.02, 1.90), (0.11, 1.98), (0.22, 2.14), (0.33, 2.22)], 4.2, 13, 0.45, PULLED), ([(0.02, 1.66), (0.10, 1.50), (0.17, 1.26)], 2.8, 14, 0.25, PULLED)],
        [([(0.02, 1.80), (0.13, 1.84), (0.27, 1.98), (0.38, 2.02)], 4.0, 14, 0.35, PULLED), ([(0.01, 1.98), (0.08, 2.20), (0.14, 2.42)], 2.4, 11, 0.45, PULLED)],
        [([(0.02, 1.72), (0.12, 1.66), (0.25, 1.70), (0.36, 1.68)], 3.8, 13, 0.40, PULLED), ([(0.02, 1.96), (0.12, 2.12), (0.22, 2.24)], 2.8, 13, 0.35, PULLED)]],
    "side": [
        [([(0.46, 2.30), (0.41, 1.90), (0.37, 1.45), (0.35, 1.05)], 3.4, 16, 0.15, LIES)], [([(0.53, 1.72), (0.44, 1.54), (0.33, 1.46)], 3.8, 13, 0.40, PULLED)],
        [([(0.54, 2.10), (0.44, 1.88), (0.34, 1.76)], 3.6, 14, 0.30, PULLED)]],
    "seat": [
        [([(0.99, 1.78), (0.88, 1.72), (0.74, 1.76), (0.63, 1.84)], 4.0, 13, 0.45, PULLED)], [([(0.99, 1.66), (0.87, 1.66), (0.72, 1.78), (0.60, 1.82)], 4.2, 14, 0.35, PULLED)],
        [([(0.98, 1.84), (0.90, 1.60), (0.84, 1.24)], 3.8, 15, 0.25, PULLED)]],
}
# How much higher and wider all of them are on our own figures, whose folds are few and large.
LOUD = 2.3, 1.30
# How deep the hollow under a fold is, as a share of its height, if not 0.72: beside the fork a deep one made a lump of the cloth over it.
HOLLOWS = {"fork": 0.40, "seat": 0.50}
# How far a fold may stand out (metres), at the seams, where it is the outline of the leg and would be a knob, and in the middle of front and back.
STANDS = 0.0009, 0.0125
# How high over the skin (metres) a hollow has to stay; less than 0: so far it may go in.
INTO = -0.0015


def seed_of(look, how):
    """A number of who wears it and for what, the same every time."""
    return crc32(f"{getattr(look, 'name', '')} {how.get('pattern')}".encode())


def chosen(seed, much, stiff, on_shoe, short=False):
    """The folds of both legs: [(line, high, wide, sharp, pulled, how deep the hollow under it is)] each, and the fine creases that only the map has. One leg bears the weight and is the straighter one; the other gives at the knee."""
    chance, out, fine = np.random.default_rng(seed), ([], []), ([], [])
    bears = int(chance.integers(2))
    small = 1 if much < 0.6 else 2 if stiff else 3
    for place, ways in (SHORT_FOLDS if short else FOLDS).items():
        for leg, way in zip((0, 1), chance.permutation(len(ways))[:2]):
            # What is pressed or stiff breaks over the shoe nearly as others do; what ends over it has nothing to break on.
            share = much ** (0.6 if place in ("break", "heel") else 1.0) * (1.0 if on_shoe or place not in ("break", "heel") else 0.45)
            share *= {"knee": (0.75, 1.35), "hollow": (0.60, 0.80), "break": (1.10, 0.80), "heel": (1.0, 0.80), "shin": (0.8, 1.25)}.get(place, (0.70, 0.85))[0 if leg == bears else 1]
            for line, high, wide, sharp, pulled in ways[way][:small]:
                line = np.array(line) + np.stack([chance.uniform(-0.018, 0.018, len(line)), np.full(len(line), chance.uniform(-0.030, 0.030)) + chance.uniform(-0.012, 0.012, len(line))], axis=1)
                out[leg].append((line, 0.001 * LOUD[0] * high * share * chance.uniform(0.80, 1.20), 0.001 * LOUD[1] * wide * chance.uniform(0.85, 1.25), float(np.clip(sharp + chance.uniform(-0.15, 0.15) + 0.2 * stiff, 0, 1)), pulled, HOLLOWS.get(place, 0.72)))
    for leg in (0, 1):
        for line, high, wide, sharp, _, _ in out[leg]:
            # Beside a fold some short ones run into it, as fine as a pin.
            for _ in range(int(chance.integers(1, 4))):
                a = chance.uniform(0.02, 0.60)
                b = a + chance.uniform(0.20, 0.40)
                part = bent(line, 10)[[int(10 * (len(line) - 1) * share) for share in (a, (a + b) / 2, b)]]
                off = chance.choice((-1, 1)) * chance.uniform(0.030, 0.075)
                fine[leg].append((part + np.stack([np.zeros(3), off * np.array([0.5, 0.9, 1.5])], axis=1), min(0.08 * high + 0.0005, 0.0014), chance.uniform(0.0030, 0.0055), 1.0, PULLED, 0.72))
        # Whiskers: at the hip, where the thigh comes forward.
        for row in range(4 if stiff else 2):
            up, long = 1.90 + 0.11 * row + chance.uniform(-0.03, 0.03), chance.uniform(0.15, 0.24)
            fine[leg].append((np.array([(0.04, up), (0.04 + 0.5 * long, up + 0.05), (0.04 + long, up + 0.06 + 0.03 * row)]), (0.0009 if stiff else 0.0005) * min(much, 1), 0.0036, 1.0, PULLED, 0.72))
    return out, fine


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
        least[nearer], high[nearer] = far[nearer], (np.where(y * np.abs(side) - x * rise * np.sign(side) < 0, -1, 1))[nearer]
        along[nearer] = ((gone[k] + t * (gone[k + 1] - gone[k])) / gone[-1])[nearer]
    return least * high, along


def stands(folds, u, up, round_, heights, thread=0.0):
    """How far the folds stand out, and how far they hang down (metres), at places `u` round a leg and `up` high. `thread`: how far apart the threads are that have to hold them; no ridge is narrower."""
    out, down = np.zeros(u.shape), np.zeros(u.shape)
    for line, high, wide, sharp, pulled, deep in folds:
        line = np.stack([line[:, 0], np.interp(line[:, 1], *zip(*heights))], axis=1)
        some = np.flatnonzero(((up > line[:, 1].min() - 6 * wide) & (up < line[:, 1].max() + 9 * wide)).ravel())
        if not len(some):
            continue
        far, along = lies_at(line, u.ravel()[some], up.ravel()[some], round_.ravel()[some])
        grows = 0.65 + (1.0 if pulled else 0.4) * along
        much = eased(along / 0.24) * (1 - along) ** 0.85 * 1.30 if pulled else np.sin(np.pi * np.clip(along, 0, 1) ** 0.75) ** 1.1 * 1.05
        # A ridge with a back as round as `tip`; over it the cloth comes slowly, under it it goes in at once, and there lies the hollow.
        tip = np.maximum(0.001 * (9.0 - 8.0 * sharp) * grows, 0.75 * thread)
        slope = wide * grows * np.where(far > 0, 1.05, 0.50)
        ridge = np.exp(-(np.hypot(far, tip) - tip) / slope)
        low = 0.75 * wide * grows + 0.35 * tip
        ridge = ridge - deep * np.exp(-((far + 1.9 * low) / (0.95 * low)) ** 2)
        out.ravel()[some] += high * much * ridge * eased(1.6 * (1 - np.abs(far) / (6 * wide)))
        down.ravel()[some] += 0.35 * high * much * np.exp(-(far / (1.2 * wide)) ** 2)
    # No knob on the outline: what would stand far out goes flat, and at the seams nearly all of a fold is its hollow.
    least, most = STANDS
    most = least + (most - least) * np.abs(np.sin(2 * np.pi * u)) ** 3
    return np.where(out > 0, most * np.tanh(out / most), 1.1 * most * np.tanh(out / (1.1 * most))), down * off_the_seams(u)


def off_the_seams(u, wide=0.09):
    """0 on the seams of a leg and 1 from `wide` of the way round away from them: a crease that runs over one lies there in the outline, and was a dark nick."""
    return eased((0.25 - np.abs((u % 0.5) - 0.25)) / wide)


def seated(u, up, heights):
    """The round of the seat, and the shallow way in under it (metres out)."""
    level = np.interp(up, [z for _, z in heights], [a for a, _ in heights])
    hill = lambda a, b, wide, tall: np.exp(-(((u - a + 0.5) % 1.0 - 0.5) / wide) ** 2 - ((level - b) / tall) ** 2)
    return 0.0075 * hill(0.76, 2.24, 0.115, 0.20) - 0.0045 * hill(0.80, 1.90, 0.13, 0.085)


def sculpted(cloth, m, how, follow, look, under=np.inf):
    """The folds go into the mesh of trousers that are cut and hang; `under`: how high the hem of the top over them lies."""
    much, stood = float(how["sculpted"]), standing(cloth.at, follow, look)
    faces, on_shoe = cloth.triangles("left", "right"), m.shoe is not None and not m.short and not how.get("cuff") and how.get("over", 0) < ENDS_HIGH
    normals = normals_of(stood, faces)
    knee = look.joints["LeftLeg"][2]
    fork, low = stood[m.left[m.low, 0]][2], stood[m.left[0]][:, 2].min()
    heights = ((0, 2 * low - fork), (1, low), (2, fork), (3, fork + (fork - knee) / 2)) if m.short else ((0, low), (1, knee), (2, fork), (3, fork + (fork - knee)))
    seed = seed_of(look, how)
    aim, (folds, fine), chance = stood.copy(), chosen(seed, much, bool(how.get("wash")), on_shoe, m.short), np.random.default_rng(seed + 1)
    told = {"seed": seed, "heights": heights, "free": np.zeros(len(stood)), "u": np.zeros(len(stood)), "up": stood[:, 2], "round": np.ones(len(stood)), "out": np.zeros(len(stood)), "legs": {}}
    for number, (name, grid) in enumerate((("left", m.left), ("right", m.right))):
        own = grid[:, ::-1] if number else grid
        places = stood[own]
        round_ = np.linalg.norm(np.diff(places, axis=1), axis=2).sum(axis=1)[:, None] + 0 * places[..., 0]
        u, up = np.linspace(0, 1, own.shape[1])[None] + 0 * places[..., 0], places[..., 2]
        out, down = stands(folds[number], u, up, round_, heights, 0.0065)
        # None at the seam both halves share, none under the hem of the top, and less at the hem itself.
        beside = 1 - eased(np.abs(places[..., 0]) / 0.030)
        free = (1 - beside * np.where((np.arange(len(own)) < m.low)[:, None], eased((up - fork + 0.10) / 0.08), 1)) * eased((under + 0.010 - up) / 0.045)
        ends = 0.55 + 0.45 * eased((up - low) / 0.035)
        form = much ** 0.5 * seated(u, up, heights)
        # The hem bends as the shoe under it asks: it lies higher in front, sinks behind, and is no ring.
        bows, turn = eased(1 - (up - up[0]) / 0.075) * (1.0 if on_shoe else 0.4) * much ** 0.5, chance.uniform(-0.05, 0.05, 2)
        rises = bows * (0.0024 * np.cos(2 * np.pi * (u - 0.25 - turn[0])) + 0.0016 * np.cos(4 * np.pi * (u - 0.17 - 3 * turn[1])))
        waves = bows * 0.0018 * np.cos(6 * np.pi * (u - turn[1] - 0.1 * number))
        step = (free * (ends * out + form + waves))[..., None] * normals[own]
        step[..., 2] += free * (rises - down * ends)
        aim[own] = places + step
        told["free"][own], told["round"][own], told["out"][own] = free * ends, round_, free * ends * out
        told["u"][own[:, :-1]] = u[:, :-1]
        told["legs"][name] = folds[number], fine[number], bool(number)
    some = np.unique(faces)
    skin = SimpleNamespace(points=standing(look.skin.points, look.skin.weights, look), triangles=look.skin.triangles)
    ways, first, side = normals_of(skin.points, skin.triangles), stood[some], np.sign(stood[some][:, 0]) * (stood[some][:, 2] < fork - 0.01)

    def gap(places):
        triangle, shares, foot = near(places, skin)
        out = unit((shares[:, :, None] * ways[skin.triangles[triangle]]).sum(axis=1))
        return dot(places - foot, out), out

    was, _ = gap(first)
    # The skin gives way by a little (it goes in under the cloth), and neither leg goes over to the other side.
    places = aim[some]
    for _ in range(2):
        high, out = gap(places)
        places = places + (np.clip(np.minimum(was, INTO) - high, 0, 0.02) * (np.abs(high) < 0.03))[:, None] * out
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
    cloth.at[every] = places
    if on_shoe:
        ends = m.left[:int(np.searchsorted(stood[m.left[:, 0], 2], low + 0.09))]
        for grid, turn in ((ends, 1), (m.right[:len(ends)], FLIP)):
            cloth.at[grid] = off_skin(m.shoe, (cloth.at[grid] * turn).reshape(-1, 3), how["thick"] + 0.0020).reshape(*grid.shape, 3) * turn
    cloth.sculpted = SimpleNamespace(**told)


def told_on(sheet, cloth, how):
    """What the threads of the mesh cannot hold of these folds, in the bump, and their hollows a breath darker, once the map is painted: lit from in front a fold is hardly seen."""
    told = cloth.sculpted
    drawn = spread(sheet, np.stack([told.up, told.round, told.free, told.out], axis=1), names=("left", "right"))[0]
    full, denim = np.zeros((sheet.size, sheet.size), np.float32), bool(how.get("wash"))
    for name, (folds, fine, turned) in told.legs.items():
        part = sheet.part(name)
        up, round_, free, held = (larger(drawn[..., k])[part.box].astype(float) for k in range(4))
        # (The way round from the threads of the map themselves: it has a jump where it closes.)
        u = across(cloth, sheet, part, name, turned)
        out = free * stands(folds, u, up, round_, told.heights)[0]
        thin = free * off_the_seams(u) * stands(fine, u, up, round_, told.heights)[0]
        sheet.bump[part.box] += (off_the_seams(u) * np.clip(out - held, -0.0022, 0.0022) + thin).astype(np.float32)
        full[part.box] = np.where(np.abs(up) > 0, out + 1.6 * thin, 0)
    light = np.clip(sheet.colour.mean(axis=2), 0, 1)
    shade = HOLLOW * (full - blurred(full, 34)) + 0.9 * HOLLOW * (full - blurred(full, 9))
    # (On white cloth two thirds of it are enough, and denim is rubbed pale along its ridges.)
    sheet.colour *= (1 + np.clip(shade * (1 - 0.35 * light ** 2), -0.26, 0.16 if denim else 0.07))[..., None].astype(np.float32)


def puckered(sheet, part, far, along, high=0.0006):
    """A sewn seam, which draws the cloth beside it into small short folds, none like the next, and lies a little higher on its one side: `far` from it and `along` it (metres)."""
    near_ = np.nonzero(far < 0.018)
    far, along = far[near_], along[near_]
    wave = np.sin(along / 0.0021 + 2.2 * np.sin(along / 0.0170) + 1.3 * np.sin(along / 0.0071 + 1.0)) * (0.6 + 0.4 * np.sin(along / 0.0290 + 2.0))
    sheet.bump[part.box][near_] += (high * wave * eased(far / 0.0020) * np.exp(-far / 0.0055)).astype(np.float32)


def across(cloth, sheet, part, name, turned):
    """How far round the leg (0..1, as `FOLDS` tells it) each point of a part of the map lies."""
    grid = cloth.pieces[name].grid
    count = grid.shape[1]
    share = np.linspace(0, 1, count)
    share = share[::-1] if turned else share
    values = np.broadcast_to(share, grid.shape)
    own = SimpleNamespace(pieces={name: SimpleNamespace(grid=np.arange(grid.size).reshape(grid.shape))}, hidden=set(), upon={})
    fake = SimpleNamespace(cloth=own, size=sheet.size, uv=lambda _: sheet.uv(name))
    return larger(spread(fake, values.reshape(-1, 1))[0][..., 0])[part.box].astype(float)
