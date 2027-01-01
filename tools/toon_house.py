"""
What one person does at home with doors and tools: rings a bell, knocks, opens the fridge and a drawer, wipes a counter, stirs a pot, chops, sweeps, waters a plant.

    python tools/toon_house.py OUT.json BODY.glb [NAME ...]          the movements on this body, each with its measures

Hands and the choice of the way are those of `toon_shop`. New is a hand that goes with a thing that moves (`met`): put right on every picture of it, not at one stop. Checked by `tools/toon_day.py`.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import toon_clear as clear  # noqa: E402
import toon_grip as grip  # noqa: E402
import toon_shop as shop  # noqa: E402
import toon_sure as sure  # noqa: E402
import toon_things as things  # noqa: E402
from toon_day import weighed  # noqa: E402
from toon_moves import FPS, Hand, SHAPES, SIDES, UP, about, frame, track, unit, with_hand  # noqa: E402
from toon_serve import kept, tidy  # noqa: E402
from toon_shop import TOP, Piece, along, chosen, done, hanging, soft, standing_off  # noqa: E402
from toon_till import BACK, counter, moving  # noqa: E402


# ---- hands that go with things
class Path_:
    """The whole way of a hand, picture by picture."""

    def __init__(self, p, F):
        self.a, self.p, self.F = 0.0, p, F

    def at(self, t):
        i = np.clip(np.round(np.asarray(t) * FPS).astype(int), 0, len(self.p) - 1); return self.p[i], self.F[i]


class Ride:
    """From `a` to `z` a spot of the hand is where a thing has it: `place`, `turn`: the thing's, one a picture of the whole movement."""

    def __init__(self, a, z, place, F, spot):
        self.a, self.z, self.place, self.F, self.spot = a, z, place, F, np.asarray(spot, float)

    def at(self, t):
        i = np.clip(np.round(np.clip(t, self.a, self.z) * FPS).astype(int), 0, len(self.place) - 1); return self.place[i] - self.F[i] @ self.spot, self.F[i]


class Flow:
    """From one way into another without a stop: `at` [(second, place, turn)], `go`: how fast it is there (metres a second)."""

    def __init__(self, at, go, spot=(0, 0, 0)):
        t = [x[0] for x in at]; self.a, self.z = t[0], t[-1]; self.t = np.array(t); self.p = CubicHermiteSpline(t, np.array([x[1] for x in at], float), np.array(go, float)); self.R = [Rotation.from_matrix(x[2]) for x in at]; self.spot = np.asarray(spot, float)

    def at(self, t):
        t = np.clip(t, self.a, self.z); k = np.clip(np.searchsorted(self.t, t, "right") - 1, 0, len(self.t) - 2); F = np.empty((len(t), 3, 3))
        for j in range(len(self.t) - 1):
            on = k == j; u = soft((t[on] - self.t[j]) / (self.t[j + 1] - self.t[j])); go = (self.R[j + 1] * self.R[j].inv()).as_rotvec(); F[on] = (Rotation.from_rotvec(np.outer(u, go)) * self.R[j]).as_matrix()
        return self.p(t) - F @ self.spot, F


class Straight(Piece):
    """A `Piece` whose first (`leave`) or last (`come`) stretch is straight: so a hand goes round a bar and off it again without its fingers through it."""

    def __init__(self, *a, leave=(0, 0, 0), come=(0, 0, 0), **k):
        super().__init__(*a, **k); self.leave, self.come = np.asarray(leave, float), np.asarray(come, float)

    def at(self, t):
        u = np.clip((t - self.a) / (self.z - self.a), 0, 1); s = np.interp(u, np.linspace(0, 1, len(self.curve)), self.curve); k = np.linspace(0, 1, 200)[:, None]; p, q = self.p + self.leave, self.q - self.come; way_ = (1 - k) ** 3 * p + 3 * (1 - k) ** 2 * k * (p + self.out) + 3 * (1 - k) * k ** 2 * (q - self.into) + k ** 3 * q; way_ = np.concatenate([[self.p]] * bool(self.leave.any()) + [way_] + [[self.q]] * bool(self.come.any()))
        far = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(way_, axis=0), axis=1))]); far /= far[-1]; r_ = Rotation.from_matrix(self.F); go = (Rotation.from_matrix(self.G) * r_.inv()).as_rotvec(); F = (Rotation.from_rotvec(go * soft((s - self.when[0]) / (self.when[1] - self.when[0]))[:, None]) * r_).as_matrix(); return np.stack([np.interp(s, far, c) for c in way_.T], 1), F


BENT = .40  # how far the wrist is bent back before a hand closes


class Spread:
    """A `piece` with the hand bent back at the wrist by `much` (radians) round a `spot` of it, as it is before it closes round something and after it has let go: the palm looks at the thing. `keys`: [(second, how much of it, 0 to 1)]."""

    def __init__(self, piece, spot, keys, much=BENT):
        self.a, self.piece, self.spot, self.keys, self.much = piece.a, piece, np.asarray(spot, float), keys, much

    def at(self, t):
        p, F = self.piece.at(t); G = F @ about([0, 0, 1.0], -self.much * track(self.keys, t, .02)[:, 0]); return p + (F - G) @ self.spot, G


def coming(T, spot, piece):
    """`piece`: the way of a hand to what it takes at `T["touch"]`."""
    return Spread(piece, spot, [(T["go"] + .1, 0), (T["touch"] - .34, 1), (T["touch"] - .14, 1), (T["touch"] + .02, 0)])


def leaving(T, spot, piece):
    """`piece`: the way of a hand from what it lets go at `T["off"]`."""
    return Spread(piece, spot, [(T["off"] - .02, 0), (T["off"] + .14, 1), (T["off"] + .26, 1), (T["back"] - .1, 0)])


def way(pieces, end, ease=1.5):
    """One way out of pieces, its turns without corners."""
    p, F = along(pieces, np.arange(int(round(end * FPS)) + 1) / FPS); q = Rotation.from_matrix(F).as_quat(); q *= np.concatenate([[1.0], np.cumprod(np.where((q[1:] * q[:-1]).sum(1) < 0, -1.0, 1.0))])[:, None]; return [Path_(p, Rotation.from_quat(gaussian_filter1d(q, ease, axis=0, mode="nearest")).as_matrix())]


def met(b, make, goals, end, most=.45, right=.0008, quick=False, fade=12, also=(), give=.30):
    """`make(low, fix)` with the trunk no deeper than the arms ask for, and the hands put right on every picture of `goals`: [(name, side, from, to (seconds), spot in the hand, places (one a picture, or one), and maybe how the hand is to lie there (the same) and the way (the same) round which it may turn as it likes)].
    A spot may be a call (`foremost`) that finds it in the hand as it is at that picture. `give`: how far (radians) a hand may be asked to turn beyond what was told. `also` [(side, from, to)]: a hand that leans on something has to get there too."""
    n = int(round(end * FPS)) + 1; fix = {s: (np.zeros((n, 3)), np.tile(np.eye(3), (n, 1, 1))) for s in SIDES}; rows = [(k, s, np.arange(int(round(a * FPS)), int(round(z * FPS)) + 1), spot, np.broadcast_to(np.asarray(at, float), (n, 3)), (np.broadcast_to(turn[0], (n, 3, 3)), np.broadcast_to(np.asarray(turn[1], float), (n, 3)) if len(turn) > 1 else None) if turn else None) for k, s, a, z, spot, at, *turn in goals]
    short = lambda c: max([float(c["short"][s][i].max()) for _, s, i, *_ in rows] + [float(c["short"][s][int(a * FPS):int(z * FPS)].max()) for s, a, z in also])
    if quick:
        c = make(.12, fix); c["low"] = .12; c["missed"] = {k: 1000 * float(c["short"][s][i].max()) for k, s, i, *_ in rows}; return c
    low = 0.0
    for _ in range(14):
        c = make(low, fix); far = short(c)
        if far < .0004 or low >= most:
            break
        low += .04 if far < .03 else .08

    def miss(c):
        out = []
        for k, s, i, spot, at, _ in rows:
            p, F = c["at"][s]; out.append(at[i] - p[i] - np.einsum("tij,tj->ti", F[i], np.array([spot(c, s, j) for j in i]) if callable(spot) else np.broadcast_to(np.asarray(spot, float), (len(i), 3))))
        return out
    held = lambda R: Rotation.from_rotvec((v := Rotation.from_matrix(R).as_rotvec()) * np.minimum(1, give / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9))).as_matrix()  # what a wrist does not do is not asked of it harder and harder

    def turned(c):
        out = []
        for _, s, i, _, _, to in rows:
            if to is None:
                out.append(np.zeros((len(i), 3))); continue
            F = c["at"][s][1][i]; v = Rotation.from_matrix(to[0][i] @ np.swapaxes(F, 1, 2)).as_rotvec()
            if to[1] is not None:  # only the way it stands along counts
                a = to[1][i]; b_ = np.einsum("tij,tkj,tk->ti", F, to[0][i], a); x = np.cross(b_, a); far = np.linalg.norm(x, axis=1, keepdims=True); v = x / np.maximum(far, 1e-9) * np.arctan2(far, (b_ * a).sum(1, keepdims=True))
            out.append(v)
        return out
    best = None
    for turn in range(18):
        m, r_ = miss(c), turned(c); worst = max(float(np.linalg.norm(x, axis=1).max()) for x in m)
        if turn > 5 and (best is None or worst < best[0]):  # the elbow goes in steps: a hand near the end of its wrist comes and goes, the nearest counts
            best = (worst, c, low)
        if worst < right and (turn > 5 or max(float(np.linalg.norm(x, axis=1).max()) for x in r_) < .004) or turn == 17 or (turn > 9 and best[0] < .0015):
            break
        if low < most and short(c) > .0004:
            low += .02
        for s in {r[1] for r in rows}:
            i, v, w = (np.concatenate([x for x, r in zip(xs, rows) if r[1] == s]) for xs in ([r[2] for r in rows], m, r_)); o = np.argsort(i, kind="stable"); i, v, w = i[o], v[o], w[o]; t = np.arange(n); much = soft(1 - np.abs(t[:, None] - i[None]).min(1) / fade)[:, None]; over = lambda v: np.stack([np.interp(t, i, x) for x in v.T], 1) * much
            fix[s] = (fix[s][0] + (.9 if turn < 8 else .45) * over(v), held(Rotation.from_rotvec((.8 if turn < 6 else 0) * over(w)).as_matrix() @ fix[s][1]))
        c = make(low, fix)
    if best:
        _, c, low = best
    c["missed"] = {r[0]: round(1000 * float(np.linalg.norm(x, axis=1).max()), 2) for r, x in zip(rows, miss(c))}; c["low"] = round(low, 2); w = [float(np.degrees(np.linalg.norm(x, axis=1).max())) for x in turned(c)]; c["leans"] = [round(max(w), 2)]; c["aslant"] = [round(x, 1) for x in w]; c["apart"] = 0.0; return c


def foremost(b, words, out):
    """The spot of the skin of some fingers that comes first against a surface (`out`: the way out of it), whatever way the hand lies at that picture."""
    known = {}

    def spot(c, side, i):
        v = c["shape"][side][i]; s = grip.skin(b, side); k = (side, v.tobytes())
        if k not in known:
            known[k] = s.posed(v)[np.any([s.of(w) for w in words], 0)]
        p = known[k]; far = p @ (c["at"][side][1][i].T @ -np.asarray(out, float)); on = far > far.max() - .0015; q = p[on].mean(0); return q + (far.max() - far[on].mean()) * (c["at"][side][1][i].T @ -np.asarray(out, float))
    return spot


def carried(b, elbow, arc, more=0.0):
    """How an arm goes: the elbow as near the trunk as `toon_shop` has it or farther out, for the forearm to come round a belly or down to a board; the hand leaves the thigh and comes back to it round the belly too.
    Only a belly that stands in the way counts; `more` where the hand works close before it."""
    wide = 6.7 * max(0.0, b.belly() - .055); far = [(.12, -.95, -.30), (.42, -.85, -.30), (.8, -.5, -.2), (1, -.3, 0)][shop.ELBOWS.index(elbow)]; out = elbow if not wide and far[0] < .2 else np.add(far, [wide * (1 + more), .87 * wide * more, 0]); return out, (arc[0] + .3 * wide, *arc[1:])


def lofty(b, c, sides):
    """How far (degrees) an elbow is higher at the worst moment than people have it over work before them: for a way of holding to be chosen with the elbows low, also when they stand off from the first picture on."""
    return max(max(0.0, float(np.degrees(np.arcsin(np.clip((P[1] - P[0])[:, 1] / b.arm[s][0], -1, 1))).max()) + 52) for s in sides for P in [[np.asarray(c["places"][s + x]) for x in ("Arm", "ForeArm")]])


def at_ribs(b, y, side="Right"):
    """Where a hand is drawn back to beside the trunk, over a counter and behind its edge: (place, how it lies); the elbow is behind it then, the fingers still ahead."""
    k = SIDES[side]; x = max(abs(hanging(b, side)[0][0]), b.side(y - .08, y + .08) + .050) + .012; return np.array([k * x, y + .050, b.at(side + "Arm")[2] + .050]), frame([-.06 * k, -.12, 1], [-.35 * k, -.95, 0])


def homeward(b, a, z, p, F, top, off=(0, .05, -.04), side="Right"):
    """A hand leaves what it has at `a`, goes back along the body over the edge of the counter and only there down to where it hangs at `z`: so neither the elbow goes out nor the wrist hangs."""
    hang, H = hanging(b, side); q, G = at_ribs(b, top, side); t = [a, a + .30 * (z - a), a + .66 * (z - a), z]; at = np.array([p, p + off + [SIDES[side] * (.03 + .8 * b.belly()), 0, 0], q + [SIDES[side] * .3 * b.belly(), 0, 0], hang]); go = [np.zeros(3), *((at[i + 1] - at[i - 1]) / (t[i + 1] - t[i - 1]) for i in (1, 2)), np.zeros(3)]; return Flow(list(zip(t, at, (F, F, G, H))), go)


def glance(b, place, much=.35):
    """Looks at a thing: the head goes so much less than all the way, the eyes do the rest."""
    p = np.asarray(place, float); return ("at", p + [0, much * (b.mouth[1] + .07 - p[1]), 0])


def times(end):
    return np.arange(int(round(end * FPS)) + 1) / FPS


def stepping(ways, call):
    """`call()` with feet that step: `ways` [(from, to (seconds), foot, how far (aside, ahead) from where it first stood by then)]; the hips go along over them."""
    old = shop.solve; feet = {s: [(0.0, (0, 0), 0.0)] for s in SIDES}
    for a, z, s, to in ways:
        feet[s] += [(a, feet[s][-1][1], 0.0), (z, tuple(to), 0.0)]
    try:
        shop.solve = lambda b, length, hands, **k: old(b, length, hands, **{**k, "feet": {s: x + [(length, x[-1][1], 0.0)] for s, x in feet.items()}}); return adding(call, hips=lambda t: over(ways, t))
    finally:
        shop.solve = old


def over(ways, t):
    """How far from where they were the hips of somebody are whose feet go `ways`: between them, a little before them."""
    out = np.zeros((len(t), 3))
    for s in SIDES:
        was = np.zeros(2)
        for a, z, foot, to in ways:
            if foot == s:
                out[:, [0, 2]] += .5 * np.outer(soft((t - a + .10) / (z - a + .15)), to - was); was = np.array(to, float)
    return gaussian_filter1d(out, 3, axis=0, mode="nearest")


def adding(call, **more):
    """`call()` with so much more of what the trunk does (`hips`, `twist`, `bend`): each a call that gives it for all pictures."""
    old = shop.solve

    def solve(b, length, hands, **k):
        t = times(length)
        for what, add in more.items():
            now = np.array([np.ravel(v) for v in track(list(k.get(what, ((0, (0, 0, 0) if what == "hips" else 0),))), t, .02)]); now = now + np.reshape(add(t), now.shape); k[what] = [(x, tuple(v) if what == "hips" else float(v[0])) for x, v in zip(t, now)]
        return old(b, length, hands, **k)
    shop.solve = solve
    try:
        return call()
    finally:
        shop.solve = old


def kneeing(keys, call):
    """`call()` with the knees giving way: `keys` [(second, how far (metres) the pelvis goes down)], the feet staying."""
    return adding(call, hips=lambda t: np.outer(-track(keys, t, .10)[:, 0], UP))


def at_met(c, goals):
    return {k: [round((a + z) / 2, 2), c["missed"][k]] for k, _, a, z, *_ in goals}


# ---- the bell
RING = ((-.02, .10, .06), (1.15, 1.62, .85), (1.22, 1.62, .85), (1.25, 1.55, .85), (.30, .65, .80), (.45, .65), .9)  # the forefinger out, the others closed
BELL, PRESS, PROUD = 1.35, .004, .010  # how high a bell is, how far its button goes in, how far it stands out of the plate


def intercom():
    """On its post: a plate with a grille and a button, the front of the button at the origin."""
    return [things.box((.24, 2.1, .10), (0, 1.05 - BELL, .062), "#d8cfc0"), things.box((.10, .19, .012), (0, .035, .006), "#3a4147")] + [things.box((.060, .004, .002), (0, .075 + .011 * i, -.0008), "#8d979e") for i in range(5)] + [things.box((.040, .014, .002), (0, .035, -.0008), "#f0e6b0"), things.tube(.019, .004, (0, 0, 0), "#aeb6bb", "z")]


def tucked(s, v, word):
    """A closed hand with the thumb laid over a bone (`word`) of its fingers."""
    p, n = s.posed(v, True); on = s.of(word); q = p[on][n[on] @ [.0, 1.0, 0] > .6]; aim = (q if len(q) else p[on]).mean(0) + [0, .001, 0]; return grip.oppose(s, v, lambda z: np.linalg.norm(z - aim, axis=-1) - .001, aim, (.2, .5, .9, .5, .6))


def ring_bell(b):
    """Finds the button, puts the forefinger on it and presses, takes the hand back, brings the ear a little nearer and looks up to who will answer."""
    S = b.at("RightArm"); spot = np.array([-.10, BELL, max(S[2] + .74 * b.reach + .165 + .6 * b.belly(), b.front(BELL - .10) + .345)]); T = {"go": .40, "touch": 1.25, "in": 1.36, "out": 1.66, "off": 1.78, "back": 2.65, "end": 4.2}; end = T["end"]; t = times(end); hang, H = hanging(b); s = grip.skin(b, "Right"); shape = kept(b, "ring", lambda: tucked(s, grip.flat(RING), "Middle2")); p = s.posed(shape)[s.of("Index")]; face = spot + [.05, .10, .0]; door = np.array([.55, b.high + .15, spot[2] + .2])
    deep = PRESS * track([(0, 0), (T["touch"], 0), (T["in"], 1), (T["out"], 1), (T["off"], 0), (end, 0)], t, .015)[:, 0]; button = spot + np.outer(deep, [0, 0, 1.0])

    def one(roll, dip, how, quick=False):
        elbow, arc = carried(b, *how); F = frame([.10, -dip, 1], [np.sin(roll), -np.cos(roll), 0]); tip = p[(p @ F.T)[:, 2] > (p @ F.T)[:, 2].max() - .0015].mean(0); goals = [("on the button", "Right", T["touch"], T["off"], foremost(b, ["Index"], [0, 0, -1.0]), button - [0, 0, .0004])]

        def make(low, fix):
            a = spot - F @ tip; pieces = way([Piece(T["go"], T["touch"], hang, a, H, F, [-arc[0], arc[1], arc[2]], [0, .02, .10], when=(.05, .80)), Ride(T["touch"], T["off"], button, np.tile(F, (len(t), 1, 1)), tip), Piece(T["off"], T["back"], a, hang, F, H, [0, -.01, -.10], [arc[0], -arc[1], -arc[2]], curve=BACK, when=(.25, 1))], end)
            return tidy(swinging(b, end, lambda: weighed([(0, 0), (.5, 0), (1.3, -.5), (1.8, -.4), (2.9, .7), (3.8, .5), (end, 0)], lambda: done(b, end, {"Right": (pieces, [(0, "loose"), (T["go"] + .15, "loose"), (T["touch"] - .25, shape), (T["off"] + .10, shape), (T["back"] - .25, "loose"), (end, "loose")])},
                             [(0, (0, 0, 0)), (.12, (0, 0, 0)), (.45, glance(b, spot)), (T["out"], glance(b, spot)), (2.15, ("at", face)), (2.6, (-.22, .05, -.24)), (3.05, (-.20, .04, -.25)), (3.6, (.26, -.04, .02)), (3.9, (.22, -.03, .02)), (end, (0, 0, 0))], low, fix, elbow=elbow, twist=.24, hips=.0), aside=.036, tilt=.05, stoop=[(0, 0), (.45, 0), (T["touch"], .07), (T["out"], .07), (2.4, .01), (3.05, .05), (3.7, 0), (end, 0)])), b)
        c = met(b, make, goals, end, quick=quick); c["props"] = {"wall": {"pieces": intercom(), "track": things.rows([spot + [0, 0, PROUD]], np.eye(3))}, "button": {"pieces": [things.tube(.0145, PROUD + .004, (0, 0, PROUD / 2 + .002), "#e8ebed", "z")], "track": things.rows(button, np.eye(3))}}; c["marks"] = T; c["met"] = at_met(c, goals); return c
    return chosen([(r, d) for r in (.1, .35, .6) for d in (-.15, .1)], one, ("Right",), T["go"], T["back"], 2)


# ---- the door
KNOCK = ((.95, 1.72, .95), (.98, 1.74, .95), (1.05, 1.72, .95), (1.12, 1.66, .95), (.35, .72, .62), (.55, .75), .9)


def leaf():
    """A front door, its face at the origin, the floor below it `BELL` down."""
    wood, dark = "#8a5a3a", "#744a2f"; return [things.box((.84, 2.08, .045), (0, 1.04 - BELL, .0235), wood)] + [things.box((.60, h, .004), (0, y - BELL, .0005), dark) for y, h in ((.52, .66), (1.42, .86))] + [things.tube(.011, .006, (0, 1.52 - BELL, -.002), "#c9ced3", "z"), things.tube(.024, .05, (.34, 1.02 - BELL, -.025), "#c9ced3", "z")]


def knock(b):
    """Comes up with a loose fist and knocks three times from the wrist and the elbow, waits with the head a little to the side, and lets the arm down."""
    S = b.at("RightArm"); spot = np.array([-.12, min(BELL, b.high + .06), S[2] + .70 * b.reach + .13 + .6 * b.belly()]); hit = [37 / 30, 1.5, 53 / 30]; t = times(4.0); T = {"go": .40, "touch": hit[0], "off": hit[2] + .04, "back": 2.95, "end": 4.0}; end = T["end"]; hang, H = hanging(b); s = grip.skin(b, "Right"); shape = grip.flat(KNOCK); p = s.posed(shape)[s.of("Index2") | s.of("Middle2") | s.of("Index1") | s.of("Middle1")]; face = np.array([0, b.high + .15, spot[2]])

    def one(rise, roll, how, quick=False):
        elbow, arc = carried(b, *how); fore = lambda x: frame([.12, np.sin(x), np.cos(x)], [np.sin(roll) * .9, -np.cos(x) * np.cos(roll), np.sin(x) * np.cos(roll)]); F = fore(rise); G = fore(rise + .42); z = (p @ F.T)[:, 2]; tip = p[z > z.max() - .003].mean(0); tip = tip + F.T @ [0, 0, z.max() - (F @ tip)[2]]
        goals = [(f"knock {i + 1}", "Right", x, x, foremost(b, ["Index", "Middle"], [0, 0, -1.0]), spot - [0, 0, .0004]) for i, x in enumerate(hit)] + [(f"off the door {i + 1}", "Right", x + 1 / FPS, x + 1 / FPS, foremost(b, ["Index", "Middle"], [0, 0, -1.0]), spot - [0, 0, .003]) for i, x in enumerate(hit)]

        def make(low, fix):
            a = spot - F @ tip; q = spot + [0, .035, -.095] - F @ tip - (G - F) @ (.35 * tip); wait = spot + [-.03, .03, -.06] - G @ tip; keys = [(hit[0] - .13, q, G)]
            for i, x in enumerate(hit):
                keys += [(x, a, F)] + ([(x + .15, q + [0, 0, .015 * i], G)] if i < 2 else [])
            pieces = way([Piece(T["go"], keys[0][0], hang, q, H, G, [-arc[0], arc[1], arc[2]], [0, .03, .08], when=(.05, .80)), Flow(keys, [np.zeros(3)] * len(keys)), Flow([(hit[2], a, F), (hit[2] + .40, wait, G)], [np.zeros(3)] * 2), Piece(hit[2] + .55, T["back"], wait, hang, G, H, [-.8 * b.belly(), -.01, -.06], [arc[0], -arc[1], -arc[2]], curve=BACK, when=(.25, 1))], end, .6)
            beat = track([(0, 0), (hit[0] - .34, 0)] + [k for x in hit for k in ((x - .20, -1), (x - .06, 1))] + [(hit[2] + .35, 0), (end, 0)], t, .03)[:, 0]
            return tidy(swinging(b, end, lambda: adding(lambda: weighed([(0, 0), (.5, 0), (1.2, -.5), (1.9, -.4), (3.0, .6), (3.6, .4), (end, 0)], lambda: done(b, end, {"Right": (pieces, [(0, "loose"), (T["go"] + .1, "loose"), (hit[0] - .3, shape), (hit[2] + .30, shape), (T["back"] - .2, "loose"), (end, "loose")])},
                             [(0, (0, 0, 0)), (.12, (0, 0, 0)), (.45, glance(b, spot)), (hit[1], glance(b, spot)), (2.1, ("at", face)), (2.5, (-.12, .06, -.14)), (3.1, (-.10, .05, -.13)), (3.6, (0, .0, 0)), (end, (0, 0, 0))], low, fix, elbow=elbow, twist=.24, hips=.0), aside=.036, tilt=.05), twist=lambda t: .060 * beat, hips=lambda t: np.outer(beat, [0, 0, .008]))), b)
        c = met(b, make, goals, end, quick=quick, fade=4); c["props"] = {"door": {"pieces": leaf(), "track": things.rows([spot], np.eye(3))}}; c["marks"] = T; c["met"] = at_met(c, goals); return c
    return chosen([(r, o) for r in (.0, .3, .6) for o in (.2, .5, .75)], one, ("Right",), T["go"], T["back"], 2)


# ---- round bars: handles, sticks
def bar_grip(b, radius, slant=0.0, high=0.0, roll=0.0, side="Right"):
    """A hand closed round a thin bar that stands towards the thumb, leaning `slant` to the fingers; the thing is told from a place `high` below the hand and turned by `roll` in it."""
    g = kept(b, ("bar", radius, slant, side), lambda: grip.cup(b, side, (radius, radius, .30), 0.0, slant)); return grip.Grip(g.shape, g.at - g.turn[:, 1] * high, g.turn @ about(UP, np.array([-roll]))[0], g.far, g.told)


def thumbed(s, v, far, at, radius, how):
    """Lays the thumb on a closed hand: "over", round the bar from the other side and down on the ends of the first two fingers, or "beside", along the forefinger, as a hand hooks a thing it draws. It points the way the fingers lie, never off along the bar."""
    w = v.copy(); tip, free = s.of("Thumb3"), np.flatnonzero(s.of("Thumb2") | s.of("Thumb3")); whole = s.of("Thumb"); p, n = s.posed(w, True); on = np.any([s.of(f) for f in ("Index", "Middle", "Ring")], 0); q, m = p[on], n[on]; tree = cKDTree(q); two = np.any([s.of(f + j) for f in ("Index", "Middle") for j in "23"], 0); top = np.quantile(p[two][:, 1], .97); mid = (p[s.of("Middle3")][:, 2] * s.sign).mean(); ahead = p[s.of("Index2")][:, 0].mean() - .006; over_ = how == "over"

    def deep(x):
        d, i = tree.query(x, k=3); return np.where(d[:, 0] < .012, ((x[:, None] - q[i]) * m[i]).sum(-1).mean(1), d[:, 0])

    def cost(x):
        w[12:17] = x; p = s.posed(w); e = p[tip]; bar_ = float(far(p[whole]).min()); off = lambda v, much: (max(0.0, float(v)) / much) ** 2
        return 3 * off(-deep(p[free]).min() - .0005, .001) + off(deep(e).min() - .0008, .003) + 3 * off(-.0003 - bar_, .0007) + off(e[:, 1].max() - top - .011, .006) + off(mid - .002 - (e[:, 2] * s.sign).min(), .006) + .5 * off(ahead - e[:, 0].max(), .006) + over_ * (off(at[1] + radius + .004 - e[:, 1].mean(), .003) + off(bar_ - .002, .006)) + (not over_) * off(e[:, 1].mean() - at[1], .004) + .25 * ((x[3] - .5) ** 2 + (x[4] - .6) ** 2) + 2 * (np.linalg.norm(x[:3]) - 1) ** 2 + 20 * (max(0, -.1 - x[3]) + max(0, -.05 - x[4]) + max(0, x[3] - 1.1) + max(0, x[4] - 1.3)) + 3 * max(0, x[2] - .9) ** 2
    w[12:17] = min((minimize(cost, x, method="Nelder-Mead", options={"maxiter": 400, "xatol": 2e-3, "fatol": 1e-3}) for x in ((.4, .6, .7, .3, .4), (.5, .5, .6, -.05, .2), (.6, .2, .7, .5, .9), (.2, .8, .5, .5, .6), (.1, .5, .85, .6, .8), (.5, .8, .3, .4, .8))), key=lambda r: r.fun).x; return w


def fist(b, radius, side="Right", slant=0.0, high=0.0, roll=0.0, thumb=None):
    """A hand closed round a bar that stands towards the thumb, leaning `slant` to the fingers as a stick does that lies aslant in the palm (it lies well from nought to .35): the bar where all four fingers bend nearly alike round it, no finger in the bar or in the palm, the thumb over their ends. `high`, `roll`: as in `bar_grip`. `thumb` ("over", "beside": `thumbed`): the fingers closed farther too, the bar deeper in them, as a hand has what it works with."""
    def make():
        s = grip.skin(b, side); k = s.sign; palm, out = s.points[s.of("")], s.normals[s.of("")]; tree = cKDTree(palm); turn = about([0, 1.0, 0], np.array([slant * k]))[0] @ grip.axes(y=unit(s.rest[side + "HandIndex1"] - s.rest[side + "HandPinky1"]) * [.7, 1, 1], z=[1.0, 0, 0]); v = grip.flat(((.8, 1.3, .6),) * 4 + ((.2, .65, .85), (.55, .5), .9)); bar_ = grip.bar(radius); bones = [[np.flatnonzero(s.of(f + str(j)))[::2] for j in (1, 2, 3)] for f in grip.FINGERS]; balls = [np.flatnonzero(s.of("") & (s.weights[:, 3 * g + 1] > .04)) for g in range(4)]
        ways = np.array([(a, c) for a in np.arange(.10, 1.62 if thumb else 1.45, .09) for c in np.arange(.50, 1.80, .09)]); loose, likes = ([.1, 1, .6], (3.2, 1.05, 3.2, 1.5)) if thumb else ([.3, 1, 1], (.5, .8, .3, 1.2)); near = 5 * ((ways[:, None] - ways[None]) ** 2).sum(2); last = lambda c: .42 * c + .1

        def bent():
            """The hand with all fingers bent every way, and how deep the end of each is in the palm then."""
            hands = np.array([s.posed(np.concatenate([np.tile([a, c, last(c)], 4), v[12:]])) for a, c in ways]); deep = []
            for rows in bones:
                q = hands[:, rows[2]]; _, i = tree.query(q.reshape(-1, 3)); deep.append(np.maximum(0, -((q.reshape(-1, 3) - palm[i]) * out[i]).sum(1).reshape(q.shape[:2]).min(1)))
            return hands, deep
        hands, deep = kept(b, ("bends", side, bool(thumb)), bent); tries = []
        for ahead in np.arange(-.028, .0021, .004) if thumb else np.arange(-.026, .0061, .004):
            low = grip.seat(s, v, bar_, turn, [.9 * b.knuckle + ahead, 0, 0], [0, 1, 0], s.of(""), .0008, .06)
            for up in (0, .002, .004):
                at = low + [0, up, 0]; far = grip.placed(bar_, at, turn); costs = []
                for rows, ball, sunk in zip(bones, balls, deep):  # what every bend costs every finger: off the bar, in it, in the palm, the ball of the hand below it in the bar
                    d = np.stack([far(hands[:, x]).min(1) for x in rows], 1); costs.append(((np.maximum(0, d - .0004) / .003) ** 2 * loose).clip(0, 30).sum(1) + (np.minimum(0, d.min(1) + .0004) / .0006) ** 2 + (np.maximum(0, sunk - .001) / .0015) ** 2 + (np.minimum(0, far(hands[:, ball]).min(1, initial=1) + .0010) / .0007) ** 2 + likes[0] * (ways[:, 0] - likes[1]) ** 2 + likes[2] * (ways[:, 1] - likes[3]) ** 2 + (bool(thumb) * np.maximum(0, at[0] + turn[0, 1] / turn[2, 1] * hands[:, rows[1]][:, :, 2].mean(1) + .5 * radius - hands[:, rows[1]][:, :, 0].mean(1)) / .002) ** 2)
                total, came = costs[0], []
                for c in costs[1:]:  # neighbours bend alike
                    w = total[:, None] + near; came.append(w.argmin(0)); total = w.min(0) + c
                i = [int(total.argmin())]
                for c in came[::-1]:
                    i.append(int(c[i[-1]]))
                tries.append((float(total.min()) + (up / .004) ** 2, len(tries), at, far, ways[i[::-1]]))
        _, _, at, far, bends = min(tries, key=lambda x: x[:2])
        for g, ((a, c), rows) in enumerate(zip(bends, bones)):  # and the last of it finely
            best = (9e9, None)
            for x in (-.04, 0, .04):
                for y in np.arange(-.09, .10, .03):
                    v[3 * g:3 * g + 3] = [a + x, c + y, last(c + y)]; q = s.posed(v); d = min(float(far(q[r_]).min()) for r_ in rows); best = min(best, (abs(d - .0003) * (3 if d < .0002 else 1) + .0004 * abs(x), tuple(v[3 * g:3 * g + 3])))
            v[3 * g:3 * g + 3] = best[1]
        if thumb:
            w = thumbed(s, v, far, at, radius, thumb); return grip.Grip(w, at, turn, far, grip.judged(s, w, far))
        p, n = s.posed(v, True); best = None
        for word, first in [(w, x) for x in ((.2, .5, .9, .5, .6), (.35, .4, 1.0, .3, .4), (.05, .3, 1.1, .7, .4), (.0, .7, .9, .6, .8)) for w in ("Middle3", "Index3", "Middle2")]:  # over the ends of the fingers, from out of the palm and not along it
            on = s.of(word); q = p[on][n[on] @ [-.3, 1.0, 0] > .6]; aim = (q if len(q) else p[on]).mean(0) + [0, .001, 0]; w = grip.oppose(s, v, lambda z, t=aim: np.linalg.norm(z - t, axis=-1) - .001, aim, first, avoid=far); q = s.posed(w); d = float(far(q[s.of("Thumb")]).min()); free = float(cKDTree(q[~s.of("Thumb")]).query(q[s.of("Thumb3")])[0].min()); tip = float(np.linalg.norm(q[s.of("Thumb3")] - aim, axis=1).min())
            bad = 1000 * (max(0, -.0004 - d) * 2 + 3 * max(0, d - .0015) + max(0, .0012 - free) + max(0, tip - .0025)) + 8 * max(0, .7 - w[14] / float(np.linalg.norm(w[12:15]))) + 250 * max(0, float(q[s.of("Thumb3")][:, 1].max() - q[np.any([s.of(f + k_) for f in ("Index", "Middle") for k_ in "23"], 0)][:, 1].max()) - .012); best = min([best] * bool(best) + [(bad, len(best or ()), grip.Grip(w, at, turn, far, grip.judged(s, w, far)))], key=lambda x: x[0])
            if bad < .3:
                break
        return best[2]
    g = kept(b, ("fist", radius, side, slant, thumb), make); return grip.Grip(g.shape, g.at - g.turn[:, 1] * high, g.turn @ about(UP, np.array([-roll]))[0], g.far, g.told)


def forearm(b, side, at, wide=.35, trunk=None):
    """Which way the forearm comes to a hand that has a thing at `at` (one a picture): the elbow low and a little out."""
    S = b.at(side + "Arm") + (0 if trunk is None else trunk); up, low = b.arm[side]; d = at - S; far = np.linalg.norm(d, axis=1, keepdims=True); u = d / far; far = np.clip(far, abs(up - low) + .02, .985 * (up + low)); pole = np.array([wide * SIDES[side], -1, -.25]); pole = unit(pole - (u @ pole)[:, None] * u); c = np.clip((up ** 2 + far ** 2 - low ** 2) / (2 * up * far), -1, 1); return unit(S + u * far - (S + up * (c * u + np.sqrt(1 - c ** 2) * pole)))


def round_bar(g, y, f, roll=0.0):
    """How a hand (`g`) lies on a bar that stands along `y`, turned round it till the wrist is as straight as it goes for a forearm that comes along `f`; `roll`: so much farther."""
    out = lambda a, y: unit(a - (a * y).sum(-1, keepdims=True) * y); own = g.turn[:, 1]; e = out(np.array([1.0, 0, 0]), own); A = np.stack([e, own, np.cross(e, own)], 1); y = np.broadcast_to(y, f.shape); w = out(f, y); return about(y, np.full(len(y), float(roll))) @ np.stack([w, y, np.cross(w, y)], 2) @ A.T


def rolled(g, R, f, roll=0.0):
    """The grip on a thing that stands as `R`, turned round it till the wrist is straight for a forearm along `f`: so the thing keeps its own way of standing."""
    d = (round_bar(g, R[None, :, 1], np.asarray(f)[None], roll)[0] @ g.turn).T @ R; return grip.Grip(g.shape, g.at, g.turn @ about(UP, np.array([np.arctan2(d[0, 2], d[0, 0])]))[0], g.far, g.told)


def idling(keys, call, shape="loose", elbow=(.45, -1, -.35), with_hips=False):
    """`call()` with something for the left arm to do that has no work: `keys` [(second, None) hanging, or (second, wrist, fingers point to, palm faces)]; `with_hips`: what it lies on goes with the hips."""
    old = shop.solve

    def solve(b, length, hands, **k):
        t = times(length); off = np.interp(t, *b.idle["Left"]) if "Left" in getattr(b, "idle", {}) else np.zeros(len(t)); off = np.minimum(.45 * off, .07) if with_hips else off; told = [x if x[1] is None else (*x, np.zeros(3)) for x in keys]  # led out of the clothes by as much as `chosen` finds it in them
        if with_hips:
            on = [x for x in keys if x[1] is not None]; go = track(list(k["hips"]), t, .12); told = [x for x in told if x[1] is None and x[0] < on[0][0]] + [(float(x), on[0][1] + go[int(round(x * FPS))] + [off[int(round(x * FPS))], 0, 0], *on[0][2:], np.zeros(3)) for x in np.arange(on[0][0], on[-1][0] + .01, .2)] + [x for x in told if x[1] is None and x[0] > on[-1][0]]
        return old(b, length, {**hands, "Left": Hand(told, [(0, "loose"), (keys[-1][0], "loose")] if shape == "loose" else shape, elbow=elbow, bulge=.02, aside=off)}, **k)
    try:
        shop.solve = solve; return call()
    finally:
        shop.solve = old


def on_hip(b, at, till, end, call):
    """The left hand on the hip from `at` to `till`, the elbow out."""
    y = b.at("Hips")[1] + .10; place = np.array([b.side(y - .10, y + .06) + .040, y, b.at("Hips")[2] - .035]); lies = (place, (-.30, -.45, .85), (-1, -.10, -.25)); shape = grip.flat(((.35, .45, .2), (.40, .50, .25), (.45, .55, .3), (.5, .6, .3), (.45, .75, .3), (.1, .1), .8))
    return idling([(0, None), (at - .75, None), (at, *lies), (till, *lies), (till + .75, None), (end, None)], call, [(0, "loose"), (at - .5, "loose"), (at, shape), (till, shape), (till + .4, "loose"), (end, "loose")], (1, -.25, -.75), True)


def beside(b):
    """How far aside a hand leans on something, its arm clear of the trunk."""
    return max(abs(b.at("LeftArm")[0]) + .07, b.side(b.at("Hips")[1] + .10, b.high - .15) + .06)


def propped(b, spot, yaw, at, till, end, call, tip=.44, elbow=None, ahead=0.0):
    """The left hand flat on what stands before one, some weight on it, from `at` to `till`; `tip`: how far its ball is up, `elbow`: where the elbow goes; `ahead`: how far before the ribs it comes up and goes down, where there is room before the edge: the elbow stays under it then."""
    g = kept(b, "flat left", lambda: shop.flat_grip(b, "Left")); v = g.shape.copy(); v[:12:3] -= .9 * tip; F = about(UP, np.array([yaw]))[0] @ about([1.0, 0, 0], np.array([tip]))[0] @ frame([0, 0, 1], [0, -1, 0])  # the ball of the hand a little up, so that the wrist need not bend square
    q = np.asarray(spot, float) - F @ g.at; q[1] += spot[1] - float((grip.skin(b, "Left").posed(v) @ F.T + q)[:, 1].min()); lies = (q, F[:, 0], F[:, 1]); over_ = (q + ([0, .07, .02] if ahead > .1 else [.02, .07, -.03]), F[:, 0], F[:, 1]); side, G = at_ribs(b, spot[1], "Left"); back = (side + [0, -.35 * ahead, ahead], G[:, 0], G[:, 1])  # past the trunk and over the edge, not through it
    t = times(end); on = soft(np.minimum(t - at + .35, till + .35 - t) / .30)[:, None]; way_ = np.array(elbow if elbow is not None else (1.3 + 6 * max(0.0, b.belly() - .055), -.45, -.9)) * on + np.array([.10 + 2 * max(0.0, b.belly() - .055), -1.0, -.20] if ahead > .1 else [.25 + 2 * max(0.0, b.belly() - .055), -.55, -1.0]) * (1 - on)  # round a belly, not in it; on the way behind the hand
    return idling([(0, None), (at - 1.05, None), (at - .50, *back), (at - .15, *over_), (at, *lies), (till, *lies), (till + .18, *over_), (till + .55, *back), (till + 1.15, None), (end, None)], call, [(0, "loose"), (at - .6, "loose"), (at - .2, SHAPES["open"]), (at + .05, v), (till, v), (till + .35, SHAPES["open"]), (till + .8, "loose"), (end, "loose")], way_)


def leant(b):
    """Where the elbow of an arm is that leans on something: low, and out round a belly only."""
    return 1.0 + 3 * max(0.0, b.belly() - .055), -1, -.6


def swinging(b, end, call, much=1.0):
    """The left arm goes along with the other: back as that one goes up, a little ahead and bent while one waits, and home; `much`: how far."""
    hang, H = hanging(b, "Left"); back, fore = hang + np.multiply([.012, .012, -.075], much), hang + np.multiply([.006, .050, .100], much); return idling([(0, None), (.35, None), (1.15, back, (.05, -1, -.10), (-1, 0, -.1)), (1.8, back + [0, 0, .02], (.05, -1, -.10), (-1, 0, -.1)), (.62 * end, fore, (.0, -1, .05 + .28 * much), (-1, -.05, -.1)), (.76 * end, fore + np.multiply([0, -.01, -.015], much), (.0, -1, .05 + .26 * much), (-1, -.05, -.1)), (end - .15, None), (end, None)], call)


def loosed(b, g, side="Right", room=9.0):
    """The hand open before a bar it is about to close round, or has just let go: how, and which way it comes to it (in the axes of the hand): from the front, the bar going in over the ends of the fingers to the palm.
    All four fingers open alike, as far as they stay clear of it on the way and while they close, and no farther past it than there is `room`; the thumb opens by itself. All this whether the wrist bends back as it is told (`Spread`) or its stiffness keeps it from it."""
    def make():
        s = grip.skin(b, side); thumb = s.of("Thumb"); start = g.shape; steps = (.006, .012, .02, .03, .045, .06, .08, .10, .12); rest = np.array([.12, .22, .10] * 4); tried = []; back = [(h, about([0, 0, 1.0], np.array([-x * float(soft(h / .035))]))[0]) for h in steps for x in (0, BENT)]; worst = lambda v, way_, on: min([float(g.far(s.posed(v)[on]).min())] + [float(g.far((s.posed(v)[on] - g.at) @ R.T + g.at - way_ * h).min()) - (0 if on is thumb else .2 * min(h, .04)) for h, R in back]); closing = lambda of, x, on: min(float(g.far(s.posed(of(x * u))[on]).min()) for u in (.25, .5, .75))
        fingers = lambda x: np.concatenate([start[:12] * (1 - x) + rest * x, start[12:]])
        for x in np.arange(.4, 1.01, .1):
            long = float(s.posed(fingers(x))[~thumb][:, 0].max()) - g.at[0]
            for a in (.3, .5, .7, .9, 1.1, 1.4):
                way_ = np.array([np.cos(a), np.sin(a), 0]); d = min(worst(fingers(x), way_, ~thumb), closing(fingers, x, ~thumb) + .001); tried.append((1000 * max(0, .001 - d) + 400 * max(0, long - room) + 3 * abs(x - .9) + .8 * abs(a - .6), len(tried), x, way_))
        _, _, x, way_ = min(tried, key=lambda q: q[:2]); v = fingers(x); tried = []
        for aim in ((a, c, e) for a in (-.3, 0, .3, .6) for c in (-.3, 0, .3) for e in (-.6, -.3, 0, .2)):
            for bend in (.3, .7, 1.0):
                to = np.array([*(start[12:15] + aim), *(start[15:17] * (1 - bend) + .12 * bend)]); at = lambda u: np.concatenate([v[:12], start[12:17] * (1 - u) + to * u, v[17:]]); w = at(1.0); d = min(worst(w, way_, thumb), closing(at, 1.0, thumb) + .001); gap = float(g.far(s.posed(w)[s.of("Thumb3")]).min()); tried.append((1000 * max(0, .001 - d) + 60 * max(0, .025 - gap) + 1.2 * float(np.abs(aim).sum()) + .4 * abs(bend - .7), len(tried), w))
        return min(tried, key=lambda q: q[:2])[2], way_
    return kept(b, ("loosed", side, round(room, 3), *np.round(g.shape, 3), *np.round(g.at, 4)), make)


def grasping(T, ready, shape):
    """How a hand is that takes something at `T["touch"]` and lets it go at `T["off"]`: open well before it comes there, closed as it arrives, all fingers together, and open again before it leaves."""
    return [(0, "loose"), (T["go"] + .12, "loose"), (T["touch"] - .34, ready), (T["touch"] - .03, ready), (T["touch"] + .11, shape), (T["off"] - .14, shape), (T["off"], ready), (T["off"] + .30, ready), (T["back"] - .15, "loose"), (T["end"], "loose")]


def turned_by(pieces, angle, at=(0, 0, 0)):
    R = about(UP, np.array([angle]))[0]; return [{**p, "points": (np.array(p["points"]) @ R.T + at).round(5).tolist()} for p in pieces]


# ---- the fridge
WIDE, HANDLE, OFF, THICK = .50, .009, .082, .055  # the door; its handle: half as thick, how far before it; how thick the door is


def fridge():
    """(what stands, the door from its hinge, the handle from its middle); the front of the door at z nought, the floor at y nought, the hinge at x nought on the right."""
    white, inner, glass = "#e9ecee", "#f7f9fa", "#bcd3da"; w, h, d, low = WIDE, 1.52, .52, .12; z = THICK + .004; wall = .035
    food = lambda x, y, r, tall, c: things.tube(r, tall, (x, y + tall / 2, z + .17), c)
    body = [things.box((w, .10, d), (w / 2, .05, z + d / 2), "#7e878c"), things.box((wall, h - 2 * wall, d), (wall / 2, low + h / 2, z + d / 2), white), things.box((wall, h - 2 * wall, d), (w - wall / 2, low + h / 2, z + d / 2), white), things.box((w, wall, d), (w / 2, low + wall / 2, z + d / 2), white), things.box((w, wall, d), (w / 2, low + h - wall / 2, z + d / 2), white), things.box((w - 2 * wall, h - 2 * wall, wall), (w / 2, low + h / 2, z + d - wall / 2), inner)]
    body += [things.box((w - 2 * wall, .008, d - .10), (w / 2, y, z + d / 2 + .01), glass) for y in (.62, .92, 1.22)] + [food(.13, .924, .034, .20, "#e08a1e"), food(.21, .924, .034, .20, "#f2f2ee"), food(.36, .924, .045, .09, "#b23a48"), food(.15, 1.224, .040, .10, "#e2b93b"), food(.33, 1.224, .055, .07, "#5b8f4a"), food(.40, .624, .050, .12, "#c86f2d"), food(.20, .624, .060, .10, "#7a9f57")] + [things.box((w - .09, .17, d - .12), (w / 2, .27, z + d / 2), "#cfe0e4")]
    door = [things.box((w, h, THICK), (w / 2, low + h / 2, THICK / 2), white), things.box((w - .02, h - .02, .004), (w / 2, low + h / 2, THICK + .001), inner)]
    bar = [things.tube(HANDLE, .34, (0, 0, 0), "#b9bfc3")] + [things.tube(.007, OFF, (0, k * .145, OFF / 2), "#b9bfc3", "z") for k in (-1, 1)]; return body, door, bar


def off_body(b, c, name):
    """How far a moving thing stays from trunk, head and clothes (mm; below nought: in them)."""
    q = np.array(c["props"][name]["track"], float); R = Rotation.from_quat(q[:, 3:]).as_matrix(); p = np.unique(np.concatenate([np.array(x["points"]) for x in things.fine(c, (name,), .06)["props"][name]["pieces"]]).round(4), axis=0)
    if not getattr(b, "worn", None):
        return 99.0
    import toon_clear as clear
    t, own, hips = clear.laid_out(b, c); P, W = clear.walk(b, own, hips); worst = 99.0
    for i in range(0, len(t), 3):
        far, _ = cKDTree(b.worn.all_posed(P, W, i, {})).query(p @ R[i].T + q[i, :3], distance_upper_bound=.08); worst = min(worst, 1000 * float(far.min())); worst = min(worst, -1000 * max(float(sh.deep(b.worn.all_posed(P, W, i, {}), p @ R[i].T + q[i, :3])[0].max()) for k, sh in b.worn.shells["Left"].items() if k != "other arm") or worst)
    return round(worst, 1)


def poked(b, c, far, name, side="Right"):
    """[second, mm]: how deep a hand is at the worst in a thing that is held but turns in the hand."""
    s = grip.skin(b, side); p, F = c["at"][side]; q = np.array(c["props"][name]["track"], float); R = Rotation.from_quat(q[:, 3:]).as_matrix(); d = [-1000 * float(far(((s.posed(c["shape"][side][i]) - F[i].T @ (q[i, :3] - p[i])) @ (F[i].T @ R[i]))).min()) for i in range(len(p))]; i = int(np.argmax(d)); return [round(i / FPS, 2), round(max(0, d[i]), 2)]


def open_fridge(b):
    """Takes the handle, pulls the door open round its hinge with the weight going back, holds it and looks in from its open side, high and low, and closes it with the same hand."""
    S = b.at("RightArm"); high = min(1.12, b.high - .20); w = WIDE - .045; x0 = -.05 - .2 * b.belly(); z0 = S[2] + .80 * b.reach + .11 + OFF + .6 * b.belly(); hinge = np.array([x0 - w, 0, z0]); T = {"go": .40, "touch": 1.25, "pull": 1.40, "open": 2.70, "close": 4.20, "shut": 5.40, "off": 5.66, "back": 6.55, "end": 7.0}; end = T["end"]; t = times(end); hang, H = hanging(b); most = 1.21; back = (-.03, -.205); feet = [(1.45, 1.90, "Left", back), (1.85, 2.30, "Right", back), (4.42, 4.87, "Right", (0, 0)), (4.82, 5.27, "Left", (0, 0))]; body_ = over(feet, t); inside = hinge + [.30, 1.02, .30]
    go = track([(0, 0), (T["pull"], 0), (T["pull"] + .22, .07), (T["open"], most), (3.30, most + .07), (3.75, most + .05), (T["close"], most), (T["shut"] - .22, .10), (T["shut"], 0), (end, 0)], t, .05)[:, 0]; go = np.where((t < T["pull"] - .1) | (t > T["shut"] + .05), 0, np.maximum(go, 0)); R = about(UP, go); at = hinge + R @ np.array([w, high, -OFF])

    def one(roll, slant, how, quick=False):
        elbow, arc = carried(b, *how); g = fist(b, HANDLE, "Right", slant); F = round_bar(g, UP, forearm(b, "Right", at, trunk=body_), roll); goals = [("hand round the handle", "Right", T["touch"], T["touch"] + .1, g.at, at, F), ("hand on the handle", "Right", T["touch"] + .15, T["off"] - .15, g.at, at, F, UP), ("hand off the handle", "Right", T["off"] - .1, T["off"], g.at, at, F)]; ready, come = loosed(b, g, room=OFF - .012)

        def make(low, fix):
            a, z = at[int(T["touch"] * FPS)] - F[int(T["touch"] * FPS)] @ g.at, at[-1] - F[-1] @ g.at;
            pieces = way([coming(T, g.at, Straight(T["go"], T["touch"], hang, a, H, F[0], [-arc[0], arc[1], arc[2]], F[0] @ come * .08, come=F[0] @ come * .075, when=(.05, .62))), Ride(T["touch"], T["off"], at, F, g.at), leaving(T, g.at, Straight(T["off"], T["back"], z, hang, F[-1], H, -F[-1] @ come * .08, [arc[0], -arc[1], -arc[2]], leave=-F[-1] @ come * .10, curve=BACK, when=(.38, 1)))], end)
            return tidy(stepping(feet, lambda: weighed([(0, 0), (.6, 0), (1.3, -.45), (1.55, -.7), (1.95, .7), (2.6, .5), (3.3, -.8), (3.9, -.6), (4.5, .7), (4.95, -.6), (5.6, -.3), (6.4, 0), (end, 0)], lambda: done(b, end, {"Right": (pieces, grasping(T, ready, g.shape))},
                             [(0, (0, 0, 0)), (.12, (0, 0, 0)), (.45, glance(b, at[0])), (1.5, glance(b, at[0])), (2.10, glance(b, inside + [0, .02, 0], .1)), (2.65, glance(b, inside + [-.05, .10, 0], .1)), (3.30, glance(b, inside + [.05, -.35, 0], .1)), (3.85, glance(b, inside + [-.10, -.10, 0], .1)), (4.4, glance(b, at[int(4.5 * FPS)])), (5.3, glance(b, at[-1])), (5.9, (0, .02, 0)), (end, (0, 0, 0))], low, fix, elbow=elbow, twist=.25, hips=.0), aside=.040, tilt=.05, stoop=[(0, 0), (2.35, 0), (3.30, .26), (3.8, .22), (4.4, 0), (end, 0)])), b)
        c = met(b, make, goals, end, quick=quick, give=.60); stands, door, bar = fridge(); c["props"] = {"shelf": {"pieces": stands, "track": things.rows([hinge], np.eye(3))}, "door": {"pieces": door, "track": things.rows(np.tile(hinge, (len(t), 1)), R)}, "handle": {"pieces": bar, "track": things.rows(at, R)}}; c["marks"] = T; c["met"] = at_met(c, goals)
        if not quick:
            c["met"]["hand in the handle"] = poked(b, c, grip.cone(HANDLE, HANDLE, .34), "handle"); c["met"]["door off the body"] = [T["open"], max(0, 8 - off_body(b, c, "door"))]; c["apart"] += 4 * max(0, c["met"]["hand in the handle"][1] - 1.5) + c["met"]["door off the body"][1]
        return c
    return chosen([(r, s) for r in (-.35, 0.0, .35) for s in (0.0, .2, .4)], one, ("Right",), T["go"], T["back"], 2)


# ---- a drawer
OUT, LOW = .13, .96  # how far it comes out, how high its handle is


def drawers():
    """(the cabinet, the drawer) from the middle of the handle when it is shut; the front of the drawer `OFF_` behind it."""
    z = .068; teal, wood = "#5f7f86", "#8a6a45"; y0 = LOW; cab = [things.box((1.0, .04, .56), (0, .085, z + .27), wood), things.box((1.0, y0 - .155, .50), (0, (y0 - .155) / 2 + .08 - y0, z + .27), teal), things.box((.27, .14, .50), (-.365, -.0075, z + .27), teal), things.box((.27, .14, .50), (.365, -.0075, z + .27), teal), things.box((.46, .14, .02), (0, -.0075, z + .50), teal)] + [things.box((.44, .005, .004), (0, y, z + .021), "#4d686e") for y in (-.30, -.54)]
    w = .45; h = .125; d = .40; y = -.010; box_ = [things.box((w, h, .018), (0, y, z + .009), "#6f929a"), things.box((w - .03, .006, d), (0, y - h / 2 + .012, z + .018 + d / 2), "#c9a36b")] + [things.box((.010, h - .035, d), (k * (w / 2 - .02), y - .008, z + .018 + d / 2), "#c9a36b") for k in (-1, 1)] + [things.box((w - .03, h - .035, .01), (0, y - .008, z + .018 + d), "#c9a36b")]
    box_ += [things.box((.018, .006, .17), (x, y - h / 2 + .020, z + .12), c) for x, c in ((-.13, "#cfd4d8"), (-.10, "#cfd4d8"), (-.07, "#cfd4d8"), (.02, "#d8dde0"), (.05, "#d8dde0"))] + [things.box((.07, .03, .16), (.14, y - h / 2 + .03, z + .13), "#d9654a")]
    bar = [things.tube(.007, .17, (0, 0, 0), "#d6d8db", "x")] + [things.tube(.005, z, (k * .072, 0, z / 2), "#d6d8db", "z") for k in (-1, 1)]; return cab, box_ + bar


def looking(T, t, side, low):
    """What the trunk does with a drawer: the weight goes to it and comes back with it, one comes up from how one bent to the handle, and turns after the eyes, first to one side (1, the left), then to the other."""
    free = track([(0, 0), (T["pull"] + .1, 0), (T["open"], 1), (T["close"], 1), (T["shut"], 0), (T["end"], 0)], t, .08)[:, 0]; aside = track([(0, 0), (T["open"], 0), *side, (T["close"] + .1, 0), (T["end"], 0)], t, .08)[:, 0]; there = track([(0, 0), (T["go"], 0), (T["touch"], 1), (T["pull"], 1), (T["open"], .1), (T["close"], .1), (T["shut"], 1), (T["off"], 1), (T["back"], 0), (T["end"], 0)], t, .08)[:, 0]; return dict(bend=lambda _: -.60 * low * free, twist=lambda _: .14 * aside, tilt=lambda _: .03 * aside, hips=lambda _: np.outer(aside, [.010, 0, 0]) + np.outer(there, [0, 0, .035]))


def open_drawer(b):
    """Bends to the drawer, hooks the fingers over its handle, draws it out coming up with it, looks through it, and pushes it shut."""
    near = max(b.front(y) for y in (.85, .92, 1.0)); x0 = -.12 - 1.2 * b.belly(); z0 = near + OUT + .045 + .15 * b.belly(); T = {"go": .40, "touch": 1.30, "pull": 1.44, "open": 2.25, "close": 3.70, "shut": 4.40, "off": 4.66, "back": 5.55, "end": 6.0}; end = T["end"]; t = times(end); hang, H = hanging(b); out = track([(0, 0), (T["pull"], 0), (T["pull"] + .15, .10), (T["open"], 1), (T["close"], 1), (T["shut"] - .15, .10), (T["shut"], 0), (end, 0)], t, .05)[:, 0]; out = np.where((t < T["pull"] - .1) | (t > T["shut"] + .08), 0, out) * OUT; at = np.array([x0, LOW, z0]) - np.outer(out, [0, 0, 1.0]); inside = np.array([x0 + .03, LOW - .03, z0 + .02])

    def one(roll, slant, how, quick=False):
        elbow, arc = carried(b, *how, .1); g = fist(b, .007, "Right", slant, thumb="beside"); F = round_bar(g, [1.0, 0, 0], forearm(b, "Right", at, trunk=[0, -.03, .10]), roll); F0 = F[int(T["touch"] * FPS)]; F[t < T["touch"]], F[t > T["off"]] = F0, F0; goals = [("hand on the handle", "Right", T["touch"], T["off"], g.at, at, F, [1.0, 0, 0])]; ready, come = loosed(b, g, room=.055)

        def make(low, fix):
            a = at[0] - F0 @ g.at; pieces = way([coming(T, g.at, Straight(T["go"], T["touch"], hang, a, H, F0, [-arc[0] * .8, .4 * arc[1], .10], F0 @ come * .07, come=F0 @ come * .07, when=(.04, .58))), Ride(T["touch"], T["off"], at, F, g.at), leaving(T, g.at, Straight(T["off"], T["back"], a, hang, F0, H, -F0 @ come * .07, [arc[0] * .8, -.4 * arc[1], -.08], leave=-F0 @ come * .07, curve=BACK, when=(.38, 1)))], end)
            s = lambda k: k * (.060 + .07 * low)
            return tidy(adding(lambda: propped(b, [min(beside(b) + .02, x0 + .5 - .08), LOW + .1056, z0 + .058 + .018], -.10, 1.42, 4.42, end, lambda: kneeing([(0, 0), (.35, 0), (T["touch"], .030), (T["open"], .027), (2.75, .036), (T["close"], .027), (T["off"], .032), (T["back"], 0), (end, 0)], lambda: weighed([(0, 0), (.6, 0), (1.3, -.5), (2.2, .2), (2.7, .8), (3.25, -.5), (4.4, -.4), (5.2, 0), (end, 0)], lambda: done(b, end, {"Right": (pieces, grasping(T, ready, g.shape))},
                             [(0, (0, 0, 0)), (.12, (0, 0, 0)), (.45, glance(b, at[0], .15)), (1.6, glance(b, at[0], .15)), (2.1, glance(b, inside, .1)), (2.65, glance(b, inside + [.22, 0, .08], .0)), (3.2, glance(b, inside + [-.16, 0, .04], .0)), (3.7, glance(b, at[0], .15)), (4.4, glance(b, at[0], .2)), (5.1, (0, .05, 0)), (end, (0, 0, 0))], .9 * low, fix, elbow=elbow, twist=.0, hips=.0, turn=.06), aside=.025, tilt=.03, stoop=[(0, 0), (.35, 0), (T["touch"], s(1)), (T["pull"] + .1, s(1)), (T["open"], s(.1)), (2.60, s(2.0)), (3.2, s(1.5)), (T["close"], s(.2)), (T["shut"], s(1)), (T["off"] + .05, s(1)), (T["back"], 0), (end, 0)])), tip=.2, elbow=np.subtract(leant(b), [.60, 0, 0]), ahead=.12), **looking(T, t, [(2.55, 1), (2.75, 1), (3.15, -1), (3.35, -1)], low)), b)
        c = met(b, make, goals, end, most=.7, quick=quick, also=[("Left", 1.42, 4.42)]); cab, box_ = drawers(); c["props"] = {"table": {"pieces": cab, "track": things.rows([[x0, LOW, z0]], np.eye(3))}, "machine": {"pieces": box_[:-3], "track": things.rows(at, np.tile(np.eye(3), (len(t), 1, 1)))}, "handle": {"pieces": box_[-3:], "track": things.rows(at, np.tile(np.eye(3), (len(t), 1, 1)))}}; c["marks"] = T; c["met"] = at_met(c, goals)
        if not quick:
            c["met"]["hand in the handle"] = poked(b, c, lambda p: grip.cone(.007, .007, .17)(p[..., [1, 0, 2]]), "handle"); c["apart"] += 2 * max(0, c["met"]["hand in the handle"][1] - 1.5)
        return c
    return chosen([(r, s) for r in (-.4, 0.0, .4) for s in (0.0, .15)], one, ("Right",), T["go"], T["back"], 2)


# ---- at the counter
CLOTH = .0055  # how thick a cloth is under the hand
KITCHEN = .92  # how high it is cooked
ROUND = 3.8  # what goes round for ever takes so long, in a movement twice as long: the body breathes twice in it (`solve`)


def rag(color="#e8c33a"):
    """A cloth as it lies under a hand: flat in the middle, its edges in soft folds."""
    x, z = np.meshgrid(np.linspace(-1, 1, 23), np.linspace(-1, 1, 19)); r = np.maximum(abs(x), abs(z)); u = soft((r - .62) / .38); y = CLOTH * .9 + u * (.0035 + .0055 * np.sin(5.2 * x + 2.1 * z) * np.cos(4.1 * z - 1.3 * x)) - .004 * u ** 4; wob = 1 + .05 * np.sin(3 * x + 1) * np.cos(2.6 * z); p = np.stack([.125 * x * wob, np.maximum(y, .0012), .095 * z * (1 + .05 * np.sin(4 * x))], -1).reshape(-1, 3); low = p * [1, 0, 1] + [0, .0003, 0]; n = 23; f = []
    for i in range(18):
        for j in range(22):
            a = i * n + j; f += [(a, a + n, a + n + 1), (a, a + n + 1, a + 1)]
    e = [*range(n)] + [n * i + n - 1 for i in range(1, 19)] + [18 * n + j for j in range(n - 2, -1, -1)] + [n * i for i in range(17, 0, -1)]; m = len(p); side = [t for a, c in zip(e, e[1:] + e[:1]) for t in ((a, c, m + c), (a, m + c, m + a))]; return [things.piece(np.concatenate([p, low]), f + side, color)]


def wipe_table(b):
    """Lays the hand on the cloth that lies on the counter and wipes in wide rounds, the trunk and the weight going along, then leaves it there. `loop`: between these two moments it can go round for ever."""
    _, near, k = counter(b); hang, H = hanging(b); T = {"go": .40, "touch": 1.25, "wipe": 1.35, "loop": 1.90, "round": 1.90 + ROUND, "still": 6.10, "off": 6.20, "back": 7.10, "end": 2 * ROUND}; turn_ = ROUND / 3; end = T["end"]; t = times(end); g = kept(b, "flat right", lambda: shop.flat_grip(b, "Right"))
    fast = track([(0, 0), (T["wipe"], 0), (T["loop"] - .1, 1), (T["round"] + .1, 1), (T["still"], 0), (end, 0)], t, .04)[:, 0]; fast[(t >= T["loop"]) & (t <= T["round"])] = 1; u = np.concatenate([[0], np.cumsum((fast[1:] + fast[:-1]) / 2)]) / FPS / turn_ * 2 * np.pi; mid = np.array([-.13, TOP + CLOTH, near + .115 + .10 * k]); A, B = .165 * k, .095 * k
    x = -A * np.cos(u) - .045 * k * np.sin(u / 3); z = B * np.sin(u) + .02 * k * np.sin(u / 3) - .12 * x; at = mid + np.stack([x, 0 * x, z], 1); sway = x / A

    def one(yaw, follow, lean, how, quick=False):
        elbow, arc = carried(b, *how, 1.0); elbow = np.add(elbow, [.30, .30, 0]); F = about(UP, yaw + follow * x / b.reach) @ frame([0, 0, 1], [0, -1, 0]); goals = [("hand on the cloth", "Right", T["touch"], T["off"], g.at, at, F, UP)]; i, j = int(T["touch"] * FPS), -1

        def make(low, fix):
            a, z_ = at[i] - F[i] @ g.at, at[j] - F[j] @ g.at; pieces = way([Piece(T["go"], T["touch"], hang, a, H, F[i], [-arc[0], arc[1] + .10 + 1.4 * b.belly(), .1 * arc[2]], [0, -.09 - .2 * b.belly(), .05], when=(.05, .75)), Ride(T["touch"], T["off"], at, F, g.at), homeward(b, T["off"], T["back"], z_, F[j], TOP)], end, 1.0); s = lean + .55 * low; w = [(0, 0), (.5, 0), (T["touch"], .6 * sway[i])] + [(float(t[q]), 1.25 * sway[q]) for q in range(int(T["loop"] * FPS) - 12, int(T["off"] * FPS), 6)] + [(T["back"], 0), (end, 0)]
            return tidy(propped(b, [beside(b), TOP + .0006, near + .080], -.10, 1.35, 6.05, end, lambda: adding(lambda: steady(w, lambda: done(b, end, {"Right": (pieces, [(0, "loose"), (T["go"] + .2, "loose"), (T["touch"] - .25, SHAPES["open"]), (T["touch"] + .06, g.shape), (T["off"], g.shape), (T["off"] + .45, "loose"), (end, "loose")])},
                             [(0, (0, 0, 0)), (.12, (0, 0, 0)), (.45, glance(b, at[i], .25))] + [(float(t[q]), glance(b, .55 * at[q] + .45 * mid, .25)) for q in range(int(T["loop"] * FPS) - 18, int(T["off"] * FPS), 6)] + [(T["off"] + .55, (.05, .12, 0)), (end, (0, 0, 0))], .55 * low, fix, elbow=elbow, twist=.62, hips=.0, tip=.12), aside=.042, tilt=.05, stoop=[(0, 0), (.4, 0), (T["touch"], s)] + [(float(t[q]), s + .9 * (at[q, 2] - mid[2])) for q in range(int(T["loop"] * FPS) - 12, int(T["still"] * FPS), 4)] + [(T["off"], s), (T["back"], 0), (end, 0)]), twist=lambda t: .07 * sway * fast)), b)
        c = met(b, make, goals, end, most=.7, quick=quick, also=[("Left", 1.35, 6.05)]); f = c["at"]["Right"][1][:, :, 0]; faces = np.unwrap(np.arctan2(f[:, 0], f[:, 2])); i_, j_ = int(T["touch"] * FPS) + 1, int(T["off"] * FPS); faces[:i_], faces[j_:] = faces[i_], faces[j_]; c["props"] = {"cloth": {"pieces": rag(), "track": things.rows(at - [0, CLOTH, 0], about(UP, faces))}, "table": counter(b)[0]}; c["marks"] = T; c["met"] = {} if quick else at_met(c, goals); return c if quick else looped(c, T["loop"], T["round"])
    return chosen([(y, f, l) for y in (-.2, .15, .5) for f in (.6, 1.1) for l in (.08, .22)], one, ("Right",), T["touch"], T["off"], 2)


def steady(keys, call, **how):
    """`weighed` without the small wandering of the trunk that never comes the same twice."""
    old = shop.solve; shop.solve = lambda *a, **k: old(*a, **{**k, "sway": 0.0})
    try:
        return weighed(keys, call, **how)
    finally:
        shop.solve = old


def looped(c, a, z):
    """The body at `z` made the very one of `a`, what differs (breath, sway) spread over the time between: a player may go from `z` back to `a` without a seam."""
    t = np.array(c["times"]); i, j = int(round(a * FPS)), int(round(z * FPS)); c["seam"] = 0.0; w = np.where(t <= z, soft((t - a) / (z - a)), soft(1 - (t - z) / .6))[:, None]
    for n, q in c["turns"].items():
        q = np.array(q, float); R = Rotation.from_quat(q); d = (R[i] * R[j].inv()).as_rotvec(); c["seam"] = max(c["seam"], round(float(np.degrees(np.linalg.norm(d))), 2)); new = (Rotation.from_rotvec(w * d) * R).as_quat(); new *= np.sign((new * q).sum(1, keepdims=True)); new[j] = new[i] * np.sign(new[i] @ new[j]); c["turns"][n] = np.round(new, 5).tolist()
    h = np.array(c["hips"], float); h = h + w * (h[i] - h[j]); h[j] = h[i]; c["hips"] = np.round(h, 5).tolist(); b = c["body"]; P, W = clear.walk(b, *clear.laid_out(b, c)[1:])
    for n in c["world"]:  # the hand has gone a little with it: what it holds is told from here
        c["world"][n] = W[:, b.of[n]]
    for n in c["places"]:
        c["places"][n] = P[:, b.of[n]]
    for s in c["at"]:
        c["at"][s] = P[:, b.of[s + "Hand"]], W[:, b.of[s + "Hand"]] @ (b.world[b.of[s + "Hand"]].T @ b.hand[s])
    return c


# ---- the pot
POT, STICK, SPOON = (.100, .110), .0080, .38  # half as wide, how high; the spoon: half as thick, how long


def pot(color="#b5bcc1"):
    r, h = POT; return [things.lathe([(1e-5, 0), (r - .004, 0), (r, .005), (r, h), (r - .003, h), (r - .003, .005), (1e-5, .005)], color)] + [things.pipe([[k * (r - .002), h - .025, -.028], [k * (r + .022), h - .023, -.024], [k * (r + .028), h - .022, 0], [k * (r + .022), h - .023, .024], [k * (r - .002), h - .025, .028]], .005, "#2b3338") for k in (-1, 1)]


def soup():
    return [things.tube(POT[0] - .0035, .060, (0, .035, 0), "#c4482b")] + [things.ball(.008, (.045 * np.cos(x), .064, .045 * np.sin(x)), "#e06a45", high=.5) for x in (0, 1.9, 3.3, 4.6)]


def spoon():
    """From its lower end up along y."""
    wood = "#c69558"; q = things.ball(.021, (0, .026, 0), wood); q["points"] = (np.array(q["points"]) * [1, 1.35, .30] + [0, -.007, 0]).round(5).tolist(); return [q, things.tube(STICK, SPOON - .04, (0, .04 + (SPOON - .04) / 2, 0), wood)]


def stove(b):
    near = max(b.front(y) for y in (KITCHEN - .08, KITCHEN, KITCHEN + .06)) + standing_off(b); t_ = shop.table(KITCHEN, near); return t_, near, min(1.0, b.reach / .46)


def stir_pot(b):
    """Takes the spoon that leans in the pot, stirs in wide rounds, shoulder and trunk going along, looks in and smells it, and lets the spoon lean on the rim again."""
    stands, near, k = stove(b); c0 = np.array([-.10, KITCHEN + .006, near + .06 + .13 * k + .35 * b.belly()]); hang, H = hanging(b); T = {"go": .40, "touch": 1.30, "stir": 1.42, "loop": 2.20, "round": 2.20 + ROUND, "still": 6.40, "off": 6.60, "back": 7.42, "end": 2 * ROUND}; turn_ = ROUND / 4; end = T["end"]; t = times(end)
    fast = track([(0, 0), (T["stir"], 0), (T["loop"] - .16, 1), (T["still"] - .28, 1), (T["still"] - .02, 0), (end, 0)], t, .04)[:, 0]; u = np.concatenate([[0], np.cumsum((fast[1:] + fast[:-1]) / 2)]) / FPS / turn_ * 2 * np.pi + 2.4; w = track([(0, 0), (T["stir"], 0), (T["loop"] - .08, 1), (T["still"] - .34, 1), (T["still"], 0), (end, 0)], t, .05)[:, :1]
    ring = lambda r, u: r * np.stack([np.cos(u), 0 * u, -np.sin(u)], 1); up = .285; low_, rim = np.array([-.060, .014, .000]), np.array([-.084, POT[1] + .008, .026]); foot = c0 + (1 - w) * low_ + w * ([.000, .014, .000] + ring(.064, u)); rest = c0 + low_ + unit(rim - low_) * up; shape = np.concatenate([np.array(x["points"]) for x in spoon()]); lie = np.cross(unit(rim - low_), [1.0, 0, 0]); lie = np.stack([np.array([1.0, 0, 0]) - unit(rim - low_)[0] * unit(rim - low_), unit(rim - low_), lie], 1); down = float((shape @ lie.T)[:, 1].min()) + low_[1] - .0058; foot = foot - (1 - w) * [0, down, 0]; rest = rest - [0, down, 0]; hold = (1 - w) * rest + w * (c0 + [-.055, .014 + up * .94, .010] + ring(.074, u - .3)); y = unit(hold - foot); Z = unit(np.cross(np.array([1.0, 0, 0]), y)); R = np.stack([np.cross(y, Z), y, Z], 2); at = foot + y * up

    def one(roll, slant, how, quick=False):
        elbow, arc = carried(b, *how, .2); i = int(T["touch"] * FPS); g = rolled(fist(b, STICK, "Right", slant, up, thumb="over"), R[i], forearm(b, "Right", at, trunk=[0, -.02, .06])[i], roll); F = R @ g.turn.T; spot = g.at + g.turn[:, 1] * up; goals = [("hand on the spoon", "Right", T["touch"], T["off"], spot, at, F, y)]; ready, come = loosed(b, g)

        def make(low, fix):
            a, z = at[i] - F[i] @ spot, at[-1] - F[-1] @ spot; pieces = way([coming(T, spot, Straight(T["go"], T["touch"], hang, a, H, F[i], [-arc[0], arc[1] + .08 + .6 * b.belly(), .5 * arc[2]], F[i] @ come * .07 - [0, .09, 0], come=F[i] @ come * .10, when=(.05, .62))), Ride(T["touch"], T["off"], at, F, spot), leaving(T, spot, homeward(b, T["off"], T["back"], z, F[-1], KITCHEN + .03, -F[-1] @ come * .085 + [.45 * b.belly(), 0, 0]))], end, 1.0); s = .06 + .5 * low
            round_ = ring(1.0, u - .3) * w
            return tidy(adding(lambda: propped(b, [beside(b) + .03, KITCHEN + .0006, near + .080], -.10, 1.35, 6.34, end, lambda: steady([(0, 0), (.5, 0), (1.25, -.40), (T["loop"], -.40), (T["loop"] + 1.2, -.25), (T["loop"] + 2.3, .55), (T["round"] - .55, -.40), (T["round"], -.40), (T["still"], -.25), (7.1, 0), (end, 0)], lambda: done(b, end, {"Right": (pieces, grasping(T, ready, g.shape))},
                             [(0, (0, 0, 0)), (.12, (0, 0, 0)), (.45, glance(b, c0, .3)), (T["loop"], glance(b, c0, .3)), (T["loop"] + 1.2, glance(b, c0, .3)), (T["loop"] + 1.9, glance(b, c0, .1)), (T["loop"] + 2.5, glance(b, c0 + [.03, 0, 0], .1)), (T["round"] - .55, glance(b, c0, .3)), (T["round"], glance(b, c0, .3)), (T["still"], glance(b, c0, .3)), (T["off"] + .28, glance(b, c0, .3)), (T["off"] + .62, (-.02, .08, -.03)), (T["back"], (0, .02, 0)), (end, (0, 0, 0))], .5 * low, fix, elbow=elbow, twist=.12, hips=.0), aside=.025, tilt=.035, stoop=[(0, 0), (.4, 0), (T["touch"], s), (T["loop"] + 1.2, s), (T["loop"] + 1.9, s + .13), (T["loop"] + 2.5, s + .13), (T["round"] - .55, s), (T["off"], s), (T["back"], 0), (end, 0)]), tip=.56, elbow=leant(b), ahead=.05), twist=lambda _: .055 * round_[:, 0], bend=lambda _: .030 * round_[:, 2], tilt=lambda _: .012 * round_[:, 0], hips=lambda _: round_ * [.010, 0, .008]), b)
        c = met(b, make, goals, end, most=.6, quick=quick, also=[("Left", 1.35, 6.34)]); c = c if quick else looped(c, T["loop"], T["round"]); a, z = T["touch"] + .1, T["off"] - .16; p, W = with_hand(b, c, "Right", g); i_, j_ = int(round(a * FPS)), int(round(z * FPS)); much = np.minimum(soft((t - T["touch"]) / .08), soft((z + .08 - t) / .08)); q = foot + (p - foot) * much[:, None]; q[:i_], q[j_:] = foot[:i_], foot[j_:]; go = (Rotation.from_matrix(W) * Rotation.from_matrix(R).inv()).as_rotvec(); go[:i_] = go[j_:] = 0; Q = (Rotation.from_rotvec(go * much[:, None]) * Rotation.from_matrix(R)).as_matrix()
        stands_ = {**stands, "pieces": stands["pieces"] + moving([things.box((.30, .006, .30), (0, .003, 0), "#22262b")] + moving(pot(), [0, .006, 0]), c0 - [0, .006, 0] - [0, KITCHEN, near])}
        c["props"] = {"spoon": {"pieces": spoon(), "track": things.rows(q, Q), "held": [[a, z, "right"]]}, "soup": {"pieces": soup(), "track": things.rows([c0], np.eye(3))}, "table": stands_}; c["far"] = far_of("spoon"); c["grips"] = [("Right", "spoon", g, a, z)]; c["marks"] = T; c["met"] = at_met(c, goals); return c
    return chosen([(r, s) for r in (-.3, 0.0, .3) for s in (0.0, .2)], one, ("Right",), T["go"], T["back"], 2)


# ---- the board
KNIFE = (.011, .115, .175, .042)  # its handle: half as thick, how long; the blade: how long, how high
GREEN, SLICE, BOARD = .021, .007, .022  # what is cut: half as thick, how thick a slice; the board


def knife():
    """From the middle of its handle, along y to the point, the edge to z."""
    r, l, blade, high = KNIFE; a, e, n = l / 2 + .004, l / 2 + blade, 9; u = np.linspace(0, 1, n); y = a + (e - a) * u; edge = high - .012 - .020 * u ** 3; back = -.012 + .021 * u ** 4 * 1.0; p = [[k * .0009, y_, z] for k in (-1, 1) for y_, b_, g_ in zip(y, back, edge) for z in (b_, g_)]; f = []
    for k in (0, 1):
        for i in range(n - 1):
            q = 2 * n * k + 2 * i; f += [(q, q + 1, q + 3), (q, q + 3, q + 2)] if k else [(q, q + 3, q + 1), (q, q + 2, q + 3)]
    return [things.tube(r, l, (0, 0, 0), "#33302e"), things.tube(r * .8, .008, (0, l / 2 + .002, 0), "#b9bfc3"), things.piece(p, f, "#cfd6da")]


def claw(b, skew=0.0, slope=0.0):
    """The left hand over a long round thing on a board: the palm above it, the ends of the bent fingers on it, none of them under it; the fingers point `skew` nearer to its end than straight across, and `slope` down to the board."""
    def make():
        s = grip.skin(b, "Left"); k = s.sign; hands = []
        for bend in (.75, .95, 1.15):
            for up in (0.0, .012, .024) if slope else (0.0,):  # a hand that comes down steeply stands higher over it
                n = unit([np.sin(slope), np.cos(slope), 0]); turn = grip.axes(z=n, y=np.array([np.sin(skew), 0, k * np.cos(skew)]) - n * n[0] * np.sin(skew)); a = turn[:, 1]; v = grip.flat(((bend, bend * 1.05, .35), (bend, bend * 1.1, .35), (bend, bend * 1.05, .35), (bend * .95, bend * .95, .35), (.35, .55, .75), (.25, .35), .9)); p = s.posed(v); tips = p[np.any([s.of(f + "3") for f in ("Index", "Middle", "Ring")], 0)]; low = float((tips @ n).max()); at = np.array([float(tips[:, 0].mean()) - GREEN * .75, 0, 0])
                at = at + n * (low - GREEN - at @ n + .001 + up); far = lambda q, at=at, n=n, a=a: np.minimum(np.linalg.norm(np.cross(q - at, a), axis=-1) - GREEN, GREEN - (q - at) @ n)
                w = v.copy()
                for g, f in enumerate(grip.FINGERS):  # every finger gives way or comes down till it lies on it
                    rows = s.of(f); keep = w[3 * g:3 * g + 3].copy(); tried = []
                    for x in np.arange(-.7, .45, .03):
                        for y in (-.3, 0, .3):
                            w[3 * g:3 * g + 3] = keep + [x, y, y * .3]; d = float(far(s.posed(w))[rows].min()); tried.append((abs(d - .0003) * (5 if d < 0 else 1) + .0012 * abs(x) + .0012 * abs(y), len(tried), w[3 * g:3 * g + 3].copy()))
                    w[3 * g:3 * g + 3] = min(tried)[2]
                p = s.posed(w); hands.append((sum(abs(float(far(p)[s.of(f)].min()) - .0003) for f in grip.FINGERS) + max(0, .004 - float(far(p)[s.of("")].min())), len(hands), w, at, far))
        made_ = []
        for _, i, w, at, far in sorted(hands, key=lambda x: x[:2])[:2]:  # the thumb takes long: only where the fingers lie well
            w = grip.oppose(s, w, far, at + [-GREEN, 0, k * .012], (.35, .55, .75, .25, .35), keep=.02); told = grip.judged(s, w, far); palm = float(far(s.posed(w))[s.of("")].min()); made_.append((told["touch"] - 2 * max(0, told["poke"] - .4) - 200 * max(0, .004 - palm), -i, grip.Grip(w, at, turn, far, told)))
        return max(made_, key=lambda x: x[:2])[2]
    return kept(b, ("claw", skew, slope), make)




def chop(b):
    """The knife in one hand, what is cut held by the bent fingers of the other, a good way from the blade: cuts it into slices with small falls of the wrist and the forearm, stops, and looks at them."""
    stands, near, k = stove(b); top = KITCHEN + BOARD; turn_ = .50; cuts = 6; T = {"go": .55, "off": .55 + cuts * turn_, "end": .55 + cuts * turn_ + 1.5}; end = T["end"]; t = times(end); hit = [T["go"] + turn_ * (i + .55) for i in range(cuts)]; yaw = .42; along_, ahead = np.array([np.cos(yaw), 0, -np.sin(yaw)]), np.array([np.sin(yaw), 0, np.cos(yaw)]); first = np.array([-.055, top + GREEN, near + .225 - .45 * (1 - k)]); reach_ = SLICE * (cuts + 1) + .080; creep = .0045
    step = np.interp(t, [T["go"]] + [x + d for x in hit for d in (.06, turn_ - .10)][:-1] + [hit[-1] + .55, hit[-1] + 1.05], [0] + [i + u for i in range(cuts) for u in (0, 1)][:-1] + [cuts - 1, 0]) + 1; step = gaussian_filter1d(step, 1.2, mode="nearest")
    lift = track([(0, .9)] + [q for i, x in enumerate(hit) for q in ((x - .23, 1), (x, 0), (x + .035, 0))] + [(hit[-1] + .40, .9), (end, .9)], t, .04)[:, 0]
    tilt = .12 + .22 * lift; point = first + np.outer(SLICE * step, along_) + ahead * .055 - [0, GREEN, 0]; edge = KNIFE[3] - .012; y = np.stack([ahead[0] * np.cos(tilt), -np.sin(tilt), ahead[2] * np.cos(tilt)], 1); z = np.stack([-ahead[0] * np.sin(tilt), -np.cos(tilt), -ahead[2] * np.sin(tilt)], 1); R = np.stack([np.cross(y, z), y, z], 2); blade = KNIFE[1] / 2 + KNIFE[2] - .045; at = point - y * blade - z * (edge - .004) + np.outer(.062 * lift + .0032, UP)
    hold = first + along_ * reach_ - np.outer(creep * (step - 1), along_); L = np.stack([ahead, -along_, -UP], 1)

    def one(slant, down, skew, slope, how, quick=False):
        elbow, arc = carried(b, *how); g, h = rolled(fist(b, KNIFE[0], "Right", slant), R[len(t) // 2], R[len(t) // 2] @ [-np.cos(down), 0, np.sin(down)]), claw(b, skew, slope); F = R @ g.turn.T; G = L @ h.turn.T; still = hold; cuts_ = np.array([0, blade, edge - .004]); goals = [("edge on the board", "Right", 0, end, g.at + g.turn @ cuts_, at + np.einsum("tij,j->ti", R, cuts_), F), ("fingers on what is cut", "Left", 0, end, h.at, still, G)]

        def make(low, fix):
            s = .06 + .5 * low
            return tidy(adding(lambda: weighed([(0, -.2), (.5, -.35), (2.0, -.15), (T["off"], -.35), (T["off"] + .8, -.05), (end, -.2)], lambda: done(b, end, {"Right": ([Ride(0, end, at, F, g.at)], [(0, g.shape), (end, g.shape)]), "Left": ([Ride(0, end, still, np.broadcast_to(G, (len(t), 3, 3)), h.at)], [(0, h.shape), (end, h.shape)])},
                             [(0, glance(b, first, .3))] + [(x + d, glance(b, first + along_ * SLICE * i + [0, h, 0], .3)) for i, x in enumerate(hit) for d, h in ((-.20, .09), (.05, -.09))] + [ (T["off"] + .4, (*glance(b, first - along_ * .05, .25), -.07)), (T["off"] + .9, (*glance(b, first - along_ * .05, .25), -.09)), (end, glance(b, first, .3))], .5 * low, fix, elbow=elbow, twist=.0, hips=.0, after=.05), aside=.02, tilt=.02, stoop=[(float(t[q]), s + .08 * (.5 - lift[q])) for q in range(0, len(t), 2)]), twist=lambda t: .06 * (.5 - lift), hips=lambda t: np.outer(lift - .9, [0, .005, 0])), b, tuple(SIDES))
        c = met(b, make, goals, end, most=.6, quick=quick); c["leans"] = [max(0, c.get("leans", [0])[0] - 25)]; c["apart"] = c.get("apart", 0) + .35 * lofty(b, c, SIDES); p, W = with_hand(b, c, "Right", g); down_ = [int(round(x * FPS)) for x in hit]; c["missed"]["edge on the board"] = round(1000 * max(float(np.linalg.norm((p + W @ cuts_ - at - R @ cuts_)[i])) for i in down_), 2); c["props"] = {"knife": {"pieces": knife(), "track": things.rows(p, W), "held": [[0, end, "right"]]}, "food": {"pieces": [things.tube(GREEN, .17, (0, 0, 0), "#5fa045", "y"), things.tube(GREEN - .003, .1704, (0, 0, 0), "#dcebc0", "y")], "track": things.rows([first + along_ * (SLICE * cuts + .0855)], np.stack([np.cross(along_, UP), along_, UP], 1))}, **slices(first, along_, hit, t, top), "table": {**stands, "pieces": stands["pieces"] + moving([things.box((.42, BOARD, .27), (0, BOARD / 2, 0), "#d8b27a")], np.array([first[0] + .06, 0, max(first[2] - near, .145)]))}}
        c["far"] = far_of("knife"); c["grips"] = [("Right", "knife", g, 0, end)]; c["marks"] = T; c["met"] = at_met(c, goals); return c
    return chosen([(s, r, u, d) for s in (.7,) for r in (.4, .5) for u in (.4,) for d in (.45, .6)], one, tuple(SIDES), 0, end, 2)


def slices(first, along_, hit, t, top):
    """What has been cut off: each slice stands in the row until the blade is through, then falls over to the free side."""
    out = {}; side = np.cross(along_, UP)
    for i, x in enumerate(hit):
        much = soft((t - x - .02) / .20) ** 1.5; angle = much * (1.35 - .06 * (i % 3)); at0 = first + along_ * SLICE * (i + .5); away = np.array([-along_[0], 0, -along_[2]]) * (.030 + .010 * (i % 2)) + side * .006 * ((i % 3) - 1); drop = GREEN - GREEN * np.cos(angle) - SLICE / 2 * np.sin(angle) - .001 * i * 0
        out[f"slice{i}"] = {"pieces": [things.tube(GREEN, SLICE - .0004, (0, 0, 0), "#5fa045", "y"), things.tube(GREEN - .003, SLICE, (0, 0, 0), "#e6f1cf", "y")], "track": things.rows(at0 + np.outer(much, away) - np.outer(drop - .0015 * i * much, UP), about(side, angle) @ np.stack([np.cross(along_, UP), along_, UP], 1))}
    return out


# ---- the plant
TILT = .66  # how far the can is tilted when it runs
JUG = (.0085, .056)  # the handle of the can: half as thick, how far before it its body begins


def watering_can(color="#3f8f6d"):
    """From the middle of its upright handle at the back; the spout along z."""
    r, h = .055, .125; z = JUG[1] + r; spout = [[0, -.045, z + r - .004], [0, -.020, z + r + .035], [0, .014, z + r + .080], [0, .040, z + r + .112]]
    return [things.lathe([(1e-5, -h / 2), (r, -h / 2), (r, h / 2 - .02), (r * .80, h / 2), (r * .78, h / 2), (r * .95, h / 2 - .022), (r - .002, -h / 2 + .003), (1e-5, -h / 2 + .003)], color, (0, 0, z)), things.pipe(spout, .0075, color), things.tube(.017, .010, (0, .046, z + r + .119), color), things.pipe([[0, .047, z - r + .004], [0, .053, .020], [0, .046, 0], [0, 0, 0], [0, -.046, 0], [0, -.053, .020], [0, -.050, z - r + .004]], JUG[0], color, 14)]


ROSE = np.array([0, .048, JUG[1] + .110 + .124])  # where the water comes out


def can_far(p):
    bar_, body = grip.cone(JUG[0], JUG[0], .10)(p), grip.cone(.055, .055, .125)(p - [0, 0, JUG[1] + .055]); return np.minimum(bar_, body)


def plant():
    """In its pot, the earth at the origin; its leaves go to the sides and to the back, and leave the earth before them free for the water."""
    out = [things.lathe([(1e-5, -.13), (.062, -.13), (.085, .012), (.092, .012), (.092, .022), (.080, .022), (.078, 0), (1e-5, 0)], "#c4704a"), things.tube(.078, .006, (0, -.002, 0), "#4a3528")]
    for i, (a, long, lean) in enumerate([(.3, .27, .35), (1.5, .24, .55), (2.6, .30, .28), (3.45, .25, .50), (-.25, .25, .55), (.9, .29, .36), (1.9, .33, .14), (3.0, .32, .18)]):
        d = np.array([np.cos(a), 0, np.sin(a)]); u = np.linspace(0, 1, 9); long = .78 * long; way_ = np.outer(u * long, UP) * np.cos(lean) + np.outer((.25 * u + .75 * u ** 2) * long * np.tan(lean), d); wide = .030 * np.sin(np.pi * np.clip((u - .32) / .68, 0, 1)) ** .8 + .0022; q = np.cross(d, UP); p = np.concatenate([way_ + np.outer(wide, q), way_ + np.outer(wide * .0 + 0, q) - np.outer(.25 * wide, d), way_ - np.outer(wide, q)]); f = [x for j in range(8) for r in (0, 9) for x in ((r + j, r + j + 1, r + j + 10), (r + j, r + j + 10, r + j + 9))]; out.append(things.piece(p, f, ("#3f8f4a", "#4fa257", "#357c42")[i % 3]))
    return out


def water_plant(b):
    """Has the can before the body, brings it over the plant, tilts it until it runs, goes a little round with it, and draws it back upright."""
    near = max(b.front(y) for y in (.75, .85, .95)) + .10; T = {"go": .40, "touch": 1.35, "run": 1.75, "dry": 3.75, "off": 4.10, "back": 5.05, "end": 5.6}; end = T["end"]; t = times(end); S = b.at("RightArm"); earth = np.array([-.02, .66, max(S[2] + .85 * b.reach + .32, near + .32)]); held = b.before(-.15, .54, .055 + .10 * b.belly()); tau = track([(0, 0), (T["go"] + .2, 0), (T["touch"], .25), (T["run"], TILT), (T["dry"], TILT), (T["off"] + .1, .20), (T["back"], 0), (end, 0)], t, .07)[:, 0]; w = track([(0, 0), (T["go"], 0), (T["touch"], 1), (T["off"], 1), (T["back"], 0), (end, 0)], t, .06)[:, :1]; u = np.clip((t - T["run"]) / (T["dry"] - T["run"]), 0, 1); round_ = .020 * np.stack([np.sin(2 * np.pi * u), 0 * u, .3 * (np.cos(2 * np.pi * u) - 1)], 1)

    def one(slant, roll, aim, how, quick=False):
        elbow, arc = how; Y = about(UP, aim * w[:, 0] + .95 * (1 - w[:, 0])); R = Y @ about([1.0, 0, 0], tau); rose = earth + [-.006, .280, -.056] + round_; there = rose - np.einsum("tij,j->ti", Y @ about([1.0, 0, 0], np.full(len(t), TILT)), ROSE); at = held * (1 - w) + there * w + np.outer(.05 * np.sin(np.pi * w[:, 0]), UP); i = int(2.7 * FPS); g = rolled(fist(b, JUG[0], "Right", slant, thumb="over"), R[i], forearm(b, "Right", at, trunk=[0, 0, .03])[i], roll); F = R @ g.turn.T; goals = [("rose over the earth", "Right", T["run"] - .1, T["dry"] + .1, g.at + g.turn @ ROSE, at + np.einsum("tij,j->ti", R, ROSE), F), ("the can before the body", "Right", 0, T["go"] - .1, g.at, at, F, R[:, :, 1]), ("the can before the body again", "Right", T["back"] + .1, end, g.at, at, F, R[:, :, 1])]

        def make(low, fix):
            return tidy(swinging(b, end, lambda: weighed([(0, 0), (.5, 0), (1.5, -.55), (2.8, -.35), (3.7, -.5), (5.0, .1), (end, 0)], lambda: done(b, end, {"Right": ([Ride(0, end, at, F, g.at)], [(0, g.shape), (end, g.shape)])},
                             [(0, (0, .12, 0)), (.15, (0, .10, 0)), (.6, glance(b, earth, .35)), (2.2, glance(b, earth, .3)), (3.0, glance(b, earth + [.03, .1, 0], .3, )), (T["dry"], glance(b, earth, .3)), (T["off"] + .5, (.03, .02, .06)), (T["back"] + .1, (.02, .04, .05)), (end, (0, .12, 0))], low, fix, elbow=elbow, twist=.12, hips=.0), aside=.034, tilt=.04, stoop=[(0, 0), (.6, 0), (T["run"], .15), (2.8, .19), (T["dry"], .17), (T["back"], 0), (end, 0)]), .25), b)
        c = met(b, make, goals, end, quick=quick); c["leans"] = [max(0, c.get("leans", [0])[0] - 12)]; p, W = with_hand(b, c, "Right", g); mouth = p + W @ ROSE; c["props"] = {"can_": {"pieces": watering_can(), "track": things.rows(p, W), "held": [[0, end, "right"]]}, "plant": {"pieces": plant(), "track": things.rows([earth], np.eye(3))}, "table": {"pieces": [things.box((.30, .03, .30), (0, -.145, 0), "#a9835a")] + [things.box((.03, earth[1] - .16, .03), (x * .12, -.16 - (earth[1] - .16) / 2, z * .12), "#8d6b48") for x in (-1, 1) for z in (-1, 1)], "track": things.rows([earth], np.eye(3))}, **drops(mouth, W[:, :, 2], earth, t, T)}; c["far"] = can_far; c["grips"] = [("Right", "can_", g, 0, end)]; c["marks"] = T; c["met"] = at_met(c, goals); return c
    return chosen([(s, r, a) for s in (0.0, .2) for r in (-.35, 0.0, .35) for a in (.2, .45)], one, ("Right",), T["go"], T["back"], 2)


def drops(mouth, out, earth, t, T, many=8):
    """The water: drops one after the other from the spout to the earth, each again and again; before and after they lie in the earth."""
    fall = float(np.sqrt(2 * max(.02, (mouth[int(2.5 * FPS), 1] - earth[1])) / 9.8)); props = {}; lap = fall * 1.25
    for i in range(many):
        p = np.tile(earth - [0, .03, 0], (len(t), 1)).astype(float)
        for j, x in enumerate(t):
            s = ((x + i * lap / many) % lap); born = x - s
            if s <= fall and T["run"] - .05 <= born <= T["dry"] + .08:
                k = int(np.clip(round(born * FPS), 0, len(t) - 1)); v = unit(out[k]) * .08; q = mouth[k] + v * s - np.array([0, 4.9 * s * s, 0]); p[j] = q if q[1] > earth[1] - .01 else p[j]
        props[f"drop{i}"] = {"pieces": [things.ball(.0045, (0, 0, 0), "#7fc4e8")], "track": things.rows(p, np.eye(3))}; q = np.array(props[f"drop{i}"]["pieces"][0]["points"]); props[f"drop{i}"]["pieces"][0]["points"] = (q * [1, 2.6, 1]).round(5).tolist()
    return props


# ---- the broom
STAFF = .0100  # half as thick


def broom(long, stands):
    """From the floor up along y; its head is set on aslant (`stands`: how the head stands, seen from the staff), so that all of it is on the floor while the staff leans."""
    up = np.asarray(stands)[:, 1]; d = .142 / up[1]; head = [things.box((.27, .035, .050), (0, .125, 0), "#b8433a")] + [things.box((.020, .110, .044 + .010 * (i % 2)), ((i - 6) * .0205, .055, 0), "#e2c374" if i % 2 else "#d3b05c") for i in range(13)]
    return [things.tube(STAFF, long - d, (0, d + (long - d) / 2, 0), "#c98f4e"), things.lathe([(1e-5, d - .012), (.021, d - .012), (.016, d + .045), (1e-5, d + .045)], "#b8433a")] + [{**q, "points": (np.array(q["points"]) @ np.asarray(stands).T + [0, d, 0] - .142 * up).round(5).tolist()} for q in head]


def sweep(b):
    """The broom in both hands: strokes across before the feet, the broom lifted a little on its way back, the trunk and the weight going with it; it can go round for ever between `loop` and `round`."""
    T = {"loop": .95, "round": .95 + ROUND, "still": .95 + ROUND + 1.1, "end": 2 * ROUND}; end = T["end"]; t = times(end); turn_ = ROUND / 3; fast = track([(0, 0), (.25, 0), (T["loop"] - .1, 1), (T["round"] + .1, 1), (T["still"], 0), (end, 0)], t, .04)[:, 0]; u = np.concatenate([[0], np.cumsum((fast[1:] + fast[:-1]) / 2)]) / FPS / turn_ * 2 * np.pi; w = track([(0, 0), (.15, 0), (T["loop"] - .26, 1), (T["round"] + .26, 1), (T["still"], 0), (end, 0)], t, .06)[:, 0]
    far = float(np.clip((b.reach - .36) / .09, 0, 1))  # a short arm keeps to a shorter stroke: with the broom farther over its hand would be in the shirt
    lean = .05 + .05 * float(np.clip((.46 - b.reach) / .10, 0, 1)); front = max(b.front(y) for y in np.arange(b.high - .38, b.high - .08, .05)); near = front + .055 + .4 * b.belly() + .3 * lean; shoe = float(b.points[b.points[:, 1] < .10][:, 2].max()); swing = -np.cos(u) * w; raised = np.clip(-np.sin(u), 0, 1) ** 1.5 * w
    turns = t[1:][np.diff(np.sign(np.cos(u))) != 0]; turns = turns[turns > T["loop"] + .1]; ahead_ = (.02, .15); ways = [(float(a - .02), float(z - .10), s, to) for (a, z), s, to in zip([turns[i:i + 2] for i in (0, 1, 3, 4)], ("Left", "Right", "Right", "Left"), (ahead_, ahead_, (0, 0), (0, 0)))]; go = over(ways, t)  # a foot steps while the weight is on the other one
    foot = go + np.stack([-.31 + (.21 + .07 * far) * swing, .045 * raised, max(near + .08, shoe + .28) + .04 * np.sin(u) * w], 1); upper = go + np.stack([.01 + .005 * far + (.110 + .030 * far) * swing, b.high - .085 - .010 * far + .008 * np.sin(u) * w, near + .010 + .010 * far + .010 * np.cos(u) * w], 1); y = unit(upper - foot); long = float(np.linalg.norm(upper - foot, axis=1).mean()); come = [0, -.02, .16 * lean + lean * (b.high - b.at("Hips")[1])]
    gap = 1.55 * b.knuckle; hand = {"Left": long, "Right": long - gap}; at = {s: foot + y * d for s, d in hand.items()}; x = np.array([0, 0, 1.0]) - y * y[:, 2:]; x = unit(x + .35 * np.cross(y, [0, 0, 1.0])); R = np.stack([x, y, np.cross(x, y)], 2)

    def one(roll, turn, low_, high_, how, quick=False):
        elbow, arc = carried(b, *how); g = {"Left": fist(b, STAFF, "Left", high_), "Right": fist(b, STAFF, "Right", low_, thumb="over")}; F = {s: round_bar(g[s], y, forearm(b, s, at[s], trunk=come + go), r) for s, r in (("Right", roll), ("Left", turn))}; goals = [(f"{s.lower()} hand on the broom", s, 0, end, g[s].at, at[s], F[s], y) for s in SIDES]; sway = swing

        def make(low, fix):
            s = lean + .5 * low; q = range(0, len(t), 6)
            return tidy(stepping(ways, lambda: adding(lambda: steady([(float(t[i]), 1.0 * sway[i]) for i in q], lambda: done(b, end, {s_: ([Ride(0, end, at[s_], F[s_], g[s_].at)], [(0, g[s_].shape), (end, g[s_].shape)]) for s_ in SIDES}, [(float(t[i]), glance(b, foot[i] * [.7, 0, 1], .55)) for i in q], .5 * low, fix, elbow=elbow, twist=.20, hips=.0, after=.05), aside=.080, tilt=.05, stoop=[(0, s), (end, s)]), twist=lambda t: (.13 + .09 * far) * swing, hips=lambda t: np.tile([0, -.012, 0], (len(t), 1)))), b, tuple(SIDES))
        c = met(b, make, goals, end, most=.32, quick=quick, give=.60); m = Rotation.from_matrix(R).mean().as_matrix(); e = unit(m[:, 0] * [1, 0, 1]); stands = m.T @ np.stack([e, UP, np.cross(e, UP)], 1); c["props"] = {"broom": {"pieces": broom(hand["Left"] + .45 * b.knuckle, stands), "track": things.rows(foot, R)}}; c["leans"] = [max(0, c.get("leans", [0])[0] - 14)]; c["apart"] = c.get("apart", 0) + .2 * lofty(b, c, ("Right",)); c["marks"] = T; c["met"] = {**at_met(c, goals), **({} if quick else {f"{s.lower()} hand in the broom": poked(b, c, lambda p: grip.bar(STAFF)(p), "broom", s) for s in SIDES})}; return c if quick else looped(c, T["loop"], T["round"])
    return chosen([(r, u, l, h) for l, h in ((-.33, -.40), (-.33, -.22), (-.10, -.22)) for r in (.0,) for u in (-.35, -.20)], one, tuple(SIDES), 0, end, 2)


def far_of(name):
    r, l, blade, _ = KNIFE; return {"spoon": lambda p: grip.cone(STICK, STICK, SPOON - .04)(p - [0, .04 + (SPOON - .04) / 2, 0]), "knife": lambda p: np.minimum(grip.cone(r, r, l)(p), grip.slab((.002, blade, .030))(p - [0, l / 2 + blade / 2 + .004, .003])), "can_": can_far}[name]


sure.FAR.update({x: far_of(x) for x in ("spoon", "knife", "can_")})

HOUSE = {"parleRingBell": ring_bell, "parleOpenFridge": open_fridge, "parleOpenDrawer": open_drawer, "parleWipeTable": wipe_table, "parleStirPot": stir_pot, "parleChop": chop, "parleSweep": sweep, "parleWaterPlant": water_plant, "parleKnock": knock}

if __name__ == "__main__":
    import toon_day
    toon_day.main(sys.argv[1:], HOUSE)
