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
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import toon_grip as grip  # noqa: E402
import toon_shop as shop  # noqa: E402
import toon_sure as sure  # noqa: E402
import toon_things as things  # noqa: E402
from toon_day import weighed  # noqa: E402
from toon_moves import FPS, SHAPES, SIDES, UP, about, frame, track, unit, with_hand  # noqa: E402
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


def way(pieces, end, ease=1.5):
    """One way out of pieces, its turns without corners."""
    p, F = along(pieces, np.arange(int(round(end * FPS)) + 1) / FPS); q = Rotation.from_matrix(F).as_quat(); q *= np.concatenate([[1.0], np.cumprod(np.where((q[1:] * q[:-1]).sum(1) < 0, -1.0, 1.0))])[:, None]; return [Path_(p, Rotation.from_quat(gaussian_filter1d(q, ease, axis=0, mode="nearest")).as_matrix())]


def met(b, make, goals, end, most=.45, right=.0008, quick=False, fade=12):
    """`make(low, fix)` with the trunk no deeper than the arms ask for, and the hands put right on every picture of `goals`: [(name, side, from, to (seconds), spot in the hand, places (one a picture, or one), and maybe how the hand is to lie there (the same) and the way (the same) round which it may turn as it likes)].
    A spot may be a call (`foremost`) that finds it in the hand as it is at that picture."""
    n = int(round(end * FPS)) + 1; fix = {s: (np.zeros((n, 3)), np.tile(np.eye(3), (n, 1, 1))) for s in SIDES}; rows = [(k, s, np.arange(int(round(a * FPS)), int(round(z * FPS)) + 1), spot, np.broadcast_to(np.asarray(at, float), (n, 3)), (np.broadcast_to(turn[0], (n, 3, 3)), np.broadcast_to(np.asarray(turn[1], float), (n, 3)) if len(turn) > 1 else None) if turn else None) for k, s, a, z, spot, at, *turn in goals]
    short = lambda c: max(float(c["short"][s][i].max()) for _, s, i, *_ in rows)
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
    held = lambda R: Rotation.from_rotvec((v := Rotation.from_matrix(R).as_rotvec()) * np.minimum(1, .30 / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9))).as_matrix()  # what a wrist does not do is not asked of it harder and harder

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
    for turn in range(11):
        m, r_ = miss(c), turned(c); worst = max(float(np.linalg.norm(x, axis=1).max()) for x in m)
        if worst < right and (turn > 5 or max(float(np.linalg.norm(x, axis=1).max()) for x in r_) < .004) or turn == 10:
            break
        if low < most and short(c) > .0004:
            low += .02
        for s in {r[1] for r in rows}:
            i, v, w = (np.concatenate([x for x, r in zip(xs, rows) if r[1] == s]) for xs in ([r[2] for r in rows], m, r_)); o = np.argsort(i, kind="stable"); i, v, w = i[o], v[o], w[o]; t = np.arange(n); much = soft(1 - np.abs(t[:, None] - i[None]).min(1) / fade)[:, None]; over = lambda v: np.stack([np.interp(t, i, x) for x in v.T], 1) * much
            fix[s] = (fix[s][0] + .9 * over(v), held(Rotation.from_rotvec(.8 * over(w)).as_matrix() @ fix[s][1]))
        c = make(low, fix)
    c["missed"] = {r[0]: round(1000 * float(np.linalg.norm(x, axis=1).max()), 2) for r, x in zip(rows, miss(c))}; c["low"] = round(low, 2); w = [float(np.degrees(np.linalg.norm(x, axis=1).max())) for x in turned(c)]; c["leans"] = [round(max(w), 2)]; return c


def foremost(b, words, out):
    """The spot of the skin of some fingers that comes first against a surface (`out`: the way out of it), whatever way the hand lies at that picture."""
    known = {}

    def spot(c, side, i):
        v = c["shape"][side][i]; s = grip.skin(b, side); k = (side, v.tobytes())
        if k not in known:
            known[k] = s.posed(v)[np.any([s.of(w) for w in words], 0)]
        p = known[k]; far = p @ (c["at"][side][1][i].T @ -np.asarray(out, float)); on = far > far.max() - .0015; q = p[on].mean(0); return q + (far.max() - far[on].mean()) * (c["at"][side][1][i].T @ -np.asarray(out, float))
    return spot


def glance(b, place, much=.35):
    """Looks at a thing: the head goes so much less than all the way, the eyes do the rest."""
    p = np.asarray(place, float); return ("at", p + [0, much * (b.mouth[1] + .07 - p[1]), 0])


def times(end):
    return np.arange(int(round(end * FPS)) + 1) / FPS


def at_met(c, goals):
    return {k: [round((a + z) / 2, 2), c["missed"][k]] for k, _, a, z, *_ in goals}


# ---- the bell
RING = ((-.02, .10, .06), (.95, 1.30, .70), (1.10, 1.40, .75), (1.20, 1.40, .75), (.25, .7, .7), (.35, .5), .6)  # the forefinger out, the others half in
BELL, PRESS = 1.35, .004  # how high a bell is, how far its button goes in


def intercom():
    """On its post: a plate with a grille and a button, the front of the button at the origin."""
    return [things.box((.24, 2.1, .10), (0, 1.05 - BELL, .062), "#d8cfc0"), things.box((.10, .19, .012), (0, .035, .006), "#3a4147")] + [things.box((.060, .004, .002), (0, .075 + .011 * i, -.0008), "#8d979e") for i in range(5)] + [things.box((.040, .014, .002), (0, .035, -.0008), "#f0e6b0")]


def ring_bell(b):
    """Finds the button, puts the forefinger on it and presses, takes the hand back, brings the ear a little nearer and looks up to who will answer."""
    S = b.at("RightArm"); spot = np.array([-.10, BELL, S[2] + .74 * b.reach + .165]); T = {"go": .40, "touch": 1.25, "in": 1.36, "out": 1.66, "off": 1.78, "back": 2.65, "end": 4.2}; end = T["end"]; t = times(end); hang, H = hanging(b); s = grip.skin(b, "Right"); shape = grip.flat(RING); p = s.posed(shape)[s.of("Index")]; face = spot + [.05, .10, .0]; door = np.array([.55, b.high + .15, spot[2] + .2])
    deep = PRESS * track([(0, 0), (T["touch"], 0), (T["in"], 1), (T["out"], 1), (T["off"], 0), (end, 0)], t, .015)[:, 0]; button = spot + np.outer(deep, [0, 0, 1.0])

    def one(roll, dip, how, quick=False):
        elbow, arc = how; F = frame([.10, -dip, 1], [np.sin(roll), -np.cos(roll), 0]); tip = p[(p @ F.T)[:, 2] > (p @ F.T)[:, 2].max() - .0015].mean(0); goals = [("on the button", "Right", T["touch"], T["off"], foremost(b, ["Index"], [0, 0, -1.0]), button - [0, 0, .0004])]

        def make(low, fix):
            a = spot - F @ tip; pieces = way([Piece(T["go"], T["touch"], hang, a, H, F, [-arc[0], arc[1], arc[2]], [0, .02, .10], when=(.05, .80)), Ride(T["touch"], T["off"], button, np.tile(F, (len(t), 1, 1)), tip), Piece(T["off"], T["back"], a, hang, F, H, [0, -.01, -.10], [arc[0], -arc[1], -arc[2]], curve=BACK, when=(.25, 1))], end)
            return tidy(weighed([(0, 0), (.5, 0), (1.3, -.5), (1.8, -.4), (2.9, .7), (3.8, .5), (end, 0)], lambda: done(b, end, {"Right": (pieces, [(0, "loose"), (T["go"] + .15, "loose"), (T["touch"] - .25, shape), (T["off"] + .10, shape), (T["back"] - .25, "loose"), (end, "loose")])},
                             [(0, (0, 0, 0)), (.12, (0, 0, 0)), (.45, glance(b, spot)), (T["out"], glance(b, spot)), (2.15, ("at", face)), (2.6, (-.05, .04, -.13)), (3.0, (-.03, .03, -.13)), (3.5, (.28, -.04, .02)), (3.8, (.26, -.03, .02)), (end, (0, 0, 0))], low, fix, elbow=elbow, twist=.10, hips=.0), aside=.022, tilt=.03), b)
        c = met(b, make, goals, end, quick=quick); c["props"] = {"wall": {"pieces": intercom(), "track": things.rows([spot + [0, 0, .004]], np.eye(3))}, "button": {"pieces": [things.tube(.011, .010, (0, 0, .005), "#e8ebed", "z")], "track": things.rows(button, np.eye(3))}}; c["marks"] = T; c["met"] = at_met(c, goals); return c
    return chosen([(r, d) for r in (.1, .5, .9) for d in (-.15, .1, .35)], one, ("Right",), T["go"], T["back"])


# ---- the door
KNOCK = ((.95, 1.72, .95), (.98, 1.74, .95), (1.05, 1.72, .95), (1.12, 1.66, .95), (.35, .72, .62), (.55, .75), .9)


def leaf():
    """A front door, its face at the origin, the floor below it `BELL` down."""
    wood, dark = "#8a5a3a", "#744a2f"; return [things.box((.84, 2.08, .045), (0, 1.04 - BELL, .0235), wood)] + [things.box((.60, h, .004), (0, y - BELL, .0005), dark) for y, h in ((.52, .66), (1.42, .86))] + [things.tube(.011, .006, (0, 1.52 - BELL, -.002), "#c9ced3", "z"), things.tube(.024, .05, (.34, 1.02 - BELL, -.025), "#c9ced3", "z")]


def knock(b):
    """Comes up with a loose fist and knocks three times from the wrist and the elbow, waits with the head a little to the side, and lets the arm down."""
    S = b.at("RightArm"); spot = np.array([-.12, min(BELL, b.high + .06), S[2] + .70 * b.reach + .13]); hit = [1.22, 1.50, 1.78]; T = {"go": .40, "touch": hit[0], "off": hit[2] + .04, "back": 2.95, "end": 4.0}; end = T["end"]; hang, H = hanging(b); s = grip.skin(b, "Right"); shape = grip.flat(KNOCK); p = s.posed(shape)[s.of("Index2") | s.of("Middle2") | s.of("Index1") | s.of("Middle1")]; face = np.array([0, b.high + .15, spot[2]])

    def one(rise, roll, how, quick=False):
        elbow, arc = how; fore = lambda x: frame([.12, np.sin(x), np.cos(x)], [np.sin(roll) * .9, -np.cos(x) * np.cos(roll), np.sin(x) * np.cos(roll)]); F = fore(rise); G = fore(rise + .42); z = (p @ F.T)[:, 2]; tip = p[z > z.max() - .003].mean(0); tip = tip + F.T @ [0, 0, z.max() - (F @ tip)[2]]
        goals = [(f"knock {i + 1}", "Right", x, x, foremost(b, ["Index", "Middle"], [0, 0, -1.0]), spot - [0, 0, .0004]) for i, x in enumerate(hit)]

        def make(low, fix):
            a = spot - F @ tip; q = spot + [0, .035, -.075] - F @ tip - (G - F) @ (.35 * tip); wait = spot + [-.03, -.02, -.16] - G @ tip; keys = [(hit[0] - .13, q, G)]
            for i, x in enumerate(hit):
                keys += [(x, a, F)] + ([(x + .15, q + [0, 0, .015 * i], G)] if i < 2 else [])
            pieces = way([Piece(T["go"], keys[0][0], hang, q, H, G, [-arc[0], arc[1], arc[2]], [0, .06, .02], when=(.05, .85)), Flow(keys, [np.zeros(3)] * len(keys)), Flow([(hit[2], a, F), (hit[2] + .40, wait, G)], [np.zeros(3)] * 2), Piece(hit[2] + .55, T["back"], wait, hang, G, H, [0, -.05, 0], [arc[0], -arc[1], -arc[2]], curve=BACK, when=(.1, 1))], end, .6)
            return tidy(weighed([(0, 0), (.5, 0), (1.2, -.5), (1.9, -.4), (3.0, .6), (3.6, .4), (end, 0)], lambda: done(b, end, {"Right": (pieces, [(0, "loose"), (T["go"] + .1, "loose"), (hit[0] - .3, shape), (hit[2] + .30, shape), (T["back"] - .2, "loose"), (end, "loose")])},
                             [(0, (0, 0, 0)), (.12, (0, 0, 0)), (.45, glance(b, spot)), (hit[1], glance(b, spot)), (2.1, ("at", face)), (2.5, (-.12, .06, -.14)), (3.1, (-.10, .05, -.13)), (3.6, (0, .0, 0)), (end, (0, 0, 0))], low, fix, elbow=elbow, twist=.10, hips=.0), aside=.022, tilt=.03), b)
        c = met(b, make, goals, end, quick=quick, fade=4); c["props"] = {"door": {"pieces": leaf(), "track": things.rows([spot], np.eye(3))}}; c["marks"] = T; c["met"] = at_met(c, goals); return c
    return chosen([(r, o) for r in (.0, .3, .6) for o in (0, .5, 1.0)], one, ("Right",), T["go"], T["back"])


# ---- round bars: handles, sticks
def bar_grip(b, radius, slant=0.0, high=0.0, roll=0.0, side="Right"):
    """A hand closed round a thin bar that stands towards the thumb, leaning `slant` to the fingers; the thing is told from a place `high` below the hand and turned by `roll` in it."""
    g = kept(b, ("bar", radius, slant, side), lambda: grip.cup(b, side, (radius, radius, .30), 0.0, slant)); return grip.Grip(g.shape, g.at - g.turn[:, 1] * high, g.turn @ about(UP, np.array([-roll]))[0], g.far, g.told)


def slack(g, much=.55):
    """The same hand open for the bar to go in."""
    v = np.asarray(g.shape, float).copy(); v[:12] = v[:12] * (1 - much); v[12:15] += [.25, .0, -.25]; v[15:17] *= .5; return v


def turned_by(pieces, angle, at=(0, 0, 0)):
    R = about(UP, np.array([angle]))[0]; return [{**p, "points": (np.array(p["points"]) @ R.T + at).round(5).tolist()} for p in pieces]


# ---- the fridge
WIDE, HANDLE, OFF, THICK = .54, .009, .056, .055  # the door; its handle: half as thick, how far before it; how thick the door is


def fridge():
    """(what stands, the door from its hinge, the handle from its middle); the front of the door at z nought, the floor at y nought, the hinge at x nought on the right."""
    white, inner, glass = "#e9ecee", "#f7f9fa", "#bcd3da"; w, h, d, low = WIDE, 1.52, .52, .12; z = THICK + .004; wall = .035
    food = lambda x, y, r, tall, c: things.tube(r, tall, (x, y + tall / 2, z + .17), c)
    body = [things.box((w, .10, d), (w / 2, .05, z + d / 2), "#7e878c"), things.box((wall, h, d), (wall / 2, low + h / 2, z + d / 2), white), things.box((wall, h, d), (w - wall / 2, low + h / 2, z + d / 2), white), things.box((w, wall, d), (w / 2, low + wall / 2, z + d / 2), white), things.box((w, wall, d), (w / 2, low + h - wall / 2, z + d / 2), white), things.box((w, h, wall), (w / 2, low + h / 2, z + d - wall / 2), inner)]
    body += [things.box((w - 2 * wall, .008, d - .10), (w / 2, y, z + d / 2 + .01), glass) for y in (.62, .92, 1.22)] + [food(.13, .924, .034, .20, "#e08a1e"), food(.21, .924, .034, .20, "#f2f2ee"), food(.36, .924, .045, .09, "#b23a48"), food(.15, 1.224, .040, .10, "#e2b93b"), food(.33, 1.224, .055, .07, "#5b8f4a"), food(.40, .624, .050, .12, "#c86f2d"), food(.20, .624, .060, .10, "#7a9f57")] + [things.box((w - .09, .17, d - .12), (w / 2, .27, z + d / 2), "#cfe0e4")]
    door = [things.box((w, h, THICK), (w / 2, low + h / 2, THICK / 2), white), things.box((w - .02, h - .02, .004), (w / 2, low + h / 2, THICK + .001), inner)]
    bar = [things.tube(HANDLE, .34, (0, 0, 0), "#b9bfc3")] + [things.tube(.007, OFF, (0, k * .145, OFF / 2), "#b9bfc3", "z") for k in (-1, 1)]; return body, door, bar


def off_body(b, c, name):
    """How far a moving thing stays from trunk, head and clothes (mm; below nought: in them)."""
    q = np.array(c["props"][name]["track"], float); R = Rotation.from_quat(q[:, 3:]).as_matrix(); p = np.unique(np.concatenate([np.array(x["points"]) for x in things.fine(c, (name,), .06)["props"][name]["pieces"]]).round(4), axis=0)
    if not getattr(b, "worn", None):
        return 99.0
    import toon_clear as clear
    from scipy.spatial import cKDTree
    t, own, hips = clear.laid_out(b, c); P, W = clear.walk(b, own, hips); worst = 99.0
    for i in range(0, len(t), 3):
        far, _ = cKDTree(b.worn.all_posed(P, W, i, {})).query(p @ R[i].T + q[i, :3], distance_upper_bound=.08); worst = min(worst, 1000 * float(far.min())); worst = min(worst, -1000 * max(float(sh.deep(b.worn.all_posed(P, W, i, {}), p @ R[i].T + q[i, :3])[0].max()) for k, sh in b.worn.shells["Left"].items() if k != "other arm") or worst)
    return round(worst, 1)


def open_fridge(b):
    """Takes the handle, pulls the door open round its hinge with the weight going back, holds it and looks in from its open side, high and low, and closes it with the same hand."""
    S = b.at("RightArm"); high = min(1.16, b.high - .13); w = WIDE - .045; x0 = -abs(b.side(.9, 1.2)) + .025; z0 = S[2] + .80 * b.reach + .10 + OFF; hinge = np.array([x0 - w, 0, z0]); T = {"go": .40, "touch": 1.25, "pull": 1.40, "open": 2.35, "close": 4.05, "shut": 5.00, "off": 5.12, "back": 6.00, "end": 6.5}; end = T["end"]; t = times(end); hang, H = hanging(b); most = .80; inside = hinge + [.30, 1.02, .30]
    go = track([(0, 0), (T["pull"], 0), (T["pull"] + .22, .07), (T["open"], most), (T["close"] - .5, most + .02), (T["close"], most), (T["shut"] - .22, .10), (T["shut"], 0), (end, 0)], t, .05)[:, 0]; go = np.where((t < T["pull"] - .1) | (t > T["shut"] + .05), 0, np.maximum(go, 0)); R = about(UP, go); at = hinge + R @ np.array([w, high, -OFF])

    def one(yaw, with_, slant, how, quick=False):
        elbow, arc = how; g = bar_grip(b, HANDLE, slant); F = about(UP, yaw + with_ * go) @ g.turn.T; goals = [("hand on the handle", "Right", T["touch"], T["off"], g.at, at)]; ready = slack(g)

        def make(low, fix):
            a, z = at[int(T["touch"] * FPS)] - F[int(T["touch"] * FPS)] @ g.at, at[-1] - F[-1] @ g.at; back = -F[0][:, 0]
            pieces = way([Piece(T["go"], T["touch"], hang, a, H, F[0], [-arc[0], arc[1], arc[2]], -back * .10 + F[0][:, 1] * .05, when=(.05, .75)), Ride(T["touch"], T["off"], at, F, g.at), Piece(T["off"], T["back"], z, hang, F[-1], H, back * .10 - F[-1][:, 1] * .05, [arc[0], -arc[1], -arc[2]], curve=BACK, when=(.25, 1))], end)
            return tidy(weighed([(0, 0), (.6, 0), (1.3, -.45), (2.3, .75), (3.2, .45), (3.9, .7), (4.8, -.45), (5.3, -.3), (6.1, 0), (end, 0)], lambda: done(b, end, {"Right": (pieces, [(0, "loose"), (T["go"] + .15, "loose"), (T["touch"] - .25, ready), (T["touch"] - .02, ready), (T["touch"] + .12, g.shape), (T["off"] - .02, g.shape), (T["off"] + .14, ready), (T["back"] - .2, "loose"), (end, "loose")])},
                             [(0, (0, 0, 0)), (.12, (0, 0, 0)), (.45, glance(b, at[0])), (1.5, glance(b, at[0])), (2.15, glance(b, inside + [0, .25, 0])), (2.75, glance(b, inside + [-.05, .25, 0])), (3.25, glance(b, inside + [.05, -.20, 0])), (3.75, glance(b, inside + [0, -.15, 0])), (4.2, glance(b, at[int(4.3 * FPS)])), (5.0, glance(b, at[-1])), (5.6, (0, .02, 0)), (end, (0, 0, 0))], low, fix, elbow=elbow, twist=.25, hips=.0), aside=.040, tilt=.05), b)
        c = met(b, make, goals, end, quick=quick); stands, door, bar = fridge(); c["props"] = {"shelf": {"pieces": stands, "track": things.rows([hinge], np.eye(3))}, "door": {"pieces": door, "track": things.rows(np.tile(hinge, (len(t), 1)), R)}, "handle": {"pieces": bar, "track": things.rows(at, R)}}; c["marks"] = T; c["met"] = at_met(c, goals); return c
    c = chosen([(y, k, s) for y in (-.6, -.3, 0.0, .3) for k in (.25, .5) for s in (-.2, .15, .4)], one, ("Right",), T["go"], T["back"]); c["met"]["door off the body"] = [T["open"], max(0, 8 - off_body(b, c, "door"))]; return c


# ---- a drawer
OUT, LOW = .20, .895  # how far it comes out, how high its handle is


def drawers():
    """(the cabinet, the drawer) from the middle of the handle when it is shut; the front of the drawer `OFF_` behind it."""
    z = .050; teal, wood = "#5f7f86", "#8a6a45"; y0 = LOW; cab = [things.box((1.0, .04, .56), (0, 1.0 - .02 - y0, z + .27), wood), things.box((1.0, .74, .50), (0, .45 - y0, z + .27), teal), things.box((.27, .135, .50), (-.365, .885 - y0, z + .27), teal), things.box((.27, .135, .50), (.365, .885 - y0, z + .27), teal), things.box((.46, .135, .02), (0, .885 - y0, z + .50), teal)] + [things.box((.44, .005, .004), (0, y - y0, z + .021), "#4d686e") for y in (.60, .35)]
    w = .45; h = .125; d = .40; y = -.010; box_ = [things.box((w, h, .018), (0, y, z + .009), "#6f929a"), things.box((w - .03, .006, d), (0, y - h / 2 + .012, z + .018 + d / 2), "#c9a36b")] + [things.box((.010, h - .035, d), (k * (w / 2 - .02), y - .008, z + .018 + d / 2), "#c9a36b") for k in (-1, 1)] + [things.box((w - .03, h - .035, .01), (0, y - .008, z + .018 + d), "#c9a36b")]
    box_ += [things.box((.018, .006, .17), (x, y - h / 2 + .020, z + .12), c) for x, c in ((-.13, "#cfd4d8"), (-.10, "#cfd4d8"), (-.07, "#cfd4d8"), (.02, "#d8dde0"), (.05, "#d8dde0"))] + [things.box((.07, .03, .16), (.14, y - h / 2 + .03, z + .13), "#d9654a")]
    bar = [things.tube(.007, .17, (0, 0, 0), "#d6d8db", "x")] + [things.tube(.005, z, (k * .072, 0, z / 2), "#d6d8db", "z") for k in (-1, 1)]; return cab, box_ + bar


def open_drawer(b):
    """Bends to the drawer, hooks the fingers over its handle, draws it out coming up with it, looks through it, and pushes it shut."""
    near = max(b.front(y) for y in (.85, .92, 1.0)); x0 = -.15; z0 = near + OUT + .085; T = {"go": .40, "touch": 1.30, "pull": 1.44, "open": 2.25, "close": 3.70, "shut": 4.40, "off": 4.52, "back": 5.45, "end": 6.0}; end = T["end"]; t = times(end); hang, H = hanging(b); out = track([(0, 0), (T["pull"], 0), (T["pull"] + .15, .10), (T["open"], 1), (T["close"], 1), (T["shut"] - .15, .10), (T["shut"], 0), (end, 0)], t, .05)[:, 0]; out = np.where((t < T["pull"] - .1) | (t > T["shut"] + .08), 0, out) * OUT; at = np.array([x0, LOW, z0]) - np.outer(out, [0, 0, 1.0]); inside = np.array([x0 + .03, LOW - .03, z0 + .02])

    def one(dip, yaw, bend, how, quick=False):
        elbow, arc = how; g = bar_grip(b, .007); Q = about(UP, np.array([yaw]))[0] @ about([1.0, 0, 0], np.array([dip]))[0]; F0 = Q @ np.stack([[0, 0, 1.0], [0, -1, 0], [1.0, 0, 0]], 1); F0 = F0 @ np.diag([1, 1, np.sign(np.linalg.det(F0))]); up = F0 @ g.turn[:, 1]; F0 = Rotation.from_rotvec(np.cross(up, [1.0, 0, 0]) / max(1e-9, np.linalg.norm(np.cross(up, [1.0, 0, 0]))) * np.arccos(np.clip(up[0], -1, 1))).as_matrix() @ F0; F = np.tile(F0, (len(t), 1, 1)); goals = [("hand on the handle", "Right", T["touch"], T["off"], g.at, at)]; ready = slack(g, .7)

        def make(low, fix):
            a = at[0] - F0 @ g.at; pieces = way([Piece(T["go"], T["touch"], hang, a, H, F0, [-arc[0] * .5, .4 * arc[1], .10], [0, -.09, .05], when=(.05, .75)), Ride(T["touch"], T["off"], at, F, g.at), Piece(T["off"], T["back"], a, hang, F0, H, [0, .09, -.05], [arc[0] * .5, -.4 * arc[1], -.08], curve=BACK, when=(.25, 1))], end)
            s = lambda k: k * (bend + low)
            return tidy(weighed([(0, 0), (.6, 0), (1.3, -.5), (2.3, .3), (3.4, .5), (4.4, -.4), (5.2, 0), (end, 0)], lambda: done(b, end, {"Right": (pieces, [(0, "loose"), (T["go"] + .15, "loose"), (T["touch"] - .25, ready), (T["touch"] - .02, ready), (T["touch"] + .12, g.shape), (T["off"] - .02, g.shape), (T["off"] + .14, ready), (T["back"] - .2, "loose"), (end, "loose")])},
                             [(0, (0, 0, 0)), (.12, (0, 0, 0)), (.45, glance(b, at[0], .15)), (1.6, glance(b, at[0], .15)), (2.1, glance(b, inside, .1)), (2.6, glance(b, inside + [.14, 0, 0], .1)), (3.2, glance(b, inside + [-.10, 0, 0], .1)), (3.7, glance(b, at[0], .15)), (4.4, glance(b, at[0], .2)), (5.1, (0, .05, 0)), (end, (0, 0, 0))], .4 * low, fix, elbow=elbow, twist=.12, hips=.0), aside=.025, tilt=.03, stoop=[(0, 0), (.35, 0), (T["touch"], s(1)), (T["pull"] + .1, s(1)), (T["open"], s(.62)), (T["close"], s(.62)), (T["shut"], s(1)), (T["off"] + .05, s(1)), (T["back"], 0), (end, 0)]), b)
        c = met(b, make, goals, end, most=.7, quick=quick); cab, box_ = drawers(); c["props"] = {"table": {"pieces": cab, "track": things.rows([[x0, LOW, z0]], np.eye(3))}, "machine": {"pieces": box_[:-3], "track": things.rows(at, np.tile(np.eye(3), (len(t), 1, 1)))}, "handle": {"pieces": box_[-3:], "track": things.rows(at, np.tile(np.eye(3), (len(t), 1, 1)))}}; c["marks"] = T; c["met"] = at_met(c, goals); return c
    return chosen([(d, y, s) for d in (.0, .35, .7) for y in (-.3, 0.0) for s in (.18, .32)], one, ("Right",), T["go"], T["back"])


# ---- at the counter
CLOTH = .0055  # how thick a cloth is under the hand
KITCHEN = .92  # how high it is cooked


def rag(color="#e8c33a"):
    """A cloth as it lies under a hand: flat in the middle, its edges in soft folds."""
    x, z = np.meshgrid(np.linspace(-1, 1, 23), np.linspace(-1, 1, 19)); r = np.maximum(abs(x), abs(z)); u = soft((r - .62) / .38); y = CLOTH * .9 + u * (.0035 + .0055 * np.sin(5.2 * x + 2.1 * z) * np.cos(4.1 * z - 1.3 * x)) - .004 * u ** 4; wob = 1 + .05 * np.sin(3 * x + 1) * np.cos(2.6 * z); p = np.stack([.125 * x * wob, np.maximum(y, .0012), .095 * z * (1 + .05 * np.sin(4 * x))], -1).reshape(-1, 3); low = p * [1, 0, 1] + [0, .0003, 0]; n = 23; f = []
    for i in range(18):
        for j in range(22):
            a = i * n + j; f += [(a, a + n, a + n + 1), (a, a + n + 1, a + 1)]
    e = [*range(n)] + [n * i + n - 1 for i in range(1, 19)] + [18 * n + j for j in range(n - 2, -1, -1)] + [n * i for i in range(17, 0, -1)]; m = len(p); side = [t for a, c in zip(e, e[1:] + e[:1]) for t in ((a, c, m + c), (a, m + c, m + a))]; return [things.piece(np.concatenate([p, low]), f + side, color)]


def wipe_table(b):
    """Lays the hand on the cloth that lies on the counter and wipes in wide rounds, the trunk and the weight going along, then leaves it there. `loop`: between these two moments it can go round for ever."""
    _, near, k = counter(b); hang, H = hanging(b); turn_ = 1.20; T = {"go": .40, "touch": 1.25, "wipe": 1.35, "loop": 1.85, "round": 1.85 + 2 * turn_, "still": 1.85 + 2 * turn_ + .50, "off": 4.90, "back": 5.80, "end": 6.3}; end = T["end"]; t = times(end); g = kept(b, "flat right", lambda: shop.flat_grip(b, "Right"))
    fast = track([(0, 0), (T["wipe"], 0), (T["loop"] - .1, 1), (T["round"] + .1, 1), (T["still"], 0), (end, 0)], t, .04)[:, 0]; fast[(t >= T["loop"]) & (t <= T["round"])] = 1; u = np.concatenate([[0], np.cumsum((fast[1:] + fast[:-1]) / 2)]) / FPS / turn_ * 2 * np.pi; mid = np.array([-.09, TOP + CLOTH, near + .10 + .10 * k]); A, B = .16 * k, .055 * k
    x = -A * np.cos(u) - .045 * k * np.sin(u / 2); z = B * np.sin(u) + .03 * k * np.sin(u / 2) - .12 * x; at = mid + np.stack([x, 0 * x, z], 1); sway = np.interp(t, t, -x / A)

    def one(yaw, follow, lean, how, quick=False):
        elbow, arc = how; F = about(UP, yaw + follow * x / b.reach) @ frame([0, 0, 1], [0, -1, 0]); goals = [("hand on the cloth", "Right", T["touch"], T["off"], g.at, at, F, UP)]; i, j = int(T["touch"] * FPS), -1

        def make(low, fix):
            a, z_ = at[i] - F[i] @ g.at, at[j] - F[j] @ g.at; pieces = way([Piece(T["go"], T["touch"], hang, a, H, F[i], [-arc[0] - .3 * b.belly(), arc[1] + .9 * b.belly(), .5 * arc[2]], [0, -.07 - .2 * b.belly(), .05], when=(.05, .75)), Ride(T["touch"], T["off"], at, F, g.at), Piece(T["off"], T["back"], z_, hang, F[j], H, [0, .08 + .2 * b.belly(), -.03], [arc[0] + .3 * b.belly(), -arc[1] - .5 * b.belly(), -.5 * arc[2]], curve=BACK, when=(.25, 1))], end, 1.0); s = lean + .55 * low; w = [(0, 0), (.5, 0), (T["touch"], .45 * sway[i])] + [(float(t[q]), .5 * sway[q]) for q in range(int(T["wipe"] * FPS) + 3, int(T["off"] * FPS), 6)] + [(T["back"], 0), (end, 0)]
            return tidy(weighed(w, lambda: done(b, end, {"Right": (pieces, [(0, "loose"), (T["go"] + .2, "loose"), (T["touch"] - .25, SHAPES["open"]), (T["touch"] + .06, g.shape), (T["off"], g.shape), (T["off"] + .4, "loose"), (end, "loose")])},
                             [(0, (0, 0, 0)), (.12, (0, 0, 0)), (.45, glance(b, at[i], .25))] + [(float(t[q]), glance(b, .55 * at[q] + .45 * mid, .25)) for q in range(int(T["touch"] * FPS), int(T["off"] * FPS), 6)] + [(T["off"] + .55, (.05, .12, 0)), (end, (0, 0, 0))], .55 * low, fix, elbow=elbow, twist=.55, hips=.0, tip=.10), aside=.030, tilt=.05, stoop=[(0, 0), (.4, 0), (T["touch"], s), (T["off"], s), (T["back"], 0), (end, 0)]), b)
        c = met(b, make, goals, end, most=.7, quick=quick); f = c["at"]["Right"][1][:, :, 0]; faces = np.unwrap(np.arctan2(f[:, 0], f[:, 2])); i_, j_ = int(T["touch"] * FPS) + 1, int(T["off"] * FPS); faces[:i_], faces[j_:] = faces[i_], faces[j_]; c["props"] = {"cloth": {"pieces": rag(), "track": things.rows(at - [0, CLOTH, 0], about(UP, faces))}, "table": counter(b)[0]}; c["marks"] = T; c["met"] = {} if quick else at_met(c, goals); return c if quick else looped(c, T["loop"], T["round"])
    return chosen([(y, f, l) for y in (-.2, .15, .5) for f in (.6, 1.1) for l in (.08, .22)], one, ("Right",), T["touch"], T["off"])


def looped(c, a, z):
    """The body at `z` made the very one of `a`, what differs (breath, sway) spread over the time between: a player may go from `z` back to `a` without a seam."""
    t = np.array(c["times"]); i, j = int(round(a * FPS)), int(round(z * FPS)); w = np.where(t <= z, soft((t - a) / (z - a)), soft(1 - (t - z) / .6))[:, None]
    for n, q in c["turns"].items():
        q = np.array(q, float); R = Rotation.from_quat(q); d = (R[i] * R[j].inv()).as_rotvec(); new = (Rotation.from_rotvec(w * d) * R).as_quat(); new *= np.sign((new * q).sum(1, keepdims=True)); new[j] = new[i] * np.sign(new[i] @ new[j]); c["turns"][n] = np.round(new, 5).tolist()
    h = np.array(c["hips"], float); h = h + w * (h[i] - h[j]); h[j] = h[i]; c["hips"] = np.round(h, 5).tolist(); return c


# ---- the pot
POT, STICK, SPOON = (.100, .115), .0075, .27  # half as wide, how high; the spoon: half as thick, how long


def pot(color="#b5bcc1"):
    r, h = POT; return [things.lathe([(1e-5, 0), (r - .004, 0), (r, .005), (r, h), (r - .003, h), (r - .003, .005), (1e-5, .005)], color), things.tube(r - .0035, .060, (0, .035, 0), "#c4482b")] + [things.pipe([[k * (r - .002), h - .025, -.028], [k * (r + .022), h - .023, -.024], [k * (r + .028), h - .022, 0], [k * (r + .022), h - .023, .024], [k * (r - .002), h - .025, .028]], .005, "#2b3338") for k in (-1, 1)] + [things.ball(.008, (.045 * np.cos(x), .064, .045 * np.sin(x)), "#e06a45", high=.5) for x in (0, 1.9, 3.3, 4.6)]


def spoon():
    """From its lower end up along y."""
    wood = "#c69558"; q = things.ball(.021, (0, .026, 0), wood); q["points"] = (np.array(q["points"]) * [1, 1.35, .30] + [0, -.007, 0]).round(5).tolist(); return [q, things.tube(STICK, SPOON - .04, (0, .04 + (SPOON - .04) / 2, 0), wood)]


def stove(b):
    near = max(b.front(y) for y in (KITCHEN - .08, KITCHEN, KITCHEN + .06)) + standing_off(b); t_ = shop.table(KITCHEN, near); return t_, near, min(1.0, b.reach / .46)


def stir_pot(b):
    """Takes the spoon that leans in the pot, stirs in small rounds, looks in and smells it, and lets the spoon lean on the rim again."""
    stands, near, k = stove(b); c0 = np.array([-.10, KITCHEN + .006, near + .06 + .13 * k]); turn_ = 1.05; hang, H = hanging(b); T = {"go": .40, "touch": 1.30, "stir": 1.45, "loop": 1.95, "round": 1.95 + 2 * turn_, "still": 1.95 + 3 * turn_ + .45, "off": 5.75, "back": 6.65, "end": 7.1}; end = T["end"]; t = times(end)
    fast = track([(0, 0), (T["stir"], 0), (T["loop"] - .1, 1), (T["still"] - .35, 1), (T["still"], 0), (end, 0)], t, .04)[:, 0]; u = np.concatenate([[0], np.cumsum((fast[1:] + fast[:-1]) / 2)]) / FPS / turn_ * 2 * np.pi + 2.4; w = track([(0, 0), (T["stir"], 0), (T["loop"], 1), (T["still"] - .45, 1), (T["still"] + .05, 0), (end, 0)], t, .05)[:, :1]
    ring = lambda r, u: r * np.stack([np.cos(u), 0 * u, -np.sin(u)], 1); up = .205; foot = c0 + [0, .014, 0] + (1 - w) * np.array([.045, 0, .050]) + w * ([.010, 0, .035] + ring(.036, u)); lean = np.array([-.62, 0, -.50]) * (POT[0] - .011) / np.hypot(.62, .50); rest = c0 + np.array([.045, .014, .050]) + (lean - [.045, 0, .050] + np.array([0, POT[1] - .014, 0])) * (up / np.linalg.norm(lean - [.045, 0, .050] + np.array([0, POT[1] - .014, 0]))); hold = (1 - w) * rest + w * (c0 + [-.050, .014 + up * .82, -.085] + ring(.040, u - .3)); y = unit(hold - foot); Z = np.cross(np.array([1.0, 0, 0]), y); Z = unit(Z); R = np.stack([np.cross(y, Z), y, Z], 2); at = foot + y * up

    def one(roll, slant, how, quick=False):
        elbow, arc = how; g = bar_grip(b, STICK, slant, up, roll); F = R @ g.turn.T; spot = g.at + g.turn[:, 1] * up; goals = [("hand on the spoon", "Right", T["touch"], T["off"], spot, at, F, y)]; ready = slack(g); i = int(T["touch"] * FPS)

        def make(low, fix):
            a, z = at[i] - F[i] @ spot, at[-1] - F[-1] @ spot; back = -F[i][:, 0]; pieces = way([Piece(T["go"], T["touch"], hang, a, H, F[i], [-arc[0] - .3 * b.belly(), arc[1] + .6 * b.belly(), .7 * arc[2]], -back * .08 + F[i][:, 1] * .04, when=(.05, .75)), Ride(T["touch"], T["off"], at, F, spot), Piece(T["off"], T["back"], z, hang, F[-1], H, back * .08 - F[-1][:, 1] * .04, [arc[0] + .3 * b.belly(), -arc[1] - .4 * b.belly(), -.7 * arc[2]], curve=BACK, when=(.25, 1))], end, 1.0); s = .06 + .5 * low
            return tidy(weighed([(0, 0), (.5, 0), (1.3, -.45), (T["loop"], -.40), (T["round"], -.40), (T["round"] + 1.0, .55), (T["still"], .3), (6.2, 0), (end, 0)], lambda: done(b, end, {"Right": (pieces, [(0, "loose"), (T["go"] + .15, "loose"), (T["touch"] - .25, ready), (T["touch"] - .02, ready), (T["touch"] + .12, g.shape), (T["off"] - .02, g.shape), (T["off"] + .14, ready), (T["back"] - .2, "loose"), (end, "loose")])},
                             [(0, (0, 0, 0)), (.12, (0, 0, 0)), (.45, glance(b, c0, .3)), (T["loop"], glance(b, c0, .3)), (T["round"], glance(b, c0, .3)), (T["round"] + .55, glance(b, c0, -.02)), (T["round"] + 1.05, glance(b, c0, .0)), (T["still"] - .1, (-.05, .10, -.06)), (T["still"] + .22, (-.03, .20, -.05)), (T["off"] + .1, (-.03, .06, -.04)), (6.5, (0, .02, 0)), (end, (0, 0, 0))], .5 * low, fix, elbow=elbow, twist=.25, hips=.0), aside=.025, tilt=.035, stoop=[(0, 0), (.4, 0), (T["touch"], s), (T["round"], s), (T["round"] + .65, s + .13), (T["round"] + 1.0, s + .12), (T["still"], s), (T["off"], s), (T["back"], 0), (end, 0)]), b)
        c = met(b, make, goals, end, most=.6, quick=quick); a, z = T["touch"] + .1, T["off"]; p, W = with_hand(b, c, "Right", g); i_, j_ = int(round(a * FPS)), int(round(z * FPS)); much = np.minimum(soft((t - T["touch"]) / .2), soft((T["off"] + .1 - t) / .2)); q = foot + (p - foot) * much[:, None]; q[:i_], q[j_:] = foot[:i_], foot[j_:]; go = (Rotation.from_matrix(W) * Rotation.from_matrix(R).inv()).as_rotvec(); go[:i_] = go[j_:] = 0; Q = (Rotation.from_rotvec(go * much[:, None]) * Rotation.from_matrix(R)).as_matrix()
        if not quick:
            c = looped(c, T["loop"], T["round"])
        stands_ = {**stands, "pieces": stands["pieces"] + moving([things.box((.30, .006, .30), (0, .003, 0), "#22262b")] + moving(pot(), [0, .006, 0]), c0 - [0, .006, 0] - [0, KITCHEN, near])}
        c["props"] = {"spoon": {"pieces": spoon(), "track": things.rows(q, Q), "held": [[a, z, "right"]]}, "table": stands_}; c["far"] = far_of("spoon"); c["grips"] = [("Right", "spoon", g, a, z)]; c["marks"] = T; c["met"] = at_met(c, goals); return c
    return chosen([(r, s) for r in (-1.0, -.5, 0, .5, 1.0) for s in (-.3, 0.0, .3, .6)], one, ("Right",), T["go"], T["back"])


def far_of(name):
    return {"spoon": lambda p: grip.cone(STICK, STICK, SPOON - .04)(p - [0, .04 + (SPOON - .04) / 2, 0])}[name]


sure.FAR.update(spoon=far_of("spoon"))

HOUSE = {"parleRingBell": ring_bell, "parleKnock": knock, "parleOpenFridge": open_fridge, "parleOpenDrawer": open_drawer, "parleWipeTable": wipe_table, "parleStirPot": stir_pot}

if __name__ == "__main__":
    import toon_day
    toon_day.main(sys.argv[1:], HOUSE)
