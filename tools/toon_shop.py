"""
What is done in a shop with things: taken from a shelf, put down, pushed along the counter, handed to somebody. Worked out on each body, for the hand to get exactly to the thing.

    python tools/toon_shop.py OUT.json BODY.glb [NAME ...]          the movements on this body, each with its measures

The timing is that of people filmed taking things (`toon_copy`): a hand sets off slowly, is fastest after a third of its time and then feels its way; it leaves quickly with the thing.
The eyes are there before the hand, the trunk goes along, no more than the arm asks for, the other hand rests.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import toon_grip as grip  # noqa: E402
import toon_things as things  # noqa: E402
from toon_moves import ASIDE, BEHIND, FPS, SHAPES, SIDES, UNDER, UP, Hand, about, frame, ready, solve, unit, with_hand  # noqa: E402

# the share of the way that is done at each twentieth of the time: the mean of two people taking a glass and an egg from a counter (toon_copy: B and C)
REACH = [0, .018, .038, .072, .128, .218, .324, .422, .515, .574, .626, .668, .709, .755, .803, .858, .909, .948, .975, .991, 1]
CARRY = [0, .028, .064, .115, .18, .251, .323, .394, .462, .529, .593, .656, .715, .764, .806, .842, .877, .913, .949, .978, 1]
CAN, BOTTLE = (.033, .033, .115), (.037, .037, .225)  # half as wide below and above, and how tall
PARCEL = (.27, .16, .19)
COME = (.16, .06, .60)  # the last of the way to a thing on a board: so far straight on along the open hand, so far from above; by then it is turned
STAND = .28  # how far from a shelf one stands
ON_CAN = .012  # how far above its middle a can is held: the little finger stays off what it stands on
TOP = 1.0  # a counter
soft = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))  # noqa: E731


# ---- what a hand does, as pieces of a way
class Piece:
    """From `a` to `z` (seconds) a place of the hand (`spot`, as the hand has it: nought is the wrist) goes from `p` to `q`, leaving along `out` and arriving along `into`; the hand turns from `F` to `G` between the shares `when` of it."""

    def __init__(self, a, z, p, q, F, G, out=(0, 0, 0), into=(0, 0, 0), spot=(0, 0, 0), curve=REACH, when=(0, 1)):
        self.a, self.z, self.p, self.q, self.F, self.G = a, z, *(np.asarray(x, float) for x in (p, q, F, G)); self.out, self.into, self.spot, self.curve, self.when = np.asarray(out, float), np.asarray(into, float), np.asarray(spot, float), curve, when

    def at(self, t):
        u = np.clip((t - self.a) / max(1e-6, self.z - self.a), 0, 1); s = np.interp(u, np.linspace(0, 1, len(self.curve)), self.curve); k = np.linspace(0, 1, 200)[:, None]; way = (1 - k) ** 3 * self.p + 3 * (1 - k) ** 2 * k * (self.p + self.out) + 3 * (1 - k) * k ** 2 * (self.q - self.into) + k ** 3 * self.q
        far = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))]); far = far / far[-1] if far[-1] > 1e-6 else k[:, 0]; r = Rotation.from_matrix(self.F); go = (Rotation.from_matrix(self.G) * r.inv()).as_rotvec(); e = soft((s - self.when[0]) / (self.when[1] - self.when[0]))
        F = (Rotation.from_rotvec(go * e[:, None]) * r).as_matrix(); return np.stack([np.interp(s, far, c) for c in way.T], 1) - F @ self.spot, F


def along(pieces, t):
    """Wrist and hand at every moment, standing still between the pieces."""
    p = np.empty((len(t), 3)); F = np.empty((len(t), 3, 3)); last = -1
    for i, x in enumerate(pieces):
        on = (t >= x.a - 1e-6) if i else np.ones(len(t), bool); p[on], F[on] = x.at(t[on]); last = i
    return gaussian_filter1d(p, 1.0, axis=0, mode="nearest"), F


def hanging(b, side="Right"):
    """Where a hand hangs, and how."""
    k = SIDES[side]; S = b.at(side + "Arm"); out, drop = b.hangs(side)
    return np.array([k * out, S[1] - np.sqrt(max(drop ** 2 - (out - abs(S[0])) ** 2, .01)), S[2] + b.rest[2]]), b.at_thigh(side)


def done(b, end, hands, look, low=0.0, fix=None, elbow=(.42, -.85, -.30), after=.12, seed=101, twist=0.0, tip=0.0, hips=0.0, turn=.30):
    """The body doing what the hands do. `hands`: {side: (pieces, shapes)}; `low`: how far the trunk leans after a far hand; `turn`: how far one hand alone brings its shoulder forward."""
    n = int(round(end * FPS)) + 1; t = np.arange(n) / FPS; told, far, across = {}, np.zeros(n), np.zeros(n)
    for s, (pieces, size) in hands.items():
        p, F = along(pieces, t); p, F = (p + fix[s][0], fix[s][1] @ F) if fix else (p, F); S = b.at(s + "Arm"); d = p - S; r = hanging(b, s)[0] - S; down = soft((-d[:, 1] / np.linalg.norm(d, axis=1) + r[1] / np.linalg.norm(r) + .06) / .045)[:, None]; pole = np.array([.42, -.85, -.30] if np.isscalar(elbow) else elbow) * (1 - down) + np.array([b.rest[1], -.1, -1.0]) * down; pole = gaussian_filter1d(pole, 3, axis=0, mode="nearest")
        told[s] = Hand([(t[i], p[i], F[i][:, 0], F[i][:, 1], np.zeros(3)) for i in range(n)], size, elbow=pole, bulge=0, tuck=elbow if np.isscalar(elbow) else None, down=gaussian_filter1d(down[:, 0], 2, mode="nearest")); go = np.linalg.norm(d, axis=1) / b.reach * (1 - down[:, 0]); far = np.maximum(far, soft((go - .45) / .5)); across += (p[:, 0] - hanging(b, s)[0][0]) / len(hands) * (1 - down[:, 0])
    for s in SIDES:
        if s not in hands and s in getattr(b, "idle", {}):  # it hangs as far off as the belly asks for that comes round with the trunk
            told[s] = Hand([(0, None)], [(0, "loose")], aside=np.interp(t, *b.idle[s]))
    far, across = (gaussian_filter1d(x, 5, mode="nearest") for x in (far, across)); line = lambda v: [(t[i], v[i]) for i in range(0, n, 2)]
    c = solve(b, t[-1], told, look=look, bend=line(low * far), twist=line(twist * across + (turn * far * -SIDES[next(iter(hands))] if len(hands) == 1 else 0)), tilt=line(tip * across), hips=[(t[i], (x, -.004 * far[i] - 1.2 * x * x, (.012 + .05 * low) * far[i])) for i in range(0, n, 2) for x in [float(np.clip(hips * across[i], -.05, .05))]], seed=seed, after=after); c["body"] = b; return c


def hand_at(b, clip, side):
    """Wrist and hand (its own axes) as the finished movement has them."""
    n = side + "Hand"; return clip["places"][n], clip["world"][n] @ (b.world[b.of[n]].T @ b.hand[side])


def grown(make, stops, most=.45, right=.0008, quick=False):
    """`make(low, off)` with the trunk no deeper than the arms ask for, and every stop of a hand put right by what it was missed by: `stops`: [(name, second, side, spot in the hand, place)]."""
    off = {k: np.zeros(3) for k, *_ in stops}; low = 0.0
    if quick:  # only to compare: with a middling trunk, nothing put right
        c = make(.12, off); c["low"] = .12; c["missed"] = {k: 1000 * float(c["short"][s][max(0, int(x * FPS) - 1):int(x * FPS) + 2].max()) for k, x, s, *_ in stops}; c["each"] = c["missed"]; return c
    for _ in range(12):
        c = make(low, off); worst = max(float(c["short"][s][max(0, int(x * FPS) - 1):int(x * FPS) + 2].max()) for _, x, s, *_ in stops)
        if worst < .0004 or low >= most:
            break
        low += .04 if worst < .03 else .08
    step, was = {k: 1.0 for k in off}, {}
    for turn in range(8):
        miss = {}
        for k, x, s, spot, place in stops:
            p, F = c["at"][s]; i = int(round(x * FPS)); miss[k] = np.asarray(place) - p[i] - F[i] @ spot
        if turn == 7 or max(np.linalg.norm(v) for v in miss.values()) < right:
            break
        for k, v in miss.items():  # a wrist at its limit turns the hand as it goes: where that throws it to the other side it goes only so far as the two misses say
            if k in was and v @ was[k] < 0:
                step[k] *= np.linalg.norm(was[k]) / (np.linalg.norm(was[k]) + np.linalg.norm(v))
        if low < most and max(float(c["short"][s][max(0, int(x * FPS) - 1):int(x * FPS) + 2].max()) for _, x, s, *_ in stops) > .0004:
            low += .02  # put right, it may be too far for the arm after all
        was = miss; off = {k: off[k] + step[k] * miss[k] for k in off}; c = make(low, off)
    c["missed"] = {k: round(1000 * float(np.linalg.norm(v)), 2) for k, v in miss.items()}; c["each"] = c["missed"]; c["low"], c["off"] = round(low, 2), off; return c


def going(b, clip, side, g, take, leave, at=None, lies=np.eye(3)):
    """A thing over time: it lies where it is taken, goes with the hand, and lies where it is left (`at`: the places it lies at, before and after)."""
    p, W = with_hand(b, clip, side, g); n = len(p); a = 0 if take is None else int(round(take * FPS)); z = n - 1 if leave is None else int(round(leave * FPS)); clip["leans"] = [round(float(np.degrees(np.arccos(np.clip(W[i, 1, 1], -1, 1)))), 2) for i in (a, z)]
    p[:a], W[:a], p[z:], W[z:] = p[a], W[a], p[z], W[z]; return p, W


# ---- the things
def can(color="#c0392b", size=CAN):
    r, _, h = size; return [things.lathe([(1e-5, -h / 2), (r * .86, -h / 2), (r, -h / 2 + .006), (r, h / 2 - .007), (r * .86, h / 2)], color), things.tube(r * .84, .003, (0, h / 2, 0), "#d5d8da"), things.tube(r * 1.02, .045, (0, .004, 0), "#f2ead8")]


def bottle(color="#e08a1e", size=BOTTLE):
    r, _, h = size; return [things.lathe([(1e-5, -h / 2), (r * .92, -h / 2), (r, -h / 2 + .008), (r, h / 2 - .008), (r * .82, h / 2 + .014), (.0165, h / 2 + .040), (.0145, h / 2 + .052), (1e-5, h / 2 + .052)], color), things.tube(.0165, .016, (0, h / 2 + .058, 0), "#2f7d4f"), things.tube(r * 1.015, .030, (0, 0, 0), "#f2ead8")]


def shelf(top, near, wide=1.0, deep=.34, gap=.36, under=None):
    """Boards one above the other, the front of them at `near`; `top`: how high the one is that things are taken from."""
    ys = [y for y in (top - 2 * gap, top - gap, top, top + gap) if y > .06]; high = ys[-1] + .02; wood, side = "#a9835a", "#8d6b48"
    return {"pieces": [things.box((wide, .022, deep), (0, y - .011 - top, deep / 2), wood) for y in ys] + [things.box((.03, high, .03), (k * (wide / 2 - .015), high / 2 - top, deep - .010), side) for k in (-1, 1)] + [things.box((wide, high, .012), (0, high / 2 - top, deep + .006), "#c9b392")], "track": things.rows([[0, top, near]], np.eye(3))}


def table(top, near, wide=1.3, deep=.55):
    return {"pieces": [things.box((wide, .04, deep), (0, -.02, deep / 2), "#8a6a45"), things.box((wide - .04, top - .04, deep - .06), (0, -.04 - (top - .04) / 2, .02 + deep / 2), "#5f7f86")], "track": things.rows([[0, top, near]], np.eye(3))}


def standing_off(b):
    """How far from a counter one stands: as far as the arm lets its forearm rise in front with the elbow at the side, and farther the more belly there is to bring the hands round."""
    return .06 + .07 * float(np.clip((b.reach - b.belly() - .33) / .08, 0, 1)) + .35 * b.belly()


def round_grip(b, size, slant, side="Right", low=0.0):
    if not hasattr(b, "round_grips"):
        b.round_grips = {}
    k = (size, slant, side, low)
    if k not in b.round_grips:
        b.round_grips[k] = grip.cup(b, side, size, low, slant)
    return b.round_grips[k]


def lying(g, place, yaw, off=0):
    """The hand for the thing of a grip to stand upright at a place, turned so far about its own height: the place, and the hand."""
    return np.asarray(place, float) + off, about(UP, np.array([yaw]))[0] @ g.turn.T


GRIPS = [(s, y) for s in (-.35, -.15, .10, .30) for y in (-.6, -.3, 0.0, .3, .6, .9)]


def bent(clip, side, a, z):
    """How far the wrist is bent at most between two seconds (degrees)."""
    w = clip["wrist"][side][int(a * FPS):int(z * FPS) + 1]; return float(np.degrees(np.linalg.norm(w, axis=1)).max())


ELBOWS = [.022, .042, .065, .095]  # how far the elbow keeps off trunk and clothes (metres): as near as goes


ARCS = [(.02, .16, .14), (.02, .24, .18), (.03, .32, .12), (.04, .44, .04)]  # how a hand comes up from where it hangs, or goes back there: aside, up, ahead. Low before the body as long as nothing is in its way, else up first
HOW = [(e, a) for e in ELBOWS for a in ARCS]


def winged(b, clip, sides):
    """How far (degrees) an elbow stands off farther than people carry it, aside or back, at the worst moment, seen from the trunk; the arm at rest does not count."""
    worst = 0.0; T = clip["world"]["Spine2"] @ b.world[b.of["Spine2"]].T
    for s in sides:
        S, E, H = (np.asarray(clip["places"][s + x]) for x in ("Arm", "ForeArm", "Hand")); u = np.einsum("tji,tj->ti", T, E - S) / b.arm[s][0]; aside, back = (np.degrees(np.arcsin(np.clip(x, -1, 1))) for x in (SIDES[s] * u[:, 0], -u[:, 2])); worst = max(worst, float(np.maximum(aside - max(ASIDE, aside[0], aside[-1]), back - BEHIND).max()))
    return worst


def idle_by(b, clip, side):
    """How deep (metres) the arm that does nothing is in what is worn, over time: (seconds, depth), smooth."""
    import toon_clear as clear
    t, own, hips = clear.laid_out(b, clip); P, W = clear.walk(b, own, hips)
    for thin, step in ((2, 3), (1, 2)):  # a quick look first; that it is clear is only said after a full one
        at = list(range(0, len(t), step)); hit = clear.looked(b.worn, P, W, side, at, (), {}, thin=thin); d = np.array([max([float(r[2].max()) for r in hit.get(i, [])] or [0.0]) for i in at])
        if d.max() >= .0008:
            break
    return t[at], gaussian_filter1d(maximum_filter1d(d, 7, mode="nearest"), 2.5, mode="nearest"), float(d.max())


def into(b, clip, many=9):
    """How deep (mm) hands and forearms go into what is worn, the skin and the counter, at a few moments."""
    if not getattr(b, "worn", None):
        return 0.0
    import toon_clear as clear
    t, own, hips = clear.laid_out(b, clip); P, W = clear.walk(b, own, hips); at = np.linspace(0, len(t) - 1, min(many, len(t))).round().astype(int).tolist(); th = clear.around(things.fine(clip, clear.SOLID), len(t), t); return max([1000 * float(r[2].max()) for s in SIDES for x in clear.looked(b.worn, P, W, s, at, th, {}, thin=3 if many < 40 else 1).values() for r in x] or [0.0])


def clean(c):
    """Nothing of the hand in anything, the thing upright, every place met: this goes before a straighter wrist or a nearer elbow."""
    return c["into"] <= .8 and c["poke"] <= 1.5 and max(c.get("leans", [0])) <= 1.0 and max(c["missed"].values()) <= 1.5


def chosen(ways, make, sides, a, z, few=3):
    """Of several ways to hold a thing and to carry the elbow the one that stays out of the clothes, with the straightest wrist, the least trunk, and the thing upright: all are looked at quickly, the best few worked out."""
    worth = lambda c: max(bent(c, s, a, z) for s in sides) + 60 * c["low"] + 12 * max(c.get("leans", [0])) + 4 * max(0, max(c["missed"].values()) - 1) + 3 * c.get("apart", 0) + 10 * c.get("turned", 0) + 2.5 * winged(b_of(c), c, sides); fits = lambda c: worth(c) + 6 * max(0, poking(b_of(c), c, 6) - 1)
    near = [next(e for e in HOW if e[0] == x) for x in dict.fromkeys(e[0] for e in HOW)]; pairs = sorted(((fits(make(*w, e, True)), w, e[0]) for w in ways for e in near), key=lambda x: x[0])[:4 * few]  # a way that asks for the elbow farther off is not judged with the elbow in the belly
    rows = [(score + 3 * (HOW.index(e) % len(ARCS)), w, e, False) for score, w, x in pairs for e in HOW if e[0] == x]
    done_, learnt = [], {}  # what hit something on the way: the next to try has another way of it
    hopes = lambda x: x[0] + learnt.get(x[2][0], 0) + learnt.get(x[2][1], 0) + learnt.get(x[1], 0)
    def tried(most):
        """Works out the ways in `rows`, the most hopeful first, till there are so many or what is left looks no better."""
        while rows and len(done_) < most:
            k = min(range(len(rows)), key=lambda k: hopes(rows[k]))
            if len(done_) > 1 and any(clean(x[1]) and x[0] <= hopes(rows[k]) for x in done_):  # what is left does not look better than what is there
                break
            score, w, e, seen = rows.pop(k)
            if not seen:  # only what comes to the head of the row is looked at for what it hits
                c = make(*w, e, True); rows.append((score + 4 * into(b_of(c), c, 21), w, e, True)); continue
            c = make(*w, e)
            for s in SIDES if getattr(b_of(c), "worn", None) else ():
                for _ in range(6):  # the arm that does nothing, led out of the way of the trunk
                    ts, d, worst = idle_by(b_of(c), c, s) if s not in sides else (0, 0, 0)
                    if worst < .0008:
                        break
                    b = b_of(c); b.idle = {**getattr(b, "idle", {}), s: (ts, 2.2 * d + (np.interp(ts, *b.idle[s]) if s in getattr(b, "idle", {}) else 0))}; c = make(*w, e)
            c["wing"] = round(winged(b_of(c), c, sides)); c["into"] = round(into(b_of(c), c, 60), 1); c["into"] = c["into"] if c["into"] > .8 else round(into(b_of(c), c, 9999), 1); c["poke"] = round(poking(b_of(c), c), 1); done_.append((worth(c) + 4 * c["into"] + 6 * max(0, c["poke"] - 1) + 3 * (HOW.index(e) % len(ARCS)), c, w, e))
            if c["into"] > .8:
                for x in e:
                    learnt[x] = learnt.get(x, 0) + 2 * min(c["into"], 6)
            if max(c.get("leans", [0])) > 1.0:  # the wrist does not come round with the elbow there
                learnt[e[0]] = learnt.get(e[0], 0) + 12
            if not clean(c):
                learnt[w] = learnt.get(w, 0) + 3 * min(c["into"] + max(0, c["poke"] - 1.5), 6)
    tried(14)
    if not any(clean(x[1]) for x in done_):  # a thick arm beside a broad trunk: the quick look does not see that the elbow has to keep farther off, so that is asked for now
        far = max((x[3][0] for x in done_ if x[1]["into"] == min(y[1]["into"] for y in done_)), default=0); best = list(dict.fromkeys(x[2] for x in sorted(done_, key=lambda x: x[1]["into"])))[:2]; rows[:] = [(0.0, w, e, True) for w in best for e in HOW if e[0] > far and e[0] not in {x[3][0] for x in done_ if x[2] == w}]; learnt.clear(); tried(len(done_) + 8)
    _, c, w, e = min(done_, key=lambda x: (not clean(x[1]), x[0])); c["way"] = [*w, HOW.index(e)]; b_of(c).idle = {}; return c


DEARER = .25  # one stands wider only for legs that come so much (of the way) farther out of each other by it: the legs of shorts touch in the fork however one stands


def standing(b):
    """The body as it stands, for who asks for all its bones."""
    import toon_clear as clear
    c = solve(b, 1 / FPS, {}, sway=0.0); _, own, hips = clear.laid_out(b, c); return {"all": clear.walk(b, own, hips)}


def at_rest(b):
    """Fits how one stands to what is worn: the feet under the hips, or wider where that leads thighs and trousers out of each other, then the hanging arms as near to the body as leaves hands and elbows outside of it."""
    if getattr(b, "worn", None) is not None:
        import toon_walk as walk
        hip, wide = UNDER * abs(b.at("LeftUpLeg")[0]), abs(b.at("LeftFoot")[0]); [b.__dict__.pop(k, None) for k in ("hung", "hung_walk", "soles")]; asked = []
        for half in np.arange(hip, max(wide, hip + 1e-6), .0125):
            b.half = float(half); deep = float(walk.crossing(b, standing(b)).max()); asked.append((max(0.0, deep - .0015) + DEARER * (half - hip), b.half))
            if deep < .0015:
                break
        b.half = min(asked)[1]
    told = []
    for rest in sorted(((round(a, 3), e, .035) for a in np.arange(-.04, .085, .004) for e in (0, .35, .9, 1.6, 2.5)), key=lambda x: x[0] + .012 * x[1]):
        b.rest = rest; c = solve(b, 1.0, {}); deep = into(b, c, 3); full = into(b, c, 40) if deep < .2 else 0; told.append((full if full > .8 else deep, rest))  # a quick look, and a full one before it is said to be clear
        if told[-1][0] < .2:
            break
    b.rest = min(told, key=lambda x: x[0])[1]; return min(told, key=lambda x: x[0])


def poking(b, clip, step=1):
    """How deep (mm) a hand is in what it takes or leaves, at the worst picture of all (or of every `step`th)."""
    worst = 0.0
    for side, name, g, *_ in clip.get("grips", []):
        s = grip.skin(b, side); p, F = clip["at"][side]; q = np.array(clip["props"][name]["track"], float); R = Rotation.from_quat(q[:, 3:]).as_matrix()
        if g.far and name != "parcel":
            for i in range(0, len(p), step):
                at = F[i].T @ (q[i, :3] - p[i])
                if np.linalg.norm(at) < .30:
                    x = (s.posed(clip["shape"][side][i]) - at) @ (F[i].T @ R[i]); worst = max(worst, -1000 * float(clip["far"](x).min()))
    return worst


def b_of(clip):
    return clip["body"]


def opened(b, side, g, size):
    """The hand open round the thing it is about to take, or has just let go: how, and which way it comes to it (in the axes of the hand), so that neither thumb nor fingers go through it on the way."""
    if not hasattr(b, "opens"):
        b.opens = {}
    if id(g) not in b.opens:
        s = grip.skin(b, side); far = g.far; steps = (0, .012, .03, .055, .085, .12); thumb, rest = s.of("Thumb"), ~s.of("Thumb"); start = g.shape.copy()

        def of(x):
            v = start.copy(); v[:12] = start[:12] * (1 - np.clip(x[0], 0, .95)) + .05 * np.clip(x[0], 0, 1); v[12:15] = start[12:15] + x[1:4]; v[15:17] = start[15:17] * (1 - np.clip(x[4], 0, 1)); a = x[5]; return v, np.array([np.cos(a), np.sin(a), 0])

        def cost(x):
            v, d = of(x); p = s.posed(v); bad = 0.0
            for i, h in enumerate(steps):  # the thing is so much farther along the way than where it is held
                q = far(p - d * h); need = .004 if i else .002; bad += (np.maximum(0, need - q[thumb]).max() / .002) ** 2 + (np.maximum(0, (need if i else 0) - q[rest]).max() / .002) ** 2
            return bad + 1.5 * (x[0] - .5) ** 2 + 2 * (x[1:4] ** 2).sum() + .6 * (x[4] - .5) ** 2 + 3 * (x[5] - .85) ** 2 + 60 * max(0, x[0] - .9) ** 2
        best = min((minimize(cost, x0, method="Nelder-Mead", options={"maxiter": 260, "xatol": 2e-3, "fatol": 2e-3}) for x0 in ([.55, 0, 0, 0, .5, .8], [.7, .3, -.2, .3, .5, 1.1])), key=lambda r: r.fun); v, d = of(best.x); b.opens[id(g)] = (v, d, best.fun)
    return b.opens[id(g)][:2]


# ---- the movements
def held_place(b, size, floor=None):
    """Where a thing is carried: before the belly, the elbow at the side."""
    p = b.before(-.12, .42, .15 + .12 * b.belly())
    if floor is not None:
        p[1] = max(p[1], floor + size[2] / 2 + .09)
    return p


def shelf_take(b, top=1.18, size=CAN):
    """Looks at the can on the shelf, takes it out over the edge of the board, and has it before the body."""
    near = max(b.front(top), b.front(top - .3), b.front(top + .2)) + STAND; spot = np.array([-.15, top + size[2] / 2 + .001, near + .055]); held = held_place(b, size); T = {"go": .45, "touch": 1.50, "lift": 1.74, "have": 2.60}; end = 3.5; hang, H = hanging(b)

    def one(slant, yaw, how, quick=False):
        elbow, arc = how
        g = low_on(b, size, slant, ON_CAN); wide, come = opened(b, "Right", g, size)

        def make(low, off):
            p, F = lying(g, spot, yaw, off["take"]); q, G = lying(g, held, yaw + .25); wrist = p - F @ g.at; into = F @ come
            c = done(b, end, {"Right": ([Piece(T["go"], T["touch"], hang, wrist, H, F, [-arc[0], arc[1], arc[2]], into * COME[0] + [0, -COME[1], 0], when=(.05, COME[2])), Piece(T["lift"], T["have"], p, q, F, G, [0, .07, -.08], [0, -.15, -.02], g.at, CARRY)],
                                          [(0, "loose"), (T["go"] + .1, "loose"), (T["go"] + .60, wide), (T["touch"] - .01, wide), (T["touch"] + .13, g.shape), (end, g.shape)])},
                     [(0, (0, 0, 0)), (.18, (0, 0, 0)), (.55, ("at", spot)), (T["lift"], ("at", spot)), (T["lift"] + .45, ("at", held)), (T["have"] + .2, (0, .20, 0)), (end, (0, .05, 0))], low, elbow=elbow, twist=.10, hips=.05)
            c["at"] = {"Right": hand_at(b, c, "Right")}; return c
        c = grown(make, [("take", T["touch"] + .1, "Right", g.at, spot)], quick=quick); a = T["touch"] + .1; p, W = going(b, c, "Right", g, a, None)
        c["props"] = {"can": {"pieces": can(size=size), "track": things.rows(p, W), "held": [[a, end, "right"]]}, "shelf": shelf(top, near)}; c["props"]["shelf"]["pieces"] += [{**p, "points": (np.array(p["points"]) + spot - [0, top, near] + [x, 0, z]).round(5).tolist()} for x, z, col in [(.14, .02, "#2d6fa8"), (.24, .02, "#2d6fa8"), (-.14, .215, "#d9a441"), (-.24, .215, "#d9a441"), (.0, .215, "#c0392b"), (.13, .13, "#2d6fa8")] for p in can(col, size)]
        c["far"] = grip.cone(*size); c["grips"] = [("Right", "can", g, a, end)]; c["marks"] = T; return c
    return chosen(GRIPS, one, ("Right",), T["touch"], T["have"])


def put_down(b, top=TOP, size=CAN):
    """Comes with the can before the body, looks where it goes, sets it down, lets go and draws the hand back."""
    near = b.front(top) + standing_off(b); k = min(1.0, b.reach / .46); spot = np.array([-.10, top + size[2] / 2 + .001, near + .15 * k]); held = held_place(b, size, top); T = {"go": .55, "down": 1.45, "off": 1.72, "back": 2.75}; end = 3.3; hang, H = hanging(b)

    def one(slant, yaw, how, quick=False):
        elbow, arc = how
        g = low_on(b, size, slant, ON_CAN); wide, come = opened(b, "Right", g, size)

        def make(low, off):
            p, F = lying(g, held, yaw + .25); q, G = lying(g, spot, yaw, off["put"]); wrist = q - G @ g.at; away = -G @ come
            c = done(b, end, {"Right": ([Piece(T["go"], T["down"], p, q, F, G, [0, .05, .04], [0, -.07, .015], g.at, CARRY), Piece(T["off"], T["back"], wrist, hang, G, H, away * .22 + [0, .07, 0], [arc[0], -arc[1], -arc[2]], curve=[1 - x for x in REACH[::-1]], when=(.40, 1))],
                                          [(0, g.shape), (T["down"] + .08, g.shape), (T["off"] + .02, wide), (T["off"] + .30, wide), (T["off"] + .80, "loose"), (end, "loose")])},
                     [(0, (0, .12, 0)), (.2, (0, .05, 0)), (.5, ("at", spot)), (T["off"] + .1, ("at", spot)), (T["off"] + .55, (0, .05, 0)), (end, (0, 0, 0))], low, elbow=elbow, twist=.10, hips=.05)
            c["at"] = {"Right": hand_at(b, c, "Right")}; return c
        c = grown(make, [("put", T["down"] + .08, "Right", g.at, spot)], quick=quick); z = T["down"] + .08; p, W = going(b, c, "Right", g, None, z); c["leans"] = c["leans"][1:]
        c["props"] = {"can": {"pieces": can(size=size), "track": things.rows(p, W), "held": [[0, z, "right"]]}, "table": table(top, near)}; c["far"] = grip.cone(*size); c["grips"] = [("Right", "can", g, 0, z)]; c["marks"] = T; return c
    return chosen(GRIPS, one, ("Right",), T["go"], T["off"])


def flat_grip(b, side):
    """A hand laid flat on the side of a box: every finger bent as far as it lies on it, the thumb up along it."""
    s = grip.skin(b, side); v = grip.flat(((.05, .10, .06), (.05, .10, .06), (.05, .10, .06), (.05, .10, .06), (.75, .55, .10), (.05, .10), .70)); palm = np.quantile(s.posed(v)[s.of("")][:, 1], .995); far = lambda p: palm - p[:, 1]
    for f in range(4):  # the finger comes down on it, or gives way
        rows = s.of(grip.FINGERS[f]); lo, hi = -.45, .8
        for _ in range(24):
            mid = (lo + hi) / 2; w = v.copy(); w[3 * f:3 * f + 3] = [mid, .10, .06]
            if far(s.posed(w))[rows].min() > .0003: lo = mid
            else: hi = mid
        v[3 * f:3 * f + 3] = [lo, .10, .06]
    rows = s.of("Thumb"); lo, hi = -.5, 1.2
    for _ in range(24):
        mid = (lo + hi) / 2; w = v.copy(); w[14] = mid
        if far(s.posed(w))[rows].min() > .0003: lo = mid
        else: hi = mid
    v[14] = lo; return grip.Grip(v, np.array([b.knuckle * .95, palm, 0]), np.eye(3), far, grip.judged(s, v, far))


def slide(b, top=TOP, size=PARCEL):
    """Lays both hands on the sides of a parcel and pushes it along the counter from the left to the right, the weight of the body going along; the parcel turns a little with the arms."""
    near = b.front(top) + standing_off(b); k = min(1.0, b.reach / .46); w, h, d = size; z = near + .05 + d / 2; a, e = np.array([.155, top + h / 2 + .001, z]), np.array([-.155, top + h / 2 + .001, z]); T = {"go": .40, "touch": 1.45, "push": 1.62, "there": 2.62, "off": 2.78, "back": 3.75}; end = 4.2
    G = {s: flat_grip(b, s) for s in SIDES}; when = T["touch"] + .08; stop = T["there"] + .06

    def one(down, turn, how, quick=False):
        elbow, arc = how
        def make(low, off, fix=None):
            hands = {}; Y0, Y1 = (about(UP, np.array([x * turn]))[0] for x in (1, -1))
            for s, m in SIDES.items():
                side = np.array([m * w / 2, .012, -.035]); hang, H = hanging(b, s); f = frame([0, down, 1], [-m, 0, 0]); f0, f1 = Y0 @ f, Y1 @ f; p, q = a + Y0 @ side + off[s + " on"], e + Y1 @ side + off[s + " off"]; g = G[s]; out = np.array([m, 0, 0])
                hands[s] = ([Piece(T["go"], T["touch"], hang, p - f0 @ g.at, H, f0, [m * (.03 + arc[0]), arc[1], arc[2]], [-m * .13, -.11, .05], when=(.05, .75)), Piece(T["push"], T["there"], p, q, f0, f1, spot=g.at, curve=soft(np.linspace(0, 1, 41)) * .5 + .5 * np.interp(np.linspace(0, 1, 41), np.linspace(0, 1, 21), CARRY)),
                             Piece(T["off"], T["back"], q - f1 @ g.at, hang, f1, H, out * .12 + [0, .11, -.06], [-m * (.05 + arc[0]), -arc[1], -arc[2]], curve=[1 - x for x in REACH[::-1]], when=(.2, .95))], [(0, "loose"), (T["go"] + .2, "loose"), (T["touch"] - .3, SHAPES["open"]), (T["touch"], g.shape), (T["off"] + .02, g.shape), (T["off"] + .4, SHAPES["open"]), (T["back"] - .2, "loose"), (end, "loose")])
            c = done(b, end, hands, [(0, (0, 0, 0)), (.15, (0, 0, 0)), (.5, ("at", a)), (T["push"], ("at", a)), (T["push"] + .30, ("at", (a + 2 * e) / 3)), (T["there"], ("at", e)), (T["off"] + .2, ("at", e)), (T["off"] + .7, (0, .03, 0)), (end, (0, 0, 0))], low, fix, elbow, after=.05, twist=1.7, hips=.38, tip=-.10)
            c["at"] = {s: hand_at(b, c, s) for s in SIDES}; return c
        side = lambda m: np.array([m * w / 2, .012, -.035]); c = grown(make, [(s + n, x, s, G[s].at, p + about(UP, np.array([y]))[0] @ side(m)) for s, m in SIDES.items() for n, x, p, y in ((" on", when, a, turn), (" off", stop, e, -turn))], quick=quick)
        off = c.get("off"); n = len(c["times"]); i, j = int(round(when * FPS)), int(round(stop * FPS)); fix = {s: (np.zeros((n, 3)), np.tile(np.eye(3), (n, 1, 1))) for s in SIDES}; fades = np.ones(n); fades[:i] = soft(1 - (i - np.arange(i)) / 12); fades[j:] = soft(1 - np.arange(n - j) / 12)

        def where(c):  # the parcel as the two hands have it
            mine = {s: c["at"][s][0] + np.einsum("tij,j->ti", c["at"][s][1], G[s].at) for s in SIDES}; mid = sum(mine.values()) / 2; u = np.clip((mid[:, 0] - a[0]) / (e[0] - a[0]), 0, 1)
            for _ in range(3):
                R = about(UP, turn * (1 - 2 * u)); way = sum(mine[s] - R @ side(m) for s, m in SIDES.items()) / 2; u = np.clip((way[:, 0] - a[0]) / (e[0] - a[0]), 0, 1)
            way = gaussian_filter1d(way, 1.5, axis=0, mode="nearest"); way[:, 1:] = a[1:]; return way, about(UP, turn * (1 - 2 * np.clip((way[:, 0] - a[0]) / (e[0] - a[0]), 0, 1))), mine
        way, R, _ = where(c); way[:i], R[:i], way[j:], R[j:] = way[i], R[i], way[j], R[j]
        for _ in range(0 if quick else 5):  # both hands stay where they lie on it all the way
            mine = where(c)[2]
            for s, m in SIDES.items():
                e_ = way + R @ side(m) - mine[s]; e_[:i], e_[j:] = e_[i], e_[j]; to = R @ frame([0, down, 1], [-m, 0, 0]) @ np.swapaxes(c["at"][s][1], 1, 2); to[:i], to[j:] = to[i], to[j]; fix[s] = (fix[s][0] + e_ * fades[:, None], Rotation.from_rotvec(Rotation.from_matrix(to).as_rotvec() * fades[:, None]).as_matrix() @ fix[s][1])
            c = {**make(c["low"], off, fix), "low": c["low"], "missed": c["missed"], "off": off}
        p, mine = way, where(c)[2]; c["apart"] = round(1000 * max(float(np.linalg.norm(mine[s] - p - R @ side(m), axis=1)[i:j + 1].max()) for s, m in SIDES.items()), 2)
        c["turned"] = round(max(float(np.degrees(Rotation.from_matrix(np.einsum("tij,jk->tik", np.einsum("tji,tjk->tik", R[i:j + 1], c["at"][s][1][i:j + 1]), (R[i].T @ c["at"][s][1][i]).T)).magnitude()).max()) for s in SIDES), 1)
        c["props"] = {"parcel": {"pieces": [things.box(size, color="#c49a6c"), things.box((.045, size[1], size[2] + .001), (0, .0005, 0), "#e3cfa8")], "track": things.rows(p, R), "held": [[when, stop, "both"]]}, "table": table(top, near)}; c["grips"] = [(s, "parcel", G[s], when, stop) for s in SIDES]; c["marks"] = T; return c
    return chosen([(d, y) for d in (-.6, -.35, -.1) for y in (.24, .34)], one, tuple(SIDES), T["touch"], T["off"], 2)


# two people: they stand `APART`, the bottle changes hands at `MEET` (as the giver sees it), upright and standing still in the air for a moment
APART, MEET = .84, np.array([.0, 1.10, .42])
HANDS_AT = (-.062, .058)  # how high each hand is on the bottle, from its middle: the giver below


def meeting(b, given):
    return MEET if given else np.array([-MEET[0], MEET[1], APART - MEET[2]])


def hand_over(b, size=BOTTLE):
    """Holds a bottle, holds it out, waits until it is held, opens the hand and draws it back."""
    T = {"go": .45, "out": 1.35, "off": 1.98, "back": 3.00}; end = 3.8; spot = meeting(b, True); held = held_place(b, size); hang, H = hanging(b)

    def one(slant, yaw, how, quick=False):
        elbow, arc = how
        g = low_on(b, size, slant, HANDS_AT[0]); wide, come = opened(b, "Right", g, size)

        def make(low, off):
            p, F = lying(g, held, yaw + .15); q, G = lying(g, spot, yaw, off["give"]); wrist = q - G @ g.at; away = -G @ come
            c = done(b, end, {"Right": ([Piece(T["go"], T["out"], p, q, F, G, [0, .03, .06], [0, 0, .06], g.at, CARRY), Piece(T["off"], T["back"], wrist, hang, G, H, away * .15 + [0, -.02, 0], [arc[0] + .04, -arc[1], -arc[2]], curve=[1 - x for x in REACH[::-1]], when=(.40, 1))],
                                          [(0, g.shape), (T["off"] - .12, g.shape), (T["off"] + .02, wide), (T["off"] + .30, wide), (T["off"] + .80, "loose"), (end, "loose")])},
                     [(0, (0, .12, 0)), (.25, (0, 0, 0)), (.9, ("at", spot)), (T["off"], ("at", spot)), (T["off"] + .45, (0, -.02, .03)), (T["off"] + .9, (0, .06, .02)), (end, (0, 0, 0))], low, elbow=elbow, twist=.15, hips=.04)
            c["at"] = {"Right": hand_at(b, c, "Right")}; return c
        c = grown(make, [("give", 1.70, "Right", g.at, spot)], quick=quick); p, W = going(b, c, "Right", g, None, 1.70); c["leans"] = c["leans"][1:]; c["props"] = {"bottle": {"pieces": bottle(size=size), "track": things.rows(p, W), "held": [[0, 1.85, "right"]]}}; c["far"] = grip.cone(*size); c["grips"] = [("Right", "bottle", g, 0, 1.85)]; c["marks"] = T; c["partner"] = {"clip": "parleReceive", "at": [0, APART], "turn": float(np.pi)}; return c
    return chosen(GRIPS, one, ("Right",), T["go"], T["off"])


def receive(b, size=BOTTLE):
    """Sees it come, takes it above the other's hand, and has it before the body."""
    T = {"go": .70, "touch": 1.60, "lift": 2.06, "have": 2.95}; end = 3.8; spot = meeting(b, False); held = held_place(b, size); hang, H = hanging(b)

    def one(slant, yaw, how, quick=False):
        elbow, arc = how
        g = low_on(b, size, slant, HANDS_AT[1]); wide, come = opened(b, "Right", g, size)

        def make(low, off):
            p, F = lying(g, spot, yaw, off["take"]); q, G = lying(g, held, yaw + .15); wrist = p - F @ g.at; into = F @ come
            c = done(b, end, {"Right": ([Piece(T["go"], T["touch"], hang, wrist, H, F, [-arc[0], arc[1] - .10, arc[2]], into * .15, when=(.05, .8)), Piece(T["lift"], T["have"], p, q, F, G, [0, .06, -.03], [0, -.02, -.05], g.at, CARRY)],
                                          [(0, "loose"), (T["go"] + .1, "loose"), (T["go"] + .55, wide), (T["touch"] - .01, wide), (T["touch"] + .13, g.shape), (end, g.shape)])},
                     [(0, (0, 0, 0)), (.45, (0, 0, 0)), (.95, ("at", spot)), (T["lift"], ("at", spot)), (T["lift"] + .40, (0, .02, 0)), (T["have"], (0, .10, .02)), (end, (0, 0, 0))], low, elbow=elbow, twist=.15, hips=.04)
            c["at"] = {"Right": hand_at(b, c, "Right")}; return c
        c = grown(make, [("take", 1.85, "Right", g.at, spot)], quick=quick); p, W = going(b, c, "Right", g, 1.85, None); c["leans"] = c["leans"][:1]; c["props"] = {"bottle": {"pieces": bottle(size=size), "track": things.rows(p, W), "held": [[1.72, end, "right"]]}}; c["far"] = grip.cone(*size); c["grips"] = [("Right", "bottle", g, 1.72, end)]; c["marks"] = T; c["partner"] = {"clip": "parleHandOver", "at": [0, APART], "turn": float(np.pi)}; return c
    return chosen(GRIPS, one, ("Right",), T["touch"], T["have"])


def low_on(b, size, slant, high):
    """A hand round a tall thing so far above its middle, the thing told from its middle all the same."""
    if not hasattr(b, "low_grips"):
        b.low_grips = {}
    k = (size, slant, high)
    if k not in b.low_grips:
        g = round_grip(b, (size[0], size[1], .16), slant); b.low_grips[k] = grip.Grip(g.shape, g.at - g.turn[:, 1] * high, g.turn, g.far, g.told)
    return b.low_grips[k]


SHOP = {"parleShelfTake": shelf_take, "parlePutDown": put_down, "parleSlide": slide, "parleHandOver": hand_over, "parleReceive": receive}
KEPT = ("times", "turns", "hips", "props", "partner", "marks", "met", "clasp", "missed", "low", "leans", "way", "apart", "rides", "into", "turned", "poke", "wing")


def main(argv):
    import toon_clear as clear
    out, glb, *names = argv; worn = clear.Worn.read(glb); b = worn.body; b.worn = worn; clips = {}; print(Path(glb).stem, "arms at rest (mm in, aside, elbow)", at_rest(b), flush=True)
    for n in names or SHOP:
        c = SHOP[n](b); clips[n] = {k: c[k] for k in KEPT if k in c}; print(Path(glb).stem, n, {k: c[k] for k in ("missed", "low", "leans", "way", "apart", "rides", "into", "turned", "poke", "wing") if k in c}, "wrist", {s: round(bent(c, s, 0, 9)) for s in SIDES}, [(g[0], g[2].told["touch"], g[2].told["poke"]) for g in c.get("grips", [])], flush=True)
    Path(out).write_text(json.dumps({"clips": clips}, separators=(",", ":")))


if __name__ == "__main__":
    main(sys.argv[1:])
