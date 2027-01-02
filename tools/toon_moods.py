"""
Five small scenes of one person in which the whole body takes part: joy at good news, typing on a phone with both thumbs, going through some sheets of paper; and seated: a drink, and a calm look to both sides.

    python tools/toon_moods.py OUT.json BODY.glb [NAME ...]          the movements on this body, each with its measures

Trunk, legs and feet are those of `toon_walk` (`Pose`, `laid`), so the soles stay, the seat is met and the hands lie on the thighs as in every other movement of a seated person. What two hands hold goes its own way and both hands
go with it. All but the joy begin as they end, with the thing in the hand: they go round.
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import toon_clear as clear  # noqa: E402
import toon_faces as faces  # noqa: E402
import toon_grip as grip  # noqa: E402
import toon_shop as shop  # noqa: E402
import toon_talk as talk  # noqa: E402
import toon_things as things  # noqa: E402
import toon_walk as walk  # noqa: E402
from toon_moves import CUP, FPS, FRONT, LOWER, SHAPES, SIDES, UP, about, frame, track, unit  # noqa: E402
from toon_outing import PHONE, edge_grip, eyes_of, felt, off_body, phone, phone_grip, shown  # noqa: E402
from toon_serve import kept  # noqa: E402
from toon_walk import Pose, breath, deep_arms, easy, hanging, laid, level, soft, stood, waves  # noqa: E402

HANGS = "hangs"
OUT = (1.1, .25, -.25)  # where an elbow goes that has to give way
LOW, CLOSE = (.12, -1, -.40), (.75, -.75, -.45)  # an elbow at the flank, and one that a broad trunk pushes off a little
rows_of = lambda b, words: [b.of[w] for w in words]


def clock(end):
    return np.arange(int(round(end * FPS)) + 1) / FPS


def one(t, *keys, even=.10):
    """One value through its keys."""
    return track(list(keys), t, even)[:, 0]


def round_(v):
    """What goes round ends exactly as it began."""
    return v - (v[-1] - v[0]) * np.linspace(0, 1, len(v)).reshape(-1, *[1] * (v.ndim - 1)) if np.ndim(v) else v


def turned(b, clip, bone):
    """How a bone is turned from how it stands, picture by picture."""
    return clip["all"][1][:, b.of[bone]] @ b.world[b.of[bone]].T


# ---- trunk and arms
def trunk(b, t, w, look, bend, twist, seed, loop=True, arms=None, shape=None):
    """Who stands with the weight at `w` (-1 the right leg, 1 the left): hip and shoulders lean against each other, the trunk bends and turns, the head goes where `look` (yaw, down, lean) says."""
    w, look, bend, twist = (round_(v) if loop else v for v in (w, look, bend, twist))
    late = np.interp(t - .15, t, w); air = breath(t, 4.2); q = waves(t, seed, 6, loop); size = 1.15 * b.at("LeftUpLeg")[1] / .85
    pelvis = np.stack([.05 * w + .25 * twist, .15 * bend + .008 * np.abs(w), .085 * w], 1); chest = np.stack([twist - .04 * late + .006 * q[:, 1], bend + .012 * air + .005 * q[:, 2], -.035 * late], 1); head = look + np.stack([.010 * q[:, 3], .008 * q[:, 4], .03 * late + .008 * q[:, 5]], 1)
    go = np.stack([.036 * size * w, 0 * t, .005 * np.abs(w) - .10 * .15 * bend], 1); feet = stood(b, t); go[:, 1] = level(b, go, pelvis, feet, tall={s: .0065 * np.maximum(0, k * w) for s, k in SIDES.items()}); return Pose(t, go, pelvis, chest, head, feet, arms or {s: dict(lift=.010 * air) for s in SIDES}, shape)


def gaze(b, p, place, share=.9):
    """How far a head is turned and lowered to look at places (frames, 3), the trunk being as in `p`: (yaw, down)."""
    c = laid(b, replace(p, arms={})); d = place - c["all"][0][:, b.of["Head"]] - [0, .07, .06]; return share * np.arctan2(d[:, 0], np.maximum(d[:, 2], .05)), share * -np.arctan2(d[:, 1], np.hypot(d[:, 0], d[:, 2]))


def by_ways(b, p, keys, late=.05, seconds=None):
    """The arms told by the ways of their two bones, seen from the chest, as in `toon_talk`: `keys` {side: [(second, HANGS) or (second, upper arm, forearm, palm, (bent to the palm, to the thumb))]}. Gives `p` with the hands where that brings them."""
    c = laid(b, p); P = c["all"][0]; chest = turned(b, c, "Spine2"); hung = hanging(b); arms = dict(p.arms); t = p.t
    for s, k in SIDES.items():
        if s not in keys:
            continue
        m = np.array([k, 1, 1]); r = hung[s][0]; up, fore = b.at(s + "ForeArm") - b.at(s + "Arm"), b.at(s + "Hand") - b.at(s + "ForeArm"); F = r["Hand"] @ b.hand[s]; rest = unit(r["Arm"] @ up) * m, unit(r["ForeArm"] @ fore) * m, F[:, 1] * m, talk.bends(F, unit(r["ForeArm"] @ fore), k)
        ks = [(x[0], *(rest if isinstance(x[1], str) else x[1:])) for x in keys[s]]; of = lambda i, off=0.0, even=.055: talk.run([(x[0], unit(x[i]) if i < 4 else x[i]) for x in ks], t, off, even); own = lambda v: np.einsum("tij,tj->ti", chest, unit(v) * m); u, f = own(of(1)), own(of(2, .02))
        F = talk.handed(f, own(of(3, late)), of(4, late), k); S = P[:, b.of[s + "Arm"]]; arms[s] = {**p.arms.get(s, {}), "place": S + u * b.arm[s][0] + f * b.arm[s][1], "turn": F, "pole": u * m, "on": soft((t - .02) / .16) * soft((t[-1] - .02 - t) / .16)}
    return replace(p, arms=arms)


def holding(b, g, place, turn):
    """The wrist and the hand of a grip on a thing that is at `place` (frames, 3) and lies as `turn` (frames, 3, 3) says."""
    F = turn @ g.turn.T; return place - F @ g.at, F


def given(p, s, place, turn, pole=(.35, -1, -.35)):
    """`p` with a hand that is always somewhere."""
    return replace(p, arms={**p.arms, s: {**p.arms.get(s, {}), "place": place, "turn": turn, "pole": pole, "on": np.ones(len(p.t))}})


def bent(b, clip, s):
    """How a wrist is bent, picture by picture: to the palm and to the thumb (radians)."""
    P = clip["all"][0]; f = unit(P[:, b.of[s + "Hand"]] - P[:, b.of[s + "ForeArm"]]); return grip.bend_of(turned(b, clip, s + "Hand") @ b.hand[s], f)


def freed(b, p, sides, loop=True, wide=OUT, steps=(0, .15, .3, .45, .6, .8, 1.0), press=.003):
    """The elbows of hands that have their place go out from the trunk as far as they must, and no farther, never in a hurry."""
    if getattr(b, "worn", None) is None:
        return p
    base = {s: np.broadcast_to(unit(p.arms[s]["pole"]), (len(p.t), 3)) for s in sides}; way = lambda s, x: unit(base[s] * (1 - x) + unit(wide) * x); deep = {s: [] for s in sides}; ends = "wrap" if loop else "nearest"
    for x in steps:
        d = deep_arms(b, laid(b, replace(p, arms={**p.arms, **{s: {**p.arms[s], "pole": way(s, x)} for s in sides}})), step=3); [deep[s].append(d[s]) for s in sides]
    arms = dict(p.arms)
    for s in sides:
        d = np.array(deep[s]); ok = d < press; need = np.array(steps)[np.where(ok.any(0), ok.argmax(0), d.argmin(0))]; need = need[:-1] if loop else need; need = gaussian_filter1d(maximum_filter1d(need, 15, mode=ends), 5, mode=ends); need = np.append(need, need[0]) if loop else need; arms[s] = {**p.arms[s], "pole": way(s, need[:, None])}
    return replace(p, arms=arms)


def at_pictures(p, few):
    """A pose at some pictures only."""
    return Pose(p.t[:len(few)], *(getattr(p, n)[few] for n in ("hips", "pelvis", "chest", "head")), {s: tuple(x[few] for x in f) for s, f in p.feet.items()}, {})


OUTWARDS = (0, .25, .5, .8)  # how far the elbows are out when a way is looked for


def chosen(b, base, few, options, put, wide=OUT, pole=(.30, -1, -.25), closer=60):
    """The best of some ways to hold a thing: wrists as straight as wrists like, arms neither at full length nor in the body, the elbows low. `options`: [(what, how little it is liked)]; `put`: what -> {side: (wrist, hand) at the pictures `few`}. Gives (what, how far the elbows are out, how far the wrists are bent, how deep the arms are)."""
    short = at_pictures(base, few); found = []
    for number, (what, dislike) in enumerate(options):
        hands = put(what)
        if hands is None:
            continue
        for x in OUTWARDS:
            p = short
            for s, (a, F) in hands.items():
                p = given(p, s, a, F, unit(pole) * (1 - x) + unit(wide) * x)
            c = laid(b, p); P = c["all"][0]; wrist = max(float(np.hypot(*(np.abs(bent(b, c, s)) / [grip.FLEX, grip.ASIDE]).T).max()) for s in hands); far = max(float(np.linalg.norm(a - P[:, b.of[s + "Arm"]], axis=1).max()) for s, (a, _) in hands.items()) / b.reach
            chest = turned(b, c, "Spine2"); O = P[:, None, b.of["Spine2"]]; tight = 0.0
            for s in hands:  # a first guess at how deep they are, the trunk taken as an oval at each height
                S, E, H = (P[:, b.of[s + n]] for n in ("Arm", "ForeArm", "Hand")); spots = np.stack([S + (E - S) * .8, E, *(E + (H - E) * j for j in (.25, .5, .75))], 1) - O; tight = max(tight, float((b.inside(np.einsum("tji,tkj->tki", chest, spots) + b.at("Spine2")) + .032).max()))
            found.append((dislike + (max(0, tight) / .025) ** 2 + 5 * max(0, wrist - .6) ** 2 + 60 * max(0, far - .90) ** 2 + 8 * (far > .985) + .8 * x * x, number, x, what, wrist, p))
    best = None
    for cost, _, x, what, wrist, p in sorted(found, key=lambda f: f[:3])[:closer]:
        deep = max(float(deep_arms(b, laid(b, p))[s].max()) for s in p.arms) if getattr(b, "worn", None) is not None else 0.0; cost += (max(0, deep - .0025) / .006) ** 2
        if best is None or cost < best[0]:
            best = cost, what, x, round(wrist, 2), round(1000 * deep, 1)
    return best[1:]


def spread(x, pole=(.30, -1, -.25), wide=OUT):
    return unit(pole) * (1 - x) + unit(wide) * x


def finished(b, clip, **more):
    """The helpers of the joints written down, and everything as it then stands."""
    clip = talk.helped(b, clip); clip["all"] = clear.walk(b, *clear.laid_out(b, clip)[1:]); clip.update(more); return clip


def held_at(b, clip, s, g):
    """Where a thing in a hand is and how it lies, told by where the hand has come to."""
    F = turned(b, clip, s + "Hand") @ b.hand[s]; return clip["all"][0][:, b.of[s + "Hand"]] + F @ g.at, F @ g.turn


# ---- joy

def fist(b, side):
    """A hand closed as in joy: every finger rolled in until its end lies on the palm, the four as one, and the thumb across the first two."""
    def make():
        s = grip.skin(b, side); v = grip.flat((*CLOSED, (.1, .6, .75), (.3, .5), .95)).copy(); palm = s.points[s.of("") & (s.normals[:, 1] > 0)]; tree = cKDTree(palm[:, [0, 2]])

        def over(p):  # how high over the palm, or how deep under its skin
            return p[:, 1] - np.median(palm[tree.query(p[:, [0, 2]], k=4)[1], 1], axis=1)
        rows_ = [(s.of(name + "3"), s.of(name + "2") | s.of(name + "3"), s.of(name + "1")) for name in grip.FINGERS]; best = (9e9, None)
        for lean in np.arange(-.60, .61, .15):  # (how the skin of a hand sits round its bones is not the same left and right)
            v[18:22] = lean; whole = .5 * lean ** 2; was = None
            for g, (end, all_, root) in enumerate(rows_):
                least = 9e9
                for one in np.arange(1.0, 1.57, .14):
                    for two in np.arange(1.2, 1.9, .16):
                        for three in (.65, .95):
                            # the end on the palm and not in it, over the knuckle it belongs to, all bent much alike
                            v[3 * g:3 * g + 3] = x = np.array([one, two, three]); p = s.posed(v); d = over(p[all_]); off = p[end].mean(0) - p[root].mean(0); cost = (max(0, float(np.quantile(d[end[all_]], .1)) - .001) / .002) ** 2 + (max(0, -.0010 - float(np.quantile(d, .03))) / .001) ** 2 + (off[2] / .005) ** 2 + 2 * ((x - CLOSED[g]) ** 2).sum() + (0 if was is None else 6 * ((x - was)[:2] ** 2).sum())
                            if cost < least:
                                least, good = cost, x
                v[3 * g:3 * g + 3] = was = good; whole += least
            if whole < best[0]:
                best = whole, v.copy()
        v = best[1]
        p, n = s.posed(v, True); first, second = (p[s.of(f + "2") & (n[:, 1] > .5)].mean(0) for f in grip.FINGERS[:2]); bent = p[~s.of("Thumb") & ~s.of("")]; thumb, tip = s.of("Thumb2") | s.of("Thumb3"), s.of("Thumb3"); aim = .3 * first + .7 * second; flat_ = cKDTree(bent[:, [0, 2]]); high = bent[flat_.query_ball_point(aim[[0, 2]], .006), 1].max()

        def clear_(q):  # how high the thumb is over the highest finger under it (m; much where there is none)
            return np.array([y - bent[i, 1].max() if i else .05 for y, i in zip(q[:, 1], flat_.query_ball_point(q[:, [0, 2]], .0035))])

        def cost(x):  # the pad on the middle bones of the first two, its last bone flat across them, outside
            v[[*range(12, 17), 26]] = x; p = s.posed(v); h = clear_(p[thumb][::2]); last = p[tip].mean(0); return ((min(.02, float(np.quantile(h, .03))) - .0005) / (.001 if np.quantile(h, .03) < .0005 else .003)) ** 2 + (np.linalg.norm((last - aim)[[0, 2]]) / .006) ** 2 + (max(0, last[1] - high - .007) / .0015) ** 2 + 150 * (np.maximum(0, .10 - x[3:5]) ** 2 + np.maximum(0, x[3:5] - 1.2) ** 2).sum() + .5 * x[5] ** 2 + 40 * max(0, abs(x[5]) - .9) ** 2 + 2 * (np.linalg.norm(x[:3]) - 1) ** 2
        v[[*range(12, 17), 26]] = min((minimize(cost, (*x, roll), method="Nelder-Mead", options={"maxiter": 600, "xatol": 1e-3, "fatol": 1e-3, "initial_simplex": np.array([*x, roll]) + np.vstack([np.zeros(6), .15 * np.eye(6)])}) for x in ((.1, .6, .8, .5, .6), (.3, .5, .6, .9, .7)) for roll in (-.6, 0, .6)), key=lambda z: z.fun).x; return v
    return kept(b, ("joy", side), make)


CLOSED = ((1.35, 1.75, .85), (1.38, 1.75, .85), (1.38, 1.72, .85), (1.35, 1.65, .85))  # how a finger of a fist is bent where nothing is in its way


def risen(b, go, pelvis, feet, dip):
    """How high the pelvis is over the feet: as high as the legs carry it at the length they have in standing."""
    hung = hanging(b)["hips"]; R = walk.turn_of(*pelvis.T); high = []
    for s in SIDES:
        rest = float(np.linalg.norm(b.at(s + "UpLeg") + hung - b.stand(s + "Foot"))); top = b.at("Hips") + hung + np.einsum("tij,j->ti", R, b.at(s + "UpLeg") - b.at("Hips")) + go * [1, 0, 1]; d = feet[s][0] - top; high.append(d[:, 1] + np.sqrt(np.maximum(rest ** 2 - d[:, 0] ** 2 - d[:, 2] ** 2, .3 * rest ** 2)))
    return gaussian_filter1d(np.minimum(*high), 1.2, mode="nearest") + dip


def happy(b):
    """Good news: hears it, gathers in a small dip with the fists before the chest, and up it goes: the chest open, both fists up and clear of the face, the right one far over it and the left one half as high; then the left one wide and the right one pulled in to the ribs; bounces twice in the knees for joy, the fists going down and up with them, the soles on the floor, enjoys it with the head to one side (the knees bend as in sitting down, the seat back and the chest over the feet), and the arms come down by the flanks, the elbows first."""
    end = 3.55; t = clock(end); dip = one(t, (0, 0), (.18, 0), (.50, -.062), (.62, -.058), (.86, 0), (1.18, 0), (1.62, -.050), (1.80, 0), (1.90, 0), (2.08, -.044), (2.25, 0), (2.34, 0), (2.56, -.020), (2.85, 0), (end, 0), even=.035)
    w = one(t, (0, 0), (.30, 0), (.95, .75), (1.22, .60), (1.80, -.75), (2.00, -.65), (2.50, .62), (2.90, .45), (3.40, 0), (end, 0)); joy = one(t, (0, 0), (.60, 0), (.95, 1), (2.43, .8), (3.04, 0), (end, 0)); feet = stood(b, t)
    bend = one(t, (0, 0), (.15, -.01), (.50, .20), (.62, .19), (.92, -.07), (1.15, -.06), (1.54, .15), (1.78, -.03), (2.01, .13), (2.24, -.01), (2.50, .07), (2.89, .015), (3.21, 0), (end, 0), even=.05); twist = one(t, (0, 0), (.45, .04), (.95, -.09), (1.60, .05), (2.00, .09), (2.80, .03), (3.25, 0), (end, 0))
    pelvis = np.stack([.30 * twist, .35 * np.maximum(bend, 0) - .05 * joy, .025 * w], 1); chest = np.stack([twist, bend, -.045 * np.interp(t - .08, t, w) + .02 * joy], 1); yaw = one(t, (0, 0), (.2, .02), (.95, -.15), (1.25, -.12), (1.78, .14), (2.02, .12), (2.36, -.11), (3.04, .01), (3.38, 0), (end, 0)); down = one(t, (0, 0), (.18, -.05), (.52, .14), (.92, -.20), (1.23, -.17), (1.64, -.06), (1.86, -.16), (2.10, -.05), (2.43, -.05), (2.89, .06), (3.17, 0), (end, 0), even=.06)
    lean = one(t, (0, 0), (.6, 0), (1.05, .09), (1.68, -.09), (2.05, -.06), (2.40, .08), (2.89, .06), (3.29, 0), (end, 0)); go = np.stack([.050 * w, 0 * t, -.10 * np.maximum(bend, 0) + .8 * dip], 1); go[:, 1] = risen(b, go, pelvis, feet, dip); arms = {s: dict(lift=(.20 if s == "Right" else .06) * one(t, (0, 0), (.62, 0), (.95 + d, 1), (1.62 + d, .78), (1.86 + d, .95), (2.10 + d, .72), (2.34, .75), (2.92, 0), (end, 0), even=.05)) for s, d in (("Right", 0), ("Left", .05))}
    p = Pose(t, go, pelvis, chest, np.stack([yaw, down, lean], 1), feet, arms); keys = {}; shape = {}
    for s, d, high in (("Right", 0, 1.0), ("Left", .15, -1.0)):
        x = lambda v, d=d: v + d * float(np.interp(v, (1.6, 2.28), (1, .2))); belly = b.belly(); gather = ([.52, -.84, .06], unit([-.02 + .3 * belly, .66, .74]), [-.85, -.30, .30], (.10, 0))
        over = (unit([.72, .34, .22]), unit([-.02, .99, .12]), [-.80, -.10, .55], (0, 0)); less = (unit([.70, -.50, .26]), unit([.16, .96, .26]), [-.85, -.10, .45], (0, .02)); wide_ = (unit([.80, -.46, .26]), unit([.34, .94, .06]), [-.70, -.10, .65], (0, 0)); by = (unit([.46 + .4 * belly, -.88, -.10]), unit([.10 + .3 * belly, .76, .64]), [-.90, -.15, .30], (.04, .02))  # the fist well over the head, the other one half as high after it; then the other arm, wide, while the first is pulled in to the ribs: yes! No two peaks alike, and the first fist is down before the other one goes
        low = (unit([.50, -.92, .12]), unit([.30, .62, .68]), [-.80, -.20, .45], (.04, .02)); first, second, third = (over, by, (unit([.80, -.12, .20]), unit([.04, .98, .16]), [-.80, -.10, .50], (0, 0))) if high > 0 else (less, wide_, (unit([.74, -.56, .28]), unit([.12, .98, .14]), [-.80, -.10, .55], (0, 0)))
        keys[s] = [(0, HANGS), (x(.12), HANGS), (x(.50), *gather), (x(.60), *gather), (x(.90), *first), (x(1.00 if high > 0 else 1.28), *first), (x(1.36 if high > 0 else 1.58), *low), (x(1.60), *low), *([(x(1.84), *second), (1.90, *second), (2.09, *low)] if high > 0 else [(x(1.74), *second), (x(1.84), *second), (2.13, *low)]), (x(2.34), *third), (x(2.48), [.46 + .5 * belly, -.88, -.02], [.34, .80, .50], [-.80, -.20, .50], (.04, 0)), (x(2.64), [.36 + .5 * belly, -.92, -.04], unit([.26 + .6 * belly, -.02, .96]), [-.80, -.45, .30], (.02, 0)), (x(2.80), [.30 + .5 * belly, -.95, .02], unit([.34 + .6 * belly, -.86, .34]), [-.90, -.20, .20], (.04, 0)), (x(3.05), HANGS), (end, HANGS)]
        shape[s] = track([(c, grip.flat(SHAPES[v] if isinstance(v, str) else v)) for f_ in [fist(b, s)] for c, v in ((0, "loose"), (x(.20), "loose"), (x(.52), f_), (x(2.80), f_), (x(2.98), talk.SOFT), (x(3.25), "loose"), (end, "loose"))], t, .05)
    p = freed(b, by_ways(b, replace(p, shape=shape), keys), ("Left", "Right"), loop=False, wide=(1.2, .1, .1)); clip = laid(b, p)
    return finished(b, clip, face=felt(end, mouthSmile=[(0, 0), (.25, .15), (.60, .45), (.92, 1), (2.62, 1), (3.25, .62), (end, .45)], mouthStretchLeft=(wide := [(0, 0), (.6, 0), (.95, .70), (2.62, .60), (3.1, 0), (end, 0)]), mouthStretchRight=wide, eyeWide=[(0, 0), (.15, 0), (.45, .3), (.95, .45), (2.62, .4), (3.1, 0), (end, 0)], cheekSquint=[(0, 0), (.6, 0), (1.0, .66), (2.52, .66), (3.12, .2), (end, 0)], browInnerUp=[(0, 0), (.22, .6), (.6, .4), (.95, .7), (2.62, .6), (3.21, .3), (end, 0)], browOuterUp=[(0, 0), (.22, .4), (.6, .3), (.95, .9), (2.62, .8), (3.12, .1), (end, 0)], jawOpen=[(0, 0), (.62, 0), (.92, .145), (2.30, .14), (2.71, .06), (end, 0)]), marks={"up": .92, "down": 2.52, "end": end})


# ---- a phone in both hands
def moved(s, g, v, target, gap):
    """The thumb from where it is to so far off a place of the glass, by the least bend that does it: it taps, it does not fly about."""
    v = grip.flat(v).copy(); was = v[12:17].copy(); n = g.turn[:, 1]; thumb, end = s.of("Thumb"), s.of("Thumb3")

    def cost(x):
        v[12:17] = x; p = s.posed(v); d = g.far(p); e = d[end]; w = np.exp(-(e - e.min()) / .002); c = (w / w.sum()) @ p[end] - target; c = c - n * (c @ n)
        return ((e.min() - gap) / .001) ** 2 + 3 * (max(0, -.0002 - float(d[thumb].min())) / .0006) ** 2 + (np.linalg.norm(c) / .005) ** 2 + 5 * ((x - was) ** 2).sum() + 3 * (np.linalg.norm(x[:3]) - 1.1) ** 2 + 20 * (np.maximum(0, -.25 - x[3:]) ** 2 + np.maximum(0, x[3:] - 1.0) ** 2).sum()
    v[12:17] = minimize(cost, was, method="Nelder-Mead", options={"maxiter": 260, "xatol": 1e-3, "fatol": 1e-3, "initial_simplex": was + np.vstack([np.zeros(5), .12 * np.eye(5)])}).x; return v


def round_edge(s, g):
    """The shape of a grip with the fingers round the edge of a phone, their ends on the rim of its glass: straight past it they only lean there, and stand out before it like the teeth of a comb."""
    v = grip.flat(g.shape).copy()
    for k, name in enumerate(grip.FINGERS):
        on, last, best = s.of(name), s.of(name + "3"), None; first = v[3 * k]
        for root in np.arange(-.15, .76, .10):
            for middle in np.arange(.30, 1.51, .10):
                for end in (.5 * middle, .75 * middle):
                    w = v.copy(); w[3 * k:3 * k + 3] = root, middle, end; p = s.posed(w); far = g.far(p); tip = (p[last] - g.at) @ g.turn
                    cost = (min(0.0, float(far[on].min()) - .0002) / .0006) ** 2 + (max(0.0, float(far[last].min()) - .001) / .004) ** 2 + (max(0.0, float(np.median(tip[:, 1])) - .012) / .006) ** 2 + .5 * (root - first) ** 2 + .3 * (middle - .8) ** 2
                    if best is None or cost < best[0]:
                        best = cost, w
        v = best[1]
    return v


def typing(b, slant):
    """A phone in the palm and the bent fingers of the right hand, the thumb free to type: `rests` lies on the glass, `taps` are places on it, each as (over it, on it)."""
    def make():
        g = phone_grip(b, slant); s, _, face, up, aside = g.ways; g = grip.Grip(round_edge(s, g), g.at, g.turn, g.far, dict(g.told)); g.rests = g.shape; g.taps = []
        for x, z in ((-.004, -.022), (-.031, -.027), (-.016, .008)):
            spot = face + aside * x + up * z; tries = [moved(s, g, g.shape, spot, .0002)]; n = g.turn[:, 1]; end = s.of("Thumb3")
            for _ in range(3):
                tries.append(moved(s, g, tries[-1], spot, .0002))

            def misses(v):  # off the glass, or beside the letter
                p = s.posed(v)[end]; off = p.mean(0) - spot; return (float(g.far(s.posed(v))[end].min()) / .001) ** 2 + (np.linalg.norm(off - n * (off @ n)) / .008) ** 2
            down = min(tries, key=misses)
            g.taps.append((moved(s, g, down, face + aside * x + up * z, .008), down))
        g.told["taps"] = [[round(1000 * float(g.far(s.posed(v))[s.of("Thumb")].min()), 1) for v in x] for x in g.taps]; end = s.of("Thumb3"); spots = [(lambda p: p[end][np.argmin(g.far(p)[end])] @ g.turn)(s.posed(down)) for _, down in g.taps]; g.told["apart"] = round(1000 * float(np.ptp(spots, axis=0)[[0, 2]].max()), 1); return g
    return kept(b, ("typing", slant), make)


TYPED = ((.30, 6), (2.05, 4), (4.65, 6))  # bursts: when they begin, and how many letters
PACE = .26


def texting(b):
    """Types on a phone with the thumb of the hand that has it: the phone lies in the palm and the fingers, low before the chest, the elbow at the flank and the wrist straight, head and eyes down on it, the thumb in bursts; the other arm hangs; the weight goes over, once the eyes go up, as one who thinks what to say, and back. Goes round."""
    end = 6.6; t = clock(end); w = one(t, (0, .25), (1.2, .30), (2.6, .25), (4.0, -.60), (5.2, -.55), (6.3, .2), (end, .25), even=.16); w += (.25 - w[0]) * soft(1 - t / .4) + (.25 - w[-1]) * soft(1 - (end - t) / .4); up = one(t, (0, 0), (3.10, 0), (3.50, 1), (4.05, .95), (4.45, 0), (end, 0), even=.07); air = breath(t, 3.3); q = waves(t, 31, 4, True)
    bend = .06 + .02 * one(t, (0, 0), (1.4, 1), (2.8, 0), (3.6, -1.6), (4.6, 0), (5.5, 1), (end, 0)); base = trunk(b, t, w, np.zeros((len(t), 3)), bend, .05 + .02 * q[:, 0], 33); own = laid(b, base); chest, P2 = turned(b, own, "Spine2"), own["all"][0][:, b.of["Spine2"]]; S = b.at("RightArm"); reach = b.reach

    def way(x, y, z, back):
        """The phone goes with the chest, a little less than it."""
        at = np.array([S[0] * x, S[1] - y * reach, 0]); at[2] = max(S[2] + z * reach, b.front(at[1]) + .055); lies = shown(at, eyes_of(b) + [0, -.05, .10], 0, back); at = off_body(b, at, lies, PHONE, .045); half = Rotation.from_rotvec(.6 * Rotation.from_matrix(chest).as_rotvec()).as_matrix(); place = P2 + np.einsum("tij,j->ti", half, at - b.at("Spine2")) + np.stack([.003 * q[:, 1], .003 * air + .004 * q[:, 2], .003 * q[:, 3]], 1); return place, half @ about([1.0, 0, 0], .03 * q[:, 1] + .10 * up) @ lies
    slants = sorted((.8, 1.0, 1.2, .6), key=lambda x: round(max(0, typing(b, x).told["poke"] - .4) + .3 * max(0, 12 - typing(b, x).told["apart"])))[:3]  # not in the hand, and room for the thumb to go from letter to letter
    few = [0, len(t) // 2]; ways = [((x, y, z, back, slant), 5 * (y - .42) ** 2 + 1.5 * (back + .25) ** 2 + 1.5 * (z - .72) ** 2 + .8 * (x - .55) ** 2) for x in (.45, .70, 1.0) for y in (.28, .36, .44, .52) for z in (.62, .72, .82) for back in (-.45, -.25, -.05) for slant in slants]

    def put(what):
        return {"Right": tuple(x[few] for x in holding(b, typing(b, what[4]), *way(*what[:4])))}
    best = chosen(b, base, few, ways, put, CLOSE, LOW); g = typing(b, best[0][4])
    place, lies = way(*best[0][:4]); yaw, down = gaze(b, base, place, .56); base.head[:, 0] += yaw * (1 - up) + .32 * up; base.head[:, 1] += down * (1 - up) - .06 * up; base.head[:, 2] += .05 * one(t, (0, .4), (1.8, 1), (3.4, -.6), (4.6, -.9), (6.2, .4), (end, .4)); tapped = []
    for now, many in TYPED:
        for i in range(many):
            tapped.append((now, g.taps[(2 * i + i // 3) % 3])); now += PACE * (1 + .22 * np.sin(2.7 * i))
    x, F = holding(b, g, place, lies); p = given(base, "Right", x, F, spread(best[1], LOW, CLOSE)); keys = [(0, g.taps[0][0])]
    for a, (off, on) in tapped:
        keys += [(a - .09, off), (a - .012, on), (a + .035, on), (a + .11, off)]
    clean = []; [clean.append(x) for x in keys if not clean or x[0] > clean[-1][0] + .008]; loose = np.repeat(grip.flat(SHAPES["loose"])[None], len(t), 0); shape = {"Right": track([*clean, (3.05, g.rests), (4.45, g.rests), (end - .20, g.taps[0][0]), (end, g.taps[0][0])] if clean[-1][0] < 3 else sorted([*clean, (3.25, g.rests), (4.40, g.rests), (end - .15, g.taps[0][0]), (end, g.taps[0][0])], key=lambda x: x[0]), t, .014), "Left": loose}
    p = freed(b, replace(p, shape=shape), ("Right",), wide=CLOSE); clip = finished(b, laid(b, p), loop=True, shape=shape); at, W = held_at(b, clip, "Right", g)
    clip.update(props={"phone": {"pieces": phone(), "track": things.rows(at, W), "flat": PHONE, "held": [[0, end, "right"]]}}, grips={"Right": g}, tapped={"Right": [a for a, _ in tapped]}, met={"way": best, "off its way": round(1000 * float(np.linalg.norm(at - place, axis=1).max()), 1)}, marks={"up": 3.5, "last tap": round(tapped[-1][0], 2)})
    clip["face"] = felt(end, mouthSmile=[(0, 0), (1.0, .1), (2.2, .45), (3.0, .3), (3.5, .1), (4.8, .2), (5.8, .4), (end, 0)], browInnerUp=[(0, 0), (3.1, 0), (3.5, .45), (4.1, .3), (4.5, 0), (end, 0)]); return clip


# ---- sheets of paper
SHEET = (.205, .0016, .265)  # thicker than paper is: thinner ones are lost at their edge
STACK = (.205, .0050, .265)
PLY = .0017  # from one to the next


def written(seed):
    """A sheet with something on it: a line on top, lines of words, a small table or a stamp."""
    r = np.random.default_rng(seed); w, _, h = SHEET; ink, dark = "#8b8f98", ("#2f5d8a", "#a8462f", "#3c7a57")[seed % 3]; y = .0009; out = [*(things.box((w, .0015, h / 10), (0, 0, h * (i - 4.5) / 10), "#fbfaf6") for i in range(10)), things.box((.070, .0002, .008), (-.030, y, -.092), dark)]
    for i in range(9):
        long = r.uniform(.09, .135) if i % 4 != 3 else r.uniform(.04, .07); out.append(things.box((long, .0002, .0032), (long / 2 - .068, y, -.072 + .0125 * i), ink))
    return limp(out + [things.box((.050, .0002, .032), (.038, y, .078), dark) if seed % 2 else things.box((.125, .0002, .026), (0, y, .076), "#d5dbe4")])


def limp(pieces):
    """What is of paper, and no board: above the hands that hold it low the sheet leans back more and more, and what is on it with it."""
    for q in pieces:
        p = np.asarray(q["points"], float); p[:, 1] -= LIMP * np.clip((-p[:, 2] - .01) / (SHEET[2] / 2), 0, 1) ** 2; q["points"] = np.round(p, 5).tolist()
    return pieces


LIMP = .022  # how far (m) the upper edge of a sheet hangs back
ROLLS = ((0, -.12), (.12, -.24), (.24, -.12))


FANNED = .15  # how far the fingers behind a sheet lie together: side by side they were a fist on it


def by_edge(b, size, spot, way, side):
    """A sheet well in the hand by its edge: the thumb on its face, the fingers side by side flat on its back, not one of them through it. (`toon_outing.edge_grip`, whose last fingers stay in it when they are to reach far.)"""
    def make():
        g = edge_grip(b, size, spot, way, side); s = grip.skin(b, side); go = unit([way[0], 0, way[1]]); on = np.array([spot[0], 0, spot[1]]); e, held, first, best = g.turn @ go, g.at + g.turn @ on, grip.flat(g.shape).copy(), (9e9, None); first[17] = FANNED
        for roll, pitch in ROLLS:  # over the fingers, and along them
            turn = Rotation.from_rotvec(s.sign * roll * e).as_matrix() @ Rotation.from_rotvec(pitch * unit(np.cross(e, g.turn[:, 1]))).as_matrix() @ g.turn; at = held - turn @ on; far = grip.leaf(s, size, at, turn); v = first.copy(); whole = 0
            for k, name in enumerate(grip.FINGERS):
                on_, least = s.of(name), 9e9; was = v[3 * k:3 * k + 3].copy() if k == 0 else v[3 * k - 3:3 * k] + [.05, 0, 0]
                for a in np.arange(-.40, 1.01, .05):
                    for c in np.arange(.10, .80, .10):
                        v[3 * k:3 * k + 3] = a, c, .5 * c; p = s.posed(v); d = far(p)[on_]; y = (p[on_] - at) @ turn[:, 1]; low = float(d.min()); cost = (min(0, low) / .0003) ** 2 + (max(0, low - .0008) / .002) ** 2 + (max(0, float(np.median(y)) + .001) / .002) ** 2 + 1.2 * (c - .30) ** 2 + 2.5 * (a - was[0]) ** 2 + 1.0 * (c - was[1]) ** 2
                        if cost < least:
                            least, good = cost, (a, c, .5 * c)
                v[3 * k:3 * k + 3] = good; whole += least
            if whole < best[0]:
                best = whole, (v, at, turn, far)
        v, at, turn, far = best[1]; v = grip.oppose(s, v, far, at + turn @ (on + go * .004) + turn[:, 1] * size[1] / 2, (.35, .75, .8, .1, .3), keep=.010); return grip.Grip(v, at, turn, far, grip.judged(s, v, far))
    return kept(b, ("by its edge", size, spot, way, side), make)


def sort_papers(b):
    """Goes through three sheets: held in the left hand before the belly, the right one draws the first off to its side, takes it round behind the others and pushes it home, looks at the next, and again; eyes and head go along, the weight goes over once. Goes round: after three the first is on top again."""
    each, end = 2.2, 6.6; t = clock(end); w_, _, h = np.array(SHEET) / 2; held = lambda s, how: by_edge(b, SHEET if s == "Right" else STACK, (-SIDES[s] * (w_ - how[1]), h - how[2]), (SIDES[s] * how[0], -np.sqrt(1 - how[0] ** 2)), s)
    turn_ = one(t, (0, 0), *[(each * j + a, v) for j in range(3) for a, v in ((.35, 0), (.80, 1), (1.15, .9), (1.65, 0))], (end, 0), even=.09); w = one(t, (0, .5), (1.6, .55), (3.2, -.55), (4.9, -.5), (6.3, .48), (end, .5), even=.16); q = waves(t, 41, 4, True); air = breath(t, 3.3)
    base = trunk(b, t, w, np.zeros((len(t), 3)), .075 + .012 * q[:, 0], -.07 * turn_, 43); own = laid(b, base); chest, P2 = turned(b, own, "Spine2"), own["all"][0][:, b.of["Spine2"]]; half = Rotation.from_rotvec(.6 * Rotation.from_matrix(chest).as_rotvec()).as_matrix(); S = (b.at("RightArm") + b.at("LeftArm")) / 2

    def stack(y, z, back, x):
        at = np.array([x, S[1] - y * b.reach, 0]); at[2] = max(S[2] + z * b.reach, b.front(at[1]) + .07); lies = shown(at, eyes_of(b) + [0, -.05, .05], 0, back); at = off_body(b, at, lies, STACK, .045); return P2 + np.einsum("tij,j->ti", half, at - b.at("Spine2")) + np.stack([.003 * q[:, 1] + .008 * turn_, .003 * air + .006 * turn_, .003 * q[:, 3]], 1), half @ about(UP, .05 * turn_) @ about([1.0, 0, 0], .02 * q[:, 2]) @ lies
    # the way of a sheet, seen from the pile: aside, out of the paper, along it; its turns: about the way out, and about the long side
    off = np.zeros((len(t), 3)); spin = np.zeros((len(t), 2)); hand = np.zeros((len(t), 3)); reach = w_ * 2 + .012; keys = [(0, (0, 0, 0, 0, 0)), (.30, (0, 0, 0, 0, 0)), (.46, (.030, .008, -.002, -.02, .03)), (.72, (reach * .92, .016, -.012, -.12, .16)), (.88, (reach * 1.05, -.012, -.010, -.14, .10)), (1.04, (reach * .90, -.026, -.004, -.10, -.02)), (1.34, (.050, -.016, 0, -.02, -.03)), (1.50, (.028, -.014, 0, 0, 0))]
    move = [*keys, (1.57, (.036, -.010, 0, 0, 0)), (1.63, (.036, .004, 0, 0, 0)), (1.72, (.006, .002, 0, 0, 0)), (1.80, (0, 0, 0, 0, 0)), (each, (0, 0, 0, 0, 0))]; sheet = [*keys, (1.60, (.022, -.010, 0, 0, 0)), (1.84, (.010, -.008, 0, 0, 0)), (1.94, (0, -2.8 * PLY, 0, 0, 0)), (each, (0, -2.8 * PLY, 0, 0, 0))]
    u = t % each; u[-1] = each; hand5, sheet5 = (talk.run(k, clock(each), 0, .035) for k in (move, sheet)); i = np.round(u * FPS).astype(int); hand5, sheet5 = hand5[i], sheet5[i]; hand5[-1] = hand5[0]

    def goes(place, lies, x):
        return place + np.einsum("tij,tj->ti", lies, x[:, :3]), lies @ about(UP, x[:, 3]) @ about(FRONT, -x[:, 4])
    few = [0, int(.88 * FPS), int(1.2 * FPS)]; hows = ((.65, .045, .100), (.88, .045, .100), (.97, .045, .090))
    # a sheet that lies flatter than half way is a line to who stands before it: only where nothing else goes
    ways = [((y, z, back, x, inwards), 6 * (y - .38) ** 2 + 2.5 * (back + .75) ** 2 + 12 * max(0, back + .5) + 1.0 * (z - .62) ** 2 + 20 * x * x) for y in (.22, .28, .36, .44, .54) for z in (.62, .74, .86, .98) for back in (-.8, -.65, -.5, -.3) for x in (.0, .04, .08) for inwards in hows]

    def put(what):
        place, lies = stack(*what[:4]); A, L = goes(place, lies, hand5); return {"Left": tuple(x[few] for x in holding(b, held("Left", what[4]), place, lies)), "Right": tuple(x[few] for x in holding(b, held("Right", what[4]), A, L))}
    best = chosen(b, base, few, ways, put); gl, gr = (held(s, best[0][4]) for s in ("Left", "Right"))
    place, lies = stack(*best[0][:4]); yaw, down = gaze(b, base, place + np.einsum("tij,tj->ti", lies, np.stack([.75 * hand5[:, 0], 0 * t, .035 * np.cos(2 * np.pi * u / each)], 1)), .72); base.head[:, 0] += yaw; base.head[:, 1] += down; base.head[:, 2] += .05 * one(t, (0, .3), (2.0, -.8), (3.6, .6), (5.4, 1), (end, .3)); A, L = goes(place, lies, hand5); p = given(given(base, "Left", *holding(b, gl, place, lies), spread(best[1])), "Right", *holding(b, gr, A, L), spread(best[1]))
    wide = gr.shape.copy(); wide[12:15] += [.18, 0, .40]; wide[15:17] *= .5; wide[:12] *= .85; slack = gl.shape.copy(); slack[[0, 3, 6, 9]] -= .13; put = lambda many, a: np.array(track([(0, many[0]), *[(each * j + x, v) for j in range(3) for x, v in zip(a, many)], (end, many[-1])], t, .03)); shape = {"Right": put((gr.shape, gr.shape, wide, wide, gr.shape), (.02, 1.46, 1.60, 1.84, 2.02)), "Left": put((gl.shape, gl.shape, slack, slack, gl.shape), (.02, .90, 1.10, 1.80, 2.02))}
    p = freed(b, replace(p, shape=shape), ("Left", "Right")); clip = finished(b, laid(b, p), loop=True, shape=shape); at, W = held_at(b, clip, "Left", gl); r, G = held_at(b, clip, "Right", gr); props = {}
    for j in range(3):  # on top for its turn, then the last, then the middle one
        turn = np.minimum((t / each).astype(int), 2); rank = (j - turn) % 3; mine = rank == 0; x = np.where(mine[:, None], sheet5, 0); near = soft((u - .3) / 1.2)[:, None]; x[:, 1] += np.where(mine, PLY * (1 - near[:, 0]) + 1.8 * PLY * near[:, 0], np.where(rank == 1, PLY * near[:, 0], -PLY + PLY * near[:, 0])); q_, Q = goes(at, W, x); hold = mine & (u < 1.5); q_[hold], Q[hold] = r[hold] + G[hold] @ [0, PLY, 0], G[hold]; props[f"sheet {j + 1}"] = {"pieces": written(j + 1), "track": things.rows(q_, Q), "flat": SHEET, "held": [[each * j, each * j + 1.5, "both"]]}
    clip.update(props=props, grips={"Left": gl, "Right": gr}, met={"way": best, "hand off its way": round(1000 * float(np.linalg.norm(r - A, axis=1).max()), 1), "left": round(1000 * float(np.linalg.norm(at - place, axis=1).max()), 1)}, marks={"take": [.3 + each * j for j in range(3)], "behind": [1.04 + each * j for j in range(3)], "home": [1.94 + each * j for j in range(3)]}, pile=(at, W)); return clip


# ---- seated
class OwnChair:
    """A chair as high as the legs of this body ask for, no higher than any other, and sat on all the way back: the soles on the floor, the thighs on the seat to near the knees, the pelvis rolled back. `toon_walk` has one height for all, and who has short legs perches on its edge. While this is open its functions work with this chair; what it takes long to find is kept in `b.own_chair`. (Here no hand stays on the hem of a shirt at the hips: rather leans the trunk ahead a little, and it lies on the thigh.)"""
    KEEPS = ("laps", "sits", "sit_lean", "all_two", "lap_found")

    def __init__(self, b):
        self.b = b

    def __enter__(self):
        b = self.b; self.was = walk.SEAT, walk.PERCH, walk.LEANS, walk.HOVERS; self.had = {k: b.__dict__.pop(k) for k in self.KEEPS if k in b.__dict__}; b.own_chair = getattr(b, "own_chair", {}); knee = b.at("LeftLeg"); near = b.points[np.isin(b.strong, ("LeftUpLeg", "LeftLeg")) & (abs(b.points[:, 1] - knee[1] - .05) < .03)]
        walk.SEAT = float(min(self.was[0], knee[1] + min(0.0, near[:, 2].min() - knee[2]) + .012)); walk.PERCH = .26; walk.LEANS = (-.04, .03, .10, .15, .24); walk.HOVERS = 6000; b.__dict__.update({k: v for k, v in b.own_chair.items() if k in self.KEEPS})
        if "laps" not in b.own_chair:
            walk.lean_of(b); straightened(b); b.own_chair.update({k: getattr(b, k) for k in self.KEEPS[:3]}, high=walk.SEAT)
        return self

    def __exit__(self, *_):
        walk.SEAT, walk.PERCH, walk.LEANS, walk.HOVERS = self.was; [self.b.__dict__.pop(k, None) for k in self.KEEPS]; self.b.__dict__.update(self.had)


THUMB_GOES = 1.0   # radians a thumb turns at its root to lie beside the fingers; beyond half as much again it is out of joint


def thumb_turned(b, side, v):
    """How far (radians) the thumb of a shape is turned at its root from where it is in the body."""
    return float(Rotation.from_matrix(grip.digits(b, side, v)[side + "HandThumb1"][0]).magnitude())


def out_of_joint(b, side, v):
    """How little a thumb is liked that is turned farther than one goes: nothing up to there."""
    return (max(0.0, thumb_turned(b, side, v) - THUMB_GOES) / .12) ** 2


def straightened(b):
    """The hands on the thighs, laid flat: the fingers side by side, none of them hooked over an edge, the thumbs beside them, nearly straight, on the cloth and off the belly; they do not make a ring with the first finger."""
    t = np.arange(2) / FPS; go, front, tip = b.sits; lean = b.sit_lean; c = laid(b, Pose(t, np.repeat(go[None], 2, 0), np.array([[0, tip, 0]] * 2), np.array([[0, lean, 0]] * 2), np.zeros((2, 3)), stood(b, t), {})); P, W = c["all"]
    for side in SIDES:
        lap = walk.Lap(b, c, side); T = W[0, b.of[side + "UpLeg"]]; at, F, told = b.laps[side]; at, F = P[0, b.of[side + "UpLeg"]] + T @ at, T @ F; s = grip.skin(b, side); v = grip.flat(told[3]).copy()
        for g, name in enumerate(grip.FINGERS):
            on, best = s.of(name), 9e9
            for a, c_ in ((a, c_) for a in np.arange(-.30, .66, .06) for c_ in np.arange(.05, .66, .08)):
                v[3 * g:3 * g + 3] = a, c_, .45 * c_; d = lap.far(s.posed(v)[on][::2] @ F.T + at); cost = 5 * (a - .10) ** 2 + 4 * (c_ - .16) ** 2 + (min(0, float(d.min()) + .001) / .0008) ** 2 + min(3, max(0, float(np.percentile(d, 10)) - .001) / .008) ** 2
                if cost < best:
                    best, good = cost, (a, c_, .45 * c_)
            v[3 * g:3 * g + 3] = good
        index = s.posed(v)[s.of("Index1") | s.of("Index2") | s.of("Index3")]; root, end, all_ = s.of("Thumb1"), s.of("Thumb3"), s.of("Thumb"); f = unit(index[np.argsort(index[:, 0])[-20:]].mean(0) - index[np.argsort(index[:, 0])[:20]].mean(0)); out = unit(np.array([0, 0, s.sign]) - f * f[2] * s.sign); want = unit(f * np.cos(.62) + out * np.sin(.62)); tree = cKDTree(index)

        def cost(x):
            v[12:17] = x; p = s.posed(v); d = lap.far(p[all_] @ F.T + at); e = lap.far(p[end] @ F.T + at); way = unit(p[end].mean(0) - p[root].mean(0)); gap = float(tree.query(p[end])[0].min()); return (lap.under(p[all_] @ F.T + at - [0, 0, .012]) / .003) ** 2 + (max(0, float(e.min()) - .001) / .004) ** 2 + (min(0, float(d.min()) + .001) / .0008) ** 2 + 14 * (1 - way @ want) + 2 * ((x[3:] - .10) ** 2).sum() + 6 * (np.maximum(0, -.10 - x[3:]) + np.maximum(0, x[3:] - .45)).sum() + (max(0, .010 - gap) / .004) ** 2 + 2 * (np.linalg.norm(x[:3]) - 1) ** 2 + out_of_joint(b, side, v)   # (asked only to touch the cloth, one found the way down to it from above, turned over at its root, and stood in the trousers like a peg)
        best = min((minimize(cost, x0, method="Nelder-Mead", options={"maxiter": 420, "xatol": 1e-3, "fatol": 1e-3, "initial_simplex": np.array(x0) + np.vstack([np.zeros(5), .15 * np.eye(5)])}) for x0 in (v[12:17].copy(), (.30, .8, .15, .1, .1), (.6, .7, .2, .1, .1), (.1, .9, .5, .1, .1), (.05, 1.0, .0, .1, .1), (-.1, 1.0, -.3, .1, .1))), key=lambda r: r.fun); v[12:17] = best.x; told = list(told); told[3] = v.copy(); b.laps[side] = (b.laps[side][0], b.laps[side][1], tuple(told))


def seated_on(call):
    def on_own(b):
        with OwnChair(b):
            return call(b)
    on_own.__doc__ = call.__doc__; on_own.__name__ = call.__name__; return on_own


def off_back(b, clip, front):
    """How far (metres) a trunk is into the back of the chair, picture by picture."""
    w = b.worn; rows = np.flatnonzero(np.isin(w.strong, ("Hips", "Spine", "Spine1", "Spine2"))); P, W = clip["all"]; back = front - walk.CHAIR[1] + .025; out = []
    for i in range(0, len(P), 3):
        q = w.posed(P, W, i, rows); q = q[(abs(q[:, 0]) < walk.CHAIR[0] / 2) & (q[:, 1] > walk.SEAT + .25) & (q[:, 1] < walk.SEAT + .41)]; out.append(back - float(q[:, 2].min()) if len(q) else -1.0)
    return np.array(out)


def on_seat(b, t, look, over, bend, twist, seed):
    """Who sits with the hands on the thighs, the weight going a little from side to side (`over`): the pose, the clip without hands, and what is under them."""
    look, over, bend, twist = (round_(v) for v in (look, over, bend, twist))
    go, front, tip = walk.seated(b); n = len(t); air = breath(t, 4.0); q = waves(t, seed, 6, True); pelvis = np.stack([.12 * twist + .015 * over, tip + .008 * q[:, 0], .020 * over], 1); chest = np.stack([twist + .005 * q[:, 2], walk.lean_of(b) + bend - .042 * air, -.032 * np.interp(t - .2, t, over)], 1); head = look + np.stack([.008 * q[:, 3], .008 * q[:, 4], .010 * q[:, 5]], 1)
    p = Pose(t, np.repeat(go[None], n, 0) + np.stack([.011 * over, 0 * t, 0 * t], 1), pelvis, chest, head, stood(b, t), {s: dict(lift=.060 * air) for s in SIDES})
    for _ in range(3):
        c = laid(b, p); front = min(front, front - float(off_back(b, c, front).max()) - .004); gap = walk.under(b, c, front); hips = p.hips.copy(); hips[:, 1] -= (gap + walk.PRESSED) * (gap < .5); p = replace(p, hips=hips)
    return p, laid(b, p), front


def at_rest(b, p, c, sides=("Left", "Right")):
    """The hands of `sides` on the thighs, the elbows bowed out as little as keeps them off the trunk all the time."""
    on = {s: np.ones(len(p.t)) for s in SIDES}; best = {s: (9e9, None) for s in sides}
    for bow in (.03, .06, .10, .14, .18):
        q = walk.on_thighs(b, p, c, on, dict.fromkeys(SIDES, bow))
        for wide in ((0, 0, 0), (.6, .2, .2), (1.2, .4, 0)):
            z = replace(q, arms={s: {**q.arms[s], "pole": unit(unit(q.arms[s]["pole"]) + np.array(wide))} for s in SIDES}); d = deep_arms(b, laid(b, z), step=6)
            for s in sides:
                cost = max(.003, float(d[s].max())) + .05 * bow + .002 * sum(wide)
                if cost < best[s][0]:
                    best[s] = cost, z.arms[s]
    return replace(p, arms={**p.arms, **{s: best[s][1] for s in sides}}, shape={**(p.shape or {}), **{s: q.shape[s] for s in sides}})


@seated_on
def sit_look(b):
    """Sits and looks about: calmly to the left, stays there, to the right, stays, and ahead again; the eyes and the head first, the chest after them by half of it (by less where there is a belly: the shirt went with it over the wrist), the hands on the thighs. Goes round."""
    end = 7.6; t = clock(end); side = lambda d, much: much * one(t, (0, 0), (.5 + d, 0), (1.45 + d, 1), (2.6 + d, .94), (4.05 + d, -1), (5.3 + d, -.95), (6.5 + d, 0), (end, 0), even=.10); yaw, chest = side(0, .80), side(.12, .40 - b.belly()); down = one(t, (0, .02), (.8, .05), (1.5, -.02), (2.6, .02), (3.3, .07), (4.1, -.03), (5.3, .02), (5.9, .06), (6.9, .02), (end, .02)); look = np.stack([yaw, down, -.07 * yaw], 1)
    p, c, front = on_seat(b, t, look, one(t, (0, 0), (.6, 0), (1.7, .8), (2.7, .7), (4.3, -.8), (5.4, -.7), (6.9, 0), (end, 0), even=.16), .015 * np.abs(yaw), chest, 51); p = at_rest(b, p, c); clip = laid(b, p)
    clip = finished(b, clip, loop=True, sit=np.ones(len(t)), front=front, shape=p.shape, marks={"left": 1.9, "right": 4.6}, props={"seat": walk.chair(front)}, face=felt(end, mouthSmile=[(0, 0), (1.5, .1), (2.3, .3), (3.4, .1), (4.8, .25), (6.2, .05), (end, 0)])); clip["resting"] = {s: b.laps[s][:2] for s in SIDES}; return clip


def grip_of(b, slant):
    """A glass well in the hand: against the ball of the palm, the fingers all the way round one side, the thumb round the other, the hand on its lower half, so that it stays below the nose. (`toon_grip.cup` has it at the roots of the fingers.)"""
    def make():
        s = grip.skin(b, "Right"); far0 = grip.cone(*CUP); v = grip.flat(((0, 0, 0),) * 4 + ((.6, .55, .6), (.0, .1), .75)); turn = grip.axes(y=[np.sin(slant), 0, s.sign * np.cos(slant)], z=[1.0, 0, 0]); w = .5 * (CUP[0] + CUP[1]); rows = s.of("") | s.of("Index1") | s.of("Middle1") | s.of("Ring1") | s.of("Pinky1")
        at = grip.seat(s, v, far0, turn, np.array([b.knuckle * .62, 0, s.sign * .012]), [.35, 1, 0], rows); far = grip.placed(far0, at, turn); v = grip.close(s, v, far, start=-.1); v = grip.oppose(s, v, far, at + unit([-.30, 1, 0]) * w - [0, 0, s.sign * .006], (.45, .35, .60, .1, .3), keep=.010); return grip.Grip(v, at, turn, far, grip.judged(s, v, far))
    return kept(b, ("a drink", slant), make)


SIPS, PARTED = LOWER + [0, -.011, -.012], .40   # the lower lip of somebody whose jaw is so far open (it goes back as it goes down): there the rim lies; on a shut mouth it came to the upper lip and under the nose


def off_nose(b, g, place, turn, head, at):
    """How little the fingers of a grip are liked beside the face of who drinks: none at the nose or on the upper lip. `place`, `turn`: the glass; `head`, `at`: how the head is turned and where it is, picture by picture."""
    s = grip.skin(b, "Right"); tips = (s.posed(g.shape)[s.strong > 0][::3] - g.at) @ g.turn; face = b.points[(b.strong == "Head") & (b.part == "skin") & (b.points[:, 1] > b.mouth[1]) & (b.points[:, 1] < b.mouth[1] + .09) & (b.points[:, 2] > b.mouth[2] - .03)] - b.at("Head")
    near = min(float(cKDTree(face).query((tips @ G.T + p - o) @ R)[0].min()) for p, G, R, o in zip(place, turn, head, at)); return (max(0.0, .014 - near) / .004) ** 2


@seated_on
def sit_drink(b):
    """Sits with a glass in the hand, low over the thigh: looks at it, lifts it, the rim to the lower lip, two swallows, the head going back with it so that the nose stays free, lowers it, enjoys it, and has it over the thigh again; the other hand rests. Goes round."""
    end = 7.0; t = clock(end); low, wide, high = CUP; held = lambda slant: grip_of(b, slant); T = {"go": .55, "lips": 1.75, "off": 3.60, "back": 4.95}; tipped = one(t, (0, 0), (1.10, .02), (1.75, .36), (2.00, .52), (2.35, .66), (2.62, .60), (3.05, .74), (3.35, .72), (3.62, .40), (3.95, .08), (4.4, 0), (end, 0), even=.05)
    back = one(t, (0, .10), (.30, .30), (.75, .26), (1.35, .10), (1.75, .05), (2.05, -.05), (2.40, -.23), (2.62, -.20), (3.05, -.34), (3.36, -.32), (3.75, .05), (4.05, .02), (4.35, .10), (4.75, .30), (5.05, .24), (5.6, .02), (6.4, .02), (end, .10), even=.06); yaw = one(t, (0, -.10), (.4, -.14), (.9, -.10), (1.6, 0), (3.6, 0), (4.0, .10), (4.4, -.02), (4.8, -.16), (5.2, -.10), (5.8, .28), (6.4, .24), (end, -.10)); look = np.stack([yaw, back, 0 * t], 1)
    p, c, front = on_seat(b, t, look, .5 * one(t, (0, 0), (1.5, .6), (3.4, .5), (5.6, -.8), (end, 0), even=.16), one(t, (0, 0), (.5, .03), (1.7, .02), (3.1, -.05), (3.7, 0), (4.8, .03), (5.4, 0), (end, 0)), one(t, (0, 0), (1.5, .05), (3.5, .05), (4.9, -.02), (5.8, .06), (end, 0)), 53); whole = at_rest(b, p, c, ("Left",)); P = c["all"][0]; R = turned(b, c, "Head"); lips = P[:, b.of["Head"]] + np.einsum("tij,j->ti", R, b.mouth + SIPS - b.at("Head"))
    lap = walk.Lap(b, c, "Right"); d = unit((lap.e - lap.a) * [1, 0, 1]); O = P[:, b.of["RightUpLeg"]]; near = one(t, (0, 0), (T["go"], 0), (T["go"] + .12, .05), (T["lips"] - .06, 1), (T["off"], 1), (T["off"] + .10, .97), (T["back"] - .10, .035), (T["back"], 0), (end, 0), even=.05); at_lips = one(t, (0, 0), (T["lips"] - .55, 0), (T["lips"], 1), (T["off"] - .1, 1), (T["off"] + .35, 0), (end, 0), even=.04)
    tipped = tipped - .13 * (1 - near)  # a forearm that points down leans the glass a little ahead: nothing is spilt, and the wrist stays straight
    chest, S = turned(b, c, "Spine2")[0], P[0, b.of["RightArm"]]; O2 = P[0, b.of["Spine2"]]; rests = []
    for x in (1.05, .85, .65):  # where it is held before and after: low before the shoulder, over the thigh and off the belly
        for y in (.42, .50, .58, .66, .74):
            for z in (.45, .55, .65, .75):
                spot = np.array([S[0] * x, S[1] - y * b.reach, S[2] + z * b.reach]); found = lap.above(spot[0], spot[2], .035); low_by = max(0.0, found[0] + .012 + high / 2 - spot[1]) if found else 0.0; tight = max(0.0, float(b.inside((spot + [[0, h, 0] for h in (-.05, 0, .05)] - O2) @ chest + b.at("Spine2")).max()) + wide + .022); rests.append((spot, 45 * (y - .66) ** 2 + 4 * (z - .52) ** 2 + (low_by / .008) ** 2 + (tight / .008) ** 2))

    def way(spot, round0, round1):
        """The glass from where it is held to the lips and back, turned so far about its own height there and at the lips."""
        stands = np.repeat(rests[spot][0][None], len(t), 0) + (O - O[0]); G = about([1.0, 0, 0], -tipped) @ about(UP, round0 * (1 - near) + round1 * near); up = about([1.0, 0, 0], -tipped); drink = lips + np.array([0, -.010, .016]) * (1 - at_lips[:, None]) + np.array([0, .001, -.0032]) * at_lips[:, None] - np.einsum("tij,j->ti", up, np.array([0, high / 2, -wide]))
        out = stands * (1 - near[:, None]) + drink * near[:, None] + np.stack([-.015 + 0 * t, .02 + 0 * t, .012 + .12 * b.belly() + 0 * t], 1) * (4 * near * (1 - near))[:, None]; return out, G
    few = [int(x * FPS) for x in (0, 1.2, 2.35, 3.05, 4.4)]; sips = few[2:4]; nose = {(r1, slant): off_nose(b, held(slant), *(x[sips] for x in (*way(0, 0, r1), R, P[:, b.of["Head"]]))) for r1 in (-.2, .2, .6, 1.0, 1.4) for slant in (.38, .10)}
    ways = [((n, r0, r1, slant), dislike + .15 * (r1 - r0) ** 2 + nose[r1, slant]) for n, (_, dislike) in enumerate(rests) if dislike < 3 for r0 in (-.6, -.2, .2, .6, 1.0) for r1 in (-.2, .2, .6, 1.0, 1.4) for slant in (.38, .10)]

    def put(what):
        return {"Right": tuple(v[few] for v in holding(b, held(what[3]), *way(*what[:3])))}
    low_, out_ = (.35, -1, -.25), (1, -.7, -.1); best = chosen(b, p, few, ways, put, out_, low_); g = held(best[0][3])
    place, G = way(*best[0][:3]); a, F = holding(b, g, place, G); p = replace(p, arms={**p.arms, "Left": whole.arms["Left"]}, shape={"Left": whole.shape["Left"], "Right": np.repeat(grip.flat(g.shape)[None], len(t), 0)}); p = given(p, "Right", a, F, spread(best[1], low_, out_)); p = freed(b, p, ("Right",), wide=out_); clip = finished(b, laid(b, p), loop=True, sit=np.ones(len(t)), front=front, shape=p.shape, marks=T); at, W = held_at(b, clip, "Right", g); R = turned(b, clip, "Head"); lips = clip["all"][0][:, b.of["Head"]] + np.einsum("tij,j->ti", R, b.mouth + SIPS - b.at("Head"))
    tilt = W[:, :, 1]; toward = lips - at; rim = at + tilt * high / 2 + wide * unit(toward - (toward * tilt).sum(1, keepdims=True) * tilt); i = slice(int(T["lips"] * FPS) + 2, int((T["off"] - .12) * FPS)); clip.update(props={"seat": walk.chair(front), "glass": {"pieces": things.glass(CUP, .62, "#c98a2f"), "track": things.rows(at, W), "held": [[0, end, "right"]]}}, grips={"Right": g}, met={"rim at the lips": round(1000 * float(np.linalg.norm(rim - lips, axis=1)[i].max()), 2), "way": best, "held at": ((rests[best[0][0]][0] - S) / b.reach).round(2).tolist()}, rim=rim, lips=lips)
    clip["face"] = felt(end, mouthPucker=[(0, 0), (1.5, 0), (1.75, .35), (3.5, .35), (3.7, 0), (end, 0)], jawOpen=[(0, 0), (1.35, 0), (1.70, PARTED), (3.5, PARTED), (3.72, 0), (end, 0)], mouthSmile=[(0, 0), (3.8, 0), (4.2, .5), (5.6, .5), (6.6, .1), (end, 0)], eyeBlink=[(0, 0), (1.05, 0), (1.19, .95), (1.35, 0), (2.2, 0), (2.5, .3), (3.2, .3), (3.6, 0), (end, 0)]); return clip


MOODS = {"parleHappy": happy, "parleTexting": texting, "parleSortPapers": sort_papers, "parleSitDrink": sit_drink, "parleSitLook": sit_look}
KEPT = (*walk.KEPT, "face", "marks")


def looked(b, c):
    """What is measured of a movement: how deep the arms are in the body (mm), how far the wrists are bent (shares of how far a wrist goes without looking bent), the hardest pull at hands and head (m/s2), the feet, the seam of what goes round (mm), and what the movement tells itself."""
    P = c["all"][0]; pull = lambda n: round(float(np.linalg.norm(np.diff(P[:, b.of[n]], 2, axis=0), axis=1).max()) * FPS ** 2, 1); out = {"seconds": c["times"][-1], "leg short": round(1000 * max(float(v.max()) for v in c["short"].values()), 1), "pull": {n: pull(n) for n in ("LeftHand", "RightHand", "Head", "Hips")}, "wrist": {s: round(float(np.hypot(*(np.abs(bent(b, c, s)) / [grip.FLEX, grip.ASIDE]).T).max()), 2) for s in SIDES}, "bend": {s: np.degrees(bent(b, c, s)[:: max(1, len(P) // 6)]).round().tolist() for s in SIDES}, "feet": round(1000 * max(float(np.ptp(P[:, b.of[s + "ToeBase"]], axis=0).max()) for s in SIDES), 1), "ends": round(1000 * float(np.linalg.norm(P[0] - P[-1], axis=1).max()), 1)}
    if getattr(b, "worn", None) is not None:
        out["arms"] = {s: round(1000 * float(d.max()), 1) for s, d in deep_arms(b, c).items()}; out["legs"] = round(1000 * float(walk.crossing(b, c, 2).max()), 1)
    if "grips" in c:
        out["grips"] = {s: g.told for s, g in c["grips"].items()}
    return {**out, **{k: c[k] for k in ("met", "speed") if k in c}}


def main(argv):
    out, glb, *names = argv; worn = clear.Worn.read(glb); b = worn.body; b.worn = worn; shop.at_rest(b); clips = {}
    for n in names or MOODS:
        c = MOODS[n](b); told = looked(b, c); c = faces.given(b, c, n); clips[n] = {k: c[k] for k in KEPT if k in c}; print(Path(glb).stem, n, json.dumps(told, default=float), flush=True); Path(out).write_text(json.dumps({"clips": clips}, separators=(",", ":"), default=float))


if __name__ == "__main__":
    main(sys.argv[1:])
