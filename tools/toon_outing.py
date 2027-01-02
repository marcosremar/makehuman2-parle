"""
What one person does out of the house, with things of their own: pays by the phone, talks into it, takes a picture of oneself, eats a pastel, picks fruit into a bag, reads the menu, holds on in the bus, goes through the turnstile, looks both ways at the kerb.

    python tools/toon_outing.py OUT.json BODY.glb [NAME ...]          the movements on this body, each with its measures

Hands, timing and the choice of the way are those of `toon_shop`; what is new is how these things are held. Checked by `tools/toon_day.py`.
"""
import copy
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import toon_grip as grip  # noqa: E402
import toon_shop as shop  # noqa: E402
import toon_things as things  # noqa: E402
import toon_day  # noqa: E402
from toon_day import weighed  # noqa: E402
from toon_moves import FPS, SIDES, UP, about, frame, track, unit, with_hand  # noqa: E402
from toon_house import forearm, lofty  # noqa: E402
from toon_serve import kept, mouth_of, tidy  # noqa: E402
from toon_shop import CARRY, TOP, Piece, along, grown, hand_at, hanging, opened, soft  # noqa: E402
from toon_till import BACK, counter  # noqa: E402

PHONE = grip.PHONE
EASE = np.linspace(0, 1, 17) ** 2 * (3 - 2 * np.linspace(0, 1, 17))
PEACE = ((-.02, .04, .02), (-.02, .04, .02), (1.30, 1.60, .90), (1.35, 1.60, .90), (.10, .75, .65), (.45, .55))
HAIR = .030  # how far loose hair gives way to a phone at the ear
FOLD = 147  # no elbow is asked to bend farther (degrees)


# ---- grips
def alone(s, on):
    """Only these points of a hand: quicker to bend."""
    one = copy.copy(s); one.points, one.normals, one.weights, one.strong = s.points[on], s.normals[on], s.weights[on], s.strong[on]; return one


def bends(s):
    """Every way to bend a finger, the last joint going with the middle one, and the skin of all four in each: (ways, skins)."""
    if not hasattr(s, "bends"):
        ways = [(a, m, .62 * m + e) for a in np.arange(0, .81, .08) for m in np.arange(.06, 1.3, .10) for e in (0, .25)]; v = grip.flat(((0, 0, 0),) * 4 + ((.8, .5, .5), (.1, .2), .55)).copy(); skins = []
        for x in ways:
            v[:12] = np.tile(x, 4); skins.append(s.posed(v))
        s.bends = np.array(ways), np.array(skins)
    return s.bends


def slab_grip(b, size, slant, side="Right", thumb=(-.018, -.005), low=.012):
    """A flat thing as one has it to read: its back on the fingers, its long edge at the ball of the thumb, the ends of the fingers bent up round the other edge, the thumb over its face. `slant`: how far it stands across the fingers (radians), `thumb`: where that one lies, from there (aside, up), `low`: how far below its middle the fingers have it."""
    def make():
        s = grip.skin(b, side); k = s.sign; best = None; w, t, h = np.array(size) / 2; ball = s.of("Thumb1") | s.of(""); ways, skins = bends(s); rows = [[np.flatnonzero(s.of(f + j)) for j in "123"] for f in grip.FINGERS]; like = .5 * (ways[:, 0] - .30) ** 2 + .4 * (ways[:, 1] - .55) ** 2; base = grip.flat(((0, 0, 0),) * 4 + ((.8, .5, .5), (.1, .2), .55)); still = s.posed(base)[ball]
        for dip in (.05, .15, .25, .35):
            x = np.array([np.cos(dip), np.sin(dip), 0]); n = np.array([-np.sin(dip), np.cos(dip), 0]); up = np.cos(slant) * x + [0, 0, k * np.sin(slant)]; aside = np.sin(slant) * x - [0, 0, k * np.cos(slant)]; turn = grip.axes(y=n, z=-up)
            for high, rise in [(p, q) for p in (.014, .018, .022, .027) for q in (low - .012, low + .013, low + .038)]:
                at = aside * w + n * (high + t) + x * .034 + [0, 0, k * .010] + up * rise
                for _ in range(40):  # aside until the ball of the thumb leaves room for it
                    q = (still - at) @ turn; inside = (abs(q[:, 0]) < w) & (abs(q[:, 2]) < h) & (q[:, 1] > -t - .0002)
                    if not inside.any():
                        break
                    at = at + aside * .0015
                if inside.any():
                    continue
                v, bad, mid = base.copy(), 0.0, 0.0
                for g, (one, two, three) in enumerate(rows):  # the bend of each finger that has it best: nothing of it in the thing, its end round the edge, the rest near the back
                    q = [(skins[:, r] - at) @ turn for r in (one, two, three)]; d = [np.where((edge := np.maximum(abs(y[..., 0]) - w, abs(y[..., 2]) - h)) > 0, np.hypot(np.maximum(edge, 0), np.maximum(-y[..., 1] - t, 0)), -y[..., 1] - t).min(1) for y in q]; end = q[2][..., 1].max(1)
                    cost = sum((np.minimum(0, y - .0001) / .0005) ** 2 for y in d) + (np.maximum(0, d[2] - .0008) / .0020) ** 2 + .5 * (np.maximum(0, np.minimum(d[0], d[1]) - .001) / .005) ** 2 + .6 * (np.maximum(0, t - end) / .006) ** 2 + like; i = int(cost.argmin()); v[3 * g:3 * g + 3] = ways[i]; bad += float(cost[i]); mid += float(q[2][i, :, 2].mean()) / 4
                bad += ((mid - low) / .025) ** 2
                if best is None or bad < best[0]:
                    best = (bad, v, at, turn, up, aside, (slant, dip, high, rise))
        bad, v, at, turn, up, aside, how = best; far = grip.leaf(s, size, at, turn)
        for g, f in enumerate(grip.FINGERS):  # the last of it by the outer joints, till the skin is on it
            on = s.of(f); was = v[3 * g:3 * g + 3].copy(); least = 9
            for e in np.arange(-.25, .26, .02):
                for u in (0, .04, -.04):
                    v[3 * g:3 * g + 3] = was + [u, e, .6 * e]; d = float(far(s.posed(v))[on].min()); cost = abs(d - .0002) * (4 if d < 0 else 1) + .0006 * abs(e) + .002 * abs(u)
                    if cost < least:
                        least, good = cost, v[3 * g:3 * g + 3].copy()
            v[3 * g:3 * g + 3] = good
        root = s.rest[side + "HandThumb1"]; face = at + turn[:, 1] * t + up * np.clip((root - at) @ up + .040, .030 - h, h - .030); rest = grip.oppose(s, v, far, face + aside * thumb[0] + up * thumb[1], (.8, .5, .5, .1, .2), keep=.012)
        g = grip.Grip(rest, at, turn, far, grip.judged(s, rest, far)); g.told["how"] = (*how, round(bad, 1)); g.ways = (s, v, face, up, aside); return g
    return kept(b, ("slab", size, slant, side, thumb, low), make)


def phone_grip(b, slant=1.0, side="Right", low=.012):
    """The grip of a phone, the thumb at rest on the glass; `lift` and `tap` are the same hand with the thumb off it and on the button."""
    g = slab_grip(b, PHONE, slant, side=side, low=low)
    if not hasattr(g, "tap"):
        s, v, face, up, aside = g.ways; g.lift = thumbed(s, g, v, face - aside * .008 - up * .018, .013); g.tap = thumbed(s, g, g.lift, face - aside * .006 - up * .024, .0002); g.shape = thumbed(s, g, g.tap, face - aside * .016 - up * .006, .0003); g.over = thumbed(s, g, g.shape, face - aside * .015 - up * .007, .006); g.told.update(grip.judged(s, g.shape, g.far))
    return g


def at_edge(b, g, side="Right"):
    """The same hand with the thumb along the edge of the phone and nothing of it before the glass: so it goes to an ear."""
    if not hasattr(g, "edge"):
        s, v, face, up, aside = g.ways; g.out = thumbed(s, g, g.over, face - aside * (PHONE[0] / 2 + .010) + g.turn[:, 1] * .010, .012, True); g.edge = thumbed(s, g, g.out, face - aside * (PHONE[0] / 2 + .004) - up * .004 - g.turn[:, 1] * .005, .0004, True)
    return g.edge


def along_back(b, g, side="Right"):
    """The same hand with the index laid out along the back of the phone, as one has it at an ear: it lies there from root to tip, points to the upper end and stays beside the others."""
    if not hasattr(g, "laid"):
        s = grip.skin(b, side); v = grip.flat(at_edge(b, g, side)).copy(); on = s.of("Index"); near = alone(s, on); joints = [s.of("Index" + j)[on] for j in "123"]; mate = s.posed(v)[s.of("Middle")]; t = PHONE[1] / 2; best = None

        def cost(x):
            v[[0, 1, 2, 22]] = x; p = near.posed(v); q = (p - g.at) @ g.turn; gap = [float((-q[j, 1] - t).min()) for j in joints]; tip, root = q[joints[2]].mean(0), q[joints[0]].mean(0); way = unit(tip - root); close = float(np.linalg.norm(p[joints[1] | joints[2]][:, None] - mate[None, ::3], axis=2).min())
            return sum((min(0, d) / .0005) ** 2 for d in gap) + sum((max(0, d - .0006) / f) ** 2 for d, f in zip(gap[1:], (.012, .0015))) + (way[0] / .20) ** 2 + (max(0, .0015 - close) / .001) ** 2 + 2 * (x[3] / .3) ** 2 + 400 * (np.minimum(0, x[1:3] - .08) ** 2).sum() + 1.5 * ((x[:3] - [.5, .2, .12]) ** 2).sum()
        for start in ([.5, .25, .15, 0], [.3, .2, .1, .1], [.7, .3, .2, .2]):
            r = minimize(cost, start, method="Nelder-Mead", options={"maxiter": 260, "xatol": 1e-3, "fatol": 1e-3}); best = r if best is None or r.fun < best.fun else best
        v[[0, 1, 2, 22]] = best.x; g.laid = v; g.told["laid"] = round(float(best.fun), 2); g.near = v.copy(); g.near[0] -= .3; deep = lambda a, z: max(-float(g.far(s.posed(a + (z - a) * u))[on].min()) for u in np.linspace(0, 1, 9))
        for up in np.arange(.3, 1.5, .1):  # from round the edge to the back it goes over the edge and not through the phone
            g.off = at_edge(b, g, side).copy(); g.off[0] -= up; g.off[12:18] = v[12:18]
            if deep(g.off, g.near) < .0002:
                break
    return g.laid


def thumbed(s, g, v, target, gap, below=False):
    """The hand with the end of its thumb over a place of the thing, so far off it, bent no more than a thumb is, and near to how it was; `below`: nothing of it comes before the face of the thing."""
    s = alone(s, s.of("Thumb")); end, all_ = s.of("Thumb3"), s.of("Thumb"); near = grip.leaf(s, PHONE, g.at, g.turn); wide = grip.leaf(s, np.array(PHONE) + [.002, 0, .002], g.at, g.turn); v = grip.flat(v).copy(); was = v[12:17].copy(); n = g.turn[:, 1]; best = None

    def cost(x):
        v[12:17] = (x + was) / 2; way = max(0, -.0004 - float(wide(s.posed(v))[all_].min())); v[12:17] = x; p = s.posed(v); d = near(p); e = d[end]; w = np.exp(-(e - e.min()) / .002); w /= w.sum(); c = w @ p[end] - target; high = float((p[all_] @ n).max() - g.at @ n) - PHONE[1] / 2 - (.030 if gap > .002 else 0); under = max(0, high) if below else max(0, .002 - float(c @ n)); c = c if below else c - n * (c @ n)
        return ((e.min() - gap) / .0012) ** 2 + 3 * (max(0, -.0002 - float(wide(p)[all_].min())) / .0008) ** 2 + (np.linalg.norm(c) / .010) ** 2 + (under / .002) ** 2 + 20 * (np.maximum(0, -.25 - x[3:]) ** 2 + np.maximum(0, x[3:] - 1.0) ** 2).sum() + .25 * ((x[3:] - .3) ** 2).sum() + (way / .0006) ** 2 + .3 * ((x - was) ** 2).sum() + 2 * (np.linalg.norm(x[:3]) - 1.1) ** 2
    for start in (was, [.4, .5, .8, .2, .3]):
        r = minimize(cost, start, method="Nelder-Mead", options={"maxiter": 170, "xatol": 1e-3, "fatol": 1e-3}); best = r if best is None or r.fun < best.fun else best
    v[12:17] = best.x; return v


def edge_grip(b, size, spot, way, side="Right"):
    """A flat thing by its edge: the fingers behind it, the thumb before it. `spot`: where on it (x, z) the ends of the fingers lie, `way`: where they point there."""
    def make():
        s = grip.skin(b, side); best = None; w, t, h = np.array(size) / 2; y = np.array([0, 1.0, 0]); go = unit([way[0], 0, way[1]]); own = np.stack([go, y, np.cross(go, y)], 1); on = np.array([spot[0], 0, spot[1]])
        for a, c in ((.35, .30), (.45, .45), (.60, .40), (.55, .60)):
            v = grip.flat(((a, c, .15), (a + .02, c + .02, .15), (a + .05, c + .05, .17), (a + .09, c + .10, .19), (.45, .75, .8), (.1, .2), .75)); p = s.posed(v); tip, root = (.5 * (p[s.of("Index" + j)].mean(0) + p[s.of("Middle" + j)].mean(0)) for j in "32"); e = unit((tip - root) * [1, 1, 0]); n = np.array([-e[1], e[0], 0]); turn = np.stack([e, n, np.cross(e, n)], 1) @ own.T
            at = grip.laid(s, v, size, turn, tip - turn @ on, s.of("Index") | s.of("Middle")); far = grip.leaf(s, size, at, turn)
            for g, f in enumerate(grip.FINGERS):
                rows = s.of(f); keep = v[3 * g:3 * g + 3].copy(); best_ = 9
                for x in np.arange(-.25, .45, .01):
                    v[3 * g:3 * g + 3] = keep + [x, x * .5, 0]; d = far(s.posed(v))[rows].min(); cost = abs(d - .0002) * (4 if d < 0 else 1) + .0005 * abs(x)
                    if cost < best_:
                        best_, good = cost, v[3 * g:3 * g + 3].copy()
                v[3 * g:3 * g + 3] = good
            v = grip.oppose(s, v, far, at + turn @ (on + go * .004) + n * t, (.35, .75, .8, .1, .3), keep=.010); told = grip.judged(s, v, far); worth = told["touch"] - 2 * max(0, told["poke"] - .4)
            if best is None or worth > best[0]:
                best = (worth, grip.Grip(v, at, turn, far, told))
        return best[1]
    return kept(b, ("edge", size, tuple(spot), tuple(way), side), make)


def corner_grip(b, size, inside):
    """A flat thing by one of its corners, the other one up beyond the fingers. `inside`: how much of its slope is in the hand."""
    c = -np.array([size[0], size[2]]) / 2; e = c / np.linalg.norm(c); return edge_grip(b, size, -e * (np.linalg.norm(c) - inside), e)


# ---- things
def phone(color="#20242b", glass="#dfe8ee"):
    """A phone with something on it: a bar on top, a picture, a button."""
    y = PHONE[1] / 2; return [things.plate(PHONE, color, .009), things.plate((.065, .0004, .139), glass, .006, (0, y + .0001, 0)), things.box((.065, .0005, .014), (0, y + .0002, -.058), "#2f7f78"), things.box((.034, .0005, .034), (0, y + .0002, -.020), "#33454d"), things.plate((.036, .0005, .011), "#2f7f78", .004, (0, y + .0002, .030)), things.tube(.0042, .0012, (.022, -y - .0004, -.060), "#0f1114"), things.tube(.0042, .0012, (.022, -y - .0004, -.047), "#0f1114")]


SEAM = .008  # the pressed rim of a pastel
PASTEL, BITE, BITTEN = (.080, .020, .118), .026, 24.0  # a small one; how much of its corner goes at a bite; how deep (mm) it may be behind lips that are drawn shut: they are open then


def pasty(which):
    """A pastel: thin at the rim, thick within. `which`: "left", what is left of it after a bite of the corner at -x -z, or "bite", what the bite took."""
    w, t, h = np.array(PASTEL) / 2; corner = np.array([-w, -h]); r = .036; c = corner - unit([1.0, 1.0]) * (r - BITE)  # the teeth go round about here
    def outline(p, d, inside):  # how far one comes from `p` along `d`
        far = min(((w if d[0] > 0 else -w) - p[0]) / d[0] if abs(d[0]) > 1e-9 else 9, ((h if d[1] > 0 else -h) - p[1]) / d[1] if abs(d[1]) > 1e-9 else 9); e = p - c; q = (e @ d) ** 2 - e @ e + r * r
        if q > 0:
            x = [y for y in (-(e @ d) - np.sqrt(q), -(e @ d) + np.sqrt(q)) if y > 1e-6]; far = min([far] + ([min(x)] if x else []))
        return far
    mid = np.zeros(2) + [.004, .006] if which == "left" else corner + BITE * .42; a = np.linspace(0, 2 * np.pi, 72, endpoint=False); steps = lambda f: [x * max(0, f - SEAM - .002) for x in (0, .3, .55, .75, .88, 1)] + [max(0, f - SEAM), f - .0015, f]; ring = np.array([[mid + d * k for k in steps(outline(mid, d, which != "left"))] for d in np.stack([np.sin(a), np.cos(a)], 1)])
    rim = np.minimum(w - abs(ring[..., 0]), h - abs(ring[..., 1])); full = np.clip((rim - SEAM) / .016, 0, 1); far = ring @ unit(np.array([w, h])); swell = t * (1 + .45 * np.clip(.5 - far / .06, 0, 1)); up = np.where(rim > SEAM, .0020 + (swell - .0020) * np.sqrt(1 - (1 - full) ** 2) * (1 + .07 * np.sin(260 * ring[..., 0]) * np.sin(210 * ring[..., 1] + 1)), .0020 + .0007 * np.sign(np.sin((ring[..., 0] + ring[..., 1]) * 1100)) * (rim > .001)); cut = rim > .0015; n, m = ring.shape[:2]; color, inner = "#dca24a", "#f0dc9c"; v = np.concatenate([np.stack([ring[..., 0], s_ * up, ring[..., 1]], -1).reshape(-1, 3) for s_ in (1, -1)]); f, g, e = [], [], []
    for i in range(n):
        j = (i + 1) % n
        for k in range(m - 1):
            q = [i * m + k, i * m + k + 1, j * m + k + 1, j * m + k]; (e if rim[i, k] < SEAM + 1e-6 else f).extend([(q[0], q[1], q[2]), (q[0], q[2], q[3])] + [(n * m + q[0], n * m + q[2], n * m + q[1]), (n * m + q[0], n * m + q[3], n * m + q[2])])
        x, y = i * m + m - 1, j * m + m - 1; (g if cut[i, -1] and cut[j, -1] else f).extend([(x, n * m + x, n * m + y), (x, n * m + y, y)])
    return [things.piece(v, f, color), things.piece(v, e, "#b9782f")] + ([things.piece(v, g, inner)] if g else [])


def placard():
    """What stands on a counter to be paid at: two small signs that lean on each other, one to each side of the counter, their foot, and on both a square of dark and light squares."""
    rng = np.random.default_rng(4); n = 13; dots = rng.random((n, n)) < .48; e = .0062
    for i, j in ((0, 0), (0, n - 5), (n - 5, 0)):
        dots[i:i + 5, j:j + 5] = 0; dots[i:i + 5, [j, j + 4]] = 1; dots[[i, i + 4], j:j + 5] = 1; dots[i + 2, j + 2] = 1
    face = [things.box((.105, .150, .004), (0, .075, 0), "#f4f6f7"), things.box((.105, .026, .001), (0, .137, -.0024), "#2aa79b")] + [things.box((e, e, .001), ((n / 2 - .5 - i) * e, .066 + (j - n / 2 + .5) * e, -.0024), "#15181b") for i in range(n) for j in range(n) if dots[i, j]]
    back = about([1, 0, 0], np.array([SIGN]))[0]; deep = .150 * np.sin(SIGN) + .002; half = [{**q, "points": np.array(q["points"]) @ back.T + [0, .006, 0]} for q in face]
    return [{**q, "points": p.round(5).tolist()} for q in half for p in (q["points"], (q["points"] - [0, 0, deep]) * [-1, 1, -1] + [0, 0, deep])] + [things.box((.110, .008, 2 * deep + .010), (0, .004, deep), "#c9ced3")]


SIGN = .42  # how far it leans back (radians)


# ---- movements
FREE, FAR = np.radians(9.0), .12  # how far a wrist is bent at most in the middle of a way, and how long (metres) such a way is at least


def loose(pieces, t):
    """How far on its way (0 to 1) a hand is between two places where it has something to do: nought at either, one in between."""
    w = np.zeros(len(t))
    for x in pieces:
        if isinstance(x, Piece) and np.linalg.norm(x.at(np.array([x.a]))[0] - x.at(np.array([x.z]))[0]) > FAR:
            u = (t - x.a) / (x.z - x.a); w = np.maximum(w, np.where((u > 0) & (u < 1), soft(np.minimum(u, 1 - u) / .30), 0))
    return w


def done(b, end, hands, look, low=0.0, **keys):
    """`shop.done`, the hands in line with their forearms on the way: a wrist at its limit under fingers that are closed on a thing looks hooked, so only the places themselves may ask that of it."""
    c = shop.done(b, end, hands, look, low, **keys); t = np.arange(int(round(end * FPS)) + 1) / FPS; w = {s: loose(x[0], t) for s, x in hands.items()}
    for _ in range(2 if max(x.max() for x in w.values()) > 0 else 0):  # a hand that turns takes its elbow along a little
        fix = {}
        for s, (pieces, _shape) in hands.items():
            _, now = hand_at(b, c, s); fore = unit(c["places"][s + "Hand"] - c["places"][s + "ForeArm"]); far = np.linalg.norm(grip.bend_of(now, fore), axis=1); most = FREE + (np.pi - FREE) * (1 - w[s]) ** 2; ax = unit(np.cross(now[:, :, 0], fore) + 1e-9); back = Rotation.from_rotvec(ax * (np.maximum(0, far - most) * (w[s] > 0))[:, None]); told = along(pieces, t)[1]
            turn = (back * Rotation.from_matrix(now @ np.swapaxes(told, 1, 2))).as_rotvec() * np.minimum(1, 4 * w[s])[:, None]; fix[s] = np.zeros((len(t), 3)), Rotation.from_rotvec(gaussian_filter1d(turn, 1.5, axis=0, mode="nearest")).as_matrix()
        c = shop.done(b, end, hands, look, low, fix=fix, **keys)
    return c


def pressed(b, clip, side):
    """`shop.idle_by`, with all of the skin and at every other picture: (seconds, depth, the worst)."""
    import toon_clear as clear
    t, own, hips = clear.laid_out(b, clip); P, W = clear.walk(b, own, hips); at = list(range(0, len(t), 2)); hit = clear.looked(b.worn, P, W, side, at, (), {}); d = np.array([max([float(r[2].max()) for r in hit.get(i, [])] or [0.0]) for i in at])
    way = "wrap" if "loop" in clip.get("marks", {}) else "nearest"; e = gaussian_filter1d(maximum_filter1d(d, 11, mode=way), 3.5, mode=way); e[-1] = e[0] if way == "wrap" else e[-1]; return t[at], e, float(d.max())


def chosen(ways, make, sides, a, z, few=3):
    """`shop.chosen`, with the arm that does nothing led on until it is out of the clothes: by a round belly three goes are too few."""
    def led(*x):
        c = make(*x); b = shop.b_of(c)
        if x[-1] is True:
            return c
        was = getattr(b, "idle", {}); b.idle = dict(was)
        for s in SIDES if getattr(b, "worn", None) else ():
            for go in range(8 if s not in sides else 0):
                ts, d, worst = pressed(b, c, s)
                if worst < .0004:
                    break
                b.idle = {**b.idle, s: (ts, 2.2 * d + .0006 * go + (np.interp(ts, *b.idle[s]) if s in b.idle else 0))}; c = make(*x)
        b.idle = was; return c
    return shop.chosen(ways, led, sides, a, z, few)


def eyes_of(b):
    return b.mouth + [0, .062, -.01]


def shown(place, eyes, aside=0.0, back=0.0, roll=0.0):
    """How a phone lies that is looked at: its glass to the eyes, its top up; `aside`: turned about its height, `back`: laid farther back, `roll`: turned in its own plane."""
    n = unit(np.asarray(eyes, float) - place); n = about(UP, np.array([aside]))[0] @ n; across = unit(np.cross(UP, n)); n = about(across, np.array([-back]))[0] @ n; up = unit(UP - (UP @ n) * n); up = about(n, np.array([roll]))[0] @ up; return grip.axes(y=n, z=-up)


def before(b, least=0.0, height=.44, out=.16, aside=-.12):
    """Where a thing is had before the body, over what stands there."""
    p = b.before(aside - .5 * b.belly(), height, out + .20 * b.belly()); p[1] = max(p[1], least); return p


SIDES_ = tuple(SIDES)


def felt(end, **keys):
    """What the face does: shape keys over time, those of both sides told once (`mouthSmile`), as [(second, weight)]."""
    t = np.arange(int(round(end * FPS)) + 1) / FPS; out = {}
    for name, line in keys.items():
        v = (np.clip(track(line, t, .05)[:, 0], 0, 1) * np.clip(np.minimum(t, end - t) / .15, 0, 1)).round(4).tolist(); out.update({name + s: v for s in SIDES} if name.startswith(("mouthSmile", "cheekSquint", "eye", "browOuter", "mouthPress")) and not name.endswith(SIDES_) else {name: v})
    return out


def talk(*spells, much=.30, pace=4.2):
    """The jaw of somebody who speaks from second to second: open and near shut by turns, never twice the same."""
    out = [(0, 0)]
    for a, z in spells:
        n = int((z - a) * pace); out += [(a, 0)] + [(a + (i + .5) / pace, much * (.55 + .45 * np.sin(2.4 * i + a)) if i % 2 == 0 else .10 * much) for i in range(n)] + [(z, 0)]
    return out


def folded(c, side="Right"):
    """How far the elbow is bent at most (degrees)."""
    S, E, H = (np.asarray(c["places"][side + x]) for x in ("Arm", "ForeArm", "Hand")); u, f = unit(E - S), unit(H - E); return float(np.degrees(np.arccos(np.clip((u * f).sum(1), -1, 1))).max())


def at_side(b, g):
    """Where a thing is and how the hand lies that hangs with it, as all stand before and after."""
    w, F = hanging(b); w = w - [.018, 0, 0]; return w + F @ g.at, F


def round_(b, arc, k=1):
    """The way a hand leaves where it hangs, and comes back there: aside and ahead first, round the belly, then up. `k`: from 1, the right hand, to -1, the left one."""
    out = b.belly(); return np.array([-k * (.05 + arc[0] + .5 * out), .04 + .6 * arc[1], .12 + arc[2] + 1.3 * out])


def besides(call, b, end, side, ways, low):
    """`call()`, one hand doing something, with the other one doing what `ways` (pieces, shapes) say, its elbow low: trunk and shoulders go with the first alone. `low`: from when to when the elbow of the first points where (the rest of the time as told for all of it)."""
    old, more = shop.solve, {}
    try:
        shop.solve = lambda b_, length, hands, **k: more.update(hands) or old(b_, length, hands, **k); done(b, end, {side: ways}, [(0, (0, 0, 0)), (end, (0, 0, 0))], elbow=.075)
        a, z, way = low; first = next(s for s in SIDES if s != side)

        def solve(b_, length, hands, **k):
            h = hands[first]; t = np.arange(len(h.elbow)) / FPS; u = gaussian_filter1d(soft(np.minimum(t - a, z - t) / .5 + 1), 3, mode="nearest")[:, None]; h.elbow = h.elbow * (1 - u) + np.asarray(way) * u; return old(b_, length, {**hands, side: more[side]}, **k)
        shop.solve = solve; return call()
    finally:
        shop.solve = old


def off_by(W, G, a, z):
    """How far a thing is turned from how it was meant to be between two seconds (degrees)."""
    i, j = int(a * FPS), int(z * FPS) + 1; return float(np.degrees(Rotation.from_matrix(np.einsum("tij,kj->tik", W[i:j], G)).magnitude()).max())


def with_phone(b, c, g, end, T, met, off=0.0, lean=9):
    """What every movement with a phone tells: where it is, how it is held, and whether it looks where it should."""
    p, W = with_hand(b, c, "Right", g); c["props"] = {"phone": {"pieces": phone(), "track": things.rows(p, W), "flat": PHONE, "held": [[0, end, "right"]]}, **c.get("props", {})}; c["far"] = grip.leaf(grip.skin(b, "Right"), PHONE, np.zeros(3), np.eye(3)); c["grips"] = [("Right", "phone", g, 0, end)]; c["marks"] = T; c["leans"] = [round(max(0, off - lean), 1), round(max(0, folded(c) - FOLD) / 5, 1)]; c["met"] = met; return c


def pix_scan(b):
    """Sees the sign on the counter, brings the phone up before it with its glass to the eyes, holds it still till it has read, presses with the thumb, looks up at the seller and lets the phone down."""
    _, near, k = counter(b); eyes = eyes_of(b); foot = np.array([-.04 - .6 * b.belly(), TOP, near + .24 * k + .06]); sign = foot + [0, .07, .02]; T = {"go": .35, "touch": 1.30, "found": 2.35, "tap": 2.95, "off": 3.60, "back": 4.75, "end": 5.4}; end = T["end"]; face = np.array([0, b.high + .15, near + .9]); way = unit(.52 * unit(eyes - sign) + .48 * np.array([0, np.sin(SIGN), -np.cos(SIGN)])); spot = sign + way * next((q for q in np.arange(.16, .32, .01) if np.linalg.norm(sign + way * q - b.at("RightArm")) < .92 * b.reach + .09), .32); ease = np.linspace(0, 1, 17) ** 2 * (3 - 2 * np.linspace(0, 1, 17))

    def one(slant, aside, x, how, quick=False):
        elbow, arc = how; up = round_(b, arc) * [.35, 1, .1] + [0, .16, 0]; g = phone_grip(b, slant); rest, H = at_side(b, g); held = before(b, TOP + .11, .40, .13); at = spot + [x, 0, 0]; here, there = at + [-.045, .030, .030], at + [.050, .006, .012]; S = shown(at, at + way, aside); F = S @ g.turn.T; closer = at - way * .050; W2 = S @ about([0, 0, 1.0], np.array([.03]))[0] @ g.turn.T

        def make(low, off):
            q, q2, r = here + off["hold"], there + off["hold"], closer + off["hold"]
            return tidy(done(b, end, {"Right": ([Piece(T["go"], T["touch"], rest, q, H, F, up, [0, .01, .07], g.at, CARRY, (.05, .92)), Piece(T["touch"] + .05, T["touch"] + .55, q, q2, F, F, spot=g.at, curve=ease), Piece(T["touch"] + .58, T["found"], q2, r, F, W2, spot=g.at, curve=ease), Piece(T["off"], T["back"], r, rest, W2, H, [0, .03, -.02], -up, g.at, CARRY, (.05, .95))],
                                                [(0, g.shape), (T["touch"] - .2, g.shape), (T["touch"] - .05, g.over), (T["touch"] + .25, g.lift), (T["tap"] - .10, g.lift), (T["tap"], g.tap), (T["tap"] + .08, g.tap), (T["tap"] + .28, g.lift), (T["off"], g.over), (T["off"] + .15, g.shape), (end, g.shape)])},
                             [(0, (0, .12, 0)), (.10, (0, .08, 0)), (.42, ("at", sign)), (.95, ("at", sign)), (1.25, ("at", at)), (1.85, ("at", closer, .04)), (3.05, ("at", closer)), (3.35, ("at", face)), (3.62, (0, .24, .02)), (3.88, (0, .02, .02)), (4.12, (0, .19, .01)), (4.40, ("at", face)), (4.85, (0, .06, 0)), (end, (0, .12, 0))], low, elbow=elbow, twist=.10, hips=.05), b)
        c = grown(make, [("hold", T["found"] + .10, "Right", g.at, closer)], quick=quick); _, W = with_hand(b, c, "Right", g); c["props"] = {"table": counter(b, (placard(), foot))[0]}; c["met_at"] = sign
        c["face"] = felt(end, mouthSmile=[(0, 0), (3.0, .05), (3.45, .7), (4.5, .6), (end, 0)], eyeSquint=[(0, 0), (1.1, 0), (1.5, .35), (2.8, .3), (3.2, 0), (end, 0)], browInnerUp=[(0, 0), (3.1, 0), (3.4, .4), (3.9, 0), (end, 0)]); return with_phone(b, c, g, end, T, {"phone before the sign": [2.4, c["missed"]["hold"]]}, off_by(W, S, T["found"], T["off"] - .1))
    return chosen([(a, y, x) for a in (.9, 1.1) for y in (-.3, -.15, 0.0) for x in (.0, -.05)], one, ("Right",), T["go"], T["back"])


def in_body(b, c, name, side, a, z):
    """How deep (mm) a held thing is in skin or clothes between two seconds."""
    if not getattr(b, "worn", None):
        return 0.0
    import toon_clear as clear
    _, own, hips = clear.laid_out(b, c); P, W = clear.walk(b, own, hips); x = c["props"][name]; q = np.array(x["track"], float); R = Rotation.from_quat(q[:, 3:]).as_matrix(); points = np.unique(np.concatenate([np.array(p["points"]) for p in x["pieces"]]).round(3), axis=0); worst, kept_ = 0.0, {}
    for i in range(int(a * FPS), int(z * FPS) + 1, 3):
        full = b.worn.all_posed(P, W, i, kept_); at = points @ R[i].T + q[i, :3]; worst = max([worst] + [1000 * float(sh.deep(full, at)[0].max()) for what, sh in b.worn.shells[side].items() if what != "other arm"])
    return worst


def eat(b):
    """Has a pastel before the chest, brings its corner to the mouth, the head coming to meet it, the mouth open for it, bites, lowers it with the bite in the mouth and chews, looks at what is left, nods: it is good."""
    T = {"go": .40, "touch": 1.35, "off": 1.75, "have": 2.65, "see": 3.35, "low": 4.30, "end": 5.2}; end = T["end"]; held = b.before(-.10, .74, .12); bite = int(round(1.62 * FPS)); lips = {}; w, _, h = np.array(PASTEL) / 2; M = np.array([-w, 0, -h]) + np.array([1, 0, 1]) / np.sqrt(2) * BITE

    slope = np.array([-w, 0, -h]) / np.hypot(w, h); base = np.stack([slope, [0, 1.0, 0], np.cross(slope, [0, 1.0, 0])], 1)

    def laid(aside, rise, roll):
        """The bitten corner to the mouth from so far to the right of straight ahead, rising so much, the side of the thumb below, turned so far about the way to the mouth."""
        d = np.array([np.sin(aside) * np.cos(rise), np.sin(rise), -np.cos(aside) * np.cos(rise)]); n = about(d, np.array([roll]))[0] @ unit(-UP + (UP @ d) * d); return np.stack([d, n, np.cross(d, n)], 1) @ base.T

    def one(aside, rise, roll, how, quick=False):
        elbow, arc = how; g = corner_grip(b, PASTEL, .046); key = (aside, rise, roll); lips.setdefault(key, b.mouth + [0, 0, .006]); E = laid(aside, rise, roll); F, G = laid(aside * .6, 1.05, roll) @ g.turn.T, E @ g.turn.T; K = F; spot = g.at + g.turn @ M; seen = b.before(-.09, .86, .13)

        def make(low, off):
            m = lips[key] + off["eat"] - E @ M; pull = m + [-.004, -.012, .012]
            return tidy(weighed([(0, 0), (.6, 0), (1.5, .35), (2.4, .2), (3.3, -.9), (4.2, -.8), (end, 0)], lambda: shop.done(b, end, {"Right": ([Piece(T["go"], T["touch"], held, m, F, G, [-.02, .05, .08], [0, .03, -.08], g.at, CARRY, (.05, .92)), Piece(T["off"] - .12, T["off"] + .02, m, pull, G, G, spot=g.at, curve=[0, .1, .5, .9, 1]), Piece(T["off"] + .02, T["have"], pull, held + [0, .03, 0], G, K, [0, -.03, .05], [0, -.05, -.02], g.at, CARRY), Piece(T["have"] + .10, T["see"], held + [0, .03, 0], seen, K, about(UP, np.array([-.30]))[0] @ K, [0, .02, .02], [0, .03, 0], g.at, CARRY), Piece(T["see"] + .45, T["low"], seen, held, about(UP, np.array([-.30]))[0] @ K, F, [0, -.02, .02], [0, -.04, 0], g.at, CARRY)], [(0, g.shape), (end, g.shape)])},
                             [(0, (0, .14, 0)), (.15, (0, .20, 0)), (.55, ("at", held)), (1.0, (0, .16, .02)), (1.38, (0, .10, .05)), (1.60, (0, .17, .06)), (1.80, (0, .04, .05)), (2.15, (0, .10, .02)), (2.45, (.10, .04, .03)), (2.75, (.16, .09, .05)), (3.0, (.10, .05, .03)), (3.3, ("at", seen)), (3.75, ("at", seen, .06)), (4.05, (-.16, -.02, -.05)), (4.3, (-.18, .10, -.06)), (4.5, (-.17, -.01, -.05)), (4.72, (-.12, .08, -.02)), (end, (0, .14, 0))], low, elbow=elbow, twist=.08, hips=.04), aside=.028, tilt=.03), b)
        for _ in range(1 if quick else 4):  # the head is not where it was: again with the mouth where it now is; open, its middle is lower than the lips are shut
            c = grown(make, [("eat", 1.52, "Right", spot, lips[key])], quick=quick); m, n = mouth_of(b, c, bite); new = m - n * .0160 - [0, .007, 0]; gone = float(np.linalg.norm(new - lips[key])); lips[key] = new
            if gone < .0008:
                break
        p, W = with_hand(b, c, "Right", g); q, B = p.copy(), W.copy(); j = bite; R = c["world"]["Head"] @ b.world[b.of["Head"]].T; inner = np.einsum("tji,tj->ti", R, p - c["places"]["Head"])[j]; lies = R[j].T @ W[j]
        for t in range(j, len(q)):  # the teeth have it: it goes in and stays with the head
            u = float(soft((t - j) / 5)); q[t] = c["places"]["Head"][t] + R[t] @ (inner + np.array([0, .002, -.046]) * u); B[t] = R[t] @ lies
        chew = [(1.95 + .21 * i, .40 * (.80 + .20 * np.sin(1.7 * i)) if i % 2 else .03) for i in range(14)]; c["face"] = felt(end, jawOpen=[(0, 0), (1.0, 0), (1.38, .60), (1.52, .62), (1.64, .16), (1.78, .05)] + chew + [(4.95, 0), (end, 0)], mouthClose=[(0, 0), (1.7, 0)] + [(x, .85 * y) for x, y in chew] + [(4.95, 0), (end, 0)], cheekSquint=[(0, 0), (1.8, 0), (2.1, .5), (4.4, .55), (4.9, 0), (end, 0)], mouthStretchLeft=[(0, 0), (1.8, 0)] + [(x + .10, .18 if i % 8 in (1, 3) else 0.0) for i, (x, _) in enumerate(chew)] + [(4.95, 0), (end, 0)], mouthStretchRight=[(0, 0), (1.8, 0)] + [(x + .10, .18 if i % 8 in (5, 7) else 0.0) for i, (x, _) in enumerate(chew)] + [(4.95, 0), (end, 0)], mouthPucker=[(0, 0), (1.9, 0)] + [(x + .10, .10 if i % 2 == 0 else .03) for i, (x, _) in enumerate(chew)] + [(4.95, 0), (end, 0)], mouthSmile=[(0, 0), (1.7, 0), (2.0, .38), (3.7, .40), (4.1, .55), (4.8, .45), (end, 0)], browInnerUp=[(0, 0), (1.1, 0), (1.5, .3), (1.9, 0), (3.8, 0), (4.2, .5), (4.7, 0), (end, 0)])
        c["props"] = {"pastel": {"pieces": pasty("left"), "track": things.rows(p, W), "flat": PASTEL, "held": [[0, end, "right"]]}, "bite": {"pieces": pasty("bite"), "track": things.rows(q, B)}}; c["far"] = grip.leaf(grip.skin(b, "Right"), PASTEL, np.zeros(3), np.eye(3)); c["grips"] = [("Right", "pastel", g, 0, end)]; c["marks"] = T; c["leans"] = [round(max(0, off_by(W, E, 1.4, 1.6) - 10), 1), round(max(0, in_body(b, c, "pastel", "Right", 1.3, 1.9) - BITTEN), 1)]; c["met"] = {"at the lips": [1.6, round(1000 * gone + c["missed"]["eat"], 2)]}; return c
    return chosen([(a, e, r) for a in (.1, .5, .9) for e in (.3, .6) for r in (0.0, .3, .6)], one, ("Right",), T["go"], T["have"])


class Riding:
    """A hand that stays with something that moves: where the wrist is and how the hand lies, picture by picture."""

    def __init__(self, a, z, p, F):
        self.a, self.z, self.p, self.F = a, z, p, F

    def at(self, t):
        i = np.clip(np.round(np.clip(t, self.a, self.z) * FPS).astype(int), 0, len(self.p) - 1); return self.p[i], self.F[i]


def voice_note(b):
    """Takes the phone up flat before the mouth, holds the button and talks into its lower end, lets go, holds it off, looks whether it went, and lowers it."""
    T = {"go": .25, "look": 1.10, "touch": 2.00, "off": 4.10, "see": 4.75, "low": 5.45, "back": 6.15, "end": 6.5}; end = T["end"]; eyes = eyes_of(b); at = b.mouth + [-.012, -.080, .056]; ahead = np.array([.03, b.high + .13, 1.6]); ease = np.linspace(0, 1, 17) ** 2 * (3 - 2 * np.linspace(0, 1, 17))

    def one(slant, aside, dip, how, quick=False):
        elbow, arc = how; g = phone_grip(b, slant); rest, H = at_side(b, g); up = unit([np.sin(aside), -np.sin(dip), np.cos(aside)]); S = grip.axes(y=unit([-.08, 1, -.30]), z=-up); G = S @ g.turn.T; low = np.array([0, 0, PHONE[2] / 2]); seen = b.before(-.09 - .6 * b.belly(), .80 + .5 * b.belly(), .16 + .1 * b.belly()); K = shown(seen, eyes, 0, 0) @ g.turn.T

        def make(low_, off):
            q = at + off["talk"] - S @ low; r = q + [0, -.004, .003]
            return tidy(done(b, end, {"Right": ([Piece(T["go"], T["look"], rest, seen, H, K, round_(b, arc), [0, .04, -.02], g.at, CARRY, (.05, .95)), Piece(T["look"] + .20, T["touch"], seen, q, K, G, [0, .03, .05], [0, .03, -.05], g.at, CARRY), Piece(T["touch"] + .3, T["touch"] + 1.1, q, r, G, G, spot=g.at, curve=ease), Piece(T["off"], T["see"], r, seen, G, K, [0, -.02, .07], [0, -.03, .02], g.at, CARRY), Piece(T["low"], T["back"], seen, rest, K, H, [-.06, -.02, .08], -round_(b, arc), g.at, CARRY)],
                                                [(0, g.shape), (T["look"] - .15, g.shape), (T["look"], g.over), (T["look"] + .15, g.lift), (T["look"] + .28, g.tap), (T["off"] - .10, g.tap), (T["off"] + .12, g.lift), (T["off"] + .32, g.over), (T["see"] - .05, g.shape), (end, g.shape)])},
                             [(0, (0, .14, 0)), (.12, (0, .18, 0)), (.45, ("at", seen)), (1.40, ("at", seen)), (1.80, (0, .08, .02)), (2.2, (.02, .06, .03)), (2.5, (.05, .12, .04)), (2.8, (.04, .03, .02)), (3.1, (-.03, .10, .01)), (3.45, (-.04, .02, .03)), (3.8, (.02, .11, .04)), (4.1, (.02, .05, .02)), (4.5, ("at", seen)), (5.2, ("at", seen)), (5.4, (0, .16, .04)), (5.8, ("at", ahead)), (end, (0, .14, 0))], low_, elbow=elbow, twist=.08, hips=.04), b)
        c = grown(make, [("talk", T["touch"] + .15, "Right", g.at + g.turn @ low, at)], quick=quick); _, W = with_hand(b, c, "Right", g); c["face"] = felt(end, jawOpen=talk((2.10, 3.10), (3.30, 4.00)), browInnerUp=[(0, 0), (2.35, 0), (2.65, .4), (3.15, 0), (end, 0)], mouthSmile=[(0, 0), (3.7, .05), (4.2, .35), (5.0, .3), (5.6, .55), (end, 0)]); c["apart"] = c.get("apart", 0) + .4 * lofty(b, c, ("Right",)); return with_phone(b, c, g, end, T, {"its end before the mouth": [2.2, c["missed"]["talk"]]}, off_by(W, S, T["touch"], T["off"]), 15)
    return chosen([(a, y, d) for a in (.9, 1.1) for y in (.0, .3) for d in (-.2, .05, .30)], one, ("Right",), T["go"], T["back"])


def ear_lies(lean, turn, off=.03):
    """How a phone lies at the right ear: its lower end so far to the front, its glass turned so far to the back, the lower end so far off the cheek."""
    up = unit([np.sin(off), np.cos(lean), -np.sin(lean)]); y = np.array([np.cos(turn), 0, -np.sin(turn)]); return grip.axes(y=unit(y - (y @ up) * up), z=-up)


def ear_side(b, S):
    """A phone laid at the right side of the head: its upper end at the ear, its lower one on the way to the mouth, just off hair and skin."""
    n, up = S[:, 1], -S[:, 2]; head = b.points[(b.strong == "Head") & (b.points[:, 0] < 0)]; skin = b.points[(b.strong == "Head") & (b.part == "skin")]; q = skin[abs(skin[:, 1] - b.mouth[1] - .08) < .03]; ear = np.array([0, b.mouth[1] + .038, q[:, 2].min() + .38 * np.ptp(q[:, 2])])
    at = ear - up * (PHONE[2] / 2 - .031); w, t, h = np.array(PHONE) / 2; x = (head - at) @ S; on = (abs(x[:, 0]) < w + .002) & (abs(x[:, 2]) < h + .002); hair = (b.part[(b.strong == "Head") & (b.points[:, 0] < 0)] == "hair") & on; firm = on & ~hair; return at - n * (max(float(-x[firm, 1].min()), float(-x[hair, 1].min(initial=9)) - HAIR) + t + .002)


def phone_call(b):
    """Takes the phone up, sees who it is, has it at the ear, talks and listens with small nods, the phone going with the head and the other hand with the words, takes it down and looks at it."""
    T = {"go": .25, "see": 1.00, "touch": 1.75, "off": 4.60, "again": 5.20, "back": 5.95, "end": 6.3}; end = T["end"]; eyes = eyes_of(b); held = before(b, 0, .42, .15); n = int(round(end * FPS)) + 1; ts = np.arange(n) / FPS; ways = {}; hang, L = hanging(b, "Left"); word = b.at("LeftArm") + np.array([.03, -.40, .52]) * b.reach * [1 / b.reach, 1, 1]; word[2] = max(word[2], b.front(word[1]) + .04); say, M = word + [.045, .035, .02], frame([-.30, .30, 1], [-.75, .65, .10]); N = frame([.05, .22, 1], [-.35, .95, .0])
    other = ([Piece(1.85, 2.55, hang, word, L, M, round_(b, (.02, .10, .06), -1), [0, .05, .02], curve=CARRY), Piece(2.55, 2.98, word, say, M, N, [0, .02, .02], [.02, 0, 0], curve=EASE), Piece(2.95, 3.40, say, word + [.01, .005, 0], N, M, curve=EASE), Piece(3.70, 4.70, word + [.01, .005, 0], hang, M, L, [.03, -.02, .02], -round_(b, (.02, .10, .06), -1), curve=CARRY)], [(0, "loose"), (2.0, "loose"), (2.6, "open"), (3.0, "wide"), (3.5, "open"), (4.2, "loose"), (end, "loose")])

    def one(slant, lean, turn, how, quick=False):
        elbow, arc = how; up = round_(b, arc); elbow = (.40 + 3 * elbow, -1, -.7); g = phone_grip(b, slant, low=.034); rest, H = at_side(b, g); seen = b.before(-.09 - .3 * b.belly(), .80 + .3 * b.belly(), .15 + .30 * b.belly()); K = shown(seen, eyes) @ g.turn.T; edge = along_back(b, g); key = (lean, turn); S = ear_lies(lean, turn); at = ear_side(b, S); still = (np.tile(at, (n, 1)), np.tile(S, (n, 1, 1)), np.zeros((n, 3))); ways.setdefault((slant, *key), still)

        def make(low, off):
            p, W, more = ways[(slant, *key)]; F = W @ g.turn.T; w = p + more + off["ear"] - F @ g.at; i, j = (int(round(T[x] * FPS)) for x in ("touch", "off"))
            return tidy(besides(lambda: done(b, end, {"Right": ([Piece(T["go"], T["see"], rest, seen, H, K, up, [0, .05, -.01], g.at, CARRY, (.0, .9)), Piece(T["see"] + .08, T["touch"], seen - K @ g.at, w[i], K, F[i], [-.04, .03, .02], [.10, .02, -.05], curve=EASE), Riding(T["touch"], T["off"], w, F), Piece(T["off"], T["again"], w[j], seen - K @ g.at, F[j], K, [-.14, -.02, .10], [.04, -.03, -.02], curve=EASE), Piece(T["again"] + .08, T["back"], seen, rest, K, H, [0, -.05, .01], -up, g.at, CARRY, (.1, 1))],
                                                [(0, g.shape), (T["see"] - .05, g.shape), (T["see"] + .05, g.over), (T["see"] + .17, g.out), (T["see"] + .27, g.off), (T["see"] + .36, g.near), (T["see"] + .46, edge), (T["off"] + .20, edge), (T["off"] + .30, g.near), (T["off"] + .39, g.off), (T["off"] + .50, g.out), (T["again"] + .15, g.over), (T["again"] + .28, g.shape), (end, g.shape)])},

                             [(0, (0, .14, 0)), (.15, (0, .20, 0)), (.45, ("at", seen)), (1.02, ("at", seen)), (1.5, (.02, .04, .07)), (2.0, (.05, .09, .07)), (2.3, (.06, .03, .06)), (2.8, (.12, .05, .08)), (3.2, (.08, .11, .07)), (3.5, (.05, .04, .05)), (4.1, (.04, .08, .04)), (4.5, (.03, .05, .04)), (5.3, ("at", seen)), (5.65, (0, .20, .01)), (end, (0, .14, 0))], low, elbow=elbow, twist=.08, hips=.04), b, end, "Left", other, (T["touch"], T["off"], (.25 + 3 * how[0], -.8, 1.0))), b)
        for go in range(1 if quick else 10):  # the phone goes where the head has gone, and lies there as the wrist can have it
            c = grown(make, [("ear", T["touch"] + .3, "Right", g.at, ways[(slant, *key)][0][int((T["touch"] + .3) * FPS)])], quick=quick); R = c["world"]["Head"] @ b.world[b.of["Head"]].T; p = c["places"]["Head"] + np.einsum("tij,j->ti", R, at - b.at("Head")); x, y = int(T["touch"] * FPS), int(T["off"] * FPS); short = p - with_hand(b, c, "Right", g)[0]; short[:x], short[y:] = short[x], short[y - 1]; more = ways[(slant, *key)][2] + short; gone = float(np.linalg.norm(short, axis=1).max()); goal = p, R @ S
            turned = R[x:y].transpose(0, 2, 1) @ with_hand(b, c, "Right", g)[1][x:y]; off = float(np.degrees(Rotation.from_matrix(turned @ S.T).magnitude()).max())
            if quick or gone < .001 and off < 4:
                break
            if 3 < off < 35 and go < 6 and np.degrees(Rotation.from_matrix(S @ ear_lies(lean, turn).T).magnitude()) < 30:
                S = Rotation.from_matrix(turned).mean().as_matrix(); at = ear_side(b, S); goal = c["places"]["Head"] + np.einsum("tij,j->ti", R, at - b.at("Head")), R @ S; more = np.zeros((n, 3))
            ways[(slant, *key)] = (*goal, more)
        p, W = with_hand(b, c, "Right", g); c["face"] = felt(end, jawOpen=talk((1.75, 3.05), (3.75, 4.35)), mouthSmile=[(0, 0), (1.4, .05), (1.8, .35), (3.2, .25), (3.6, .55), (4.4, .5), (5.4, .15), (end, 0)], browInnerUp=[(0, 0), (2.4, 0), (2.8, .5), (3.2, .1), (end, 0)]); c = with_phone(b, c, g, end, T, {"phone at the ear": [3.0, round(1000 * gone, 1)]}, max(off, float(np.degrees(Rotation.from_matrix(S @ ear_lies(lean, turn).T).magnitude()))), 28); c["leans"] += [0 if quick else round(max(0, in_body(b, c, "phone", "Right", 1.1, 5.0) - .6), 1), 0 if quick else round(max(0, 1000 * gone - 1.5), 1)]; return c
    return chosen([(a, l, t) for a in (.35,) for l in (.5, .7, 1.0) for t in (.1, .25)], one, ("Right", "Left"), T["go"], T["back"])


def selfie(b):
    """Takes the phone out to the length of the arm, near the height of the eyes, puts the head to one side, smiles, two fingers up beside the face, presses with the thumb, twice, and looks at the picture."""
    T = {"go": .35, "touch": 1.40, "tap": 2.25, "again": 3.05, "off": 3.55, "see": 4.35, "low": 5.10, "back": 5.75, "end": 6.1}; end = T["end"]; eyes = eyes_of(b); held = before(b, 0, .42, .15); seen = b.before(-.09 - .6 * b.belly(), .78 + .5 * b.belly(), .16 + .1 * b.belly()); ahead = np.array([.03, b.high + .13, 1.6]); ease = np.linspace(0, 1, 17) ** 2 * (3 - 2 * np.linspace(0, 1, 17)); hang, L = hanging(b, "Left"); up = b.at("LeftArm") + np.array([.085, -.17 * b.reach, .42 * b.reach]); V = frame([-.10, 1, .12], [-.10, -.12, 1])

    def one(slant, x, y, roll, how, quick=False):
        elbow, arc = how; g = phone_grip(b, slant); rest, H = at_side(b, g); rise = eyes[1] + y - b.at("RightArm")[1]; at = b.at("RightArm") + [0, rise, 0] + unit([x, 0, 1.0]) * np.sqrt(max(.01, (.95 * b.reach + .09) ** 2 - rise ** 2)); S = shown(at, eyes, 0, -.05, roll); F = S @ g.turn.T; K = shown(seen, eyes) @ g.turn.T; nearer = at + unit(eyes - at) * .012 + [0, .010, 0]

        def make(low, off):
            q, r = at + off["out"], nearer + off["out"]
            return tidy(done(b, end, {"Right": ([Piece(T["go"], T["touch"], rest, q, H, F, round_(b, arc), [0, .03, .06], g.at, CARRY, (.05, .92)), Piece(T["touch"] + .1, T["tap"] - .15, q, r, F, F, spot=g.at, curve=ease), Piece(T["tap"] + .25, T["again"] - .1, r, q, F, F, spot=g.at, curve=ease), Piece(T["off"], T["see"], q, seen, F, K, [0, .01, -.05], [0, -.03, -.05], g.at, CARRY), Piece(T["low"], T["back"], seen, rest, K, H, [0, -.02, .03], -round_(b, arc), g.at, CARRY)],
                                                [(0, g.shape), (T["touch"] - .25, g.shape), (T["touch"] - .10, g.over), (T["touch"] + .15, g.lift)] + [y_ for x_ in ("tap", "again") for y_ in ((T[x_] - .12, g.lift), (T[x_], g.tap), (T[x_] + .08, g.tap), (T[x_] + .25, g.lift))] + [(T["off"] + .25, g.over), (T["off"] + .4, g.shape), (end, g.shape)]),
                                      "Left": ([Piece(.75, 1.70, hang, up, L, V, round_(b, (.02, .16, .10), -1), [0, .10, -.02], curve=CARRY), Piece(2.45, 2.85, up, up + [-.012, .012, .010], V, about([0, 0, 1.0], np.array([.10]))[0] @ V, curve=EASE), Piece(3.40, 4.45, up + [-.012, .012, .010], hang, about([0, 0, 1.0], np.array([.10]))[0] @ V, L, [.01, -.05, .04], -round_(b, (.02, .16, .10), -1), curve=CARRY)], [(0, "loose"), (.95, "loose"), (1.55, PEACE), (3.45, PEACE), (4.0, "loose"), (end, "loose")])},
                             [(0, (0, .14, 0)), (.15, (0, .18, 0)), (.5, ("at", at, 0)), (1.3, ("at", at, .02)), (1.75, ("at", at, .16)), (2.45, ("at", at, .16)), (2.85, ("at", at, -.12)), (3.3, ("at", at, -.12)), (3.75, ("at", (at + seen) / 2, 0)), (4.3, ("at", seen, 0)), (4.9, ("at", seen, .05)), (5.35, ("at", ahead, 0)), (end, (0, .14, 0))], low, elbow=elbow, twist=.10, hips=.05), b)
        c = grown(make, [("out", T["touch"] + .05, "Right", g.at, at)], quick=quick); _, W = with_hand(b, c, "Right", g); c["face"] = felt(end, mouthSmile=[(0, 0), (.9, .10), (1.6, .85), (2.5, .90), (2.9, 1), (3.4, .95), (4.1, .35), (4.6, .60), (5.2, .5), (end, 0)], cheekSquint=[(0, 0), (1.0, 0), (1.7, .5), (3.4, .6), (4.0, .1), (end, 0)], browOuterUp=[(0, 0), (1.3, 0), (1.8, .35), (3.3, .4), (3.9, 0), (end, 0)]); return with_phone(b, c, g, end, T, {"phone held out": [1.5, c["missed"]["out"]]}, off_by(W, S, T["touch"] + .1, T["off"]), 8)
    return chosen([(a, x, y, r) for a in (1.1,) for x in (-.21,) for y in (.01,) for r in (-.15, -.30, -.45)], one, ("Right", "Left"), T["go"], T["back"])


def look_both_ways(b):
    """At the kerb: leans out a little and looks to the left, to the right, and to the left once more, the eyes first, then head, then trunk, the weight going along; then ahead, ready to go."""
    end = 5.0; far = lambda x, z: ("at", np.array([x, b.high + .10, z])); keys = [(0, 0), (.45, 0), (1.05, 1), (1.55, 1), (2.35, -1), (2.85, -1), (3.5, .85), (3.85, .85), (4.45, 0), (end, 0)]; much = [(t + .10 * (0 < t < end), v) for t, v in keys]; b.idle = {}
    look = [(0, (0, 0, 0)), (.25, (0, 0, 0)), (.85, (1.02, .02, -.03)), (1.50, (.98, .03, -.02)), (2.15, (-1.02, .02, .03)), (2.80, (-.98, .03, .02)), (3.35, (.92, .02, -.02)), (3.80, (.90, .03, -.02)), (4.25, (0, .05, 0)), (4.6, (0, -.01, 0)), (end, (0, 0, 0))]

    def make():
        c = weighed([(t, .75 * v) for t, v in much], lambda: shop.solve(b, end, {}, look=look, bend=[(0, 0), (.3, 0), (1.0, .13), (1.9, .10), (2.4, .14), (3.8, .12), (4.5, 0), (end, 0)], twist=[(t, .34 * v) for t, v in much], tilt=[(0, 0), (end, 0)], hips=[(0, (0, 0, 0)), (1.0, (0, -.004, .028)), (3.8, (0, -.004, .028)), (4.6, (0, 0, 0)), (end, (0, 0, 0))], seed=23), aside=.045, tilt=.045); c["body"] = b; return c
    c = make()
    for s in SIDES:
        for _ in range(3 if getattr(b, "worn", None) else 0):  # the arms hang clear of the trunk that turns
            ts, d, worst = shop.idle_by(b, c, s)
            if worst < .0008:
                break
            b.idle = {**b.idle, s: (ts, 2.2 * d + (np.interp(ts, *b.idle[s]) if s in b.idle else 0))}; c = make_idle(b, make)
    b.idle = {}; c["props"], c["marks"], c["met"], c["missed"], c["low"], c["at"] = {}, {"left": 1.0, "right": 2.3, "again": 3.5}, {}, {"none": 0.0}, .07, {s: hand_at(b, c, s) for s in SIDES}; c["into"] = round(shop.into(b, c, 9999), 1); return c


def make_idle(b, make):
    """The same with the hanging arms as far off as `idle` of the body says."""
    from toon_moves import Hand
    old = shop.solve

    def solve(b_, length, hands, **k):
        t = np.arange(int(round(length * FPS)) + 1) / FPS; return old(b_, length, {**{s: Hand([(0, None)], [(0, "loose")], aside=np.interp(t, *b.idle[s])) for s in b.idle}, **hands}, **k)
    shop.solve = solve
    try:
        return make()
    finally:
        shop.solve = old


class Carried:
    """A hand that has its place on a thing which goes its own way (`pieces`, as the thing's middle has them): both hands of one thing stay where they hold it."""

    def __init__(self, a, z, pieces, g, off=0):
        self.a, self.z, self.pieces, self.g, self.off = a, z, pieces, g, np.asarray(off, float)

    def at(self, t):
        p, R = path(self.pieces, np.clip(t, self.a, self.z)); F = R @ self.g.turn.T; return p + self.off - F @ self.g.at, F


def path(pieces, t):
    """Where the middle of a thing is that goes by pieces, and how it lies."""
    t = np.atleast_1d(np.asarray(t, float)); p, R = np.empty((len(t), 3)), np.empty((len(t), 3, 3))
    for i, x in enumerate(pieces):
        on = (t >= x.a - 1e-6) if i else np.ones(len(t), bool)
        if on.any():
            p[on], R[on] = x.at(t[on])
    return p, R


def off_body(b, p, R, size, room=.030):
    """Far enough ahead for a flat thing to keep off the trunk with all of its edge."""
    e = np.array([[x, 0, z] for x in np.linspace(-.5, .5, 5) for z in np.linspace(-.5, .5, 7)]) * np.array(size) @ R.T + p; return p + [0, 0, max(0, max(b.front(y) + room - z for _, y, z in e))]


def deep_in(b, c, name, size, side, step=2):
    """How deep (mm) a hand is in a flat thing at the worst picture, told by how far its skin comes through, whether or not it holds it."""
    s = grip.skin(b, side); far = grip.slab(size); p, F = c["at"][side]; q = np.array(c["props"][name]["track"], float); R = Rotation.from_quat(q[:, 3:]).as_matrix(); worst = 0.0
    for i in range(0, len(p), step):
        x = (s.posed(c["shape"][side][i]) @ F[i].T + p[i] - q[i, :3]) @ R[i]; worst = max(worst, -1000 * float(far(x).min()))
    return worst


def through(b, c, name, size, side, a, z):
    """How far (mm) a hand that works on the face of a flat thing comes into it, or out at its back, between two seconds: told from the face, as nothing thin shows it by its own depth."""
    s = grip.skin(b, side); w, t, h = np.array(size) / 2; p, F = c["at"][side]; q = np.array(c["props"][name]["track"], float); R = Rotation.from_quat(q[:, 3:]).as_matrix(); worst = -99.0
    for i in range(int(round(a * FPS)), int(round(z * FPS)) + 1):
        x = (s.posed(c["shape"][side][i]) @ F[i].T + p[i] - q[i, :3]) @ R[i]; on = (abs(x[:, 0]) < w) & (abs(x[:, 2]) < h); worst = max(worst, 1000 * float((t - x[on, 1]).max(initial=-.099)))
    return worst


MENU, LINES = (.290, .004, .210), (-.046, -.024, -.002, .020, .042, .064)  # open, and how far down its lines are
LETTERS = {"M": "10001 11011 10101 10001 10001", "E": "1111 1000 1110 1000 1111", "N": "1001 1101 1011 1001 1001", "U": "1001 1001 1001 1001 0110"}


def printed(word, size, y, high, color, thick=.0006):
    """Letters of little boxes on the under side of a flat thing, to be read from there. `size`: of one dot, `y`: how high they lie, `high`: where along it their middle is, `word`: (letters, where across)."""
    letters, across = word; rows = [LETTERS[c].split() for c in letters]; x = across + size * (sum(len(q[0]) + 1 for q in rows) - 1) / 2; out = []
    for q in rows:
        out += [things.box((size * n, thick, size), (x - size * (i + n / 2), y, high + size * (j - 2)), color) for j, line in enumerate(q) for i, n in runs(line)]; x -= size * (len(q[0]) + 1)
    return out


def runs(line):
    """Where the ones of a row begin, and how many follow each other."""
    return [(i, len(line[i:]) - len(line[i:].lstrip("1"))) for i, c in enumerate(line) if c == "1" and (not i or line[i - 1] == "0")]


def menu():
    """Two pages in a brown cover: a title, and what there is with its price; outside the word MENU in a frame, a plate below it, and on the other half a few lines."""
    w, t, h = MENU; y = t / 2; out = [things.box((w, t * .9, h), (0, -.0002, 0), "#6b3f2a")] + [things.box((w / 2 - .010, .0006, h - .014), (k * (w / 4 - .0015), y - .0001, 0), "#f6efdf") for k in (-1, 1)] + [things.box((.080, .0006, .012), (k * w / 4, y + .0003, -.078), "#a8462f") for k in (-1, 1)]
    for k in (-1, 1):
        for i, z in enumerate(LINES):
            n = (i * 7 + 2 * k) % 3; out += [things.box((.056 + .012 * n, .0006, .0046), (k * w / 4 - .024 + .006 * n, y + .0003, z), "#5a5148"), things.box((.020, .0006, .0046), (k * w / 4 + .046, y + .0003, z), "#a8462f"), things.box((.040, .0006, .0028), (k * w / 4 - .032, y + .0003, z + .009), "#b3a893")]
    y, gold, c = -t * .5 + .0001, "#ecd9a6", -w / 4; wide, tall = w / 2 - .030, h - .030; out += [things.box((wide, .0006, .0030), (c, y, k * tall / 2), gold) for k in (-1, 1)] + [things.box((.0030, .0006, tall), (c + k * wide / 2, y, 0), gold) for k in (-1, 1)] + [things.box((.0020, .0006, h), (0, y, 0), "#4a2a1b")]
    return out + printed(("MENU", c), .0046, y, -.042, gold) + [things.tube(.024, .0006, (c, y, .030), gold), things.tube(.018, .0008, (c, y, .030), "#6b3f2a"), things.tube(.012, .0010, (c, y, .030), "#a8462f")] + [things.box((x, .0006, .0040), (-c, y, z), gold) for x, z in ((.060, -.030), (.076, -.016), (.048, -.002), (.070, .012))]


POINT = ((.0, .10, .06), (1.25, 1.55, .85), (1.30, 1.58, .88), (1.32, 1.58, .88), (.3, .75, .8), (.35, .4), .6)


def read_menu(b):
    """Has the menu in both hands, lifts it to read, goes down the lines with a finger, stops at one, looks up to ask for it, and takes it in both hands again."""
    T = {"go": .30, "touch": 1.20, "free": 1.45, "line": 2.25, "stop": 3.20, "off": 4.05, "again": 4.90, "low": 5.10, "end": 6.0}; end = T["end"]; eyes = eyes_of(b); w, t, h = np.array(MENU) / 2; at = {"Right": (w - .030, h - .034), "Left": (.030 - w, h - .034)}; face = np.array([.05, b.high + .13, 1.5]); n = int(round(end * FPS)) + 1; ts = np.arange(n) / FPS; ease = np.linspace(0, 1, 17) ** 2 * (3 - 2 * np.linspace(0, 1, 17))
    s = grip.skin(b, "Right"); tips = s.posed(grip.flat(POINT))[s.of("Index")]

    def one(way, out, share, how, quick=False):
        dip = .65; share, back = share; out = out * min(1, b.reach / .46); elbow, arc = how; g = {k: edge_grip(b, MENU, at[k], (-SIDES[k] * -way[0] if k == "Left" else -way[0], -way[1]), k) for k in SIDES}; g["Right"] = copy.copy(g["Right"]); g["Right"].at = g["Right"].at + g["Right"].turn @ [0, .0014, 0]; low = b.before(0, share - .12, out); high = b.before(0, share, out); R0, R1 = shown(low, eyes, 0, back + .04), shown(high, eyes, 0, back); low, high = off_body(b, low, R0, MENU), off_body(b, high, R1, MENU); own = {}
        goes = [Piece(T["go"], T["touch"], low, high, R0, R1, [0, .03, .02], [0, .04, 0], curve=CARRY), Piece(T["low"], end - .15, high, low, R1, R0, [0, -.03, 0], [0, -.03, -.01], curve=CARRY)]; P = R1 @ frame([-.62, -.8 * dip, -.55], [-.10, -1, .30]); pad = tips[(tips @ (P.T @ -R1[:, 1])).argmax()]; page = lambda x, z, up=0.0: high + R1 @ np.array([x, t + .0008 + up, z])
        wide = g["Right"].shape.copy(); wide[12:15] += [.1, 0, .35]; wide[:12] *= .75

        way = [np.interp(np.interp(ts, *zip(*[(x, y) for i, (x0, x1) in enumerate(((T["line"] + .10, T["stop"] - .30), (T["stop"] - .30, T["stop"]))) for x, y in zip(np.linspace(x0, x1, 17), i + ease)])), (0, 1, 2), v) for v in ((.045, .015, .040), (LINES[1], LINES[2], LINES[3]))]; onto = np.stack([way[0], np.full(n, t + .0010), way[1]], 1); x0, x1 = int(T["line"] * FPS), int(T["off"] * FPS)

        def make(low_, off):
            Fs = (own["W"] if own else np.tile(R1, (n, 1, 1))) @ R1.T @ P; ws = (own["p0"] if own else np.tile(high, (n, 1))) + np.einsum("tij,tj->ti", own["W"] if own else np.tile(R1, (n, 1, 1)), onto) - Fs @ pad + (own["fine"] if own else off["line"]); rides = lambda a_, z_: Riding(a_, z_, own["p"] - own["F"] @ g["Right"].at, own["F"]) if own else Carried(a_, z_, goes, g["Right"], off["right"]); let = T["free"] + .10; hold = rides(0, let); a, F0 = (x[0] for x in hold.at(np.array([let]))); H = rides(T["again"], end); z, F1 = (x[0] for x in H.at(np.array([T["again"]]))); clear = R1 @ np.array([.088, -.003, .060])
            return tidy(shop.done(b, end, {"Left": ([Carried(0, end, goes, g["Left"], off["left"])], [(0, g["Left"].shape), (end, g["Left"].shape)]),
                                      "Right": ([hold, Piece(let, T["line"], a, ws[x0], F0, Fs[x0], clear, R1 @ [-.01, -.045, 0], curve=CARRY, when=(.15, .9)), Riding(T["line"], T["off"], ws, Fs), Piece(T["off"], T["again"], ws[x1], z, Fs[x1], F1, R1 @ [.12, .045, .04], -1.4 * clear, curve=CARRY, when=(.05, .75)), H],
                                                [(0, g["Right"].shape), (T["free"] - .15, g["Right"].shape), (T["free"] + .10, wide), (T["free"] + .28, wide), (T["free"] + .55, POINT), (T["off"] + .15, POINT), (T["again"] - .30, wide), (T["again"] + .03, wide), (T["again"] + .26, g["Right"].shape), (end, g["Right"].shape)])},
                             [(0, (0, .20, 0)), (.15, (0, .22, 0)), (.6, ("at", high)), (1.5, ("at", page(.0, -.08))), (2.2, ("at", page(.03, LINES[1]))), (2.8, ("at", page(.03, LINES[2]))), (3.3, ("at", page(.03, LINES[3]))), (3.45, ("at", page(.03, LINES[3]))), (3.80, ("at", face, .05)), (4.45, ("at", face, .03)), (4.95, ("at", high)), (5.4, ("at", high)), (end, (0, .20, 0))], low_, elbow=elbow, twist=.05, hips=.05, after=.05), b, ("Left", "Right"))
        more = np.zeros((n, 3)); on = np.r_[0:int(T["free"] * FPS), int((T["again"] + .10) * FPS):n]
        best = None
        for turn_ in range(1 if quick else 12):  # the right hand goes where the left one really has the menu; the best round is kept, as they can sway about it
            c = grown(make, [("left", T["touch"] + .3, "Left", g["Left"].at, high), *([] if own else [("right", T["touch"] + .1, "Right", g["Right"].at, high), ("line", T["line"] + .06, "Right", pad, page(.045, LINES[1]))])], quick=quick); p, W = with_hand(b, c, "Left", g["Left"]); q, Q = with_hand(b, c, "Right", g["Right"]); u, U = c["at"]["Right"]; miss = p + np.einsum("tij,tj->ti", W, onto) - u - U @ pad; worst = float(np.linalg.norm(miss, axis=1)[x0:x1 + 1].max())
            apart = float(np.linalg.norm(q - p, axis=1)[on].max()); best = (worst + apart / 2, c, p, W, q, Q, worst) if quick or best is None or turn_ and worst + apart / 2 < best[0] else best
            if quick or turn_ and apart < .0015 and worst < .0006:
                break
            miss[:x0], miss[x1:] = miss[x0].copy(), miss[x1].copy(); own["fine"] = own.get("fine", 0) + gaussian_filter1d(miss, 1.0, axis=0, mode="nearest") if own else c["off"]["line"] + miss
            if own:
                gone = p - q; x, y, z = (int(k * FPS) for k in (T["free"], T["stop"], T["again"] + .10)); gone[x:y], gone[y:z] = gone[x - 1].copy(), gone[z].copy(); more = more + gone
            own.update(p0=p, W=W, p=p + more, F=W @ g["Right"].turn.T)
        _, c, p, W, q, Q, worst = best
        c["props"] = {"menu": {"pieces": menu(), "track": things.rows(p, W), "flat": MENU, "held": [[0, end, "left"]]}}
        c["apart"] = round(1000 * float(np.linalg.norm(q - p, axis=1)[on].max()), 1); c["turned"] = round(float(np.degrees(Rotation.from_matrix(np.einsum("tij,tkj->tik", W[on], Q[on])).magnitude()).max()), 1)
        h = c["places"]; aside = max(float(np.degrees(np.arcsin(np.abs(unit(h[k + "ForeArm"] - h[k + "Arm"])[int(T["free"] * FPS):int(T["free"] * FPS) + 17, 0]))).max()) for k in SIDES)  # an elbow hangs, and does not stand off like a wing
        c["far"] = grip.leaf(grip.skin(b, "Left"), MENU, np.zeros(3), np.eye(3)); c["grips"] = [("Left", "menu", g["Left"], 0, end)]; c["marks"] = T; c["face"] = felt(end, eyeLookDown=[(0, .5), (.15, .5), (.5, .62), (3.45, .62), (3.70, 0), (4.55, 0), (4.85, .55), (end - .15, .5), (end, .5)]); c["leans"] = [0 if quick else round(max(0, c["apart"] - 1.5), 1), round(max(0, off_by(W, R1, T["touch"] + .1, T["low"]) - 12), 1), 0 if quick else round(max(0, deep_in(b, c, "menu", MENU, "Right") - 1.5), 1), round(max(0, through(b, c, "menu", MENU, "Right", T["line"], T["off"]) - .4), 1), 0 if quick else round(max(0, in_body(b, c, "menu", "Left", 0, end) - .6), 1), round(max(0, aside - 31.6) / 4, 1)]; c["missed"]["line"] = round(1000 * worst, 2); c["met"] = {"finger on the lines": [T["line"], c["missed"]["line"]], "through the page": [T["stop"], round(max(0, through(b, c, "menu", MENU, "Right", T["line"], T["off"])), 1)], "the right hand on it": [0, c["apart"]]}; return c
    return chosen([(w_, o, d) for w_ in ((.5, .87), (.7, .71)) for o in (.23, .28) for d in ((.64, .0),)], one, ("Left", "Right"), T["go"], end)


ORANGE = .036
BAG, STRAP = (.240, .240, .130), .165  # a cloth bag: how wide, how high, how deep; how far below the fist its rim is
HANDLES = .007


def orange(at=(0, 0, 0), color="#e8861c"):
    a = np.linspace(np.pi, 0, 11); return [things.lathe([(max(1e-5, ORANGE * np.sin(x)), ORANGE * np.cos(x)) for x in a], color, at, 16), things.tube(.0045, .003, (at[0], at[1] + ORANGE - .0008, at[2]), "#5c7a35")]


def carrier():
    """A cloth bag that hangs by both its handles, seen from where the hand has them: open between them, oranges in it."""
    w, h, d = BAG; t, c = .003, "#d8c7a0"; y = -STRAP - h / 2; strap = lambda k: things.pipe([[-.072, -STRAP - .030, k * d / 2], [-.064, -STRAP, k * d / 2], [-.045, -.075, k * .020], [-.030, -.012, k * .004], [0, 0, k * .003], [.030, -.012, k * .004], [.045, -.075, k * .020], [.064, -STRAP, k * d / 2], [.072, -STRAP - .030, k * d / 2]], .0042, "#8c6f45")
    return [things.box((w, h, t), (0, y, k * d / 2), c) for k in (-1, 1)] + [things.box((t, h, d), (k * w / 2, y, 0), "#cdbb92") for k in (-1, 1)] + [things.box((w, t, d), (0, -STRAP - h, 0), "#b9a77d"), strap(-1), strap(1), things.box((.11, .11, .0006), (0, y, d / 2 + .0019), "#4f8a5b")] + [q for x, z in ((-.072, .01), (.0, -.02), (.072, .012)) for q in orange((x, -STRAP - .125, z))] + [things.box((w - .006, .004, d - .006), (0, -STRAP - .150, 0), "#a39168")]


def crate(top):
    """Oranges heaped in an open crate."""
    w, d, h = .44, .30, .09; out = [things.box((w, .012, d), (0, .006, 0), "#b08a5a")] + [things.box((w, .030, .010), (0, y, k * d / 2), "#c19a68") for k in (-1, 1) for y in (.025, .070)] + [things.box((.010, .030, d), (k * w / 2, y, 0), "#c19a68") for k in (-1, 1) for y in (.025, .070)]
    r = ORANGE + .0004; return out + [q for i in range(5) for j in range(4) for q in orange(((2 * i - 4 + j % 2 - .5) * r, .012 + r, (j - 1.5) * 3 ** .5 * r))] + [q for x, k in ((-2.5, 0), (-1.5, 1), (-3.5, 1)) for q in orange((x * r, .012 + (1 + (8 / 3) ** .5) * r, (k - .5 + 1 / 3) * 3 ** .5 * r))]


def pick_fruit(b):
    """Looks over the crate, takes an orange, turns it before the eyes, and lets it down into the bag that the other hand holds open."""
    top = .90; near = max(b.front(top), b.front(top + .1)) + .05 + .3 * b.belly(); r = ORANGE + .0004; mid = np.array([-.31, top, near + .19]); spot = mid + [1.5 * r, .012 + (1 + (8 / 3) ** .5) * r, -3 ** .5 / 6 * r]; T = {"go": .40, "touch": 1.30, "lift": 1.60, "look": 2.35, "leave": 3.25, "down": 4.15, "off": 4.25, "back": 5.25, "end": 5.6}; end = T["end"]; hang, H = hanging(b); eyes = eyes_of(b); g = kept(b, "orange", lambda: grip.round_(b, "Right", ORANGE + .0015, .92)); wide, come = opened(b, "Right", g, (ORANGE, ORANGE, 2 * ORANGE))
    x = .205 + .5 * b.belly(); fist = np.array([x, b.high - .20, max(b.front(b.high - .5, .25), b.front(b.high - .6, .25)) + BAG[2] / 2 + .09]); hold = kept(b, "handles", lambda: grip.handle(b, "Left", HANDLES));
    def level_(at, d=None):
        """The fist with the handles level in it, in line with the forearm: as that is thought to come, or as it was seen to (`d`), the bag turning a little with it."""
        across = -.10 if d is None else float(np.clip(d[0] / d[2], -.40, .25)); d = forearm(b, "Left", at[None] - [0, 0, .09], .6)[0] if d is None else d; rise = float(np.clip(d[1] / np.hypot(d[0], d[2]), -.5, .7)); L = frame([across, rise, 1], [0, -1, rise]); y = L @ hold.turn[:, 1]; n = np.cross(y, [1.0 if y[0] > 0 else -1.0, 0, 0]); return about(n, np.array([np.arcsin(np.linalg.norm(n))]))[0] @ L

    L, ways = level_(fist), {}  # the handles lie level in the fist
    before_ = b.before(-.08, .70, .19); bust = max(0.0, max(b.front(b.high - x) for x in (.15, .22, .30)) - max(b.front(b.high - .5, .25), b.front(b.high - .6, .25)))  # the arm that goes across to the bag passes before it

    def one(yaw, steep, down, ahead, how, quick=False):
        elbow, arc = how; key = (yaw, steep, down, ahead, how); brought = fist + [-.19, .045 + min(.045, bust), .050 + ahead + bust]; rim = brought - [0, STRAP, 0]; put = rim + [-.060, .050, .0]; floor = rim[1] - .150 + .003 + ORANGE; Y = about(UP, np.array([yaw]))[0]; F = Y @ frame([0, -steep, 1], [0, -1, -steep]); G = frame([.45, .35, .8], [.55, .75, -.35]); K = about(G[:, 0], np.array([-.75]))[0] @ G; D = frame([.95, -down, .20], [-down, -1, 0.0])

        def make(low, off):
            L, M_ = ways.get(key) or (level_(fist), level_(brought)); p, q, m = spot + off["take"], before_, put + off["put"]; w = p - F @ g.at; last = m - D @ g.at; up = np.array([0, .10, 0])
            return tidy(done(b, end, {"Right": ([Piece(T["go"], T["touch"], hang, w, H, F, [-arc[0] - .3 * b.belly(), arc[1] + .06, arc[2]], F @ come * .10 + [0, -.05, 0], when=(.05, .70)), Piece(T["lift"], T["look"], p, q, F, G, up, [0, .02, -.05], g.at, CARRY, (.10, 1)), Piece(T["look"] + .12, T["leave"] - .12, q, q + [.012, .010, 0], G, K, [0, .004, 0], [0, .004, 0], spot=g.at, curve=soft(np.linspace(0, 1, 21))), Piece(T["leave"], T["down"], q + [.012, .010, 0], m, K, D, [-.02, .03, .02], [.07, -.03, 0], g.at, CARRY, (.05, .85)), Piece(T["off"], T["back"], last, hang, D, H, [-.10, .06, .0], [arc[0] + .3 * b.belly(), -arc[1] - .06, -arc[2]], curve=BACK, when=(.25, 1))],
                                                [(0, "loose"), (T["go"] + .1, "loose"), (T["go"] + .55, wide), (T["touch"] - .01, wide), (T["touch"] + .14, g.shape), (T["down"] + .02, g.shape), (T["off"] + .06, wide), (T["off"] + .30, wide), (T["off"] + .75, "loose"), (end, "loose")]),
                                      "Left": ([Piece(T["leave"] - .15, T["down"] - .10, fist + off["bag"], brought + off["near"], L, M_, [0, .01, .01], [0, 0, 0], hold.at), Piece(T["off"] + .10, T["back"] + .05, brought + off["near"], fist + off["bag"], M_, L, spot=hold.at)], [(0, hold.shape), (end, hold.shape)])},
                             [(0, (0, .05, 0)), (.12, (-.05, .10, 0)), (.45, ("at", spot)), (T["lift"], ("at", spot)), (1.95, ("at", before_)), (2.6, ("at", before_, .06)), (3.1, ("at", before_, .08)), (3.45, ("at", put)), (T["off"] + .25, ("at", put)), (4.9, (0, .06, .02)), (end, (0, .05, 0))], low, elbow=elbow, twist=.30, hips=.10, after=.08), b, ("Left", "Right"))
        seen = lambda c: [level_(at, unit(c["places"]["LeftHand"][i] - c["places"]["LeftForeArm"][i])) for at, i in ((fist, 60), (brought, int((T["down"] + .03) * FPS)))]
        for low in ((.12,) if quick else ()) * 2:  # the forearm comes otherwise than was thought: once more as it does
            ways[key] = seen(make(low, dict.fromkeys(("bag", "near", "take", "put"), np.zeros(3))))
        c = grown(make, [("bag", 2.5, "Left", hold.at, fist), ("near", T["down"] + .03, "Left", hold.at, brought), ("take", T["touch"] + .14, "Right", g.at, spot), ("put", T["down"] + .04, "Right", g.at, put)], quick=quick); a, z = T["touch"] + .14, T["down"] + .06; c["missed"].pop("bag"); p, W = shop.going(b, c, "Right", g, a, z); i = int(round(z * FPS)); late = np.maximum(0, np.arange(len(p) - i) - 1) / FPS; p[i:, 1] = np.maximum(floor, p[i, 1] - 4.9 * late ** 2); B, V = with_hand(b, c, "Left", hold); p[i:] += (B[i:] - B[i]) * soft(np.minimum(1, late / .12))[:, None]; tilt = V[:, :, 1]; level = float(np.degrees(np.arcsin(np.abs(tilt[:, 1]).max())))
        stand = {"pieces": [things.box((.47, .03, .42), (0, -.015, .21), "#7c5a3c"), things.box((.43, top - .03, .36), (0, -.03 - (top - .03) / 2, .22), "#4f7a58")] + [{**q, "points": (np.array(q["points"]) + [0, 0, mid[2] - near]).round(5).tolist()} for q in crate(top)], "track": things.rows([[mid[0], top, near]], np.eye(3))}
        c["props"] = {"orange": {"pieces": orange(), "track": things.rows(p, W), "held": [[a, z, "right"]]}, "bag": {"pieces": carrier(), "track": things.rows(B, about(UP, np.arctan2(-tilt[:, 2] * np.sign(tilt[:, 0]), abs(tilt[:, 0]))))}, "table": stand}; c["far"] = grip.ball(ORANGE); c["grips"] = [("Right", "orange", g, a, z)]; c["marks"] = T; c["leans"] = [round(max(0, level - 8), 1), 0 if quick else round(max(0, max(in_body(b, c, "bag", s, 0, end - .1) for s in SIDES) - .6), 1)]; c["apart"] = c.get("apart", 0) + .4 * lofty(b, c, ("Right",)); c["met"] = {"taken": [T["touch"], c["missed"]["take"]], "over the bag": [T["down"], c["missed"]["put"]]}; return c
    return chosen([(y, s_, r_, a_) for y in (-.3, .3) for s_ in (.1, .35) for r_ in (1.2, 2.2) for a_ in (.0, .05)], one, ("Right", "Left"), T["touch"], T["down"])


POLE = .0165


def pole_grip(b, side="Right"):
    """All four fingers round a thick bar and the thumb from the other side: the bar lies at the roots of the fingers, each of them goes over it and comes back behind it (`grip.handle` is for thin ones: here half of its fingers end beside the bar)."""
    s = grip.skin(b, side); k = s.sign; far0 = grip.bar(POLE); v = grip.flat(((0, 0, 0),) * 4 + ((.6, .55, .5), (.1, .3), .9)).copy(); rows = [[np.flatnonzero(s.of(f + j)) for j in "123"] for f in grip.FINGERS]; ways, skins = [], []
    for a, m, e in ((a, m, e) for a in np.arange(.1, 1.45, .10) for m in np.arange(.5, 1.75, .10) for e in (.30, .55, .85)):
        v[:12] = np.tile([a, m, e], 4); ways.append((a, m, e)); skins.append(s.posed(v))
    ways, skins = np.array(ways), np.array(skins); like = .15 * ((ways - [.8, 1.1, .6]) ** 2).sum(1); palm = skins[0][s.of("")]; sets = [[skins[:, r] for r in f] for f in rows]; best = None
    for slope in (-.15, 0.0, .15, .30):
        turn = grip.axes(y=[slope, 0, k], z=[1.0, 0, 0])
        for x in np.arange(b.knuckle - .030, b.knuckle + .021, .005):
            low = float(np.median(palm[:, 1])); at = np.array([x, low, 0.0])
            for _ in range(60):  # out of the palm till it just lies on it
                if far0((palm - at) @ turn).min() > -.0003:
                    break
                at[1] += .001
            for y in (0, .002, .004):
                c = at + [0, y, 0]; got, bad = [], 0.0
                for one, two, three in sets:
                    q = [(p - c) @ turn for p in (one, two, three)]; d = [far0(p).min(1) for p in q]; back = (three - c)[..., 1].mean(1); over = (two - c)[..., 0].mean(1); cost = sum(((np.maximum(0, x_ - .0008) / w) ** 2 + (np.minimum(0, x_ + .0002) / .0006) ** 2) for x_, w in zip(d, (.006, .003, .0025))) + (np.maximum(0, .8 * POLE - back) / .004) ** 2 + (np.maximum(0, .006 - over) / .004) ** 2 + like; i = int(cost.argmin()); got.append(i); bad += float(cost[i])
                if best is None or bad < best[0]:
                    best = (bad, c, turn, got)
    bad, at, turn, got = best; far = grip.placed(far0, at, turn)
    for g, f in enumerate(grip.FINGERS):  # the last of it by the outer joints, till the skin is on it
        on, base, least = s.of(f), ways[got[g]].copy(), 9
        for e in np.arange(-.16, .17, .02):
            for u in (-.04, 0, .04):
                v[3 * g:3 * g + 3] = base + [u, e, .6 * e]; d = float(far(s.posed(v))[on].min()); cost = abs(d - .0002) * (4 if d < 0 else 1) + .001 * abs(e) + .002 * abs(u)
                if cost < least:
                    least, good = cost, v[3 * g:3 * g + 3].copy()
        v[3 * g:3 * g + 3] = good
    p = s.posed(v); index = (p[s.of("Index2") | s.of("Index3")] - at) @ turn; root = (p[s.of("Thumb1")].mean(0) - at) @ turn; up = np.sign(root[1]) or 1.0; high = (index[:, 1] * up).max() * up + up * .004; aim = turn @ (np.array([0, high, 0])) + unit([-.35, 1.0, 0]) * POLE
    v = hugged(s, grip.oppose(s, v, far, at + aim, (.35, .6, .75, .2, .4)), at, turn, abs(((p[s.of("Index3")] - at) @ turn)[:, 1].mean())); g = grip.Grip(v, at, turn, far, grip.judged(s, v, far)); g.told["how"] = round(bad, 1); return g


def hugged(s, v, at, turn, index, room=.014):
    """The thumb closed round the same bar: all of its end near to it, as far round as it goes, and next to the index, whose end is `index` along the bar."""
    from scipy.spatial import cKDTree
    one = alone(s, s.of("Thumb")); end = s.of("Thumb3")[s.of("Thumb")]; rest = cKDTree(s.posed(v)[~s.of("Thumb")]); own = one.strong > s.bones.index(s.side + "HandThumb1"); v = v.copy(); was = v[12:17].copy(); best = None

    def cost(x):
        v[12:17] = x; p = one.posed(v); q = (p - at) @ turn; d = np.hypot(q[:, 0], q[:, 2]) - POLE; near = rest.query(p[own][::2])[0].min(); c = (p[end] - at).mean(0)
        return 3 * (max(0, -.0002 - d.min()) / .0008) ** 2 + (d[end].mean() / .006) ** 2 + ((d[end].min() - .0003) / .001) ** 2 + 1.5 * (max(0, .004 - near) / .0015) ** 2 + ((abs(q[end, 1].mean()) - index - room) / .006) ** 2 - 9 * np.arctan2(c[1], -c[0]) + 20 * (np.maximum(0, x[3:] - 1.25) ** 2 + np.maximum(0, -.1 - x[3:]) ** 2).sum() + 2 * (np.linalg.norm(x[:3]) - 1.05) ** 2 + .3 * ((x[3:] - .5) ** 2).sum()
    for start in (was, [.35, .6, .75, .2, .4], [.3, .1, .9, .6, 1.0], [.1, .3, .9, .9, .9]):
        r = minimize(cost, start, method="Nelder-Mead", options={"maxiter": 500}); best = r if best is None or r.fun < best.fun else best
    v[12:17] = best.x; return v


def swayed(call, hips, twist, tilt, feet, bend=None):
    """`call()` for somebody carried along: it goes round without a seam, the pelvis swings, the feet stand apart."""
    old = shop.solve

    def solve(b, length, hands, **k):
        k.update(hips=hips, twist=twist, tilt=tilt, **({"bend": [(t, v + dict(k["bend"]).get(t, 0)) for t, v in bend]} if bend else {})); return old(b, length, hands, loop=True, feet=feet, upright=True, **k)
    shop.solve = solve
    try:
        return call()
    finally:
        shop.solve = old


def closed(c, names, over=.6):
    """The last bit of the way round of these bones (all that begin so): the ends meet, however little they were apart."""
    t = np.array(c["times"]); w = soft((t - t[-1] + over) / over)[:, None]
    for n in [x for x in c["turns"] if x.startswith(names)]:
        q = Rotation.from_quat(c["turns"][n]); c["turns"][n] = (Rotation.from_rotvec((q[0] * q[-1].inv()).as_rotvec() * w) * q).as_quat().round(5).tolist()
    return c


def hold_bar(b):
    """In the bus: one hand on the upright pole, the feet apart, the body giving way as the bus rocks and brakes, the hand staying where it is, its thumb up. Goes round."""
    end = 6.0; k = 2 * np.pi / end; n = int(end * FPS) + 1; ts = np.arange(n) / FPS; place = np.array([b.at("RightArm")[0] - .10 - .2 * b.belly(), b.high - .06, b.at("RightArm")[2] + .66 * b.reach + .05]); give = min(1, b.reach / .46); ahead = np.array([.5, b.high + .10, 2.0])

    def jolt(at, rise=.20, fall=.75):
        """A push that comes at once and dies away with one swing back; round with the clip."""
        u = (ts - at) % end; return np.where(u < rise, soft(u / rise), np.exp(-(u - rise) / fall * 1.6) * np.cos((u - rise) / fall * 2.2) * soft((end - .3 - u) / .8))
    brake, off_, bump = jolt(1.5), jolt(4.3), jolt(3.1, .16, .45); x = .064 * np.cos(k * ts) + .034 * bump; z = .012 * np.cos(2 * k * ts) + .067 * brake - .050 * off_; hips = [(t, (give * u, -.004 - .018 * v, give * w)) for t, u, v, w in zip(ts, x, abs(brake) + abs(off_), z)]
    late = lambda v, by: np.interp((ts - by) % end, ts, v); twist = [(t, v) for t, v in zip(ts, .105 * np.cos(k * ts) + .14 * late(brake, .08) - .10 * late(off_, .08))]; tilt = [(t, v) for t, v in zip(ts, .066 * np.cos(k * ts) + .060 * late(bump, .06))]; nod = .12 * late(brake, .10) - .085 * late(off_, .10); hang, L = hanging(b, "Left"); arm = hang + np.stack([give * np.maximum(x, .3 * x) + .018 + .035 * late(abs(brake) + .6 * abs(off_), .12), .012 * abs(late(brake, .12)), .10 * late(brake, .16) - .06 * late(off_, .16) + .010 * np.sin(k * ts)], 1); arm = arm[0] + (arm - arm[0]) * soft(np.minimum(ts, end - ts) / .5)[:, None]; feet = {s: [(0, (.020 * m, -.05 * m), .10 * m)] for s, m in SIDES.items()}

    def one(yaw, low_, far, how, quick=False):
        elbow, arc = how; elbow = (.10 + 3 * elbow, -1, -.3); g = kept(b, "pole", lambda: pole_grip(b)); at = place + [0, -low_, far]; s = grip.skin(b, "Right"); q = s.posed(g.shape) @ g.turn[:, 1]; own = g.turn if q[s.of("Index2")].mean() > q[s.of("Pinky2")].mean() else g.turn * [-1, -1, 1]; ahead_ = about(UP, np.array([yaw]))[0] @ own.T; F = ahead_

        def make(low, off):
            w = at + off["pole"]; return tidy(swayed(lambda: done(b, end, {"Right": ([Piece(0, end, w, w, F, F, spot=g.at)], [(0, g.shape), (end, g.shape)]), "Left": ([Riding(0, end, arm, np.tile(L, (n, 1, 1)))], [(0, "loose"), (end, "loose")])}, [(0, (.16, .02, 0)), (1.3, (.16, .02, .02)), (1.75, (.10, .18, .02)), (2.15, (.30, .02, .02)), (2.9, (.32, .02, 0)), (3.5, (-.10, .04, -.03)), (4.3, (-.12, .02, -.02)), (4.6, (.05, -.05, 0)), (5.2, (.14, .05, 0)), (end, (.16, .02, 0))], low, elbow=elbow, after=.05), hips, twist, tilt, feet, list(zip(ts, nod))), b, ("Left", "Right"))
        c = grown(make, [("pole", 0.0, "Right", g.at, at)], quick=quick); closed(c, ("Left", "Right", "Neck", "Head")); p, W = with_hand(b, c, "Right", g); d = p - at; c["props"] = {"pole": {"pieces": [things.tube(POLE, 2.15, (0, 0, 0), "#d8b53a")], "track": things.rows([[at[0], 1.075, at[2]]] * len(p), np.eye(3)), "held": [[0, end, "right"]]}}; c["far"] = grip.bar(POLE); c["grips"] = []
        c["leans"] = [round(max(0, float(np.degrees(np.arccos(np.clip(abs(W[:, 1, 1]), -1, 1))).max()) - 1), 2), round(float(np.linalg.norm(d, axis=1).max()) * 1000 / 2, 2)]; c["marks"] = {"loop": end}; c["met"] = {"the hand stays": [0, round(1000 * float(np.linalg.norm(d, axis=1).max()), 1)]}; return c
    return chosen([(y, l, f) for y in (-.3, -.15, 0.0) for l in (.0, .05) for f in (0, .04)], one, ("Right", "Left"), 0, end)


PAD = .019  # how high the plate a card is laid on stands over the middle of the reader: the fingers under the card have room before it
READER = .27  # how far the reader leans to whoever comes (radians)


ARM, HUB = .50, np.array([-.07, -.24, .13])  # of the turnstile: how long an arm is, and where they turn, from the middle of the reader


def spokes(angle):
    """The way of the three arms, turned so far (radians) by who goes through: one lies across, the others hang aside; a third of a turn on, the next one lies across."""
    axis = unit([1.0, -1, 0]); return np.stack([about(axis, np.array([angle + k * 2 * np.pi / 3]))[0] @ [1.0, 0, 0] for k in range(3)])


def gate(c):
    """The turnstile of a bus or the metro: a post with the reader on it, and the hub of its three arms. `c`: the middle of the reader."""
    y = c[1]; back = about([1, 0, 0], np.array([-READER]))[0]; tip = lambda q: {**q, "points": (np.array(q["points"]) @ back.T).round(5).tolist()}
    return {"pieces": [tip(things.plate((.105, .016, .082), "#22262b", .010, (0, 0, -.008))), tip(things.plate((.084, PAD - .008, .052), "#39424a", .006, (0, .008 + (PAD - .008) / 2, -.025))), tip(things.box((.074, .001, .044), (0, PAD + .0002, -.025), "#2f8fd0")), tip(things.box((.085, .034, .068), (0, -.024, -.004), "#39424a")), things.box((.06, .05, .05), (0, -.056, .01), "#39424a"), things.box((.14, .022, .05), (-.05, -.070, .01), "#39424a"), things.box((.13, y - .10, .34), (-.162, -.10 - (y - .10) / 2, .13), "#5d6a73"), things.box((.14, .018, .36), (-.162, -.091, .13), "#aeb6bc"), things.tube(.045, .030, HUB - [.012, 0, 0], "#39424a", axis="x")], "track": things.rows([c], np.eye(3))}


BAR = .014  # how thick one of its arms is (radius)


def near_arms(cloud, hub, room=0.0):
    """Which turns are barred to an arm of the turnstile by the body with this skin: as [(from, to)] in radians, seen round the hub, for each bit of the arm all from the first skin to the last; `room`: so far off it keeps."""
    axis = unit([1.0, -1, 0]); u, v = (unit(q - (q @ axis) * axis) for q in (spokes(0.0)[0], spokes(np.pi / 2)[0])); q = np.asarray(cloud) - hub; q = q[(q ** 2).sum(1) < (ARM + .05) ** 2]; along, x, y = q @ axis, q @ u, q @ v; r = np.hypot(x, y); on = (r + along) / 2 ** .5; d = abs(r - along) / 2 ** .5; far = BAR + room; hit = (d < far) & (on > .045) & (on < ARM + far) & (r > 1e-6)
    turn, half = np.arctan2(y, x)[hit], np.arcsin(np.minimum(1, np.sqrt(far ** 2 - d[hit] ** 2) / r[hit]))
    if not hit.any():
        return np.zeros((0, 2))
    mid = np.arctan2(np.sin(turn).mean(), np.cos(turn).mean()); turn = mid + (turn - mid + np.pi) % (2 * np.pi) - np.pi; bit = (on[hit] / .02).astype(int); return np.array([((turn - half)[bit == i].min(), (turn + half)[bit == i].max()) for i in np.unique(bit)])


def arms_off(cloud, hub, angle):
    """How far (metres) the arms of the turnstile are off these points, nought where they touch."""
    q = np.asarray(cloud) - hub; q = q[(q ** 2).sum(1) < (ARM + .15) ** 2]; return min((float(np.linalg.norm(q - np.clip(q @ s, .045, ARM)[:, None] * s, axis=1).min()) for s in spokes(angle)), default=.15) - BAR if len(q) else .15


def barred(cloud, hub, g, room):
    """Which of these turns the arms of the turnstile, any of the three, cannot have for a body."""
    hit = np.zeros(len(g), bool)
    for lo, hi in near_arms(cloud, hub, room):
        for k in range(3):
            hit |= abs((g - k * 2 * np.pi / 3 - (lo + hi) / 2 + np.pi) % (2 * np.pi) - np.pi) < (hi - lo) / 2
    return hit


def pushed(clouds, hub, fast=.17):
    """How far the arms of a turnstile are turned (radians), picture by picture, by the body whose skin and clothes are `clouds`: never through any of it, no sooner than it is there, never back, no more than `fast` from picture to picture, a third of a turn in all; behind who went through it falls shut."""
    most = 2 * np.pi / 3; g = np.linspace(0, most, 81); steps = np.arange(int(fast / g[1]) + 1); lines = []
    for room, even in ((.006, 1.5), (.012, 1.5), (.018, 1.2), (.018, .8), (.010, .6)):  # what is made even may touch again: with more room then
        hit = np.array([barred(c, hub, g, room) for c in clouds]); shut = np.flatnonzero(hit[:, -1]); past = shut[-1] + 1 if len(shut) else 0; cost = 1e4 * hit + np.where(np.arange(len(hit))[:, None] < past, .02 * g, .10 * (most - g)); best, came = cost[0] + np.where(g > 0, 1e9, 0), []
        for row in cost[1:]:
            way = np.stack([np.concatenate([np.full(k, 1e9), best[:len(g) - k]]) + 1.2 * (k * g[1]) ** 2 for k in steps]); came.append(way.argmin(0)); best = way.min(0) + row
        k = [len(g) - 1]
        for row in came[::-1]:
            k.append(k[-1] - int(row[k[-1]]))
        line = np.maximum.accumulate(gaussian_filter1d(g[k[::-1]], even, mode="nearest")); lines.append((sum(bool(barred(c, hub, np.array([x]), .0005)[0]) for c, x in zip(clouds, line)), len(lines), line))
        if not lines[-1][0]:
            break
    return min(lines, key=lambda x: x[:2])[2]


def gone_through(b, clip, hub, a, z):
    """`pushed` by who goes through between two seconds, and how deep (mm) an arm comes into them all the same, over the whole movement."""
    import toon_clear as clear
    from toon_walk import soft as easy
    n = len(clip["times"]); t = np.arange(n) / FPS
    if not getattr(b, "worn", None):
        return 2 * np.pi / 3 * easy((t - a) / (z - a)), 0.0
    _, own, hips = clear.laid_out(b, clip); P, W = clear.walk(b, own, hips); w = b.worn; rows = np.flatnonzero(np.isin(w.part, ("skin", "top", "bottom", "worn", "shoes"))); clouds = [w.posed(P, W, i, rows) for i in range(n)]; i, j = int(a * FPS), min(n, int(z * FPS) + 1); line = np.zeros(n); line[i:j] = pushed(clouds[i:j], hub); line[j:] = line[j - 1]
    return line, max(0.0, -1000 * min(arms_off(c, hub, x) for c, x in zip(clouds, line)))


def travelled(call, pose):
    """`call()` for somebody who goes on meanwhile as `pose` (`toon_walk`) says: what the hands do is told as if they stood, legs and way are those of the pose, the trunk goes along with the steps."""
    import toon_moves
    old, foot = shop.solve, toon_moves.stepped; go = pose.hips * [1, 0, 1]; line = lambda v: list(zip(pose.t, v)); t = pose.t

    def solve(b, length, hands, **k):
        add = {w: line(track(list(k.pop(w)), t, .02)[:, 0] + .6 * pose.chest[:, i]) for i, w in enumerate(("twist", "bend", "tilt"))}; feet = {s: [(0, (0, 0), 0)] for s in SIDES}; told = iter([pose.feet["Left"], pose.feet["Right"]] * 2); toon_moves.stepped = lambda *_: (lambda f: (f[0] - go, f[1], f[2]))(next(told)); return old(b, length, hands, **add, feet=feet, upright=True, **k)
    shop.solve = solve
    try:
        c = call()
    finally:
        shop.solve, toon_moves.stepped = old, foot
    c["hips"] = (np.array(c["hips"]) + go).round(5).tolist(); c["places"] = {n: p + go for n, p in c["places"].items()}; c["at"] = {s: (p + go, F) for s, (p, F) in c["at"].items()}; return c


def turnstile(b):
    """Before the turnstile: looks at the reader beside the hip, lays the card flat on it, sees the light turn, takes the card back to the chest, looks ahead and goes through, the arm giving way before the hips, the next one coming up behind."""
    from toon_walk import Stand, moved
    g = kept(b, "card", lambda: grip.card(b, inside=.026)); H = about(UP, np.array([-.30]))[0] @ hanging(b)[1]; rest = hanging(b)[0] - [.018, 0, 0] + H @ g.at; y = 1.06; wide = b.side(.55, .97); front = max(b.front(y), b.front(y + .1)); c = np.array([-wide - .06, y, front + .165]); tilted = about([1, 0, 0], np.array([-READER]))[0]; n = tilted @ UP; over = c + tilted @ [.004, PAD + .0072, -.062]; held = b.before(-.15, .62, .15); held[1] = max(held[1], y + .13); T = {"go": .35, "touch": 1.25, "off": 1.95, "back": 2.65, "walk": 2.45, "end": 5.1}; end = T["end"]; ahead = np.array([.05, b.high + .10, 2.5]); hang, L = hanging(b, "Left")
    trunk = b.trunk[(b.trunk[:, 1] > .75) & (b.trunk[:, 1] < 1.0)]; far = c[2] + HUB[2] - float(trunk[:, 2].min()) + .07; aside = .05 + .1 * b.belly(); w0 = T["walk"]; stands = {"Left": [Stand(-1, w0, off=-.45, heel=.24), Stand(w0 + .46, w0 + 1.22, (max(.02, aside - .07), .52 * far), land=.16, off=-.40, flat=.10, heel=.22), Stand(w0 + 1.70, end + 1, (aside, far), land=.06, flat=.10)], "Right": [Stand(-1, w0 + .60, off=-.60, heel=.28), Stand(w0 + 1.12, end + 1, (aside, far), land=.18, flat=.12)]}
    worn, b.worn = getattr(b, "worn", None), None
    try:
        pose = moved(b, end, stands, [(0, 0), (w0 - .35, 0), (w0 + .02, -.85), (w0 + .30, -.45), (w0 + .66, .80), (w0 + .90, .35), (w0 + 1.30, -.80), (w0 + 1.55, -.55), (w0 + 2.05, 0), (end, 0)], [(0, 0), (end, 0)], ahead=.05)["pose"]
    finally:
        b.worn = worn

    def one(yaw, x, how, quick=False):
        from toon_moves import lies
        elbow, arc = how; R, Q = about(UP, np.array([yaw, .8 * yaw])); F, G = Q @ lies([.10, 1, 0], [0, .10, 1]) @ g.turn.T, lies(n, R @ [0, 0, 1.0]) @ g.turn.T; edge = np.array([x, -grip.CARD[1] / 2, -.009]); swing = [Piece(w0 - .40, w0 + .45, hang, hang + [.016, .012, -.05], L, L, curve=EASE), Piece(w0 + .45, w0 + 1.1, hang + [.016, .012, -.05], hang + [.016, .02, .07], L, L, curve=EASE), Piece(w0 + 1.1, w0 + 1.7, hang + [.016, .02, .07], hang + [.016, .006, -.025], L, L, curve=EASE), Piece(w0 + 1.7, w0 + 2.3, hang + [.016, .006, -.025], hang, L, L, curve=EASE)]

        def make(low, off):
            q = over + off["tap"] - G @ g.turn @ edge; near = q + n * .004
            return travelled(lambda: tidy(done(b, end, {"Right": ([Piece(T["go"], T["touch"], rest, q, H, G, [-.02 - arc[0] - .3 * b.belly(), .05 + .5 * arc[1], .04 + .2 * arc[2]], tilted @ [0, -.12, .10], g.at, CARRY, (.05, .85)), Piece(T["off"], T["back"], q, held, G, F, n * .06, [.01, -.01, -.05], g.at, CARRY), Piece(w0 + 1.0, w0 + 1.95, held, rest, F, H, [-.03, -.01, .05], [.02 + arc[0] + .3 * b.belly(), -.05 - .3 * arc[1], -.03], g.at, CARRY)], [(0, g.shape), (end, g.shape)]), "Left": (swing, [(0, "loose"), (end, "loose")])},
                             [(0, (0, .08, 0)), (.10, (0, .06, 0)), (.40, ("at", c)), (1.55, ("at", c)), (1.90, ("at", c)), (2.25, ("at", ahead)), (2.75, ("at", c + [.25, -.25, .15])), (3.05, ("at", c + [.25, -.25, .15])), (3.45, ("at", ahead)), (end, (0, .08, 0))], low, elbow=elbow, twist=.25, hips=.05), b, ("Left", "Right")), pose)
        c_ = grown(make, [("tap", (T["touch"] + T["off"]) / 2, "Right", g.at + g.turn @ edge, over)], quick=quick); p, W = with_hand(b, c_, "Right", g); m = slice(int(T["touch"] * FPS) + 2, int(T["off"] * FPS)); flat = float(np.degrees(np.arccos(np.clip(W[m, :, 1] @ n, -1, 1))).max()); lit = int(1.62 * FPS); lamp = np.where(np.arange(len(p))[:, None] < lit, c - n * .02, c); c_["props"] = {"card": {"pieces": things.card(), "track": things.rows(p, W), "held": [[0, end, "right"]]}, "machine": gate(c), "lamp": {"pieces": [things.box((.060, .0012, .012), (0, .0086, .016), "#48c774")], "track": things.rows(lamp, tilted)}}
        hub = c + HUB; turned, inside = (np.zeros(len(p)), 0.0) if quick else gone_through(b, c_, hub, w0, end - .3); R0 = np.array([np.linalg.lstsq(spokes(0.0), spokes(x), rcond=None)[0].T for x in turned]); c_["props"]["arms"] = {"pieces": [things.pipe([s * .02, s * ARM / 2, s * ARM], .014, "#cfd4d8", 12) for s in spokes(0.0)], "track": things.rows(np.tile(hub, (len(p), 1)), R0)}; c_["turned_by"] = turned; c_["stands"] = {s: [(x.a + x.flat, x.z - x.heel) for x in v] for s, v in stands.items()}; c_["went"] = [round(float(aside), 4), round(float(far), 4)]
        c_["leans"] = [round(max(0, flat - 6) / 2, 1), 0 if quick else round(max(0, inside - 2) / 4, 1)]; c_["far"] = grip.leaf(grip.skin(b, "Right"), grip.CARD, np.zeros(3), np.eye(3)); c_["grips"] = [("Right", "card", g, 0, end)]; c_["marks"] = T; c_["met"] = {"card on the reader": [1.6, c_["missed"]["tap"]]}; c_["laid_off"], c_["arm_in"] = round(flat, 1), round(inside, 1); return c_
    return chosen([(y_, x) for y_ in (-.2, .2, .6) for x in (-.012, .012)], one, ("Right", "Left"), T["go"], T["back"])


shop.KEPT = (*shop.KEPT, "face", "went")


def also():
    """`toon_sure` learns what our things are."""
    import toon_sure as sure
    sure.FAR.update(orange=grip.ball(ORANGE), pole=grip.bar(POLE))


also()


def looked(worn, clip):
    """`toon_day.looked`; of who goes through something it is not asked that the feet stay, but that each stays while it carries."""
    told, wrong = LOOKED(worn, clip)
    if "went" in clip and "turned_by" in clip:
        slip = told["feet"] = round(1000 * slipped(clip), 2); wrong = [w for w in wrong if not w.startswith(("feet", "knee", "pelvis"))] + ([f"feet slip {slip}"] if slip > 2 else [])
    return told, wrong


def slipped(clip):
    """How far (metres) a foot goes while it lies flat, by the stands it was told."""
    t = np.arange(len(clip["times"])) / FPS; return max(float(np.ptp(clip["places"][s + "Foot"][(t > a + .02) & (t < z - .02)][:, [0, 2]], axis=0).max()) for s, rows in clip["stands"].items() for a, z in rows if ((t > a + .02) & (t < z - .02)).any())


LOOKED = toon_day.looked
OUTING = {"parleReadMenu": read_menu, "parlePickFruit": pick_fruit, "parleHoldBar": hold_bar, "parleTurnstile": turnstile, "parleVoiceNote": voice_note, "parlePhoneCall": phone_call, "parleSelfie": selfie, "parleLookBothWays": look_both_ways, "parleEat": eat, "parlePixScan": pix_scan}

if __name__ == "__main__":
    toon_day.looked = looked; toon_day.main(sys.argv[1:], OUTING)
