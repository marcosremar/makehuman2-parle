"""
How a hand holds a thing, worked out on the hand of each person: the fingers close joint by joint until their own skin lies on the thing, the thumb goes to the
other side of it, and the thing lies where the palm and the fingers have it.

Axes of a hand: along the fingers, out of the palm, and `across`, which is their cross; towards the thumb that is + in a right hand and - in a left one, so
everything here is told for a right hand and the left one is its mirror (`sign`). Things have their own axes: a card or a note lies in x (short) and z (long), y is
through it; a cup or a handle stands along y. Metres, radians.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

FINGERS = ("Index", "Middle", "Ring", "Pinky")
WIDE = 27  # numbers in a shape of the hand
TOUCH = .0022  # nearer than this to the thing a finger touches it


def unit(v):
    v = np.asarray(v, float); return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def turned(axis, angle):
    return Rotation.from_rotvec(unit(axis) * np.asarray(angle, float)[..., None]).as_matrix()


def flat(shape):
    """A shape of the hand as 18 numbers: the bends of the four fingers at three joints, where the thumb points (to the index, along the fingers, out of the palm), its two bends, and how far the fingers lie together (0 to 1; above it they lean on each other). Nine more, nought unless a grip needs them: how far each finger leans over (round its own length) and turns aside, both towards the thumb, and how far the thumb is rolled."""
    v = shape if isinstance(shape, np.ndarray) else np.concatenate([np.ravel(shape[:4]), shape[4], shape[5], [shape[6] if len(shape) > 6 else 0.0]])
    return v if v.shape[-1] == WIDE else np.concatenate([v, np.zeros(v.shape[:-1] + (WIDE - v.shape[-1],))], -1)


def digits(body, side, v):
    """The turns of the bones of the fingers for shapes `v` (frames, WIDE), in the axes the body stands in: {bone: (frames, 3, 3)}."""
    v = flat(np.atleast_2d(v)); k = 1.0 if side == "Right" else -1.0; H = body.hand[side]; n = H[:, 1]; out = {}; at = lambda b: body.at(f"{side}Hand{b}"); plane = lambda d: unit(d - (d @ n) * n); mid = plane(at("Middle3") - at("Middle1"))
    for g, f in enumerate(FINGERS):
        d = plane(at(f + "3") - at(f + "1")); aside = np.arctan2(np.cross(d, mid) @ n, d @ mid); lay = turned(n, aside * np.minimum(v[:, 17], 1) - k * v[:, 22 + g]); axis = np.einsum("tij,j->ti", lay, np.cross(d, n)); bend = np.zeros(len(v)); near = turned(d, -np.maximum(v[:, 17] - 1, 0) * ((at(f + "1") - at("Middle1")) @ np.cross(d, n)) / .05 + k * v[:, 18 + g])  # above 1: bent fingers lean on each other, as in a fist
        for j in range(3):
            bend = bend + v[:, 3 * g + j]; out[f"{side}Hand{f}{j + 1}"] = near @ turned(axis, bend) @ lay
    index = unit(at("Index1") - at("Pinky1")); lies = unit(at("Thumb2") - at("Thumb1")); aim = unit(v[:, 12:13] * index + v[:, 13:14] * H[:, 0] + v[:, 14:15] * n); ax = np.cross(lies, aim); size = np.linalg.norm(ax, axis=1)
    to = Rotation.from_rotvec(unit(ax) * np.arctan2(size, aim @ lies)[:, None]).as_matrix(); fold = unit(np.cross(aim, n - index)); roll = Rotation.from_rotvec(aim * (k * v[:, 26])[:, None]); fold = roll.apply(fold); out[side + "HandThumb1"] = Rotation.from_rotvec(aim * (.6 * k * v[:, 26])[:, None]).as_matrix() @ to; to = roll.as_matrix() @ to
    for j, m in ((2, v[:, 15]), (3, v[:, 15] + v[:, 16])):
        out[f"{side}HandThumb{j}"] = Rotation.from_rotvec(fold * m[:, None]).as_matrix() @ to
    return out


class Skin:
    """The skin of a hand, in the axes of the hand, for any shape of it."""

    def __init__(self, body, side):
        self.body, self.side, self.sign = body, side, 1.0 if side == "Right" else -1.0; H = body.hand[side]; root = side + "Hand"; self.bones = [root] + [f"{root}{f}{j}" for f in FINGERS + ("Thumb",) for j in (1, 2, 3)]
        here = np.isin(body.strong, self.bones) & (body.part != "worn"); p = body.points[here]; self.points = (p - body.at(root)) @ H; self.normals = body.normals[here] @ H; w = body.shares[here]; names = body.sharers; self.weights = np.zeros((len(p), len(self.bones)))
        for k, n in enumerate(names):
            i = next((self.bones.index(b) for b in (n, n[:-1] + "3") if b in self.bones), 0); self.weights[:, i] += (w * (body.shared[here] == k)).sum(1)
        self.weights /= self.weights.sum(1, keepdims=True); self.strong = self.weights.argmax(1); self.H = H; self.rest = {b: (body.at(b) - body.at(root)) @ H for b in self.bones}

    def of(self, word):
        """Which points belong to a finger (or to one bone of it)."""
        return np.isin(self.strong, [i for i, b in enumerate(self.bones) if word in b[len(self.side) + 4:]]) if word else self.strong == 0

    def posed(self, v, normals=False):
        turns = {b: self.H.T @ r[0] @ self.H for b, r in digits(self.body, self.side, flat(v)).items()}; place = {self.bones[0]: np.zeros(3)}; out = self.weights[:, :1] * self.points; n = self.weights[:, :1] * self.normals
        for i, b in enumerate(self.bones[1:], 1):
            up = self.bones[0] if b.endswith("1") else b[:-1] + str(int(b[-1]) - 1); place[b] = place[up] + (turns[up] if up in turns else np.eye(3)) @ (self.rest[b] - self.rest[up])
            w = self.weights[:, i:i + 1]; out = out + w * ((self.points - self.rest[b]) @ turns[b].T + place[b]); n = n + w * (self.normals @ turns[b].T)
        return (out, unit(n)) if normals else out


def skin(body, side):
    if not hasattr(body, "skins"):
        body.skins = {}
    if side not in body.skins:
        body.skins[side] = Skin(body, side)
    return body.skins[side]


def rolled(body):
    """The joints of the two hands are mirrored, but the skin is not laid on them alike: the right hand is the mirror of the left one to the tenth of a millimetre, turned on its bones by 20 to 30 degrees about its length. With the same numbers for both the left hand hangs softly closed and the right one splits its fingers like a claw, its palm turned out. That turn (3, 3), in the axes of the right hand."""
    if "hand_roll" not in body.__dict__:
        body.hand_roll, bones = np.eye(3), [f + str(j) for f in FINGERS + ("Thumb",) for j in (1, 2, 3)]
        two = [skin(body, side) for side in ("Left", "Right")] if getattr(body, "points", None) is not None else []
        if two and all(one.of(b).sum() > 3 for one in two for b in bones):
            left, right = (np.array([one.points[one.of(b)].mean(0) for b in bones]) for one in two); body.hand_roll = Rotation.align_vectors(right, left * [1, 1, -1])[0].as_matrix()
    return body.hand_roll


def mated(body, side, shape, on=None):
    """The turns of the bones of the fingers (as `digits` gives them, one picture) for a shape drawn for the left hand, for the hand of this side to look the same. `on`: the body with the skin, where `body` has but the joints."""
    turns = {bone: q[0] for bone, q in digits(body, "Left", shape).items()}
    if side == "Left":
        return turns
    H, D = body.hand["Right"], np.diag([-1.0, 1, 1]); go = H @ rolled(on or body) @ H.T; return {"Right" + bone[4:]: go @ D @ q @ D @ go.T for bone, q in turns.items()}


# ---- how far a place is from the surface of a thing (below nought: inside), in its own axes
def slab(size, round_=.0004):
    h = np.asarray(size) / 2 - round_
    def far(p):
        q = abs(p) - h; return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0) - round_
    return far


def cone(low, high, tall):
    """A cup: so wide (half) at the foot and at the rim."""
    def far(p):
        r = low + (high - low) * np.clip(p[..., 1] / tall + .5, 0, 1); a = np.hypot(p[..., 0], p[..., 2]) - r; b = abs(p[..., 1]) - tall / 2; return np.hypot(np.maximum(a, 0), np.maximum(b, 0)) + np.minimum(np.maximum(a, b), 0)
    return far


def ball(r):
    return lambda p: np.linalg.norm(p, axis=-1) - r


def bar(r):
    """A long round bar along y."""
    return lambda p: np.hypot(p[..., 0], p[..., 2]) - r


@dataclass
class Grip:
    """A hand on a thing: its shape, the thing seen from the wrist (in the axes of the hand), and how well it holds."""
    shape: np.ndarray
    at: np.ndarray
    turn: np.ndarray
    far: object = None
    told: dict = field(default_factory=dict)


def close(s, shape, far_of, fingers=FINGERS, start=0.0, most=(1.55, 1.85, 1.15), pace=(1.0, 1.15, .75), steps=90):
    """Closes the fingers on a thing: all joints together, and each stays where its own piece of finger comes to lie on it, while the ones after it go on."""
    v = flat(shape).copy()
    for f in fingers:
        g = FINGERS.index(f); rows = [s.of(f + str(j)) for j in (1, 2, 3)]; stop = [False] * 3; at = np.zeros(3) + start; step = np.array(pace) * 1.6 / steps; v[3 * g:3 * g + 3] = at
        while any(r.any() and far_of(s.posed(v))[r].min() < .0004 for r in rows) and at[0] > np.ravel(start)[0] - .5:  # it begins in the thing: opened till it is out
            at = at - .04; v[3 * g:3 * g + 3] = at
        for _ in range(int(steps * 1.6)):
            if all(stop):
                break
            new = np.minimum(at + np.where(stop, 0, step), most); v[3 * g:3 * g + 3] = new; d = far_of(s.posed(v)); hit = [d[r].min() < .0004 if r.any() else False for r in rows]
            if any(h and not stop[j] or h and not all(stop[:j + 1]) for j, h in enumerate(hit)):
                k = max(j for j, h in enumerate(hit) if h); v[3 * g:3 * g + 3] = at
                if all(stop[:k + 1]):  # it lies on it with a piece that no longer moves by itself: done
                    break
                for j in range(k + 1):
                    stop[j] = True
                continue
            at = new
            if np.allclose(at, most):
                break
        v[3 * g:3 * g + 3] = at
    for f in reversed(fingers):  # one that closes on nothing lies as its neighbour does, a little further in
        g = FINGERS.index(f)
        if far_of(s.posed(v))[s.of(f)].min() > .004:
            own = v[3 * g:3 * g + 3].copy(); like = v[3 * g - 3:3 * g] + [.06, .06, .03] if g else v[3:6].copy()
            for k in np.arange(0, 1.01, .05):  # as near to it as leaves the thing whole
                v[3 * g:3 * g + 3] = like * (1 - k) + own * k
                if far_of(s.posed(v))[s.of(f)].min() > 0: break
    return v


def oppose(s, v, far_of, target, first=(.4, .6, .7, .2, .3), press=.0006, keep=.015, other=None, avoid=None):
    """Lays the thumb on a thing: its pad as near `target` (in the axes of the hand) as it goes, on the surface and not in it, nor in the fingers."""
    end, all_ = s.of("Thumb3"), s.of("Thumb"); v = v.copy(); first = np.array(first, float); size = np.linalg.norm(first[:3]); rest = s.posed(v)[~all_]; tree = cKDTree(rest) if other is None else None

    def cost(x, full=False):
        v[12:17] = [*x[:3], *x[3:]]; p, n = s.posed(v, True); d = far_of(p); e = d[end]; w = np.exp(-(e - e.min()) / .002); w /= w.sum(); c = w @ p[end]; poke = np.maximum(0, -.0002 - (avoid(p) if avoid else d)[all_]).max(); bump = 0.0
        q = p[all_][::3]; near, i = tree.query(q); bump = np.maximum(0, .0045 - near[s.weights[all_][::3].argmax(1) > s.bones.index(s.side + "HandThumb1")]).max(initial=0)
        return (1 + 0) * ((e.min() - press) / .001) ** 2 + 3 * (poke / .001) ** 2 + (np.linalg.norm(c - target) / keep) ** 2 + .6 * (bump / .002) ** 2 + .15 * ((x[3:] - .3) ** 2).sum() + .3 * np.maximum(0, x[3:] - 1.1).sum() * 10 + 10 * np.maximum(0, -.25 - x[3:]).sum() + 2 * (np.linalg.norm(x[:3]) - size) ** 2
    best = None
    for start in (first, first * [1, 1, .4, 1, 1], first * [.4, 1, 1, 1, 2], first * [1, .5, 1, 2, 1]):
        r = minimize(cost, start, method="Nelder-Mead", options={"maxiter": 260, "xatol": 1e-3, "fatol": 1e-3}); best = r if best is None or r.fun < best.fun else best
    v[12:17] = best.x; return v


def again(s, v, far_of, wide=.62, fine=.04, touch=.0003):
    """The same hand when the thing has turned in it a little, as a handle does while a door opens: every finger looks for the bends nearest to its own that lie on the thing again."""
    v = flat(v).copy(); near = flat(v).copy(); ways = [(a, c) for a in np.arange(-wide, wide + .01, fine * 2) for c in np.arange(-wide, wide + .01, fine * 2)]; best = np.full(4, 9e9); keep = [near[3 * g:3 * g + 3].copy() for g in range(4)]; rows = [s.of(f) for f in FINGERS]
    for round_ in range(2):
        base = [k.copy() for k in keep]
        for a, c in ways if round_ == 0 else [(a, c) for a in np.arange(-fine, fine + .001, fine / 4) for c in np.arange(-fine, fine + .001, fine / 4)]:
            for g in range(4):
                v[3 * g:3 * g + 3] = base[g] + [a, c, .35 * c]
            d = far_of(s.posed(v))
            for g in range(4):
                m = d[rows[g]].min() - touch; b = v[3 * g:3 * g + 3]; cost = (m / (.0004 if m < 0 else .002)) ** 2 + 2 * ((b - near[3 * g:3 * g + 3]) ** 2).sum() + 50 * (max(0, -.15 - b[0]) + max(0, -b[1]) + max(0, b[1] - 1.85))
                if cost < best[g]: best[g], keep[g] = cost, b.copy()
        for g in range(4):
            v[3 * g:3 * g + 3] = keep[g]
    if far_of(s.posed(v))[s.of("Thumb")].min() < -.0008:  # the thumb gives way
        first = v[12:17].copy(); on = s.of("Thumb"); best = 9e9
        for a in (-.6, -.4, -.2, 0, .2, .4, .6):
            for o in (-.4, -.2, 0, .2, .4, .6):
                for c in (-.6, -.3, 0, .3):
                    v[12:17] = first + [a, 0, o, c / 2, c]; d = far_of(s.posed(v))[on].min(); cost = (min(0, d) / .0005) ** 2 + (max(0, d - .0005) / .006) ** 2 + a * a + o * o + c * c * .5
                    if cost < best: best, kept = cost, v[12:17].copy()
        v[12:17] = kept
    return v


def judged(s, v, far_of):
    """How a hand holds: which fingers touch, the deepest poke in millimetres."""
    d = far_of(s.posed(v)); touch = [f for f in FINGERS + ("Thumb",) if d[s.of(f)].min() < TOUCH]; return {"touch": len(touch), "who": touch, "palm": bool(d[s.of("")].min() < .004), "poke": round(float(max(0, -d.min())) * 1000, 2), "far": {f: round(float(d[s.of(f)].min()) * 1000, 1) for f in FINGERS + ("Thumb",)}}


def placed(far, at, turn):
    return lambda p: far((p - at) @ turn)


def leaf(s, size, at, turn):
    """A thin flat thing between the thumb (on the side of its y) and the fingers (under it): so far is each piece of skin from its own side of it, so that what comes through is seen however thin the thing is."""
    thumb = s.of("Thumb"); palm = s.of(""); w, t, h = np.asarray(size) / 2
    def far(p):
        q = (p - at) @ turn; own = np.where(palm, abs(q[:, 1]) - t, np.where(thumb, q[:, 1] - t, -q[:, 1] - t)); edge = np.maximum(abs(q[:, 0]) - w, abs(q[:, 2]) - h); return np.where(edge > 0, np.hypot(edge, np.maximum(own, 0)), own)
    return far


def laid(s, v, size, turn, at, rows):
    """Lays a flat thing on the skin `rows` of fingers, from the side of the thumb."""
    q = (s.posed(v)[rows] - at) @ turn; on = (abs(q[:, 0]) < size[0] / 2) & (abs(q[:, 2]) < size[2] / 2); return np.asarray(at, float) + turn[:, 1] * (q[on, 1].max() + size[1] / 2 - .0003)


def seat(s, v, far, turn, at, way, rows, deep=.0004, reach=.12):
    """Moves a thing along `way` until it lies on the skin: as far in as the points `rows` let it."""
    way = unit(way); low, high = -reach, reach; p = s.posed(v)[rows]; at = np.asarray(at, float)  # low: in the hand, high: clear of it
    for _ in range(30):
        mid = (low + high) / 2
        if far((p - at - way * mid) @ turn).min() < -deep: low = mid
        else: high = mid
    return at + way * high


def axes(x=None, y=None, z=None):
    """Turn of a thing from two of its axes told in the axes of the hand."""
    if y is not None and z is not None:
        y = unit(y); z = unit(np.asarray(z) - (np.asarray(z) @ y) * y); return np.stack([np.cross(y, z), y, z], 1)
    raise ValueError


# ---- the grips
CARD = (.054, .0009, .0856); NOTE = (.065, .0003, .142); WAD = (.065, .004, .142); PHONE = (.071, .008, .147)
GLASS = (.028, .036, .105)  # a glass: half as wide at the foot and at the rim, and how tall
SHELL = .078


def card(body, side="Right", size=CARD, inside=.033, aside=.30, slant=.30):
    """As a card is put into a machine: flat on the side of the bent index, the thumb upon it, a good third of it in the hand."""
    s = skin(body, side); k = s.sign; v = flat(((.62, 1.05, .55), (.80, 1.15, .6), (.92, 1.2, .65), (1.0, 1.2, .7), (.75, .75, .3), (.1, .3), .8)); p = s.posed(v); on = s.of("Index2") | s.of("Index3"); top = k * p[on][:, 2]; c = p[on][top > np.quantile(top, .9)].mean(0)
    e = unit([np.cos(aside), np.sin(aside), 0]); turn = axes(y=[-np.sin(slant), 0, k * np.cos(slant)], z=-e); e = -turn[:, 2]; at = c + e * (size[2] / 2 - inside); at = laid(s, v, size, turn, at, s.of("Index")); far = leaf(s, size, at, turn)
    v = oppose(s, v, far, at - e * (size[2] / 2 - inside - .002) + turn[:, 1] * size[1] / 2, (.75, .75, .3, .1, .4)); return Grip(v, at, turn, far, judged(s, v, far))


def wad(body, side="Left", size=WAD, inside=.058):
    """Notes: on the bent fingers, the thumb on top."""
    s = skin(body, side); k = s.sign; v = flat(((.35, .50, .25), (.38, .55, .3), (.42, .6, .3), (.5, .65, .35), (.4, .6, .7), (.1, .3), .7)); p = s.posed(v); rows = s.of("Index") | s.of("Middle") | s.of("Ring"); deep = p[s.of("Index2") | s.of("Middle2")]; c = deep.mean(0)
    n = unit([-.55, .84, 0]); e = unit([.35, .23, k * 1.0]); turn = axes(y=n, z=e); at = np.array([c[0], c[1], 0]) + e * (size[2] / 2 - inside + abs(c[2])); at = laid(s, v, size, turn, at, rows); far = leaf(s, size, at, turn); v = close(s, v, far, ("Middle", "Ring", "Pinky", "Index"), start=.15)
    t = at - e * (size[2] / 2 - .036); v = oppose(s, v, far, t + n * size[1] / 2, (.45, .7, .7, .1, .3)); return Grip(v, at, turn, far, judged(s, v, far))


def pinch(body, side="Right", size=NOTE, inside=.013):
    """The upper corner of a note between the pads of thumb and index; the rest of it hangs from there."""
    s = skin(body, side); k = s.sign; v = flat(((.52, .62, .26), (.30, .44, .22), (.34, .50, .24), (.42, .55, .26), (.3, .7, .7), (.2, .3), .4)); p, nn = s.posed(v, True); on = s.of("Index3"); q, m = p[on], nn[on]; b = unit(p[s.of("Index3")].mean(0) - p[s.of("Index2")].mean(0)); back = unit(np.cross(b, [0, 0, 1.0])); back = back if back[0] > 0 else -back
    n = back; pad = q[(m @ -n) > .7]; c = pad[(pad @ -n) > np.quantile(pad @ -n, .6)].mean(0); turn = axes(y=-n, z=[0, 0, k]); at = c - turn[:, 2] * (size[2] / 2 - inside) + unit(b - (b @ n) * n) * (size[0] / 2 - inside); at = laid(s, v, size, turn, at, s.of("Index")); far = leaf(s, size, at, turn); v = close(s, v, far, ("Middle", "Ring", "Pinky"), most=(.42, .55, .3)); v[3:12] *= .93
    v = oppose(s, v, far, c * 1.0 - n * .001, (.3, .7, .7, .2, .3)); return Grip(v, at, turn, far, judged(s, v, far))


def cup(body, side="Right", size=GLASS, low=.0, slant=.38):
    """Round the side of a glass that stands along the way to the thumb, the fingers going a little up (`slant`), so that the elbow may be low: palm on it, the fingers round one side, the thumb round the other."""
    s = skin(body, side); k = s.sign; far0 = cone(*size); v = flat(((0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (.6, .55, .6), (.0, .1), .75)); turn = axes(y=[np.sin(slant), 0, k * np.cos(slant)], z=[1.0, 0, 0]); w = .5 * (size[0] + size[1]); base = body.knuckle; at = np.array([base * .80, 0, k * low]); at = seat(s, v, far0, turn, at, [.35, 1, 0], s.of("") | s.of("Index1") | s.of("Middle1") | s.of("Ring1") | s.of("Pinky1")); far = placed(far0, at, turn)
    v = close(s, v, far, start=-.1); t = at + unit([-.10, 1, 0]) * w + [0, 0, k * .016]; v = oppose(s, v, far, t, (.45, .35, .85, .1, .3), keep=.02); return Grip(v, at, turn, far, judged(s, v, far))


def handle(body, side="Right", radius=.0075, tight=1.0):
    """A bar or the handles of a bag across the roots of the fingers, all of them closed round it, the thumb over them."""
    if side == "Left" and len(skin(body, "Left").points) == len(skin(body, "Right").points):  # the mirror of the right one
        g = handle(body, "Right", radius, tight); s = skin(body, side); m = np.array([1, 1, -1.0]); turn = g.turn * m[:, None] * [-1, 1, 1]; far = placed(bar(radius), g.at * m, turn); return Grip(g.shape, g.at * m, turn, far, judged(s, g.shape, far))
    s = skin(body, side); k = s.sign; far0 = bar(radius); bent = np.array([.80, 1.22, .72]) * tight; v = flat((tuple(bent), tuple(bent * 1.02), tuple(bent * 1.05), tuple(bent * 1.06), (.6, .55, .5), (.1, .3), .9)); p = s.posed(v)
    rows = [s.of(f) for f in FINGERS]; mid = np.mean([p[s.of(f + "2")].mean(0) for f in FINGERS], 0); x = np.array([(mid[0] + body.knuckle) / 2 - .004, mid[1] * .55, 0, 0])

    def pose(x):
        return np.array([x[0], x[1], 0]), axes(y=[x[2], x[3], k], z=[1.0, 0, 0])
    bones = [[np.flatnonzero(s.of(f + str(j))) for j in (1, 2, 3)] for f in FINGERS]; ways = [(a, c) for a in np.arange(.35, 1.36, .10) for c in np.arange(.85, 1.80, .09)]; hands = []
    for a, c in ways:  # the fingers in every bend a hand has round a bar
        v[:12] = np.tile([a, c, .32 * c + .18], 4); hands.append(s.posed(v))
    hands = np.array(hands); likes = np.array([.5 * (a - .80) ** 2 + .3 * (c - 1.35) ** 2 for a, c in ways]); sets = [[hands[:, r][:, ::2] for r in f] for f in bones]; middle = min(range(len(ways)), key=lambda i: abs(ways[i][0] - .8) + abs(ways[i][1] - 1.35)); palm = hands[middle][s.of("")]

    outer = [hands[:, f[1]][:, :, [0, 2]].mean(1) for f in bones]

    def each(far, at, turn):  # what every bend costs every finger: off the bar, or in it
        for f, m in zip(sets, outer):
            behind = np.maximum(0, at[0] + turn[0, 1] / turn[2, 1] * m[:, 1] - m[:, 0]) / .002; d = np.stack([far(q).min(1) for q in f], 1); yield ((np.maximum(0, d - .0003) / .003) ** 2 * [.6, 1, .6]).sum(1) + (np.minimum(0, d.min(1) + .0002) / .0007) ** 2 + likes + behind ** 2

    def cost(x):
        at, turn = pose(x); far = placed(far0, at, turn); return sum(c.min() for c in each(far, at, turn)) + (min(0, far(palm).min() + .0002) / .0007) ** 2 + 3 * (x[2] ** 2 + x[3] ** 2) + (max(0, radius + .012 - x[1]) / .002) ** 2
    x = min((minimize(cost, x + [a, c, 0, 0], method="Nelder-Mead", options={"maxiter": 160, "xatol": 2e-4, "fatol": 1e-2, "initial_simplex": x + [a, c, 0, 0] + np.vstack([np.zeros(4), np.diag([.005, .005, .15, .15])])}) for a, c in ((0, .002), (.006, .010), (-.008, .012))), key=lambda r: r.fun).x; at, turn = pose(x); far = placed(far0, at, turn)
    for g, c in enumerate(each(far, at, turn)):
        a, e = ways[int(c.argmin())]; v[3 * g:3 * g + 3] = [a, e, .32 * e + .18]
    for g, f in enumerate(FINGERS):  # and the last of it by the two outer joints, till the skin is on it
        base = v[3 * g + 1:3 * g + 3].copy(); best = 9
        for a in np.arange(-.2, .36, .02):
            v[3 * g + 1:3 * g + 3] = base + [a, a * .6]; d = far(s.posed(v)[rows[g]]).min(); e = abs(d - .0003) * (3 if d < 0 else 1) + .002 * abs(a)
            if e < best: best, keep = e, v[3 * g + 1:3 * g + 3].copy()
        v[3 * g + 1:3 * g + 3] = keep
    p, n = s.posed(v, True); on = s.of("Index2"); t = p[on][n[on][:, 1] > .5].mean(0) if (n[on][:, 1] > .5).any() else p[on].mean(0); v = oppose(s, v, lambda z: np.linalg.norm(z - t, axis=-1) - .001, t, (.35, .6, .75, .2, .4), avoid=far); return Grip(v, at, turn, far, judged(s, v, far))


def round_(body, side, radius=SHELL, along=.85):
    """A palm and spread fingers on a ball."""
    s = skin(body, side); k = s.sign; far0 = ball(radius); v = flat(((0, 0, 0),) * 4 + ((.8, .45, .35), (.0, .05), 0)); at = seat(s, v, far0, np.eye(3), [body.knuckle * along, radius, 0], [0, 1, 0], s.of("") | s.of("Index1") | s.of("Middle1") | s.of("Ring1") | s.of("Pinky1")); far = placed(far0, at, np.eye(3)); v = close(s, v, far, start=-.25)
    t = at + radius * unit([-.05, -.55, k * .85]); v = oppose(s, v, far, t, (.8, .5, .4, .05, .1), keep=.02); return Grip(v, at, np.eye(3), far, judged(s, v, far))


def fist(body, side="Right", thumb="up"):
    """All four tips in the palm; the thumb straight up, or over the fingers."""
    s = skin(body, side); k = s.sign; v = flat(((0, 0, 0),) * 4 + ((1.0, .05, .05), (-.05, -.1), 1.45)); rows = s.of("") & (s.normals[:, 1] > .2); palm, out = s.points[rows], s.normals[rows]; tree = cKDTree(palm); 

    def far(p):  # below nought in the palm: most of the nearest places of its skin have to say so, at the roots of the fingers one alone looks another way
        d, k = tree.query(p, k=9); up = ((p[:, None] - palm[k]) * out[k]).sum(-1); return np.where((d[:, 0] < .035) & ((up < 0).mean(1) > .7), np.median(up, 1), np.maximum(d[:, 0] * (d[:, 0] > .004), abs(np.median(up, 1)) * (d[:, 0] <= .004)))
    first = {}
    for g, f in [*enumerate(FINGERS)] * 2:  # each on its own, then once more with the first joints as near to one line as they go, as a fist has them: a short finger over a thick palm bends less there
        tip = s.of(f + "3"); best = 9; line = float(np.median(list(first.values()))) if len(first) == 4 else None
        for a in np.arange(.7, 1.65, .06) if line is None else line - np.arange(0, .75, .06):
            for b in np.arange(1.0 if line is None else .7, 1.95, .08):
                v[3 * g:3 * g + 3] = [a, b, .95]; p = s.posed(v)[tip]; d = far(p).min(); e = (abs(d - .0005) if d > -.001 else .004 + 4 * abs(d)) + .25 * abs(np.median(p[:, 0]) - body.knuckle * .62) + .002 * abs(a - (1.3 if line is None else line)) * (1 if line is None else 4)
                if e < best: best, keep = e, (a, b, .95)
        v[3 * g:3 * g + 3] = keep
        if line is None:
            first[f] = max(keep[0], 1.3)
    if thumb == "up":  # its two outer bones along the way across the hand
        def cost(x):
            v[12:17] = [*x[:3], *x[3:]]; p = s.posed(v); a, b, c = (p[s.of(f"Thumb{j}")].mean(0) for j in (1, 2, 3)); up = np.array([.36, 0, .93 * k]); return 2 - unit(c - b) @ up - unit(b - a) @ up * .5 + .05 * (x[3:] ** 2).sum() + .02 * (np.linalg.norm(x[:3]) - 1) ** 2
        v[12:17] = minimize(cost, (1, .05, .05, -.05, -.1), method="Nelder-Mead", options={"maxiter": 300}).x
    p = s.posed(v); told = {"tips": {f: round(1000 * float(far(p[s.of(f + "3")]).min()), 1) for f in FINGERS}}; return Grip(v, np.zeros(3), np.eye(3), None, told)


# The hand of a thumbs-up, measured on a film of one (Mixkit 28313, one second of the still part, MediaPipe): how far the three bones of the thumb stand up from the length of the hand, seen on the palm; the bends of a finger;
# how far the row of the second joints is from the wrist, and where the tips end, in lengths of the palm (wrist to knuckles).
FILMED = {"thumb": (49, 55, 86), "finger": (1.36, 1.57, .95)}


def thumb_out(s, v, roll=-.5, back=.4):
    """Lays the thumb as in the film: up and away from the fingers, its nail to the forearm. Rolled no farther than half a radian and the last joint bent backwards by only `back` of what the film has: beyond that the skin at its root folds hard."""
    k = s.sign; a, b, c = np.radians(FILMED["thumb"]); up = (b + c) / 2; b, c = up - (up - b) * back, up + (c - up) * back; want = np.array([np.cos(up), 0, k * np.sin(up)]); v = v.copy(); v[15:17] = a - b, b - c; v[26] = roll; root, last = s.of("Thumb2"), s.of("Thumb3")

    def cost(x):  # by the skin, not by the bones: they do not lie alike in both hands
        v[12:15] = x; p = s.posed(v); m = p[root].mean(0); q = p[last]; return 1 - unit(q[np.argsort((q - m) @ want)[-12:]].mean(0) - m) @ want + .004 * (np.linalg.norm(x) - 1) ** 2
    v[12:15] = minimize(cost, (.8, .55, .1), method="Nelder-Mead", options={"maxiter": 250}).x; return v


def thumbs(body, side="Right"):
    """The hand of a thumbs-up: four fingers rolled in side by side without a gap, the second joints in one line, the tips on the ball of the hand, and the thumb as in the film."""
    s = skin(body, side); k = s.sign; v = flat(((0, 0, 0),) * 4 + ((.75, .65, .1), (-.1, -.5), 1)); v[22] = .15; rows = s.of("") & (s.normals[:, 1] > .2) & (s.points[:, 0] < body.knuckle * .80); palm, out = s.points[rows], s.normals[rows]; tree = cKDTree(palm); done = {}; bones = {f: [s.of(f + str(j)) for j in (1, 2, 3)] for f in FINGERS}

    def deep(p):  # how far above the palm
        d, i = tree.query(p, k=9); up = ((p[:, None] - palm[i]) * out[i]).sum(-1); return np.where((d[:, 0] < .035) & ((up < 0).mean(1) > .7), np.median(up, 1), d[:, 0])
    joint = lambda f, x: s.posed(x)[bones[f][1]]
    for f, near in (("Middle", None), ("Index", "Middle"), ("Ring", "Middle"), ("Pinky", "Ring")):
        g = FINGERS.index(f); mine = bones[f][1] | bones[f][2]; w = (1 if f == "Index" else -1) * k

        def cost(x, tell=False):
            u = v.copy(); u[3 * g:3 * g + 3] = x[:3]; u[18 + g] = x[3]; p, n = s.posed(u, True); tips = deep(p[bones[f][2]]).min(); body_ = deep(p[bones[f][1]]).min(); e = 60 * max(0, .0004 - tips) + 12 * max(0, tips - .0015) + 60 * max(0, .0004 - body_)
            e += .10 * (.3 if f == "Pinky" else 1) * float((((np.array(x[:3]) - FILMED["finger"]) / (1, 1, .8)) ** 2).sum()) + .02 * x[3] ** 2
            if near:
                q, m = done[near]; d, i = cKDTree(q).query(p[mine]); side_ = ((p[mine] - q[i]) * m[i]).sum(1); gap = np.where(d < .012, side_, d); touch = [np.quantile(gap[np.isin(np.flatnonzero(mine), np.flatnonzero(b))], .04) for b in bones[f][1:]]
                e += sum(14 * abs(t + .0006) if t > -.0006 else 30 * abs(t + .0006) for t in touch) + 3 * max(0, abs(np.quantile(p[bones[f][1]][:, 0], .97) - done["line"]) - .004)
            return e
        lean = (-.75, .05) if f == "Index" else (-.05, .55) if near else (-.01, .01); little = f == "Pinky"  # it is short and lies over the thick edge of the palm: it bends less at its root
        x = minimize(cost, (*((.85, .95, 1.1) if little else FILMED["finger"]), np.mean(lean)), method="Powell", bounds=[(.6 if little else .8, 1.62), (.55 if little else .8, 1.9), (.6, 1.3), lean], options={"maxiter": 5, "xtol": 5e-3, "ftol": 1e-5}).x
        v[3 * g:3 * g + 3] = x[:3]; v[18 + g] = x[3]; p, n = s.posed(v, True); m = bones[f][1] | bones[f][2] | bones[f][0]; done[f] = (p[m], n[m])
        if f == "Middle":
            done["line"] = np.quantile(p[bones[f][1]][:, 0], .97)
    v = thumb_out(s, v); p = s.posed(v); return Grip(v, np.zeros(3), np.eye(3), None, {"tips": {f: round(1000 * float(deep(p[bones[f][2]]).min()), 1) for f in FINGERS}})


def clasp(body, f, p, side="Right", big=1.0):
    """A hand that shakes another: the other is taken to be like it (`big`: so many times as big), turned to it, and the fingers close round its edge till they lie on its back, the thumb over it. `f`, `p`: how the hand lies in the world as they meet. Gives the grip, `at` being where the two palms meet."""
    s = skin(body, side); F = np.stack([unit(f), unit(np.asarray(p, float) - (np.asarray(p, float) @ unit(f)) * unit(f))], 1); F = np.column_stack([F, np.cross(F[:, 0], F[:, 1])]); M = F.T @ np.diag([-1.0, 1, -1]) @ F; v = flat(((.05, .10, .05),) * 4 + ((.75, .45, .35), (.0, .1), .9)); at = np.array([body.knuckle * .72, .03, 0]); low = s.of("Thumb3")

    def other(v, at):
        q, n = s.posed(v, True); q = (q - at) @ M.T * big + at; n = n @ M.T; tree = cKDTree(q); body_ = ~low

        def far(x):
            d, i = tree.query(x, k=7); inside = (((x[:, None] - q[i]) * n[i]).sum(-1) < 0).mean(1) > .8; d = d[:, 0]; up = abs(((x - q[i[:, 0]]) * n[i[:, 0]]).sum(-1)); d = np.where(d < .006, up, d); return np.where((d < .025) & inside, -d, d)
        return far
    palm = s.of("") | s.of("Index1") | s.of("Middle1") | s.of("Ring1") | s.of("Pinky1")
    for turn_ in range(3):
        a, z = .0, .06
        for _ in range(14):  # the palms come together till they touch
            at[1] = (a + z) / 2; a, z = (at[1], z) if other(v, at)(s.posed(v)[palm]).min() < -.0015 else (a, at[1])
        far = other(v, at); w = close(s, v, far, start=(-.40, 0, 0), most=(1.2, 1.5, .9), pace=(1.0, .9, .6)); back = s.rest[side + "HandIndex1"] * [.62, 0, .9] + [0, -.012, 0]; t = M @ (back - at) + at; v = w if turn_ else .5 * (v + w)
    v = oppose(s, v, far, t, (.75, .45, .45, .1, .2), keep=.025); return Grip(v, at.copy(), np.eye(3), far, judged(s, v, far))


def hold(g, place, turn=np.eye(3)):
    """What a hand does for the thing of a grip to be there and lie so: the words of a key of `toon_moves.Hand`."""
    F = np.asarray(turn, float) @ g.turn.T; return np.asarray(place, float), F[:, 0], F[:, 1], g.at


FLEX, ASIDE = np.radians(34.0), np.radians(19.0)  # how far a wrist goes without looking bent: up or down, and sideways


def bend_of(turn, fore):
    """How a hand is bent against its forearm over time: up or down, and sideways (radians). `turn`: the hand's own axes."""
    d = np.einsum("tji,tj->ti", turn, fore); side = np.hypot(d[:, 1], d[:, 2]); return np.arctan2(side, d[:, 0])[:, None] * d[:, 1:] / np.maximum(side, 1e-9)[:, None]


def eased(turn, fore):
    """The hand turned back until its wrist is no more bent than looks right."""
    a = bend_of(turn, fore); size = np.linalg.norm(a, axis=1); most = 1 / np.maximum(np.linalg.norm(a / np.maximum(size, 1e-9)[:, None] / [FLEX, ASIDE], axis=1), 1e-9); keep = np.minimum(size, most); u = a / np.maximum(size, 1e-9)[:, None]
    now = np.einsum("tij,tj->ti", turn, np.concatenate([np.cos(keep)[:, None], u * np.sin(keep)[:, None]], 1)); ax = np.cross(now, fore); far = np.linalg.norm(ax, axis=1)
    return Rotation.from_rotvec(unit(ax) * np.arctan2(far, (now * fore).sum(1))[:, None]).as_matrix() @ turn
