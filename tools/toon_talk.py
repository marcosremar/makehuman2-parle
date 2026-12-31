"""
What one person says with the hands and the head, nothing in the hand: hello, "tanto faz", yes and no, thanks, one to five, "let me think", applause, where it hurts, me, come here, waiter; and two loops, of talking and of listening.

    python tools/toon_talk.py OUT.json BODY.glb [NAME ...]          the movements on this body, each with its measures

An arm goes by the ways of its two bones, seen from the chest: so the hand goes in arcs, and long and short arms make the same gesture. Where a hand lies on somebody (heart, belly, head, chin) it is laid on the very cloth or
skin that is there when it comes, finger by finger, and goes with it as long as it stays. Checked by `tools/toon_day.py`.
"""
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import toon_grip as grip  # noqa: E402
from toon_moves import FPS, FRONT, SIDES, UP, Hand, about, frame, solve, track, unit  # noqa: E402
from toon_shop import hand_at, soft  # noqa: E402

CHEST = "Spine2"
OPEN = ((.10, .16, .10), (.10, .18, .11), (.13, .22, .13), (.18, .26, .15), (.72, .62, .12), (.05, .10), .35)  # an open hand nobody holds stiff
SOFT = ((.22, .34, .20), (.28, .42, .24), (.35, .50, .28), (.42, .55, .30), (.50, .75, .30), (.10, .16), .7)
HANGS = "hangs"


@dataclass
class Arm:
    """An arm over time. `keys`: (second, HANGS) or (second, way of the upper arm, way of the forearm, way the palm faces, (bent to the palm, bent to the thumb)), ways as [outwards, up, ahead] of the chest;
    `shape`: (second, shape of the hand); `sway`: t -> turns (radians) of the forearm about the way ahead of the chest, and of the hand after it; `lies`: where and when the hand lies on the body."""
    keys: list
    shape: list
    sway: object = None
    lies: object = None
    late: float = .05  # the hand comes after the arm, the fingers after the hand (seconds)


def hung(b):
    """How the arms hang when nothing is done: for each side the ways of upper arm, forearm and palm and the two bends of the wrist, in the words of a key."""
    if not hasattr(b, "hung"):
        c = solve(b, 1.0, {}); b.hung = {}
        for s, k in SIDES.items():
            S, E, H = (c["places"][s + x][0] for x in ("Arm", "ForeArm", "Hand")); F = hand_at(b, c, s)[1][0]; f = unit(H - E); b.hung[s] = [unit(E - S) * [k, 1, 1], f * [k, 1, 1], F[:, 1] * [k, 1, 1], bends(F, f, k)]
    return b.hung


def bends(F, f, k):
    """How a hand is bent against the forearm `f`: to the palm, to the thumb (radians)."""
    d = F.T @ f; return np.array([-np.arctan2(d[1], d[0]), k * np.arctan2(d[2], d[0])])


def handed(f, palm, bend, k):
    """The hand at the end of forearms `f`, its palm to `palm`, bent so far to the palm and to the thumb: (T, 3, 3)."""
    p = unit(palm - (palm * f).sum(1, keepdims=True) * f); c = np.cross(f, p); d = unit(f + np.tan(bend[:, :1]) * p - k * np.tan(bend[:, 1:]) * c); p = unit(p - (p * d).sum(1, keepdims=True) * d); return np.stack([d, p, np.cross(d, p)], -1)


def act(b, end, arms, look, hips=((0, (0, 0, 0)),), weight=((0, 0),), lifted=None, loop=False, seed=201, rounds=3, aside=.030, tip=.045, **more):
    """The body doing what the arms do. `weight`: [(second, -1 on the right leg .. 1 on the left)]; `lifted`: {side: [(second, radians)]}, the collar bone raised, the arm going up with it; the rest as in `toon_moves.solve`."""
    n = int(round(end * FPS)) + 1; t = np.arange(n) / FPS; rest = hung(b); c = None; w = track(list(weight), t, .16)[:, 0]; h = track(list(hips), t, .10); lean = track(list(more.pop("tilt", [(0, 0)])), t, .10)[:, 0]; ends = "wrap" if loop else "nearest"
    line = lambda v: list(zip(t, v))
    give = {s: np.zeros(n) for s in SIDES}; best, pace = None, 1.0
    for turn in range(rounds + 8):
        if turn >= rounds:  # an arm that does nothing hangs as far off, and one that does something has its elbow as far out, as the trunk asks for that comes to it
            meets = [a.lies for a in arms.values() if isinstance(a.lies, Claps)][:1]; [m.now(b, c, "Right") for m in meets]; deep = {s: sunk(b, c, s, bool(meets)) for s in SIDES} if getattr(b, "worn", None) else {}; cost = max([3 * d[2] + d[3] for d in deep.values()] or [0]) + max([2 * m.off for m in meets if deep] or [0])
            if best is None or cost < best[0]:
                best = cost, c, give, deep
            else:
                pace *= .5  # it went too far, or the wrong way: from the best there was, by less
            if cost < .0024 or turn == rounds + 7:
                c = best[1]; break
            give = {s: np.minimum(best[2][s] + pace * (2.0 / (.75 * b.arm[s][0]) if s in arms else 2.4) * np.interp(t, d[0], d[1] + .001 * np.minimum(1, d[1] / .0008)), .30 if s in arms and arms[s].lies else .8) for s, d in best[3].items()}
            if not loop:  # as one stood at first one stands again
                edge = 1 - soft(t / .45) * soft((end - t) / .45); give = {s: g + (min(g[0], g[-1]) - g) * edge for s, g in give.items()}
        chest = np.eye(3)[None].repeat(n, 0) if c is None else c["world"][CHEST] @ b.world[b.of[CHEST]].T; told = {}
        for s, a in arms.items():
            k = SIDES[s]; m = np.array([k, 1, 1]); S = b.at(s + "Arm")[None].repeat(n, 0) if c is None else c["places"][s + "Arm"]; long = b.arm[s]; lies = a.lies and a.lies.now(b, c, s, turn <= rounds)
            rows = [(x[0], *(rest[s] if isinstance(x[1], str) else x[1:]), x[1] is not HANGS) for x in a.keys]
            if lies:  # the ways the arm has with the hand where it lies
                rows = [(x[0], *lies.key(b, c, s, *x[1:]), True) if x[1] == "lies" else r for x, r in zip(a.keys, rows)]
            of = lambda i, late=0.0, soft_=.055: run([(x[0], x[i]) for x in rows], t, late, soft_, end if loop else None); free = of(5, 0, .08); turned = lambda v: unit(v * m * (1 - free) + np.einsum("tij,tj->ti", chest, v * m) * free)
            u, f = turned(unit(of(1))), turned(unit(of(2))); hand_f = f
            u = np.einsum("tij,tj->ti", turns(chest[:, :, 2], k * give[s]), u)
            if a.sway:
                swing, after = a.sway(t); ahead = chest[:, :, 2]; f = np.einsum("tij,tj->ti", turns(ahead, -k * swing), f); hand_f = np.einsum("tij,tj->ti", turns(ahead, -k * after), f)
            F = handed(hand_f, turned(unit(of(3, a.late))), of(4, a.late), k); p = S + u * long[0] + f * long[1]
            if lies:
                p, F = lies.kept(b, p, F, t, s)
            up = free[:, 0]; told[s] = Hand([(t[i], p[i], F[i][:, 0], F[i][:, 1], np.zeros(3)) for i in range(n)], [(x[0] + 1.6 * a.late * (0 < x[0] < end), lies.shape if isinstance(x[1], str) and x[1] == "lies" else x[1]) for x in a.shape], elbow=u * m, bulge=0, lift=gaussian_filter1d(up, 2, mode=ends), down=np.ones(n))  # the elbow is where it is told
        told.update({s: Hand([(0, None)], [(0, "loose")], aside=give[s]) for s in SIDES if s not in arms}); c = solve(b, end, told, look=look, hips=[(x, (q[0] + aside * v, q[1] - .006 * v * v, q[2])) for x, q, v in zip(t, h, w)], tilt=line(lean + tip * w), seed=seed, loop=loop, after=0, **more)
        if lifted:
            raised(b, c, {s: track(v, t, .06)[:, 0] for s, v in lifted.items()})
    c["body"] = b; c["at"] = {s: hand_at(b, c, s) for s in arms}; c["props"], c["met"], c["missed"] = {}, {}, {}; return helped(b, c)


def run(keys, t, late=0.0, even_=.055, round_=None):
    """A value through its keys, so many seconds late; `round_`: how long a round takes of what goes round."""
    at, v = np.array([k for k, _ in keys], float), np.array([np.atleast_1d(np.asarray(x, float)) for _, x in keys]); d = t[1] - t[0]
    if round_:
        at, v = np.concatenate([at[:-1] - round_, at[:-1], at + round_]), np.concatenate([v[:-1], v[:-1], v]); out = PchipInterpolator(at, v, axis=0)(t[:-1] - late); out = gaussian_filter1d(out, even_ / d, axis=0, mode="wrap"); return np.concatenate([out, out[:1]])
    return gaussian_filter1d(PchipInterpolator(at, v, axis=0)(np.clip(t - late, at[0], at[-1])), even_ / d, axis=0, mode="nearest")


class Lies:
    """A hand laid on the body from `a` to `z` (seconds). `bone`: what it goes with; `spot`: b -> (place on it as the body stands, the way out of it there); `way`: where the fingers point, [outwards, up, ahead]; `press`: how the hand is
    before its fingers close on what is there; `along`: which spot of the hand comes there (shares of the way to the knuckles, across towards the thumb, out of the palm); `pole`: where the elbow is; `facing`: the way of the palm, when it is not laid flat; `into`: the way it comes on to it then; `thumb`: ways of a thumb to be tried, the first that lies on it best is taken; `tip`: the index straightens till its end is on it."""

    def __init__(self, a, z, bone, spot, way, pole, press=SOFT, along=(.95, 0), facing=None, closes=True, tilts=(0, .12, .25, .40), rolls=(-.5, -.25, 0, .25, .5), wide=.055, into=None, thumb=None, tip=False):
        self.a, self.z, self.bone, self.spot, self.way, self.pole, self.press, self.along, self.facing, self.closes, self.tilts, self.rolls, self.wide = a, z, bone, spot, unit(way), np.array(pole, float), press, along, facing, closes, tilts, rolls, wide; self.into, self.thumb, self.tip = into, thumb, tip; self.p, self.taps, self.off = None, [], .055

    def ridden(self, b, c, i):
        """Where the bone is that it goes with, and how far it is turned from how it stands."""
        return c["bones"][0][i, b.of[self.bone]], c["bones"][1][i, b.of[self.bone]] @ b.world[b.of[self.bone]].T

    def now(self, b, c, s, again=True):
        """Fits the hand to what is there in the middle of its stay."""
        c = c or solve(b, .2, {}); self.c = c = {**c, "bones": bones(b, c)}
        if not again:
            return self
        n = len(c["times"]); i = min(n - 1, int((self.a + self.z) / 2 * FPS)); O, R = self.ridden(b, c, i); k = SIDES[s]; m = np.array([k, 1, 1]); base = b.at(self.bone); points, ways = dressed(b, c, i); far = skin_far(points, ways); sk = grip.skin(b, s); S = c["places"][s + "Arm"][i]; best = None; a = b.knuckle; chest = c["world"][CHEST][i] @ b.world[b.of[CHEST]].T; pole = unit(chest @ (self.pole * m)); aside = unit(chest @ m * [1, 0, 1]); along, thick = forearm(b, s)
        for number, (spot, out) in enumerate(self.spot(b)):  # the first is the one that is meant, the others are for an arm that does not come there well
            place = O + R @ (spot - base); near = np.linalg.norm(points - place, axis=1); j = np.argsort(near)[:400]; j = j[(near[j] < self.wide) & (ways[j] @ (R @ out) > .3)]; N0 = unit(ways[j].mean(0)) if len(j) > 5 and self.facing is None else unit(R @ (out if self.facing is None else -np.asarray(self.facing) * m))
            for roll in self.rolls:
                f0 = R @ (self.way * m); f0 = unit(f0 - (f0 @ N0) * N0); f0 = turns(N0[None], [roll * k])[0] @ f0
                for tilt in self.tilts:
                    G = frame(f0, -N0); G = turns(np.cross(G[:, 0], G[:, 1])[None], [tilt])[0] @ G; q = place - G @ np.array([a * self.along[0], a * sum(self.along[2:]), -k * a * self.along[1]]) + N0 * (.012 + b.palm(s))  # the fingers lie on it, the heel of the hand stands off
                    for x in (0, .5, 1.0, 1.7, 3.0):  # the elbow farther out where the forearm would lie in the clothes
                        to = unit(pole + x * aside); e = elbow(b, s, S, q, to); fore = unit(q - e); bend = np.degrees(bends(G, fore, k)); heel = 0 if self.into is None else max(0, .058 - float(far((q - N0 * (.012 + b.palm(s)))[None])[0])); deep = max(0, float((thick + .005 - far(e + (q - e) * along[:, None])).max())); cost = max(0, np.hypot(bend[0] / 34, bend[1] / 19) - .55) ** 2 * 30 + (roll / .7) ** 2 + ((tilt - (0 if self.into is None else np.mean(self.tilts))) / .5) ** 2 + .25 * x + (deep / .006) ** 2 + .12 * number + (heel / .010) ** 2 + (max(0, .74 - (S[1] - e[1]) / b.arm[s][0]) / .10) ** 2  # an upper arm no farther from the trunk than 42 degrees
                        if best is None or cost < best[0]:
                            best = cost, G, q, tilt, chest.T @ to * m, N0 if self.into is None else unit(R @ (-np.asarray(self.into, float) * m)); self.way_of = dict(bend=bend.round(1).tolist(), roll=roll, tilt=tilt, out=x, deep=round(1000 * deep, 1), spot=number, cost=round(cost, 2))
        _, F, p, tilt, self.at_elbow, N = best; v = grip.flat(self.press).copy(); seen = lambda w, h: far((sk.posed(w) + [0, 0, 0]) @ F.T + p + N * h); lay = sk.of("") | sk.of("1")

        def down(w, rows):  # how far it goes along the way in till it lies on it
            lo, hi = -.09, .06
            for _ in range(16):
                q = (lo + hi) / 2; lo, hi = (lo, q) if seen(w, q)[rows].min() > .0007 else (q, hi)
            return hi
        if self.closes:
            v[:12] = np.minimum(v[:12], .05); v[[0, 3, 6, 9]] = -tilt; h = down(v, lay | sk.of("Index2") | sk.of("Middle2") | sk.of("Ring2")); at = p + N * h; world = lambda q: far(q @ F.T + at); v = grip.close(sk, v, world, start=-tilt - .12, most=(.9, .8, .5), pace=(1, .7, .5)); v = thumbed(sk, v, world)
        else:
            at = p + N * down(v, ~sk.of("Thumb") if self.thumb else np.ones(len(sk.points), bool)); world = lambda q: far(q @ F.T + at)
            if self.tip:
                ends = [(abs(world(sk.posed(w))[sk.of("Index")].min() - .0008) + .0004 * x, w) for x in np.arange(0, 1.01, .05) for z in (0, -.12, -.24) for w in [np.concatenate([[v[0] + z], v[1:3] * (1 - x), v[3:]])] if world(sk.posed(w))[sk.of("Index")].min() > .0004]; v = min(ends, key=lambda x: x[0])[1] if ends else v
            if self.thumb:
                v = beside(sk, v, world, self.thumb)
        if getattr(b, "worn", None):  # the clothes as they are, not told by their points: once more, first the hand, then each finger
            sheer = shell_far(b, c, i, s); reach = lambda w, h: sheer(sk.posed(w) @ F.T + at + N * h)
            if self.closes:
                lo, hi = -.012, .012; rows = lay
                for _ in range(7):
                    q = (lo + hi) / 2; lo, hi = (lo, q) if reach(v, q)[rows].min() > .0006 else (q, hi)
                at = at + N * hi; lo, hi = np.full(5, -.45), np.full(5, .35); who = [sk.of(f) for f in (*grip.FINGERS, "Thumb")]; bent = lambda x: np.concatenate([v[:12] + np.ravel([[q, .4 * q, .2 * q] for q in x[:4]]), v[12:14], [v[14] + x[4]], v[15:]])
                for _ in range(7):
                    q = (lo + hi) / 2; d = reach(bent(q), 0); ok = np.array([d[r].min() > .0006 for r in who]); lo, hi = np.where(ok, q, lo), np.where(ok, hi, q)
                v = bent(lo)
            else:
                lo, hi = -.012, .012
                for _ in range(8):
                    q = (lo + hi) / 2; lo, hi = (lo, q) if reach(v, q).min() > .0006 else (q, hi)
                at = at + N * hi
            world = lambda q: sheer(q @ F.T + at); found = None; b0, b1 = b.at(s + "ForeArm"), b.at(s + "Hand"); mine = b.points[np.isin(b.strong, (s + "ForeArm", s + "ElbowHelper")) & (b.part == "skin")][::3] - b0
            for x in (0, .3, .6, 1.0, 1.5, 2.2, 3.0, 4.5):  # the elbow as low as leaves the forearm outside
                to = unit(pole + x * aside); e = elbow(b, s, S, at, to); fore = unit(at - e); bend = np.degrees(bends(F, fore, k)); deep = max(0, .001 - float(sheer(mine @ (frame(fore, F[:, 1]) @ frame(b1 - b0, b.hand[s][:, 1]).T).T + e).min())); cost = deep / .001 + .4 * x + 20 * max(0, np.hypot(bend[0] / 34, bend[1] / 19) - .95)
                if found is None or cost < found[0]:
                    found = cost, chest.T @ to * m; self.way_of.update(out=x, deep=round(1000 * deep, 1), bend=bend.round(1).tolist())
            self.at_elbow = found[1]
        self.shape = v; d = world(sk.posed(v)); self.told = {f or "palm": round(1000 * float(d[sk.of(f)].min()), 1) for f in ("", *grip.FINGERS, "Thumb")}; self.p, self.F, self.N = R.T @ (at - O), R.T @ F, R.T @ N; return self

    def there(self, b, c, i, off=0.0):
        O, R = self.ridden(b, c, i); return O + R @ (self.p + self.N * off), R @ self.F

    def key(self, b, c, s, word, off=0.0, second=None, aside=(0, 0, 0)):
        """The arm with the hand where it lies, or so far off it, in the words of a key."""
        c = self.c; k = SIDES[s]; m = np.array([k, 1, 1]); i = min(len(c["times"]) - 1, int((self.a + self.z) / 2 * FPS)); p, F = self.there(b, c, i, off); chest = c["world"][CHEST][i] @ b.world[b.of[CHEST]].T; p = p + chest @ (np.array(aside) * m); S = c["places"][s + "Arm"][i]; e = elbow(b, s, S, p, chest @ (self.at_elbow * m)); f = unit(p - e); own = lambda v: chest.T @ v * m
        return own(unit(e - S)), own(f), own(F[:, 1]), bends(F, f, k)

    def kept(self, b, p, F, t, s):
        """The way of the hand with it exactly there while it lies, going with what it lies on."""
        n = len(t); c = self.c; w = soft((t - self.a + .32) / .14) * (1 - soft((t - self.z - .18) / .14)); off = self.off * (1 - soft((t - self.a + .23) / .23) + soft((t - self.z) / .23)); on = np.flatnonzero(w > 0)  # the last of the way straight on to it, and straight off
        for i in on if len(c["times"]) == n else ():
            q, G = self.there(b, c, i, off[i] + sum(h * soft((t[i] - x) / ((y - x) / 2)) * soft((y - t[i]) / ((y - x) / 2)) for x, y, h in self.taps)); p[i] = p[i] * (1 - w[i]) + q * w[i]; r = Rotation.from_matrix(F[i]); F[i] = (Rotation.from_rotvec((Rotation.from_matrix(G) * r.inv()).as_rotvec() * w[i]) * r).as_matrix()
        return p, F


def bones(b, c):
    import toon_clear as clear
    _, own, hips = clear.laid_out(b, c); return clear.walk(b, own, hips)


def elbow(b, s, S, p, pole):
    """Where the elbow is with the wrist at `p`."""
    up, fore = b.arm[s]; d = p - S; far = min(np.linalg.norm(d), .995 * (up + fore)); d = unit(d); q = unit(pole - (pole @ d) * d); x = np.clip((up ** 2 + far ** 2 - fore ** 2) / (2 * up * far), -1, 1); return S + d * up * x + q * up * np.sqrt(1 - x * x)


def forearm(b, side):
    """How thick (half) the forearm is along its length: (shares from the elbow to the wrist, metres)."""
    key = "thick" + side
    if not hasattr(b, key):
        a, z = b.at(side + "ForeArm"), b.at(side + "Hand"); d = z - a; q = b.points[np.isin(b.strong, (side + "ForeArm", side + "WristHelper", side + "ElbowHelper"))]; u = (q - a) @ d / (d @ d); r = np.linalg.norm(q - a - u[:, None] * d, axis=1); at = np.arange(.05, 1, .1); setattr(b, key, (at, np.array([np.quantile(r[abs(u - x) < .08], .5) if (abs(u - x) < .08).any() else .03 for x in at])))
    return getattr(b, key)


def as_posed(b, c, i, r):
    """Points of the body (rows `r`) at a picture: places, and the ways out."""
    P, W = c["bones"]; at = np.array([b.of.get(n, 0) for n in b.sharers])[b.shared[r]]; T = np.einsum("bij,bkj->bik", W[i], b.world); go = P[i] - np.einsum("bij,bj->bi", T, b.place); w = b.shares[r] / b.shares[r].sum(1, keepdims=True)
    return np.einsum("vk,vki->vi", w, np.einsum("vkij,vj->vki", T[at], b.points[r]) + go[at]), unit(np.einsum("vk,vkij,vj->vi", w, T[at], b.normals[r]))


def covers(b):
    """Which points are clothes and skin of trunk, thighs and head, without the arms."""
    if not hasattr(b, "covers"):
        own = np.array([not any(w in n for w in ("ForeArm", "Hand", "Elbow", "Wrist")) and not n.endswith("Arm") and not n.endswith(("Foot", "ToeBase", "Toe_End")) for n in b.sharers]); arm = np.array([any(w in n for w in ("Arm", "Hand", "Elbow", "Wrist")) for n in b.sharers])
        ok = np.isin(b.part, ("skin", "top", "bottom", "worn")) & own[b.shared[np.arange(len(b.points)), b.shares.argmax(1)]] & ((b.shares * arm[b.shared]).sum(1) < .3) & (np.linalg.norm(b.normals, axis=1) > .5); b.covers = np.flatnonzero(ok)
    return b.covers


def dressed(b, c, i):
    """Those points at a picture: places, and the ways out."""
    return as_posed(b, c, i, covers(b))


def skin_far(points, ways):
    """How far places are from a surface told by its points (below nought: in it)."""
    tree = cKDTree(points)

    def far(q):
        d, i = tree.query(q, k=6); up = ((q[:, None] - points[i]) * ways[i]).sum(-1); w = 1 / (d + .002) ** 2; up = (up * w).sum(1) / w.sum(1); near = d[:, 0]; return np.where(near < .03, np.where(near > .012, np.maximum(abs(up), .7 * near) * np.sign(up), up), near)
    return far


def shell_far(b, c, i, side):
    """How far places are from what a person wears, and their skin, by its very surface (as far as 2 cm; beyond that 2 cm)."""
    pts = b.worn.all_posed(*c["bones"], i, {}); shells = [x for n, x in b.worn.shells[side].items() if n != "other arm"]

    def far(q):
        out = np.full(len(q), .02)
        for x in shells:
            d = x.deep(pts, q, signed=True)[0]; out = np.where(d != 0, np.minimum(out, -d), out)
        return out
    return far


def thumbed(sk, v, far):
    """The thumb beside the hand, down as far as it lies on it too."""
    rows = sk.of("Thumb"); best = None
    for x in np.arange(-.5, .9, .05):
        w = v.copy(); w[12:17] = [.62, .75, x, .08, .12]; d = far(sk.posed(w))[rows].min(); cost = abs(d - .0008) * (5 if d < .0004 else 1) + .0004 * abs(x)
        if best is None or cost < best[0]:
            best = cost, w
    return best[1]


def beside(sk, v, far, ways):
    """The thumb on what the fingers lie on, from its own side: the way of `ways`, and the bend, that brings its last bone nearest without going in."""
    rows, end = sk.of("Thumb"), sk.of("Thumb3"); best = None
    for number, way in enumerate(ways):
        for x in np.arange(-.1, .95, .07):
            for y in (.05, .25, .45):
                w = v.copy(); w[12:17] = [*way, x, y]; d = far(sk.posed(w)); cost = abs(d[end].min() - .0008) + 8 * max(0, .0005 - d[rows].min()) + .0002 * number
                if best is None or cost < best[0]:
                    best = cost, w
    return best[1]


def sunk(b, c, side, meets=False):
    """How deep (metres) an arm is in what is worn, over time: (seconds, depth evened out, the deepest, and how far the upper arm presses on the clothes more than when it hangs). `meets`: the hands are meant to be on each other, which is seen to elsewhere, and with both arms before the chest the pressing counts for no more than 2 cm: a wide shirt never lets go of them."""
    import toon_clear as clear
    P, W = c["bones"] = bones(b, c); at = list(range(0, len(P), 2)); hit = clear.looked(b.worn, P, W, side, at); d = np.array([max([float(r[2].max()) for r in hit.get(i, []) if not (meets and r[0] == "other arm")] or [0.0]) for i in at]); press = np.interp(at, at[::3], [min(pressed(b, c, i, side), .02 if meets else 1) for i in at[::3]])
    return np.array(at) / FPS, gaussian_filter1d(maximum_filter1d(np.maximum(d, press), 9, mode="nearest"), 3, mode="nearest"), float(d.max()), float(press.max())


def pressed(b, c, i, side, free=None):
    """How far the lower half of the upper arm is in the side of the trunk at a picture, over what it is as one stands."""
    if free is None:
        if "stands" not in b.__dict__:
            still = solve(b, .2, {}); still["bones"] = bones(b, still); b.stands = {s: max(.003, pressed(b, still, 0, s, 0.0) + .001) for s in SIDES}
        free = b.stands[side]
    a, z = b.at(side + "Arm"), b.at(side + "ForeArm"); key = "inner" + side
    if key not in b.__dict__:
        setattr(b, key, np.flatnonzero(((b.shares * np.array([n == side + "Arm" for n in b.sharers])[b.shared]).sum(1) > .9 * b.shares.sum(1)) & (b.part == "skin") & ((b.points - a) @ (z - a) / ((z - a) @ (z - a)) > .5)))
    if "sides" not in b.__dict__:
        covers(b); trunk = np.array([n in ("Hips", "Spine", "Spine1", "Spine2") for n in b.sharers]); r = b.covers[(b.shares[b.covers] * trunk[b.shared[b.covers]]).sum(1) > .6 * b.shares[b.covers].sum(1)]; top = r[b.part[r] == "top"]; b.sides = top if len(top) else r  # what is outermost there
    r = getattr(b, key)
    if not len(r):
        return 0.0
    q = as_posed(b, c, i, r)[0]; p, n = as_posed(b, c, i, b.sides); d, j = cKDTree(p).query(q); deep = ((p[j] - q) * n[j]).sum(1); deep = np.where((deep > .6 * d) & (d < .1), deep, 0); return max(0.0, float(np.sort(deep)[-max(3, len(r) // 25):].mean()) - free)


def turns(axes, angles):
    return Rotation.from_rotvec(unit(axes) * np.asarray(angles)[:, None]).as_matrix()


def raised(b, c, up):
    """The collar bones lifted so far (radians, over time), the arms going up with them as they are."""
    chest = c["world"][CHEST] @ b.world[b.of[CHEST]].T
    for s, a in up.items():
        k = SIDES[s]; W = c["world"][s + "Shoulder"]; new = turns(chest[:, :, 2], k * a) @ W; P = c["places"][s + "Shoulder"]; go = np.einsum("tij,j->ti", new - W, b.local[b.of[s + "Arm"]])
        write = lambda bone, m: c["turns"].__setitem__(bone, even(Rotation.from_matrix(m).as_quat())); write(s + "Shoulder", np.swapaxes(c["world"][CHEST], 1, 2) @ new); write(s + "Arm", np.swapaxes(new, 1, 2) @ c["world"][s + "Arm"]); c["world"][s + "Shoulder"] = new
        for x in ("Arm", "ForeArm", "Hand"):
            c["places"][s + x] = c["places"][s + x] + go
    return c


def even(q):
    flip = np.where((q[1:] * q[:-1]).sum(1) < 0, -1.0, 1.0); return np.round(q * np.concatenate([[1.0], np.cumprod(flip)])[:, None], 5).tolist()


def helped(b, c):
    """The helpers of shoulder, elbow and wrist turn half as far as their joints: written down, so that the skin there neither folds nor wrings."""
    import toon_clear as clear
    _, own, _ = clear.laid_out(b, c); own = clear.helped(b, own)
    for s in SIDES:
        for _, _, h in clear.HELPERS:
            if s + h in b.of:
                c["turns"][s + h] = even(Rotation.from_matrix(own[:, b.of[s + h]]).as_quat())
    return c


def asker(b, x=.05):
    """The face of who stands before one."""
    return np.array([x, b.high + .15, 1.25])


def spot_on(b, x, y, bones=("Spine", "Spine1", "Spine2", "Hips")):
    """The clothes on the trunk before one at a place across and a height, and the way out of them there."""
    key = ("front", bones)
    if key not in b.__dict__.setdefault("fronts", {}):
        ok = np.isin(b.strong, bones) & np.isin(b.part, ("skin", "top", "bottom")) & (b.normals[:, 2] > .2); b.fronts[key] = b.points[ok], b.normals[ok]
    p, n = b.fronts[key]; j = np.argsort((p[:, 0] - x) ** 2 + (p[:, 1] - y) ** 2)[:12]; return np.array([x, y, np.quantile(p[j, 2], .8)]), unit(n[j].mean(0))


def past(b, up=-.34):
    """The arm on its way by the side of the belly, up to the front of the body or down from it: the farther out the more of a belly there is, unless the forearm is folded `up` and goes over it."""
    out = .30 + 1.6 * b.belly() * float(np.clip((.45 - up) / .55, 0, 1)); return [.46, -.86, .20], unit([out, up, .86]), [-.8, -.2, .3], (.12, 0)


def flattened(b, side, shape):
    """A hand with its fingers laid back till they stand out no farther than its palm: so far as fingers go back."""
    sk = grip.skin(b, side); v = grip.flat(shape).copy(); palm = sk.posed(v)[sk.of("")][:, 1].max()
    for j, f in enumerate(grip.FINGERS):
        lo, hi = -.55, float(v[3 * j])
        for _ in range(12):
            x = (lo + hi) / 2; w = v.copy(); w[3 * j] = x; lo, hi = (x, hi) if sk.posed(w)[sk.of(f)][:, 1].max() < palm + .006 else (lo, x)
        v[3 * j] = lo
    return v


class Claps:
    """Two hands that meet palm to palm before the chest: `gap`: t -> how far apart (metres) their skins are; from `a` to `z` they go so; at the last of the `beats` they `stay` together so long."""

    def __init__(self, b, middle, ways, gap, a, z, shape, poles, beats, stay=0.0):
        self.stay, self.off = stay, 0.0; self.beats, self.more, self.trim = beats, np.zeros(len(beats)), np.zeros(len(beats))
        self.middle, self.ways, self.gap, self.a, self.z, self.shape, self.poles, self.c = np.asarray(middle, float), ways, gap, a, z, {h: flattened(b, h, shape) for h in SIDES}, poles, None; s, l = grip.skin(b, "Right"), grip.skin(b, "Left"); self.hold = {}
        for side, k in SIDES.items():
            F = frame(*ways[side]); self.hold[side] = F, -F @ np.array([b.knuckle * .80, 0, 0])
        (p, n), (q, _) = ((y[0] @ self.hold[h][0].T + self.hold[h][1], y[1] @ self.hold[h][0].T) for x, h in ((s, "Right"), (l, "Left")) for y in [x.posed(self.shape[h], True)]); self.axis = unit(ways["Right"][1]); far = skin_far(p, n); apart = lambda m: far(q + self.axis * m).min(); m = .12
        while m > 0 and apart(m) > .0003:  # brought together until the skins just touch
            m -= .004
        lo, hi = m, m + .004
        for _ in range(6):
            m = (lo + hi) / 2; lo, hi = (lo, m) if apart(m) > .0003 else (m, hi)
        self.touch = hi

    def now(self, b, c, s, again=True):
        """What the hands were still apart (or too near) at each beat is made good: told by where they are, and once they are there, for the last millimetres, by their very skins."""
        if c is not None and c is self.c:  # looked at already
            return self
        if c is not None and self.c is not None and s == "Right" and len(c["times"]) > 9:  # once the hands have been brought together
            chest = c["world"][CHEST] @ b.world[b.of[CHEST]].T; way = chest @ self.axis; at = {h: hand_at(b, c, h) for h in SIDES}; off = {h: at[h][0] - chest @ self.hold[h][1] for h in SIDES}; apart = ((off["Left"] - off["Right"]) * way).sum(1); near = [range(int(round(x * FPS)) - 2, int(round(x * FPS)) + 3) for x in self.beats]
            left = np.array([apart[list(r)].min() for r in near]) - self.touch + self.trim; self.more += left; self.left = (1000 * left).round(1).tolist()
            self.off = float(abs(left).max())
            if self.off < .006:
                worn, pose, self.off = getattr(b, "worn", None), bones(b, c), 0.0
                for j, r in enumerate(near):
                    i = r[int(apart[list(r)].argmin())]
                    if worn:  # skin against skin, both ways
                        d = np.concatenate([worn.shells[h]["other arm"].deep(pts, pts[worn.arm[h]].astype(float), signed=True)[0] for x in (i - 1, i, i + 1) for pts in [worn.all_posed(*pose, x, {})] for h in ("Right", "Left")]); skins = -float(d[d != 0].max()) if d.any() else .02
                    else:
                        (p, n), (q, _) = ((y[0] @ at[h][1][i].T + at[h][0][i], y[1] @ at[h][1][i].T) for h in ("Right", "Left") for y in [grip.skin(b, h).posed(np.asarray(c["shape"][h][i]), True)]); skins = float(skin_far(p, n)(q).min())
                    self.off = max(self.off, abs(skins - .0003)); go = np.clip(skins - .0003, -.008, .008); self.trim[j] += go; self.more[j] += go
        self.c = c; return self

    def put(self, b, s, t, chest, O):
        F, at = self.hold[s]; k = SIDES[s]; g = np.asarray(self.gap(t), float); g = 2 * g - gaussian_filter1d(g, .05 * FPS, mode="nearest") if len(g) > 1 else g; g = g - sum(m * np.exp(-.5 * ((t - np.clip(t, x - .06, x + stay + .06)) / .07) ** 2) for x, m, stay in zip(self.beats, self.more, (*[0] * (len(self.beats) - 1), self.stay))); far = self.touch / 2 + g * (.42 if k > 0 else .58); p = self.middle - b.at(CHEST) + at + k * far[:, None] * self.axis  # what `solve` evens out is put on before; the right one beats, the left one comes to meet it
        return O + np.einsum("tij,tj->ti", chest, p), chest @ F

    def key(self, b, c, s, word, when):
        chest, O = (np.eye(3)[None], b.at(CHEST)[None]) if c is None else (c["world"][CHEST][:1] @ b.world[b.of[CHEST]].T, c["places"][CHEST][:1]); p, F = self.put(b, s, np.array([when]), np.eye(3)[None], b.at(CHEST)[None]); k = SIDES[s]; m = np.array([k, 1, 1]); S = b.at(s + "Arm"); e = elbow(b, s, S, p[0], np.array(self.poles[s]) * m); f = unit(p[0] - e); return unit(e - S) * m, f * m, F[0][:, 1] * m, bends(F[0], f, k)

    def kept(self, b, p, F, t, s):
        c = self.c
        if c is None:
            return p, F
        w = soft((t - self.a + .16) / .16) * (1 - soft((t - self.z) / .16)); q, G = self.put(b, s, t, c["world"][CHEST] @ b.world[b.of[CHEST]].T, c["places"][CHEST]); r = Rotation.from_matrix(F); go = (Rotation.from_matrix(G) * r.inv()).as_rotvec(); return p + (q - p) * w[:, None], (Rotation.from_rotvec(go * w[:, None]) * r).as_matrix()


# ---- the movements
def wave(b):
    """Hello, or goodbye: sees who it is, the hand comes up beside the head with the elbow out and low, its palm to the other, the forearm swings wide a few times with the hand trailing after it, less and less, and falls."""
    end = 3.9; who = asker(b); up = ([.62, -.76, .16], [.26, .95, .14], [.0, .06, 1.0], (-.10, -.04))

    def sway(t):
        a = soft((t - .72) / .25) * (1 - .35 * soft((t - 1.3) / 1.0)) * (1 - soft((t - 2.35) / .5)); beat = lambda t: np.sin(2 * np.pi * 1.7 * (t - .76)); return .40 * a * beat(t), .30 * a * beat(t - .09)
    arm = Arm([(0, HANGS), (.16, HANGS), (.48, [.50, -.84, .22], [.44, -.02, .90], [-.5, -.3, .8], (.10, 0)), (.88, *up), (2.62, *up), (3.02, [.50, -.84, .20], [.40, -.10, .92], [-.6, -.4, .5], (.12, 0)), (3.55, HANGS), (end, HANGS)], [(0, "loose"), (.40, SOFT), (.80, OPEN), (2.6, OPEN), (3.05, SOFT), (3.6, "loose"), (end, "loose")], sway)
    return act(b, end, {"Right": arm}, [(0, (0, 0, 0)), (.30, ("at", who, 0)), (.75, ("at", who, -.09)), (1.5, ("at", who, .05)), (2.4, ("at", who, -.02)), (3.2, (0, .02, 0)), (end, (0, 0, 0))], weight=[(0, 0), (.15, 0), (.9, .55), (2.4, .5), (3.4, 0), (end, 0)], bend=[(0, 0), (.3, 0), (.8, -.03), (2.2, .015), (3.3, 0), (end, 0)], twist=[(0, 0), (.2, 0), (.8, .05), (2.4, .04), (3.4, 0), (end, 0)], seed=203)


def shrug(b):
    """«Tanto faz»: the shoulders go up, the forearms open with the palms to the sky, the head goes to the side; a moment of it, and all of it falls."""
    end = 2.9; who = asker(b); top = ([.48, -.87, .02], [.62, .12, .76], [.10, .95, .15], (-.22, -.05)); arms = {}
    for s, late in (("Right", 0), ("Left", .04)):
        go = lambda x, late=late: x + late * (0 < x < end); arms[s] = Arm([(0, HANGS), (go(.18), HANGS), (go(.72), *top), (go(.84), [.49, -.86, .03], [.66, .19, .72], *top[2:]), (go(1.45), *top), (go(2.35), HANGS), (end, HANGS)], [(0, "loose"), (go(.35), "loose"), (go(.78), OPEN), (go(1.5), OPEN), (go(2.1), "loose"), (end, "loose")])
    up = [(0, 0), (.16, -.02), (.30, 0), (.76, .52), (1.35, .48), (1.85, -.03), (2.2, 0), (end, 0)]
    return act(b, end, arms, [(0, (0, 0, 0)), (.25, ("at", who, 0)), (.75, ("at", who, .22)), (1.4, ("at", who, .20)), (2.2, (0, .02, .02)), (end, (0, 0, 0))], weight=[(0, 0), (.2, 0), (.9, .35), (1.5, .35), (2.5, 0), (end, 0)], bend=[(0, 0), (.2, .01), (.8, -.035), (1.4, -.03), (2.1, .012), (2.6, 0), (end, 0)], lifted={"Right": up, "Left": up}, seed=205)


def yes(b):
    """Yes: the chin comes up a little and goes well down, neck and chest with it, a smaller nod after it, and a last hint of one."""
    end = 2.6; who = asker(b)
    return act(b, end, {}, [(0, (0, 0, 0)), (.20, (.02, -.09, 0)), (.55, (.02, .42, .02)), (.68, (.02, .41, .02)), (1.00, (.02, -.03, .02)), (1.30, (.02, .29, .02)), (1.62, (.01, .0, .01)), (1.86, (.01, .10, 0)), (2.2, (0, 0, 0)), (end, (0, 0, 0))], bend=[(0, 0), (.22, -.025), (.62, .095), (1.02, .015), (1.36, .065), (1.72, .008), (2.2, 0), (end, 0)], weight=[(0, 0), (.6, .3), (1.5, .2), (2.3, 0), (end, 0)], seed=207)


def no(b):
    """No: the head well to one side, the other, and less, the chin a little down, the chest a little against it, the weight off the other."""
    end = 3.1; d = .07
    return act(b, end, {}, [(0, (0, 0, 0)), (.12, (0, .03, 0)), (.42, (.50, d, .04)), (.86, (-.52, d, -.04)), (1.28, (.44, d, .03)), (1.68, (-.33, d, -.02)), (2.06, (.18, .05, .01)), (2.42, (-.04, .02, 0)), (2.75, (0, 0, 0)), (end, (0, 0, 0))], twist=[(0, 0), (.14, 0), (.48, -.09), (.92, .10), (1.34, -.08), (1.74, .06), (2.12, -.03), (2.6, 0), (end, 0)], weight=[(0, 0), (.6, -.45), (1.8, -.35), (2.7, 0), (end, 0)], bend=[(0, 0), (.4, -.03), (1.6, -.025), (2.6, 0), (end, 0)], seed=209)


def thanks(b):
    """Thanks: the hand comes to the heart and stays there while the head bows, the eyes come back up, the hand goes."""
    end = 3.9; who = asker(b); y = b.high - .12 * b.reach / .46
    heart = Lies(.95, 2.65, CHEST, lambda b: [spot_on(b, x, h) for h in (y, y + .03, y + .06, y - .03) for x in (.025, .0, -.025, -.05)], [-.70, .62, .1], [.40, -.90, .15])
    arm = Arm([(0, HANGS), (.20, HANGS), (.48, *past(b)), (.72, "lies", .055), (.95, "lies"), (2.65, "lies"), (2.90, "lies", .05), (3.15, *past(b)), (3.60, HANGS), (end, HANGS)], [(0, "loose"), (.35, SOFT), (.70, OPEN), (.88, "lies"), (2.65, "lies"), (2.95, SOFT), (3.35, "loose"), (end, "loose")], lies=heart)
    c = act(b, end, {"Right": arm}, [(0, (0, 0, 0)), (.25, ("at", who, 0)), (.95, ("at", who, .03)), (1.45, (.02, .36, .06)), (1.80, (.02, .35, .06)), (2.35, ("at", who, .06)), (3.1, (0, .02, .01)), (end, (0, 0, 0))], bend=[(0, 0), (.6, 0), (1.45, .15), (1.80, .15), (2.5, .01), (3.2, 0), (end, 0)], weight=[(0, 0), (1.0, .3), (2.5, .3), (3.4, 0), (end, 0)], seed=211); c["lies"] = heart.told; return c


FOLDED = ((1.42, 1.62, .95), (1.44, 1.65, .98), (1.44, 1.62, .98), (1.42, 1.55, .95))
UPRIGHT = (.03, .06, .03)
IN, OVER, OUT = ((-.05, .70, .95), (.45, .55)), ((-.60, .80, .42), (.5, .5)), ((1.0, .30, -.05), (.0, .02))  # the thumb over the folded fingers or across the palm, close over fingers that stay folded, and out


def shown(many):
    """A hand that shows so many fingers, from the index on, the thumb last."""
    return (*(UPRIGHT if j < many else FOLDED[j] for j in range(4)), *(OUT if many == 5 else IN if many else ((.1, .70, .80), (.4, .5))), .35 if many > 2 else .6)


def count(b):
    """One to five on the fingers of one hand, held beside the face for the other to see, each with a small beat of the hand and of the head."""
    first, each = .85, .80; end = first + 5 * each + 1.75; who = asker(b); high = ([.34, -.84, .42], [.12, .93, .34], [.10, -.05, 1.0], (-.12, 0)); keys, shapes = [(0, HANGS), (.18, HANGS), (.46, *past(b, .40)), (.80, *high)], [(0, "loose"), (.22, "loose"), (.55, shown(0))]; look = [(0, (0, 0, 0)), (.30, ("at", who, 0)), (.74, (.0, .02, .03))]; beat = []
    for j in range(5):
        t = first + j * each; beat.append(t + .16); shapes += [(t - .04, shown(j)), (t + .18, shown(j + 1))]; look += [(t + .06, ("at", who, .03 * (-1) ** j)), (t + .22, (0, .12, .05 * (-1) ** j)), (t + .50, ("at", who, .0))]
        keys += [(t + .02, [.34, -.83, .43], [.12, .95, .26], *high[2:]), (t + .20, [.34, -.85, .41], [.12, .84, .54], [.10, -.05, 1.0], (.10, 0)), (t + .44, *high)]
    z = first + 5 * each + .30; keys += [(z + .12, *high), (z + .46, *past(b, .35)), (z + 1.05, HANGS), (end, HANGS)]; shapes += [(z + .10, shown(5)), (z + .55, SOFT), (z + 1.0, "loose"), (end, "loose")]
    return act(b, end, {"Right": Arm(keys, shapes, late=.02)}, look + [(z + .7, (0, .03, 0)), (end, (0, 0, 0))], weight=[(0, 0), (.9, .4), (z - .5, .1), (z + .9, 0), (end, 0)], twist=[(0, 0), (.9, .05), (z, .04), (z + .9, 0), (end, 0)], seed=213)


def chin(b):
    """The front of the chin: the farthest skin below the lips."""
    p = b.points[(b.part == "skin") & (b.strong == "Head") & (abs(b.points[:, 0]) < .012) & (b.points[:, 1] < b.mouth[1] - .018) & (b.points[:, 1] > b.mouth[1] - .07)]
    return p[p[:, 2].argmax()] if len(p) else b.mouth - [0, .035, .01]


def think(b):
    """Let me think: the chin goes into the hand, on the bent index, the thumb beside it; the weight to one leg, the eyes up and aside; a moment, the index taps; then the eyes come back with the answer, and the hand goes."""
    end = 5.0; who = asker(b); at = chin(b); hold = ((.85, 1.05, .55), (1.15, 1.35, .75), (1.30, 1.45, .80), (1.35, 1.45, .80), (.45, .80, .30), (.10, .20), .8)
    touch = Lies(1.30, 2.95, "Head", lambda b: [(at + [0, -.007, 0], np.array([0, -.15, 1.0]))], [-.45, .85, .15], [.30, -.95, .25], press=hold, along=(1.20, .30, .35), facing=[-.60, -.30, -.75], into=[-.10, .12, -1.0], closes=False, tilts=(-.3, -.1, .1, .3), rolls=(-.6, -.3, 0, .3), thumb=[(x, y, z) for x in (.2, .6) for y in (.5, .8) for z in (.2, .5)])
    arm = Arm([(0, HANGS), (.22, HANGS), (.68, *past(b, .20)), (1.05, "lies", .065), (1.30, "lies"), (2.95, "lies"), (3.18, "lies", .06), (3.62, *past(b, .0)), (4.30, HANGS), (end, HANGS)], [(0, "loose"), (.45, SOFT), (1.0, "lies"), (3.1, "lies"), (3.6, SOFT), (4.2, "loose"), (end, "loose")], lies=touch)
    c = act(b, end, {"Right": arm}, [(0, (0, 0, 0)), (.30, (.03, .04, 0)), (1.02, (.26, -.10, .08)), (1.7, (.32, -.17, .10)), (2.4, (.24, -.19, .05)), (3.10, (.28, -.14, .08)), (3.55, ("at", who, -.02)), (3.80, (0, .12, -.02)), (4.05, ("at", who, 0)), (4.5, (0, 0, 0)), (end, (0, 0, 0))], weight=[(0, 0), (.3, 0), (1.15, 1.0), (3.15, 1.0), (4.3, 0), (end, 0)], bend=[(0, 0), (1.05, .03), (3.05, .03), (4.1, 0), (end, 0)], twist=[(0, 0), (1.05, .06), (3.05, .06), (4.1, 0), (end, 0)], seed=215); c["lies"] = touch.told; return c


def palms_met(b):
    """Where two palms meet best before the chest of this body, and how: (the middle between them, the way out of the right palm, {side: way of the fingers}, {side: way of the elbow}). Weighed: wrists bent no more than wrists like, elbows low and out of the clothes,
    the palms upright rather than one over the other, the fingers up and ahead, all of it near the middle."""
    r = b.reach; S2 = b.at("RightArm")[2]; best = None; lift = np.radians(np.arange(-10, 91, 5)); out = np.radians(np.arange(-20, 91, 10)); share, room = np.array([.6, .8, 1, .25, .5, .75]), np.array([.024, .026, .030, .038, .038, .032]); r_ = covers(b); worn, ways = b.points[r_], b.normals[r_]; tree = cKDTree(worn)

    def within(q):  # how deep places are in what is worn, by the nearest of its points
        d, i = tree.query(q); up = ((q - worn[i]) * ways[i]).sum(-1); return np.where(up < 0, d, -d)

    def one(s, middle, axis):
        k = SIDES[s]; S = b.at(s + "Arm"); up, fore = b.arm[s]; P = -k * axis; u = unit(UP - axis[1] * axis); v = np.cross(u, axis); v = v * np.sign(v[2]); d = np.sin(lift)[:, None] * u + np.cos(lift)[:, None] * v; w = middle - d * b.knuckle * .8 + k * .025 * axis; D = w - S; far = np.linalg.norm(D, axis=1); D = unit(D); x = (up ** 2 + far ** 2 - fore ** 2) / (2 * up * far); ok = (far < .97 * r) & (abs(x) < 1); x = np.clip(x, -1, 1)
        low = unit([0, -1.0, 0] + D[:, 1:2] * D); side = np.cross(low, D); side = side * np.where(side[:, :1] * k < 0, -1, 1); pole = np.cos(out)[:, None, None] * low + np.sin(out)[:, None, None] * side; e = S + D * (up * x)[:, None] + pole * (up * np.sqrt(1 - x ** 2))[:, None]; f, a = unit(w - e), unit(e - S)
        bent, aside = np.degrees(np.arctan2(-(f @ P), (f * d).sum(-1))), np.degrees(np.arctan2((f * np.cross(d, P)).sum(-1), (f * d).sum(-1))); open_ = np.degrees(np.arccos(np.clip(-a[..., 1], -1, 1))); spots = np.stack([S + (e - S) * q for q in share[:3]] + [e + (w - e) * q for q in share[3:]], -2); deep = np.maximum(0, within(spots) + room).max(-1)
        cost = (np.maximum(0, np.hypot(bent / np.degrees(grip.FLEX), aside / np.degrees(grip.ASIDE)) - .8) / .12) ** 2 + (np.maximum(0, open_ - 44) / 8) ** 2 + (deep / .004) ** 2 + ((np.degrees(lift) - 45) / 28) ** 2 + np.where(ok, 0, 1e6); i = np.unravel_index(cost.argmin(), cost.shape); return cost[i], d[i[1]], pole[i], open_[i]
    for x in (0, .035, .07):
        for y in (.0, -.04, -.08, -.12, -.16):
            for z in (.50, .58, .66, .74, .82):
                m = np.array([x * r / .46, b.high + y * r / .46, S2 + z * r]); near = (max(0, b.front(m[1]) + .06 - m[2]) / .02) ** 2 + (x / .09) ** 2 + (y / .10 + .8) ** 2
                for tip in np.radians([15, 30, 45]) if near < 9 else ():
                    for yaw in np.radians([0, 15, 30]):
                        axis = np.array([np.cos(tip) * np.cos(yaw), -np.sin(tip), np.cos(tip) * np.sin(yaw)]); right, left = one("Right", m, axis), one("Left", m, axis); cost = near + right[0] + left[0] + (np.degrees(tip) / 32) ** 2 + (np.degrees(yaw) / 40) ** 2 + (max(0, min(right[3], left[3]) - 39) / 4) ** 2
                        if best is None or cost < best[0]:
                            best = cost, m, axis, {"Right": right[1], "Left": left[1]}, {"Right": right[2] * [-1, 1, 1], "Left": left[2]}
    return best[1:]


def clap(b):
    """Applause: the hands come up before the chest, clap six times, palm on palm, and part well between; the last time they stay together a moment, and go down."""
    flat_ = ((.06, .10, .06), (.06, .10, .06), (.07, .11, .07), (.09, .13, .08), (.75, .62, -.22), (.0, .02), .75); beat, first, many = .42, .92, 6; last = first + (many - 1) * beat; end = last + 2.0; who = asker(b); middle, axis, fingers, poles = palms_met(b); size = b.reach / .46

    def gap(t):
        u = (np.asarray(t, float) - first) / beat; r = np.abs(u - np.clip(np.round(u), 0, many - 1)) * 2; r = np.where(u > many - 1, np.maximum(0, r - 1.1), r); wide = size * np.interp(u, [-1, 0, many - 2.5, many - 1, many], [.24, .21, .19, .15, .15]); r = np.clip((r - .12) / .88, 0, 1); return wide * (1 - (1 - r) ** 2) ** .9
    ways = {"Right": (fingers["Right"], axis), "Left": (fingers["Left"], -axis)}; off = last + .50; meet = Claps(b, middle, ways, gap, first - .17, off, flat_, poles, [first + beat * j for j in range(many)], .22); arms = {}
    for s in ("Right", "Left"):
        arms[s] = Arm([(0, HANGS), (.12, HANGS), (.46, *past(b, .22)), (first - .17, "lies", first - .17), (off, "lies", off), (off + .26, *past(b, .25)), (off + .56, *past(b, -.20)), (off + 1.12, HANGS), (end, HANGS)], [(0, "loose"), (.30, SOFT), (first - .20, meet.shape[s]), (off, meet.shape[s]), (off + .4, SOFT), (off + .95, "loose"), (end, "loose")], lies=meet, late=0.0)
    nods = [(first + beat * j + d, (.0, .035 * h, .03)) for j in range(many) for d, h in ((0, 1), (.21, -.4))]
    return act(b, end, arms, [(0, (0, 0, 0)), (.25, ("at", who, 0)), (.70, ("at", who, .03)), *nods, (last + .6, ("at", who, .03)), (last + 1.2, (0, .02, 0)), (end, (0, 0, 0))], weight=[(0, 0), (first, .4), (last - .4, -.35), (last + .9, 0), (end, 0)], bend=[(0, 0), (.6, -.015), (first, .035), (last, .03), (last + .9, 0), (end, 0)], rounds=12, seed=217)


def hold_belly(b):
    """The stomach aches: both hands go to the belly, one from each side, the trunk bends over them, sways a little, a look up for help, and lets go."""
    end = 5.2; who = asker(b); low, high = b.at("Hips")[1], b.high; y = lambda x: low + x * (high - low)
    one = Lies(1.05, 3.85, "Spine", lambda b: [spot_on(b, x, y(h)) for h in (.45, .49, .41) for x in (-.075, -.09, -.06)], [-.93, -.10, .1], [.35, -.70, -.65], rolls=(-.5, -.25, 0, .25)); two = Lies(1.12, 3.78, "Spine", lambda b: [spot_on(b, x, y(h)) for h in (.36, .32, .40) for x in (.075, .09, .06)], [-.93, -.12, .1], [.35, -.70, -.65], rolls=(-.5, -.25, 0, .25)); arms = {}
    for s, lies in (("Right", one), ("Left", two)):
        a, z = lies.a, lies.z; arms[s] = Arm([(0, HANGS), (.15, HANGS), (a - .46, *past(b)), (a - .20, "lies", .05), (a, "lies"), (z, "lies"), (z + .24, "lies", .05), (z + .52, *past(b, -.40)), (z + 1.0, HANGS), (end, HANGS)], [(0, "loose"), (.40, SOFT), (a - .05, "lies"), (z, "lies"), (z + .4, SOFT), (z + .9, "loose"), (end, "loose")], lies=lies)
    c = act(b, end, arms, [(0, (0, 0, 0)), (.35, (.0, .20, 0)), (1.1, (.03, .34, .05)), (1.9, (-.04, .36, -.03)), (2.5, ("at", who, .10)), (3.2, ("at", who, .10)), (3.8, (.02, .20, .03)), (4.6, (0, .02, 0)), (end, (0, 0, 0))], bend=[(0, 0), (.4, .02), (1.2, .30), (1.7, .23), (2.2, .29), (3.0, .22), (3.7, .19), (4.6, 0), (end, 0)], weight=[(0, 0), (1.2, -.4), (2.3, .35), (3.6, -.1), (4.6, 0), (end, 0)], seed=219); c["lies"] = [one.told, two.told]; return c


def hold_head(b):
    """The head aches: the hand comes to the brow, the head goes into it, rocks a little; a look out from under it, and the hand goes."""
    end = 4.8; who = asker(b); y = b.mouth[1] + .134; brow = lambda b: [head_on(b, a, h) for h in (y, y + .02) for a in (.95, .80, 1.05)]
    ache = Lies(1.05, 3.45, "Head", brow, [-.22, .97, .05], [.70, -.70, .25], along=(1.25, 0), rolls=(-.6, -.3, 0, .3, .6), wide=.045); arm = Arm([(0, HANGS), (.18, HANGS), (.55, *past(b, .25)), (.84, "lies", .05), (1.05, "lies"), (3.45, "lies"), (3.72, "lies", .05), (4.02, *past(b, .15)), (4.55, HANGS), (end, HANGS)], [(0, "loose"), (.40, SOFT), (1.0, "lies"), (3.45, "lies"), (3.8, SOFT), (4.4, "loose"), (end, "loose")], lies=ache)
    c = act(b, end, {"Right": arm}, [(0, (0, 0, 0)), (.35, (-.02, .08, -.02)), (1.1, (-.06, .34, -.18)), (1.7, (-.03, .37, -.18)), (2.35, (-.05, .37, -.20)), (3.0, (-.03, .33, -.18)), (3.4, (-.03, .31, -.17)), (4.1, (0, .03, 0)), (end, (0, 0, 0))], bend=[(0, 0), (1.1, .13), (1.9, .16), (3.2, .11), (4.2, 0), (end, 0)], weight=[(0, 0), (1.2, -.5), (3.2, -.4), (4.2, 0), (end, 0)], seed=221); c["lies"] = ache.told; return c


def head_on(b, angle, y, side=-1.0):
    """The skin of the head at a height, so many radians from the front to the right, and the way out of it."""
    key = "skull"
    if key not in b.__dict__:
        ok = (b.strong == "Head") & np.isin(b.part, ("skin", "worn")) & (np.linalg.norm(b.normals, axis=1) > .5); b.skull = b.points[ok], b.normals[ok]
    p, n = b.skull; O = b.at("Head"); way = np.array([side * np.sin(angle), 0, np.cos(angle)]); near = abs(p[:, 1] - y) < .02; q = p[near] - [0, 0, O[2]]; ok = (np.linalg.norm(np.cross(q * [1, 0, 1], way), axis=1) < .02) & (q @ way > 0) & (n[near] @ way > .2); i = np.flatnonzero(near)[ok]
    if not len(i):
        return np.array([0, y, O[2]]) + way * .09, way
    i = i[np.argsort(-((p[i] - [0, 0, O[2]]) @ way))[:10]]; return p[i].mean(0), unit(n[i].mean(0))


def point_self(b):
    """«Eu?»: the index comes to the own breastbone and taps it twice, the chin goes up a little to the other."""
    end = 3.2; who = asker(b); y = b.high - .06 * b.reach / .46; aim = ((.88, .22, .10), (1.50, 1.62, 1.02), (1.52, 1.64, 1.04), (1.52, 1.62, 1.04), (.45, .80, .55), (.40, .45), .8)
    me = Lies(.80, 1.95, CHEST, lambda b: [spot_on(b, x, h) for h in (y, y + .025, y + .05, y - .02) for x in (.0, -.02)], [-.38, .92, .08], [.40, -.90, .15], press=aim, along=(1.45, .28, .70), into=[0, 0, -1.0], closes=False, tip=True, tilts=(-.3, -.15, .0, .15), rolls=(-.3, 0, .3, .6, .9))
    arm = Arm([(0, HANGS), (.12, HANGS), (.38, *past(b)), (.60, "lies", .06), (.80, "lies"), (1.02, "lies"), (1.21, "lies", .035), (1.40, "lies"), (1.95, "lies"), (2.18, "lies", .05), (2.42, *past(b)), (2.90, HANGS), (end, HANGS)], [(0, "loose"), (.24, "loose"), (.60, aim), (.74, "lies"), (2.1, "lies"), (2.45, SOFT), (2.85, "loose"), (end, "loose")], lies=me); me.taps = [(1.02, 1.40, .035)]
    c = act(b, end, {"Right": arm}, [(0, (0, 0, 0)), (.20, ("at", who, 0)), (.80, ("at", who, -.12)), (1.2, (-.01, -.09, -.13)), (1.4, (-.01, .02, -.12)), (2.0, ("at", who, -.10)), (2.6, (0, .02, 0)), (end, (0, 0, 0))], bend=[(0, 0), (.7, -.03), (1.5, .03), (2.5, 0), (end, 0)], weight=[(0, 0), (.9, .4), (1.9, .4), (2.7, 0), (end, 0)], seed=223); c["lies"] = me.told; return c


def come_here(b):
    """Come: the arm goes out with the palm up, the hand opens and all its fingers close, three times, drawing the other near, forearm and head with them."""
    end = 4.2; who = asker(b); far, near = ([.30, -.80, .52], [.14, .28, .95], [-.22, .90, -.30], (-.16, 0)), ([.32, -.90, .28], [.06, .78, .62], [-.15, .55, -.80], (.42, 0)); bent = ((1.15, 1.35, .75), (1.22, 1.40, .80), (1.28, 1.42, .80), (1.32, 1.40, .80), (.70, .60, .25), (.15, .25), .6); keys, shapes, look = [(0, HANGS), (.15, HANGS), (.45, *past(b, .20)), (.80, *far)], [(0, "loose"), (.40, SOFT), (.75, OPEN)], [(0, (0, 0, 0)), (.22, ("at", who, 0)), (.8, ("at", who, .04))]
    for j in range(3):
        t = .92 + .66 * j; keys += [(t, *far), (t + .30, *near), (t + .60, *far)]; shapes += [(t + .02, OPEN), (t + .28, bent), (t + .36, bent), (t + .62, OPEN)]; look += [(t + .32, (0, -.10, .06)), (t + .60, (0, .06, .05))]
    return act(b, end, {"Right": Arm(keys + [(3.25, *past(b, .10)), (3.80, HANGS), (end, HANGS)], shapes + [(3.30, SOFT), (3.75, "loose"), (end, "loose")], late=.045)}, look + [(3.5, (0, .02, 0)), (end, (0, 0, 0))], bend=[(0, 0), (.8, .05), (2.8, .02), (3.6, 0), (end, 0)], twist=[(0, 0), (.8, .09), (2.8, .06), (3.6, 0), (end, 0)], weight=[(0, 0), (.9, .4), (2.8, .3), (3.7, 0), (end, 0)], seed=227)


def call_waiter(b):
    """At the bar: a hand goes up with one finger, the eyes look for the waiter from one side to the other, find them, the finger beats twice, and the hand comes down."""
    end = 4.6; up = ([.58, .16, .80], [.02, .98, .16], [.15, -.05, 1.0], (-.06, 0)); near = shown(1); one = (*near[:4], *OVER, near[6])

    def sway(t):
        a = soft((t - 2.25) / .15) * (1 - soft((t - 3.15) / .25)); f = lambda t: np.sin(2 * np.pi * 1.9 * (t - 2.25)); return .16 * a * f(t), .24 * a * f(t - .07)
    arm = Arm([(0, HANGS), (.30, HANGS), (.66, *past(b, .10)), (1.12, *up), (2.2, [.57, .20, .80], *up[1:]), (3.2, *up), (3.62, *past(b, .15)), (4.2, HANGS), (end, HANGS)], [(0, "loose"), (.6, "loose"), (.92, near), (1.12, one), (3.2, one), (3.34, near), (3.70, SOFT), (4.1, "loose"), (end, "loose")], sway)
    return act(b, end, {"Right": arm}, [(0, (0, 0, 0)), (.40, (.42, -.05, 0)), (1.05, (.50, -.07, 0)), (1.75, (-.40, -.07, 0)), (2.15, (-.34, -.05, -.04)), (2.55, (-.34, .05, -.05)), (2.9, (-.34, -.04, -.05)), (3.5, (-.10, .02, 0)), (4.1, (0, 0, 0)), (end, (0, 0, 0))], twist=[(0, 0), (1.05, .12), (1.8, -.05), (3.0, -.05), (3.9, 0), (end, 0)], bend=[(0, 0), (1.1, -.03), (3.0, -.02), (3.9, 0), (end, 0)], weight=[(0, 0), (1.1, .6), (1.9, .2), (3.0, .2), (4.0, 0), (end, 0)], seed=229)


def talk(b):
    """Quiet talk with both hands: one opens, the other joins it, they weigh one thing against the other and settle. Goes round from standing to standing."""
    end = 7.8; who = asker(b); palm = [-.35, .75, .30]; low = lambda out, up, ahead=.86, u=.34: ([u, -.90, .22], unit([out, up, ahead]), palm, (-.05, 0))
    right = [(0, HANGS), (.35, HANGS), (.75, *past(b, -.10)), (1.10, *low(0.22, .16)), (1.45, *low(0.16, .02)), (1.95, *low(0.35, .14)), (2.55, *low(0.02, .05)), (3.05, *low(0.08, .22)), (3.50, *low(0.10, -.22)), (4.1, *low(0.16, -.36)), (4.7, *low(0.18, -.32)), (5.15, *low(0.12, .10)), (5.6, *low(0.14, .02)), (6.15, *past(b, -.25)), (6.85, HANGS), (end, HANGS)]
    left = [(0, HANGS), (1.55, HANGS), (2.0, *past(b, -.12)), (2.55, *low(0.04, .06)), (3.05, *low(0.10, .20)), (3.45, *low(0.07, .03)), (4.0, *low(0.14, -.02)), (4.55, *low(0.40, .30)), (5.0, *low(0.30, .04)), (5.6, *low(0.16, -.02)), (6.25, *past(b, -.28)), (7.0, HANGS), (end, HANGS)]
    shape = lambda a, z: [(0, "loose"), (a, "loose"), (a + .5, OPEN), (a + 1.6, SOFT), (a + 2.3, OPEN), (z - .5, SOFT), (z, SOFT), (z + .55, "loose"), (end, "loose")]
    return act(b, end, {"Right": Arm(right, shape(.55, 6.0)), "Left": Arm(left, shape(1.8, 6.15))}, [(0, (0, 0, 0)), (.4, ("at", who, 0)), (1.1, ("at", who, .06)), (1.5, (0, .15, .06)), (2.0, (-.10, .0, .04)), (2.6, ("at", who, 0)), (3.1, (.0, -.03, -.03)), (3.45, (.0, .15, -.05)), (4.0, (-.16, .02, -.09)), (4.55, (.18, .03, .09)), (4.8, (.16, .13, .08)), (5.1, ("at", who, .03)), (5.6, (.0, .17, .02)), (6.0, ("at", who, 0)), (6.9, (0, .02, 0)), (end, (0, 0, 0))], twist=[(0, 0), (.5, 0), (1.2, .06), (2.6, .0), (4.0, -.05), (4.6, .06), (5.6, .0), (6.8, 0), (end, 0)], bend=[(0, 0), (1.1, -.01), (1.5, .03), (2.4, .0), (3.45, .035), (4.5, .01), (5.6, .03), (6.8, 0), (end, 0)], weight=[(0, 0), (.6, 0), (1.8, .8), (3.6, .6), (4.8, -.7), (6.0, -.5), (7.2, 0), (end, 0)], loop=True, seed=231)


def listen(b):
    """Listens: leans in to the other with the head well aside, an ear to them, nods twice, the weight and the head over to the other side, one slow nod more, back. Goes round."""
    end = 8.0; f = lambda yaw, down, lean: (yaw, down, lean)
    return act(b, end, {}, [(0, (0, 0, 0)), (.4, f(.04, .01, .06)), (1.1, f(.13, .02, .22)), (1.45, f(.13, .0, .22)), (1.75, f(.13, .25, .21)), (2.08, f(.12, .01, .20)), (2.38, f(.12, .20, .19)), (2.75, f(.10, .02, .18)), (3.5, f(.02, .05, .05)), (4.4, f(-.12, .03, -.18)), (5.0, f(-.13, -.02, -.19)), (5.42, f(-.12, .28, -.17)), (5.90, f(-.10, .02, -.15)), (6.6, f(-.03, .03, -.05)), (7.5, (0, 0, 0)), (end, (0, 0, 0))], weight=[(0, 0), (.3, 0), (1.4, .9), (2.9, .8), (4.4, -.9), (5.9, -.8), (7.5, 0), (end, 0)], twist=[(0, 0), (1.4, .05), (3.0, .04), (4.4, -.05), (6.0, -.04), (7.5, 0), (end, 0)], bend=[(0, 0), (1.2, .13), (1.8, .165), (2.8, .12), (3.6, .08), (4.5, .13), (5.45, .17), (6.4, .08), (7.5, 0), (end, 0)], loop=True, seed=233)


TALK = {"parleWave": wave, "parleShrug": shrug, "parleYes": yes, "parleNo": no, "parleThanks": thanks, "parleCount": count, "parleThink": think, "parleClap": clap, "parleHoldBelly": hold_belly, "parleHoldHead": hold_head, "parlePointSelf": point_self, "parleComeHere": come_here, "parleCallWaiter": call_waiter,
        "parleTalk": talk, "parleListen": listen}

if __name__ == "__main__":
    import toon_day
    toon_day.main(sys.argv[1:], TALK)
